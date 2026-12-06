"""
Is the floor's cost to the MCTS policy driven by a handful of rarest triples?

The masked MCTS policy (constrained_mcts, F_oof pooled over 5 seeds, argmax) puts 10,833 of its 17,200 tournament
teams below the floor, on 164 distinct rarest triples; the most common (Deathwing, Hogger, Samuro) is the rarest
triple of 34% of them, the top ten of 62%. The play-time floor (constrained_mcts_sf) costs it 2.6 true points in
family-a worlds. Two families of play-time rules on the same policy, with K the top-k triples of that ranking
(k = 1, 10, 164):

  constrained_mcts_sfonly<k>   partial floor: a pick is blocked only if it completes a triple in K
  constrained_mcts_sfex<k>     floor with K exempt: blocked if it completes a triple seen < 25 times not in K
  constrained_mcts_sfchk       the full floor re-implemented here (validation: must reproduce constrained_mcts_sf)

Everything else is support_mitigation.floor_constrain: role mask first, fallback to the role mask alone when no
hero passes. Each pair is played with the seed of the matching constrained_mcts_sf pair (same strategy index in
tournament.STRATEGIES), so map/tier, opponent randomness and the pooled-seed assignment match the floor's drafts
draft for draft until a rule changes a pick. Opponents: OPP8 minus constrained_mcts (the worlds' common set), both
seats, 200 drafts per ordered pair.

Subcommands (from training/, p1site env, CPU):
  rank                     -> site/results/support_mitigation/floor_concentration/ranking.json
  pair <variant>__<opp>    one ordered pair (either seat order)
  queue --procs P [--only variants]
  rescore [--n 1000] [--procs 16]   worlds a (default, certify14, stress) and c (certify14, stress)
                                    -> worlds/site/results/floor_concentration.json
Outputs: site/results/support_mitigation/floor_concentration/tournament/<a>__<b>.json
"""
import os
import re
import sys
import json
import time
import argparse
import subprocess
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.dirname(HERE)
sys.path.insert(0, TRAINING_DIR)
from paper1_revision import core  # noqa: E402

OUT = os.path.join(core.RESULTS, "support_mitigation", "floor_concentration")
TOUR = os.path.join(OUT, "tournament")
OPP7 = ["mcts", "enriched", "constrained_greedy", "k_oof", "gourdeau", "gourdeau_disc", "gd"]
FLOOR = 25
KS = [1, 10, 164]
VARIANTS = [f"constrained_mcts_sfonly{k}" for k in KS] + [f"constrained_mcts_sfex{k}" for k in KS] + ["constrained_mcts_sfchk"]
CHK_OPPS = ["gd", "mcts"]
VRE = r"^constrained_mcts_sf(only|ex|chk)(\d*)$"
H = 90


def tkey(t):
    t = sorted(t)
    return (t[0] * H + t[1]) * H + t[2]


# ── ranking (real-data tournament games, as tab:triples) ─────────────────
def rarest(T, c3):
    best = None
    for t in combinations(sorted(int(x) for x in T), 3):
        c = int(c3[tkey(t)])
        if best is None or c < best[0]:
            best = (c, t)
    return best


def cmd_rank():
    from collections import Counter
    from paper1_revision import support_mitigation as sm
    from shared import HEROES
    sys.path.insert(0, os.path.join(TRAINING_DIR, "worlds"))
    import rescore as R
    c3 = sm.triple_counts()
    D = R.p1_drafts()
    teams = [D["T0"][i] for i in np.flatnonzero(D["S0"] == "constrained_mcts")] + \
            [D["T1"][i] for i in np.flatnonzero(D["S1"] == "constrained_mcts")]
    rr = [rarest(T, c3) for T in teams]
    below = [r for r in rr if r[0] < FLOOR]
    C = Counter(r[1] for r in below)
    rows = [{"triple": list(t), "heroes": [HEROES[i] for i in t], "seen": int(c3[tkey(t)]), "teams": n,
             "share_below": n / len(below), "share_all": n / len(teams)} for t, n in C.most_common()]
    out = {"teams": len(teams), "below": len(below), "distinct": len(C), "ranking": rows,
           "top1_share_below": rows[0]["share_below"], "top10_share_below": sum(r["teams"] for r in rows[:10]) / len(below)}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "ranking.json"), "w"), indent=1)
    print(f"{len(teams)} teams, {len(below)} below, {len(C)} distinct; top1 {out['top1_share_below']:.3f}, "
          f"top10 {out['top10_share_below']:.3f}")
    for r in rows[:10]:
        print(r["heroes"], r["seen"], r["teams"], f"{100 * r['share_below']:.1f}%")


def ranking():
    return json.load(open(os.path.join(OUT, "ranking.json")))


# ── play-time rules ──────────────────────────────────────────────────────
def blocked_table(name):
    """bool over all 90^3 sorted triple keys: True where the rule blocks completing that triple."""
    from paper1_revision import support_mitigation as sm
    mode, k = re.match(VRE, name).groups()
    c3 = sm.triple_counts()
    K = np.zeros(H ** 3, bool)
    if mode != "chk":
        for r in ranking()["ranking"][:int(k)]:
            K[tkey(r["triple"])] = True
    if mode == "only":
        return K
    rare = c3 < FLOOR
    return rare & ~K if mode == "ex" else rare


def rule_mask(state, team, B):
    vec = state.team0_picks if team == 0 else state.team1_picks
    ours = [int(i) for i in np.where(np.asarray(vec) > 0)[0]]
    ok = np.ones(H, np.float32)
    if len(ours) < 2:
        return ok
    h = np.arange(H)
    for a, b in combinations(ours, 2):
        t = np.sort(np.stack([np.full(H, a), np.full(H, b), h]), axis=0)
        bad = B[(t[0] * H + t[1]) * H + t[2]] & (h != a) & (h != b)
        ok[bad] = 0.0
    return ok


FALLBACKS = {"n": 0}


def build_rule(name):
    """The pooled F_oof policy under rule `name`, wrapped exactly as support_mitigation.floor_constrain."""
    from rerun2026.constrained_search import role_constraint_mask, _constrained_view
    from paper1_revision import tournament as T
    B = blocked_table(name)
    inner = T.pooled_policy([os.path.join(core.MCTS_RUNS, f"{T.MCTS_CONFIG}_s{s}", "draft_policy.pt") for s in T.MCTS_SEEDS])

    def strategy(state, team, step_type, game_map, tier, gd_models, device):
        if step_type != "pick":
            return inner(state, team, step_type, game_map, tier, gd_models, device)
        cmask = role_constraint_mask(state, team)
        m = cmask * rule_mask(state, team, B)
        if m.sum() < 0.5:
            FALLBACKS["n"] += 1
            m = cmask
        idx = inner(_constrained_view(state, m), team, step_type, game_map, tier, gd_models, device)
        if m[idx] < 0.5:
            idx = int(np.argmax(m))
        return idx
    return strategy


def pairs():
    out = []
    for v in VARIANTS:
        for o in (CHK_OPPS if v.endswith("chk") else OPP7):
            out += [f"{v}__{o}", f"{o}__{v}"]
    return out


def pair_path(p):
    return os.path.join(TOUR, f"{p}.json")


def cmd_pair(p, n):
    """Play pair p with the seed of the corresponding constrained_mcts_sf pair (support_mitigation.run_one)."""
    if os.path.exists(pair_path(p)):
        print("exists", p)
        return
    import torch
    from paper1_revision import tournament as T
    from paper1_revision import wr_tour  # noqa: F401  appends constrained_wr, as in support_mitigation.run_one
    a, b = p.split("__")
    v = a if re.match(VRE, a) else b
    sa, sb = ("constrained_mcts_sf" if x == v else x for x in (a, b))
    T.STRATEGIES = list(T.STRATEGIES) + ["constrained_mcts_sf"]
    _build = T.build
    rule = build_rule(v)

    def build(name, device, gd_models):
        if name == "constrained_mcts_sf":
            def act(state, team, step_type, game_map, tier):
                return rule(state, team, step_type, game_map, tier, gd_models, device)
            return act
        return _build(name, device, gd_models)
    T.build = build
    torch.set_num_threads(1)
    t0 = time.time()
    R = T.run_pair(sa, sb, n)
    R["team0_strategy"], R["team1_strategy"] = a, b
    R["seed_of"] = f"{sa}__{sb}"
    R["rule_fallbacks"] = FALLBACKS["n"]
    R["secs"] = time.time() - t0
    os.makedirs(TOUR, exist_ok=True)
    json.dump(R, open(pair_path(p) + ".tmp", "w"))
    os.replace(pair_path(p) + ".tmp", pair_path(p))
    print(f"{p}: {n} drafts in {R['secs']:.0f}s, fallbacks {FALLBACKS['n']}", flush=True)


def cmd_queue(procs, n, only):
    logs = os.path.join(core.LOGS, "floor_concentration")
    os.makedirs(logs, exist_ok=True)
    todo = [p for p in pairs() if not os.path.exists(pair_path(p)) and (not only or any(p.startswith(o + "__") or p.endswith("__" + o) for o in only))]
    todo.sort(key=lambda p: (not p.split("__")[0].endswith("chk") and not p.split("__")[1].endswith("chk"), "constrained_greedy" not in p))
    print(len(todo), "pairs", flush=True)

    def run(p):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with open(os.path.join(logs, f"{p}.log"), "w") as log:
            r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "pair", p, "--drafts", str(n)],
                               cwd=TRAINING_DIR, stdout=log, stderr=subprocess.STDOUT, env=env)
        print(p, "rc", r.returncode, flush=True)
    with ThreadPoolExecutor(procs) as ex:
        list(ex.map(run, todo))
    print("QUEUE DONE", flush=True)


# ── worlds rescoring ─────────────────────────────────────────────────────
_G = {}


def _world(args):
    sys.path.insert(0, os.path.join(TRAINING_DIR, "worlds"))
    import world as W
    import model as M
    import rescore as R
    fam, wid, cells = args
    Ws = _G.setdefault("W", W.Worlds())
    c = Ws.components(fam, _G["D"], wid)
    out = np.zeros((len(cells), len(_G["names"])), np.float32)
    for i, cell in enumerate(cells):
        v = R.strat_values(M.sig(Ws.combine(c, fam, **cell)), _G["idx"])
        out[i] = [v[s] for s in _G["names"]]
    return out


def cmd_rescore(n, procs):
    import glob
    from multiprocessing import get_context
    sys.path.insert(0, os.path.join(TRAINING_DIR, "worlds"))
    import data as WD
    import world as W
    import rescore as R
    from paper1_revision import support_mitigation as sm
    # validation: the re-implemented full floor reproduces the floor's own drafts exactly
    chk = {}
    for f in sorted(glob.glob(os.path.join(TOUR, "*sfchk*.json"))):
        J = json.load(open(f))
        a, b = J["team0_strategy"], J["team1_strategy"]
        ref = json.load(open(os.path.join(sm.OUT, "tournament", f"{a.replace('_sfchk', '_sf')}__{b.replace('_sfchk', '_sf')}.json")))
        same = [(x["team0_steps"], x["team1_steps"], x["bans"]) == (y["team0_steps"], y["team1_steps"], y["bans"])
                for x, y in zip(J["records"], ref["records"])]
        chk[f"{a}__{b}"] = {"identical_drafts": int(sum(same)), "drafts": len(same)}
    print("validation", chk, flush=True)
    # drafts: constrained_mcts and constrained_mcts_sf from the paper-1 set, the variants from TOUR (OPP7 only)
    P = R.p1_drafts()
    keep = np.flatnonzero((np.isin(P["S0"], ["constrained_mcts", "constrained_mcts_sf"]) & np.isin(P["S1"], OPP7))
                          | (np.isin(P["S1"], ["constrained_mcts", "constrained_mcts_sf"]) & np.isin(P["S0"], OPP7)))
    parts = [{k: P[k][keep] for k in ("T0", "T1", "m", "t", "S0", "S1")}]
    for f in sorted(glob.glob(os.path.join(TOUR, "*.json"))):
        J = json.load(open(f))
        if "sfchk" in f:
            continue
        rows = J["records"]
        d = WD.from_rows([(r["team0"]["picks"], r["team1"]["picks"], r["game_map"], r["tier"]) for r in rows])
        d["S0"] = np.array([J["team0_strategy"]] * len(rows))
        d["S1"] = np.array([J["team1_strategy"]] * len(rows))
        parts.append(d)
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    idx = {}
    for s in sorted(set(D["S0"]) | set(D["S1"])):
        if s in OPP7:
            continue
        L = [(o, np.flatnonzero((D["S0"] == s) & (D["S1"] == o)), np.flatnonzero((D["S0"] == o) & (D["S1"] == s))) for o in OPP7]
        if all(len(f) == 200 and len(g) == 200 for _, f, g in L):
            idx[s] = L
        else:
            print("incomplete", s, [(o, len(f), len(g)) for o, f, g in L], flush=True)
    names = sorted(idx)
    _G.update(D=D, idx=idx, names=names)
    named = W.dials()["named"]
    plan = {"a": ["default", "certify14", "stress"], "c": ["certify14", "stress"]}
    cache = os.path.join(WD.CACHE, "floor_concentration")
    os.makedirs(cache, exist_ok=True)
    support = R.strat_support(D, idx)
    res = {"validation": chk, "strategies": names, "support_lt25": support, "families": {}}
    # support detail: share below 25, and share whose rarest triple is in the top 1 / 10 / 164
    c3 = sm.triple_counts()
    rk = ranking()["ranking"]
    tops = {k: {tuple(r["triple"]) for r in rk[:k]} for k in KS}
    det = {}
    for s, L in idx.items():
        Ts = np.concatenate([np.concatenate([D["T0"][f], D["T1"][g]]) for _, f, g in L])
        rr = [rarest(T, c3) for T in Ts]
        det[s] = {"teams": len(rr), "below25": float(np.mean([r[0] < FLOOR for r in rr])),
                  **{f"rarest_in_top{k}": float(np.mean([r[0] < FLOOR and r[1] in tops[k] for r in rr])) for k in KS},
                  "any_top1_triple": float(np.mean([any(tkey(t) == tkey(rk[0]["triple"]) for t in combinations(T.tolist(), 3)) for T in Ts]))}
    res["support_detail"] = det
    for fam, cn in plan.items():
        cells = [dict(named[c]) for c in cn]
        for c in cells:
            c.pop("drift", None)
        p = os.path.join(cache, f"V_{fam}_{'_'.join(names)}_{n}.npz".replace("constrained_mcts", "cm"))
        if os.path.exists(p):
            V = np.load(p)["V"]
        else:
            t0 = time.time()
            W.Worlds().base_draws([0])
            with get_context("fork").Pool(procs) as pool:
                V = np.stack(pool.map(_world, [(fam, w, cells) for w in range(n)], chunksize=4))
            np.savez(p, V=V, names=np.array(names), cells=json.dumps(cells))
            print(f"family {fam}: {V.shape} in {time.time() - t0:.0f}s", flush=True)
        F = {}
        for ci, c in enumerate(cn):
            col = lambda s: V[:, ci, names.index(s)]
            F[c] = {"value": {s: float(100 * col(s).mean()) for s in names},
                    "vs_constrained_mcts": {s: R.contrast(col(s) - col("constrained_mcts")) for s in names if s != "constrained_mcts"},
                    "vs_constrained_mcts_sf": {s: R.contrast(col(s) - col("constrained_mcts_sf")) for s in names if s != "constrained_mcts_sf"}}
            # share of the floor's cost reproduced by each partial floor, per world mean
            full = (col("constrained_mcts_sf") - col("constrained_mcts")).mean()
            F[c]["share_of_floor_cost"] = {s: float((col(s) - col("constrained_mcts")).mean() / full) for s in names
                                           if s.startswith("constrained_mcts_sf") and s != "constrained_mcts_sf"}
        res["families"][fam] = F
    # consistency with the main rescoring cache (same worlds, same drafts -> same values)
    main = os.path.join(WD.CACHE, "rescore_p1_a.npz")
    if os.path.exists(main) and "a" in res["families"]:
        z = np.load(main)
        mn, Vm = list(z["names"]), z["V"]
        Va = np.load(os.path.join(cache, f"V_a_{'_'.join(names)}_{n}.npz".replace("constrained_mcts", "cm")))["V"]
        di = list(W.dials()["named"]).index("default")
        res["consistency_max_abs_diff"] = {s: float(np.abs(Va[:, 0, names.index(s)] - Vm[:n, di, mn.index(s)]).max())
                                           for s in ("constrained_mcts", "constrained_mcts_sf")}
        print("consistency", res["consistency_max_abs_diff"], flush=True)
    outp = os.path.join(WD.RESULTS, "floor_concentration.json")
    json.dump(res, open(outp, "w"), indent=1)
    for fam, F in res["families"].items():
        for c, x in F.items():
            print(f"-- family {fam}, {c}")
            for s, v in x["vs_constrained_mcts"].items():
                print(f"  {s:28s} {v['mean']:+.2f} [{v['lo95']:+.2f}, {v['hi95']:+.2f}]  below25 {det[s]['below25']:.3f}"
                      + (f"  share of floor cost {x['share_of_floor_cost'][s]:.2f}" if s in x["share_of_floor_cost"] else ""))
    print("wrote", outp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rank", "pair", "queue", "rescore"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--drafts", type=int, default=200)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    if a.cmd == "rank":
        cmd_rank()
    elif a.cmd == "pair":
        cmd_pair(a.arg, a.drafts)
    elif a.cmd == "queue":
        cmd_queue(a.procs, a.drafts, [x for x in a.only.split(",") if x])
    else:
        cmd_rescore(a.n, a.procs)
