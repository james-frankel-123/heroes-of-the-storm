"""
piKL-style soft anchor to human play at decision time (Jacob et al., ICML 2022, "Modeling Strong and
Human-Like Gameplay with KL-Regularized Search"), as a comparison arm for the support floor.

Base: the masked decision-time search of floor_search.py search_c (MCTS policy F_oof as prior, pooled over
five seeds; role mask in the tree and in our own rollout picks; no floor; 200 simulations; GD opponent model
at chance nodes and GD rollouts; enriched leak-free WP leaf). Two changes, both at the root only:

  root prior    pi_GD, the behavioral-cloning drafter's action distribution at the decision state: the mean
                of the five p1site GD models' softmax (temperature 1; the tournament GD drafter plays one of
                these five at random), restricted to the legal set (free heroes at bans; role mask at picks)
                and renormalized. piKL's MCTS form for perfect-information games (its Section 3) is PUCT
                with the human imitation policy as the prior, read through Grill et al. (2020) as an
                implicit KL(pi_GD || pi) regularizer. Below the root the prior stays the MCTS policy.
  move          piKL's closed form pi(a) proportional to pi_GD(a) exp(Q(a) / lambda) over the legal set,
                played as its argmax: argmax_a Q(a) + lambda log pi_GD(a). Q(a) = root child mean value (win
                probability, our perspective); a legal child the search never visited gets the root's mean
                value (sum of backed-up values / simulations).
Everything else (tree rules, c_puct 2, progressive widening, leaf, RNG streams) is floor_search search_c.

lambda: fixed before any scoring (`calib`, file site/results/pikl/lambda.json, committed before the runs),
by a rule on root statistics only: on 200 decision states from existing tournament drafts of the masked
MCTS policy (constrained_mcts) against the eight shared opponents (25 at each of its 8 own decision steps;
ban timing is not stored in the records, so the draft's six bans are assigned to the six ban slots by a
seeded permutation), run the arm's search, take the 5 most visited root children (all visited ones if fewer), and measure
  q_spread   = max - min of their Q            l_spread = max - min of their log pi_GD
lambda_m = m * median(q_spread) / median(l_spread), m in {0.25, 1, 4}: the anchor's spread over the top
children is about 0.25x, 1x and 4x the spread of their values. No outcomes, judges or worlds are read.

Agents pikl_m0.25, pikl_m1, pikl_m4. Opponents: the eight shared ones (OPP8), both seats, 200 drafts per
ordered pair, tournament.py map/tier stratification. The pair seed depends only on (opponent, seat), so
the three lambdas see the same opponent and search randomness (common random numbers).

Subcommands (from training/, p1site env, CPU):
  calib [--n 200]        site/results/pikl/lambda.json (refuses to overwrite)
  pair A__B [n]          one ordered pair -> site/results/pikl/tournament/A__B.json (skips existing)
  queue P [n]            every missing pair with P processes
  score                  judged (as judged / support-corrected, OPP8) + support, site/results/pikl/frontier.json
"""
import os
import sys
import json
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.dirname(HERE)
sys.path.insert(0, TRAINING_DIR)
import numpy as np

from paper1_revision import core

OUT = os.path.join(core.RESULTS, "pikl")
# PIKL_VARIANT=rootq: control arm added after the first results, the same closed-form move with the masked
# MCTS policy kept as the root prior (anchor in the move choice only); lambda by the same rule on this
# search's own root statistics, in its own file, fixed before its runs.
# Two further controls, added 2026-12-07 after an outside review asked whether the cost comes from the anchoring
# idea or from the move rule (thinly visited children, and unvisited ones at the root's mean value, can win
# the argmax). Both keep pi_GD as the root prior and the pair seeds of the main arm (common random numbers);
# both rules were fixed before their runs:
#   PIKL_VARIANT=bc0     lambda = 0, move = the most visited root child. Isolates the root-prior change.
#   PIKL_VARIANT=minvis  the main arm's lambdas (lambda.json), argmax of Q + lambda log pi_GD over children
#                        with at least NMIN = 10 visits (5% of the 200 simulations); if none qualifies, the
#                        most visited child.
#   PIKL_VARIANT=q0      added 2026-12-07 after a second review noted bc0 changes both the penalty and the
#                        final rule: lambda = 0 with the main arm's rule, i.e. argmax Q over legal children
#                        (unvisited at the root's mean value). The matched zero-penalty control.
VARIANT = os.environ.get("PIKL_VARIANT", "")
assert VARIANT in ("", "rootq", "bc0", "minvis", "q0"), VARIANT
ROOTQ = VARIANT == "rootq"
PREFIX = {"": "pikl", "rootq": "piklq", "bc0": "piklb", "minvis": "piklv", "q0": "piklz"}[VARIANT]
LAMBDA_FILE = os.path.join(OUT, "lambda_rootq.json" if ROOTQ else "lambda.json")
MULTS = (0.25, 1.0, 4.0)
NMIN = 10
AGENTS = ["piklb_m0"] if VARIANT == "bc0" else ["piklz_m0"] if VARIANT == "q0" else [f"{PREFIX}_m{m:g}" for m in MULTS]
ALL_AGENTS = [f"{p}_m{m:g}" for p in ("pikl", "piklq") for m in MULTS] + ["piklb_m0"] + \
             [f"piklv_m{m:g}" for m in MULTS] + ["piklz_m0"]
OPP8 = ["mcts", "constrained_mcts", "enriched", "constrained_greedy", "k_oof", "gourdeau", "gourdeau_disc", "gd"]
PAIRS = [(a, o) for a in AGENTS for o in OPP8] + [(o, a) for a in AGENTS for o in OPP8]
SIMS = 200
TOPK = 5
SEED_OFFSET = 30000
CALIB_SEED = 20261206
DIAG = {"decisions": 0, "differs_from_visit_argmax": 0, "chose_unvisited": 0, "pick_decisions": 0,
        "chose_under_nmin": 0}


def lambdas():
    if VARIANT == "bc0":
        return {"piklb_m0": 0.0}
    if VARIANT == "q0":
        return {"piklz_m0": 0.0}
    L = json.load(open(LAMBDA_FILE))
    return {f"{PREFIX}_m{float(m):g}": float(v) for m, v in L["lambda"].items()}


def anchor(x, our):
    """pi_GD over the legal set at state x: mean of the five GD models, role mask at picks, renormalized."""
    from paper1_revision import search_actor as sa
    from paper1_revision.floor_search import own_mask
    p = np.mean([sa.gd_np(i).probs(x) for i in range(5)], 0)
    m = sa.free_mask(x)
    if sa.IS_PICK[sa.step_of(x)] == 1.0:
        m = m & own_mask(x, our, False)
    q = np.where(m, p, 0.0)
    return q / q.sum(), m


def make_cls():
    from paper1_revision import floor_search as fs
    FS = fs.make_search_cls()

    class PiKLSearch(FS):
        floor = False
        lam = 0.0

        def gen(self, x_root, our, rng, root_temp=0.0):
            a_visit, visits = yield from super().gen(x_root, our, rng, root_temp)
            N, Wv, vis, val = self.root_stats
            pa, m = self.anchor_
            q = np.where(N > 0, Wv / np.maximum(N, 1), val / vis)
            sc = np.where(m, q + self.lam * np.log(np.maximum(pa, 1e-300)), -np.inf)
            if VARIANT == "bc0":
                a = int(a_visit)
            elif VARIANT == "minvis":
                ok = m & (N >= NMIN)
                a = int(np.argmax(np.where(ok, sc, -np.inf))) if ok.any() else int(a_visit)
            else:
                a = int(np.argmax(sc))
            self.root_q = (q, N, pa, m)
            DIAG["decisions"] += 1
            DIAG["differs_from_visit_argmax"] += int(a != a_visit)
            DIAG["chose_unvisited"] += int(N[a] == 0)
            DIAG["chose_under_nmin"] += int(N[a] < NMIN)
            return a, visits

    return PiKLSearch


class _RootAnchor:
    """Prior source for one search: pi_GD at the root state, the masked MCTS policy everywhere else."""

    def __init__(self, inner, root_key, pa):
        self.inner, self.k, self.pa = inner, root_key, pa

    def cached(self, x):
        return self.pa if x[:289].tobytes() == self.k else self.inner.cached(x)

    def prior(self, x):
        return self.pa if x[:289].tobytes() == self.k else self.inner.prior(x)

    def prior_batch(self, xs):
        return [self.prior(x) if x[:289].tobytes() == self.k else p
                for x, p in zip(xs, self.inner.prior_batch(xs))]


def new_search(x, team, game_map, tier, pol, lam):
    from paper1_revision import search_actor as sa
    from paper1_revision.floor_search import _MaskedPolicy
    S = make_cls()
    s = S(None, sa.gd_np(0), sa._leaf("enriched"), game_map, tier, sims=SIMS)
    s.floor = False
    s.lam = lam
    s.anchor_ = anchor(x, team)
    s.pol = _MaskedPolicy(pol, s) if ROOTQ else _RootAnchor(_MaskedPolicy(pol, s), x[:289].tobytes(), s.anchor_[0])
    return s


def build_actor(name, draft_ctx, seed_base):
    from paper1_revision import search_actor as sa
    lam = lambdas()[name]
    pols = [sa._policy(p) for p in sa.f_oof_paths()]

    def batch_act(items):
        gens, xs, ss = [], [], []
        for i, state, team, game_map, tier in items:
            x = sa.state_vec(state)
            rng = np.random.default_rng([seed_base, i, state.step, 7])
            s = new_search(x, team, game_map, tier, pols[i % len(pols)], lam)
            gens.append(s.gen(x, team, rng))
            xs.append(x)
            ss.append(s)
        out = []
        for x, s, (a, _) in zip(xs, ss, sa.run_batched(gens)):
            assert x[a] + x[90 + a] + x[180 + a] < 0.5
            if sa.IS_PICK[sa.step_of(x)] == 1.0:
                assert s._mask(x)[a], "search left the role mask"
                DIAG["pick_decisions"] += 1
            out.append(a)
        return out

    def act(state, team, step_type, game_map, tier):
        return batch_act([(draft_ctx["draft"], state, team, game_map, tier)])[0]
    act.batch = batch_act
    return act


# ── lambda calibration (root statistics only) ────────────────────────────
def calib_states(n):
    """n decision states of constrained_mcts in its tournament drafts against OPP8 (n / 8 per own step)."""
    import glob
    from shared import HERO_TO_IDX, MAPS, SKILL_TIERS
    from train_draft_policy import DraftState, DRAFT_ORDER
    files = []
    for o in OPP8:
        if o == "constrained_mcts":
            continue
        for a, b, seat in (("constrained_mcts", o, 0), (o, "constrained_mcts", 1)):
            p = os.path.join(core.RESULTS, "tournament", f"{a}__{b}.json")
            if os.path.exists(p):
                files.append((p, seat))
    rng = np.random.default_rng(CALIB_SEED)
    ban_slots = [k for k, (_, t) in enumerate(DRAFT_ORDER) if t == "ban"]
    out = []
    per = n // 8
    for j in range(n):
        p, seat = files[rng.integers(len(files))]
        R = json.load(open(p))
        r = R["records"][rng.integers(len(R["records"]))]
        own = [k for k, (t, _) in enumerate(DRAFT_ORDER) if t == seat]
        step = own[j // per] if j // per < 8 else own[rng.integers(8)]
        bans = list(r["bans"])
        perm = rng.permutation(len(bans))
        ban_at = {ban_slots[i]: bans[perm[i]] for i in range(len(bans))}
        pick_at = {s: (0, h) for h, s in r["team0_steps"]}
        pick_at.update({s: (1, h) for h, s in r["team1_steps"]})
        st = DraftState(r["game_map"], r["tier"], our_team=seat)
        for k in range(step):
            t, kind = DRAFT_ORDER[k]
            h = ban_at[k] if kind == "ban" else pick_at[k][1]
            st.our_team = t
            st.apply_action(HERO_TO_IDX[h], t, kind)
        st.our_team = seat
        assert st.step == step and r["game_map"] in MAPS and r["tier"] in SKILL_TIERS
        out.append({"file": os.path.basename(p), "draft": r["draft"], "step": step, "seat": seat,
                    "game_map": r["game_map"], "tier": r["tier"], "state": st})
    return out


def cmd_calib(n):
    from paper1_revision import search_actor as sa
    if os.path.exists(LAMBDA_FILE):
        raise SystemExit(f"{LAMBDA_FILE} exists; lambda is fixed")
    states = calib_states(n)
    pols = [sa._policy(p) for p in sa.f_oof_paths()]
    gens, ss = [], []
    for i, d in enumerate(states):
        x = sa.state_vec(d["state"])
        s = new_search(x, d["seat"], d["game_map"], d["tier"], pols[d["draft"] % len(pols)], 0.0)
        gens.append(s.gen(x, d["seat"], np.random.default_rng([CALIB_SEED, i, d["step"], 7])))
        ss.append(s)
    t0 = time.time()
    sa.run_batched(gens)
    rows = []
    for d, s in zip(states, ss):
        q, N, pa, m = s.root_q
        top = np.argsort(-N, kind="stable")[:min(TOPK, int((N > 0).sum()))]   # visited children only
        lp = np.log(pa[top])
        rows.append({k: d[k] for k in ("file", "draft", "step", "seat", "game_map", "tier")}
                    | {"legal": int(m.sum()), "visited": int((N > 0).sum()),
                       "q_spread": float(q[top].max() - q[top].min()), "l_spread": float(lp.max() - lp.min()),
                       "top_visits": N[top].astype(int).tolist()})
    qs = np.array([r["q_spread"] for r in rows])
    ls = np.array([r["l_spread"] for r in rows])
    base = float(np.median(qs) / np.median(ls))
    res = {"rule": ("lambda_m = m * median(q_spread) / median(l_spread) over the calibration states; spreads = "
                    f"max - min over the {TOPK} most visited root children (fewer if fewer were visited) of Q (win prob) "
                    "and of log pi_GD"),
           "multipliers": list(MULTS), "states": len(rows), "sims": SIMS,
           "median_q_spread": float(np.median(qs)), "median_l_spread": float(np.median(ls)),
           "iqr_q_spread": [float(np.percentile(qs, 25)), float(np.percentile(qs, 75))],
           "iqr_l_spread": [float(np.percentile(ls, 25)), float(np.percentile(ls, 75))],
           "lambda": {f"{m:g}": m * base for m in MULTS}, "secs": time.time() - t0,
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(LAMBDA_FILE, "w"), indent=1)
    print({k: v for k, v in res.items() if k != "rows"})


# ── tournament ───────────────────────────────────────────────────────────
def pair_path(a, b):
    return os.path.join(OUT, "tournament", f"{a}__{b}.json")


def pair_seed(a, b):
    """Depends on the opponent and our seat only (common across lambdas)."""
    if a in AGENTS:
        return SEED_OFFSET + 10 * OPP8.index(b)
    return SEED_OFFSET + 10 * OPP8.index(a) + 1


def cmd_pair(spec, n):
    from paper1_revision import search_eval as se
    from paper1_revision import tournament as T
    from paper1_revision import wr_tour  # noqa: F401
    a, b = spec.split("__")
    p = pair_path(a, b)
    if os.path.exists(p):
        print("exists", p)
        return
    seed = pair_seed(a, b)
    se.all_names = lambda: [a, b]          # pair index 1 -> run_pair's seed = SEED_OFFSET + 1
    se.SEED_OFFSET = seed - 1
    se.build_any = lambda name, device, gd_models, s: (build_actor(name, T.CTX, s) if name in AGENTS
                                                       else T.build(name, device, gd_models))
    t = time.time()
    R = se.run_pair(a, b, n)
    assert R["seed"] == seed
    R["search"] = {k: {"pikl_lambda": lambdas()[k], "sims": SIMS, "root_prior": "mcts_policy" if ROOTQ else "pi_GD", "floor": False,
                       "variant": VARIANT or "main", "nmin": NMIN if VARIANT == "minvis" else None}
                   for k in (a, b) if k in AGENTS}
    R["pikl_diag"] = dict(DIAG)
    R["secs"] = time.time() - t
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(R, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)
    print(f"{a}__{b} {R['secs']:.0f}s {DIAG}", flush=True)


def cmd_queue(procs, n):
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    lambdas()
    todo = [f"{a}__{b}" for a, b in PAIRS if not os.path.exists(pair_path(a, b))]
    print(len(todo), "pairs", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    logs = os.path.join(core.LOGS, "pikl")
    os.makedirs(logs, exist_ok=True)

    def one(s):
        with open(os.path.join(logs, f"{s}.log"), "a") as log:
            rc = subprocess.call([sys.executable, "-u", os.path.abspath(__file__), "pair", s, str(n)],
                                 cwd=TRAINING_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(s, "rc", rc, flush=True)
    with ThreadPoolExecutor(procs) as ex:
        list(ex.map(one, todo))
    print("QUEUE DONE", flush=True)


# ── scoring: same estimator as ood_frontier.score, on the rows we report ──
REF = ["constrained_mcts", "constrained_mcts_sf", "search_sf", "constrained_mcts_ft_sf", "search_ft_sf", "gd",
       "cql_enr_a2.0", "search_c"]


def cmd_score():
    import glob
    from paper1_revision import ood_frontier as of
    from paper1_revision import judge_ood_calibration as joc
    from paper1_revision import support_mitigation as sm
    from shared import HERO_TO_IDX
    keep = set(REF) | set(ALL_AGENTS)
    recs = [x for x in of.records() if (x[0] in OPP8 or x[1] in OPP8) and (x[0] in keep or x[1] in keep)]
    for f in sorted(glob.glob(os.path.join(OUT, "tournament", "*.json"))):
        R = json.load(open(f))
        recs += [(R["team0_strategy"], R["team1_strategy"], r) for r in R["records"]]
    seen, uniq = set(), []
    for a, b, r in recs:
        k = (a, b, r["draft"], r["game_map"], tuple(r["team0"]["picks"]), tuple(r["team1"]["picks"]))
        if k not in seen:
            seen.add(k)
            uniq.append((a, b, r))
    recs = uniq
    print(f"{len(recs):,} drafts", flush=True)
    games = [(None, r["tier"], r["game_map"], r["team0"]["picks"], r["team1"]["picks"]) for _, _, r in recs]
    sc = joc.judge_scores(games)
    C = sm.sup_corpus()
    A = lambda side: np.array([sorted(HERO_TO_IDX[h] for h in r[side]["picks"]) for _, _, r in recs], np.int64)
    m0, m1 = C.metrics(A("team0")), C.metrics(A("team1"))
    jc = json.load(open(os.path.join(sm.OUT, "judge_corr.json")))
    P = {}
    for j in joc.JUDGES:
        wb = np.array(jc["judges"][j]["w_binned"])
        P[(j, "raw")] = np.asarray(sc[j], float)
        P[(j, "corrected")] = of.sig(of.logit(sc[j]) + (sm.bin_feats(m0, jc["edges"]) - sm.bin_feats(m1, jc["edges"])) @ wb)
    S0 = np.array([a for a, _, _ in recs])
    S1 = np.array([b for _, b, _ in recs])
    lam = {}
    lam["piklb_m0"] = 0.0
    lam["piklz_m0"] = 0.0
    for f, pre in (("lambda.json", "pikl"), ("lambda_rootq.json", "piklq"), ("lambda.json", "piklv")):
        if os.path.exists(os.path.join(OUT, f)):
            L = json.load(open(os.path.join(OUT, f)))
            lam.update({f"{pre}_m{float(m):g}": float(v) for m, v in L["lambda"].items()})
    res = {"opponents": OPP8, "lambda": lam, "strategies": {}}
    for s in REF + ALL_AGENTS:
        opps = [o for o in OPP8 if o != s]
        row = {}
        for (j, form), v in P.items():
            means, varm = [], []
            for o in opps:
                x = np.concatenate([v[(S0 == s) & (S1 == o)], 1 - v[(S0 == o) & (S1 == s)]])
                if len(x):
                    means.append(x.mean())
                    varm.append(x.var(ddof=1) / len(x))
            if len(means) == len(opps):
                row[f"{j}/{form}"] = [float(np.mean(means)), float(np.sqrt(np.sum(varm)) / len(means))]
        if "consensus/raw" not in row:
            print("incomplete", s)
            continue
        new = [x for x in ALL_AGENTS if x != s]   # the piKL drafts do not move the paper's reference support
        sel0, sel1 = (S0 == s) & ~np.isin(S1, new), (S1 == s) & ~np.isin(S0, new)
        mm = {k: np.concatenate([np.asarray(m0[k])[sel0], np.asarray(m1[k])[sel1]]) for k in ("min3", "pmi", "n5")}
        row["support"] = {"teams": int(len(mm["min3"])), "min3_below_25": float((mm["min3"] < 25).mean()),
                          "min3_median": float(np.median(mm["min3"])), "pmi_mean": float(mm["pmi"].mean()),
                          "seen_exact": float((mm["n5"] > 0).mean())}
        if s in ALL_AGENTS:
            D = [json.load(open(pair_path(*p)))["pikl_diag"] for p in [(s, o) for o in OPP8] + [(o, s) for o in OPP8]]
            row["diag"] = {k: int(sum(d.get(k, 0) for d in D)) for k in D[0]}
        res["strategies"][s] = row
    json.dump(res, open(os.path.join(OUT, "frontier.json"), "w"), indent=1)
    for s, r in res["strategies"].items():
        u = r["support"]
        print(f"{s:24s} <25 {u['min3_below_25']:.3f} md {u['min3_median']:5.0f} exact {u['seen_exact']:.3f} | "
              f"{100 * r['consensus/raw'][0]:.1f} / {100 * r['consensus/corrected'][0]:.1f} "
              f"(se {100 * r['consensus/corrected'][1]:.2f}) teams {u['teams']}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calib", "pair", "queue", "score"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    if a.cmd == "calib":
        cmd_calib(a.n)
    elif a.cmd == "pair":
        cmd_pair(a.args[0], int(a.args[1]) if len(a.args) > 1 else 200)
    elif a.cmd == "queue":
        cmd_queue(int(a.args[0]), int(a.args[1]) if len(a.args) > 1 else 200)
    else:
        cmd_score()
