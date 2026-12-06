"""
True strength of the piKL arms (paper1_revision/pikl_search.py) in family-a worlds, next to the reference
rows of Table tab:frontier, with rescore.py's estimator.

Drafts: the reference strategies' drafts from rescore.p1_drafts() (the cached paper-1 draft set, read only)
plus the piKL tournament drafts. value(s, world, cell) = rescore.strat_values: mean over s's common
opponents (OPP8 minus s minus constrained_mcts) of its mean true win probability, both seats. Contrasts
X - constrained_mcts per world; mean [2.5, 97.5 percentiles over worlds]. GD is itself one of the eight, so
its contrast is taken on the six opponents it shares with the MCTS policy (entries "<s>|no_gd").
Cells: the named dial settings of family a (default, certify14, stress, ...).

Usage (from training/, p1site env, CPU, where the worlds cache lives):
  python -u worlds/jobs/p1_pikl.py [--n 1000] [--procs 8]
Outputs: worlds/site/cache/p1_pikl_a.npz, worlds/site/results/p1_pikl.json
"""
import os
import sys
import json
import glob
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORLDS = os.path.dirname(HERE)
TRAINING = os.path.dirname(WORLDS)
sys.path.insert(0, WORLDS)
sys.path.insert(0, TRAINING)
import data as WD  # noqa: E402
import world as W  # noqa: E402
import rescore as R  # noqa: E402

REF = ["constrained_mcts", "constrained_mcts_sf", "search_sf", "constrained_mcts_ft", "constrained_mcts_ft_sf",
       "search_ft_sf", "gd", "cql_enr_a2.0", "mcts_search", "search_c"]
BASE = "constrained_mcts"


def load():
    from paper1_revision import pikl_search as P
    D0 = R.p1_drafts()
    keep = (np.isin(D0["S0"], REF) | np.isin(D0["S1"], REF)) & (D0["S0"] != "search_c") & (D0["S1"] != "search_c")
    D0 = {k: v[keep] for k, v in D0.items()}
    recs = []
    # search_c (masked search, no floor) got its remaining OPP8 pairs after the draft cache was built:
    # all of its drafts are read from the floor_search files instead
    fs = os.path.join(TRAINING, "paper1_revision", "site", "results", "support_mitigation", "floor_search", "tournament")
    for f in sorted(glob.glob(os.path.join(P.OUT, "tournament", "*.json"))
                    + [x for x in glob.glob(os.path.join(fs, "*.json")) if "search_c__" in x or x.endswith("__search_c.json")]):
        J = json.load(open(f))
        recs += [(J["team0_strategy"], J["team1_strategy"], r) for r in J["records"]]
    if not recs:
        return D0, P.ALL_AGENTS
    D1 = WD.from_rows([(r["team0"]["picks"], r["team1"]["picks"], r["game_map"], r["tier"]) for _, _, r in recs])
    D1["S0"] = np.array([a for a, _, _ in recs])
    D1["S1"] = np.array([b for _, b, _ in recs])
    D = {k: np.concatenate([D0[k], D1[k]]) for k in D0}
    return D, P.ALL_AGENTS


def index(D, names):
    out = {}
    for s in names:
        for tag, excl in (("", [BASE]), ("|no_gd", [BASE, "gd"])):
            opps = [o for o in R.OPP8 if o != s and o not in excl]
            L = []
            for o in opps:
                f = np.flatnonzero((D["S0"] == s) & (D["S1"] == o))
                g = np.flatnonzero((D["S0"] == o) & (D["S1"] == s))
                if len(f) and len(g):
                    L.append((o, f, g))
            if len(L) == len(opps):
                out[s + tag] = L
    return out


def main():
    from multiprocessing import get_context
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=int(os.environ.get("WORLDS_PROCS", "8")))
    a = ap.parse_args()
    D, agents = load()
    idx = index(D, REF + agents)
    names = sorted(idx)
    print(f"{len(D['S0']):,} drafts, entrants {names}", flush=True)
    missing = [s for s in REF + agents if s not in idx]
    if missing:
        print("incomplete (skipped):", missing, flush=True)
    Dd = W.dials()
    named = list(Dd["named"])
    cells = []
    for v in Dd["named"].values():
        c = dict(v)
        c.pop("drift", None)
        cells.append(c)
    cache = os.path.join(WD.CACHE, "p1_pikl_a.npz")
    V = None
    if os.path.exists(cache):
        z = np.load(cache)
        if list(z["names"]) == names and int(z["V"].shape[0]) == a.n:
            V = z["V"]
    if V is None:
        t0 = time.time()
        R._G.update(D=D, idx=idx, names=names)
        W.Worlds().base_draws([0])
        with get_context("fork").Pool(a.procs) as pool:
            V = np.stack(pool.map(R._p1_world, [("a", w, cells) for w in range(a.n)], chunksize=4))
        np.savez(cache, V=V, cells=json.dumps(cells), names=np.array(names))
        print(f"rescored {V.shape} in {time.time() - t0:.0f}s", flush=True)
    res = {"family": "a", "grade": W.GRADE, "worlds": int(V.shape[0]), "drafts": int(len(D["S0"])),
           "entrants": names, "cells": {}}
    ix = {s: i for i, s in enumerate(names)}
    for ci, tag in enumerate(named):
        C = {"value_pts": {s: float(100 * V[:, ci, ix[s]].mean()) for s in names}, "contrasts": {}}
        for s in names:
            base = BASE + "|no_gd" if s.endswith("|no_gd") else BASE
            if s.split("|")[0] == BASE or base not in ix:
                continue
            C["contrasts"][f"{s} - {base}"] = R.contrast(V[:, ci, ix[s]] - V[:, ci, ix[base]])
        res["cells"][tag] = C
    p = os.path.join(WD.RESULTS, "p1_pikl.json")
    json.dump(res, open(p, "w"), indent=1)
    for tag in ("default", "certify14", "stress"):
        print("==", tag)
        for k, v in res["cells"][tag]["contrasts"].items():
            print(f"  {k:44s} {v['mean']:+.2f} [{v['lo95']:+.2f}, {v['hi95']:+.2f}]")
    print("wrote", p)


if __name__ == "__main__":
    main()
