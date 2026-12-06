"""
Specialist check on the calibration-by-support test (paper 1, Section "Is the value function wrong off support?").

Concern: rare human teams may be fielded by players who are very experienced on those heroes. Then
rare teams would look better calibrated in human hands than in the search's. We add a causal measure
of hero experience to the slope test of overrating.py and ask whether "no extra error on rare teams"
holds among non-specialists.

Data (no paper-2 model, no per-hero skill estimate; only raw causal counts and causal player MMR):
  games       the 260,539 NODRIFT post-snapshot games (core.gold_games; ids = comp_audit_N.npz rid),
              the agent-leaf values (site/cache/overrating/vals_nodrift.npz, the cache behind the
              paper's table) and the main-effects baseline of overrating.py.
  experience  per player-slot, the number of games that player (blizz_id, region) had played on that
              hero strictly before the game, counted in the local replay store: ranked games
              (replay_draft_data) and Quick Match games (qm_games) with a game date. Only games dated
              before the last of the 260,539 games are read (all on 2.55; nothing from 2.57). The
              store is a sample of each player's history, so counts are lower bounds on true
              experience; the in-replay hero level (capped at 20; it counts all modes) is a second,
              complete-history check.
  MMR         causal player MMR (personalization/cache/mmr_at_game.npz, player_mmr_causal), joined
              on (replay_id, hero) as overfit2026/comp_causal_mmr_data.py does.

Analysis (team rows, opponent on support, SE clustered by game, as overrating.pooled):
  1. Experience of rare-team vs common-team players, by rarest-triple bin.
  2. beta below / at-or-above the floor (min3 < 25) within experience strata (team median prior games
     on hero; team minimum; slots with zero prior games; hero level).
  3. One GLM with level and slope terms for experience and MMR (and their interaction with I), so the
     below-floor slope difference is read at fixed experience and MMR.

Stages (from training/, P1_TIERS=site): extract (DB -> cache), analyze (-> results/specialist/).
nice -n 19 taskset -c 44-47 python3 paper1_revision/specialist_check.py extract|analyze
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.dirname(HERE)
sys.path.insert(0, TRAINING_DIR)
from paper1_revision import core  # noqa: E402
from paper1_revision import overrating as ov  # noqa: E402

CACHE = os.path.join(core.CACHE, "specialist")
OUT = os.path.join(core.RESULTS, "specialist")
PCACHE = os.path.join(TRAINING_DIR, "personalization", "cache")
AUDIT = os.path.join(TRAINING_DIR, "overfit2026", "site", "cache", "comp_audit_N.npz")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
FLOOR = 25


# ── extract ─────────────────────────────────────────────────────────────

def extract():
    import psycopg2
    from psycopg2.extras import execute_values
    from shared import HERO_TO_IDX
    t0 = time.time()
    rid = np.load(AUDIT)["rid"]
    con = psycopg2.connect(os.environ["DATABASE_URL"])
    cur = con.cursor()
    cur.execute("create temp table q(rid int primary key)")
    execute_values(cur, "insert into q values %s", [(int(x),) for x in rid], page_size=20000)
    cur.execute("select max(d.game_date) from replay_draft_data d join q on q.rid = d.replay_id")
    cutoff = cur.fetchone()[0]
    print("cutoff", cutoff, flush=True)

    hmap = dict(HERO_TO_IDX)

    def pull(sql, args=()):
        c = con.cursor(name=f"c{time.time_ns()}")
        c.itersize = 500000
        c.execute(sql, args)
        cols = [[] for _ in range(6)]
        for r in c:
            h = hmap.get(r[2])
            if h is None:
                continue
            cols[0].append(r[0]); cols[1].append(r[1] if r[1] is not None else -1); cols[2].append(h)
            cols[3].append(r[3]); cols[4].append(r[4]); cols[5].append(r[5] if r[5] is not None else -1)
        c.close()
        return (np.array(cols[0], np.int64), np.array(cols[1], np.int16), np.array(cols[2], np.int16),
                np.array(cols[3], np.int64), np.array(cols[4], np.int64), np.array(cols[5], np.int16))

    # history: every dated ranked / QM player row before the last query game (all on 2.55 or earlier)
    sl = pull("""select rp.blizz_id, d.region, rp.hero, extract(epoch from d.game_date)::bigint, rp.replay_id, rp.hero_level
                 from replay_players rp join replay_draft_data d on d.replay_id = rp.replay_id
                 where d.game_date <= %s and d.game_version not like '2.57%%'""", (cutoff,))
    print(f"ranked history rows {len(sl[0]):,} ({time.time() - t0:.0f}s)", flush=True)
    qm = pull("""select rp.blizz_id, g.region, rp.hero, extract(epoch from g.game_date)::bigint, rp.replay_id, rp.hero_level
                 from replay_players rp join qm_games g on g.replay_id = rp.replay_id
                 where g.game_date < %s and g.game_version not like '2.57%%'""", (cutoff,))
    print(f"QM history rows {len(qm[0]):,} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(os.path.join(CACHE, "history.npz"),
             blizz=np.r_[sl[0], qm[0]], region=np.r_[sl[1], qm[1]], hero=np.r_[sl[2], qm[2]],
             ts=np.r_[sl[3], qm[3]], rid=np.r_[sl[4], qm[4]], hero_level=np.r_[sl[5], qm[5]],
             is_qm=np.r_[np.zeros(len(sl[0]), bool), np.ones(len(qm[0]), bool)], cutoff=str(cutoff))
    print(f"wrote history ({time.time() - t0:.0f}s)", flush=True)


# ── per-slot experience ─────────────────────────────────────────────────

def slot_features():
    p = os.path.join(CACHE, "slots.npz")
    if os.path.exists(p):
        z = np.load(p)
        return {k: z[k] for k in z.files}
    t0 = time.time()
    H = np.load(os.path.join(CACHE, "history.npz"))
    blz, reg, hero, ts, rid, hl, isqm = (H[k] for k in ("blizz", "region", "hero", "ts", "rid", "hero_level", "is_qm"))
    audit_rid = np.load(AUDIT)["rid"]
    qmask = np.isin(rid, audit_rid) & ~isqm
    print(f"query slots {qmask.sum():,} of {len(audit_rid) * 10:,}", flush=True)

    # player key; counts of strictly earlier games: per (player, hero) and per player, ranked+QM and ranked only
    pk = blz * 16 + (reg.astype(np.int64) + 1)
    out = {}
    for tag, use in (("all", np.ones(len(ts), bool)), ("sl", ~isqm)):
        idx = np.flatnonzero(use | qmask)
        for kname, key in (("hero", pk[idx] * 128 + hero[idx]), ("any", pk[idx])):
            o = np.lexsort((ts[idx], key))
            k_s, t_s = key[o], ts[idx][o]
            pos = np.arange(len(k_s))
            newk = np.r_[True, k_s[1:] != k_s[:-1]]
            newkt = newk | np.r_[True, t_s[1:] != t_s[:-1]]
            startk = np.maximum.accumulate(np.where(newk, pos, 0))
            startkt = np.maximum.accumulate(np.where(newkt, pos, 0))
            c = np.empty(len(idx), np.int64)
            c[o] = startkt - startk          # rows with the same key and an earlier game time
            out[f"{tag}_{kname}"] = c
            out[f"_idx_{tag}"] = idx
        print(f"counts {tag} ({time.time() - t0:.0f}s)", flush=True)
    q = np.flatnonzero(qmask)
    res = {"rid": rid[q], "hero": hero[q], "hero_level": hl[q], "blizz": blz[q], "region": reg[q]}
    for tag in ("all", "sl"):
        idx = out[f"_idx_{tag}"]
        loc = np.searchsorted(idx, q)
        assert (idx[loc] == q).all()
        res[f"n_hero_{tag}"] = out[f"{tag}_hero"][loc]
        res[f"n_any_{tag}"] = out[f"{tag}_any"][loc]
    # causal player MMR (as overfit2026/comp_causal_mmr_data.py: join on replay_id, hero)
    mz = np.load(os.path.join(PCACHE, "mmr_at_game.npz"))
    from shared import HERO_TO_IDX
    names = list(mz["hero_names"])
    hmap = np.array([HERO_TO_IDX[n] for n in names])
    sel = np.isin(mz["replay_ids"], audit_rid)
    km = mz["replay_ids"][sel] * 128 + hmap[mz["hero"][sel]]
    mm = mz["player_mmr_causal"][sel]
    om = np.argsort(km)
    ks = km[om]
    kq = res["rid"] * 128 + res["hero"]
    j = np.minimum(np.searchsorted(ks, kq), len(ks) - 1)
    hit = ks[j] == kq
    mmr = np.full(len(kq), np.nan, np.float32)
    mmr[hit] = mm[om[j[hit]]]
    res["mmr"] = mmr
    print(f"MMR hit {hit.mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(p, **res)
    return res


def team_features(games, S):
    """Per game and side: experience summaries of the five slots, matched by (replay_id, hero)."""
    from shared import HERO_TO_IDX
    n = len(games)
    key = S["rid"] * 128 + S["hero"]
    o = np.argsort(key)
    ks = key[o]
    F = {k: np.full((n, 2, 5), np.nan) for k in ("n_hero_all", "n_hero_sl", "n_any_all", "hero_level", "mmr")}
    for gi, g in enumerate(games):
        for side in (0, 1):
            for s, h in enumerate(g[3 + side]):
                k = g[0] * 128 + HERO_TO_IDX[h]
                j = np.searchsorted(ks, k)
                if j < len(ks) and ks[j] == k:
                    r = o[j]
                    for f in F:
                        v = S[f][r]
                        F[f][gi, side, s] = np.nan if (f == "hero_level" and v < 0) else v
    return F


# ── analysis ────────────────────────────────────────────────────────────

def load_core():
    from paper1_revision import support_mitigation as sm
    games, rows, y0 = ov.nodrift()
    rid = np.array([g[0] for g in games])
    assert (rid == np.load(AUDIT)["rid"]).all()
    C = sm.sup_corpus()
    A0, A1 = ov.hidx([g[3] for g in games]), ov.hidx([g[4] for g in games])
    z = np.load(os.path.join(ov.CACHE, "vals_nodrift.npz"))
    b0 = ov.sig(ov.MainEffects(ov.base_path("current")).logit(A0, A1, [g[2] for g in games], [g[1] for g in games]))
    m0, m1 = C.metrics(A0)["min3"], C.metrics(A1)["min3"]
    return games, y0, z["agent"], b0, m0, m1


def cell(y, p, b, gid):
    I = ov.logit(p) - ov.logit(b)
    r = ov._cell(y, p, b, I, gid)
    return {k: r[k] for k in ("n", "beta", "alpha", "overval_p_minus_y", "claimed_pts", "realized_pts")}


def split(y, p, b, below, gid, sel):
    """beta below / in support on rows sel, plus the below-minus-in slope difference (one GLM)."""
    out = {"below": cell(y[sel & below], p[sel & below], b[sel & below], gid[sel & below]),
           "in": cell(y[sel & ~below], p[sel & ~below], b[sel & ~below], gid[sel & ~below])}
    I = ov.logit(p) - ov.logit(b)
    bl = below[sel].astype(float)
    w, se = ov.glm(y[sel], ov.logit(b[sel]), np.column_stack([np.ones(sel.sum()), bl, I[sel], I[sel] * bl]), gid[sel])
    out["beta_diff"] = [float(w[3]), float(se[3])]
    out["alpha_diff"] = [float(w[1]), float(se[1])]
    a, c = out["below"]["overval_p_minus_y"], out["in"]["overval_p_minus_y"]
    out["overval_diff_pts"] = [a[0] - c[0], float(np.hypot(a[1], c[1]))]
    return out


def mean_se(x, gid):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, g = x[ok], gid[ok]
    mu = x.mean()
    u = np.unique(g, return_inverse=True)[1]
    return [float(mu), float(np.sqrt((np.bincount(u, x - mu) ** 2).sum()) / len(x)), int(ok.sum())]


def analyze():
    t0 = time.time()
    games, y0, p0, b0, m0, m1 = load_core()
    S = slot_features()
    fp = os.path.join(CACHE, "team_feats.npz")
    if os.path.exists(fp):
        F = dict(np.load(fp))
    else:
        F = team_features(games, S)
        np.savez(fp, **F)
    print(f"loaded ({time.time() - t0:.0f}s)", flush=True)
    n = len(games)
    y, p, b, own, opp, gid = ov.team_rows(y0, p0, b0, m0, m1)
    side = np.r_[np.zeros(n, int), np.ones(n, int)]
    gi = np.r_[np.arange(n), np.arange(n)]

    def tm(f):
        return F[f][gi, side]                 # (2n, 5) own-team slots

    def om(f):
        return F[f][gi, 1 - side]

    nh = tm("n_hero_all")
    nh_sl = tm("n_hero_sl")
    hl = tm("hero_level")
    mmr = tm("mmr")
    full = np.isfinite(nh).all(1) & np.isfinite(om("n_hero_all")).all(1)
    keep = opp >= FLOOR                       # opponent on support, as the paper
    below = own < FLOOR
    feats = {
        "med_n_hero": np.median(nh, 1), "min_n_hero": nh.min(1), "mean_log_n_hero": np.log1p(nh).mean(1),
        "zero_slots": (nh == 0).sum(1), "share_le2": (nh <= 2).mean(1),
        "med_n_hero_sl": np.median(nh_sl, 1), "mean_log_n_hero_sl": np.log1p(nh_sl).mean(1),
        "mean_hero_level": np.nanmean(hl, 1), "min_hero_level": np.nanmin(np.where(np.isfinite(hl), hl, np.inf), 1),
        "mean_log_n_any": np.log1p(tm("n_any_all")).mean(1),
        "share_on_hero": (nh / np.maximum(tm("n_any_all"), 1)).mean(1),
        "mmr_mean": np.nanmean(mmr, 1) if np.isfinite(mmr).any() else None,
    }
    feats["min_hero_level"][~np.isfinite(feats["min_hero_level"])] = np.nan
    opp_mlog = np.log1p(om("n_hero_all")).mean(1)
    opp_mmr = np.nanmean(om("mmr"), 1)
    mmr_full = np.isfinite(mmr).all(1) & np.isfinite(om("mmr")).all(1)
    res = {"games": n, "team_rows": 2 * n, "floor_min3": FLOOR,
           "coverage": {"slots_with_counts": float(np.isfinite(F["n_hero_all"]).mean()),
                        "slots_with_hero_level": float(np.isfinite(F["hero_level"]).mean()),
                        "slots_with_mmr": float(np.isfinite(F["mmr"]).mean()),
                        "team_rows_full_counts": int(full.sum()),
                        "team_rows_full_mmr_both_teams": int(mmr_full.sum())}}

    # 0. reproduce the paper's split
    res["reproduce"] = split(y, p, b, below, gid, keep)

    # 1. experience by rarity
    EB = [0, 5, 10, 25, 50, 100, 200, 400, 10 ** 12]
    rows = []
    for lo, hi in zip(EB[:-1], EB[1:]):
        s = keep & full & (own >= lo) & (own < hi)
        rows.append({"min3_lo": lo, "min3_hi": hi if hi < 10 ** 12 else None, "n": int(s.sum()),
                     **{k: mean_se(feats[k][s], gid[s]) for k in
                        ("med_n_hero", "mean_log_n_hero", "zero_slots", "share_le2", "mean_hero_level",
                         "mean_log_n_any", "share_on_hero", "mmr_mean")}})
    res["experience_by_min3_bin"] = rows
    comp = {}
    for k in ("med_n_hero", "min_n_hero", "mean_log_n_hero", "zero_slots", "share_le2", "med_n_hero_sl",
              "mean_hero_level", "min_hero_level", "mean_log_n_any", "share_on_hero", "mmr_mean"):
        a = mean_se(feats[k][keep & full & below], gid[keep & full & below])
        c = mean_se(feats[k][keep & full & ~below], gid[keep & full & ~below])
        comp[k] = {"below": a, "in": c, "diff": [a[0] - c[0], float(np.hypot(a[1], c[1]))]}
    # medians of the team-median count (robust headline)
    comp["median_of_team_median_n_hero"] = {"below": float(np.median(feats["med_n_hero"][keep & full & below])),
                                            "in": float(np.median(feats["med_n_hero"][keep & full & ~below]))}
    res["experience_below_vs_in"] = comp

    # 2. strata of team experience (cut points are pooled human quantiles / fixed small counts)
    strata = {}
    q = {k: np.nanpercentile(feats[k][keep & full], [25, 50, 75]).tolist() for k in ("mean_log_n_hero", "mean_hero_level")}
    res["stratum_cuts"] = q
    defs = {
        "mean_log_n_hero_Q1 (least experienced quarter)": feats["mean_log_n_hero"] <= q["mean_log_n_hero"][0],
        "mean_log_n_hero_below_median": feats["mean_log_n_hero"] <= q["mean_log_n_hero"][1],
        "mean_log_n_hero_above_median": feats["mean_log_n_hero"] > q["mean_log_n_hero"][1],
        "mean_log_n_hero_Q4 (most experienced quarter)": feats["mean_log_n_hero"] > q["mean_log_n_hero"][2],
        "team_median_prior_games_le_5": feats["med_n_hero"] <= 5,
        "team_median_prior_games_le_2": feats["med_n_hero"] <= 2,
        "team_median_prior_games_gt_20": feats["med_n_hero"] > 20,
        "no_slot_with_20plus_prior_games": nh.max(1) < 20,
        "at_least_2_slots_zero_prior_games": feats["zero_slots"] >= 2,
        "ranked_only_median_le_2": feats["med_n_hero_sl"] <= 2,
        "mean_hero_level_below_median": feats["mean_hero_level"] <= q["mean_hero_level"][1],
        "mean_hero_level_Q1": feats["mean_hero_level"] <= q["mean_hero_level"][0],
        "two_plus_slots_hero_level_lt10": (np.where(np.isfinite(hl), hl, 99) < 10).sum(1) >= 2,
        "no_slot_hero_level_20": np.where(np.isfinite(hl), hl, 0).max(1) < 20,
    }
    for name, m in defs.items():
        s = keep & full & m
        r = split(y, p, b, below, gid, s)
        r["share_of_below_rows"] = float((s & below).sum() / max((keep & full & below).sum(), 1))
        r["share_of_in_rows"] = float((s & ~below).sum() / max((keep & full & ~below).sum(), 1))
        strata[name] = r
    res["strata"] = strata

    # 3. one GLM: level and slope terms for experience and MMR; below-floor slope at fixed experience
    def ctl_glm(sel, use_mmr):
        I = ov.logit(p) - ov.logit(b)
        e = feats["mean_log_n_hero"] - np.nanmean(feats["mean_log_n_hero"][sel])
        eo = opp_mlog - np.nanmean(opp_mlog[sel])
        bl = below.astype(float)
        cols = [np.ones(len(y)), bl, I, I * bl, e, eo, I * e]
        names = ["alpha", "alpha_below", "beta_in", "beta_below_minus_in", "exp_level", "opp_exp_level", "beta_x_exp"]
        if use_mmr:
            dm = (feats["mmr_mean"] - opp_mmr) / 100.0
            mm = (feats["mmr_mean"] - np.nanmean(feats["mmr_mean"][sel])) / 100.0
            cols += [dm, I * mm]
            names += ["mmr_diff_per100", "beta_x_mmr_per100"]
        X = np.column_stack(cols)[sel]
        w, se = ov.glm(y[sel], ov.logit(b[sel]), X, gid[sel])
        return {nm: [float(a), float(c)] for nm, a, c in zip(names, w, se)} | {"n": int(sel.sum())}
    res["controlled_glm"] = {"experience": ctl_glm(keep & full, False),
                             "experience_and_mmr": ctl_glm(keep & full & mmr_full, True)}
    # without controls on the same MMR-complete rows, for comparison
    res["controlled_glm"]["no_controls_mmr_rows"] = split(y, p, b, below, gid, keep & full & mmr_full)

    # level: do below-floor teams fall short of the model's own claim p, at fixed experience?
    # y ~ sigmoid(logit p + a + c*below + d*e + d_o*e_opp + g*below*e [+ mmr diff]); the below-floor shortfall
    # (p - fitted) in points, evaluated on the below-floor rows with e set to stratum quantiles.
    def level_glm(sel, use_mmr, var="mean_log_n_hero"):
        e_raw = feats[var]
        eo_raw = opp_mlog if var == "mean_log_n_hero" else np.nanmean(om("hero_level"), 1)
        mu = np.nanmean(e_raw[sel])
        e = e_raw - mu
        eo = eo_raw - np.nanmean(eo_raw[sel])
        bl = below.astype(float)
        cols = [np.ones(len(y)), bl, e, eo, bl * e]
        names = ["a", "below", "exp", "opp_exp", "below_x_exp"]
        if use_mmr:
            cols.append((feats["mmr_mean"] - opp_mmr) / 100.0)
            names.append("mmr_diff_per100")
        X = np.column_stack(cols)
        w, se = ov.glm(y[sel], ov.logit(p[sel]), X[sel], gid[sel])
        out = {nm: [float(a), float(c)] for nm, a, c in zip(names, w, se)} | {"n": int(sel.sum())}
        # shortfall of below-floor teams vs in-support teams at experience quantile qq, in points
        # (marginal effect of below at that experience, averaged over below-floor rows; delta-method SE)
        Hi_cov = None
        rows_b = sel & below
        for nm_q, qq in (("p10", 10), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90)):
            ev = np.nanpercentile(e_raw[sel], qq) - mu
            Xb = X[rows_b].copy()
            Xb[:, 2] = ev
            Xb[:, 4] = ev
            X0 = Xb.copy()
            X0[:, 1] = 0
            X0[:, 4] = 0
            lp = ov.logit(p[rows_b])
            p1, p0_ = ov.sig(lp + Xb @ w), ov.sig(lp + X0 @ w)
            eff = float(100 * (p0_ - p1).mean())         # positive = below-floor teams do worse
            gb = (100 * ((p0_ * (1 - p0_))[:, None] * X0 - (p1 * (1 - p1))[:, None] * Xb)).mean(0)
            # covariance from the same sandwich as ov.glm
            if Hi_cov is None:
                pp = ov.sig(ov.logit(p[sel]) + X[sel] @ w)
                Hi = np.linalg.inv((X[sel] * (pp * (1 - pp))[:, None]).T @ X[sel])
                sc = X[sel] * (y[sel] - pp)[:, None]
                u = np.unique(gid[sel], return_inverse=True)[1]
                S2 = np.zeros((u.max() + 1, X.shape[1]))
                np.add.at(S2, u, sc)
                Hi_cov = Hi @ (S2.T @ S2) @ Hi
            qv = float(np.nanpercentile(e_raw[sel], qq))
            out[f"below_shortfall_pts_at_exp_{nm_q}"] = [eff, float(np.sqrt(gb @ Hi_cov @ gb)),
                                                          float(np.expm1(qv)) if var == "mean_log_n_hero" else qv]
        return out
    lv_sel = keep & full
    res["level_glm"] = {"experience": level_glm(lv_sel, False),
                        "experience_and_mmr": level_glm(lv_sel & mmr_full, True),
                        "hero_level": level_glm(lv_sel & np.isfinite(feats["mean_hero_level"]), False, "mean_hero_level"),
                        "hero_level_and_mmr": level_glm(lv_sel & mmr_full & np.isfinite(feats["mean_hero_level"]), True,
                                                        "mean_hero_level")}

    # paper-style pooled numbers (incl. top decile within fine bins) inside experience strata
    pooled = {}
    for name in ("mean_log_n_hero_Q1 (least experienced quarter)", "mean_log_n_hero_below_median",
                 "mean_log_n_hero_above_median", "team_median_prior_games_le_5", "at_least_2_slots_zero_prior_games",
                 "mean_hero_level_Q1", "two_plus_slots_hero_level_lt10"):
        s = keep & full & defs[name]
        P = ov.pooled(y[s], p[s], b[s], own[s], opp[s], gid[s])
        pooled[name] = {"below_top_decile_overval": P["below_floor"]["top_decile"]["overval_p_minus_y"],
                        "in_top_decile_overval": P["in_support"]["top_decile"]["overval_p_minus_y"],
                        "topdec_overval_diff": P["topdec_overval_diff_below_minus_in"],
                        "overval_diff": P["overval_diff_below_minus_in"],
                        "below_overval": P["below_floor"]["overval_p_minus_y"],
                        "in_overval": P["in_support"]["overval_p_minus_y"]}
    s = keep & full
    P = ov.pooled(y[s], p[s], b[s], own[s], opp[s], gid[s])
    pooled["all"] = {"below_top_decile_overval": P["below_floor"]["top_decile"]["overval_p_minus_y"],
                     "in_top_decile_overval": P["in_support"]["top_decile"]["overval_p_minus_y"],
                     "topdec_overval_diff": P["topdec_overval_diff_below_minus_in"],
                     "overval_diff": P["overval_diff_below_minus_in"],
                     "below_overval": P["below_floor"]["overval_p_minus_y"], "in_overval": P["in_support"]["overval_p_minus_y"]}
    res["pooled_in_strata"] = pooled
    json.dump(res, open(os.path.join(OUT, "specialist.json"), "w"), indent=1)
    report(res)
    print(f"done ({time.time() - t0:.0f}s)", flush=True)


def fb(x, d=2):
    return f"{x[0]:.{d}f} ± {x[1]:.{d}f}"


def report(res):
    R = res["reproduce"]
    L = ["# Specialist check: calibration by support, controlling for hero experience", "",
         f"Generated by `specialist_check.py`. {res['games']:,} NODRIFT post-snapshot games, agent leaf, main-effects "
         f"baseline; team rows with the opponent on support (min3 ≥ {FLOOR}); SE clustered by game. Experience = games the "
         "player had played on that hero strictly before the game, in the local replay store (ranked + QM, dated); "
         "hero level = in-replay hero level (capped at 20).", "",
         f"Coverage: {json.dumps(res['coverage'])}", "",
         f"Reproduced split (all rows): beta below {fb(R['below']['beta'])}, in {fb(R['in']['beta'])}, "
         f"diff {fb(R['beta_diff'])}", "",
         "## Are rare-team players more experienced on their heroes?", "",
         "| measure | below floor | in support | diff |", "|---|---|---|---|"]
    for k, v in res["experience_below_vs_in"].items():
        if "diff" in v:
            L.append(f"| {k} | {v['below'][0]:.3f} | {v['in'][0]:.3f} | {v['diff'][0]:+.3f} ± {v['diff'][1]:.3f} |")
        else:
            L.append(f"| {k} | {v['below']:.1f} | {v['in']:.1f} | |")
    L += ["", "By min3 bin:", "", "| min3 | n | team median prior games | mean log(1+n) | zero-count slots | share ≤2 | hero level | share of games on hero | MMR |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in res["experience_by_min3_bin"]:
        L.append(f"| {r['min3_lo']}–{r['min3_hi'] or '∞'} | {r['n']:,} | {r['med_n_hero'][0]:.1f} | {r['mean_log_n_hero'][0]:.2f} | "
                 f"{r['zero_slots'][0]:.2f} | {r['share_le2'][0]:.2f} | {r['mean_hero_level'][0]:.1f} | {r['share_on_hero'][0]:.3f} | "
                 f"{r['mmr_mean'][0]:.0f} |")
    L += ["", "## beta below vs in support within experience strata", "",
          "| stratum | n below | beta below | n in | beta in | diff (below − in) | overval below − in (pts) |", "|---|---|---|---|---|---|---|"]
    for k, r in res["strata"].items():
        L.append(f"| {k} | {r['below']['n']:,} | {fb(r['below']['beta'])} | {r['in']['n']:,} | {fb(r['in']['beta'])} | "
                 f"{r['beta_diff'][0]:+.2f} ± {r['beta_diff'][1]:.2f} | {r['overval_diff_pts'][0]:+.2f} ± {r['overval_diff_pts'][1]:.2f} |")
    L += ["", "## One GLM with experience (and MMR) controls", ""]
    for k in ("experience", "experience_and_mmr"):
        L.append(f"**{k}** (n {res['controlled_glm'][k]['n']:,}): " +
                 ", ".join(f"{nm} {fb(v)}" for nm, v in res["controlled_glm"][k].items() if nm != "n"))
        L.append("")
    r = res["controlled_glm"]["no_controls_mmr_rows"]
    L.append(f"Same MMR-complete rows, no controls: beta below {fb(r['below']['beta'])}, in {fb(r['in']['beta'])}, diff {fb(r['beta_diff'])}")
    L += ["", "## Level: below-floor shortfall against the model's own claim p, at fixed experience", "",
          "Positive = below-floor teams win less often than p, beyond in-support teams at the same team experience "
          "(mean log(1+prior games on hero), or mean hero level for the hero_level rows); the bracketed number is that quantile in "
          "games (geometric-mean prior games) or in hero level.", ""]
    for k, r in res["level_glm"].items():
        L.append(f"**{k}** (n {r['n']:,}): below {fb(r['below'], 3)}, below×exp {fb(r['below_x_exp'], 3)}, exp {fb(r['exp'], 3)}")
        for nm, v in r.items():
            if nm.startswith("below_shortfall"):
                L.append(f"- {nm}: {v[0]:+.2f} ± {v[1]:.2f} pts (at {v[2]:.1f})")
        L.append("")
    L += ["## Paper-style overvaluation (p − y, points) inside strata, incl. top decile of claimed interaction", "",
          "| stratum | below overval | in overval | diff | top-decile below | top-decile in | top-decile diff |", "|---|---|---|---|---|---|---|"]
    for k, r in res["pooled_in_strata"].items():
        L.append(f"| {k} | {fb(r['below_overval'])} | {fb(r['in_overval'])} | {r['overval_diff'][0]:+.2f} ± {r['overval_diff'][1]:.2f} | "
                 f"{fb(r['below_top_decile_overval'])} | {fb(r['in_top_decile_overval'])} | {r['topdec_overval_diff'][0]:+.2f} ± {r['topdec_overval_diff'][1]:.2f} |")
    open(os.path.join(OUT, "SPECIALIST.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    {"extract": extract, "analyze": analyze}[sys.argv[1]]()
