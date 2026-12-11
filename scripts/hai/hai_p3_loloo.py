"""Leave-one-loop-out test of invariant-guided synthesis on HAI 21.03 (Paper 3, Sections 4.10 and 5.9).

Pre-specified design (fixed 9 Dec 2026 before any HAI sensor value, feature or detector output was examined;
see docs/EXPERIMENT_LOG.md):
  * train1 fits every feature model and supplies benign training windows; train2 sets every threshold;
    train3 and the benign periods of test1-test5 (> 600 s from any attack) are held out for false alarms.
  * Model-free features: analog points (>= 50 distinct values, >= 5 % non-zero first differences in train1),
    ridge residual of each point on its own 5 lags and the other analog points of the same process,
    4 features per point on a 60 s window scored every 10 s.
  * Fold G withholds every attack that touches control loop G; the primary set of fold G is the attacks on G alone.
  * Arms: none, naive, invariant (12,000 windows each), Isolation Forest and Mahalanobis (benign only), oracle.
  * Threshold: 1 false-alarm episode per 24 h on train2 (exponential tail on the top 10 % of 60 s block maxima).
  * H1: CI(invariant - none) > 0, CI(invariant - naive) > 0, and train3 false alarms consistent with the budget
    in every fold (exact Poisson 95 % interval of the median count over seeds contains the expected count).

Post hoc (labelled; fixed after the primary result, before its run), only with --matched-fa:
  detection at the threshold giving at most floor(3.83) = 3 episodes in the benign periods of the test files.
  It reuses the primary run's models (same random streams), so it does not change the primary result.

Usage:
  git clone https://github.com/icsdataset/hai.git     # commit 2a814ce used here; folder hai-21.03
  python scripts/hai/hai_p3_loloo.py --data /path/to/hai/hai-21.03 --out reports/hai_p3 [--matched-fa]

Outputs (in --out): hai_p3_raw.json (per seed), hai_p3_summary.json (primary), hai_p3_matched_fa.json (post hoc).
Runtime: about 13 minutes on 2 CPU cores, including --matched-fa.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import Ridge

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--data", required=True, help="folder hai-21.03 of a clone of github.com/icsdataset/hai")
ap.add_argument("--out", default="reports/hai_p3")
ap.add_argument("--matched-fa", action="store_true", help="also run the post hoc matched false-alarm analysis")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()

# ---------------------------------------------------------------- data
raw = {os.path.basename(f).split(".")[0]: pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.data, "*.csv.gz")))}
assert {"train1", "train2", "train3", "test1", "test2", "test3", "test4", "test5"} <= set(raw), sorted(raw)
POINTS = [c for c in raw["train1"].columns if c not in ("time", "attack", "attack_P1", "attack_P2", "attack_P3")]
print("point columns:", len(POINTS))           # 79 in the files (the documentation states 78)

# ---------------------------------------------------------------- features (train1 only)
X1 = raw["train1"][POINTS]
nuniq = X1.nunique(); nzfrac = (X1.diff().iloc[1:].abs() > 0).mean()
ANALOG = [p for p in POINTS if nuniq[p] >= 50 and nzfrac[p] >= 0.05]
nA = len(ANALOG); PROC = np.array([p.split("_")[0] for p in ANALOG])
print("analog points:", nA)


def qstep(x):
    """quantisation step: 1st percentile of the positive |dx| in train1"""
    d = np.abs(np.diff(x)); d = d[d > 0]
    return float(np.percentile(d, 1)) if len(d) else 1e-6


STEP = np.array([qstep(X1[p].values) for p in ANALOG])
A1 = X1[ANALOG].values.astype(float)
MU = A1.mean(0); SD = A1.std(0); SD[SD == 0] = 1.0
S1 = (A1 - MU) / SD
LAGS = 5
Acoef = np.zeros((LAGS, nA)); Ccoef = np.zeros((nA, nA)); Bint = np.zeros(nA)
T = S1.shape[0]
for p in range(nA):
    others = [q for q in range(nA) if q != p and PROC[q] == PROC[p]]
    cols = [S1[LAGS - k:T - k, p] for k in range(1, LAGS + 1)] + [S1[LAGS:, q] for q in others]
    m = Ridge(alpha=1.0).fit(np.column_stack(cols), S1[LAGS:, p])
    Acoef[:, p] = m.coef_[:LAGS]; Ccoef[others, p] = m.coef_[LAGS:]; Bint[p] = m.intercept_


def residual_series(S):
    T = S.shape[0]; R = np.full_like(S, np.nan)
    pred = Bint + S[LAGS:] @ Ccoef
    for k in range(1, LAGS + 1):
        pred += S[LAGS - k:T - k] * Acoef[k - 1]
    R[LAGS:] = S[LAGS:] - pred
    return R


SIGR = np.nanstd(residual_series(S1), axis=0)
WL = 60; PRE = LAGS


def block_features(B):
    """B: raw blocks (N, 65, nA). Features per point: log10 var(dx)/median, mean z, max |z|, sd z."""
    Xs = (B - MU) / SD
    cur = Xs[:, PRE:, :]
    pred = Bint + np.einsum("ntq,qp->ntp", cur, Ccoef)
    for k in range(1, LAGS + 1):
        pred += Xs[:, PRE - k:PRE - k + WL, :] * Acoef[k - 1]
    z = (cur - pred) / SIGR
    dx = np.diff(B[:, PRE:, :], axis=1)
    v = np.maximum(dx.var(axis=1), FLOOR)
    return np.concatenate([np.log10(v / MEDV), z.mean(1), np.abs(z).max(1), z.std(1)], axis=1)


def blocks(arr, ends):
    idx = np.asarray(ends)[:, None] + np.arange(-(WL + PRE) + 1, 1)[None, :]
    return arr[idx]


ends1 = np.arange(WL + PRE - 1, A1.shape[0], 60)
B1 = blocks(A1, ends1)
FLOOR = STEP ** 2 / 12.0
MEDV = np.maximum(np.median(np.diff(B1[:, PRE:, :], axis=1).var(axis=1), axis=0), FLOOR)
F_train1 = block_features(B1).astype(np.float32)
FEAT, ENDT, ARR = {}, {}, {}
for name, df in raw.items():
    arr = df[ANALOG].values.astype(float); ARR[name] = arr
    ends = np.arange(WL + PRE - 1, arr.shape[0], 10)
    FEAT[name] = np.vstack([block_features(blocks(arr, ends[i:i + 6000])) for i in range(0, len(ends), 6000)]).astype(np.float32)
    ENDT[name] = ends
print(f"features done ({F_train1.shape[1]} per window), t={time.time() - t0:.0f}s", flush=True)

# ---------------------------------------------------------------- attack table (HAI 21.03 technical details, pp. 36-39)
LOOPS = ["P1-PC", "P1-FC", "P1-LC", "P2-SC", "P2-TC", "P3-LC"]
TABLE = {
    "test1": [("A101", {"P1-PC"}), ("A102", {"P1-FC"}), ("A103", {"P1-LC"}), ("A104", {"P2-SC"}), ("A105", {"P2-SC"})],
    "test2": [("A201", {"P2-TC"}), ("A202", {"P1-PC"}), ("A203", {"P1-LC"}), ("A204", {"P1-FC"}), ("A205", {"P1-PC"}),
              ("A206", {"P1-FC"}), ("A207", {"P2-TC"}), ("A208", {"P1-LC"}), ("A209", {"P1-LC"}), ("A210", {"P1-PC"}),
              ("A211", {"P2-SC"}), ("A212", {"P2-SC"}), ("A213", {"P1-LC"}), ("A214", {"P1-PC"}), ("A215", {"P2-SC"}),
              ("A216", {"P1-FC"}), ("A217", {"P2-TC"}), ("A218", {"P1-FC"}), ("A219", {"P3-LC"}), ("A220", {"P3-LC"})],
    "test3": [("A301", {"P1-LC", "P1-FC"}), ("A302", {"P1-PC", "P1-FC"}), ("A303", {"P1-PC", "P1-LC"}), ("A304", {"P2-SC", "P2-TC"}),
              ("A305", {"P2-SC", "P2-TC"}), ("A306", {"P1-PC", "P2-SC"}), ("A307", {"P1-FC", "P2-TC"}), ("A308", {"P1-LC", "P2-SC"})],
    "test4": [("A401", {"P1-PC", "P1-LC"}), ("A402", {"P1-FC", "P3-LC"}), ("A403", {"P1-LC", "P3-LC"}), ("A404", {"P2-SC", "P1-LC"}),
              ("A405", {"P2-SC", "P3-LC"})],
    "test5": [("A501", {"P1-PC", "P2-TC"}), ("A502", {"P1-FC", "P2-SC"}), ("A503", {"P1-LC", "P2-SC"}), ("A504", {"P1-FC", "P3-LC"}),
              ("A505", {"P1-LC", "P2-SC"}), ("A506", {"P2-SC", "P3-LC"}), ("A507", {"P2-SC", "P2-TC"}), ("A508", {"P1-FC", "P1-LC"}),
              ("A509", {"P1-PC"}), ("A510", {"P1-LC"}), ("A511", {"P2-TC", "P3-LC"}), ("A512", {"P1-FC"})],
}
ATT = []
for f, lst in TABLE.items():
    df = raw[f]; att = df["attack"].values.astype(int)
    s_idx = np.flatnonzero(np.diff(np.r_[0, att]) == 1); e_idx = np.flatnonzero(np.diff(np.r_[att, 0]) == -1)
    assert len(s_idx) == len(lst), f
    for (aid, loops), s, e in zip(lst, s_idx, e_idx):
        flags = {pp for pp in ("P1", "P2", "P3") if df[f"attack_{pp}"].values[s:e + 1].max() == 1}
        assert flags == {lp.split("-")[0] for lp in loops}, (aid, flags, loops)   # table agrees with the label columns
        ATT.append(dict(id=aid, file=f, s=int(s), e=int(e), loops=loops))
for x in ATT:   # attack training windows: overlap >= min(30 s, duration)
    ends = ENDT[x["file"]]
    ov = np.minimum(ends, x["e"]) - np.maximum(ends - WL + 1, x["s"]) + 1
    x["widx"] = np.flatnonzero(ov >= min(30, x["e"] - x["s"] + 1))
    x["F"] = FEAT[x["file"]][x["widx"]]
    x["B"] = blocks(ARR[x["file"]], ENDT[x["file"]][x["widx"]])
print("attacks:", len(ATT), {L: sum(1 for x in ATT if x["loops"] == {L}) for L in LOOPS})

# ---------------------------------------------------------------- threshold, alarms, false alarms
BLK = 60


def threshold(score, ends):
    b = ends // BLK
    ub, inv = np.unique(b, return_inverse=True)
    M = np.full(len(ub), -np.inf); np.maximum.at(M, inv, score)
    u = np.quantile(M, 0.90); exc = M[M > u] - u
    beta = exc.mean() if len(exc) and exc.mean() > 0 else 1e-9
    return u + beta * np.log(0.10 * 1440)          # expected exceedance rate 1 per 1440 blocks


def episodes(alarm_blocks_sorted):
    if len(alarm_blocks_sorted) == 0:
        return 0
    return int(1 + np.sum(np.diff(alarm_blocks_sorted) > 1))


DAYS3 = len(raw["train3"]) / 86400.0
BEN_BLOCKS = {}
for f in TABLE:
    n = len(raw[f]); nb = n // BLK; ok = np.ones(nb, bool)
    for x in ATT:
        if x["file"] != f:
            continue
        lo = max(0, (x["s"] - 600) // BLK); hi = min(nb - 1, (x["e"] + 600) // BLK)
        ok[lo:hi + 1] = False
    BEN_BLOCKS[f] = ok
DAYS_TB = sum(v.sum() for v in BEN_BLOCKS.values()) / 1440.0
print(f"held-out benign days: train3 {DAYS3:.2f}, test-file benign {DAYS_TB:.2f}")


def benign_episodes(ab, okmask):
    """episodes among alarmed benign blocks ab (sorted); a gap or a non-benign block between them breaks a run"""
    if len(ab) == 0:
        return 0
    n = 1
    for i in range(len(ab) - 1):
        if ab[i + 1] - ab[i] > 1 or not okmask[ab[i]:ab[i + 1] + 1].all():
            n += 1
    return n


def evaluate(score_fn):
    tau = threshold(score_fn(FEAT["train2"]), ENDT["train2"])
    s3 = score_fn(FEAT["train3"]); fa3 = episodes(np.unique(ENDT["train3"][s3 > tau] // BLK))
    fatb = 0; res = {}
    for f in TABLE:
        sc = score_fn(FEAT[f]); al = sc > tau; ends = ENDT[f]
        ab = np.unique(ends[al] // BLK); ab = ab[ab < len(BEN_BLOCKS[f])]; ab = ab[BEN_BLOCKS[f][ab]]
        fatb += benign_episodes(ab, BEN_BLOCKS[f])
        for x in ATT:
            if x["file"] != f:
                continue
            w = (ends >= x["s"]) & (ends <= x["e"] + 60) & al
            pre = (ends >= x["s"] - 300) & (ends < x["s"]) & al
            det = bool(w.any())
            res[x["id"]] = dict(det=det, delay=float(ends[w][0] - x["s"]) if det else None, pre=bool(pre.any()))
    return dict(tau=float(tau), fa_train3=fa3, fa_testbenign=fatb, att=res)


# post hoc matched false-alarm helpers (used only with --matched-fa)
CAP = int(np.floor(DAYS_TB * 1.0))


def test_scores(score_fn):
    return {f: score_fn(FEAT[f]) for f in TABLE}


def matched_threshold(S):
    """smallest threshold with <= CAP benign episodes in the test files"""
    cand, BM = [], {}
    for f in TABLE:
        b = ENDT[f] // BLK; nb = len(BEN_BLOCKS[f])
        M = np.full(nb + 1, -np.inf); np.maximum.at(M, np.minimum(b, nb), S[f]); M = M[:nb]
        BM[f] = M; cand.append(M[BEN_BLOCKS[f]])
    cand = np.unique(np.concatenate(cand))

    def n_ep(tau):
        return sum(benign_episodes(np.flatnonzero((BM[f] > tau) & BEN_BLOCKS[f]), BEN_BLOCKS[f]) for f in TABLE)
    lo, hi = 0, len(cand) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if n_ep(cand[mid]) <= CAP:
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo]), n_ep(cand[lo])


def detect_at(S, tau, ids):
    out = {}
    for x in ATT:
        if x["id"] not in ids:
            continue
        ends = ENDT[x["file"]]; al = S[x["file"]] > tau
        w = (ends >= x["s"]) & (ends <= x["e"] + 60) & al
        out[x["id"]] = dict(det=bool(w.any()), delay=float(ends[w][0] - x["s"]) if w.any() else None)
    return out


def hgb(seed):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, class_weight="balanced",
                                          early_stopping=False, random_state=seed)


# ---------------------------------------------------------------- augmentation (magnitudes from train1 statistics only)
SIGD = np.std(np.diff(A1, axis=0), axis=0)
SIGR_RAW = SIGR * SD
HALFRANGE = 0.5 * (A1.max(0) - A1.min(0))


def naive_blocks(rng, src, n):
    B = src[rng.integers(0, len(src), n)].copy()
    B += rng.normal(0, 1, B.shape) * STEP
    B *= rng.uniform(0.95, 1.05, (n, 1, 1))
    return B


def invariant_blocks(rng, n):
    """train1 benign windows, each with exactly one violation on one analog point"""
    B = B1[rng.integers(0, len(B1), n)].copy()
    pts = rng.integers(0, nA, n); kinds = rng.integers(0, 4, n)
    L = B.shape[1]
    for i in range(n):
        p = pts[i]; x = B[i, :, p]
        if kinds[i] == 0:      # res_high: added noise
            k = rng.uniform(1, 5); x += rng.normal(0, k * SIGD[p] / np.sqrt(2), L)
        elif kinds[i] == 1:    # res_low: centred moving average, re-quantised
            w = int(rng.integers(5, 16)); h = w // 2
            xp = np.pad(x, (h, w - 1 - h), mode="reflect")
            sm = np.convolve(xp, np.ones(w) / w, mode="valid")
            x[:] = np.round(sm / STEP[p]) * STEP[p]
        elif kinds[i] == 2:    # offset: log-uniform between residual SD and half the train1 range
            lo, hi = max(SIGR_RAW[p], 1e-9), max(HALFRANGE[p], SIGR_RAW[p] * 1.0001)
            d = np.exp(rng.uniform(np.log(lo), np.log(hi))) * rng.choice([-1, 1]); x += d
        else:                  # stuck: value held from a random second onward, >= 10 s
            r = int(rng.integers(PRE, PRE + WL - 10 + 1)); x[r:] = x[r]
    return B, kinds


# ---------------------------------------------------------------- run
SEEDS = [20261209, 20261210, 20261211, 20261212, 20261213]
ARMS = ["none", "naive", "invariant"]
ids_prim = {L: [x["id"] for x in ATT if x["loops"] == {L}] for L in LOOPS}
ids_sec = {L: [x["id"] for x in ATT if L in x["loops"]] for L in LOOPS}
RES = {L: {arm: [] for arm in ARMS} for L in LOOPS}
MATCH = {arm: {} for arm in ["none", "invariant", "iforest", "mahal"]}
for fi, G in enumerate(LOOPS):
    known = [x for x in ATT if not (x["loops"] & {G})]
    Fk = np.vstack([x["F"] for x in known]); Bk = np.vstack([x["B"] for x in known])
    for ai, arm in enumerate(ARMS):
        reps = []
        for seed in (SEEDS if arm != "none" else SEEDS[:1]):
            rng = np.random.default_rng([seed, ai, fi])
            parts = [F_train1, Fk]; ys = [np.zeros(len(F_train1)), np.ones(len(Fk))]
            if arm == "naive":
                Fa = block_features(naive_blocks(rng, Bk, 12000)).astype(np.float32); parts.append(Fa); ys.append(np.ones(len(Fa)))
            if arm == "invariant":
                Ba, _ = invariant_blocks(rng, 12000); Fa = block_features(Ba).astype(np.float32); parts.append(Fa); ys.append(np.ones(len(Fa)))
            m = hgb(seed).fit(np.vstack(parts), np.concatenate(ys))
            r = evaluate(m.decision_function); r["seed"] = seed; r["n_known_windows"] = int(len(Fk))
            RES[G][arm].append(r)
            if a.matched_fa and arm in ("none", "invariant"):
                S = test_scores(m.decision_function); tau, nep = matched_threshold(S)
                reps.append(dict(tau=tau, n_ep=nep, att=detect_at(S, tau, set(ids_prim[G]))))
        if arm == "none":   # deterministic: replicate for the five seeds
            RES[G][arm] = RES[G][arm] * 5
        if a.matched_fa and arm in ("none", "invariant"):
            MATCH[arm][G] = reps * (5 if arm == "none" else 1)
    print(f"fold {G}: known attacks {len(known)} ({len(Fk)} windows), t={time.time() - t0:.0f}s", flush=True)

allids = set(sum(ids_prim.values(), []))
BO = {"iforest": [], "mahal": []}
for seed in SEEDS:
    ifo = IsolationForest(n_estimators=200, random_state=seed).fit(F_train1)
    BO["iforest"].append(evaluate(lambda F: -ifo.score_samples(F)))
    if a.matched_fa:
        S = test_scores(lambda F: -ifo.score_samples(F)); tau, nep = matched_threshold(S)
        MATCH["iforest"].setdefault("all", []).append(dict(tau=tau, n_ep=nep, att=detect_at(S, tau, allids)))
med = np.median(F_train1, 0); iqr = np.subtract(*np.percentile(F_train1, [75, 25], 0)); iqr[iqr == 0] = 1.0
lw = LedoitWolf().fit((F_train1 - med) / iqr)
BO["mahal"] = [evaluate(lambda F: np.sqrt(lw.mahalanobis((F - med) / iqr)))] * 5
if a.matched_fa:
    S = test_scores(lambda F: np.sqrt(lw.mahalanobis((F - med) / iqr))); tau, nep = matched_threshold(S)
    MATCH["mahal"]["all"] = [dict(tau=tau, n_ep=nep, att=detect_at(S, tau, allids))] * 5
ORA = {}
for G in LOOPS:
    prim = [x for x in ATT if x["loops"] == {G}]
    known = [x for x in ATT if not (x["loops"] & {G})]
    for att in prim:
        tr = known + [x for x in prim if x["id"] != att["id"]]
        Fk2 = np.vstack([x["F"] for x in tr])
        m = hgb(SEEDS[0]).fit(np.vstack([F_train1, Fk2]), np.r_[np.zeros(len(F_train1)), np.ones(len(Fk2))])
        ORA[att["id"]] = evaluate(m.decision_function)["att"][att["id"]]
print(f"benign-only and oracle done, t={time.time() - t0:.0f}s", flush=True)
json.dump(dict(RES=RES, BO=BO, ORA=ORA), open(os.path.join(a.out, "hai_p3_raw.json"), "w"))

# ---------------------------------------------------------------- primary analysis
R = json.load(open(os.path.join(a.out, "hai_p3_raw.json")))
RES, BO, ORA = R["RES"], R["BO"], R["ORA"]


def per_attack(runs, ids):
    return np.array([np.mean([r["att"][i]["det"] for r in runs]) for i in ids])


def delays(runs, ids):
    d = [r["att"][i]["delay"] for r in runs for i in ids if r["att"][i]["det"]]
    return float(np.median(d)) if d else None


def boot(x, y, n=2000, seed=20261209):
    """paired cluster bootstrap over attacks: mean difference and 95 % interval"""
    d = x - y; rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return round(float(d.mean()), 3), [round(float(np.quantile(m, .025)), 3), round(float(np.quantile(m, .975)), 3)]


def pois_ci(k):
    lo = chi2.ppf(0.025, 2 * k) / 2 if k > 0 else 0.0; hi = chi2.ppf(0.975, 2 * k + 2) / 2
    return round(float(lo), 2), round(float(hi), 2)


arms_all = ["none", "naive", "invariant", "iforest", "mahal", "oracle"]
pooled = {arm: [] for arm in arms_all}; table = {}
for L in LOOPS:
    ids = ids_prim[L]; row = {}
    for arm in ["none", "naive", "invariant"]:
        v = per_attack(RES[L][arm], ids); pooled[arm].append(v)
        row[arm] = dict(det=round(float(v.mean()), 3), delay=delays(RES[L][arm], ids),
                        sec=round(float(per_attack(RES[L][arm], ids_sec[L]).mean()), 3))
    for arm in ["iforest", "mahal"]:
        v = per_attack(BO[arm], ids); pooled[arm].append(v)
        row[arm] = dict(det=round(float(v.mean()), 3), delay=delays(BO[arm], ids),
                        sec=round(float(per_attack(BO[arm], ids_sec[L]).mean()), 3))
    v = np.array([float(ORA[i]["det"]) for i in ids]); pooled["oracle"].append(v)
    row["oracle"] = dict(det=round(float(v.mean()), 3), delay=None, sec=None)
    table[L] = row
P = {arm: np.concatenate(v) for arm, v in pooled.items()}
C = {k: boot(P[x], P[y]) for k, (x, y) in {
    "invariant-none": ("invariant", "none"), "invariant-naive": ("invariant", "naive"), "naive-none": ("naive", "none"),
    "invariant-iforest": ("invariant", "iforest"), "invariant-mahal": ("invariant", "mahal"),
    "iforest-none": ("iforest", "none"), "mahal-none": ("mahal", "none"), "oracle-none": ("oracle", "none")}.items()}
FA = {}
for arm in ["none", "naive", "invariant"]:
    for L in LOOPS:
        FA[(arm, L)] = ([r["fa_train3"] for r in RES[L][arm]], [r["fa_testbenign"] for r in RES[L][arm]])


def consistent(k):
    lo, hi = pois_ci(k); return lo <= DAYS3 <= hi


inv_cons = all(consistent(int(np.median(FA[("invariant", L)][0]))) for L in LOOPS)
H1 = (C["invariant-none"][1][0] > 0) and (C["invariant-naive"][1][0] > 0) and inv_cons
pre = {arm: np.mean([r["att"][i]["pre"] for L in LOOPS for r in (RES[L][arm] if arm in ("none", "naive", "invariant") else BO[arm])
                     for i in ids_prim[L]]) for arm in ["none", "naive", "invariant", "iforest", "mahal"]}
summary = dict(table=table, pooled={arm: round(float(P[arm].mean()), 3) for arm in arms_all}, contrasts=C, H1=bool(H1),
               days_train3=DAYS3, days_testbenign=DAYS_TB, analog_points=ANALOG,
               per_attack={arm: dict(zip([i for L in LOOPS for i in ids_prim[L]], map(float, P[arm]))) for arm in arms_all},
               fa={f"{arm}|{L}": FA[(arm, L)] for (arm, L) in FA},
               fa_benign_only={arm: ([r["fa_train3"] for r in BO[arm]], [r["fa_testbenign"] for r in BO[arm]]) for arm in ["iforest", "mahal"]},
               pre_onset=pre)
json.dump(summary, open(os.path.join(a.out, "hai_p3_summary.json"), "w"), indent=1, default=float)
print("pooled detection (28 primary attacks):", summary["pooled"])
print("H1 (pre-specified):", "met" if H1 else "NOT met", "| invariant train3 FA medians by fold:",
      [int(np.median(FA[("invariant", L)][0])) for L in LOOPS], f"(expected {DAYS3:.2f})")

# ---------------------------------------------------------------- post hoc: matched false-alarm rate
if a.matched_fa:
    def pa(arm):
        v = []
        for L in LOOPS:
            reps = MATCH[arm][L] if L in MATCH[arm] else MATCH[arm]["all"]
            v += [np.mean([r["att"][i]["det"] for r in reps]) for i in ids_prim[L]]
        return np.array(v)
    PM = {arm: pa(arm) for arm in MATCH}
    CM = {k: boot(PM[x], PM[y]) for k, (x, y) in {
        "invariant-none": ("invariant", "none"), "invariant-iforest": ("invariant", "iforest"),
        "invariant-mahal": ("invariant", "mahal"), "mahal-iforest": ("mahal", "iforest"), "mahal-none": ("mahal", "none")}.items()}
    dl = {}
    for arm in MATCH:
        d = [r["att"][i]["delay"] for L in MATCH[arm] for r in MATCH[arm][L] for i in r["att"]
             if r["att"][i]["det"] and (L == "all" or i in ids_prim[L])]
        dl[arm] = float(np.median(d)) if d else None
    json.dump(dict(cap=CAP, days=DAYS_TB, pooled={arm: float(v.mean()) for arm, v in PM.items()}, contrasts=CM, delays=dl,
                   per_attack={arm: dict(zip([i for L in LOOPS for i in ids_prim[L]], map(float, v))) for arm, v in PM.items()}),
              open(os.path.join(a.out, "hai_p3_matched_fa.json"), "w"), indent=1)
    print(f"post hoc, matched false alarms (<= {CAP} episodes in {DAYS_TB:.2f} benign test days):",
          {arm: round(float(v.mean()), 3) for arm, v in PM.items()})
print(f"done, t={time.time() - t0:.0f}s")
