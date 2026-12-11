#!/usr/bin/env python
"""Phase 3, step 3.4 - classifier two-sample tests (C2ST) and the per-class generator gate (RO1).

Question (RQ1, part 1): can a classifier tell generated windows from real ones? For every class
and every generator, real held-out windows are pitted against the generator's synthetic windows
and a classifier is trained to separate them; its out-of-fold AUC is the C2ST statistic
(0.5 = indistinguishable, 1.0 = perfectly separable). Two classifiers, as fixed in the design:
  generic         gradient boosting on the raw window (360 register values)
  physics-aware   gradient boosting on 17 per-window physics features: rate residuals of both
                  tanks (SD, mean, max |.|, lag-1 and lag-2 autocorrelation), level-versus-flow
                  offsets (mean, SD), inflow-versus-pump violations, pump duty and switches
Real windows: the validation split, as used during training for the fingerprint (no tuning was
done on it); the test split is kept for step 3.6 except for one control below. Up to 2,000 real
windows per class (seeded) against the generator's 2,000.

Folds and uncertainty: windows from one run overlap and are correlated, so cross-validation is
StratifiedGroupKFold (5 folds) with each real run one group (each synthetic window its own), and
the 95 % CI of the AUC is a cluster bootstrap (real runs and synthetic windows resampled, 1,000
times). A generator PASSES the C2ST for a class and classifier if the CI's lower bound is <= 0.5.
The one-sided binomial test of out-of-fold accuracy against 0.5 is also reported (it ignores the
run correlation, so it overstates significance).

Control: real validation windows against real test windows (different runs, same class), with
the same classifiers - shows what AUC two samples of real data give under this protocol.

Gate (fixed before this script was run on corpus v1): for each class, among the carried-forward
generators (--gate, default wgan and tabddpm-skip), the one with the lower physics-aware AUC is
selected; ties (equal to 3 decimals, e.g. both 1.000) broken by the generic AUC (3 decimals),
then by the mean physics-feature separation (mean over the 17 features of |univariate AUC - 0.5|,
a graded measure that still ranks generators when both classifiers saturate). The selection made
on the full models applies to every LOAO fold. The published TabDDPM is tested, not gated.

Also reported: the physics features that separate best (univariate AUC, top 3 per class), and,
per continuous channel, the share of synthetic values sitting exactly at the real training
range's per-feature minimum or maximum (where clamped out-of-range values end up).

    python scripts/phase3_c2st.py                  # all generators, MLflow + reports/phase3_c2st.json
"""
from __future__ import annotations

import argparse
import json
import warnings
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_windows import CHANNELS, CLASSES, CLPM_TO_M3S, build_windows  # noqa: E402

DEFAULT_GENERATORS = (
    "wgan=models/phase3/wgan/wgan_full_s20261117",
    "tabddpm-skip=models/phase3/tabddpm/tabddpm-skip_full_s20261117",
    "tabddpm=models/phase3/tabddpm/tabddpm_full_s20261117",
)
PHYS_NAMES = ("res1_sd", "res1_mean", "res1_maxabs", "res1_acf1", "res1_acf2",
              "res2_sd", "res2_mean", "res2_maxabs", "res2_acf1", "res2_acf2",
              "a1_mean", "a1_sd", "a2_mean", "a2_sd", "x_frac", "pump_duty", "pump_switches")
CONTINUOUS = (0, 1, 3, 4)                         # h1, h2, q12, q_out


def physics_features(X: np.ndarray, plant: dict, mask_pad: int = 1) -> np.ndarray:
    """Per-window physics features (N, 17), same residual definitions as window_stats."""
    X = X.astype(np.float64)
    h1, h2, qin, q12, qout, pump = (X[:, i] for i in range(6))
    A1, A2, g = float(plant["A1"]), float(plant["A2"]), float(plant["g"])
    k = 1000.0 * CLPM_TO_M3S
    r1 = 0.5 * (h1[:, 2:] - h1[:, :-2]) - k * (qin[:, 1:-1] - q12[:, 1:-1]) / A1
    r2 = 0.5 * (h2[:, 2:] - h2[:, :-2]) - k * (q12[:, 1:-1] - qout[:, 1:-1]) / A2
    p = (pump > 0.5).astype(float)
    chg = np.zeros_like(p, bool)
    chg[:, 1:] = np.diff(p, axis=1) != 0
    sw = chg.copy()
    for s in range(1, mask_pad + 2):
        sw[:, :-s] |= chg[:, s:]
    for s in range(1, mask_pad + 1):
        sw[:, s:] |= chg[:, :-s]
    m = sw[:, 1:-1]
    r1, r2 = np.where(m, np.nan, r1), np.where(m, np.nan, r2)

    def acf(r, lag):
        a, b = r[:, :-lag], r[:, lag:]
        ok = np.isfinite(a) & np.isfinite(b)
        mu = np.nanmean(r, axis=1, keepdims=True)
        a0, b0 = np.where(ok, a - mu, 0.0), np.where(ok, b - mu, 0.0)
        den = np.sqrt((a0 ** 2).sum(1) * (b0 ** 2).sum(1))
        return np.where(den > 0, (a0 * b0).sum(1) / np.where(den > 0, den, 1), 0.0)

    def stats(r):
        with np.errstate(all="ignore"):
            sd, mu, mx = np.nanstd(r, axis=1), np.nanmean(r, axis=1), np.nanmax(np.abs(r), axis=1)
        return [np.nan_to_num(v) for v in (sd, mu, mx)] + [acf(r, 1), acf(r, 2)]

    lev = lambda q, cv: ((q * CLPM_TO_M3S) / (cv * math.sqrt(2 * g))) ** 2 * 1000.0
    a1 = h1 - lev(q12, float(plant["Cv12"]))
    a2 = h2 - lev(qout, float(plant["Cv2o"]))
    qp = float(plant["Qpump"]) / CLPM_TO_M3S
    xbad = (np.abs(qin - qp * p) > 0.5) & ~sw
    F = stats(r1) + stats(r2) + [a1.mean(1), a1.std(1), a2.mean(1), a2.std(1),
                                 xbad.mean(1), p.mean(1), chg.sum(1).astype(float)]
    return np.stack(F, axis=1)


def auc(y, s):
    """AUC by the rank-sum (Mann-Whitney) formula, ties averaged."""
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def c2st(F, y, groups, seed, n_boot=1000):
    """Out-of-fold C2ST. y = 1 synthetic / 0 real. Returns AUC, cluster-bootstrap CI, accuracy, p."""
    n_g = min(len(np.unique(groups[y == 0])), len(np.unique(groups[y == 1])))
    cv = StratifiedGroupKFold(n_splits=max(2, min(5, n_g)), shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in cv.split(F, y, groups):
        if len(te) == 0 or len(np.unique(y[tr])) < 2:
            continue
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
        clf.fit(F[tr], y[tr])
        oof[te] = clf.predict_proba(F[te])[:, 1]
    a = auc(y, oof)
    acc = float(((oof > 0.5) == (y == 1)).mean())
    p = float(binomtest(int(round(acc * len(y))), len(y), 0.5, alternative="greater").pvalue)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ug}
    real_g = np.array([g for g in ug if y[members[g][0]] == 0])
    syn_g = np.array([g for g in ug if y[members[g][0]] == 1])
    boots = []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(real_g, len(real_g)), rng.choice(syn_g, len(syn_g))])
        idx = np.concatenate([members[g] for g in pick])
        boots.append(auc(y[idx], oof[idx]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"auc": a, "ci": [float(lo), float(hi)], "acc": acc, "binom_p": p,
            "pass": bool(lo <= 0.5), "n_real": int((y == 0).sum()), "n_syn": int((y == 1).sum()),
            "real_groups": int(len(real_g))}


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/processed/phase3_corpus_v1")
    ap.add_argument("--config", default="configs/twin.yaml")
    ap.add_argument("--generators", nargs="+", default=list(DEFAULT_GENERATORS), help="name=model_dir")
    ap.add_argument("--gate", default="wgan,tabddpm-skip")
    ap.add_argument("--n-real", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", default="reports/phase3_c2st.json")
    ap.add_argument("--mlflow-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    ap.add_argument("--experiment", default="phase3-generative")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    t_start = time.time()
    warnings.filterwarnings("ignore", category=RuntimeWarning)     # nan-statistics of fully masked windows

    plant = yaml.safe_load(open(a.config))["plant"]
    gens = dict(s.split("=", 1) for s in a.generators)
    gate = [g for g in a.gate.split(",") if g]
    for g in gate:
        if g not in gens:
            ap.error(f"gate generator {g} not in --generators")
    syn = {}
    for name, d in gens.items():
        z = np.load(Path(d) / "synthetic.npz")
        syn[name] = (z["X"], z["y"])
    va = build_windows(a.corpus, splits=("val",), max_per_class=a.n_real, seed=a.seed)
    te = build_windows(a.corpus, splits=("test",), max_per_class=a.n_real, seed=a.seed + 1)
    tr = build_windows(a.corpus, splits=("train",), max_per_class=8000, seed=a.seed)
    lo_tr, hi_tr = tr["X"].min(axis=0), tr["X"].max(axis=0)          # per-feature training range
    classes = [c for c in range(len(CLASSES)) if (va["y"] == c).any()]
    print(f"real validation windows: " + "  ".join(f"{k} {v}" for k, v in va["counts"].items()))
    print(f"generators: " + ", ".join(f"{n} ({len(v[1])} windows)" for n, v in syn.items()) + f"; gate among {gate}")

    def run_pair(Xr, gr, Xs, gs, cls_seed):
        y = np.r_[np.zeros(len(Xr)), np.ones(len(Xs))].astype(int)
        groups = np.r_[gr, gs]
        out = {}
        X = np.concatenate([Xr, Xs])
        out["generic"] = c2st(X.reshape(len(X), -1).astype(np.float32), y, groups, cls_seed, a.boot)
        P = physics_features(X, plant)
        out["physics"] = c2st(P, y, groups, cls_seed, a.boot)
        uni = {n: auc(y, P[:, i]) for i, n in enumerate(PHYS_NAMES)}
        out["top_features"] = sorted(([n, round(v, 3)] for n, v in uni.items()),
                                     key=lambda kv: -abs(kv[1] - 0.5))[:3]
        out["feature_separation"] = float(np.nanmean([abs(v - 0.5) for v in uni.values()]))
        return out

    results = {"control_val_vs_test": {}, "generators": {n: {} for n in syn}}
    for c in classes:
        cname = CLASSES[c]
        Xr, gr = va["X"][va["y"] == c], va["run_id"][va["y"] == c]
        Xt, gt = te["X"][te["y"] == c], te["run_id"][te["y"] == c]
        res = run_pair(Xr, gr, Xt, gt + 10_000_000, a.seed + c)     # test runs as the "other" sample
        results["control_val_vs_test"][cname] = {k: v for k, v in res.items() if k != "top_features"}
        for name, (Xs_all, ys_all) in syn.items():
            Xs = Xs_all[ys_all == c]
            if len(Xs) == 0:
                continue
            gs = -1 - np.arange(len(Xs))
            r = run_pair(Xr, gr, Xs, gs, a.seed + c)
            ext = {}
            for ch in CONTINUOUS:
                at = (Xs[:, ch, :] == lo_tr[ch][None, :]) | (Xs[:, ch, :] == hi_tr[ch][None, :])
                ext[CHANNELS[ch]] = round(float(at.mean()), 4)
            r["at_train_extreme"] = ext
            results["generators"][name][cname] = r
        print(f"  {cname} done ({(time.time() - t_start) / 60:.1f} min)", flush=True)

    gate_choice = {}
    for c in classes:
        cname = CLASSES[c]
        cand = [(round(results["generators"][g][cname]["physics"]["auc"], 3),
                 round(results["generators"][g][cname]["generic"]["auc"], 3),
                 results["generators"][g][cname]["feature_separation"], g)
                for g in gate if cname in results["generators"][g]]
        gate_choice[cname] = min(cand)[-1] if cand else None
    results["gate"] = gate_choice

    def f(r):
        return f"{r['auc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]{' PASS' if r['pass'] else ''}"
    print("\nC2ST out-of-fold AUC [95 % cluster-bootstrap CI]; PASS = CI lower bound <= 0.5")
    for kind in ("generic", "physics"):
        print(f"\n  {kind} classifier")
        names = ["real val vs real test"] + list(syn)
        print(f"  {'class':<12}" + "".join(f"{n:>32}" for n in names))
        for c in classes:
            cname = CLASSES[c]
            row = [f(results["control_val_vs_test"][cname][kind])]
            row += [f(results["generators"][n][cname][kind]) if cname in results["generators"][n] else "-" for n in syn]
            print(f"  {cname:<12}" + "".join(f"{v:>32}" for v in row))
    print("\n  most separating physics features (univariate AUC), per generator")
    for n in syn:
        for c in classes:
            cname = CLASSES[c]
            if cname in results["generators"][n]:
                r = results["generators"][n][cname]
                print(f"  {n:<14}{cname:<12}sep {r['feature_separation']:.3f}  " + "  ".join(f"{k} {v}" for k, v in r["top_features"])
                      + "   at train extreme: " + " ".join(f"{k.split('_')[0]} {v}" for k, v in r["at_train_extreme"].items()))
    print("\n  gate (lower physics-aware AUC): " + ", ".join(f"{k} -> {v}" for k, v in gate_choice.items()))

    meta = {"step": "phase3 3.4 C2ST", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_head": git_head(), "generator_dirs": gens, "gate_among": gate, "seed": a.seed, "n_boot": a.boot,
            "real_val_counts": va["counts"], "real_test_counts": te["counts"], "physics_features": PHYS_NAMES,
            "minutes": round((time.time() - t_start) / 60, 2), **results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(meta, indent=2, default=float))
    if not a.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(a.mlflow_uri)
        mlflow.set_experiment(a.experiment)
        with mlflow.start_run(run_name=f"c2st_full_s{a.seed}") as run:
            mlflow.set_tags({"phase": "3", "step": "3.4", "model": "c2st"})
            mlflow.log_params({"generators": ",".join(gens), "gate_among": a.gate, "seed": a.seed,
                               "n_boot": a.boot, "git_head": git_head()})
            for n in syn:
                for cname, r in results["generators"][n].items():
                    mlflow.log_metrics({f"{n}_{cname}_generic_auc": r["generic"]["auc"],
                                        f"{n}_{cname}_physics_auc": r["physics"]["auc"]})
            for cname, r in results["control_val_vs_test"].items():
                mlflow.log_metrics({f"control_{cname}_generic_auc": r["generic"]["auc"],
                                    f"control_{cname}_physics_auc": r["physics"]["auc"]})
            mlflow.log_artifact(a.out)
            print(f"\nMLflow run {run.info.run_id} ({a.experiment})")
    print(f"wrote {a.out}; {meta['minutes']:.1f} min")


if __name__ == "__main__":
    main()
