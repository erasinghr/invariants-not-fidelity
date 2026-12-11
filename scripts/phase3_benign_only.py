#!/usr/bin/env python3
"""Paper 3 addition (9 Dec 2026): benign-only detectors on the 17 physics features.

Designed after all Phase 3 simulation results and fixed before its run, in the dated design record of the
Paper 3 additions (Part B; summarised in docs/EXPERIMENT_LOG.md of the public repository). Labelled post hoc
in the paper, because it was designed after the earlier results.

Detectors, trained on benign windows only (the benign class of build_windows(corpus v1, train split,
all seven families, <= 8,000 windows, seed 20261117)):
  iforest  Isolation Forest, 200 trees, seeds 20261123-20261127; score = -score_samples
  mahal    Mahalanobis distance, features standardised by training median and IQR, Ledoit-Wolf covariance
Threshold: one false-alarm episode per 24 h on the 100 simulated null days, Phase 2 episode rule
(exactly as for every arm of phase3_loao.py). False alarms checked on the 4 test benign days and the
released testbed day. Evaluated on the val + test runs of every family (corpus v1) and every prospective
type (pz1). A benign-only detector withholds nothing, so the same runs serve LOAO, D1 and D2.

Implementation detail (needed, not a design choice): the physics features are NaN in fully masked
windows; Isolation Forest and Ledoit-Wolf cannot take NaN, so NaN is replaced by the training median.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase2_detector import poisson_ci, solve  # noqa: E402
from phase3_loao import (WARM, benign_days, eval_runs, fa_episodes, features, git_head,  # noqa: E402
                         null_blocks, null_features, real_day)
from phase3_windows import ATTACK_FAMILIES, build_windows  # noqa: E402


def score_runs(score, thr, runs):
    out = []
    for r in runs:
        al = score(r["F"]) > thr
        post = np.flatnonzero(al & (r["t_end"] >= r["i0"]))
        d = float(r["t_end"][post[0]] - r["i0"]) if len(post) else math.inf
        out.append({"det": math.isfinite(d), "bh": d < r["harm_s"], "delay": d,
                    "pre": bool((al & (r["t_end"] >= WARM) & (r["t_end"] < r["i0"])).any())})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/processed/phase3_corpus_v1")
    ap.add_argument("--pz-corpus", default="data/processed/phase3_corpus_pz1")
    ap.add_argument("--real", default="data/processed/baseline_v1.parquet")
    ap.add_argument("--config", default="configs/twin.yaml")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--far-per-day", type=float, default=1.0)
    ap.add_argument("--null-days", type=int, default=100)
    ap.add_argument("--null-seed", type=int, default=20261123)
    ap.add_argument("--null-batch", type=int, default=25)
    ap.add_argument("--null-cache", default="data/processed/phase3_loao_null_s20261123.npz")
    ap.add_argument("--out", default="reports/phase3_benign_only.json")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    cfg = yaml.safe_load(open(a.config))
    plant = cfg["plant"]
    seeds = [a.seed + i for i in range(a.seeds)]

    null = null_features(a, cfg, plant)
    ev = eval_runs(Path(a.corpus), plant, a.stride)["runs"] + eval_runs(Path(a.pz_corpus), plant, a.stride)["runs"]
    ben = benign_days(Path(a.corpus), plant, a.stride)
    real = real_day(Path(a.real), plant, a.stride)
    base = build_windows(Path(a.corpus), splits=("train",), families=ATTACK_FAMILIES, include_benign=True,
                         max_per_class=8000, seed=20261117)
    Fb = features(base["X"][base["y"] == 0], plant)
    med0 = np.nanmedian(Fb, axis=0)

    def imp(F):
        F = np.array(F, dtype=np.float64, copy=True)
        bad = ~np.isfinite(F)
        F[bad] = np.take(med0, np.nonzero(bad)[1])
        return F

    Fbi = imp(Fb)
    fams = list(dict.fromkeys(r["family"] for r in ev))
    print(f"benign training windows {len(Fb)}; evaluation runs: "
          + "  ".join(f"{f} {sum(r['family'] == f for r in ev)}" for f in fams), flush=True)

    dets = {}
    for seed in seeds:
        ifo = IsolationForest(n_estimators=200, random_state=seed).fit(Fbi)
        dets.setdefault("iforest", []).append(lambda F, m=ifo: -m.score_samples(imp(F)))
    md = np.median(Fbi, axis=0)
    iqr = np.subtract(*np.percentile(Fbi, [75, 25], axis=0))
    iqr[iqr == 0] = 1.0
    lw = LedoitWolf().fit((Fbi - md) / iqr)
    dets["mahal"] = [lambda F: np.sqrt(lw.mahalanobis((imp(F) - md) / iqr))] * len(seeds)

    exp_real = a.far_per_day * real["hours"] / 24
    report = {"step": "P3 addition: benign-only detectors (pre-specified 9 Dec 2026)",
              "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_head": git_head(),
              "seeds": seeds, "n_benign_train": int(len(Fb)), "detectors": {}}
    for name, fns in dets.items():
        store = {f: {"det": [], "bh": [], "pre": [], "delays": []} for f in fams}
        thrs, fa_ben, fa_real = [], [], []
        for fn in fns:
            thr = solve(null_blocks(fn(null["F"]), null), a.far_per_day * a.null_days, False)
            thrs.append(float(thr))
            fa_ben.append(int(sum(fa_episodes(fn(d["F"]), d["t_end"], thr) for d in ben)))
            fa_real.append(int(fa_episodes(fn(real["F"]), real["t_end"], thr)))
            for f in fams:
                rr = [r for r in ev if r["family"] == f]
                sc = score_runs(fn, thr, rr)
                s = store[f]
                s["det"].append([x["det"] for x in sc]); s["bh"].append([x["bh"] for x in sc])
                s["pre"].append([x["pre"] for x in sc]); s["delays"] += [x["delay"] for x in sc if math.isfinite(x["delay"])]
        medfa = int(np.median(fa_real))
        lo, hi = poisson_ci(medfa)
        out = {"threshold_per_seed": thrs, "fa_test_benign_days_per_seed": fa_ben, "fa_real_day_per_seed": fa_real,
               "real_day": {"hours": round(real["hours"], 2), "expected": round(exp_real, 3), "median": medfa,
                            "ci95": [round(lo, 2), round(hi, 2)], "consistent": bool(lo <= exp_real <= hi)},
               "families": {}}
        print(f"\n{name}: FA test benign days {fa_ben}  FA real day {fa_real}", flush=True)
        for f in fams:
            s = store[f]
            det, bh, pre = (np.array(s[k], float) for k in ("det", "bh", "pre"))
            rr = [r for r in ev if r["family"] == f]
            out["families"][f] = {
                "runs": len(rr), "before_harm_rate": round(float(bh.mean()), 4),
                "detected_rate": round(float(det.mean()), 4),
                "median_delay_s": float(np.median(s["delays"])) if s["delays"] else None,
                "pre_onset_fa_share": round(float(pre.mean()), 4),
                "per_run_run_id": [int(r["run_id"]) for r in rr],
                "per_run_before_harm": [round(float(x), 4) for x in bh.mean(axis=0)],
                "per_run_detected": [round(float(x), 4) for x in det.mean(axis=0)]}
            v = out["families"][f]
            print(f"  {f:<14} before harm {v['before_harm_rate']:.3f}  detected {v['detected_rate']:.3f}  "
                  f"median delay {v['median_delay_s']}", flush=True)
        report["detectors"][name] = out
    report["runtime_min"] = round((time.time() - t0) / 60, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, default=float))
    print(f"\nwrote {a.out} ({report['runtime_min']} min)")


if __name__ == "__main__":
    sys.exit(main())
