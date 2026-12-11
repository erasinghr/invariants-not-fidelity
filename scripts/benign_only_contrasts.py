#!/usr/bin/env python3
"""Paired contrasts for Table 8 of Paper 3: invariant_clean against the benign-only detectors.

Reads the per-run outputs of the 9 Dec 2026 runs (same evaluation runs in every file, checked) and writes
reports/hai_p3/sim_benign_only_contrasts.json: per setting and family, the before-harm rates of none,
invariant_clean, Isolation Forest and Mahalanobis, the paired bootstrap of invariant_clean minus each
benign-only detector (2,000 resamples over runs, seed 20261123), and the median delays.

    python scripts/benign_only_contrasts.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--reports", default="reports")
ap.add_argument("--out", default="reports/hai_p3/sim_benign_only_contrasts.json")
a = ap.parse_args()
P = Path(a.reports)
BO = json.load(open(P / "p3add_benign_only.json"))["detectors"]
D1, D2, PZ = (json.load(open(P / f)) for f in ("p3add_D1.json", "p3add_D2.json", "p3add_pz.json"))


def boot(x, y, n=2000, seed=20261123):
    d = np.asarray(x) - np.asarray(y); rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return round(float(d.mean()), 3), [round(float(np.quantile(m, .025)), 3), round(float(np.quantile(m, .975)), 3)]


rows = []


def comp(setting, fam, src, key="per_run_before_harm"):
    bo = {k: BO[k]["families"][fam] for k in ("iforest", "mahal")}
    ref_ids = src["arms"]["none"]["per_run_run_id"]
    for k in bo:
        assert bo[k]["per_run_run_id"] == ref_ids, (setting, fam, k)   # same runs, same order
    ic = src["arms"]["invariant_clean"][key]
    rows.append({"setting": setting, "family": fam, "none": src["arms"]["none"]["before_harm_rate"],
                 "invariant_clean": src["arms"]["invariant_clean"]["before_harm_rate"],
                 "iforest": bo["iforest"]["before_harm_rate"], "mahal": bo["mahal"]["before_harm_rate"],
                 "ic-iforest": boot(ic, bo["iforest"][key]), "ic-mahal": boot(ic, bo["mahal"][key]),
                 "delay_ic": src["arms"]["invariant_clean"]["median_delay_s"], "delay_mahal": bo["mahal"]["median_delay_s"],
                 "delay_iforest": bo["iforest"]["median_delay_s"]})


for f in ("fab_clean", "freeze"):
    comp("D1", f, D1["folds"][f])
for f in ("step", "ramp", "scale", "freeze"):
    comp("D2", f, D2["folds"][f])
for t in ("z1_swat", "z2_wadi", "z3_hai", "z1b_swat_hist"):
    comp("prospective", t, PZ["types"][t])
for r in rows:
    print(f"{r['setting']:<11} {r['family']:<14} none {r['none']:.3f}  invariant_clean {r['invariant_clean']:.3f}  "
          f"iforest {r['iforest']:.3f}  mahal {r['mahal']:.3f}  | ic-iforest {r['ic-iforest']}  ic-mahal {r['ic-mahal']}")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(a.out, "w"), indent=1)
