#!/usr/bin/env python
"""Phase 3 - 60 s telemetry windows cut from corpus v1, shared by the generators (3.2-3.5)
and the leave-one-attack-out detector (3.6).

A window is 60 consecutive 1 Hz samples of the six telemetry channels, as integer registers:
    h1_mm, h2_mm, q_in_clpm, q12_clpm, q_out_clpm, pump
Labels are families (CLASSES). An attack run contributes windows that start at or after its
onset (the attack is active throughout the window) with label = its family, and - optionally -
windows that end before its onset with label "benign". Benign days contribute benign windows.
Windows are taken only from runs of the requested splits, so a split never leaks into another.

Also here: the physics fingerprint of a set of windows (window_stats), used to compare
generated windows with real ones. It mirrors the Phase 2 detector's components in a form
computable on a single window: rate residual dispersion and lag-2 autocorrelation (C/M, V/P),
level-versus-flow offset (T), and inflow-versus-pump consistency (X).

    python scripts/phase3_windows.py              # print window counts per split and class
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CHANNELS = ("h1_mm", "h2_mm", "q_in_clpm", "q12_clpm", "q_out_clpm", "pump")
CLASSES = ("benign", "step", "ramp", "fab_clean", "fab_matched", "freeze", "scale", "replay")
ATTACK_FAMILIES = CLASSES[1:]
WIN = 60
CLPM_TO_M3S = 1e-5 / 60.0           # cL/min -> m^3/s


def _runs_and_arrays(corpus: Path, runs: pd.DataFrame) -> dict[int, np.ndarray]:
    """{run_id: (T, 6) int16 array} for the given runs."""
    ids = [int(x) for x in runs["run_id"]]
    if not ids:
        return {}
    tel = pd.read_parquet(corpus / "telemetry.parquet", columns=["run_id", "t", *CHANNELS],
                          filters=[("run_id", "in", ids)])
    tel = tel.sort_values(["run_id", "t"], kind="stable")
    rid = tel["run_id"].to_numpy()
    data = tel[list(CHANNELS)].to_numpy(np.int16)
    cuts = np.flatnonzero(np.diff(rid)) + 1
    out = {}
    for seg_ids, seg in zip(np.split(rid, cuts), np.split(data, cuts)):
        out[int(seg_ids[0])] = seg
    return out


def build_windows(corpus: str | Path = "data/processed/phase3_corpus_v1", splits=("train",),
                  families=ATTACK_FAMILIES, include_benign: bool = True, pre_onset_benign: bool = True,
                  stride_attack: int = 30, stride_benign: int = 60, max_per_class: int | None = 8000,
                  seed: int = 0) -> dict:
    """Windows of the requested splits. Returns dict with
    X (N, 6, 60) int16, y (N,) int64 index into CLASSES, run_id (N,), t0 (N,) and counts."""
    corpus = Path(corpus)
    runs = pd.read_parquet(corpus / "runs.parquet")
    runs = runs[runs["split"].isin(list(splits))]
    att = runs[(runs["kind"] == "attack") & runs["family"].isin(list(families))]
    ben = runs[runs["kind"] == "benign"] if include_benign else runs.iloc[0:0]
    arrays = _runs_and_arrays(corpus, pd.concat([att, ben]))
    X, y, rid, t0s = [], [], [], []

    def take(a, starts, label, run_id):
        for s in starts:
            X.append(a[s:s + WIN].T)
            y.append(label)
            rid.append(run_id)
            t0s.append(s)

    for _, r in att.iterrows():
        a = arrays[int(r["run_id"])]
        i0 = int(math.ceil(float(r["onset_s"])))
        take(a, range(i0, len(a) - WIN + 1, stride_attack), CLASSES.index(r["family"]), int(r["run_id"]))
        if include_benign and pre_onset_benign:
            take(a, range(0, i0 - WIN + 1, stride_benign), 0, int(r["run_id"]))
    for _, r in ben.iterrows():
        a = arrays[int(r["run_id"])]
        take(a, range(0, len(a) - WIN + 1, stride_benign), 0, int(r["run_id"]))

    X = np.stack(X).astype(np.int16) if X else np.zeros((0, len(CHANNELS), WIN), np.int16)
    y, rid, t0s = np.array(y, np.int64), np.array(rid, np.int32), np.array(t0s, np.int32)
    if max_per_class:
        rng = np.random.default_rng(seed)
        keep = []
        for c in np.unique(y):
            idx = np.flatnonzero(y == c)
            keep.append(idx if len(idx) <= max_per_class else np.sort(rng.choice(idx, max_per_class, replace=False)))
        keep = np.sort(np.concatenate(keep)) if keep else np.zeros(0, int)
        X, y, rid, t0s = X[keep], y[keep], rid[keep], t0s[keep]
    counts = {CLASSES[c]: int((y == c).sum()) for c in np.unique(y)}
    return {"X": X, "y": y, "run_id": rid, "t0": t0s, "counts": counts}


# ---------------------------------------------------------------- physics fingerprint
def window_stats(X: np.ndarray, plant: dict, mask_pad: int = 1) -> dict:
    """Mean physics statistics of windows X (N, 6, 60) in register units (integers)."""
    if len(X) == 0:
        return {}
    X = X.astype(np.float64)
    h1, h2, qin, q12, qout, pump = (X[:, i] for i in range(6))
    A1, A2 = float(plant["A1"]), float(plant["A2"])
    k = 1000.0 * CLPM_TO_M3S                               # cL/min -> mm/s per m^2 of area
    r1 = 0.5 * (h1[:, 2:] - h1[:, :-2]) - k * (qin[:, 1:-1] - q12[:, 1:-1]) / A1
    r2 = 0.5 * (h2[:, 2:] - h2[:, :-2]) - k * (q12[:, 1:-1] - qout[:, 1:-1]) / A2
    p = (pump > 0.5).astype(float)
    # samples next to a pump switch, as phase2_sim.switch_mask: i-1-pad .. i+pad around a change at i
    chg = np.zeros_like(p, bool)
    chg[:, 1:] = np.diff(p, axis=1) != 0
    sw = chg.copy()
    for s in range(1, mask_pad + 2):
        sw[:, :-s] |= chg[:, s:]
    for s in range(1, mask_pad + 1):
        sw[:, s:] |= chg[:, :-s]
    sw_r = sw[:, 1:-1]
    r1m = np.where(sw_r, np.nan, r1)

    def acf2(r):
        a, b = r[:, :-2], r[:, 2:]
        ok = np.isfinite(a) & np.isfinite(b)
        num = np.nansum(np.where(ok, a * b, 0), axis=1)
        den = np.nansum(np.where(ok, 0.5 * (a * a + b * b), 0), axis=1)
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

    g = float(plant["g"])
    lev = lambda q, cv: ((q * CLPM_TO_M3S) / (cv * math.sqrt(2 * g))) ** 2 * 1000.0
    a1 = h1 - lev(q12, float(plant["Cv12"]))
    a2 = h2 - lev(qout, float(plant["Cv2o"]))
    qp = float(plant["Qpump"]) / CLPM_TO_M3S
    xbad = (np.abs(qin - qp * p) > 0.5) & ~sw
    return {
        "h1_mean_mm": float(h1.mean()), "h1_within_std_mm": float(h1.std(axis=1).mean()),
        "h2_mean_mm": float(h2.mean()),
        "res1_sigma_mm_s": float(np.nanstd(r1m)), "res2_sigma_mm_s": float(np.nanstd(r2)),
        "res1_acf2": float(np.nanmean(acf2(r1m))), "res2_acf2": float(np.nanmean(acf2(r2))),
        "res1_window_mean_abs": float(np.nanmean(np.abs(np.nanmean(r1m, axis=1)))),
        "a1_window_mean_abs_mm": float(np.mean(np.abs(a1.mean(axis=1)))),
        "a2_window_mean_abs_mm": float(np.mean(np.abs(a2.mean(axis=1)))),
        "pump_duty": float(p.mean()), "x_violation_rate": float(xbad.mean()),
        "off_lattice_rate": float(np.mean(np.abs(X - np.rint(X)) > 1e-6)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/processed/phase3_corpus_v1")
    ap.add_argument("--config", default="configs/twin.yaml")
    a = ap.parse_args()
    plant = yaml.safe_load(open(a.config))["plant"]
    for sp in ("train", "val", "test"):
        w = build_windows(a.corpus, splits=(sp,), max_per_class=None)
        print(f"{sp:<6} {len(w['y']):>7} windows  " + "  ".join(f"{k} {v}" for k, v in w["counts"].items()))
    w = build_windows(a.corpus, splits=("val",), max_per_class=2000)
    print(f"\nphysics fingerprint of real val windows (up to 2000 per class):")
    for c in np.unique(w["y"]):
        s = window_stats(w["X"][w["y"] == c], plant)
        print(f"  {CLASSES[c]:<12} res1 sd {s['res1_sigma_mm_s']:.3f}  acf2 {s['res1_acf2']:+.3f}  "
              f"|a1| {s['a1_window_mean_abs_mm']:.2f} mm  duty {s['pump_duty']:.3f}  X {s['x_violation_rate']:.4f}")


if __name__ == "__main__":
    sys.exit(main())
