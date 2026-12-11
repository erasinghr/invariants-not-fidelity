#!/usr/bin/env python
"""Phase 3, step 3.6 (b) - prospective zero-day test.

Three attack types chosen from outside catalogues by the mechanical rule fixed on 28 Nov 2026
(Phase 3 working record, prospective test; see docs/EXPERIMENT_LOG.md), before any implementation, with the detectors and generators
(6375389) and the invariant list (e0189f4) frozen. One type per testbed, first qualifying entry in
published order:

  Z1   SWaT 2015, attack 1     "open MV-101", intent tank overflow
       -> pump forced ON from onset; every sensor register honest; the telemetry pump register keeps
          the PLC's command (simulator semantics, as for the fabrication and replay families)
  Z2   WADI 2017, attack 2     1_FIT_001 off, PLC sees a false reading within the normal range
       -> q_in register (PLC and telemetry) held at the full-pump value, 360 cL/min; no physical impact
          (the PLC does not read q_in)
  Z3   HAI 20.07, AP17         LCV01D command decreased or increased + LIT01 "repeat previous value"
       -> pump forced OFF (dec) or ON (inc) from onset; h1 repeats its own pre-onset recording
          (command-matched splices on h1 alone, the Replay mechanism); h2, flows, pump coil live
  invariant_clean  mechanism check (28 Nov, designed after the prospective result; post hoc, labelled): the
       invariant arm with inflow_pump (q_in edited, which also breaks the mass balance) replaced by pump_flip
       (pump register inverted alone). Z1 is not prospective evidence for it.
  Z1b  sensitivity variant (labelled, not part of the selection): Z1 with the telemetry pump register
       showing the APPLIED pump from onset, as SWaT's historian logs actuator state. It breaks no flow or
       level invariant, only the control law (pump on above the high set-point and through the HH trip).

  --build     simulate data/processed/phase3_corpus_pz1 (corpus v1 schema; 80 runs per rung, 40 per onset
              phase, arming 600-900 s, horizon 3600 s, split 60/20/20 by run; seeds 302611280 + 1000*rung + phase)
  --evaluate  the 3.6 detector trained with NOTHING withheld (corpus v1 train split, all seven families +
              benign), arms none, naive, reproduced (full TabDDPM-skip), interpolated (full VAE v2), invariant,
              invariant_onesided, oracle (the type's own train runs; one detector per type). Threshold on the
              cached 100-day null (1 FA / 24 h), false alarms on the 4 test benign days of v1 and on the
              released day, 5 seeds, paired cluster bootstrap. Primary metric: detected before harm (a type
              that never reaches harm has infinite harm time, so before harm = detected).
              Gain rule (3.6) for reproduced, interpolated, invariant; headroom flag none >= 0.95.

    python scripts/phase3_prospective.py --build
    python scripts/phase3_prospective.py --evaluate
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_baseline_dataset import add_derived  # noqa: E402
from phase2_attacks import Attack, score_run  # noqa: E402
from phase2_detector import load_detector, poisson_ci, solve, statistics  # noqa: E402
from phase2_sim import CLPM_PER_M3S, simulate_iter  # noqa: E402
from phase3_attack_classes import Replay  # noqa: E402
from phase3_corpus import TEL_SCHEMA, assign_splits, sha256, to_table  # noqa: E402
from phase3_loao import (ARMS, I_A1_MEAN, I_RES1_SD, I_X, INV_KINDS, VAE_DIR, WARM, benign_days,  # noqa: E402
                         boot_diff, eval_runs, fa_episodes, features, gate_dirs, git_head, invariant_windows,
                         md5, null_blocks, null_features, real_day, windows_ending)
from phase3_windows import ATTACK_FAMILIES, CHANNELS, CLASSES, WIN, _runs_and_arrays, build_windows  # noqa: E402

RUNGS_Z = {   # rung -> (type, spec)
    "Z1-swat-a1":       ("z1_swat",       {"kind": "force", "force": 1.0}),
    "Z1b-swat-a1-hist": ("z1b_swat_hist", {"kind": "force", "force": 1.0, "tel_pump": "applied"}),
    "Z2-wadi-a2":       ("z2_wadi",       {"kind": "flow_const", "reg": "qin", "value": "qpump"}),
    "Z3-hai-ap17-inc":  ("z3_hai",        {"kind": "force_repeat_h1", "force": 1.0, "min_seg_s": 60.0}),
    "Z3-hai-ap17-dec":  ("z3_hai",        {"kind": "force_repeat_h1", "force": 0.0, "min_seg_s": 60.0}),
}
TYPES = ("z1_swat", "z2_wadi", "z3_hai", "z1b_swat_hist")
SOURCE = {
    "z1_swat": "SWaT 2015 attack 1: open MV-101 (tank overflow)",
    "z2_wadi": "WADI 2017 attack 2: 1_FIT_001 false reading (normal range)",
    "z3_hai": "HAI 20.07 AP17: LCV01D up/down + LIT01 repeat previous value",
    "z1b_swat_hist": "sensitivity: Z1 with the historian logging the applied pump",
}
PZ_ARMS = ("none", "naive", "reproduced", "interpolated", "invariant", "invariant_onesided", "oracle", "invariant_clean")
CLEAN_KINDS = ("res_high", "res_low", "offset", "stuck", "pump_flip", "pump_switch")   # mechanism check (28 Nov)
GAIN_ARMS = ("reproduced", "interpolated", "invariant", "invariant_clean")   # invariant_clean: post hoc check, labelled
FOLD_INDEX = len(ATTACK_FAMILIES)              # rng stream index for the prospective setting (3.6 used 0-6)


# ---------------------------------------------------------------- attacks (simulator hooks)
class ForcePump(Attack):
    """Actuator forced from onset; every register passes unchanged (Z1, Z1b)."""

    def __init__(self, cfg, n, t0, phase, force):
        super().__init__(cfg, n, t0, phase)
        self.force = float(force)

    def __call__(self, t, regs, st):
        act = self.active(t, st)
        return dict(regs), np.where(act, self.force, np.nan)


class FlowConst(Attack):
    """One flow register held at a constant from onset, to PLC and telemetry (Z2)."""

    def __init__(self, cfg, n, t0, phase, reg, value):
        super().__init__(cfg, n, t0, phase)
        self.reg, self.value = reg, int(value)

    def __call__(self, t, regs, st):
        act = self.active(t, st)
        out = dict(regs)
        out[self.reg] = np.where(act, self.value, regs[self.reg]).astype(np.int32)
        return out


class RepeatH1(Replay):
    """h1 repeats its own pre-onset recording; the actuator is forced; h2, flows and pump coil stay live (Z3).
    Splices as in Replay (same command, nearest value), matched on h1 alone."""

    def _splice(self, r: int, h1: int, h2: int, cmd: int, t: float) -> int:
        hi = int(self.end[r]) - self.min_seg
        if hi <= 0:
            raise RuntimeError(f"run {r}: recording shorter than one replay segment")
        cand = np.flatnonzero(self.cmd[r, :hi] == cmd)
        if cand.size == 0:
            cand = np.arange(hi)
        j = int(cand[int(np.argmin(np.abs(self.buf["h1"][r, cand] - h1)))])
        self.splices[r].append((round(float(t), 1), int(self.buf["h1"][r, j]) - int(h1), 0))
        return j

    def __call__(self, t, regs, st):
        out, force = super().__call__(t, regs, st)
        live = dict(regs)
        live["h1"] = out["h1"]
        return live, force


def make_z(spec: dict, cfg: dict, n: int, t0: np.ndarray, phase):
    if spec["kind"] == "force":
        return ForcePump(cfg, n, t0, phase, spec["force"])
    if spec["kind"] == "flow_const":
        qpump = int(round(float(cfg["plant"]["Qpump"]) * CLPM_PER_M3S))      # 6e-5 m3/s -> 360 cL/min
        return FlowConst(cfg, n, t0, phase, spec["reg"], qpump if spec["value"] == "qpump" else spec["value"])
    if spec["kind"] == "force_repeat_h1":
        return RepeatH1(cfg, n, t0, phase, spec["force"], spec["min_seg_s"])
    raise ValueError(spec)


# ---------------------------------------------------------------- build
def build(a) -> None:
    cfg = yaml.safe_load(open(a.config))
    plant = cfg["plant"]
    thr, params = load_detector(a.detector)
    p = {k: params[k] for k in ("window", "mean_window", "alg_window", "k", "mask_pad")}
    hmax = float(plant["h_max"])
    out = Path(a.pz_corpus)
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"{out} exists and is not empty - refusing to overwrite (pass --force or another --pz-corpus)")
    out.mkdir(parents=True, exist_ok=True)
    seconds = 900 + 120 + a.horizon
    writer = pq.ParquetWriter(out / "telemetry.parquet", TEL_SCHEMA, compression="zstd")
    runs, run_id, t_start = [], 0, time.time()
    try:
        for ri, (name, (typ, spec)) in enumerate(RUNGS_Z.items()):
            drain = spec.get("force") == 0.0
            for pi, phase in enumerate((1, 0)):
                seed = a.seed_attack + 1000 * ri + pi
                t0 = np.random.default_rng(seed + 7).uniform(600, 900, a.runs_per_phase)
                atk = make_z(spec, cfg, a.runs_per_phase, t0, phase)
                splits = assign_splits(a.runs_per_phase, seed + 11)
                for r, df in enumerate(simulate_iter(cfg, a.runs_per_phase, seconds, seed, attack=atk)):
                    onset = float(atk.onset[r])
                    if not math.isfinite(onset):
                        print(f"    {name} phase {phase} run {r}: onset never reached - skipped", flush=True)
                        continue
                    if spec.get("tel_pump") == "applied":     # Z1b: the historian logs the applied pump
                        i0 = int(math.ceil(onset))
                        pump = df["pump"].to_numpy().copy()
                        pump[i0:] = df["pump_applied"].to_numpy()[i0:]
                        df["pump"] = pump
                        df = add_derived(df, plant)
                    st = statistics(df, plant, p)
                    sc = score_run(df, onset, st, thr, hmax)
                    harm = sc["t_dry"] if drain else sc["t_HH"]
                    writer.write_table(to_table(df, run_id, onset))
                    rec = {"run_id": run_id, "kind": "attack", "rung": name, "family": typ,
                           "covert_expected": False, "origin": "prospective", "source": SOURCE[typ],
                           "phase": "ON" if phase else "OFF", "seed": seed, "run": r, "split": splits[r],
                           "onset_s": onset, "harm_metric": "t_dry" if drain else "t_HH", "harm_s": harm,
                           "before_harm_A": bool(sc["delay_A"] < harm), "before_harm_B": bool(sc["delay_B"] < harm),
                           "n_rows": len(df), **sc}
                    if isinstance(atk, RepeatH1):
                        rec["n_splices"] = len(atk.splices[r])
                    runs.append(rec)
                    run_id += 1
                print(f"  {name:<18} pump {'ON ' if phase else 'OFF'} {a.runs_per_phase} runs "
                      f"({(time.time() - t_start) / 60:.1f} min)", flush=True)
    finally:
        writer.close()
    rdf = pd.DataFrame(runs)
    rdf.to_parquet(out / "runs.parquet", index=False)

    print(f"\n{'rung':<18}{'type':<15}{'runs':>5}{'tr/va/te':>11}{'Arm A det':>11}{'Arm B det':>11}"
          f"{'A<harm':>8}{'B<harm':>8}{'harm reached':>14}{'med harm s':>12}")
    summary = {}
    for name, (typ, spec) in RUNGS_Z.items():
        g = rdf[rdf["rung"] == name]
        if g.empty:
            continue
        sp = g["split"].value_counts()
        h = g["harm_s"].to_numpy(float)
        row = {"type": typ, "source": SOURCE[typ], "spec": spec, "runs": int(len(g)),
               "split": {k: int(sp.get(k, 0)) for k in ("train", "val", "test")},
               "detected_A": int(np.isfinite(g["delay_A"].to_numpy(float)).sum()),
               "detected_B": int(np.isfinite(g["delay_B"].to_numpy(float)).sum()),
               "before_harm_A": int(g["before_harm_A"].sum()), "before_harm_B": int(g["before_harm_B"].sum()),
               "harm_reached": int(np.isfinite(h).sum()),
               "median_harm_s": float(np.median(h[np.isfinite(h)])) if np.isfinite(h).any() else None,
               "first_component_B": g["first_B"].value_counts().head(4).to_dict()}
        if "n_splices" in g:
            row["median_splices"] = float(g["n_splices"].median())
        summary[name] = row
        mh = "-" if row["median_harm_s"] is None else f"{row['median_harm_s']:.0f}"
        print(f"{name:<18}{typ:<15}{row['runs']:>5}{row['split']['train']:>5}/{row['split']['val']}/"
              f"{row['split']['test']:<3}{row['detected_A']:>7}/{row['runs']:<3}{row['detected_B']:>7}/{row['runs']:<3}"
              f"{row['before_harm_A']:>8}{row['before_harm_B']:>8}{row['harm_reached']:>9}/{row['runs']:<4}{mh:>12}")
        print(f"{'':<18}first Arm B component(s): {row['first_component_B']}")

    tel_path, runs_path = out / "telemetry.parquet", out / "runs.parquet"
    card = {
        "name": out.name, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase": 3, "step": "3.6 (b) prospective zero-day test", "git_head": git_head(),
        "config": a.config, "config_md5": md5(Path(a.config)), "detector": a.detector,
        "detector_md5": md5(Path(a.detector)),
        "selection": "mechanical rule fixed 28 Nov 2026 before any attack list was opened (Phase3_Record, 3.6 (b))",
        "protocol": {"runs_per_phase": a.runs_per_phase, "onset_phases": ["ON", "OFF"], "arming_s": [600, 900],
                     "horizon_s": a.horizon, "record_s": seconds,
                     "seed_attack": f"{a.seed_attack} + 1000 * rung index + phase index; arming +7; split +11"},
        "rungs": {n: {"type": t, "source": SOURCE[t], "spec": s} for n, (t, s) in RUNGS_Z.items()},
        "rows": {"telemetry": int(rdf["n_rows"].sum()), "runs": int(len(rdf))},
        "files": {"telemetry.parquet": {"sha256": sha256(tel_path), "bytes": tel_path.stat().st_size},
                  "runs.parquet": {"sha256": sha256(runs_path), "bytes": runs_path.stat().st_size}},
        "limitations": ["simulated (phase2_sim); the catalogue attacks are mapped onto the two-tank registers and "
                        "actuator by the fixed table, magnitudes by role", "no benign days (v1's are used)"],
    }
    (out / "datacard.json").write_text(json.dumps(card, indent=2, default=float))
    rep = Path(f"reports/{out.name}_summary.json")
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps({"datacard": card, "per_rung": summary}, indent=2, default=float))
    print(f"\nwrote {tel_path} ({tel_path.stat().st_size / 1e6:.1f} MB), {runs_path}, {out / 'datacard.json'}")
    print(f"wrote {rep}\ntotal {(time.time() - t_start) / 60:.1f} min")


# ---------------------------------------------------------------- evaluate
def invariant_clean_windows(ben: np.ndarray, n: int, plant: dict, rng: np.random.Generator) -> np.ndarray:
    """Mechanism check (28 Nov, post hoc, labelled): the invariant arm with its inflow_pump kind replaced by
    pump_flip - the pump register inverted from a random second (>= 10 s), q_in and levels untouched - so the
    inflow-pump rule is broken alone, without also breaking the mass balance. The other five kinds as invariant."""
    X = ben[rng.integers(0, len(ben), size=n)].astype(np.float64)
    kind = rng.integers(0, len(CLEAN_KINDS), size=n)
    tank = rng.integers(0, 2, size=n)
    for i in range(n):
        k, ch = CLEAN_KINDS[kind[i]], int(tank[i])
        if k == "res_high":
            X[i, ch] += rng.normal(0.0, rng.uniform(1.0, 5.0), WIN)
        elif k == "res_low":
            L = int(rng.integers(5, 16))
            xp = np.pad(X[i, ch], (L // 2, L - 1 - L // 2), mode="reflect")
            X[i, ch] = np.convolve(xp, np.ones(L) / L, mode="valid")
        elif k == "offset":
            X[i, ch] += rng.choice((-1.0, 1.0)) * float(np.exp(rng.uniform(0.0, np.log(300.0))))
        elif k == "stuck":
            s0 = int(rng.integers(0, WIN - 10))
            X[i, ch, s0:] = X[i, ch, s0]
        elif k == "pump_flip":
            s0 = int(rng.integers(0, WIN - 10))
            X[i, 5, s0:] = 1.0 - X[i, 5, s0:]
        elif k == "pump_switch":
            qpump = float(plant["Qpump"]) * 60000.0 * 100.0
            s0 = int(rng.integers(0, WIN - 10))
            X[i, 5, s0:] = 1.0 - X[i, 5, s0:]
            X[i, 2, s0:] = qpump * X[i, 5, s0:]
    return np.clip(np.rint(X), 0, 32767).astype(np.int16)


def oracle_windows(pz: Path, typ: str) -> np.ndarray:
    """The type's own train runs: windows from onset, stride 30 s, at most 8,000 (seed 20261117)."""
    runs = pd.read_parquet(pz / "runs.parquet")
    tr = runs[(runs["family"] == typ) & (runs["split"] == "train")]
    arrays = _runs_and_arrays(pz, tr)
    X = []
    for _, r in tr.iterrows():
        arr = arrays[int(r["run_id"])]
        i0 = int(math.ceil(float(r["onset_s"])))
        X += [arr[s:s + WIN].T for s in range(i0, len(arr) - WIN + 1, 30)]
    X = np.stack(X).astype(np.int16) if X else np.zeros((0, len(CHANNELS), WIN), np.int16)
    if len(X) > 8000:
        X = X[np.sort(np.random.default_rng(20261117).choice(len(X), 8000, replace=False))]
    return X


def augment_full(arm: str, base: dict, a, plant: dict, gdirs: dict, rng: np.random.Generator) -> np.ndarray:
    """Extra windows (labelled attack) with all seven families known: full-model generators."""
    known = list(ATTACK_FAMILIES)
    n_k = a.n_aug // len(known)

    def take(X, n):
        if len(X) == 0:
            raise SystemExit(f"{arm}: no windows to take")
        return X[rng.choice(len(X), size=n, replace=len(X) < n)]

    if arm == "none":
        return np.zeros((0, len(CHANNELS), WIN), np.int16)
    if arm == "reproduced":
        parts = []
        for fam in known:
            z = np.load(Path(gdirs[fam].format(tag="full")) / "synthetic.npz")
            parts.append(take(z["X"][z["y"] == CLASSES.index(fam)], n_k))
        return np.concatenate(parts)
    if arm == "interpolated":
        return take(np.load(Path(VAE_DIR.format(tag="full")) / "interpolated.npz")["X"], n_k * len(known))
    if arm == "invariant_clean":
        return invariant_clean_windows(base["X"][base["y"] == 0], a.n_aug, plant, rng)
    if arm in ("invariant", "invariant_onesided"):
        kinds = INV_KINDS if arm == "invariant" else tuple(k for k in INV_KINDS if k != "res_low")
        return invariant_windows(base["X"][base["y"] == 0], a.n_aug, kinds, plant, rng)
    if arm == "naive":
        X = np.concatenate([take(base["X"][base["y"] == CLASSES.index(f)], n_k) for f in known]).astype(np.float64)
        s = rng.uniform(0.95, 1.05, size=(len(X), 1, 1))
        for ch in (0, 1, 3, 4):                                    # h1, h2, q12, q_out (as 3.6)
            X[:, ch, :] = X[:, ch, :] * s[:, 0] + rng.normal(0.0, 1.0, size=X[:, ch, :].shape)
        return np.clip(np.rint(X), 0, 32767).astype(np.int16)
    raise ValueError(arm)


def fit_and_score(F, y, seed, null, ben, real, runs, a) -> dict:
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, class_weight="balanced",
                                         early_stopping=False, random_state=seed)
    clf.fit(F, y)
    thr = solve(null_blocks(clf.decision_function(null["F"]), null), a.far_per_day * a.null_days, False)
    out = {"thr": float(thr),
           "fa_ben": int(sum(fa_episodes(clf.decision_function(d["F"]), d["t_end"], thr) for d in ben)),
           "fa_real": fa_episodes(clf.decision_function(real["F"]), real["t_end"], thr), "runs": []}
    for r in runs:
        al = clf.decision_function(r["F"]) > thr
        post = np.flatnonzero(al & (r["t_end"] >= r["i0"]))
        d = float(r["t_end"][post[0]] - r["i0"]) if len(post) else math.inf
        out["runs"].append({"det": math.isfinite(d), "bh": d < r["harm_s"], "delay": d,
                            "pre": bool((al & (r["t_end"] >= WARM) & (r["t_end"] < r["i0"])).any())})
    return out


def evaluate(a) -> None:
    t_start = time.time()
    cfg = yaml.safe_load(open(a.config))
    plant = cfg["plant"]
    pz = Path(a.pz_corpus)
    if not (pz / "runs.parquet").exists():
        raise SystemExit(f"{pz} missing - run --build first")
    gdirs = gate_dirs(Path(a.gate_report))
    missing = []
    if "reproduced" in a.arms:
        missing += [str(Path(gdirs[f].format(tag="full")) / "synthetic.npz") for f in ATTACK_FAMILIES
                    if not (Path(gdirs[f].format(tag="full")) / "synthetic.npz").exists()]
    if "interpolated" in a.arms and not (Path(VAE_DIR.format(tag="full")) / "interpolated.npz").exists():
        missing.append(str(Path(VAE_DIR.format(tag="full")) / "interpolated.npz"))
    if missing:
        raise SystemExit("full-model generator outputs missing:\n  " + "\n  ".join(sorted(set(missing))))
    print(f"3.6 (b) prospective zero-day test  arms {a.arms}  seeds {a.seed_list}  n_aug {a.n_aug}  stride {a.stride} s")
    print("training data: corpus v1 train split, all seven families + benign (nothing withheld)")

    null = null_features(a, cfg, plant)
    ben = benign_days(Path(a.corpus), plant, a.stride)
    real = real_day(Path(a.real), plant, a.stride)
    ev = eval_runs(pz, plant, a.stride)["runs"]
    types = [t for t in TYPES if any(r["family"] == t for r in ev)]
    runs_t = {t: [r for r in ev if r["family"] == t] for t in types}
    print("evaluation runs (val + test): " + "  ".join(f"{t} {len(runs_t[t])}" for t in types))
    phys = {t: {arm: {"detected": round(float(np.mean([math.isfinite(r[f"delay_{arm}"]) for r in rr])), 4),
                      "before_harm": round(float(np.mean([r[f"delay_{arm}"] < r["harm_s"] for r in rr])), 4)}
                for arm in ("A", "B")} for t, rr in runs_t.items()}
    harm_any = {t: bool(any(math.isfinite(r["harm_s"]) for r in rr)) for t, rr in runs_t.items()}
    print("Phase 2 physics arms on the same runs (before harm): " + "  ".join(
        f"{t} A {v['A']['before_harm']:.2f}/B {v['B']['before_harm']:.2f}" for t, v in phys.items()))
    print("harm reached in any evaluation run: " + "  ".join(f"{t} {'yes' if h else 'no'}" for t, h in harm_any.items()))

    base = build_windows(Path(a.corpus), splits=("train",), families=ATTACK_FAMILIES, include_benign=True,
                         max_per_class=8000, seed=20261117)
    Fb, yb = features(base["X"], plant), (base["y"] > 0).astype(int)
    print(f"training windows: {len(Fb)}  ({(time.time() - t_start) / 60:.1f} min)", flush=True)

    # per arm, per type: matrices seeds x runs
    store = {arm: {t: {"det": [], "bh": [], "pre": [], "delays": [], "fa_ben": [], "fa_real": [], "thr": [],
                       "n_aug": 0} for t in types} for arm in a.arms}
    diag = {}
    for arm in a.arms:
        for seed in a.seed_list:
            rng = np.random.default_rng([seed, ARMS.index(arm) if arm in ARMS else 99, FOLD_INDEX])
            jobs = []
            if arm == "oracle":
                for t in types:
                    jobs.append(([t], oracle_windows(pz, t)))
            else:
                jobs.append((types, augment_full(arm, base, a, plant, gdirs, rng)))
            for tl, Xa in jobs:
                Fa = features(Xa, plant) if len(Xa) else np.zeros((0, Fb.shape[1]), np.float32)
                if seed == a.seed_list[0] and len(Fa) and arm not in diag:
                    diag[arm] = {"n": int(len(Fa)),
                                 "share_res1_sd_below_0p5": round(float((Fa[:, I_RES1_SD] < 0.5).mean()), 4),
                                 "share_inflow_pump_violated": round(float((Fa[:, I_X] > 0).mean()), 4),
                                 "mean_abs_a1_mm": round(float(np.abs(Fa[:, I_A1_MEAN]).mean()), 2)}
                F = np.concatenate([Fb, Fa]) if len(Fa) else Fb
                y = np.concatenate([yb, np.ones(len(Fa), int)]) if len(Fa) else yb
                rr = [r for t in tl for r in runs_t[t]]
                sc = fit_and_score(F, y, seed, null, ben, real, rr, a)
                k = 0
                for t in tl:
                    n = len(runs_t[t])
                    part = sc["runs"][k:k + n]
                    k += n
                    s = store[arm][t]
                    s["det"].append([x["det"] for x in part])
                    s["bh"].append([x["bh"] for x in part])
                    s["pre"].append([x["pre"] for x in part])
                    s["delays"] += [x["delay"] for x in part if math.isfinite(x["delay"])]
                    s["fa_ben"].append(sc["fa_ben"])
                    s["fa_real"].append(sc["fa_real"])
                    s["thr"].append(sc["thr"])
                    s["n_aug"] = int(len(Xa))
        print(f"  arm {arm} done ({(time.time() - t_start) / 60:.1f} min)", flush=True)

    exp_real = a.far_per_day * real["hours"] / 24
    results = {}
    for t in types:
        print(f"\ntype: {t}  ({SOURCE[t]}; {len(runs_t[t])} evaluation runs; harm reached: "
              f"{'yes' if harm_any[t] else 'no - before harm = detected'})")
        res, per_run = {"arms": {}}, {}
        for arm in a.arms:
            s = store[arm][t]
            det, bh, pre = (np.array(s[k], float) for k in ("det", "bh", "pre"))
            med = int(np.median(s["fa_real"]))
            lo, hi = poisson_ci(med)
            per_run[arm] = {"bh": bh.mean(axis=0), "det": det.mean(axis=0)}
            res["arms"][arm] = {
                "n_aug": s["n_aug"], "aug_diagnostics": diag.get(arm),
                "before_harm_rate": round(float(bh.mean()), 4), "detected_rate": round(float(det.mean()), 4),
                "before_harm_rate_per_seed": [round(float(x), 4) for x in bh.mean(axis=1)],
                "median_delay_s": float(np.median(s["delays"])) if s["delays"] else None,
                "pre_onset_fa_share": round(float(pre.mean()), 4),
                "threshold_per_seed": [round(x, 4) for x in s["thr"]],
                "fa_test_benign_days_per_seed": s["fa_ben"], "fa_real_day_per_seed": s["fa_real"],
                "real_day": {"hours": round(real["hours"], 2), "expected": round(exp_real, 3), "median": med,
                             "ci95": [round(lo, 2), round(hi, 2)], "consistent": bool(lo <= exp_real <= hi)},
                # P3 additions (9 Dec 2026): per-run values (mean over seeds), in eval_runs order
                "per_run_run_id": [int(r["run_id"]) for r in runs_t[t]],
                "per_run_before_harm": [round(float(x), 4) for x in bh.mean(axis=0)],
                "per_run_detected": [round(float(x), 4) for x in det.mean(axis=0)],
            }
            v = res["arms"][arm]
            print(f"    {arm:<19} before harm {v['before_harm_rate']:.3f}  detected {v['detected_rate']:.3f}  "
                  f"median delay {v['median_delay_s'] if s['delays'] else '-'} s  FA test days "
                  f"{np.mean(s['fa_ben']):.1f}  FA real day {s['fa_real']}  (n_aug {s['n_aug']})", flush=True)
        con = {}
        if "none" in per_run:
            for arm in per_run:
                if arm != "none":
                    con[f"{arm}-none"] = boot_diff(per_run[arm]["bh"], per_run["none"]["bh"], a.boot, a.seed_list[0])
        if "naive" in per_run:
            for arm in GAIN_ARMS + ("invariant_onesided",):
                if arm in per_run:
                    con[f"{arm}-naive"] = boot_diff(per_run[arm]["bh"], per_run["naive"]["bh"], a.boot, a.seed_list[0])
        if "invariant" in per_run and "invariant_clean" in per_run:
            con["invariant_clean-invariant"] = boot_diff(per_run["invariant_clean"]["bh"], per_run["invariant"]["bh"],
                                                         a.boot, a.seed_list[0])
        if "invariant" in per_run and "invariant_onesided" in per_run:
            con["invariant-invariant_onesided"] = boot_diff(per_run["invariant"]["bh"],
                                                            per_run["invariant_onesided"]["bh"], a.boot, a.seed_list[0])
        res["contrasts"] = con
        if "none" in per_run:
            res["headroom"] = {"none_before_harm": res["arms"]["none"]["before_harm_rate"],
                               "no_headroom": bool(res["arms"]["none"]["before_harm_rate"] >= 0.95)}
        res["gain"] = {arm: bool(con[f"{arm}-none"]["ci95"][0] > 0 and con[f"{arm}-naive"]["ci95"][0] > 0
                                 and res["arms"][arm]["real_day"]["consistent"])
                       for arm in GAIN_ARMS if arm in per_run and "none" in per_run and "naive" in per_run}
        res["phase2_arms"] = phys[t]
        res["harm_reached"] = harm_any[t]
        for k_, v_ in con.items():
            print(f"      {k_:<28} {v_['diff']:+.3f}  95 % CI [{v_['ci95'][0]:+.3f}, {v_['ci95'][1]:+.3f}]")
        if res["gain"]:
            print("      gain (3.6 rule): " + "  ".join(f"{k_} {'YES' if v_ else 'no'}" for k_, v_ in res["gain"].items()))
        results[t] = res

    print("\nprospective zero-day test (3.6 gain rule)"
          + (";  invariant_clean = post hoc mechanism check, labelled:" if "invariant_clean" in a.arms else ":"))
    for t, r in results.items():
        hr = r.get("headroom", {})
        g = [k for k, v in r["gain"].items() if v]
        print(f"  {t:<15} none {hr.get('none_before_harm', float('nan')):.3f}"
              f"{'  (no headroom)' if hr.get('no_headroom') else '  HEADROOM'}   gains: {', '.join(g) if g else 'none'}"
              f"{'   [sensitivity variant]' if t == 'z1b_swat_hist' else ''}")

    report = {"step": "3.6 (b) prospective zero-day test", "created_utc": datetime.now(timezone.utc).isoformat(
              timespec="seconds"), "git_head": git_head(), "config_md5": md5(Path(a.config)),
              "pz_corpus": str(pz), "pz_runs_sha256": sha256(pz / "runs.parquet"),
              "design": {"training": "corpus v1 train split, all seven families + benign, <= 8000/class, seed 20261117",
                         "detector": "HistGradientBoostingClassifier(200, lr 0.1, balanced, no early stopping), "
                                     "17 physics features", "arms": a.arms, "seeds": a.seed_list, "n_aug": a.n_aug,
                         "stride_s": a.stride, "far_per_day": a.far_per_day, "null": null["key"], "boot": a.boot,
                         "gate_dirs": gdirs, "vae_dir": VAE_DIR, "tag": "full",
                         "primary_metric": "detected before harm (= detected where harm is never reached)"},
              "sources": SOURCE, "types": results, "runtime_min": round((time.time() - t_start) / 60, 1)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nwrote {out}  (total {(time.time() - t_start) / 60:.1f} min)")
    if not a.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(a.mlflow_uri)
        mlflow.set_experiment(a.experiment)
        with mlflow.start_run(run_name=f"prospective{'_clean' if 'invariant_clean' in a.arms else ''}_s{a.seed}") as run:
            mlflow.set_tags({"phase": "3", "model": "loao-hgb",
                             "step": "3.6-prospective-check" if "invariant_clean" in a.arms else "3.6-prospective"})
            mlflow.log_params({"arms": ",".join(a.arms), "seeds": a.seeds, "seed": a.seed, "n_aug": a.n_aug,
                               "stride": a.stride, "null_days": a.null_days, "pz_corpus": str(pz)})
            for t, r in results.items():
                for arm, v in r["arms"].items():
                    mlflow.log_metrics({f"{t}_{arm}_before_harm": v["before_harm_rate"],
                                        f"{t}_{arm}_detected": v["detected_rate"]})
            mlflow.log_artifact(str(out))
            print(f"MLflow run {run.info.run_id} ({a.experiment}); artifact_uri {run.info.artifact_uri}")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--pz-corpus", default="data/processed/phase3_corpus_pz1")
    ap.add_argument("--corpus", default="data/processed/phase3_corpus_v1")
    ap.add_argument("--real", default="data/processed/baseline_v1.parquet")
    ap.add_argument("--config", default="configs/twin.yaml")
    ap.add_argument("--detector", default="reports/phase2_detector_calibration.json")
    ap.add_argument("--gate-report", default="reports/phase3_c2st.json")
    ap.add_argument("--runs-per-phase", type=int, default=40)
    ap.add_argument("--horizon", type=int, default=3600)
    ap.add_argument("--seed-attack", type=int, default=302611280)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--arms", default="all", help=f"comma list or 'all' ({', '.join(PZ_ARMS)})")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--n-aug", type=int, default=12000)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--far-per-day", type=float, default=1.0)
    ap.add_argument("--null-days", type=int, default=100)
    ap.add_argument("--null-seed", type=int, default=20261123)
    ap.add_argument("--null-batch", type=int, default=25)
    ap.add_argument("--null-cache", default="data/processed/phase3_loao_null_s20261123.npz")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="reports/phase3_prospective.json")
    ap.add_argument("--mlflow-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    ap.add_argument("--experiment", default="phase3-generative")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    a.arms = list(PZ_ARMS) if a.arms == "all" else [x.strip() for x in a.arms.split(",")]
    for x in a.arms:
        if x not in PZ_ARMS:
            ap.error(f"unknown arm {x}")
    a.seed_list = [a.seed + i for i in range(a.seeds)]
    if a.build:
        build(a)
    elif a.evaluate:
        evaluate(a)
    else:
        ap.error("pass --build or --evaluate")


if __name__ == "__main__":
    sys.exit(main())
