#!/usr/bin/env python
"""Phase 3, step 3.6 - leave-one-attack-out (LOAO) evaluation of synthetic training data (RQ1, part 2).

Question: does training a detector on synthetic windows improve detection of an attack family it
has never seen? For each of the seven families F (fold), a learned window detector is trained on
real benign windows + real windows of the six other families, with or without extra windows, and
is then replayed over unseen runs of F in time order.

Detector (identical in every arm): scikit-learn HistGradientBoostingClassifier (200 iterations,
learning rate 0.1, class_weight balanced, no early stopping) on the 17 per-window physics features
of step 3.4 (phase3_c2st.physics_features), benign (0) vs any attack (1). It scores the 60 s window
that ends at t, every --stride s.

Training data (per fold, as the generators saw it): build_windows(corpus v1, train split, the six
known families + benign incl. pre-onset windows, at most 8,000 per class, seed 20261117).

Arms (each augmentation adds --n-aug windows labelled attack, equal share per known family):
  none          no extra windows
  reproduced    gate-selected generator's fold model (reports/phase3_c2st.json gate; residual
                TabDDPM for all classes): synthetic windows of the six known families
  interpolated  VAE v2 fold model: windows interpolated between known families (vae2_loao-F)
  both          half reproduced, half interpolated
  naive         real known-family training windows, jittered (+N(0,1) register units) and
                scaled (x U(0.95,1.05) per window) on h1, h2, q12, q_out; q_in and pump untouched
  extra_real    real windows of the known families from the extension corpus (new seeds) - the
                ceiling of "reproduced": a perfect generator can at best match it (diagnostic)
  oracle        the withheld family's own real training windows (up to 8,000) - upper bound
  interp_nolowvar  check arm (added 26 Nov, before the generator check): the interpolated windows with
                residual SD below the 1st percentile of real benign training windows removed. The VAE decoder mean is smooth (3.5 design), and low residual
                variance is clean fabrication's signature: an interpolated gain on fab_clean that this arm
                does not reproduce is attributed to that smoothness, not to synthesis. Not a gain arm.
  invariant     (26 Nov, follow-up component) real benign windows with one benign invariant broken each,
                both directions, magnitudes from the plant/sensor model: extra level noise, level smoothed,
                level offset, stuck level, q_in != Qpump*pump, pump switch without setpoint. Gain rule applies.
  invariant_onesided  the same without the "level smoothed" (too smooth) kind - descriptive.
  invariant_clean  (28 Nov, after the prospective mechanism check; post hoc) invariant with "q_in != Qpump*pump"
                (q_in edited, which also breaks the mass balance) replaced by the pump register inverted alone.
  interp_nosmooth2 check arm (added 26 Nov after the generator check, post hoc): as interp_nolowvar but also
                removing windows whose tank-2 residual SD is below the benign 1st percentile (the VAE decoder
                is smooth on both tanks; clean fabrication is smooth on both). Not a gain arm.

Threshold (every arm, every seed): set on --null-days freshly simulated benign days (own seed) so
the detector produces --far-per-day false-alarm episodes per 24 h, with the Phase 2 rule (60 s
blocks; an episode is a run of consecutive blocks with at least one alarm; phase2_detector.solve).
Checked on the corpus test-split benign days and on the released real day (held out).

Evaluation runs: all val- and test-split runs of F (never seen by the fold's generators or
detector; the oracle trains on F's train split only). Per run: detected (an alarm at or after
onset), delay, detected before harm (delay < harm time from runs.parquet), pre-onset false alarm
(an alarm 300 s .. onset).

Gain (fixed before any LOAO result, Phase 3 working record and LOAO contingency note; see docs/EXPERIMENT_LOG.md):
  primary metric   share of evaluation runs detected before harm (mean over seeds per run)
  gain on F        for a synthetic arm (reproduced, interpolated, both): the paired cluster-
                   bootstrap 95 % CI (runs resampled) of (arm - none) AND of (arm - naive) both
                   exclude zero on the positive side, and the arm's false alarms on the released
                   day are consistent with the budget (Poisson 95 % CI of the median-over-seeds
                   count contains the expected count, as in phase2_detector)
  RQ1 part 2       answered positively if any arm gains on any detectable family
                   (step, ramp, fab_clean, freeze, scale)
Also reported: headroom (none arm's rate; >= 0.95 = no headroom), extra_real - none and
oracle - none, the Phase 2 physics arms on the same runs (no training), the negative control
fab_matched against chance, and per-arm augmentation diagnostics (share of windows with
residual SD < 0.5 mm/s - the clean-fabrication signature; share violating the inflow-pump rule).

Diagnostic mode (--withhold, added 23 Nov after the 3.6 result; post hoc, labelled): withhold a whole
set of families (e.g. every family carrying one physical signature) instead of one. Every family in
--families must be in the set; each is evaluated with the detector trained without the whole set.
  23 Nov (diagnostic a): arms none, naive, extra_real, oracle only - the question was headroom.
     Reproduce with --arms none,naive,extra_real,oracle.
  26 Nov (generator check): the generator arms read fold models trained without the whole set
     (phase3_tabddpm.py / phase3_vae.py --exclude-family F1,F2,..., run names *_sigout-F1+F2_*), and the
     3.6 gain rule is applied unchanged (post hoc, labelled). 'all' arms = all seven in both modes.

    python scripts/phase3_loao.py                    # all folds, arms, 5 seeds; MLflow + reports/phase3_loao.json
    python scripts/phase3_loao.py --families fab_clean --seeds 1 --no-mlflow     # quick look
    python scripts/phase3_loao.py --withhold fab_clean,freeze --families fab_clean,freeze \
        --out reports/phase3_loao_sigout_lowvar.json          # leave-one-signature-out diagnostic
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase2_detector import episodes, poisson_ci, solve  # noqa: E402
from phase2_sim import simulate_iter  # noqa: E402
from phase3_c2st import PHYS_NAMES, physics_features  # noqa: E402
from phase3_corpus import to_table  # noqa: E402
from phase3_windows import ATTACK_FAMILIES, CHANNELS, CLASSES, WIN, _runs_and_arrays, build_windows  # noqa: E402

ARMS = ("none", "reproduced", "interpolated", "both", "naive", "extra_real", "oracle", "interp_nolowvar",
        "interp_nosmooth2", "invariant", "invariant_onesided", "invariant_clean")
INV_KINDS = ("res_high", "res_low", "offset", "stuck", "inflow_pump", "pump_switch")
CLEAN_KINDS = ("res_high", "res_low", "offset", "stuck", "pump_flip", "pump_switch")    # 28 Nov: inflow-pump rule broken alone
SYNTHETIC_ARMS = ("reproduced", "interpolated", "both", "invariant", "invariant_clean")   # arms the gain rule is applied to
DETECTABLE = ("step", "ramp", "fab_clean", "freeze", "scale")
NEG_CONTROL = "fab_matched"
GEN_DIR = {"tabddpm-skip": "models/phase3/tabddpm/tabddpm-skip_{tag}_s20261117",
           "wgan": "models/phase3/wgan/wgan_{tag}_s20261117"}
VAE_DIR = "models/phase3/vae/vae2_{tag}_s20261117"
BLOCK = 60
WARM = 300
I_RES1_SD, I_A1_MEAN, I_X = PHYS_NAMES.index("res1_sd"), PHYS_NAMES.index("a1_mean"), PHYS_NAMES.index("x_frac")
I_RES2_SD = PHYS_NAMES.index("res2_sd")


# ---------------------------------------------------------------- helpers
def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def windows_ending(a: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """All 60 s windows of a (T, 6) register array that end at t = 59, 59+stride, ...
    Returns X (n, 6, 60) and t_end (n,)."""
    if len(a) < WIN:
        return np.zeros((0, len(CHANNELS), WIN), np.int16), np.zeros(0, np.int32)
    v = sliding_window_view(a, WIN, axis=0)[::stride]           # (n, 6, 60)
    t_end = np.arange(WIN - 1, len(a), stride, dtype=np.int32)[: len(v)]
    return v, t_end


def features(X: np.ndarray, plant: dict, chunk: int = 20000) -> np.ndarray:
    out = [physics_features(np.ascontiguousarray(X[i:i + chunk]), plant).astype(np.float32)
           for i in range(0, len(X), chunk)]
    return np.concatenate(out) if out else np.zeros((0, len(PHYS_NAMES)), np.float32)


def registers(df: pd.DataFrame) -> np.ndarray:
    """A simulator / released-day frame -> (T, 6) int16 registers, exactly as the corpus stores them."""
    tab = to_table(df, 0, None).to_pandas()
    return tab[list(CHANNELS)].to_numpy(np.int16)


def block_max(scores: np.ndarray, t_end: np.ndarray) -> np.ndarray:
    """Per 60 s block (t // 60) the maximum score; blocks without a window get -inf."""
    b = t_end // BLOCK
    n = int(b.max()) + 1 if len(b) else 0
    out = np.full(n, -np.inf, np.float32)
    np.maximum.at(out, b, scores.astype(np.float32))
    return out


def fa_episodes(scores: np.ndarray, t_end: np.ndarray, thr: float) -> int:
    return episodes(block_max(scores, t_end) > thr) if len(scores) else 0


def boot_diff(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> dict:
    """Paired cluster bootstrap over runs of mean(a - b); a, b per-run values (mean over seeds)."""
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return {"diff": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(m, 0.025)), 4),
                                                       round(float(np.quantile(m, 0.975)), 4)]}


def boot_mean_ci(a: np.ndarray, n_boot: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


# ---------------------------------------------------------------- fixed data sets
def null_features(a, cfg: dict, plant: dict) -> dict:
    """Features of freshly simulated benign days (the calibration null), cached on disk."""
    cache = Path(a.null_cache)
    key = {"days": a.null_days, "seed": a.null_seed, "stride": a.stride, "config_md5": md5(Path(a.config))}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if json.loads(str(z["key"])) == key:
            print(f"null: {a.null_days} simulated benign days from cache {cache}", flush=True)
            return {"F": z["F"], "t_end": z["t_end"], "day": z["day"], "key": key}
        print(f"null cache {cache} has other settings - rebuilding", flush=True)
    F, T, D = [], [], []
    t0 = time.time()
    done, b = 0, 0
    while done < a.null_days:
        n = min(a.null_batch, a.null_days - done)
        for i, df in enumerate(simulate_iter(cfg, n, 86400, a.null_seed + b)):
            X, t_end = windows_ending(registers(df), a.stride)
            F.append(features(X, plant))
            T.append(t_end)
            D.append(np.full(len(t_end), done + i, np.int16))
        done += n
        b += 1
        print(f"  null: {done}/{a.null_days} days simulated ({(time.time() - t0) / 60:.1f} min)", flush=True)
    out = {"F": np.concatenate(F), "t_end": np.concatenate(T), "day": np.concatenate(D), "key": key}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, F=out["F"], t_end=out["t_end"], day=out["day"], key=json.dumps(key))
    print(f"  wrote {cache}", flush=True)
    return out


def null_blocks(scores: np.ndarray, null: dict) -> np.ndarray:
    """Block maxima per simulated day, days separated by a -inf block (no episode spans two days)."""
    parts = []
    for d in np.unique(null["day"]):
        m = null["day"] == d
        parts += [block_max(scores[m], null["t_end"][m]), np.array([-np.inf], np.float32)]
    return np.concatenate(parts)


def eval_runs(corpus: Path, plant: dict, stride: int) -> dict:
    """Val + test runs of every family: per run, windows ending every stride s and their features."""
    runs = pd.read_parquet(corpus / "runs.parquet")
    att = runs[(runs["kind"] == "attack") & runs["split"].isin(["val", "test"])].reset_index(drop=True)
    arrays = _runs_and_arrays(corpus, att)
    per = []
    for _, r in att.iterrows():
        X, t_end = windows_ending(arrays[int(r["run_id"])], stride)
        per.append({"run_id": int(r["run_id"]), "family": r["family"], "rung": r["rung"], "split": r["split"],
                    "i0": int(math.ceil(float(r["onset_s"]))), "n": len(arrays[int(r["run_id"])]),
                    "harm_s": float(r["harm_s"]), "delay_A": float(r["delay_A"]), "delay_B": float(r["delay_B"]),
                    "F": features(X, plant), "t_end": t_end})
    return {"runs": per}


def benign_days(corpus: Path, plant: dict, stride: int, split: str = "test") -> list[dict]:
    runs = pd.read_parquet(corpus / "runs.parquet")
    ben = runs[(runs["kind"] == "benign") & (runs["split"] == split)]
    arrays = _runs_and_arrays(corpus, ben)
    out = []
    for rid, arr in arrays.items():
        X, t_end = windows_ending(arr, stride)
        out.append({"run_id": rid, "F": features(X, plant), "t_end": t_end, "hours": len(arr) / 3600})
    return out


def real_day(path: Path, plant: dict, stride: int) -> dict:
    real = pd.read_parquet(path)
    real = real[real["seq"] >= 74].reset_index(drop=True)          # as phase2_detector
    arr = np.stack([np.rint(real["h1_m"].to_numpy() * 1000), np.rint(real["h2_m"].to_numpy() * 1000),
                    np.rint(real["q_in_lpm"].to_numpy() * 100), np.rint(real["q12_lpm"].to_numpy() * 100),
                    np.rint(real["q_out_lpm"].to_numpy() * 100), real["pump"].to_numpy()], axis=1).astype(np.int16)
    X, t_end = windows_ending(arr, stride)
    return {"F": features(X, plant), "t_end": t_end, "hours": len(arr) / 3600}


# ---------------------------------------------------------------- augmentation
def gate_dirs(gate_report: Path) -> dict:
    gate = json.loads(gate_report.read_text())["gate"]
    return {c: GEN_DIR[g] for c, g in gate.items() if g}


_PRINTED: set = set()


def invariant_windows(ben: np.ndarray, n: int, kinds: tuple, plant: dict, rng: np.random.Generator) -> np.ndarray:
    """Invariant-guided synthesis (26 Nov): real benign windows, each with one benign invariant broken.
    Magnitudes from the plant and sensor model (tank 600 mm, level noise 1.5 mm, Qpump), not from attacks."""
    X = ben[rng.integers(0, len(ben), size=n)].astype(np.float64)
    qpump = float(plant["Qpump"]) * 60000.0 * 100.0               # m3/s -> L/min -> cL/min register
    kind = rng.integers(0, len(kinds), size=n)
    tank = rng.integers(0, 2, size=n)                              # channel 0 = h1, 1 = h2
    for i in range(n):
        k, ch = kinds[kind[i]], int(tank[i])
        if k == "res_high":                                        # extra level noise, sigma 1-5 mm
            X[i, ch] += rng.normal(0.0, rng.uniform(1.0, 5.0), WIN)
        elif k == "res_low":                                       # level smoothed (centred moving average)
            L = int(rng.integers(5, 16))
            xp = np.pad(X[i, ch], (L // 2, L - 1 - L // 2), mode="reflect")
            X[i, ch] = np.convolve(xp, np.ones(L) / L, mode="valid")
        elif k == "offset":                                        # constant offset, log-uniform 1-300 mm
            X[i, ch] += rng.choice((-1.0, 1.0)) * float(np.exp(rng.uniform(0.0, np.log(300.0))))
        elif k == "stuck":                                         # level held from a random second (>= 10 s)
            s0 = int(rng.integers(0, WIN - 10))
            X[i, ch, s0:] = X[i, ch, s0]
        elif k == "inflow_pump":                                   # q_in = Qpump * (1 - pump) from s0
            s0 = int(rng.integers(0, WIN - 10))
            X[i, 2, s0:] = qpump * (1.0 - X[i, 5, s0:])
        elif k == "pump_flip":                                     # pump register inverted alone from s0 (28 Nov)
            s0 = int(rng.integers(0, WIN - 10))
            X[i, 5, s0:] = 1.0 - X[i, 5, s0:]
        elif k == "pump_switch":                                   # pump and q_in inverted together from s0
            s0 = int(rng.integers(0, WIN - 10))
            X[i, 5, s0:] = 1.0 - X[i, 5, s0:]
            X[i, 2, s0:] = qpump * X[i, 5, s0:]
    return np.clip(np.rint(X), 0, 32767).astype(np.int16)


def gen_tag(fold: str, a) -> str:
    """Fold-model tag: loao-F (3.6) or sigout-F1+F2+... (withheld set, canonical order)."""
    if not a.withhold:
        return f"loao-{fold}"
    return "sigout-" + "+".join(f for f in ATTACK_FAMILIES if f in a.withhold)


def augment(arm: str, fold: str, known: list[str], base: dict, a, plant: dict, gdirs: dict,
            rng: np.random.Generator, seed: int) -> np.ndarray:
    """Extra windows (labelled attack) for one arm, fold and seed."""
    n_k = a.n_aug // len(known)
    tag = gen_tag(fold, a)
    banned = {CLASSES.index(w) for w in {fold, *a.withhold}}

    def take(X, n):
        if len(X) == 0:
            raise SystemExit(f"{arm}/{fold}: no windows to take")
        return X[rng.choice(len(X), size=n, replace=len(X) < n)]

    def reproduced(n_per):
        parts = []
        for fam in known:
            d = Path(gdirs[fam].format(tag=tag)) / "synthetic.npz"
            z = np.load(d)
            assert not (set(z["y"].tolist()) & banned), f"{d} contains a withheld family"
            Xs = z["X"][z["y"] == CLASSES.index(fam)]
            parts.append(take(Xs, n_per))
        return np.concatenate(parts)

    def interpolated_all():
        z = np.load(Path(VAE_DIR.format(tag=tag)) / "interpolated.npz")
        used = set(z["family_a"].tolist()) | set(z["family_b"].tolist())      # class indices
        assert not (used & banned), f"interpolated windows ({tag}) contain a withheld family"
        return z["X"]

    def interpolated(n):
        return take(interpolated_all(), n)

    if arm == "none":
        return np.zeros((0, len(CHANNELS), WIN), np.int16)
    if arm == "reproduced":
        return reproduced(n_k)
    if arm == "interpolated":
        return interpolated(n_k * len(known))
    if arm == "both":
        return np.concatenate([reproduced(n_k // 2), interpolated(n_k * len(known) // 2)])
    if arm == "interp_nolowvar":                     # check arm (26 Nov): interpolated without smooth windows
        Xi = interpolated_all()
        thr = float(np.nanquantile(features(base["X"][base["y"] == 0], plant)[:, I_RES1_SD], 0.01))
        keep = features(Xi, plant)[:, I_RES1_SD] >= thr
        if fold not in _PRINTED:
            _PRINTED.add(fold)
            print(f"    interp_nolowvar: removed {int((~keep).sum())}/{len(Xi)} interpolated windows with residual SD "
                  f"below {thr:.3f} mm/s (1st percentile of real benign training windows)", flush=True)
        if not keep.any():
            raise SystemExit(f"interp_nolowvar/{fold}: every interpolated window is below the benign 1st percentile")
        return take(Xi[keep], n_k * len(known))
    if arm == "interp_nosmooth2":                    # check arm (26 Nov, after the generator check; post hoc)
        Xi = interpolated_all()
        Fben = features(base["X"][base["y"] == 0], plant)
        t1 = float(np.nanquantile(Fben[:, I_RES1_SD], 0.01))
        t2 = float(np.nanquantile(Fben[:, I_RES2_SD], 0.01))
        Fi = features(Xi, plant)
        low1, low2 = Fi[:, I_RES1_SD] < t1, Fi[:, I_RES2_SD] < t2
        keep = ~(low1 | low2)
        if ("s2", fold) not in _PRINTED:
            _PRINTED.add(("s2", fold))
            print(f"    interp_nosmooth2: tank-1 residual SD below {t1:.3f} in {int(low1.sum())}/{len(Xi)}, tank-2 below "
                  f"{t2:.3f} in {int(low2.sum())}/{len(Xi)}; kept {int(keep.sum())} (benign 1st percentiles)", flush=True)
        if not keep.any():
            raise SystemExit(f"interp_nosmooth2/{fold}: no interpolated window is above both benign 1st percentiles")
        return take(Xi[keep], n_k * len(known))
    if arm in ("invariant", "invariant_onesided", "invariant_clean"):
        kinds = (INV_KINDS if arm == "invariant" else CLEAN_KINDS if arm == "invariant_clean"
                 else tuple(k for k in INV_KINDS if k != "res_low"))
        return invariant_windows(base["X"][base["y"] == 0], a.n_aug, kinds, plant, rng)
    if arm == "naive":
        parts = []
        for fam in known:
            parts.append(take(base["X"][base["y"] == CLASSES.index(fam)], n_k))
        X = np.concatenate(parts).astype(np.float64)
        s = rng.uniform(0.95, 1.05, size=(len(X), 1, 1))
        for ch in (0, 1, 3, 4):                                    # h1, h2, q12, q_out
            X[:, ch, :] = X[:, ch, :] * s[:, 0] + rng.normal(0.0, 1.0, size=X[:, ch, :].shape)
        return np.clip(np.rint(X), 0, 32767).astype(np.int16)
    if arm == "extra_real":
        w = build_windows(a.extra, splits=("train", "val", "test"), families=known, include_benign=False,
                          max_per_class=n_k, seed=seed)
        return w["X"]
    if arm == "oracle":
        w = build_windows(a.corpus, splits=("train",), families=(fold,), include_benign=False,
                          max_per_class=8000, seed=20261117)
        return w["X"]
    raise ValueError(arm)


# ---------------------------------------------------------------- one fold
def run_fold(fold: str, a, plant: dict, null: dict, ev: dict, ben: list, real: dict, gdirs: dict) -> dict:
    known = [f for f in ATTACK_FAMILIES if f != fold and f not in a.withhold]
    print(f"  known families: {', '.join(known)}", flush=True)
    base = build_windows(a.corpus, splits=("train",), families=known, include_benign=True,
                         max_per_class=8000, seed=20261117)
    for wf in [fold, *a.withhold]:
        assert CLASSES.index(wf) not in set(base["y"].tolist()), f"withheld family {wf} in training data"
    Fb, yb = features(base["X"], plant), (base["y"] > 0).astype(int)
    runs = [r for r in ev["runs"] if r["family"] == fold]
    res = {"known": known, "train_counts": base["counts"], "eval_runs": len(runs),
           "eval_rungs": sorted({r["rung"] for r in runs}), "arms": {}}
    per_run = {}
    for arm in a.arms:
        det = np.zeros((len(a.seed_list), len(runs)))
        bh = np.zeros_like(det)
        pre = np.zeros_like(det)
        delays, thrs, fa_ben, fa_real, n_aug, diag = [], [], [], [], 0, None
        for si, seed in enumerate(a.seed_list):
            rng = np.random.default_rng([seed, ARMS.index(arm), ATTACK_FAMILIES.index(fold)])
            Xa = augment(arm, fold, known, base, a, plant, gdirs, rng, seed)
            Fa = features(Xa, plant)
            n_aug = len(Xa)
            if si == 0 and len(Fa):
                diag = {"n": int(len(Fa)),
                        "share_res1_sd_below_0p5": round(float((Fa[:, I_RES1_SD] < 0.5).mean()), 4),
                        "share_inflow_pump_violated": round(float((Fa[:, I_X] > 0).mean()), 4),
                        "mean_abs_a1_mm": round(float(np.abs(Fa[:, I_A1_MEAN]).mean()), 2)}
            F = np.concatenate([Fb, Fa]) if len(Fa) else Fb
            y = np.concatenate([yb, np.ones(len(Fa), int)]) if len(Fa) else yb
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, class_weight="balanced",
                                                 early_stopping=False, random_state=seed)
            clf.fit(F, y)
            thr = solve(null_blocks(clf.decision_function(null["F"]), null), a.far_per_day * a.null_days, False)
            thrs.append(float(thr))
            fa_ben.append(int(sum(fa_episodes(clf.decision_function(d["F"]), d["t_end"], thr) for d in ben)))
            fa_real.append(fa_episodes(clf.decision_function(real["F"]), real["t_end"], thr))
            for ri, r in enumerate(runs):
                al = clf.decision_function(r["F"]) > thr
                post = np.flatnonzero(al & (r["t_end"] >= r["i0"]))
                d = float(r["t_end"][post[0]] - r["i0"]) if len(post) else math.inf
                det[si, ri] = math.isfinite(d)
                bh[si, ri] = d < r["harm_s"]
                pre[si, ri] = bool((al & (r["t_end"] >= WARM) & (r["t_end"] < r["i0"])).any())
                if math.isfinite(d):
                    delays.append(d)
        hours_real = real["hours"]
        exp_real = a.far_per_day * hours_real / 24
        med = int(np.median(fa_real))
        lo, hi = poisson_ci(med)
        per_run[arm] = {"bh": bh.mean(axis=0), "det": det.mean(axis=0)}
        res["arms"][arm] = {
            "n_aug": int(n_aug), "aug_diagnostics": diag,
            "before_harm_rate": round(float(bh.mean()), 4), "detected_rate": round(float(det.mean()), 4),
            "before_harm_rate_per_seed": [round(float(x), 4) for x in bh.mean(axis=1)],
            "median_delay_s": float(np.median(delays)) if delays else None,
            "pre_onset_fa_share": round(float(pre.mean()), 4),
            "threshold_per_seed": [round(t, 4) for t in thrs],
            "fa_test_benign_days_per_seed": fa_ben,
            "fa_real_day_per_seed": fa_real,
            "real_day": {"hours": round(hours_real, 2), "expected": round(exp_real, 3), "median": med,
                         "ci95": [round(lo, 2), round(hi, 2)], "consistent": bool(lo <= exp_real <= hi)},
            # P3 additions (9 Dec 2026): per-run values (mean over seeds), in eval_runs order, for paired contrasts
            "per_run_run_id": [int(r["run_id"]) for r in runs],
            "per_run_before_harm": [round(float(x), 4) for x in bh.mean(axis=0)],
            "per_run_detected": [round(float(x), 4) for x in det.mean(axis=0)],
        }
        print(f"    {arm:<13} before harm {bh.mean():.3f}  detected {det.mean():.3f}  "
              f"median delay {res['arms'][arm]['median_delay_s'] if delays else '-'} s  "
              f"FA test days {np.mean(fa_ben):.1f}  FA real day {fa_real}  (n_aug {n_aug})", flush=True)

    # contrasts (paired cluster bootstrap over runs; per-run values are means over seeds)
    con = {}
    if "none" in per_run:
        for arm in per_run:
            if arm == "none":
                continue
            con[f"{arm}-none"] = boot_diff(per_run[arm]["bh"], per_run["none"]["bh"], a.boot, a.seed_list[0])
            con[f"{arm}-none_detected"] = boot_diff(per_run[arm]["det"], per_run["none"]["det"], a.boot,
                                                    a.seed_list[0])
    if "invariant" in per_run and "invariant_onesided" in per_run:
        con["invariant-invariant_onesided"] = boot_diff(per_run["invariant"]["bh"], per_run["invariant_onesided"]["bh"],
                                                        a.boot, a.seed_list[0])
    if "invariant" in per_run and "invariant_clean" in per_run:
        con["invariant_clean-invariant"] = boot_diff(per_run["invariant_clean"]["bh"], per_run["invariant"]["bh"],
                                                     a.boot, a.seed_list[0])
    if "naive" in per_run and "invariant_onesided" in per_run:
        con["invariant_onesided-naive"] = boot_diff(per_run["invariant_onesided"]["bh"], per_run["naive"]["bh"],
                                                    a.boot, a.seed_list[0])
    if "interpolated" in per_run and "interp_nosmooth2" in per_run:
        con["interpolated-interp_nosmooth2"] = boot_diff(per_run["interpolated"]["bh"], per_run["interp_nosmooth2"]["bh"],
                                                         a.boot, a.seed_list[0])
    if "interpolated" in per_run and "interp_nolowvar" in per_run:
        con["interpolated-interp_nolowvar"] = boot_diff(per_run["interpolated"]["bh"], per_run["interp_nolowvar"]["bh"],
                                                        a.boot, a.seed_list[0])
    if "naive" in per_run:
        for arm in SYNTHETIC_ARMS:
            if arm in per_run:
                con[f"{arm}-naive"] = boot_diff(per_run[arm]["bh"], per_run["naive"]["bh"], a.boot, a.seed_list[0])
    res["contrasts"] = con
    if "none" in per_run:
        res["headroom"] = {"none_before_harm": res["arms"]["none"]["before_harm_rate"],
                           "no_headroom": bool(res["arms"]["none"]["before_harm_rate"] >= 0.95)}
    gain = {}
    for arm in SYNTHETIC_ARMS:
        if arm in per_run and "none" in per_run and "naive" in per_run:
            gain[arm] = bool(con[f"{arm}-none"]["ci95"][0] > 0 and con[f"{arm}-naive"]["ci95"][0] > 0
                             and res["arms"][arm]["real_day"]["consistent"])
    res["gain"] = gain
    if fold == NEG_CONTROL:
        chance = float(np.mean([1 - math.exp(-a.far_per_day * (r["n"] - r["i0"]) / 86400) for r in runs]))
        res["negative_control"] = {"chance_detected": round(chance, 4), "arms": {
            arm: {"detected": res["arms"][arm]["detected_rate"],
                  "ci95": boot_mean_ci(per_run[arm]["det"], a.boot, a.seed_list[0]),
                  "leakage_flag": bool(boot_mean_ci(per_run[arm]["det"], a.boot, a.seed_list[0])[0] > chance)}
            for arm in per_run}}
    for k, v in con.items():
        if not k.endswith("_detected"):
            print(f"      {k:<26} {v['diff']:+.3f}  95 % CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", flush=True)
    if gain:
        print(f"      gain (pre-registered rule): " + "  ".join(f"{k} {'YES' if v else 'no'}" for k, v in gain.items()),
              flush=True)
    return res


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/processed/phase3_corpus_v1")
    ap.add_argument("--extra", default="data/processed/phase3_corpus_x1", help="extension corpus (extra_real arm)")
    ap.add_argument("--real", default="data/processed/baseline_v1.parquet", help="released real day (held out)")
    ap.add_argument("--config", default="configs/twin.yaml")
    ap.add_argument("--gate-report", default="reports/phase3_c2st.json")
    ap.add_argument("--families", default="all", help="comma list of withheld families or 'all'")
    ap.add_argument("--arms", default="all", help=f"comma list or 'all' ({', '.join(ARMS)}); "
                                                  f"(generator arms read the loao-F or sigout-<set> fold models)")
    ap.add_argument("--withhold", default="", help="diagnostic: comma list of families withheld together")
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
    ap.add_argument("--out", default="reports/phase3_loao.json")
    ap.add_argument("--mlflow-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    ap.add_argument("--experiment", default="phase3-generative")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)       # nan-statistics of fully masked windows
    t_start = time.time()
    a.corpus, a.extra = Path(a.corpus), Path(a.extra)
    folds = list(ATTACK_FAMILIES) if a.families == "all" else [f.strip() for f in a.families.split(",")]
    a.withhold = [x.strip() for x in a.withhold.split(",") if x.strip()]
    if a.withhold:
        for x in a.withhold:
            if x not in ATTACK_FAMILIES:
                ap.error(f"unknown family {x} in --withhold")
        for f in folds:
            if f not in a.withhold:
                ap.error(f"--families {f} is not in --withhold {a.withhold}")
    a.arms = list(ARMS) if a.arms == "all" else [x.strip() for x in a.arms.split(",")]
    for f in folds:
        if f not in ATTACK_FAMILIES:
            ap.error(f"unknown family {f}")
    for x in a.arms:
        if x not in ARMS:
            ap.error(f"unknown arm {x}")
    a.seed_list = [a.seed + i for i in range(a.seeds)]
    cfg = yaml.safe_load(open(a.config))
    plant = cfg["plant"]
    gdirs = gate_dirs(Path(a.gate_report))
    missing = []
    for f in folds:
        tag = gen_tag(f, a)
        known_f = [k for k in ATTACK_FAMILIES if k != f and k not in a.withhold]
        if any(x in a.arms for x in ("reproduced", "both")):
            missing += [str(Path(gdirs[k].format(tag=tag)) / "synthetic.npz") for k in known_f
                        if not (Path(gdirs[k].format(tag=tag)) / "synthetic.npz").exists()]
        if any(x in a.arms for x in ("interpolated", "both", "interp_nolowvar", "interp_nosmooth2")):
            vi = Path(VAE_DIR.format(tag=tag)) / "interpolated.npz"
            missing += [] if vi.exists() else [str(vi)]
    if missing:
        raise SystemExit("generator outputs missing (train the fold models first, or drop the generator arms):\n  "
                         + "\n  ".join(sorted(set(missing))))
    print(f"3.6 LOAO  folds {folds}  arms {a.arms}  seeds {a.seed_list}  n_aug {a.n_aug}  stride {a.stride} s"
          + (f"\nDIAGNOSTIC (post hoc): withheld together {a.withhold}" if a.withhold else ""))
    print(f"reproduced arm from the 3.4 gate: " + ", ".join(f"{c} {Path(d).name.split('_')[0]}" for c, d in gdirs.items()))
    if "extra_real" in a.arms and not (a.extra / "runs.parquet").exists():
        raise SystemExit(f"extension corpus {a.extra} missing - build it first (see the 3.6 steps)")

    null = null_features(a, cfg, plant)
    print(f"null: {len(null['F'])} windows over {a.null_days} days", flush=True)
    ev = eval_runs(a.corpus, plant, a.stride)
    ben = benign_days(a.corpus, plant, a.stride)
    real = real_day(Path(a.real), plant, a.stride)
    print(f"evaluation runs (val + test): " + "  ".join(
        f"{f} {sum(r['family'] == f for r in ev['runs'])}" for f in ATTACK_FAMILIES))
    print(f"false-alarm checks: {len(ben)} test benign days, released day {real['hours']:.2f} h "
          f"({(time.time() - t_start) / 60:.1f} min)", flush=True)

    phys = {}
    for f in ATTACK_FAMILIES:
        rr = [r for r in ev["runs"] if r["family"] == f]
        if rr:
            phys[f] = {arm: {"detected": round(float(np.mean([math.isfinite(r[f"delay_{arm}"]) for r in rr])), 4),
                             "before_harm": round(float(np.mean([r[f"delay_{arm}"] < r["harm_s"] for r in rr])), 4)}
                       for arm in ("A", "B")}
    print("Phase 2 physics arms on the same runs (no training): " + "  ".join(
        f"{f} A {v['A']['before_harm']:.2f}/B {v['B']['before_harm']:.2f}" for f, v in phys.items()))

    results = {}
    for f in folds:
        print(f"\nfold: {f} withheld ({sum(r['family'] == f for r in ev['runs'])} evaluation runs)", flush=True)
        results[f] = run_fold(f, a, plant, null, ev, ben, real, gdirs)
        print(f"  fold {f} done ({(time.time() - t_start) / 60:.1f} min)", flush=True)

    gains = {f: [arm for arm, g in r.get("gain", {}).items() if g] for f, r in results.items()}
    det_gain = {f: v for f, v in gains.items() if f in DETECTABLE and v}
    verdict = ("POSITIVE: gain on " + ", ".join(f"{f} ({'/'.join(v)})" for f, v in det_gain.items())) if det_gain \
        else "NEGATIVE: no synthetic arm gains on any detectable family under the pre-registered rule"
    if not any(x in a.arms for x in SYNTHETIC_ARMS):
        verdict = "n/a - no synthetic arm in this run (diagnostic: read the headroom lines)"
    label = ("RQ1 part 2 (pre-registered rule)" if not a.withhold else
             "invariant_clean check, closeout (3.6 gain rule; post hoc, labelled)" if "invariant_clean" in a.arms else
             "invariant-guided arm, follow-up (3.6 gain rule)" if "invariant" in a.arms else
             "post hoc generator check (3.6 gain rule)" if any(x in a.arms for x in SYNTHETIC_ARMS) else "diagnostic")
    print(f"\n{label}: {verdict}")
    if "invariant_clean" in a.arms:
        ic_gain = [f for f, r in results.items() if r.get("gain", {}).get("invariant_clean")]
        print("  invariant_clean arm (the arm this run tests): "
              + (f"GAIN on {', '.join(ic_gain)}" if ic_gain else "no gain on any withheld family"))
    elif "invariant" in a.arms:
        inv_gain = [f for f, r in results.items() if r.get("gain", {}).get("invariant")]
        print("  invariant arm (the arm this run tests): "
              + (f"GAIN on {', '.join(inv_gain)}" if inv_gain else "no gain on any withheld family"))
    for f, r in results.items():
        if "headroom" in r:
            print(f"  headroom {f:<12} none arm before harm {r['headroom']['none_before_harm']:.3f}"
                  f"{'  (no headroom)' if r['headroom']['no_headroom'] else ''}")
    if NEG_CONTROL in results and "negative_control" in results[NEG_CONTROL]:
        nc = results[NEG_CONTROL]["negative_control"]
        flags = [arm for arm, v in nc["arms"].items() if v["leakage_flag"]]
        print(f"  negative control {NEG_CONTROL}: chance {nc['chance_detected']:.3f}; "
              f"leakage flag: {', '.join(flags) if flags else 'none'}")
    if "replay" in results and any(results["replay"].get("gain", {}).values()):
        print("  replay: an arm gains - examine whether its alarms sit at the splices (seam check) before reading it")

    report = {
        "step": "3.6 leave-one-attack-out" + (" - diagnostic, withheld together: " + ",".join(a.withhold) if a.withhold else ""),
        "withhold": a.withhold, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": git_head(), "config_md5": md5(Path(a.config)),
        "design": {"detector": "HistGradientBoostingClassifier(max_iter=200, lr=0.1, class_weight=balanced, "
                               "early_stopping=False) on 17 physics features, benign vs attack",
                   "arms": a.arms, "seeds": a.seed_list, "n_aug": a.n_aug, "stride_s": a.stride,
                   "far_per_day": a.far_per_day, "null": null["key"], "boot": a.boot,
                   "gate_dirs": gdirs, "vae_dir": VAE_DIR, "extra_corpus": str(a.extra),
                   "primary_metric": "detected before harm", "detectable": list(DETECTABLE),
                   "negative_control": NEG_CONTROL},
        "physics_arms_same_runs": phys,
        "folds": results, "gains": gains, "verdict": verdict,
        "runtime_min": round((time.time() - t_start) / 60, 1),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nwrote {out}  (total {(time.time() - t_start) / 60:.1f} min)")

    if not a.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(a.mlflow_uri)
        mlflow.set_experiment(a.experiment)
        sfx = "_invclean" if "invariant_clean" in a.arms else "_inv" if "invariant" in a.arms else "_gen" if any(x in a.arms for x in SYNTHETIC_ARMS) else ""
        rname = (f"sigout_{'-'.join(a.withhold)}{sfx}_s{a.seed}"
                 if a.withhold else f"loao_s{a.seed}")
        with mlflow.start_run(run_name=rname) as run:
            mlflow.set_tags({"phase": "3", "step": "3.6-diag" if a.withhold else "3.6", "model": "loao-hgb"})
            mlflow.log_params({"folds": ",".join(folds), "arms": ",".join(a.arms), "seeds": a.seeds,
                               "withhold": ",".join(a.withhold) or "-",
                               "seed": a.seed, "n_aug": a.n_aug, "stride": a.stride,
                               "null_days": a.null_days, "null_seed": a.null_seed})
            for f, r in results.items():
                for arm, v in r["arms"].items():
                    mlflow.log_metrics({f"{f}_{arm}_before_harm": v["before_harm_rate"],
                                        f"{f}_{arm}_detected": v["detected_rate"]})
            mlflow.log_artifact(str(out))
            print(f"MLflow run {run.info.run_id} ({a.experiment}); artifact_uri {run.info.artifact_uri}")


if __name__ == "__main__":
    sys.exit(main())
