#!/usr/bin/env python
"""Phase 3, step 3.3 - class-conditional TabDDPM over 60 s telemetry windows (RO1).

Second generator, beside the WGAN-GP of step 3.2, on exactly the same training windows
(phase3_windows.build_windows, training split, at most 8,000 per class, same seed). TabDDPM
(Kotelnikov et al., ICML 2023) is used through its official diffusion module, vendored
unmodified in scripts/vendor/tab_ddpm (yandex-research/tab-ddpm, commit b476257, MIT licence):
Gaussian diffusion for numerical features, an MLP denoiser conditioned on the class label.

A window is one table row of 360 numerical features: h1, h2, q_in, q12, q_out and pump at
60 time steps, channel-major. The pump register (0/1) is declared numerical, not categorical:
the module feeds categorical features to the denoiser as log one-hot vectors (entries 0 and
-69), and with 60 of them the denoiser did not learn at all in a sandbox check (noise-prediction
loss stuck at 1.00), whereas with all features numerical it learned. Generated pump values are
rounded to 0/1.

Recipe as in the official pipeline (scripts/train.py, scripts/sample.py, lib/data.py):
quantile normalisation (QuantileTransformer, normal output, n_quantiles = clip(N/30, 10, 1000));
AdamW, weight decay 0, learning rate decayed linearly to zero; MSE noise-prediction loss, cosine
schedule, 1,000 diffusion steps; EMA (0.999) kept, samples drawn from the final weights as the
official pipeline does. Hyperparameters from the official tuned config of the benchmark dataset
closest in size (higgs-small, ~62,000 rows: 30,000 steps, batch 4096, lr 1.048e-3). Width adapted
to 360 inputs: MLP [1024, 1024, 1024, 1024] (inside the official search space; a ReLU MLP needs
width >= 2 x 360 to pass its input through) and dim_t = 512 instead of 128 (the input is first
projected to dim_t dimensions).

--denoiser mlp-skip (not published TabDDPM): noise prediction = sqrt(1 - abar_t) x_t + MLP, so the
MLP learns a residual. In sandbox tests the published denoiser's sampling diverged at 360 inputs
(almost all generated values far outside the training range, with cosine or linear schedule): its
noise prediction at the highest diffusion steps stays poor because the MLP must learn an identity
map over 360 inputs, and the cosine schedule's last step multiplies that error about 32 times. The
residual variant did not diverge in the same way. Both are run; which one is carried forward is
fixed in advance (Phase 3 record, 3.3 design).

Physics-agnostic, like the WGAN-GP: nothing about the plant enters the model. The quantile
normalisation is TabDDPM's own preprocessing (--normalization standard is the other official
option); it differs from the WGAN-GP's fixed affine scaling.

Every --eval-every steps (300 windows per class) and at the end (--n-sample per class) the
physics fingerprint of the synthetic windows is compared with real validation windows, as in
step 3.2, and the fraction of generated (normalised) values outside the training range is
reported: above 1 % the sampling has diverged. Output in models/phase3/tabddpm/<run>/:
generator.pt (weights, EMA weights, config), normalizer.pkl, synthetic.npz, fingerprint.json;
all logged to MLflow (experiment phase3-generative).

    python scripts/phase3_tabddpm.py --steps 500 --eval-every 250 --n-sample 200 --no-mlflow --out /tmp/tabddpm_smoke
    python scripts/phase3_tabddpm.py                                  # published denoiser, full model
    python scripts/phase3_tabddpm.py --denoiser mlp-skip              # residual variant, full model
    python scripts/phase3_tabddpm.py --exclude-family replay          # one LOAO fold
    python scripts/phase3_tabddpm.py --exclude-family fab_clean,freeze ...   # 3.6 signature-out check (run name sigout-fab_clean+freeze)
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pickle
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.preprocessing import QuantileTransformer, StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor"))
from phase3_windows import ATTACK_FAMILIES, CHANNELS, CLASSES, WIN, build_windows  # noqa: E402
from phase3_wgan import FP_KEYS, LIMITS, fingerprint, git_head, print_fp  # noqa: E402
from tab_ddpm import GaussianMultinomialDiffusion, MLPDiffusion  # noqa: E402

N_NUM = 6 * WIN                     # h1, h2, q_in, q12, q_out, pump x 60, all numerical
K_CAT = np.array([0])               # no categorical features (module convention)


def to_rows(X: np.ndarray) -> np.ndarray:
    """(N, 6, 60) int registers -> (N, 360) float64, channel-major."""
    return X.reshape(len(X), N_NUM).astype(np.float64)


def to_windows(num: np.ndarray) -> np.ndarray:
    """Inverse of to_rows, quantised to the register lattice (pump rounded to 0/1)."""
    X = np.rint(num.reshape(len(num), 6, WIN))
    for c, (lo, hi) in enumerate(LIMITS):
        X[:, c] = np.clip(X[:, c], lo, hi)
    return X.astype(np.int16)


class SkipDenoiser(torch.nn.Module):
    """Optional variant (--denoiser mlp-skip), not part of published TabDDPM: the noise prediction
    is sqrt(1 - abar_t) * x_t + MLP(x_t, t, y), so the MLP learns only a residual. sqrt(1 - abar_t) x_t
    is the exact noise predictor when the data are standard normal and is near-exact at high t,
    where an MLP without skip connections has to learn an identity map over all 360 inputs."""

    def __init__(self, mlp, sqrt_one_minus_abar):
        super().__init__()
        self.mlp = mlp
        self.register_buffer("c", sqrt_one_minus_abar.clone().float())

    def forward(self, x, timesteps, y=None):
        return self.c[timesteps][:, None] * x + self.mlp(x, timesteps, y=y)


def update_ema(target, source, rate=0.999):           # as tab-ddpm scripts/utils_train.py
    for t, s in zip(target, source):
        t.detach().mul_(rate).add_(s.detach(), alpha=1 - rate)


@torch.no_grad()
def generate(diffusion, qt, classes, n, batch, zlo, zhi, ncls=len(CLASSES)):
    """n windows per class; also the fraction of generated normalised values outside the
    per-feature range of the training data (a sampling-divergence check)."""
    out_X, out_y, n_nan, n_out, n_val = [], [], 0, 0, 0
    for c in classes:
        y_dist = torch.zeros(ncls)
        y_dist[c] = 1.0
        done = 0
        while done < n:
            b = min(batch, n - done)
            with contextlib.redirect_stdout(io.StringIO()):          # the module prints every timestep
                s, _ = diffusion.sample(b, y_dist)
            s = s.numpy()
            ok = ~np.isnan(s).any(axis=1)
            n_nan += int((~ok).sum())
            s = s[ok]
            if len(s) == 0:
                continue
            n_out += int(((s < zlo) | (s > zhi)).sum())
            n_val += s.size
            num = qt.inverse_transform(s[:, :N_NUM].astype(np.float64))
            out_X.append(to_windows(num))
            out_y.append(np.full(len(s), c, np.int64))
            done += len(s)
    return np.concatenate(out_X), np.concatenate(out_y), n_nan, n_out / max(n_val, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/processed/phase3_corpus_v1")
    ap.add_argument("--config", default="configs/twin.yaml")
    ap.add_argument("--exclude-family", default="none",
                    help=f"none, one of {', '.join(ATTACK_FAMILIES)} (LOAO fold), or a comma list (3.6 signature-out check)")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=0.0010482394930684048, help="official higgs-small tuned value")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--d-layers", default="1024,1024,1024,1024")
    ap.add_argument("--dim-t", type=int, default=512)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--scheduler", default="cosine")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--denoiser", default="mlp", choices=("mlp", "mlp-skip"),
                    help="mlp = published MLPDiffusion; mlp-skip = residual variant (SkipDenoiser)")
    ap.add_argument("--normalization", default="quantile", choices=("quantile", "standard"),
                    help="official TabDDPM options (lib/data.py normalize)")
    ap.add_argument("--max-per-class", type=int, default=8000)
    ap.add_argument("--stride-attack", type=int, default=30)
    ap.add_argument("--stride-benign", type=int, default=60)
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--n-sample", type=int, default=2000, help="windows per class saved at the end")
    ap.add_argument("--sample-batch", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261117, help="same as step 3.2: identical training windows")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="models/phase3/tabddpm")
    ap.add_argument("--mlflow-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    ap.add_argument("--experiment", default="phase3-generative")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()

    plant = yaml.safe_load(open(a.config))["plant"]
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else
                       (a.device if a.device != "auto" else "cpu"))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    excl_list = [] if a.exclude_family == "none" else [f.strip() for f in a.exclude_family.split(",") if f.strip()]
    for f in excl_list:
        if f not in ATTACK_FAMILIES:
            ap.error(f"--exclude-family must be none or a comma list of {ATTACK_FAMILIES}")
    excl_list = [f for f in ATTACK_FAMILIES if f in excl_list]          # canonical order
    # one family -> the LOAO fold exactly as before (loao-F); several -> sigout-F1+F2+... (3.6 generator check)
    excl = None if not excl_list else (excl_list[0] if len(excl_list) == 1 else "+".join(excl_list))
    fold = "full" if not excl_list else (f"loao-{excl}" if len(excl_list) == 1 else f"sigout-{excl}")
    fams = tuple(f for f in ATTACK_FAMILIES if f not in excl_list)
    run_name = f"tabddpm{'' if a.denoiser == 'mlp' else '-skip'}_{fold}_s{a.seed}"
    out = Path(a.out) / run_name
    out.mkdir(parents=True, exist_ok=True)
    d_layers = [int(v) for v in a.d_layers.split(",")]

    t_load = time.time()
    tr = build_windows(a.corpus, splits=("train",), families=fams, stride_attack=a.stride_attack,
                       stride_benign=a.stride_benign, max_per_class=a.max_per_class, seed=a.seed)
    va = build_windows(a.corpus, splits=("val",), families=fams, stride_attack=a.stride_attack,
                       stride_benign=a.stride_benign, max_per_class=2000, seed=a.seed)
    classes = sorted(set(tr["y"].tolist()))
    for f in excl_list:
        assert CLASSES.index(f) not in classes, f"excluded family {f} present in training data"
    assert set(np.unique(tr["X"][:, 5]).tolist()) <= {0, 1}, "pump register not binary"
    Xn = to_rows(tr["X"])
    if a.normalization == "quantile":                                # as lib/data.py normalize
        qt = QuantileTransformer(output_distribution="normal", n_quantiles=max(min(len(Xn) // 30, 1000), 10),
                                 subsample=int(1e9), random_state=a.seed).fit(Xn)
    else:
        qt = StandardScaler().fit(Xn)
    Zn = qt.transform(Xn).astype(np.float32)
    zlo, zhi = Zn.min(axis=0) - 0.5, Zn.max(axis=0) + 0.5
    X = torch.from_numpy(Zn).to(dev)
    Y = torch.from_numpy(tr["y"]).long().to(dev)
    print(f"device {dev}; run {run_name}; windows loaded and normalised in {time.time() - t_load:.0f} s")
    print("  train: " + "  ".join(f"{k} {v}" for k, v in tr["counts"].items()))
    print("  val:   " + "  ".join(f"{k} {v}" for k, v in va["counts"].items()))

    d_in = N_NUM
    model = MLPDiffusion(d_in=d_in, num_classes=len(CLASSES), is_y_cond=True,
                         rtdl_params={"d_layers": d_layers, "dropout": 0.0}, dim_t=a.dim_t).to(dev)
    diffusion = GaussianMultinomialDiffusion(num_classes=K_CAT, num_numerical_features=N_NUM, denoise_fn=model,
                                             num_timesteps=a.timesteps, gaussian_loss_type="mse",
                                             scheduler=a.scheduler, device=dev).to(dev)
    if a.denoiser == "mlp-skip":
        model = SkipDenoiser(model, diffusion.sqrt_one_minus_alphas_cumprod).to(dev)
        diffusion._denoise_fn = model
    diffusion.train()
    ema = deepcopy(model)
    for p in ema.parameters():
        p.detach_()
    opt = torch.optim.AdamW(diffusion.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  denoiser: {a.denoiser} {d_layers}, dim_t {a.dim_t}, d_in {d_in}, {n_params / 1e6:.2f} M parameters; "
          f"{a.timesteps} diffusion steps ({a.scheduler})")

    params = {k: v for k, v in vars(a).items() if k not in ("mlflow_uri",)}
    params.update({"classes_trained": ",".join(CLASSES[c] for c in classes), "git_head": git_head(),
                   "train_windows": int(len(Y)), "device": str(dev), "torch": torch.__version__,
                   "n_params": n_params, "vendored": "yandex-research/tab-ddpm@b476257 (unmodified)",
                   "n_quantiles": int(getattr(qt, "n_quantiles_", 0))})
    mlf = None
    if not a.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(a.mlflow_uri)
        mlflow.set_experiment(a.experiment)
        mlf = mlflow.start_run(run_name=run_name)
        mlflow.log_params(params)
        mlflow.set_tags({"phase": "3", "step": "3.3", "model": "tabddpm" if a.denoiser == "mlp" else "tabddpm-skip",
                         "fold": fold})

    def log(metrics, step):
        if mlf is not None:
            import mlflow
            mlflow.log_metrics(metrics, step=step)

    def batches():                                                   # as lib.FastTensorDataLoader, endless
        n = len(Y)
        while True:
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, a.batch):
                idx = perm[i:i + a.batch]
                yield X[idx], Y[idx]

    it = batches()
    t0 = time.time()
    history, acc_m, acc_g, acc_n = [], 0.0, 0.0, 0
    for step in range(a.steps):
        xb, yb = next(it)
        loss_multi, loss_gauss = diffusion.mixed_loss(xb, {"y": yb})
        loss = loss_multi + loss_gauss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for g in opt.param_groups:                                   # official _anneal_lr, after the step
            g["lr"] = a.lr * (1 - step / a.steps)
        update_ema(ema.parameters(), model.parameters(), a.ema)
        acc_m += float(loss_multi) * len(yb)
        acc_g += float(loss_gauss) * len(yb)
        acc_n += len(yb)
        s1 = step + 1
        if s1 % 100 == 0 or s1 == a.steps:
            m = {"loss_multi": acc_m / acc_n, "loss_gauss": acc_g / acc_n}
            m["loss"] = m["loss_multi"] + m["loss_gauss"]
            log(m, s1)
            history.append({"step": s1, **m})
            acc_m, acc_g, acc_n = 0.0, 0.0, 0
            if s1 % 1000 == 0 or s1 == a.steps:
                print(f"  step {s1:>6}/{a.steps}  noise-prediction loss {m['loss_gauss']:.4f}  "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        if s1 % a.eval_every == 0 and s1 != a.steps:
            Xs, ys, _, oor = generate(diffusion, qt, classes, 300, a.sample_batch, zlo, zhi)
            fp = fingerprint(Xs, ys, va["X"], va["y"], classes, plant)
            log({f"fp_{cls}_{k}": v["synthetic"][k] for cls, v in fp.items()
                 for k in ("res1_sigma_mm_s", "res1_acf2", "a1_window_mean_abs_mm", "x_violation_rate")} |
                {"out_of_range": oor}, s1)
            print(f"    eval at {s1}: benign res1 sd {fp['benign']['synthetic']['res1_sigma_mm_s']:.3f}  "
                  f"X {fp['benign']['synthetic']['x_violation_rate']:.3f}  out-of-range {oor:.4f}", flush=True)

    train_min = (time.time() - t0) / 60
    t1 = time.time()
    Xs, ys, n_nan, oor = generate(diffusion, qt, classes, a.n_sample, a.sample_batch, zlo, zhi)
    sample_min = (time.time() - t1) / 60
    fp = fingerprint(Xs, ys, va["X"], va["y"], classes, plant)
    print_fp(fp, f"physics fingerprint at the end ({a.n_sample} synthetic vs up to 2000 real validation windows per class)")
    print(f"  generated values outside the training range (normalised, +/-0.5): {oor:.4f}"
          f"{'  <- sampling diverged' if oor > 0.01 else ''}")
    if n_nan:
        print(f"  note: {n_nan} sampled rows contained NaN and were redrawn")

    torch.save({"state_dict": model.state_dict(), "ema_state_dict": ema.state_dict(), "sampled_with": "final weights",
                "denoiser": a.denoiser, "d_in": d_in, "d_layers": d_layers, "dim_t": a.dim_t, "num_classes": len(CLASSES),
                "n_num": N_NUM, "pump": "numerical, rounded to 0/1", "normalization": a.normalization, "timesteps": a.timesteps, "scheduler": a.scheduler,
                "classes": CLASSES, "classes_trained": classes, "channels": CHANNELS, "win": WIN,
                "exclude_family": excl, "seed": a.seed}, out / "generator.pt")
    with open(out / "normalizer.pkl", "wb") as f:
        pickle.dump(qt, f)
    np.savez_compressed(out / "synthetic.npz", X=Xs, y=ys, classes=np.array(CLASSES))
    meta = {"step": "phase3 3.3 TabDDPM", "run": run_name,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "params": params, "train_minutes": round(train_min, 2), "sample_minutes": round(sample_min, 2),
            "nan_rows_redrawn": n_nan, "out_of_range_fraction": oor, "train_counts": tr["counts"], "val_counts": va["counts"],
            "fingerprint": fp, "loss_history": history[-50:]}
    (out / "fingerprint.json").write_text(json.dumps(meta, indent=2, default=float))
    if mlf is not None:
        import mlflow
        mlflow.log_metrics({"train_minutes": train_min, "sample_minutes": sample_min, "nan_rows_redrawn": n_nan,
                            "out_of_range_fraction": oor})
        for cls, v in fp.items():
            mlflow.log_metrics({f"final_{cls}_{k}": v["synthetic"][k] for k in FP_KEYS})
        mlflow.log_artifacts(str(out), artifact_path="tabddpm")
        print(f"\nMLflow run {mlf.info.run_id} ({a.experiment}); artifact_uri {mlf.info.artifact_uri}")
        mlflow.end_run()
    print(f"wrote {out}/generator.pt, normalizer.pkl, synthetic.npz ({len(ys)} windows), fingerprint.json; "
          f"training {train_min:.1f} min, sampling {sample_min:.1f} min")


if __name__ == "__main__":
    main()
