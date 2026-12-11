#!/usr/bin/env python
"""Phase 3, step 3.2 - class-conditional WGAN-GP over 60 s telemetry windows (RO1).

Data: windows of corpus v1 (scripts/phase3_windows.py), training split only; the validation
split is the reference for the in-training fingerprint. Eight classes: benign and the seven
attack families. With --exclude-family F the family F is left out of training entirely (its
class embedding is never trained) - one leave-one-attack-out fold of step 3.6.

Model (Gulrajani et al. 2017, WGAN with gradient penalty), 1-D convolutional, physics-agnostic
by design: neither network is told the plant equations, so whether the generator learns the
physics is measured afterwards (physics fingerprint here, classifier two-sample tests in 3.4).
  generator  z (64) + class embedding (16) -> linear -> 256 x 15 -> two transposed convs
             (x2 each) -> 64 x 60; per-sample Gaussian noise channels (8 x 60) are concatenated
             before the last conv, giving a direct source of white sensor-like noise; linear output
  critic     input = the window and its first difference (12 channels) + class embedding (8)
             broadcast over time; three stride-2 convs with LeakyReLU; no normalisation layers
  loss       E[D(fake)] - E[D(real)] + lambda * gradient penalty; n_critic critic steps per
             generator step; Adam(lr, beta1 = 0, beta2 = 0.9)
Scaling is fixed from the physics, not fitted: levels (x - 300)/100 mm, q_in (x - 180)/180,
q12 and q_out (x - 180)/100 cL/min, pump (x - 0.5)/0.5. Generated windows are mapped back and
quantised to the register lattice (1 mm, 1 cL/min, pump 0/1), as a transducer would.

Every --eval-every steps, and at the end, 500 windows per class are generated and their
physics fingerprint (rate-residual dispersion and lag-2 autocorrelation, level-vs-flow offset,
pump duty, inflow-vs-pump violations) is compared with real validation windows. Output:
    models/phase3/wgan/<run>/generator.pt     weights + config + scaling
    models/phase3/wgan/<run>/synthetic.npz    --n-sample windows per trained class (int16)
    models/phase3/wgan/<run>/fingerprint.json real vs synthetic, per class
all also logged to MLflow (experiment phase3-generative) with the losses.

    python scripts/phase3_wgan.py --steps 300 --eval-every 100         # smoke test, ~1 min
    python scripts/phase3_wgan.py                                      # full model, ~10-15 min on the GPU
    python scripts/phase3_wgan.py --exclude-family replay              # one LOAO fold
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_windows import ATTACK_FAMILIES, CHANNELS, CLASSES, WIN, build_windows, window_stats  # noqa: E402

SHIFT = np.array([300.0, 300.0, 180.0, 180.0, 180.0, 0.5], np.float32)
SCALE = np.array([100.0, 100.0, 180.0, 100.0, 100.0, 0.5], np.float32)
LIMITS = [(0, 700), (0, 700), (0, 65535), (0, 65535), (0, 65535), (0, 1)]
NC = len(CHANNELS)
FP_KEYS = ("res1_sigma_mm_s", "res1_acf2", "res2_sigma_mm_s", "a1_window_mean_abs_mm",
           "h1_within_std_mm", "pump_duty", "x_violation_rate")


def to_model(X: np.ndarray) -> np.ndarray:
    return ((X.astype(np.float32) - SHIFT[None, :, None]) / SCALE[None, :, None]).astype(np.float32)


def to_registers(Z: np.ndarray) -> np.ndarray:
    X = Z * SCALE[None, :, None] + SHIFT[None, :, None]
    X[:, 5] = (X[:, 5] > 0.5).astype(np.float32)              # pump: 0/1
    X = np.rint(X)                                           # register lattice
    for c, (lo, hi) in enumerate(LIMITS):
        X[:, c] = np.clip(X[:, c], lo, hi)
    return X.astype(np.int16)


class Generator(nn.Module):
    def __init__(self, nz=64, ncls=len(CLASSES), emb=16, noise_ch=8):
        super().__init__()
        self.nz, self.noise_ch = nz, noise_ch
        self.emb = nn.Embedding(ncls, emb)
        self.fc = nn.Sequential(nn.Linear(nz + emb, 256 * 15), nn.BatchNorm1d(256 * 15), nn.ReLU(True))
        self.up = nn.Sequential(
            nn.ConvTranspose1d(256, 128, 4, 2, 1), nn.BatchNorm1d(128), nn.ReLU(True),   # 15 -> 30
            nn.ConvTranspose1d(128, 64, 4, 2, 1), nn.BatchNorm1d(64), nn.ReLU(True))     # 30 -> 60
        self.out = nn.Conv1d(64 + noise_ch, NC, 5, padding=2)

    def forward(self, z, y):
        h = self.fc(torch.cat([z, self.emb(y)], 1)).view(-1, 256, 15)
        h = self.up(h)
        n = torch.randn(h.shape[0], self.noise_ch, h.shape[2], device=h.device)
        return self.out(torch.cat([h, n], 1))


class Critic(nn.Module):
    def __init__(self, ncls=len(CLASSES), emb=8):
        super().__init__()
        self.emb = nn.Embedding(ncls, emb)
        self.net = nn.Sequential(
            nn.Conv1d(2 * NC + emb, 64, 5, 2, 2), nn.LeakyReLU(0.2, True),     # 60 -> 30
            nn.Conv1d(64, 128, 5, 2, 2), nn.LeakyReLU(0.2, True),              # 30 -> 15
            nn.Conv1d(128, 256, 5, 2, 2), nn.LeakyReLU(0.2, True))             # 15 -> 8
        self.head = nn.Linear(256 * 8, 1)

    def forward(self, x, y):
        d = torch.cat([torch.zeros_like(x[:, :, :1]), x[:, :, 1:] - x[:, :, :-1]], 2)
        e = self.emb(y)[:, :, None].expand(-1, -1, x.shape[2])
        return self.head(self.net(torch.cat([x, d, e], 1)).flatten(1)).squeeze(1)


def gradient_penalty(D, real, fake, y):
    a = torch.rand(real.shape[0], 1, 1, device=real.device)
    xi = (a * real + (1 - a) * fake).requires_grad_(True)
    g, = torch.autograd.grad(D(xi, y).sum(), xi, create_graph=True)
    return ((g.flatten(1).norm(2, dim=1) - 1) ** 2).mean()


@torch.no_grad()
def generate(G, classes, n, nz, device, batch=1000):
    G.eval()
    out_X, out_y = [], []
    for c in classes:
        done = 0
        while done < n:
            b = min(batch, n - done)
            z = torch.randn(b, nz, device=device)
            yy = torch.full((b,), c, dtype=torch.long, device=device)
            out_X.append(to_registers(G(z, yy).cpu().numpy()))
            out_y.append(np.full(b, c, np.int64))
            done += b
    G.train()
    return np.concatenate(out_X), np.concatenate(out_y)


def fingerprint(Xs, ys, Xr, yr, classes, plant):
    fp = {}
    for c in classes:
        fp[CLASSES[c]] = {"real": window_stats(Xr[yr == c], plant), "synthetic": window_stats(Xs[ys == c], plant)}
    return fp


def print_fp(fp, title):
    print(f"\n{title}")
    print(f"  {'class':<12}{'':>5}" + "".join(f"{k[:16]:>18}" for k in FP_KEYS))
    for cls, d in fp.items():
        for side in ("real", "synthetic"):
            s = d[side]
            print(f"  {cls if side == 'real' else '':<12}{side[:4]:>5}" + "".join(f"{s.get(k, float('nan')):>18.4f}" for k in FP_KEYS))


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
    ap.add_argument("--exclude-family", default="none", help=f"none or one of {', '.join(ATTACK_FAMILIES)}")
    ap.add_argument("--steps", type=int, default=20000, help="generator steps")
    ap.add_argument("--n-critic", type=int, default=5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gp", type=float, default=10.0)
    ap.add_argument("--nz", type=int, default=64)
    ap.add_argument("--max-per-class", type=int, default=8000)
    ap.add_argument("--stride-attack", type=int, default=30)
    ap.add_argument("--stride-benign", type=int, default=60)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--n-sample", type=int, default=2000, help="windows per class saved at the end")
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="models/phase3/wgan")
    ap.add_argument("--mlflow-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    ap.add_argument("--experiment", default="phase3-generative")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()

    plant = yaml.safe_load(open(a.config))["plant"]
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else
                       (a.device if a.device != "auto" else "cpu"))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    excl = None if a.exclude_family == "none" else a.exclude_family
    if excl is not None and excl not in ATTACK_FAMILIES:
        ap.error(f"--exclude-family must be none or one of {ATTACK_FAMILIES}")
    fams = tuple(f for f in ATTACK_FAMILIES if f != excl)
    run_name = f"wgan_{'full' if excl is None else 'loao-' + excl}_s{a.seed}"
    out = Path(a.out) / run_name
    out.mkdir(parents=True, exist_ok=True)

    t_load = time.time()
    tr = build_windows(a.corpus, splits=("train",), families=fams, stride_attack=a.stride_attack,
                       stride_benign=a.stride_benign, max_per_class=a.max_per_class, seed=a.seed)
    va = build_windows(a.corpus, splits=("val",), families=fams, stride_attack=a.stride_attack,
                       stride_benign=a.stride_benign, max_per_class=2000, seed=a.seed)
    classes = sorted(set(tr["y"].tolist()))
    print(f"device {dev}; run {run_name}; windows loaded in {time.time() - t_load:.0f} s")
    print("  train: " + "  ".join(f"{k} {v}" for k, v in tr["counts"].items()))
    print("  val:   " + "  ".join(f"{k} {v}" for k, v in va["counts"].items()))
    if excl is not None:
        assert CLASSES.index(excl) not in classes, "excluded family present in training data"

    Xtr = torch.from_numpy(to_model(tr["X"])).to(dev)
    ytr = torch.from_numpy(tr["y"]).to(dev)
    by_class = {c: torch.from_numpy(np.flatnonzero(tr["y"] == c)).to(dev) for c in classes}
    cls_t = torch.tensor(classes, device=dev)

    def real_batch(b):
        yy = cls_t[torch.randint(len(classes), (b,), device=dev)]           # classes balanced
        idx = torch.empty(b, dtype=torch.long, device=dev)
        for c in classes:
            m = yy == c
            k = int(m.sum())
            if k:
                pool = by_class[c]
                idx[m] = pool[torch.randint(len(pool), (k,), device=dev)]
        return Xtr[idx], yy

    G, D = Generator(nz=a.nz).to(dev), Critic().to(dev)
    optG = torch.optim.Adam(G.parameters(), lr=a.lr, betas=(0.0, 0.9))
    optD = torch.optim.Adam(D.parameters(), lr=a.lr, betas=(0.0, 0.9))

    params = {k: v for k, v in vars(a).items() if k not in ("mlflow_uri",)}
    params.update({"classes_trained": ",".join(CLASSES[c] for c in classes), "git_head": git_head(),
                   "train_windows": int(len(tr["y"])), "device": str(dev), "torch": torch.__version__})
    mlf = None
    if not a.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(a.mlflow_uri)
        mlflow.set_experiment(a.experiment)
        mlf = mlflow.start_run(run_name=run_name)
        mlflow.log_params(params)
        mlflow.set_tags({"phase": "3", "step": "3.2", "model": "wgan-gp",
                         "fold": "full" if excl is None else f"loao-{excl}"})

    def log(metrics, step):
        if mlf is not None:
            import mlflow
            mlflow.log_metrics(metrics, step=step)

    t0 = time.time()
    history = []
    for step in range(1, a.steps + 1):
        for _ in range(a.n_critic):
            xr, yy = real_batch(a.batch)
            z = torch.randn(a.batch, a.nz, device=dev)
            with torch.no_grad():
                xf = G(z, yy)
            d_real, d_fake = D(xr, yy).mean(), D(xf, yy).mean()
            gp = gradient_penalty(D, xr, xf, yy)
            lossD = d_fake - d_real + a.gp * gp
            optD.zero_grad(set_to_none=True)
            lossD.backward()
            optD.step()
        yy = cls_t[torch.randint(len(classes), (a.batch,), device=dev)]
        z = torch.randn(a.batch, a.nz, device=dev)
        lossG = -D(G(z, yy), yy).mean()
        optG.zero_grad(set_to_none=True)
        lossG.backward()
        optG.step()

        if step % 100 == 0 or step == a.steps:
            m = {"wasserstein": float(d_real - d_fake), "gp": float(gp), "loss_D": float(lossD), "loss_G": float(lossG)}
            log(m, step)
            history.append({"step": step, **m})
        if step % 1000 == 0 or step == a.steps:
            print(f"  step {step:>6}/{a.steps}  W {float(d_real - d_fake):8.4f}  gp {float(gp):7.4f}  "
                  f"loss_G {float(lossG):8.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if step % a.eval_every == 0 and step != a.steps:
            Xs, ys = generate(G, classes, 500, a.nz, dev)
            fp = fingerprint(Xs, ys, va["X"], va["y"], classes, plant)
            log({f"fp_{cls}_{k}": v["synthetic"][k] for cls, v in fp.items()
                 for k in ("res1_sigma_mm_s", "res1_acf2", "a1_window_mean_abs_mm")}, step)

    train_min = (time.time() - t0) / 60
    Xs, ys = generate(G, classes, a.n_sample, a.nz, dev)
    fp = fingerprint(Xs, ys, va["X"], va["y"], classes, plant)
    print_fp(fp, f"physics fingerprint at the end ({a.n_sample} synthetic vs up to 2000 real validation windows per class)")

    torch.save({"state_dict": G.state_dict(), "nz": a.nz, "classes": CLASSES, "classes_trained": classes,
                "channels": CHANNELS, "win": WIN, "shift": SHIFT.tolist(), "scale": SCALE.tolist(),
                "exclude_family": excl, "seed": a.seed}, out / "generator.pt")
    np.savez_compressed(out / "synthetic.npz", X=Xs, y=ys, classes=np.array(CLASSES))
    meta = {"step": "phase3 3.2 WGAN-GP", "run": run_name,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "params": params, "train_minutes": round(train_min, 2), "train_counts": tr["counts"],
            "val_counts": va["counts"], "fingerprint": fp, "loss_history": history[-50:]}
    (out / "fingerprint.json").write_text(json.dumps(meta, indent=2, default=float))
    if mlf is not None:
        import mlflow
        mlflow.log_metric("train_minutes", train_min)
        for cls, v in fp.items():
            mlflow.log_metrics({f"final_{cls}_{k}": v["synthetic"][k] for k in FP_KEYS})
        mlflow.log_artifacts(str(out), artifact_path="wgan")
        print(f"\nMLflow run {mlf.info.run_id} ({a.experiment}); artifact_uri {mlf.info.artifact_uri}")
        mlflow.end_run()
    print(f"wrote {out}/generator.pt, synthetic.npz ({len(ys)} windows), fingerprint.json; "
          f"training {train_min:.1f} min")


if __name__ == "__main__":
    main()
