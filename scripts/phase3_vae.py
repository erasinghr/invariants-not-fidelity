#!/usr/bin/env python
"""Phase 3, step 3.5 - VAE latent interpolation between known attack families (RO1).

Purpose: the "+ interpolated" arm of the leave-one-attack-out test (3.6) needs windows of attacks
the detector has never seen. They are made by encoding real windows of two KNOWN attack families
into the latent space of a variational autoencoder, mixing the two codes and decoding the mix.
Per LOAO fold the VAE is trained without the withheld family (--exclude-family), on the same
training windows as the generators (build_windows, training split, at most 8,000 per class,
seed 20261117), so the withheld family never enters it.

Model (unconditional; class labels are not used for training):
  encoder  window (6 x 60, fixed physical scaling as the WGAN-GP) -> three stride-2 convs
           (64, 128, 256 channels, LeakyReLU) -> linear -> mean and log-variance, 32 dimensions
  decoder  32 -> linear -> 256 x 15 -> two transposed convs (x2 each) -> conv -> 6 x 60 mean
  loss     negative ELBO: Gaussian likelihood with a learned noise scale per channel + KL,
           KL weight warmed up linearly over the first 2,000 steps; Adam 1e-3, batch 256,
           20,000 steps
  v2       uniform dequantisation (U(-0.5, 0.5) register units added to every training window)
           and gradient-norm clipping at 5. The registers are integers (pump 0/1), and a
           continuous likelihood on integer data is unbounded as the noise scale shrinks: in the
           v1 runs (19 Nov) the learned scale collapsed (pump 0.004, q_out 0.5 register units),
           the loss spiked in 7 of 8 runs and 4 runs ended in a post-spike state. Dequantisation
           (Theis et al. 2016) is the standard remedy; v1 artefacts are kept and reported.
           Output directories and MLflow runs are named vae2_* (v1: vae_*).
Interpolation (fixed before any run on corpus v1):
  pairs    every unordered pair of known attack families (15 per fold, 21 for the full model);
           benign is not mixed in, so every interpolated window is unambiguously an attack
  count    2,000 x (number of known attack families) windows in all, split evenly over pairs
  draw     one real training window from each family of the pair, encoder means mu_A, mu_B,
           lambda ~ U(0.25, 0.75), z = (1 - lambda) mu_A + lambda mu_B, decoder mean of z,
           mapped back and quantised to the register lattice (pump 0/1)
Decoding the mean is the usual way to show a latent interpolation, but a VAE decoder mean is
smoother than real telemetry: interpolated windows have little sensor noise, which resembles the
signature of clean fabrication (too-smooth residuals). Any LOAO gain on the clean-fabrication
fold from these windows must therefore be checked against that artefact (step 3.6).

Diagnostics: per-class k-nearest-neighbour accuracy of the class from the latent mean of
validation windows (are classes separated in the latent space at all?); physics fingerprint of
reconstructed validation windows (how much the VAE smooths); per pair, the level-vs-flow offset,
residual dispersion and pump duty of the interpolated windows next to those of the two families.
Output in models/phase3/vae/<run>/: vae.pt, interpolated.npz (X, family_a, family_b, lambda),
fingerprint.json; all logged to MLflow (experiment phase3-generative).

    python scripts/phase3_vae.py --steps 500 --n-per-family 200 --no-mlflow --out /tmp/vae_smoke   # smoke test
    python scripts/phase3_vae.py --no-dequantize --clip 0 --tag vae   # reproduces the v1 settings
    python scripts/phase3_vae.py                                   # full model (all seven families)
    python scripts/phase3_vae.py --exclude-family replay           # one LOAO fold
    python scripts/phase3_vae.py --exclude-family fab_clean,freeze ...   # 3.6 signature-out check (run name sigout-fab_clean+freeze)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_windows import ATTACK_FAMILIES, CHANNELS, CLASSES, WIN, build_windows, window_stats  # noqa: E402
from phase3_wgan import FP_KEYS, SCALE, git_head, print_fp, to_model, to_registers  # noqa: E402

NC = len(CHANNELS)


class VAE(nn.Module):
    def __init__(self, nz=32):
        super().__init__()
        self.nz = nz
        self.enc = nn.Sequential(
            nn.Conv1d(NC, 64, 5, 2, 2), nn.LeakyReLU(0.2, True),       # 60 -> 30
            nn.Conv1d(64, 128, 5, 2, 2), nn.LeakyReLU(0.2, True),      # 30 -> 15
            nn.Conv1d(128, 256, 5, 2, 2), nn.LeakyReLU(0.2, True))     # 15 -> 8
        self.mu = nn.Linear(256 * 8, nz)
        self.logvar = nn.Linear(256 * 8, nz)
        self.fc = nn.Sequential(nn.Linear(nz, 256 * 15), nn.ReLU(True))
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(256, 128, 4, 2, 1), nn.ReLU(True),      # 15 -> 30
            nn.ConvTranspose1d(128, 64, 4, 2, 1), nn.ReLU(True),       # 30 -> 60
            nn.Conv1d(64, NC, 5, padding=2))
        self.log_sigma = nn.Parameter(torch.zeros(NC))                 # learned noise scale per channel

    def encode(self, x):
        h = self.enc(x).flatten(1)
        return self.mu(h), self.logvar(h).clamp(-12, 8)

    def decode(self, z):
        return self.dec(self.fc(z).view(-1, 256, 15))

    def forward(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.decode(z), mu, lv


def neg_elbo(model, x, beta):
    xh, mu, lv = model(x)
    ls = model.log_sigma[None, :, None]
    nll = (0.5 * ((x - xh) / torch.exp(ls)) ** 2 + ls).sum(dim=(1, 2)).mean()
    kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp())).sum(1).mean()
    return nll + beta * kl, nll, kl


@torch.no_grad()
def encode_mu(model, X, dev, batch=4000):
    model.eval()
    out = [model.encode(torch.from_numpy(to_model(X[i:i + batch])).to(dev))[0].cpu().numpy()
           for i in range(0, len(X), batch)]
    model.train()
    return np.concatenate(out) if out else np.zeros((0, model.nz), np.float32)


@torch.no_grad()
def decode_np(model, Z, dev, batch=4000):
    model.eval()
    out = [to_registers(model.decode(torch.from_numpy(Z[i:i + batch]).float().to(dev)).cpu().numpy())
           for i in range(0, len(Z), batch)]
    model.train()
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/processed/phase3_corpus_v1")
    ap.add_argument("--config", default="configs/twin.yaml")
    ap.add_argument("--exclude-family", default="none",
                    help=f"none, one of {', '.join(ATTACK_FAMILIES)} (LOAO fold), or a comma list (3.6 signature-out check)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--nz", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=2000, help="KL weight 0 -> 1 over these steps")
    ap.add_argument("--no-dequantize", action="store_true", help="v1 behaviour (no dequantisation)")
    ap.add_argument("--clip", type=float, default=5.0, help="gradient-norm clip; 0 = off (v1)")
    ap.add_argument("--tag", default="vae2", help="run-name prefix (v1 runs were 'vae')")
    ap.add_argument("--max-per-class", type=int, default=8000)
    ap.add_argument("--stride-attack", type=int, default=30)
    ap.add_argument("--stride-benign", type=int, default=60)
    ap.add_argument("--n-per-family", type=int, default=2000, help="interpolated windows = this x known families")
    ap.add_argument("--lam-lo", type=float, default=0.25)
    ap.add_argument("--lam-hi", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="models/phase3/vae")
    ap.add_argument("--mlflow-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    ap.add_argument("--experiment", default="phase3-generative")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)          # nan-statistics of fully masked windows

    plant = yaml.safe_load(open(a.config))["plant"]
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else
                       (a.device if a.device != "auto" else "cpu"))
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    excl_list = [] if a.exclude_family == "none" else [f.strip() for f in a.exclude_family.split(",") if f.strip()]
    for f in excl_list:
        if f not in ATTACK_FAMILIES:
            ap.error(f"--exclude-family must be none or a comma list of {ATTACK_FAMILIES}")
    excl_list = [f for f in ATTACK_FAMILIES if f in excl_list]          # canonical order
    # one family -> the LOAO fold exactly as before (loao-F); several -> sigout-F1+F2+... (3.6 generator check)
    excl = None if not excl_list else (excl_list[0] if len(excl_list) == 1 else "+".join(excl_list))
    fold = "full" if not excl_list else (f"loao-{excl}" if len(excl_list) == 1 else f"sigout-{excl}")
    fams = tuple(f for f in ATTACK_FAMILIES if f not in excl_list)
    run_name = f"{a.tag}_{fold}_s{a.seed}"
    out = Path(a.out) / run_name
    out.mkdir(parents=True, exist_ok=True)

    t_load = time.time()
    tr = build_windows(a.corpus, splits=("train",), families=fams, stride_attack=a.stride_attack,
                       stride_benign=a.stride_benign, max_per_class=a.max_per_class, seed=a.seed)
    va = build_windows(a.corpus, splits=("val",), families=fams, stride_attack=a.stride_attack,
                       stride_benign=a.stride_benign, max_per_class=2000, seed=a.seed)
    classes = sorted(set(tr["y"].tolist()))
    for f in excl_list:
        assert CLASSES.index(f) not in classes, f"excluded family {f} present in training data"
    print(f"device {dev}; run {run_name}; windows loaded in {time.time() - t_load:.0f} s")
    print("  train: " + "  ".join(f"{k} {v}" for k, v in tr["counts"].items()))
    print("  val:   " + "  ".join(f"{k} {v}" for k, v in va["counts"].items()))

    Xtr = torch.from_numpy(to_model(tr["X"])).to(dev)
    deq = torch.from_numpy(1.0 / SCALE).float().to(dev)[None, :, None]        # 1 register unit in model units
    model = VAE(a.nz).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    params = {k: v for k, v in vars(a).items() if k != "mlflow_uri"}
    params.update({"classes_trained": ",".join(CLASSES[c] for c in classes), "git_head": git_head(),
                   "train_windows": int(len(tr["y"])), "device": str(dev), "torch": torch.__version__})
    mlf = None
    if not a.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(a.mlflow_uri)
        mlflow.set_experiment(a.experiment)
        mlf = mlflow.start_run(run_name=run_name)
        mlflow.log_params(params)
        mlflow.set_tags({"phase": "3", "step": "3.5", "model": a.tag,
                         "fold": fold})

    t0 = time.time()
    history = []
    n = len(Xtr)
    for step in range(1, a.steps + 1):
        idx = torch.randint(n, (a.batch,), device=dev)
        beta = min(1.0, step / max(1, a.warmup))
        xb = Xtr[idx]
        if not a.no_dequantize:
            xb = xb + (torch.rand_like(xb) - 0.5) * deq
        loss, nll, kl = neg_elbo(model, xb, beta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        if step % 100 == 0 or step == a.steps:
            m = {"neg_elbo": float(loss), "nll": float(nll), "kl": float(kl), "beta": beta}
            history.append({"step": step, **m})
            if mlf is not None:
                import mlflow
                mlflow.log_metrics(m, step=step)
        if step % 2000 == 0 or step == a.steps:
            print(f"  step {step:>6}/{a.steps}  -ELBO {float(loss):10.2f}  nll {float(nll):10.2f}  "
                  f"KL {float(kl):7.2f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    train_min = (time.time() - t0) / 60
    sigma = (torch.exp(model.log_sigma).detach().cpu().numpy()
             * np.array([100.0, 100.0, 180.0, 100.0, 100.0, 0.5])).round(3).tolist()   # back to register units

    # ---- latent class separation (kNN on encoder means) and reconstruction fingerprint
    mu_tr, mu_va = encode_mu(model, tr["X"], dev), encode_mu(model, va["X"], dev)
    knn = KNeighborsClassifier(n_neighbors=15).fit(mu_tr, tr["y"])
    pred = knn.predict(mu_va)
    knn_recall = {CLASSES[c]: round(float((pred[va["y"] == c] == c).mean()), 3) for c in classes}
    Xrec = decode_np(model, mu_va, dev)
    fp_rec = {CLASSES[c]: {"real": window_stats(va["X"][va["y"] == c], plant),
                           "synthetic": window_stats(Xrec[va["y"] == c], plant)} for c in classes}
    print(f"\nlearned noise scale per channel (register units): " +
          "  ".join(f"{ch} {s}" for ch, s in zip(CHANNELS, sigma)))
    print("latent kNN recall of the class (validation windows): " +
          "  ".join(f"{k} {v}" for k, v in knn_recall.items()))
    print_fp(fp_rec, "reconstruction fingerprint (real validation windows / their VAE reconstructions)")

    # ---- interpolation between every pair of known attack families
    known = [CLASSES.index(f) for f in fams]
    pairs = list(itertools.combinations(known, 2))
    n_total = a.n_per_family * len(known)
    per_pair = [n_total // len(pairs) + (1 if i < n_total % len(pairs) else 0) for i in range(len(pairs))]
    Zs, fa, fb, lams = [], [], [], []
    for (ca, cb), k in zip(pairs, per_pair):
        ia = rng.choice(np.flatnonzero(tr["y"] == ca), k)
        ib = rng.choice(np.flatnonzero(tr["y"] == cb), k)
        lam = rng.uniform(a.lam_lo, a.lam_hi, k)
        Zs.append((1 - lam)[:, None] * mu_tr[ia] + lam[:, None] * mu_tr[ib])
        fa.append(np.full(k, ca))
        fb.append(np.full(k, cb))
        lams.append(lam)
    Z = np.concatenate(Zs).astype(np.float32)
    fa, fb, lams = np.concatenate(fa), np.concatenate(fb), np.concatenate(lams)
    Xi = decode_np(model, Z, dev)
    keys = ("a1_window_mean_abs_mm", "res1_sigma_mm_s", "pump_duty", "x_violation_rate")
    pair_fp = []
    print(f"\ninterpolated windows: {len(Xi)} over {len(pairs)} family pairs (lambda {a.lam_lo}-{a.lam_hi})")
    print(f"  {'pair':<26}{'n':>6}" + "".join(f"{k[:18]:>20}" for k in keys) + "   (family A / interpolated / family B)")
    for (ca, cb), k in zip(pairs, per_pair):
        m = (fa == ca) & (fb == cb)
        si = window_stats(Xi[m], plant)
        sa = window_stats(tr["X"][tr["y"] == ca], plant)
        sb = window_stats(tr["X"][tr["y"] == cb], plant)
        pair_fp.append({"a": CLASSES[ca], "b": CLASSES[cb], "n": int(m.sum()), "interpolated": si, "a_real": sa, "b_real": sb})
        print(f"  {CLASSES[ca] + ' x ' + CLASSES[cb]:<26}{int(m.sum()):>6}" +
              "".join(f"{sa[q]:>6.2f}/{si[q]:>6.2f}/{sb[q]:>6.2f}" for q in keys))

    torch.save({"state_dict": model.state_dict(), "nz": a.nz, "classes": CLASSES, "classes_trained": classes,
                "channels": CHANNELS, "win": WIN, "exclude_family": excl, "seed": a.seed}, out / "vae.pt")
    np.savez_compressed(out / "interpolated.npz", X=Xi, family_a=fa, family_b=fb, lam=lams.astype(np.float32),
                        classes=np.array(CLASSES))
    meta = {"step": "phase3 3.5 VAE interpolation", "run": run_name,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "params": params, "train_minutes": round(train_min, 2), "noise_scale_register_units": dict(zip(CHANNELS, sigma)),
            "latent_knn_recall": knn_recall, "reconstruction_fingerprint": fp_rec, "pairs": pair_fp,
            "train_counts": tr["counts"], "val_counts": va["counts"], "loss_history": history[-50:]}
    (out / "fingerprint.json").write_text(json.dumps(meta, indent=2, default=float))
    if mlf is not None:
        import mlflow
        mlflow.log_metrics({"train_minutes": train_min, **{f"knn_recall_{k}": v for k, v in knn_recall.items()}})
        for cls, v in fp_rec.items():
            mlflow.log_metrics({f"rec_{cls}_{k}": v["synthetic"][k] for k in FP_KEYS})
        mlflow.log_artifacts(str(out), artifact_path="vae")
        print(f"\nMLflow run {mlf.info.run_id} ({a.experiment}); artifact_uri {mlf.info.artifact_uri}")
        mlflow.end_run()
    print(f"wrote {out}/vae.pt, interpolated.npz ({len(Xi)} windows), fingerprint.json; training {train_min:.1f} min")


if __name__ == "__main__":
    main()
