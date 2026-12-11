# Invariants, Not Fidelity — code and results for an evaluation of synthetic attack data for zero-day detection in industrial control systems

This repository holds the code, configuration and result reports behind the paper

> A. Singh, V. Prakash, *Invariants, Not Fidelity: An Evaluation of Synthetic Attack Data for Zero-Day Detection in Industrial Control Systems*, manuscript in preparation for the Journal of Information Security and Applications (2026).

It is an export of commit `d874f5b627fceb23693f53f9f51222dd1b9e2109` of the authors' working repository, reduced to what the paper needs. Three edits were made in the export copy only: two docstrings that pointed to private working notes now point to `docs/EXPERIMENT_LOG.md`, one docstring is worded as in the public copy of the same file in `too-consistent-ics`, and the user's home folder in library warnings inside the `.log` files is shortened to `~`. No code or number was changed.

The two-tank simulator, the Phase 2 detector and the testbed are those of the companion paper (*Too Consistent to Be Real*, code at https://github.com/erasinghr/too-consistent-ics, data at https://doi.org/10.5281/zenodo.24222734). The modules this paper needs from it are included here unchanged.

## What the paper does

Generators (WGAN-GP, TabDDPM, a VAE for interpolation) are trained on 60 s windows of closed-loop telemetry from the simulated two-tank process and judged in two ways: by a physics-aware classifier two-sample test (realism) and by detection of attack families withheld from training (usefulness). The detection protocol has a headroom flag, an extra-real-data ceiling, an oracle, a negative control, signature-level withholding, invariant-guided synthesis (benign windows with one physical invariant broken per window), a prospective test on attack types chosen from the SWaT, WADI and HAI catalogues by a fixed rule, detectors trained on benign data only, and a leave-one-loop-out transcription to the real HAI 21.03 dataset. Every design and decision rule was fixed before its run; `docs/EXPERIMENT_LOG.md` gives the order with dates and commits.

## Layout

| Path | Contents |
|---|---|
| `scripts/phase3_attack_classes.py` | freeze, scale and replay attack classes and the no-attack control, scored by the Phase 2 physics arms |
| `scripts/phase3_corpus.py` | corpus builder (v1: 880 attack runs, 20 benign days; extension corpus x1) |
| `scripts/phase3_replay_seams.py` | replay splice-time diagnostic |
| `scripts/phase3_windows.py` | 60 s windows, splits and the physics fingerprint |
| `scripts/phase3_wgan.py`, `phase3_tabddpm.py`, `phase3_vae.py` | the three generators (full models and leave-one-out folds) |
| `scripts/vendor/tab_ddpm/` | the official TabDDPM diffusion module (yandex-research/tab-ddpm, commit `b476257`, MIT licence), unmodified |
| `scripts/phase3_c2st.py` | classifier two-sample test and generator gate |
| `scripts/phase3_loao.py` | leave-one-attack-out, signature-level withholding (D1, D2) and the invariant-guided arms |
| `scripts/phase3_prospective.py` | prospective catalogue test (corpus pz1 and evaluation) |
| `scripts/phase3_benign_only.py` | Isolation Forest and Mahalanobis detectors trained on benign windows only |
| `scripts/hai/hai_p3_loloo.py` | real-data test on HAI 21.03 (leave-one-loop-out) |
| `scripts/benign_only_contrasts.py` | paired contrasts of Table 8 |
| `scripts/make_figures_paper3.py` | Figs. 1–4 of the paper |
| `scripts/phase2_sim.py`, `phase2_detector.py`, `phase2_attacks.py`, `make_baseline_dataset.py` | simulator, detector and helpers from the companion paper, unchanged |
| `configs/twin.yaml`, `edge/twin/TwoTank.mo` | plant parameters, set-points and register map; the plant model |
| `reports/` | every result file behind the paper's tables (JSON) with the console logs of the runs |
| `docs/EXPERIMENT_LOG.md` | dated record of designs, decision rules and commits, in the order run |
| `docs/HAI.md` | how to obtain HAI 21.03 and the file hashes used |

Not included: the corpora (regenerated exactly by the builder from the stated seeds), the trained generator weights (Zenodo, see below), the released testbed day (Zenodo record of the companion paper) and HAI 21.03 (download from its authors).

## Environment

Python 3.11 with the pins in `requirements.txt` (the runs used Ubuntu 22.04 under WSL2). The generators were trained on an NVIDIA RTX 2070 SUPER with PyTorch 2.3.1 and CUDA 12.1; everything else runs on a CPU. GPU training is not bit-reproducible (cuDNN), so retrained generators give slightly different windows; the trained weights used in the paper are archived on Zenodo: **https://doi.org/10.5281/zenodo.XXXXXXX** (place them under `models/phase3/` to reproduce the generator arms exactly). MLflow is optional: pass `--no-mlflow` to any script that logs to it.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Data

1. **Released testbed day** (false-alarm check): from https://doi.org/10.5281/zenodo.24222734 download `benign_telemetry.zip` and unzip it in the repository root; it provides `data/processed/baseline_v1.parquet`.
2. **Corpora** (simulated): `python scripts/phase3_corpus.py --build` then `--verify` (corpus v1, about 5 min); `python scripts/phase3_corpus.py --build --out data/processed/phase3_corpus_x1 --runs-per-phase 10 --benign-days 1 --seed-attack 202711230 --seed-benign 909112300` (extension corpus); `python scripts/phase3_prospective.py --build` (prospective corpus pz1).
3. **HAI 21.03** (real data): see `docs/HAI.md`.

The 100 simulated null days used for every threshold are generated by the first evaluation script that needs them and cached in `data/processed/phase3_loao_null_s20261123.npz` (about 7 min).

## Reproducing the paper

Commands are run from the repository root. "Generators" means the models of the generator steps, either retrained or taken from Zenodo.

| Paper item | Command | Report(s) |
|---|---|---|
| Table 1 (families, Arms A and B) | `python scripts/phase3_corpus.py --build`; `python scripts/phase3_attack_classes.py`; `python scripts/phase3_attack_classes.py --classes P3-null --runs 100 --out reports/phase3_null_control.json`; `python scripts/phase3_replay_seams.py` | `phase3_corpus_v1_summary.json`, `phase3_attack_classes.json`, `phase3_null_control.json`, `phase3_replay_seams.json` |
| Table 2 (violation kinds) | defined in `invariant_windows()` of `phase3_loao.py` and `invariant_clean_windows()` of `phase3_prospective.py` | — |
| Table 3 (physics fingerprint), generators | `python scripts/phase3_wgan.py`; `python scripts/phase3_tabddpm.py`; `python scripts/phase3_tabddpm.py --denoiser mlp-skip`; `python scripts/phase3_vae.py` (VAE v1: add `--no-dequantize --clip 0 --tag vae`); folds: add `--exclude-family F` for each of the seven families (TabDDPM folds with `--denoiser mlp-skip`) | `phase3_wgan_*`, `phase3_tabddpm*`, `phase3_vae*`, `phase3_vae2_*` |
| Table 4 (two-sample test) | `python scripts/phase3_c2st.py` | `phase3_c2st.json` |
| Table 5 (leave-one-attack-out) | build corpus x1 (above); `python scripts/phase3_loao.py` | `phase3_loao.json` |
| Table 6, D1 and D2 without generators | `python scripts/phase3_loao.py --withhold fab_clean,freeze --families fab_clean,freeze --arms none,naive,extra_real,oracle --out reports/phase3_loao_sigout_lowvar.json`; the same with `--withhold step,ramp,scale,freeze --families step,ramp,scale,freeze --out reports/phase3_loao_sigout_offset.json` | `phase3_loao_sigout_lowvar.json`, `phase3_loao_sigout_offset.json` |
| Table 6, generator arms | generators retrained without each set: `phase3_tabddpm.py --denoiser mlp-skip --exclude-family fab_clean,freeze --n-sample 4000`, `phase3_vae.py --exclude-family fab_clean,freeze --n-per-family 2400`, and the same for `step,ramp,scale,freeze` (`--n-per-family 4000`); then `phase3_loao.py` with `--arms none,reproduced,interpolated,both,naive,extra_real,oracle,interp_nolowvar` and `--out reports/phase3_loao_sigout_<lowvar|offset>_gen.json` | `phase3_loao_sigout_*_gen.json` |
| Section 5.4 (tank-2 smoothness check) | `python scripts/phase3_loao.py --withhold fab_clean,freeze --families fab_clean --arms none,interpolated,naive,interp_nolowvar,interp_nosmooth2 --out reports/phase3_loao_sigout_lowvar_smooth2.json` | `phase3_loao_sigout_lowvar_smooth2.json` |
| Table 6, invariant arms | D1 and D2 with `--arms none,reproduced,interpolated,naive,oracle,invariant,invariant_onesided --out reports/phase3_loao_sigout_<lowvar|offset>_inv.json`; invariant_clean: `--arms none,naive,oracle,invariant,invariant_clean --out reports/phase3_loao_sigout_<lowvar|offset>_invclean.json` | `phase3_loao_sigout_*_inv.json`, `*_invclean.json` |
| Table 7 (prospective test) | `python scripts/phase3_prospective.py --build`; `python scripts/phase3_prospective.py --evaluate --arms none,naive,reproduced,interpolated,invariant,invariant_onesided,oracle`; mechanism check: `--evaluate --arms none,naive,interpolated,invariant,invariant_clean --out reports/phase3_prospective_clean.json` | `phase3_corpus_pz1_summary.json`, `phase3_prospective.json`, `phase3_prospective_clean.json` |
| Section 4.9 (consistency re-run in a second environment) | `phase3_loao.py --arms none --out reports/p3add_loao_none.json`; D1 and D2 with `--arms none,naive,invariant,invariant_clean --out reports/p3add_D<1|2>.json`; `phase3_prospective.py --evaluate --arms none,naive,invariant,invariant_clean --out reports/p3add_pz.json` | `p3add_loao_none.json`, `p3add_D1.json`, `p3add_D2.json`, `p3add_pz.json` |
| Table 8 (benign-only detectors) | `python scripts/phase3_benign_only.py --out reports/p3add_benign_only.json`; then `python scripts/benign_only_contrasts.py` | `p3add_benign_only.json`, `hai_p3/sim_benign_only_contrasts.json` |
| Tables 9 and 10, Fig. 4 (HAI 21.03) | `python scripts/hai/hai_p3_loloo.py --data <hai clone>/hai-21.03 --out reports/hai_p3 --matched-fa` | `hai_p3/hai_p3_summary.json`, `hai_p3/hai_p3_matched_fa.json`, `hai_p3/hai_p3_raw.json` |
| Figs. 1–4 | `python scripts/make_figures_paper3.py figures reports reports/hai_p3` | `figures/fig1_testbed.png` … `fig4_hai.png` |
| Table A.1 (experiment register) | all of the above, in the order of `docs/EXPERIMENT_LOG.md` | — |

Notes:
- Seeds are fixed in the scripts (generators 20261117, evaluation 20261123–20261127, HAI 20261209–20261213); the corpus builders are deterministic.
- `reports/hai_p3/sim_benign_only_contrasts.json` (paired contrasts of Table 8) is written by `python scripts/benign_only_contrasts.py` from `p3add_D1.json`, `p3add_D2.json`, `p3add_pz.json` and `p3add_benign_only.json` (paired bootstrap over runs, 2,000 resamples, seed 20261123).
- `reports/mlflow_phase3_runs.txt` lists the 51 experiment-tracking runs with their start times; it supports the order in `docs/EXPERIMENT_LOG.md`.
- The HAI script reproduced its three result files byte for byte in a fresh run (Python 3.13, scikit-learn 1.5.2).

## Licence

Code: MIT (see `LICENSE`). The vendored TabDDPM module keeps its own MIT licence (`scripts/vendor/tab_ddpm/LICENSE.md`). HAI 21.03 is distributed by its authors under CC BY-SA 4.0 and is not included here.

## Citation

See `CITATION.cff`.
