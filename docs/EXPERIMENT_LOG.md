# Experiment log

This log lists, in the order they were run, the design, the expectations and the decision rule of every experiment in the paper, as they were written in the authors' dated working record before each run. The working record itself is not public, because it also holds unrelated material; the entries below are shortened from it without changing any rule, threshold or expectation. Status terms follow the paper: **pre-specified** means fixed before any result of the main protocol; **post hoc** means designed after an earlier result and fixed before its own run.

Times of design entries are Indian Standard Time (IST, UTC+5:30), as recorded. Commit times are UTC, taken from the working repository's history. Each report in `reports/` also carries `created_utc` and `git_head`, and `reports/mlflow_phase3_runs.txt` lists the experiment-tracking runs with their start times. This repository is an export of commit `d874f5b627fceb23693f53f9f51222dd1b9e2109`.

## Commit trail of the working repository

From the start of Phase 3 to the exported commit (UTC):

| Commit | Date (UTC) | Message |
|---|---|---|
| `7db1eec` | 2026-11-16 12:03 | Phase 3.1a: freeze, scale and replay attack classes scored by the Phase 2 physics arms; no-attack control |
| `44b337e` | 2026-11-17 13:31 | Phase 3.1b: corpus v1 (11 rungs x 80 runs + 20 benign days, run-level split) under DVC; replay seam diagnostic |
| `0d5dcbb` | 2026-11-18 13:07 | Phase 3 step 3.2: 60 s window module and class-conditional WGAN-GP (full model) |
| `6311ff9` | 2026-11-18 13:09 | Phase 3 step 3.2: window and WGAN-GP scripts, fingerprint, console log |
| `fd7919b` | 2026-11-18 16:58 | Phase 3 step 3.2e: seven LOAO-fold WGAN-GP generators |
| `e0138ae` | 2026-11-19 12:29 | Phase 3 step 3.3: TabDDPM (official module vendored at b476257), published and residual denoisers |
| `dca456b` | 2026-11-19 14:08 | Phase 3 step 3.3e: seven LOAO-fold TabDDPM generators (residual denoiser) |
| `d52deec` | 2026-11-19 14:15 | Phase 3 step 3.4: classifier two-sample tests and generator gate |
| `d3e0df8` | 2026-11-23 13:59 | Phase 3.5: VAE interpolation v1 (unstable) and v2 (dequantised + gradient clipping), full + 7 LOAO folds |
| `6375389` | 2026-11-23 15:12 | Phase 3.6: LOAO evaluation, extension corpus x1, corpus builder names outputs by --out |
| `1444d94` | 2026-11-23 15:48 | Phase 3.6 diagnostic (a): leave-one-signature-out (low-variance and offset signatures) |
| `87b2672` | 2026-11-26 14:18 | Phase 3.6 generator check: generators trained without whole signature sets; LOAO with generator arms and smoothness check |
| `3c4bab7` | 2026-11-26 14:29 | Phase 3.6 tank-2 smoothness check on the VAE gain (post hoc) |
| `e0189f4` | 2026-11-26 14:54 | Phase 3.6: invariant-guided arm (invariant, invariant_onesided) in D1 and D2 |
| `f298965` | 2026-11-28 12:02 | Phase 3.6 (b): prospective zero-day test (SWaT 1, WADI 2, HAI AP17; Z1b sensitivity) |
| `48c14b9` | 2026-11-28 12:15 | Phase 3.6 (b): mechanism check - isolated inflow-pump violation (invariant_clean, post hoc) |
| `a94aded` | 2026-11-28 12:30 | Phase 3.7: invariant_clean in D1/D2 (closeout, post hoc) |
| `b4f60b5` | 2026-11-28 12:36 | Phase 3.7: closeout checks (DVC content check, MLflow run list) |
| `d874f5b` | 2026-12-11 13:44 | Paper 3 additions (9-10 Dec 2026): benign-only detectors, per-run outputs, HAI 21.03 test |

Some reports of a step record the commit before the step's own commit in `git_head`, because the run came before the commit; the script that ran is the one committed in that step.

## 1. Main protocol (pre-specified, 16–23 Nov 2026, before any detection result)

- **Data.** 60 s windows of the six registers; physics features always computed from windows by the released code. Benign and attack windows come from the simulator, split 60/20/20 by run (benign by day) before any model was trained. The released testbed day is held out for false-alarm checks only.
- **Families.** step, ramp, fab_clean, fab_matched, freeze, scale, replay. Matched fabrication is the negative control (blind to the physics channel by construction). Replay is an ordinary withheld family whose detection must be checked against its splices (decided 17 Nov after the seam diagnostic, before any leave-one-out result).
- **Generators.** Class-conditional WGAN-GP, physics-agnostic, no physics post-processing (design fixed 17 Nov before the full run). TabDDPM with the official module vendored unmodified; carry-forward rule fixed 18 Nov before any corpus run: keep the published denoiser if at most 1 % of generated values fall outside the per-feature training range, otherwise carry the residual variant forward, labelled as an adaptation. VAE for interpolation between pairs of known families; v1 was unstable, and the v2 fix (uniform dequantisation and gradient clipping) was decided on 19 Nov before any v2 run.
- **Classifier two-sample test and gate** (fixed in the script, 19 Nov, before the run). Per class, 2,000 real validation windows against 2,000 synthetic windows; generic (360 raw values) and physics-aware (17 features) gradient-boosted classifiers; out-of-fold AUC from five-fold group cross-validation; 95 % cluster-bootstrap interval. A generator passes if the lower bound is at most 0.5. Control: real validation against real test windows. Gate: lower physics-aware AUC, ties broken by the generic AUC, then by mean univariate separation.
- **Leave-one-attack-out and gain rule** (fixed 23 Nov before any run; additions of 22 Nov). Detector: gradient boosting on the 17 features, benign against any attack. Arms: none, reproduced, interpolated, both, naive, extra_real (ceiling of reproduced, diagnostic) and oracle, 12,000 added windows each, five seeds. Threshold: one false-alarm episode per 24 h on 100 simulated null days. A synthetic arm gains on a detectable family if the paired cluster-bootstrap 95 % interval of arm − none and of arm − naive both lie above zero and its released-day false alarms are consistent with the budget (exact Poisson interval of the median count over seeds contains the expected count). Headroom: none detects less than 95 % of the runs before harm. How a null would be read was fixed on 22 Nov: no headroom on any detectable family means no generator can gain on this corpus.
- **Expectation written before the run:** fab_clean is the family most likely to have headroom, because no other family shares its signature. (It did not: freeze carries the same low-variance signature.)

## 2. Signature-level withholding D1 and D2 (post hoc; design fixed 23 Nov 2026, before any run)

- **Question.** Is the lack of headroom explained by shared signatures, so that headroom appears once no known family carries a withheld family's signature?
- **Runs.** D1 withholds {fab_clean, freeze} and evaluates both; D2 withholds {step, ramp, scale, freeze} and evaluates all four. Arms none, naive, extra_real, oracle; detector, null, threshold, evaluation runs and seeds as in the main protocol.
- **Expectations.** D1: fab_clean below 0.95 (headroom), freeze at least 0.95 through the offset carriers. D2: ramp and scale below 0.95, freeze at least 0.95 through the low-variance cue, step uncertain.
- **Reading rule.** The shared-signature account is supported if fab_clean loses detection in D1, ramp and scale lose it in D2 and freeze stays detected in both; refuted if fab_clean stays detected in D1. (Result: supported for the single-signature families; the freeze clause failed, which refined the account to "every component of a signature must be carried".)

## 3. Generator check in D1 and D2 (post hoc; design fixed 26 Nov 2026, before any run)

- Generators retrained without each whole set (residual TabDDPM with 4,000 windows per class; VAE with 2,400 or 4,000 per family), same windows and seed as before. All eight arms; the four arms without generators had to repeat the earlier D1/D2 numbers exactly (consistency check).
- Check arm `interp_nolowvar`: interpolated windows minus those smoother on tank 1 than the 1st percentile of real benign windows. Reading rule: if interpolated gains on fab_clean while `interp_nolowvar` does not beat none, the gain is attributed to decoder smoothness, not to synthesis.
- Gain rule unchanged. Only D1 fab_clean and D2 ramp could show a gain, because naive already reached 1.000 elsewhere.
- **Expectations.** D1 fab_clean: reproduced no gain; interpolated uncertain, and if it gains, a smoothness-driven gain. D2 ramp: reproduced might beat none, beating naive uncertain.

## 4. Tank-2 smoothness check (post hoc; designed 26 Nov 2026 after the generator-check result, before its run)

- Arm `interp_nosmooth2`: interpolated windows with every window removed that is smoother on tank 1 or tank 2 than the benign 1st percentile. D1 fab_clean only, five seeds.
- **Reading rule.** The gain is attributed to tank-2 smoothness if `interp_nosmooth2` loses it (interval against none includes 0, or it falls to at most 0.5 with interpolated − `interp_nosmooth2` above 0); smoothness is ruled out if it keeps the gain (at least 0.95). Expectation: it loses most of the gain. (Result: an intermediate case the rule did not foresee, about a third of the gain lost; no further thresholds were tried.)

## 5. Invariant-guided arms in D1 and D2 (post hoc settings; violation list written 22 Nov, arms designed 26 Nov 2026, before any run)

- Real benign training windows of the fold, resampled; one violation per window, kind drawn uniformly, magnitudes from the plant and sensor model (tank height 600 mm, level noise 1.5 mm, noiseless flows, pump 3.6 L/min), never from attacks. Kinds: res_high, res_low, offset, stuck, inflow_pump, pump_switch (Table 2 of the paper). Arms `invariant` (all six kinds) and `invariant_onesided` (without res_low), 12,000 windows each.
- Rule: the main gain rule applied to `invariant`; `invariant_onesided` and the generator comparisons descriptive.
- **Expectations.** D1 fab_clean: `invariant` at least 0.9 through res_low, `invariant_onesided` at most 0.2. D2: both arms catch all four families, at least as well as naive on ramp. Released-day false alarms at risk. (Result: the one-sided expectation was wrong, 0.747.)
- **Stated limitation.** The kinds overlap families designed earlier (offset and step, stuck and freeze, res_low and fab_clean). The prospective test is the guard against this.

## 6. Prospective catalogue test (selection rule fixed 28 Nov 2026, 17:20 IST, before any attack list was opened in that session; evaluation design fixed before implementation)

- **Frozen before selection:** detectors and generators (commit `6375389`) and the invariant list (commit `e0189f4`).
- **Catalogues in order:** SWaT 2015 attack list, WADI 2017 list, the per-attack list of the earliest HAI release that publishes one (HAI 20.07). One type from each; within a catalogue the first entry that passes all four tests: (1) every manipulated point maps by a fixed table to the two-tank attack surface (level readings to h1/h2, flow readings to q_in/q12/q_out, pump or motorised-valve commands to a forced pump, anything else fails); (2) the pattern can be realised as stated, with magnitudes converted by role; (3) no family generator can produce it with any parameters; (4) not a duplicate of a type already taken. Every entry's classification was recorded.
- **Selected:** Z1 (SWaT attack 1, pump forced on, honest sensors), Z2 (WADI attack 2, q_in held at the full-pump value), Z3 (HAI 20.07 AP17, pump forced on or off while h1 repeats its own recording). Interpretation decisions recorded with their alternatives (forced on/off as one pattern; WADI 2's in-range value; AP17's valve direction; "repeat" realised as a replay of the level's own recording, where a strict reading would fail AP17). Labelled sensitivity variant Z1b: Z1 with the pump register showing the applied state.
- **Evaluation.** Detectors trained on corpus v1 with all seven families known; arms none, naive, reproduced, interpolated, invariant, invariant_onesided, oracle; main gain rule and headroom flag; detection as the metric for a type that never reaches harm.
- **Expectations.** Z1: headroom, invariant arms at least 0.9 through inflow_pump; Z1b: every arm but the oracle at most 0.5; Z2: none between 0.5 and 0.95, invariant at least 0.9; Z3: no headroom. (Result: the Z1 invariant expectation was wrong, 0.019; Z2 had no headroom.)

## 7. Mechanism check `invariant_clean` (post hoc; designed 28 Nov 2026 after the prospective result, before its run)

- `invariant` with inflow_pump replaced by pump_flip (pump register inverted, q_in and levels untouched). Arms none, naive, interpolated, invariant, invariant_clean on all four types; the first four had to repeat the prospective numbers exactly.
- **Reading rule.** Supported if invariant_clean reaches at least 0.9 before harm on Z1 with consistent false alarms; not supported at 0.5 or less; Z2 and Z3 should stay at least 0.95 and Z1b at most 0.1. Because it was designed after seeing Z1, Z1 is mechanism evidence only; the prospective verdict stands as measured. One check, no variants.

## 8. `invariant_clean` in D1 and D2 (post hoc; 28 Nov 2026)

- Arms none, naive, oracle, invariant, invariant_clean; the first four had to repeat the earlier numbers. Expectations: D1 fab_clean at least 0.9; D1 freeze and all D2 families at least 0.95; released day consistent.

## 9. Additions of 9 Dec 2026 (designed together in one dated record, fixed about 20:00 IST, before any run)

What had been looked at before the design was written: the HAI 21.03 file list, column names, time spans, attack label columns and the attack table of the HAI technical documentation. No sensor value, feature or detector output.

**Part B — detectors trained on benign data only, simulation (post hoc in the paper's sense).**
- Isolation Forest (200 trees, seeds 20261123–20261127) and Mahalanobis distance (features standardised by median and IQR, Ledoit–Wolf covariance), fitted on the benign training windows of corpus v1 (at most 8,000), thresholded on the same 100 null days; evaluated on the validation and test runs of all families and of Z1, Z1b, Z2, Z3.
- **Consistency check required before any new arm was read:** the `none` arm in normal leave-one-out mode must repeat the recorded rates, and none/naive/invariant/invariant_clean in D1, D2 and the prospective test must repeat theirs; otherwise new arms are compared with arms run in the same environment.
- **Expectations.** Both detectors catch step, ramp, scale, freeze and fab_clean before harm in most runs; fab_matched and replay near chance; Z1 likely caught; Z1b uncertain. If so, the paper's message changes: physics features carry the generalisation, and synthetic attack data matters for supervised detectors only.

**Part A — real-data test on HAI 21.03 (fixed before any HAI sensor value, feature or detector output).**
- **Split.** train1 fits every feature model and supplies benign training windows; train2 sets every threshold; train3 and the benign periods of test1–test5 (more than 600 s from any attack) are held out for false alarms.
- **Groups.** Each attack is assigned the control loops it targets, from the attack table (P1-PC, P1-FC, P1-LC, P2-SC, P2-TC, P3-LC). Fold G withholds every attack that touches G. Primary set of fold G: attacks whose every component is on G (28 in all); secondary: every attack that touches G.
- **Features.** Analog points (at least 50 distinct values and at least 5 % non-zero first differences in train1); ridge residual of each point on its own 5 lags and the current values of the other analog points of the same process (alpha 1); four features per point on a 60 s window scored every 10 s.
- **Detector and threshold.** The simulation study's gradient-boosted classifier; benign windows from train1 (stride 60 s), attack windows from the known attacks (stride 10 s, overlap at least min(30 s, duration)); threshold for one false-alarm episode per 24 h on train2 from an exponential tail on the top 10 % of 60 s block maxima. Detected: an alarm from attack start to end + 60 s. Seeds 20261209–20261213.
- **Arms.** none; naive (known-attack windows jittered by one quantisation step and scaled by U(0.95, 1.05)); invariant (train1 benign windows, one violation on one analog point: res_high, res_low, offset, stuck, magnitudes from train1 statistics); Isolation Forest and Mahalanobis on train1 windows; oracle (known attacks plus the same loop's other single-loop attacks, one seed). 12,000 added windows per augmentation.
- **Rule (H1).** Invariant gains if (i) the paired cluster-bootstrap 95 % interval (2,000 resamples over attacks) of invariant − none lies above 0, (ii) the same against naive, and (iii) its train3 false alarms are consistent with the budget (exact Poisson 95 % interval of the median count over seeds contains the expected count). Headroom: none below 0.95. Comparisons with the benign-only detectors are reported, not part of the rule. If none's false alarms on the test benign periods exceed five times the budget, that is reported as found; a labelled post hoc analysis may follow.
- **Expectations.** Headroom in most folds; H1 holds; the benign-only detectors also detect much, possibly as much as invariant. (Result: H1 not met, because condition (iii) failed in fold P1-FC.)

**Post hoc analysis (fixed 9 Dec 2026 after the primary HAI result, before its run).** Detection at a matched false-alarm rate: for each arm, seed and fold, the smallest threshold with at most three episodes in the 3.83 benign days of the test recordings; arms none, invariant, Isolation Forest and Mahalanobis. One analysis, no variants.

**Environment of the 9 Dec runs.** A second computing environment (Python 3.13, numpy 2.5.3, pandas 3.0.5, pyarrow 26.0.1, scikit-learn 1.5.2), with the corpora rebuilt by the released builder from the stated seeds. The rebuilt corpus files differ byte-wise (another Parquet writer) while every count in the build summaries equals the record. The required consistency check passed: every detection rate of the re-run arms repeated the record; released-day false-alarm counts differed by a few episodes in some seeds and stayed within the budget.

## 10. Consistency checks

Every experiment that shares an arm with an earlier one had to reproduce it, and every such check passed: the generator check (no-generator arms), the tank-2 check, the invariant arms, the mechanism check, invariant_clean in D1/D2, and the 9 Dec re-runs (detection rates). In a fresh run, the HAI script reproduced its three result files byte for byte, and `scripts/benign_only_contrasts.py` reproduced `reports/hai_p3/sim_benign_only_contrasts.json` byte for byte.
