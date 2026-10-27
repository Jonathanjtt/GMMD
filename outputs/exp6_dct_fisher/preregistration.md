# exp6 Stage-1 preregistration (written 2026-10-27 ~08:40 UTC, before any candidate B/C/D outcome)

Known when this was written: the Stage-0 tests (`tests/test_exp6.py`, 15 passing), the GPU calibration
(`calibration/*.json`), the development screen (`dev_screen/spectral_screen.json`, test 0–3), and the
replicate noise of candidate A on the DEVELOPMENT trajectories (`pilot_dev_replicate_noise.json`).
No fit of B, C or D exists on any split; no validation or confirmation evaluation of any candidate has run.
Config: `configs/exp6_dct_fisher.toml` ([[fisher.variants]], [mle], [pilot]).

## 1. Data
| role | split / trajectories | conditions | use |
|---|---|---|---|
| development | test 0–3 | 40 | chose DCT (screen); margins' noise floors (A vs A_r1). Never reported as test. |
| selection (exploratory) | val 0–3 | 40 = 4 trajectories × 10 interval-start states | all candidates; C's selection |
| confirmation | test 4–7 | 40 | A, selected C, D only. Not used by the DCT screen; exposed to exp5 diagnostics (exp5 `diag_nll`, tau/v_anc used all 8 test trajectories), so NOT untouched |

A "condition" is one (anchor, interval) starting state; the 10 conditions of a trajectory are its successive
interval starts, so the trajectory is the independent unit. Each condition has 64 fp32 teacher rollouts of the
interval (reference sets A and B, 32 each). No untouched reference data exist; independent confirmation would
need new teacher trajectories and references (~16 k + 1.02 M fp32 NFE; at the measured fp32 rate of ~37 ms per
image-NFE about 10.7 GPU-h) — not run (PROMPT.md: no new teacher trajectories in the first prototype).

## 2. Candidates (equal oracle budget per iteration: K M = 8 × 4 = 32 calls per anchor, as IBW's B = 4)
* **A** isotropic IBW, exp5 `frozen` = `prior_free` @ 25 iterations (bit-identical, verified), c = 0.5.
  Longer-budget curve: `prior_free` @ 50/100/200/300 (same seeds); `prior_free_fine` @ 10 (fresh seeds);
  replicate `frozen_r1` @ 25.
* **B** isotropic joint-Fisher, h = 0.5 (`iso_h0p5`).
* **C** DCT band-diagonal joint-Fisher, h ∈ {0.5, 0.25} (`dct_h0p5`, `dct_h0p25`).
* B and C: K = 8, weights fixed 1/K, M = 4, log-variance step clip ±1, variance-first splitting, 200 iterations,
  snapshots 10/25/50/100/200 (= 320 … 6,400 oracle calls), IBW's init (prior_free) and IBW's seed streams
  (vid 0), so their first iterate's samples equal IBW's.
* **D** DCT ML on endpoints: fit on one reference set (32), score on the other, both ways; K = 8 fixed-weight
  MAP-EM (5 restarts, ≤ 100 iterations, shrinkage nu = 1 toward the pooled band variance, floor 1e-6 × pooled);
  diagnostics K = 1 DCT and K = 1 isotropic (closed form). Not a capacity ceiling.
* Init sensitivity: the SELECTED C configuration is re-run on val with exp5's `frozen_r1` streams (vid 1001).

## 3. Metrics (`gmmd/exp6/evaluate.py`)
M1 held-out NLL (nats/dim) of the 64 teacher rollouts under the exact fitted density, j0–j8. **Deviation from
PROMPT.md:** the prompt's primary endpoint spans j6–j9, but at j9 a score-based fit lives at the sigma_min
state and its pushforward through the teacher's noise removal has no density. Primary = j6–j8 (exact); j9 =
predeclared secondary surrogate: NLL of the teacher's final images under the K = 1 ML projection, in the
candidate's own family, of 256 pushforward draws. M2 exp5 stage-A excess MMD² (DINOv2, pixels) of 32 draws
(one seed per condition shared by all candidates). M3 squared mean bias / tau; band-variance ratios in the 144
DCT bands. M4 contrast / Laplacian ratios of Tweedie-denoised draws, overshoot (denoised values outside [0, 1]),
finiteness. Plus oracle calls, wall time, clip hits, stopping.

## 4. Inference
Per trajectory, average the paired per-condition difference over the block's intervals (equal weights), then
cluster-bootstrap the trajectory means (10,000 resamples, percentile 95 % CI). With 4 trajectories the CI is
crude; per-trajectory values and sign counts are reported beside it.

## 5. Selection of C (on val)
Among C's 2 configurations × 5 snapshots: the lowest mean NLL over j0–j8 (equal weights) is "best"; the
selected one is the SMALLEST oracle budget whose paired CI of (its j0–j8 mean NLL − best's) has lower bound
≤ 0; equal budgets → the larger step. A's operating point stays exp5's 25 iterations; A's best snapshot on val
is reported as a sensitivity analysis only.

## 6. Margins and tolerances (units: nats per dimension, ×1e-3; fixed now)
Application anchors from exp5 (crude, from hybrid samplers and exp5's held-out NLL): main − ablation over
j6–j8 = 15.5e-3 ↔ 6.5–12.6 FID; over j3–j5 = 1.3e-3 ↔ 17–24 FID; over j0–j2 = 0.31e-3 ↔ 3–6 FID.
Noise floors = 3 × the replicate SE of A on development data (late 0.145, mid 0.019, early 0.004; DINOv2 0.005).

| quantity | value | basis |
|---|---|---|
| primary superiority margin m (j6–j8 mean, C − A) | **−2.0e-3** | ≈ 1–1.6 FID-equivalent; ≥ 3 × noise (0.44e-3) |
| non-inferiority j3–j5 (C − A, CI upper) | **+0.1e-3** | ≈ 1.3–1.8 FID-equivalent; ≥ 3 × noise (0.06e-3) |
| non-inferiority j0–j2 (C − A, CI upper) | **+0.1e-3** | ≈ 1–2 FID-equivalent; ≥ 3 × noise (0.01e-3) |
| DINOv2 stage-A excess, j0–j8 (C − A, CI upper) | **+0.02** | 3 × noise = 0.015 |
| overshoot, j0–j8 mean (C − A) | **+0.005** | 3 × noise (0.0017) |

## 7. Gate L (local evidence)
On val (exploratory) AND on the confirmation set with C's selected configuration fixed:
L1 primary: point estimate ≤ −2.0e-3 and 95 % CI upper bound < 0.
L2 non-inferiority at j0–j2 and j3–j5 (CI upper ≤ +0.1e-3 each).
L3 protected: every C fit finite and not stopped, every draw finite; DINOv2 and overshoot tolerances above.
Gate L passes only if val and confirmation both pass. Late-only gains are reported as late-interval gains.

## 8. Gate G (whole-chain justification), only if Gate L passes
G1: j3–j5 mean(C − A) CI upper < 0 on val and on confirmation → pass.
G2 (if G1 fails): composition diagnostic — an online DCT-Fisher chain (the repository's `ibwchain` construction
with the solver swapped; fits at the chain's own states; selected configuration, iterations capped at 50, i.e.
≤ 16,000 oracle calls per image), 64 images on exp5's IBW-chain x_T seeds, exp5's FID protocol at n = 64 with a
paired bootstrap: pass if FID(DCT chain) − FID(IBW chain) has 95 % CI upper < 0. A diagnostic only.
If L passes and G fails → a budgeted student feasibility pilot (≤ 6 GPU-h: 16 training trajectories of the
selected C configuration; DCT-Fisher student and a matched DCT endpoint student, 3,000 steps each, plus an
isotropic-IBW student trained identically; go if the DCT-Fisher student's FID at n = 1,024 beats the isotropic
one with paired CI upper < 0). If L fails → stop the expensive branch and report the diagnosis; if D ≫ C,
diagnose target mismatch / optimisation / objective before any full Fisher cache.

## 9. Measured costs used for the ETA (H200, GPU 0, shared with another user's light job)
11.3 ms per oracle call (TF32, batch 64); 1.43–1.47 s per fitting iteration of 4 anchors for IBW, iso and DCT
alike; evaluation 4.7–7.5 s per (condition, candidate); student step 0.52 s (DCT) / 0.55 s (exp5 iso).
Pilot ETA: val fits 3 × 49 min; val evaluations ~1.4 h (CPU MMD overlaps the fits); confirmation ≤ 1.1 h;
replicate ≤ 0.9 h; G2 chain (if needed) ≤ 3.2 h.

## 10. Known limitations, stated in advance
A's 25-iteration setting was itself selected on these val pairs in exp5 (favours A). The joint-Fisher geometry
effect is isolated only within isotropic covariances (A→B); B→C is the family effect under Fisher; no DCT
Wasserstein solver. The neural score need not be conservative: the updates need not descend a global KL, and no
reverse-KL value is reported. Fitting the continuous-time Bayes conditional does not remove its mismatch with
the teacher's 200-step discrete kernel.
