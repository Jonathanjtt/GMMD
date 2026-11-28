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

---

# Addendum A (2026-11-02, before any training): teacher-endpoint DCT student (pilot report option 3)

Approved by the user 2026-11-02 after the Stage-1 pilot (Gate L failed literally on L3's overshoot rule; the
rule is NOT amended here). This addendum is written and committed before the student is trained.

**Question.** Does the DCT band-diagonal family's local advantage survive amortisation and ten-step composition
when the network is trained on the teacher's own endpoints (no fitted targets)?

**Student (`dct_endpoints`).** `gmmd/exp6/student.py::DCTMixtureStudent`: exp5's teacher-initialised NCSN++ mean
head, K = 8, FIXED weights 1/K, conditional per-component band variances over the 144 DCT bands,
log lambda_kb = log lambda_ref,j,b + 6 tanh(delta / 6) with lambda_ref,j,b = median over the training pairs of
the endpoint band spread (unbiased, 3 dof per pair). Exact standardised mixture likelihood
(`dct_standardized_nll`, tested in Stage 0).

**Data.** exp5's training endpoints: 64 training trajectories x 10 intervals = 640 conditions x E = 4 fp32
200-step teacher rollouts (j9: final images), rows resampled with replacement (disclosed reuse). Checkpoint
selection: val trajectories 0-3, reference set A (32 rollouts per condition). No IBW or Fisher information.

**Training.** exp5's settings unchanged: 12,000 steps, 16 conditions x 8 rows per step, AdamW (trunk 2e-5, head
2e-4), warm-up 300, cosine to 0.1, EMA 0.999, grad clip 1, validation every 250 steps, best EMA checkpoint by
validation NLL, TF32, seed 0. One training seed (disclosed). No tuning; a non-finite run is reported, not retried
silently.

**Comparator.** exp5 `student:ablation_endpoints` (isotropic, LEARNED weights, same data and settings; best at
step 1,750). The weights differ (fixed vs learned) as well as the family; exp5's learned weights were near
uniform (draw perplexity 5.6-6.8 of 8). A fixed-weight isotropic control is run only if the primary result is
inconclusive (+~2 GPU-h).

**Primary endpoint.** FID at n = 1,024 with exp5's protocol (x_T seeds 1,000,000+, the same per-image draw seeds
seed_of(71, s), 30 k CelebA-HQ reference, inception-v3-compat/2048, uint8 upstream preprocessing), paired
bootstrap (2,000): Delta = FID(dct_endpoints) - FID(ablation_endpoints).
* improvement: 95 % CI upper < 0; practically meaningful: point <= -5 FID (~6 x exp5's bootstrap SD).
* inconclusive (CI contains 0, or |point| < 5): extend BOTH students to n = 5,120 (seeds 1,000,000..1,005,119),
  FID between the students only (no teacher images at that n), paired bootstrap; the n = 5,120 result decides.

**Secondary.** Precision / recall (vgg16, k = 3), image statistics, near-black collapse rate (exp5's definition:
mean intensity < 0.10; ablation 49 / 1,024), vs ancestral-20 (69.1) and the teacher (22.6) from exp5's file.
Local held-out metrics (gmmd/exp6/evaluate.py) at test trajectories 4-7 (primary local set; test 0-3 reported
separately as development data): held-out NLL of the 64 fp32 teacher rollouts under each student's own mixture
(exact at every interval including j9 -- students emit final images), DINOv2 / pixel excess, band ratios, detail
-- vs exp5's ablation and main students and the pilot's A, selected C and D (K = 1) fits; amortisation gap =
student - D(K = 1, cost-corrected, post-hoc as in the pilot). Cluster bootstrap over trajectories.

**Instrumentation.** The standalone sampler must report exactly 10 network evaluations and 10 mixture draws per
image, 0 teacher score evaluations, 0 teachers constructed, 0 IBW or Fisher iterations, no gradients.

---

# Addendum B (2026-11-02, before any fine-tuning): content-space objective at the high-noise steps

Motivation (post-hoc diagnostics, student_report.md): the DCT endpoint student's dark collapses come from dead
mixture components drawn under FIXED weights; with them masked it still lacks global diversity (brightness SD
x0.70 of the teacher's), set at j0-j3, where the raw-state likelihood carries ~1e-6 of its variance in content.
User chose (2026-11-02) to try a denoised-space (content) objective at j0-j3.

**Runs** (`gmmd/exp6/finetune_den.py`), both from `student/dct_endpoints/ckpt_best.pt` (EMA), both with a new
zero-initialised logits head (LEARNED weights, uniform at the start), identical data order and draws (seed 0),
2,000 steps, exp5's learning rates (trunk 2e-5, head incl. logits 2e-4), warm-up 100, cosine to 0.1, EMA 0.999,
clip 1, TF32; the FINAL EMA weights are evaluated (no checkpoint selection):
* `lw` (control): raw-space standardised NLL only (alpha = 0) -> isolates the effect of learned weights;
* `lw_den`: + alpha = 1 x content likelihood at j0-j3 (pairs with j <= 3).

**Content likelihood.** Targets y = fp32 teacher Tweedie denoiser of each training endpoint at its end-state time
(train endpoints E = 4 at j0-j3; val reference set A for monitoring). Student component k's implied clean image
x0_k = x + sigma_t^2 h_k (from its mean). L_den = -(1/n_inc) log sum_k pi_k N(y; x0_k, nu_j) over the DCT
coefficients of radial bands 0-11 of every channel (19,440 of 196,608; above band 11 the teacher's denoised states
at j0-j3 are dominated by amplified score error -- per-coefficient spread ~1.8 at j0 in the top band), nu_j,b =
median over training pairs of the endpoints' unbiased spread of y in band b (fixed).

**Endpoints.** Primary: FID(lw_den) - FID(lw), n = 1,024, exp5's protocol and seeds, paired bootstrap:
the content term helps if CI upper < 0. Secondary: FID(lw_den) and FID(lw) vs exp5's isotropic endpoint student
(74.3) and the original DCT student (88.8); near-black count; chain diversity per boundary
(`gmmd/exp6/diag_diversity.py`: brightness SD and low-frequency dispersion ratios to the teacher); learned weight
entropy at j0-j3. One seed each; 1,024 images (extend both to 5,120 if |FID(lw_den) - FID(lw)| < 5 or the CI
contains 0).
