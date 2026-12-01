# Exp7–Exp16: conditional Gaussian mixtures for diffusion jumps

This branch contains the code and compact scientific record for the experiments
completed from 27 November to 1 December 2026. A frozen CelebA-HQ 256 NCSN++
teacher supplies actual stochastic reverse transitions. A student predicts a
Gaussian mixture in the full RGB state, replacing several teacher updates with
one mixture draw. K1 denotes one Gaussian and K4 four mixture components.

**Result:** the tested students did not achieve quality-preserving acceleration
against a reasonable teacher sampler at the same teacher-call budget. They did
learn input-dependent information, but conditional means and spatial covariance
remained inaccurate. Direct per-condition fitting performed better than the
reusable networks. In the fresh-root Exp16 comparison, K4 beat the ordinary K1
control but lost to a Gaussian with exactly the same mean and full covariance.
This separates the mixture's higher-order shape from its first two moments.

## Experiment map

| Experiment | Question | Record |
| --- | --- | --- |
| Exp7 | Can a neural K1/K4 student learn actual reverse transitions and chain three jumps? | [Report](outputs/exp7_real_transition_student_2026-11-27/REPORT.md), [interpretation](outputs/exp7_real_transition_student_2026-11-27/INTERPRETATION.md) |
| Exp8 | How much better can fixed-condition fits do, and does longer student training help? | [Direct-fit report](outputs/exp8_fixed_state_diagnostic_2026-11-29/REPORT.md), [budget-control protocol](outputs/exp8_transition_budget_2026-11-29/protocol.json) |
| Exp9 | Does adding a multiscale objective improve conditional samples and chained generation? | [Report](outputs/exp9_multiscale_energy_2026-11-29/REPORT.md) |
| Exp10 | Does a K4 fit beat a Gaussian with identical mean and complete covariance? | [Report](outputs/exp10_moment_matched_capacity_2026-11-29/REPORT.md) |
| Exp11 | Can a larger real-transition bank and a single jump produce useful generation? | [Review](outputs/exp11_review_2026-11-30/REVIEW.md), [protocol](outputs/exp11_gmm_first_2026-11-30/revision2/protocol.json) |
| Exp12 | Does a matched objective intervention recover the single-jump student? | [Review](outputs/exp12_single_segment_recovery_2026-11-30/revision2/REVIEW.md) |
| Exp13 | What improves when only the mean is trained? | [Review](outputs/exp13_conditional_mean_2026-11-30/mean_training/REVIEW.md) |
| Exp14 | Can covariance be learned while the improved mean is frozen? | [Report](outputs/exp14_frozen_mean_covariance_2026-11-30/batch2/REPORT.md) |
| Exp15 | Does fixing diagonal noise isolate useful learned spatial correlations? | [Report](outputs/exp15_fixed_diagonal_2026-11-30/REPORT.md), [saved-evidence diagnosis](outputs/exp15_fixed_diagonal_2026-11-30/saved_evidence_diagnosis.json) |
| Exp16 | Do data-budget changes and 16 fresh conditions confirm the earlier findings? | [Report](outputs/exp16_data_budget_confirmation_2026-12-01/REPORT.md), [numerical results](outputs/exp16_data_budget_confirmation_2026-12-01/REPORT.json) |

The Exp11 review corrects the interpretation of its original weak coarse-teacher
baseline: distributing the same teacher-call budget across the remaining path
produced much better results. Exp14 failed its four-condition scientific gate;
its dependent full-data fits did not run. Exp12 generated only the arm that
passed its gate. These stages must not be described as completed image tests.

## Main quantitative observations

- Exp13 reduced validation excess mean MSE from 0.018276 to 0.010443 (42.9%).
  Final DINO MMD² estimates changed from 0.096889 to 0.076926, while images
  retained blur and double contours. This is exposed-validation evidence.
- Exp15 improved the selected rank16 composite model's pooled covariance
  calibration error by 50.9%, but final MMD² was 0.084756, versus 0.076926 for
  its frozen-mean baseline. Better partial calibration did not establish better
  final generation.
- Exp16 used 16 fresh root conditions, independent train/validation/test/reference
  branches, and three preregistered primary comparisons. At 64 direct-fit
  training branches, conditional DINO energy was 0.230027 (K1), 0.198104 (K4),
  and 0.184435 (exact-full-moment Gaussian); lower is better. K4 minus the
  matched Gaussian was +0.013668, with Bonferroni-adjusted bootstrap interval
  [0.003090, 0.023789].
- Exp16's largest neural budget (256 training roots × 8 branches) gave K4-minus-K1
  energy -0.001945, adjusted interval [-0.017506, 0.015464]. No reliable K4
  advantage was established. Root-count and branch-count controls use one
  network training seed and do not settle asymptotic data sufficiency.

The exact-moment Gaussian retains all factors needed to match K4's covariance;
it is a structural diagnostic, not a matched-parameter-count control. Direct
fits require teacher data for the current input and are not deployable jump
predictors. Results concern the tested teacher, intervals, families and training
procedures; they do not establish Gaussianity or a general GMM capacity limit.

## A few saved visual examples

Examples are the first fixed cases, not selected by quality. The full visual
record remains in the original local output folders.

- [Exp11 training curves](outputs/exp11_review_2026-11-30/training_curves.png)
- [Exp11 same-budget comparison, root 11200001](outputs/exp11_review_2026-11-30/budget_validation/11200001.png)
- [Exp13 mean-only comparison, root 11200001](outputs/exp13_conditional_mean_2026-11-30/mean_training/validation/final_11200001.png)
- [Exp15 covariance comparison, root 11200001](outputs/exp15_fixed_diagonal_2026-11-30/rank16/validation/final_11200001.png)
- [Exp16 final comparison, root 16100001](outputs/exp16_data_budget_confirmation_2026-12-01/cases/16100001/final.png)
- [Exp16 final comparison, root 16100002](outputs/exp16_data_budget_confirmation_2026-12-01/cases/16100002/final.png)

## What is included and how to use it

The publication includes experiment modules, their transitive local code
dependencies, numerical tests, Slurm launch/review scripts, original scientific
protocols and result summaries. Some earlier helper modules are included because
the Exp7–Exp16 evaluators import them; unrelated earlier output collections and
reports are omitted.

`training_metrics_summary.json` files preserve aggregate metrics and every
logged update, replacing repeated per-root metric lists with counts. Their
source-result and source-history SHA256 hashes identify the complete originals.
[publication_exp7_exp16.json](publication_exp7_exp16.json) lists the included
files, sizes, hashes and exclusions.

Raw trajectory arrays, teacher weights, model/optimizer checkpoints, duplicate
frozen source trees, scheduler logs and bulk image mosaics remain local. This
is a compact source/results publication, not an exact-restart data bundle.
Consequently, links in original reports to omitted full grids or raw arrays are
local-artifact references. Evaluators and continuation scripts need those
original artifacts; the compact checkout alone cannot regenerate completed
results. Original audit/protocol hashes are preserved, not rewritten to hide
omissions. Some automatic reports captured their own job as RUNNING; completed
result reviews describe the final state.

Use the existing installation instructions in [README.md](README.md). Numerical
tests do not need teacher weights or trajectory data. Cluster scripts retain
their original account, partition and environment conventions; inspect these
before intentionally submitting a new run. No new training or inference was
performed to prepare this publication.
