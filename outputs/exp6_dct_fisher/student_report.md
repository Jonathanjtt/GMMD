# exp6 addendum A: teacher-endpoint DCT student — results (2026-11-02)

Preregistered in `preregistration.md` addendum A (commit 9c517ce, before training). Run:
`run/exp6_dct_student.sh` (08:30–11:10 UTC, GPU 0). Files: `student/dct_endpoints/` (not committed, large),
`fid_n1024_dct_student.json`, `evals/test/student__dct_endpoints/`, `pilot/report_test_students.json`.

## Primary (preregistered): worse, conclusive
FID at n = 1,024 (exp5's protocol and x_T / draw seeds), paired bootstrap:
**FID(DCT student) − FID(exp5 isotropic endpoint student) = +14.4 [+13.6, +18.5]** → the DCT student is worse.
The interval excludes 0 and |Δ| ≥ 5, so the preregistered 5,120-image extension was not triggered.

| method (n = 1,024) | FID ↓ | precision | recall | contrast | mean intensity | near-black (mean < 0.10) |
|---|---|---|---|---|---|---|
| teacher (2,000 steps) | 22.6 | 0.769 | 0.464 | 0.257 | 0.418 | 1 |
| ancestral, 50 steps | 44.3 | 0.850 | 0.162 | 0.223 | 0.409 | 0 |
| ancestral, 20 steps | 69.1 | 0.743 | 0.018 | 0.198 | 0.410 | 1 |
| exp5 endpoint student (isotropic, learned weights) | 74.3 | 0.660 | 0.017 | 0.176 | 0.362 | 49 |
| exp5 untrained init | 77.6 | 0.577 | 0.001 | 0.176 | 0.424 | 0 |
| **exp6 DCT endpoint student (fixed weights)** | **88.8** | **0.771** | 0.033 | 0.172 | **0.263** | **170** |
| ancestral, 10 steps | 94.4 | 0.522 | 0.000 | 0.174 | 0.407 | 0 |
| exp5 IBW student (main) | 111.7 | 0.649 | 0.000 | 0.125 | 0.397 | 11 |

Sampler instrumentation verified for every chunk: 10 network evaluations and 10 draws per image, 0 teacher score
evaluations, 0 teachers constructed, 0 IBW / Fisher iterations, no gradients.

## What drives it: more images collapse to dark, starting at high noise
* 170 / 1,024 images (16.6 %) are near-black vs 49 (4.8 %) for the isotropic student; mean intensity 0.263 vs
  0.362 (teacher 0.418). Precision rises to the teacher's level (0.771) and recall doubles (0.033 vs 0.017): the
  images that do not collapse look at least as good as the isotropic student's. FID is dominated by the collapsed
  fraction (a post-hoc FID on non-collapsed images was NOT computed — it would change n and the comparison).
* Locally, at the held-out test trajectories 4–7 (primary local set; development trajectories 0–3 agree), the DCT
  student is better than the isotropic one where the pilot predicted and worse where the collapse starts:

| per-interval, DCT student vs isotropic student | j0–j2 (high noise) | j3–j5 | j6–j8 | j9 (final) |
|---|---|---|---|---|
| held-out NLL of teacher rollouts (10⁻³ nats/dim) | +0.016 [+0.014, +0.018], worse in 12/12 | −0.20 [−0.24, −0.15], 12/12 | **−4.9** [−6.4, −3.4], 12/12 | −80 [−113, −49] |
| lowest-band variance / teacher's (iso → DCT) | ≈ 1.0 → 1.0 | 0.94–0.70 → 1.0–1.06 | 0.57–0.37 → 1.04–1.12 | 0.22 → 1.06 |
| squared mean bias / tau at j0 (iso → DCT) | 0.0006 → **0.0027** | ≈ equal | ≈ equal | ≈ equal |
| contrast ratio j0 / j1 (iso → DCT) | 0.89 / 0.92 → **0.84 / 0.80** | ≈ equal | ≈ equal | ≈ equal |
| DINOv2 excess j0 / j1 (iso → DCT) | 0.065 / 0.026 → **0.116 / 0.204** | ≈ equal | 0.08–0.18 → 0.13–0.32 | 0.51 → 0.57 |

  exp5 traced its isotropic student's collapses to its high-noise transitions (j0–j2). The DCT student's
  high-noise transitions are measurably worse (4× the mean bias at j0, lower contrast, higher DINOv2 excess),
  consistent with more collapse; its mid/late transitions are measurably better in likelihood and band variance.
* Training: validation NLL best at step 2,000 (1.4045), then rising to 1.4089 at 12,000 while the training loss
  keeps falling — the same overfitting as exp5's endpoint student (best at 1,750) with 4 endpoints per condition.

## Answer to the addendum's question
No — under this training setup the DCT family's local advantage does not survive amortisation and ten-step
composition: end to end the DCT student is 14 FID worse than the isotropic endpoint student, because more
trajectories collapse to dark images from the high-noise steps, even though its mid/late transitions fit the
teacher's better.

## Not separated (limitations)
* Two things differ from exp5's student: the covariance family AND fixed vs learned mixture weights (exp5's
  learned weights were near uniform, but at high noise a learned weight could still steer away from dark modes).
* The DC coefficient (global brightness per channel) shares band 0 with ~44 low-frequency coefficients; a
  brightness drift at j0–j2 could come from that band's variance or from the mean head — not tested.
* One training seed; FID at n = 1,024 only (conclusive by the preregistered rule).

## Cheap follow-ups that would localise the cause (not run)
1. Hybrid samplers (DCT student at some interval blocks, isotropic elsewhere; same x_T and draws): ~20 min GPU
   for 8 hybrids x 1,024 images + FID — shows whether swapping only j0–j2 removes the collapse.
2. Fixed-weight isotropic endpoint student (~2 GPU-h): separates "family" from "fixed weights".

## POST-HOC diagnostics (2026-11-02, after the result; not preregistered) — `gmmd/exp6/diag_components.py`
**Dead components.** Posterior responsibilities of each student's components for the 64 held-out fp32 teacher
rollouts (test 4–7, `pilot/diag_component_responsibilities.json`): at j0 one component explains 100 % of the
teacher's samples in BOTH students (DCT comp 7; iso comp 7), at j1 one explains 92–95 %, at j2 one 92–99 %; at j3
the responsibility spreads over 3–4 components. The other components receive no training signal at high noise
and their means drift (DCT comp 2 mean pixel value −1.56 at j0, comp 6 −0.65). With FIXED weights they are drawn
7/8 of the time at j0–j2; the isotropic student LEARNED to give its active component 0.51 (j0) and its darkest
component 0.05, so it draws dead components ~50–75 % of the time but rarely the darkest.

**Masking them removes the collapse but not the gap** (`fid_n1024_diag_components.json`, same x_T and draws):

| 1,024 images | FID | P | R | brightness SD | near-black |
|---|---|---|---|---|---|
| DCT student | 88.8 | 0.771 | 0.033 | 0.142 | 170 |
| DCT, comps 2 & 6 never drawn at j0–j1 | 83.2 | 0.821 | 0.020 | 0.106 | 6 |
| DCT, only the active component at j0–j2 | 82.3 | 0.836 | 0.011 | 0.083 | 0 |
| exp5 isotropic student | 74.3 | 0.660 | 0.017 | 0.126 | 49 |
| teacher | 22.6 | 0.769 | 0.464 | 0.120 | 1 |

Paired: DCT − masked(j0–j2) [+5.0, +8.9]; masked(j0–j2) − iso [+7.4, +11.0]. Masked, the DCT student has the
highest precision of all students (above the teacher's) and no collapse, but too little diversity: brightness SD
0.083 vs the teacher's 0.120. The isotropic student's low-weight "dead" components inject brightness variety
(and 49 black images). Reading: the dark collapse is a fixed-weight artefact; the remaining gap is a lack of
global diversity in the composed chain, although each step's band variances match the teacher's at the
teacher's own states (an accumulation effect, not yet localised).
