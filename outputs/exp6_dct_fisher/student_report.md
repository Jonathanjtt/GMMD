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

**Where the chain loses (or gains) global diversity** (`gmmd/exp6/diag_diversity.py`,
`pilot/diag_chain_diversity.json`; POST-HOC). Teacher: 76 cached trajectories (final step: exp4's 1,024 images);
students: 256 chains each, same x_T. Tweedie-denoised states at each boundary; ratio student / teacher of the
SD over images of global brightness, and of the low-frequency (radial bands 0–2) dispersion:

| boundary (start of interval) | 1 | 2 | 3 | 4 | 5 | 6–9 | final |
|---|---|---|---|---|---|---|---|
| sigma | 122 | 43 | 15 | 5.3 | 1.9 | 0.65–0.03 | 0 |
| teacher brightness SD | 0.074 | 0.102 | 0.111 | 0.119 | 0.119 | 0.119 | 0.120 |
| DCT, active component only at j0–j2: brightness / low-freq | ×0.90 / ×0.92 | ×0.81 / ×0.86 | ×0.74 / ×0.76 | ×0.71 / ×0.73 | ×0.71 / ×0.71 | ×0.71 / ×0.71 | ×0.70 / ×0.69 |
| DCT student (fixed weights) | ×2.47 / ×1.51 | ×1.75 / ×1.22 | ×1.49 / ×0.99 | ×1.32 / ×0.89 | ×1.31 / ×0.86 | ×1.30 / ×0.84 | ×1.29 / ×0.82 |
| exp5 isotropic student | ×1.69 / ×1.17 | ×1.30 / ×1.03 | ×1.26 / ×0.93 | ×1.17 / ×0.83 | ×1.16 / ×0.80 | ×1.15 / ×0.78 | ×1.14 / ×0.76 |

Mean brightness at the final step: teacher 0.42, iso 0.36, DCT 0.25, masked DCT 0.37.
* Global diversity is decided in the first four steps (the teacher's brightness spread is complete by
  sigma ≈ 5, boundary 4) and never recovered afterwards by any student.
* The masked DCT student under-produces it from the first step on (×0.90 → ×0.71 over j0–j3); the students
  that keep drawing low-responsibility components over-produce brightness spread (×1.14–2.47), partly as dark
  drift. So the remaining FID gap is set at j0–j3, where the per-step raw-space likelihood is blind: at j0 the
  image content is ~10⁻⁶ of the state's variance (sigma² ≈ 1.5 × 10⁴ vs a brightness variance ~10⁻²), so matching
  the teacher kernel's band variances to 1 % says nothing about the content diversity it carries. The local
  metric that looks at denoised content (DINOv2 on Tweedie-denoised states) did flag j0–j1 (0.12 / 0.20 vs
  0.07 / 0.03 for the isotropic student).

---

# Addendum B result (2026-11-02): content-space objective at j0–j3 (preregistered, d75ecda)

Two fine-tunes of the DCT endpoint student (2,000 steps, learned weights, identical data and draws): `lw` (raw
likelihood only) and `lw_den` (+ content likelihood of the teacher-denoised endpoints at j0–j3, radial bands
0–11). `fid_n1024_den.json`, `pilot/diag_chain_diversity_den.json`.

**Primary (preregistered): FID(lw_den) − FID(lw) = −10.8 [−15.4, −8.4] → the content term helps, conclusive.**

| 1,024 images | FID | P | R | mean brightness ± SD over images | Laplacian RMS | near-black |
|---|---|---|---|---|---|---|
| teacher | 22.6 | 0.769 | 0.464 | 0.418 ± 0.120 | 0.089 | 1 |
| ancestral, 20 steps | 69.1 | 0.743 | 0.018 | 0.410 ± 0.104 | 0.023 | 1 |
| exp5 isotropic endpoint student | 74.3 | 0.660 | 0.017 | 0.362 ± 0.126 | 0.076 | 49 |
| **DCT + learned weights + content term (`lw_den`)** | **83.3** | 0.812 | 0.009 | **0.403 ± 0.136** | 0.054 | **11** |
| DCT endpoint student (fixed weights) | 88.8 | 0.771 | 0.033 | 0.263 ± 0.142 | 0.051 | 170 |
| DCT + learned weights only (`lw`) | 94.0 | 0.733 | 0.038 | 0.275 ± 0.152 | 0.045 | 156 |

Paired: lw_den − original DCT [−8.3, −3.9]; lw − original DCT [+3.1, +8.7]; lw_den − isotropic [+8.1, +12.0];
lw_den − ancestral-20 [+12.6, +17.2].

Chain diversity (brightness SD / low-frequency dispersion vs the teacher's, boundary 1 → final):
lw_den ×1.34 → ×1.03 / ×0.94 → ×0.75, mean brightness 0.39–0.41 (teacher 0.42); lw ×3.12 → ×1.56 / ×1.84 → ×1.00,
mean 0.27–0.29; isotropic ×1.69 → ×1.14 / ×1.17 → ×0.76, mean 0.36.

**Reading.**
* The content term does what it was meant to: the dark collapse is gone (11 near-black vs 156–170), mean
  brightness and its spread over images match the teacher's (0.403 ± 0.136 vs 0.418 ± 0.120; chain ratio ×1.03),
  and FID improves by 11 over the same fine-tune without it.
* Learned weights alone (2,000 steps) do NOT fix the collapse: the weight entropy only falls from 2.08 to 1.84
  (1.66 with the content term), dead components keep being drawn, and FID gets worse (94.0). The raw likelihood
  gives the weights of dead components almost no gradient; the content term does.
* lw_den is still 9–10 FID behind exp5's isotropic endpoint student. What remains: little fine detail
  (Laplacian 0.054 vs 0.076 isotropic, 0.089 teacher) and low recall (0.009); low-frequency structure dispersion
  is ×0.75 of the teacher's for both students. Fine detail is made at the late steps (j6–j9), where the local
  evaluation already showed the DCT student better in likelihood but worse on DINOv2 (0.13–0.32 vs 0.08–0.18) and
  detail ratio than the isotropic student.

---

# Post-hoc C (2026-11-03): hybrid samplers lw_den × isotropic — reading fixed before generation

POST-HOC, user-approved diagnostic of the remaining gap G = FID(lw_den) − FID(isotropic) = 83.3 − 74.3 = 8.9.
`gmmd/exp6/diag_hybrid.py`: the standalone loop with exp5's isotropic endpoint student at the intervals where
mask[j] = 1 and lw_den elsewhere; same x_T, components and noise streams as both students (mask 0000000000 /
1111111111 reproduce their images bit-for-bit, checked on 64 images: max |Δ| = 0). 1,024 images each, FID with
exp5's protocol, paired bootstrap (tag `n1024_hybrid`).

Final-image spectrum before the run (512 images, power / teacher; band groups 0–2 global, 3–11 structure,
12–23 mid detail, 24–47 fine detail): isotropic ×0.43 / 0.18 / 0.34 / **1.13**; lw_den ×0.54 / 0.25 / 0.28 /
**0.44**; original DCT ×0.36 / 0.22 / 0.25 / 0.38; ancestral-20 ×0.55 / 0.23 / 0.11 / 0.03. Working hypothesis:
the late DCT transitions match the teacher's band variances at the teacher's states (~1.0), but the chain's own
states are smoother, so the final images lack fine detail; the isotropic student's over-dispersed late noise
(j9 high bands ×1.70) compensates.

| hybrid | mask (j0…j9; 1 = isotropic) | question |
|---|---|---|
| late-iso | 0000001111 | does the isotropic late block (j6–j9) close the gap? |
| early-iso | 1111110000 | does the isotropic early block (j0–j5) close it? |
| content-iso | 1111000000 | the intervals of the content term (j0–j3) only |
| last-iso | 0000000001 | the final draw only |

Readings (fixed now):
* **Late steps carry the gap** if FID(late-iso) ≤ 74.3 + G/3 = 77.3 and FID(early-iso) ≥ 83.3 − G/3 = 80.3;
  **early steps carry it** if the reverse; otherwise (both between) the gap is split between the blocks.
* last-iso recovering ≥ G/2 (FID ≤ 78.8) → the final draw's noise alone is the main detail source.
* A hybrid worse than both students (lw_den's paired CI excludes it) → swapping networks mid-chain itself hurts
  (each network sees states from the other's chain); the blocks are then not read as additive.
* Spectrum (`pilot/diag_hybrid_spectrum.json`): whether the fine-detail power ratio follows the late block.

## Post-hoc C result (2026-11-03): the gap is in the late block; lw_den early + isotropic late beats both

`fid_n1024_hybrid.json`, `pilot/diag_hybrid_spectrum.json` (1,024 images; same seeds as every exp5/exp6 FID).

| sampler (j0–j5 / j6–j9) | mask | FID | P | R | near-black | mean brightness | Laplacian | fine-detail power / teacher |
|---|---|---|---|---|---|---|---|---|
| isotropic / isotropic (exp5 student) | 1111111111 | 74.3 | 0.660 | 0.017 | 49 | 0.362 | 0.076 | ×1.14 |
| lw_den / lw_den | 0000000000 | 83.3 | 0.812 | 0.009 | 11 | 0.403 | 0.054 | ×0.44 |
| **lw_den / isotropic** (late-iso) | 0000001111 | **65.8** | 0.720 | 0.036 | 11 | 0.402 | 0.072 | ×1.00 |
| isotropic / lw_den (early-iso) | 1111110000 | 82.9 | 0.840 | 0.012 | 47 | 0.363 | 0.057 | ×0.51 |
| isotropic j0–3, lw_den j4–9 (content-iso) | 1111000000 | 85.1 | 0.864 | 0.003 | 42 | 0.366 | 0.055 | ×0.46 |
| lw_den, isotropic at j9 only (last-iso) | 0000000001 | 80.8 | 0.784 | 0.010 | 11 | 0.403 | 0.061 | ×0.65 |

Paired 95% CIs: isotropic − late-iso [+5.3, +9.2]; lw_den − late-iso [+16.4, +18.2]; lw_den − early-iso
[−0.5, +3.3]; lw_den − content-iso [−3.2, +0.5]; lw_den − last-iso [+2.3, +2.7]. (Ancestral-20: 69.1 in
`fid_n1024_den.json`, same images/seeds; no paired CI against late-iso was computed.)

**Readings (rules fixed above).**
* **Late steps carry the gap** (late-iso 65.8 ≤ 77.3 and early-iso 82.9 ≥ 80.3). As a 2 × 2 factorial: replacing
  lw_den's late block by the isotropic one gains 17.5 FID after lw_den's early block and 8.6 after the isotropic
  early block; replacing the early block changes nothing after lw_den's late block (−0.4) but lw_den's early
  block is 8.5 FID better than the isotropic one before the isotropic late block.
* The two blocks control different things: near-black collapses and mean brightness follow the EARLY block
  (11 / 0.40 with lw_den early, 42–49 / 0.36 with isotropic early); fine-detail power and the Laplacian follow
  the LATE block (×1.00 / 0.072 with isotropic late, ×0.44–0.51 / 0.054–0.057 with lw_den late).
* The final draw alone is not the main detail source: last-iso recovers 2.5 of G = 8.9 (< G/2) and lifts
  fine-detail power only to ×0.65; j6–j8 matter.
* Swapping networks mid-chain does not hurt by itself: no hybrid is worse than both students (content-iso vs
  lw_den CI includes 0).
* So the DCT student's remaining deficit is that its late transitions under-produce fine detail in the final
  images (×0.44 power), although their band variances match the teacher's at the teacher's states (local
  evaluation, ~1.0). Not separated yet: (a) the late chain states are already smoother than the teacher's,
  or (b) the late component MEANS are over-smoothed at fine scales, which band-matched noise does not
  compensate while the isotropic student's extra high-frequency noise does (its late band variances ×1.03–1.08
  at j6–j8, ×1.70 at j9).
* late-iso (65.8) is the best 10-evaluation sampler so far, but it was selected among four hybrids on the same
  1,024-image evaluation set, uses two networks, and is a diagnostic, not a preregistered method.
