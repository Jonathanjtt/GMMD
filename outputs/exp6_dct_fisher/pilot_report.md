# exp6 Stage-1 pilot: DCT band-diagonal joint-Fisher VI vs IBW (local conditional fits)

Preregistration: `preregistration.md` (committed 0869a18 before any candidate outcome). Selection: val
trajectories 0–3 (40 conditions). Confirmation: test trajectories 4–7 (40 conditions; independent of the DCT
screen, exposed to exp5 diagnostics). Development: test 0–3. Contrasts are paired per condition, averaged
within each trajectory, cluster-bootstrapped over the 4 trajectories (95 % CI; crude with 4 clusters);
NLL in 10⁻³ nats/dim. Raw numbers: `pilot/report_{val,test}.json`, `pilot/gates.json`, `pilot/posthoc_*.json`.

## Bottom line

* **Preregistered Gate L: FAILED (literal reading).** The selected C passes L1 (primary) and L2
  (non-inferiority) on validation AND on confirmation, and the DINOv2 part of L3, but fails L3's overshoot
  rule (+0.22 vs a +0.005 tolerance). G1 (j3–j5 improvement) passes on both sets.
* **The failing rule was mis-specified**, and the pilot shows why: it measures the fraction of Tweedie-denoised
  values outside [0, 1] *relative to A*, but the teacher's own denoised states overshoot 0.70 / 0.62 / 0.37 /
  0.17 at j0–j3 while A overshoots only 0.10 / 0.06 / 0.03 / 0.01 because it collapses toward smooth means
  (contrast ratio 0.54 at j0). Measured against the teacher instead (post-hoc), C is closer than A in every
  block (j0–j8: −0.149 [−0.159, −0.138] on confirmation, 32/36), and even D — a direct maximum-likelihood fit to
  teacher samples — would "fail" the literal rule (+0.26). I have NOT changed the rule after the fact; whether
  to amend it is a decision for you (below).
* **What the pilot establishes locally:** (1) the DCT family improves the fitted conditionals; (2) the Fisher
  geometry alone does not; (3) the selected C is an early-stopped transient, like exp5's IBW setting, and its
  advantage partly comes from that; (4) a same-family fit to teacher samples (D, K = 1) beats the selected C at
  every block once its 32-sample estimation cost is removed — the reverse-KL / Bayes-target route is the
  limiting factor, not the covariance family.
* **Per the preregistration the expensive branch (full DCT-Fisher target cache + students) is stopped.**
  Amortisation error and accumulation over ten transitions were therefore not measured.

## 1. Selection (preregistered rule, val)
Lowest j0–j8 mean held-out NLL among C's 2 steps × 5 snapshots, then the smallest budget not significantly
worse: **C = DCT joint-Fisher, h = 0.25, 25 iterations (800 oracle calls per fit = A's budget)** — both "best"
and "selected". h = 0.5 at 25 iterations is second (late −9.4 vs −14.4).

## 2. Gate quantities: selected C − A (IBW @ 25 iterations)

| quantity | rule | validation | confirmation (test 4–7) |
|---|---|---|---|
| L1 primary: NLL j6–j8 | ≤ −2.0 and CI < 0 | **−14.41** [−16.23, −13.24], 12/12 | **−15.53** [−16.56, −14.50], 12/12 |
| L2 NLL j0–j2 | CI upper ≤ +0.1 | −0.21 [−0.30, −0.12] | −0.23 [−0.30, −0.17] |
| L2 NLL j3–j5 (= G1 if CI < 0) | CI upper ≤ +0.1 | −1.95 [−2.31, −1.65], 12/12 | −2.04 [−2.27, −1.79], 12/12 |
| L3 DINOv2 stage-A excess j0–j8 | CI upper ≤ +0.02 | −0.146 [−0.198, −0.094] | −0.156 [−0.187, −0.131] |
| L3 overshoot j0–j8 (vs A) | mean ≤ +0.005 | **+0.222** [+0.211, +0.239] ✗ | **+0.224** [+0.217, +0.233] ✗ |
| L3 finiteness / stopping | all | 40/40 fits, all draws finite | 40/40, all finite |
| secondary: j9 surrogate NLL | — | −49 [−121, +22] | −60 [−117, −3] |
| post-hoc: overshoot distance to the TEACHER, j0–j8 | — | −0.149 [−0.157, −0.133] | −0.149 [−0.159, −0.138] |

Initialisation sensitivity (val; exp5's `frozen_r1` streams): C replicate − C: late −0.05 [−0.15, +0.06],
DINOv2 +0.001 — negligible; C replicate − A replicate reproduces C − A (late −14.3).

## 3. Attribution (val, equal budget: 25 iterations = 800 oracle calls)

| contrast | what changes | j0–j2 | j3–j5 | j6–j8 | DINOv2 j0–j8 | j9 surrogate |
|---|---|---|---|---|---|---|
| B − A | geometry (iso: Fisher vs IBW) | +0.01 (n.s.) | +0.01 (n.s.) | +0.8 [−3.7, +5.3] | +0.098 [+0.065, +0.138] | +1,600 |
| C(h 0.5) − B | family under Fisher | −0.002 | −0.29 [−0.38, −0.22] | **−10.2** [−12.3, −8.5] | −0.060 [−0.113, −0.021] | — |
| C(h 0.25) − C(h 0.5) | step size at fixed budget (transient) | −0.22 | −1.67 | −5.0 | −0.18 | −1,570 |
| A@300 − A@25 | IBW run to convergence | +0.02 | +0.24 | +8.1 | +0.17 | +3,400 |
| C(h 0.25)@50 − @25 | C run further | +0.21 | +1.62 | +4.7 | +0.18 | +1,670 |

* **Family helps.** At equal geometry, step and budget the DCT family lowers held-out NLL at j3–j8 and DINOv2
  excess; it puts variance where the teacher's is: the variance of the lowest radial bands (0–2) at j6–j8 is
  0.37–0.46 of the teacher's for A and 0.75–1.12 for the selected C (`figures/fig_pilot_bands_*`), and
  late-interval pixel dispersion rises from 0.70–0.77 to 0.91–1.09 of the teacher's.
* **Geometry alone does not.** Isotropic joint-Fisher reaches the reverse-KL fixed point sooner than IBW and
  is then exactly as good/bad as converged IBW (B@25 ≈ A@50–300 on every metric).
* **The selected point is a transient.** Every converged fit (IBW ≥ 50 it, iso-Fisher ≥ 25, DCT-Fisher h 0.5
  ≥ 25 or h 0.25 ≥ 50) loses DINOv2 (+0.04 … +0.17 vs A@25) and the j9 surrogate (+1.5 … +3.5 nats/dim). At
  25 iterations h = 0.25 has not finished shrinking its variance from the wide initialisation (total variance
  1.03 of the teacher's at j0 vs 0.98 converged; the teacher's 200-step kernel is ~2 % wider than the
  continuous-time conditional's v_anc there). Its advantage over A is real on both sets, but it is a
  property of an early-stopped transient, not of the reverse-KL optimum of the family — the same situation as
  IBW's own 25-iteration setting in exp5 (`figures/fig_pilot_budget_val`).
* **Target mismatch at j9.** Converged score-based fits put ~1.2–1.5 v_anc in the high-frequency bands at the
  sigma_min state; after the teacher's noise removal that leaves 0.28 of the teacher's final-image
  high-frequency variance (A@25's unconverged 1.92 v_anc leaves 0.84). The teacher's discrete terminal
  interval ends with more high-frequency spread than the continuous-time Bayes target implies; early
  stopping masks it.

## 4. Candidate D (teacher-sample maximum likelihood, same family, fixed weights)
* K = 8 at 32 endpoints is degenerate as anticipated: hard 0/1 responsibilities, 3–4 EM iterations, several
  components holding a single endpoint; held-out NLL +31 (j0–j5) vs A. Reported, not used as a reference.
* K = 1 (diagnostic) pays the analytic mean-estimation cost ½/32 = 15.6 per dimension (raw: early +15.3, mid
  +12.9…+13.2, late −11.0 / −13.9 vs A) and still has the lowest DINOv2 excess of all candidates (−0.18 / −0.20
  vs A). **Post-hoc**, with that cost removed: K = 1 DCT − selected C = early −0.13…−0.15, mid −0.51…−0.68,
  late **−12.2 / −13.9** (12/12 on both sets); even K = 1 isotropic beats the selected C at j6–j8 (−6.4 / −8.6).
  At these intervals, fitting the teacher's own samples in the same family is far better than any reverse-KL
  fit of the Bayes target tried here.

## 5. Costs (H200, GPU 0; one other user's light job resident)
| item | oracle / teacher evaluations | GPU time |
|---|---|---|
| A, B, C fit (25 it, K = 8, M = 4) | 800 TF32 score calls per condition | 9.1 s exclusive (1.46 s per 4-anchor iteration); 16.5 s with a concurrent evaluation worker |
| C fit to 200 it (curve) | 6,400 | ~73 s exclusive |
| D fit | 32 fp32 teacher rollouts × 200 steps = 6,400 fp32 NFE of data + < 1 s EM | ~240 s of teacher data per condition |
| evaluation per (condition, candidate) | 32 fp32 Tweedie + DINOv2; MMD on CPU | 5.8 s mean |
| whole pilot (val + confirmation + replicate) | ~0.84 M score calls + ~1,360 evaluations | 08:39 → 11:55 UTC (3.3 h wall, one GPU) |

## 6. Deviations and limitations
* Primary endpoint j6–j8 instead of j6–j9 (no density at j9 for score-based fits; preregistered).
* 4 trajectories per set: cluster-bootstrap CIs are crude; the sign counts (12/12 on the primary block on both
  sets) carry the evidence as much as the intervals.
* A's 25-iteration setting was selected on these val pairs in exp5 (favours A); confirmation trajectories were
  exposed to exp5 diagnostics; no untouched reference data exist (independent confirmation ≈ 10.7 GPU-h of new
  fp32 teacher trajectories and references; not run, per PROMPT.md).
* No DCT-Wasserstein solver: the Fisher geometry effect is isolated only for isotropic covariances.
* Nonconservative neural score: no reverse-KL values are reported; the updates need not descend a global KL.
* Local metrics only. Whether the local gains survive amortisation and ten-step composition was NOT measured.

## 7. Decision needed
1. **Stop here** (the literal preregistered outcome), or
2. **Amend L3** — replace "overshoot vs A" by "overshoot distance to the teacher" (documented as a post-hoc
   amendment, not a preregistered result) — and run Stage 2: DCT-Fisher target cache at the selected setting
   (800 fits × 800 calls ≈ 2.1 GPU-h) + DCT-Fisher student (≈ 1.7 h) + the same-architecture DCT
   teacher-endpoint student (≈ 1.7 h) + evaluation / 1,024-image FID (≈ 1 h): ≈ 7 GPU-h on one H200, or
3. **Run only the teacher-endpoint DCT student** (≈ 2.5 GPU-h), which section 4 suggests is the more
   informative continuation: it tests whether the family's local gain survives amortisation without the
   reverse-KL target.

## 8. Reproduction
```
export CUDA_VISIBLE_DEVICES=0
python -m pytest tests/test_exp6.py                     # Stage-0 math (CPU, fp64)
python -m gmmd.exp6.calibrate                           # oracle audit, TF32 check, timing, student step
python -m gmmd.exp6.screen                              # development screen (test 0-3)
bash run/exp6_pilot.sh                                  # val fits (B, C x2) + evaluations (A, B, C, D) + report
SEL_V=dct_h0p25 SEL_IT=25 bash run/exp6_confirm.sh      # confirmation (test 4-7) + replicate + gates
python -m gmmd.exp6.run posthoc --split val; python -m gmmd.exp6.run posthoc --split test
python -m gmmd.exp6.figures --split val --selected fisher:dct_h0p25@25   # and --split test
```
