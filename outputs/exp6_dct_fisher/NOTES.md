# exp6 notes (chronological; decisions are in preregistration.md, results in pilot_report.md)

## 2026-10-27 Stage 0
* Tests 15/15 (fp64); oracle audit, TF32 check, timing, student step, dev screen: see STATUS.md / calibration/.
* Single-band `index_add_` serialises on the GPU (iso Fisher 1.84 s vs 1.46 s per iteration) -> `IdentityBasis.band_sum`
  is a plain sum (identical result).
* D (ML on 32 endpoints): K = 1 pays the mean-estimation cost ~ 1/2 x 1/32 = 0.0156 nats/dim in held-out NLL
  (iso K = 1 at j0: 6.1858 vs IBW 6.1708); K = 8 MAP-EM is degenerate (hard 0/1 responsibilities, 3-4 EM
  iterations, several components holding ONE endpoint each) and scores worse than K = 1.

## 2026-10-27 Stage 1, interim (val; A, D and C h = 0.5 evaluated; C h = 0.25 and B running) -- DESCRIPTIVE
* A's curve: 25 iterations is IBW's best snapshot in held-out NLL at every block; longer runs are worse at
  j6-j8 (+3.4 ... +8.1e-3) and DINOv2 (+0.13 ... +0.17); 10 iterations (fresh seeds) is far worse (+115e-3).
* C (dct_h0p5) @ 25 vs A @ 25: NLL j0-j2 +0.006e-3 (n.s.), j3-j5 -0.28e-3 (12/12 negative), j6-j8 -9.4e-3
  (11/12); DINOv2 excess j0-j8 +0.038 [+0.024, +0.051] (worse; concentrated at j7-j9), overshoot +0.004.
  More iterations shrink C's late NLL advantage (-3.8, -2.6, -2.4e-3 at 50/100/200, CIs crossing 0).
* Where C differs (band variance / teacher's, mean over 4 trajectories): low-frequency bands j5-j9 C 0.69 /
  0.60 / 0.70 / 0.95 / 0.93 vs A 0.60 / 0.46 / 0.37 / 0.38 / 0.33 (the DCT family puts variance where the
  teacher's is); high-frequency bands j7-j9 C 0.88 / 0.85 / 0.28 vs A 0.92 / 1.12 / 0.84; pixel dispersion j6-j9
  C 0.83-0.97 vs A 0.63-0.77; squared mean bias j8 halves (0.044 vs 0.085 tau); Laplacian ratio j7-j9 C 0.50 /
  0.72 / 0.86 vs A 0.65 / 1.15 / 1.01.
* j9 surrogate: every fit run past ~10 iterations scores far worse than A @ 25 (C@25 +1.52, A@50 +1.64,
  A@300 +3.40 nats/dim). Fitted variances at j9: A@25 1.92 v_anc (isotropic, a transient decaying from the
  init 8.1 v_anc; 1.32 at 50 it, 1.23 at 300), C@25 1.46 v_anc in the high-frequency bands (5.9 low, 3.5 mid).
  After the teacher's noise removal the larger transient variance leaves high-frequency spread nearer the
  teacher's final images (0.84 vs 0.28 of it). Reading: the teacher's discrete terminal interval ends with
  more high-frequency variance than the converged continuous-time Bayes fit implies (target mismatch at j9),
  and IBW's early-stopped transient masks it. C converges faster (Fisher preconditioning) and exposes it.
* D K = 1 DCT (raw) vs A: early +15.3, mid +13.2, late -11.0e-3 nats/dim; DINOv2 j0-j8 -0.18 (much better).
  Post-hoc, removing the analytic mean-estimation cost 0.0156: early -0.3, mid -2.4, late -26.6e-3 -- better than
  C at every block (same family, forward KL on teacher samples).

## 2026-10-27 Stage 1, final (val + confirmation test 4-7) -> pilot_report.md
* Selection: dct_h0p25 @ 25 (best AND selected). Gate L literal FAIL (L3 overshoot vs A +0.22), everything else
  passes on both sets; G1 passes on both. Confirmation replicates validation almost exactly (late -15.5 vs -14.4).
* Overshoot rule mis-specified (see report); D K=1 (a direct fit to teacher samples) would also "fail" it (+0.26).
* B (iso joint-Fisher) at 25 it = converged IBW on every metric (geometry only changes the speed).
* C replicate (frozen_r1 streams): indistinguishable from C (late -0.05 [-0.15, +0.06]).
* j9 surrogate for the selected C: -49 / -60 (n.s. / just significant) -- the transient keeps high-frequency
  variance like A@25 does; converged fits lose 1.5-3.5 nats/dim there.

## 2026-11-02 addendum A result (teacher-endpoint DCT student) -> student_report.md
* FID 88.8 vs exp5 iso endpoint student 74.3 (paired +14.4 [+13.6, +18.5]); near-black 170 vs 49; mean intensity
  0.263 vs 0.362; precision 0.771 vs 0.660; recall 0.033 vs 0.017. Best val NLL step 2,000, then overfits.
* Local (test 4-7): better j3-j9, worse j0-j2 (bias j0 0.0027 vs 0.0006 tau; contrast j0/j1 0.84/0.80 vs 0.89/0.92;
  DINOv2 j1 0.20 vs 0.03). The local likelihood gain did not survive composition.
