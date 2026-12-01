# Exp7: actual teacher transitions, conditional neural K1/K4 GMM

Authorized by the user's “可以。。继续吧” after the proposed structural redesign.
This is a bounded transition-learning experiment, not another EM/temperature sweep.

The immutable settings and source are in `protocol.json` and `source.py`.
Training/collection implementation: `gmmd/experiments/transition_student.py`.
Four mathematical tests check dense-Gaussian likelihoods and gradients, mixture
sampling moments, logit-gradient preconditioning, and full-coordinate positivity.

- Frozen original NCSN++ VE teacher, native1000-step prefix.
- Three actual reverse intervals:1000→1320,1320→1640,1656→2000.
  Native teacher repair1640→1656 is charged and advances the time.
-64 new training roots,8 validation roots,16 test roots, disjoint prior seeds.
  At each fixed anchor:2 independent train continuations or4 val/test continuations.
  Branch0 continues the anchor chain. No forward-noised endpoint targets.
- No clean-bank regeneration. No PCA, normalizing flow, or changes to teacher/VQ.
  This diagnostic models the full RGB state; the frozen VQ is deliberately unused
  to separate transition fitting from representation loss.
- The NN predicts a global GMM:one component draw for an entire image state,
  spatial means, positive diagonal covariance plus rank4 factors.
- K1/K4 have the same convolutional backbone, training schedule and data. Report
  small output-head parameter differences.4000 steps each, minimum validation
  likelihood checkpoint; test roots never select a checkpoint.
- Four-candidate chains and first-candidate controls; selection uses the registered
  unvalidated teacher consistency proxy. All conditioning/ranking/repair calls
  count:1000 prefix+39 suffix=1039 per image. Matched teacher39 uses the same prefix.
- Full native teacher reference is the actual branch0 continuation in held-out
  data, costing2000 teacher evaluations including the prefix.

Jobs are listed in `submission.json`; those IDs alone do not imply completion.
Collection cost if uninterrupted:310088 teacher-score examples (offline training,
validation and reference data); repeated inference costs are reported separately.

Primary decisions:can the new student fit actual held-out transitions and remain
stable across three intervals; does K4 improve on K1; does either approach the
matched-cost teacher? Paired SSIM alone does not judge stochastic density quality.
Also assess conditional feature energy/spread, likelihood, DINO and full-chain
artifacts.16 test roots are exploratory, not definitive equivalence evidence.

If K4 adds no useful held-out/chain benefit after the corrected targets, stop this
configuration rather than force component balance or launch a parameter sweep.
