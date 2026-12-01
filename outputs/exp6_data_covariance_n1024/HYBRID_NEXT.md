# How to use teacher steps after the latent-GMM checks

The clean latent GMM is an unconditional image-distribution model. It does
not supply p(x_s | x_t), so it cannot be inserted directly into an arbitrary
noisy-state transition. The present autoencoders were also evaluated on clean
images, not at every diffusion noise level.

The unconditional GMM already fits once and samples repeatedly. A neural
student is not needed to amortize its CPU draws. Exp5's student serves a
different role: predicting conditional parameters for many different noisy
states. Increasing this clean-image bank does not itself retrain that student.

Two different follow-ups should be kept distinct:

1. **Proposal plus teacher refinement.** Draw a code from a frozen GMM,
   decode it, add the teacher's known forward noise at a chosen time and
   run the teacher's reverse suffix. This is a valid, cheap-to-implement
   hybrid diagnostic. Compare several small correction budgets against the
   same uncorrected GMM draws, with independent seeds and identical reference
   counts. Record added teacher evaluations, latency and whether training-like
   examples persist. Improvement is evidence that teacher correction helps;
   it does not establish that the resulting distribution equals the teacher.

2. **Conditional interval replacement.** Learn/fit valid latent transition
   distributions and retain the teacher on sensitive intervals. Exp5's
   j3–j5 target swaps motivate testing mid-noise teacher intervals. They do
   not prove these are optimal for a latent model. A continuous noisy-state
   representation and consistent reference transitions must be validated first.
   The earlier trained Exp5 student checkpoint would also need to be available
   before reproducing its exact hybrid sampler; code and figures alone are
   insufficient.

The first bounded experiment should choose the best **validation-selected**
full-data GMM, freeze it, and compare its uncorrected samples with small
teacher-correction budgets. First use validation images/reference features;
reserve test for a final fixed choice. Include a same-cost ancestral control.
Do not launch another large student training run to amortize a generator
whose samples are still corrupted or training-like.
