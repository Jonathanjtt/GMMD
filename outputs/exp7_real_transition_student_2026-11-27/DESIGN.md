# What this bounded comparison tests

At a fixed actual teacher state x_t, the student predicts a Gaussian mixture for
the state x_s reached after a complete reverse interval. The conditioning includes
the noise-normalized x_t, its UNCLIPPED one-call teacher clean estimate, both
times and both noise scales. The teacher remains frozen. Clean VQ reconstruction
accuracy is not an assumption of this experiment; the VQ is unused.

Let b=x_t+(sigma_t²-sigma_s²)score(x_t,t) be the common one-call baseline and
c=max(0.2 sigma_t,sigma_s sqrt(1-sigma_s²/sigma_t²),0.01). The NN models

    (x_s-b)/c ~ sum_k pi_k N(mu_k, diag(v_k)+U_k U_k^T).

All196608 native state coordinates remain; U has rank4 and v is strictly positive.
There is ONE component choice for the entire state, not one per pixel. Neither
the rank term nor convolutional sharing projects images into a PCA subspace.
The actual state distribution therefore remains an explicit global GMM.

The targets are independent native teacher continuations of the same stored
state. Branch0 advances the anchor chain. The repair window1640..1656 changes
the next starting time to1656. The last target is the official sampler final
mean, exactly as in the native full-teacher reference. No true endpoint enters
candidate selection during inference.

## Likelihood and weights

Component log determinants and quadratic forms use exact diagonal-plus-low-rank
identities with float64 rank4 Cholesky solves. No dense196608² covariance is built.
Tests compare likelihood AND gradients against independent dense Gaussian
calculations in a smaller space, and compare sampled full covariance with the
analytic mixture covariance.

Training uses negative mixture log likelihood divided by native dimension.
For the logit head alone, a detached-responsibility cross entropy preconditions
the otherwise1/D-sized weight gradient. Logit features are detached from the
shared backbone:its representation is learned through Gaussian mean/covariance
likelihood, while the logit head learns weights on those features. This is an
explicit optimization choice, not a claim of unrestricted end-to-end maximum
likelihood. There is no entropy penalty, fixed balanced assignment, or forced
separation of components. Report collapse if it occurs.

K1/K4 share the backbone, initial backbone weights, data order, augmentations,
optimizer,4000-step budget and validation checkpoint rule. Their small output
head parameter difference is reported rather than hidden. Two train continuations
per anchor constrain data collection cost; they cannot by themselves precisely
resolve four local modes.8 validation and16 test roots also limit conclusions.

## Decisions and costs

Check actual held-out likelihood and conditional feature energy/variance, then
all16 complete three-interval chains. Paired PSNR/SSIM reward means; they are
not sufficient evidence about stochastic transition fitting. Report DINO,
global distribution estimates, diversity, component occupancy and actual images.

Four candidates are drawn. Rank variants choose a teacher-consistency proxy;
first variants compute the same scores but retain candidate0. The proxy is
explicitly unvalidated. Its contribution is isolated rather than called best.

For each complete hybrid:1000 prefix calls,3 conditioning calls,20 candidate
score calls and16 repair calls =1039. Teacher39 uses the same exact prefix and
39 ancestral suffix calls. Teacher1000 is the native1000-call continuation,
costing2000 including prefix. Full cost counts shared prefix separately for
each logical generation. Timed suffix execution excludes the cached prefix and
must not be presented as complete generation speed.

Offline collection totals310088 teacher examples if uninterrupted, including
held-out reference data. Conditional diagnostic denoising and actual hybrid/
matched-teacher suffixes add4272 examples. Exported models retain all source
and checkpoint digests. Passing a pilot mean quality margin alone does not
establish a validated acceleration result.

This study distinguishes failure of the old endpoint/VQ connection from failure
of this actual-transition neural GMM. Even a negative result cannot establish
that every Gaussian-mixture architecture, data budget or noise regime fails.
