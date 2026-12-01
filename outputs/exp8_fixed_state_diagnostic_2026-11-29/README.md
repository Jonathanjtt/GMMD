# Exp8: fixed-condition direct fits and full-coordinate covariance controls

Authorized by the user's request to continue toward a useful new method or a
specific evidence-backed failure explanation. This is a bounded diagnostic;
it does not replace the final multi-interval objective or prove impossibility
for every GMM. See immutable protocol.json/source.py and current submission.json.

Four existing root conditions940001/940005/940009/940013, each at three actual
teacher times. No new prefixes.64 continuations per fixed condition:32 train,
16 validation,16 independent fresh test. Existing4 endpoints reused in train.
236160 new native teacher transition examples in total, with frozen weights.

Six direct fits:K1/K4 × pixel diagonal / pixel diagonal+rank4 / full Haar diagonal.
The full orthonormal Haar basis retains all196608 coordinates. K1 has the SAME
empirical mean in every covariance control, isolating covariance effects.
No PCA, flow, VQ encoding or modifications to the old neural checkpoints.

Direct fits use exact float64 EM and select iterations by validation NLL.
Family selection then uses validation conditional feature energy, locked before
fresh test samples are evaluated. All fixed variants are reported on test.
Teacher train32 vs independent held16 is a conditional sampling reference;
the old frozen neural K1/K4 models are controls. Report multiscale conditional
variance and mean error alongside likelihood and all12 case/time image grids.

Interpretation: improvement from a direct per-condition fit may reflect more
per-condition data and removing the amortized network; it is not a causal proof
that network architecture alone caused Exp7 failures. An unsuccessful fit is
limited to tested K/covariances/sample budget/optimization, not universal GMM
impossibility. Four roots are descriptive, not a population benchmark.

The next action depends on this evidence. A covariance improvement that survives
held-out checks motivates a matched neural/multi-interval followup. Failure with
the same conditional mean helps identify covariance restrictions. No extra
training sweep or universal-success claim is automatic.

## Additional optimization-budget control, fixed before test evaluation

`outputs/exp8_transition_budget_2026-11-29/` restores both original4k optimizers
and data RNG streams, continuing to20k with unchanged architecture/data/loss.
Its checkpoints are selected on the old8 validation roots only; oracle endpoints
never enter neural training. Both4k and20k checkpoints are evaluated in this
diagnostic. This tests premature stopping separately from changing covariance.

## Validation-informed constrained mixture control

After initial validation NLLs favored the initialization over unrestricted K4 EM
updates, add `haar_shared_detail_k4`:global component differences occur only in
the3072 coarse coefficients; all193536 detail coordinates share one Gaussian
across components. Every coordinate is retained and sampled. This adaptive
control is recorded separately before fresh test evaluation, with its own source
and protocol. The original6-way validation selection remains primary; also
report validation selection including the supplemental control.

An independent known-standard-Gaussian control at native dimensionality measures
finite-sample estimation error for N8/16/32/64. It prevents interpreting a poor
direct fit as a mathematical impossibility result for the GMM family.
