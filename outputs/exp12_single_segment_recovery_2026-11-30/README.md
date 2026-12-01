CURRENT OUTPUT: revision2/. This parent submission was superseded before computation; see submission.json reason. All6 original jobs had elapsed0.

# Exp12 — controlled single-segment training recovery

Goal: improve the actual teacher-conditioned800→1184 RGB transition, followed by16 native teacher updates to1200 and the fixed800-update final teacher suffix. Existing Exp11 checkpoints genuinely condition on their input but generate poor images; scale-dependent conditional covariance is wrong even on training roots. Reasonable same-budget teacher sampling is much cleaner. This is a training investigation, not another inference sweep or a four-jump launch.

## Why this change

Native exact NLL/D gives196608-coordinate noise a large contribution. Correct native marginal variance did not imply correct spatial covariance: selected K1/K4 validation16×16 pooled variance ratios were0.350/0.675; K4 global-channel variance ratio9.587. The alternative objective adds exact projected log likelihood at fixed averaging scales4/16/64/256 to the full native likelihood. It directly trains the coherent GMM's marginal means/covariances/weights at the scales found to be miscalibrated.

This is explicitly a **composite objective**, not ordinary full-density maximum likelihood. Overlapping projections are not treated as independent observations of a new generative model. Every native coordinate, the original network, diagonal+rank4 covariance, global component choice and inference sampler are retained. It differs from historical Exp9's stochastic pooled-energy objective and its older detached/preconditioned RGB student. No VQ, PCA, candidate ranking or teacher-conditioning call is added.

## Distinct stages

1. **Data:** no new collection. Reuse frozen Exp11 train256/val64 roots,8 actual teacher transition endpoints each; data checked against original collection hashes. Original protocols/checkpoints/sources/failures remain untouched.
2. **Empirical optimization diagnostic:** K1 on the first4 TRAIN roots, all original8 targets/root; paired original-NLL and composite-objective continuations from identical frozen K1 weights,2000 updates each. Shared root/branch sequences. This is not independent-branch validation or proof of teacher-density recovery. Gate: composite best checkpoint must at least halve BOTH empirical pooled-mean MSE16 and64. Failure blocks the large paired fits and requires inspecting real-image conditioning/optimization.
3. **Train:** conditional on the gate, K1/K4 ×native/composite objectives,6000 updates each, same per-K initialization, restarted AdamW, architecture/data/sampler/lr/batch/step budget. Only the training objective changes. GPU caches reduce repeated host-device transfers. Every1000 steps evaluate complete256-root train and64-root validation, all8 endpoints each, with native/projected log likelihood, noise-corrected mean errors, conditional pooled variance ratios and component weights. Both arms select the minimum full validation composite score, with the initial checkpoint eligible; native likelihood also remains visible. This is a controlled change in selection rule from Exp11, shared by both arms.
4. **Validation generation:** only candidates meeting the preregistered score/native-NLL/mean-or-calibration efficiency gate proceed. This gate is not a success criterion. Evaluate conditional DINO energy and spread with8 draws/root at1184 and after16 native updates; compare before/after frozen initial GMMs under common noise. Generate one final image/root for16 already-exposed validation roots with the identical final suffix and random streams used in the budget control. Reuse its native-reference and reasonable same-budget teacher images/features. Inspect ALL candidate image grids, conditional spread, MMD and time before conclusions. Cached baseline times are from a different job; do not claim cross-job latency advantage.
5. **Test:** none read, generated or used for selection. Earlier Exp11 test roots are exposed; a later final model claim needs a fresh locked test. No four-jump training is in this chain.

## Interpretation boundaries

- Fixed-condition fit success demonstrates empirical optimization, not data sufficiency, generalization or Gaussianity.
- If fixed conditions fit but unseen roots do not, assess data/generalization and amortization with a subsequent single-factor control. Do not simultaneously change data, backbone and covariance and assign a cause.
- If this objective improves its score without improving conditional calibration and final images, record failure. Do not relabel it as a trained accelerator.
- A failed rank4 pilot is not proof that the multi-GMM approach is impossible. Passing synthetic16×16 tests does not guarantee native-image learning.

`protocol.json` freezes all settings and source hashes; `sources/` holds snapshots. Accepted jobs are immediately persisted in `submission.json`. Interrupted fits resume optimizer/RNG/checkpoint state at the last recorded boundary. Stage execution manifests record errors. New numerical test compares exact projected covariance, mixture density and all parameter gradients against a dense Gaussian reference; together with the six original tests,7 checks pass.

Read-only status:

```bash
.venv/bin/python run/exp12_status.py
```

Keep accepted background jobs running. Do not overwrite this protocol/source or reuse this output directory for a changed experiment.
