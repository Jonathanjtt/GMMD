# Training-design audit: provisional findings

The user challenged whether the earlier experiments were scientifically meaningful or had major implementation bugs. No new large teacher-collection or student-training jobs were submitted. CPU known-density audit25083492 completed.

## Verified implementation scope

All264 original data files were reread:64 train roots/192 fixed conditions/384 targets (2 per condition);8 validation roots/24 conditions/96 targets;16 test roots/48 conditions/192 targets. Target branches differ numerically; no repeated branch seeds across these files; shapes/finiteness/protocol hashes match. Seven likelihood-gradient/sampling/energy/moment tests pass. These checks do not certify an end-to-end training design.

## Methodological problems and untested assumptions

- A conditional MDN shares parameters across inputs; one or two outputs per input do not mathematically invalidate conditional likelihood training. For this task, adequacy of64 independent high-dimensional root paths was never established.192 time conditions are correlated within roots. Neither2 nor32 targets is a principled universal sufficiency threshold.
- The actual student blocks weight-head gradients into shared features via detach and adds a responsibility-CE correction scaling weight-logit gradients by native dimension. The density is exact, but optimization is a documented heuristic, not ordinary unmodified full-network maximum likelihood. Its causal effect has not been controlled.
- Logged train NLL is one final mini-batch, while validation NLL is a full root average. Those two logged numbers alone do not establish underfitting/overfitting. Full matched train/validation evaluation and an actual capacity control remain outstanding.
- Original4k/20k student trials are pilots. They do not establish a GMM capacity limit, and failure cannot presently be assigned uniquely to data count, parameter count, covariance or objective.

## Known-distribution optimization check

Actual MixtureStudent/loss/optimizer, reduced16x16 resolution/width8, fresh independent targets every update,2000 steps. K1 recovers its known Gaussian: NLL/d0.03350 vs oracle0.03292, center RMSE0.000388. K4 NLL/d0.05332 vs oracle0.03405, but its four component centers are not recovered (permutation RMSE0.5695; learned weights~0.0175/0.2399/0.2416/0.5011 rather than true0.25 each). Do NOT mark this as successful recovery based solely on normalized NLL. Rank factors may absorb semantic variation. This highlights an optimization/objective/identifiability diagnostic still needed; it does not prove a software arithmetic error or impossibility at longer training. See known_distribution_optimization.json and archived source.

## Historical pipeline distinction

The report's VQ8-interval plan uses32 coarse teacher prefix calls covering grid0-400, eight184/200-grid-step GMM jumps, and three16-fine-step repair windows. It stopped at the VQ handoff check, before a full GMM chain was fitted. Later VQ3-interval tests use native1400 prefix, jumps1400-1600/1600-1800/1816-2000 and repair1800-1816; they were fitted from768 forward-noised endpoint examples, not measured teacher transition targets. Later RGB student trials use prefix1000, jumps320/320/344, repair1640-1656, and2 reverse-teacher targets per training condition. These data assumptions must not be mixed.

Next work should establish basic training recoverability, evaluate gradient heuristics explicitly and then test root/branch sample budgets with fair controls. Avoid choosing bigger networks or32 targets as an already-proven remedy.

Theory reference: https://www.deeplearningbook.org/contents/mlp.html (conditional output densities, maximum likelihood and mixture-density networks).
