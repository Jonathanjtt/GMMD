# Exp6: structured DCT Fisher VI for diffusion transition distillation

(The user's task specification, 2026-10-27, saved verbatim so a resumed session can follow it.)

## Mission and primary question

Implement and evaluate band-diagonal DCT Gaussian-mixture VI using the **joint Fisher metric** as a replacement for the offline IBW target fitter. Preserve the pipeline: fit conditional targets offline, cache their parameters, train a student on fresh draws from those caches, and sample a complete image in ten student transitions with zero teacher calls at inference.

The primary question is whether structured covariance and joint-Fisher optimization improve local conditional fits and whether those improvements survive amortization and composition into a ten-transition generator. A second, decisive comparison is whether reverse-KL/score-based target fitting adds value over training the SAME structured student directly on teacher endpoints, accounting for offline cost.

Do not assume that likelihood gains imply FID gains, that a new geometry fixes target mismatch, or that the proposed method must win. A well-diagnosed negative result is a valid outcome.

## Environment and scope

- Work in the existing GMMD repository. Read applicable AGENTS.md, DESIGN.md, exp5 configuration, results, target fitting code, dataset splits, student model, training loss, and evaluator before editing.
- Inspect `gmmd/ibw_batched.py`, especially `VEConditionalScores`. The reported oracle is the teacher score plus `(x_t - x)/Delta`, without clipping. Verify rather than infer its time convention, normalization, sigma schedule, and image scaling.
- Use **one H200 GPU**. Discover its assigned device and memory; do not hard-code GPUs 0+1 or occupy other GPUs. Use the assigned visible device normally.
- Create a separate exp6 branch and configuration. Preserve existing user work and exp5 outputs. Make local commits only; do not push or publish.
- Use FP64 for CPU mathematical tests, TF32-enabled FP32 computation for intended production fits/student training, and strict FP32 with TF32 disabled for teacher reference generation/evaluation. Run a small TF32-versus-strict-FP32 numerical comparison first. Do not silently enable FP16/BF16.
- Preserve the existing ten interval endpoints initially. Do not change the partition, objective, mixture count, and covariance family simultaneously.
- No learned low-rank factor, DCT-plus-low-rank combination, adaptive mixture weights, or new teacher trajectories in the default first prototype. Add these only as a separately documented follow-up, not to rescue the primary comparison.

## Existing evidence: treat as provisional

The reported screen used 32 teacher rollouts for fitting and 32 for scoring per condition. DCT covariance gains over isotropic were approximately 0 at j0–j3 and 0.2, 0.7, 2.0, 5.5, 13, 114 in units of 1e-3 nats/dim at j4–j9. Verify the saved measurements and metadata.

This is a finite-sample held-out comparison, NOT a covariance-family capacity ceiling. Failure of PCA with 32 samples in approximately 196k dimensions does not prove the absence of useful low-rank structure. The screen supports prioritizing a fixed DCT basis because it is easier to estimate at this sample budget.

Any conditions/rollouts already used to choose DCT are development data. Record their IDs. Do not later call them untouched test data. Prefer disjoint validation anchors for selection, and reserve separate anchors/trajectories for confirmation. If no independent data exist, clearly label the evidence exploratory and quantify the additional cost of independent confirmation instead of silently reusing the test set.

## Target and geometry

For a fixed starting state x_t and s < t, set Delta = sigma_t^2 - sigma_s^2 > 0. Fit the continuous-time VE Bayes conditional:

    p_*(x | x_t) ∝ p_s(x) exp[-||x_t - x||²/(2 Delta)]
    b_hat(x) = score_theta(x, s) + (x_t - x)/Delta.

This is not exactly the teacher's 200-step discrete endpoint kernel. Use precisely the same oracle as IBW for the optimizer comparison. Do not add a variance inflation or teacher-width correction to just one method.

Minimize the marginal reverse KL with the Fisher metric of the joint distribution q(x,k) = pi_k q_k(x). Keep pi_k = 1/K in the first experiment. Frozen weights simplify attribution and avoid scalar-potential estimation; do NOT justify them by claiming 1e-4 nats/dim is negligible. At d ≈ 196608 that could correspond to about 19.7 total nats if it is the relevant component energy difference.

No target log-density or score-path integration is required for this fixed-weight prototype. An approximate nonconservative neural score still means that these updates need not descend a globally defined exact KL. State this limitation. Do not label a score residual or proxy as measured reverse KL without an available scalar target density.

## Covariance family and correct updates

Let T be an orthonormal spatial DCT applied per channel, with an exactly matched inverse. Use a fixed, disjoint, exhaustive partition of channel-frequency coefficients into bands. Begin with the verified 144-band specification from the screen, if it exists. Otherwise define and document a reproducible 144-group mapping before looking at validation outcomes, accounting explicitly for channels and the DC coefficients. Do not claim 144 scalars per component until the band count is verified.

For each component:

    q_k(x) = N(m_k, Sigma_k)
    Sigma_k = T^T diag(lambda_{k,b(i)}) T
    lambda_{kb} > 0.

The head emits K component means and K × B positive conditional band variances. These are global-over-space outputs CONDITIONED ON THE INPUT, not necessarily shared learned constants across all images. Use the existing mean head and a compact pooled variance head where appropriate. Preserve fixed mixture weights during fitting, student training, and sampling unless a separately labeled ablation is introduced.

Define:

    q(x) = sum_j pi_j q_j(x)
    rho_j(x) = pi_j q_j(x) / q(x)
    grad log q(x) = -sum_j rho_j(x) Sigma_j^{-1}(x-m_j)
    v(x) = grad log q(x) - b_hat(x)
    g_k = E_{q_k}[v(x)].

Use the FULL mixture score, not the score of the generating component.

For samples x from q_k, define xi = x-m_k, y = T xi, v_tilde = T v, and w_tilde_i = y_i / lambda_{k,b(i)}. A score-only Stein estimator of the transformed expected Hessian diagonal is:

    h_ki = E[v_tilde_i * w_tilde_i].

Let n_b be the number of coefficients in band b. The structured flow is:

    dm_k/dtau = -T^T [lambda_{k,b(i)} * (T g_k)_i]
    d lambda_kb/dtau = -lambda_kb² * (sum_{i in b} h_ki)/n_b.

The band-size normalization is essential. Updating variances while leaving isotropic mean preconditioning in place is not this natural gradient.

Use a positivity-preserving first-order discretization, for example:

    lambda_kb_new = lambda_kb * exp[-h * lambda_kb * hbar_kb].

This is a first-order retraction, not an exact finite-time integrator. Use stable step control and record any variance floors/ceilings and how often they activate. Keep the curvature estimate fixed during a step-size backtracking attempt. Do not recompute teacher scores merely to reject a trial covariance if cached quantities suffice.

An analytic/semianalytic control variate for known Gaussian curvature terms is optional, but first establish the basic estimator's correctness. If variance reduction is introduced, test and report it separately.

## Exact density and sampling

For each component:

    log q_k(x) = -0.5 * [d log(2 pi)
                         + sum_b n_b log(lambda_kb)
                         + sum_i (T(x-m_k))_i²/lambda_{k,b(i)}].

Use log-sum-exp for mixture likelihood. With orthonormal T, no additional Jacobian term is needed. Sampling is:

    k ~ Categorical(pi)
    epsilon ~ N(0,I)
    x = m_k + T^T [sqrt(lambda_{k,b(i)}) * epsilon_i].

Cache transformed component means when useful and reuse each sample's DCT across all components. Avoid K redundant DCTs for a sample when linearity allows reuse. Record both arithmetic cost and score-network cost; “cheap likelihood” does not mean free.

## Stage 0 — audit, CPU checks, and timing calibration

1. Validate DCT orthonormality, inversion, log determinant, likelihood, sampling covariance, band assignment, and frequency/channel ordering on small arrays.
2. Check the flow against an explicitly constructed dense joint-Fisher projection on tiny dimensions. Check signs, factors, band-size normalization, and the mixture-score interaction.
3. Use K=1 Gaussian targets with a spectrum exactly representable by the selected bands. With exact expectations, each band precision obeys:

       d(1/lambda_b)/dtau = 1/lambda_b_star - 1/lambda_b.

   Compare with the analytic solution and verify numerical convergence under step refinement. For a nonrepresentable Gaussian target with transformed precision A, the stationary band variance is n_b / sum_{i in b} A_ii; do not mistake this reverse-KL projection for an arithmetic covariance average.
4. Compare analytic curvature with Monte Carlo Stein estimates as sample count increases. Assess variance, not just sample-average agreement. Check the isotropic limit and frozen-mean covariance-only diagnostic.
5. Verify empirical sample covariance and dense likelihood independently, rather than only comparing two functions that share the same implementation.
6. Verify the cached-sampling training route and exact student mixture likelihood. “Fresh draws” means new random draws from the same fitted target; it does not create new target information.
7. On the H200, time a small representative selection of early, middle, and late intervals. Warm up, synchronize GPU timing, and measure score-call counts, fit time, peak memory, student step time, and evaluation throughput. Include loading/checkpoint costs. Run a small strict-FP32 control against TF32.
8. Produce a measured ETA before the large stages. Never multiply an aggregate GPU-hour estimate by the number of GPUs again.

## Stage 1 — local validation pilot

Use approximately 40 validation anchors, with their relevant intervals, documenting whether these are 40 starting states or 40 full trajectories. Count actual (anchor, interval) fits explicitly. Use identical endpoints, sample counts, initial means/covariance scale, and seeds across methods where valid.

Required candidates:

A. Current isotropic IBW at its exp5 25-iteration setting.
B. Isotropic joint-Fisher: geometry-only comparison.
C. DCT band-diagonal joint-Fisher: structured covariance plus geometry.
D. DCT teacher-sample maximum-likelihood fit: SAME mixture family and fixed weights, fitted only to the fitting subset of cached endpoints; score on disjoint endpoints. This is a finite-sample target/objective comparator, not a proven capacity optimum.

For D, use a stable regularized implementation, positive variance floors, and a modest predeclared restart budget. With only 32 fitting endpoints and K=8, an unregularized mixture MLE may overfit or become degenerate. Record effective responsibilities and uncertainty. If small-sample mixture fitting is unreliable, add a clearly labeled K=1 family diagnostic rather than presenting an unstable K=8 fit as an oracle upper bound.

A→B isolates the geometry change within isotropic covariances; B→C isolates the family change within joint-Fisher optimization. This does not establish the geometry effect inside DCT covariances. Add a DCT Wasserstein solver only if making that stronger claim is necessary; otherwise state the limitation.

Compare score-based solvers at equal teacher-score evaluation budgets and also report wall time. Keep the existing 25-iteration IBW operational baseline, but show its longer-budget curve to avoid confusing early stopping with a family limitation. Choose a small set of checkpoints and learning-rate settings before inspecting validation outcomes; avoid an open-ended sweep.

### Metrics and inference

- Held-out teacher-endpoint NLL in nats/dim, computed from the exact fitted mixture density.
- Existing stage-A sample-discrepancy metrics, using their verified definitions.
- Conditional mean error and bandwise covariance/variance mismatch against teacher samples, with finite-sample uncertainty.
- Detail ratio together with image structure and collapse checks; extra noise can increase detail ratio without improving images.
- Runtime, score calls, memory, initialization sensitivity, variance-floor hits, and convergence diagnostics.

Use paired differences per independent anchor. If intervals share trajectories, bootstrap the trajectory/anchor cluster while preserving within-cluster endpoints and intervals. Do not treat pixels or all rollouts as independent experimental replicates.

For the primary local endpoint, predeclare the average held-out NLL difference over j6–j9, with fixed equal interval weights unless the repository has a justified existing rule. Report per-interval results as secondary analyses. Separately report j3–j5 and j0–j2 safety checks. Use 95% paired cluster-bootstrap intervals; selection on validation remains exploratory and must be confirmed on independent cases.

Specify and save a practically meaningful margin and noninferiority tolerances BEFORE comparing candidate outcomes. Derive their units from existing exp5 variability and the application objective, not from the candidate result. If no practical margin can be justified, report effect sizes and intervals without inventing a clinical-style threshold.

### Two distinct gates

Gate L: local evidence. Pass if C shows a credible and practically meaningful improvement over A on the predeclared primary local endpoint, with no material deterioration of early-interval stability or the other protected metrics. Interpret late-only gains as late-interval gains; absence of improvement at j3–j5 does not invalidate the DCT family.

Gate G: justification for full student training. Require a plausible whole-chain benefit supported either by improvement in j3–j5 OR by an affordable composition diagnostic if the repository already supports one. Such a diagnostic must be genuinely realizable: cached targets belong to particular starting states and cannot be reused as conditional kernels at arbitrary new states. Do not claim to test a solver in a free-running ten-step chain without fitting at visited states or first training a conditional student.

If Gate L passes only at late intervals and no cheap valid composition diagnostic exists, do not immediately launch the full dataset. Run a limited, explicitly budgeted student feasibility pilot using a representative subset of targets and a matched teacher-endpoint student, with a preset training budget, to assess whether the late gains survive amortization. Treat this as a go/no-go diagnostic, not the final FID result.

If gates fail, stop the expensive branch and deliver the measured diagnosis. If D strongly outperforms C, diagnose target mismatch, optimization, or objective limitations before spending on the full FR cache; a teacher-trained DCT student may be the more informative continuation.

## Stage 2 — gated full experiment

Only after the appropriate gates pass:

- Use the existing exp5 train/validation/test protocol after verifying independence from the screen. The proposed 640 + 80 fit counts are provisional: state whether they count conditions, intervals, or trajectories and include all actual fits in the ETA.
- Generate the DCT-Fisher target cache with the selected settings. Keep a manifest with conditioning-state IDs, interval, means, variances, band-map hash, teacher checkpoint, seed, precision, iterations, and score calls.
- Change the student head to output conditional K × B positive band variances. Train on fresh cache draws with exact mixture likelihood, preserving the original training semantics and sample budget.
- Train the SAME DCT architecture directly on existing teacher endpoints, with independent training/validation/test states, identical optimizer-selection rules, and matched student-training budget. The teacher-endpoint dataset is finite; disclose repeated sampling/reuse. Report total pipeline cost separately because target preparation costs differ.
- Retain the exp5 isotropic IBW student and endpoint-trained isotropic student as controls. Rerun their evaluation if sample count, real reference, preprocessing, checkpoint choice, or precision differs.
- Generate complete samples in ten student transitions, with zero teacher calls. Instrument this rather than just assuming it.
- Use 1,024 generated images initially as a screening evaluation. Compare all models with the same real reference, feature extractor, sample count, and sampling protocol. Repeated seeds/shared random inputs are useful where meaningful, but they do not remove model-dependent finite-sample FID bias.
- If the FID difference is modest, do not declare a winner from a single 1,024-image run. Use larger matched sample sets, such as 5,000 if the measured budget allows, and/or replicated evaluation. Disclose limited training-seed replication.
- Report FID, precision/recall with exact implementation and settings, collapse rate, detail/structure diagnostics, and throughput. Do not interpret recall=0 without checking the estimator and sample regime.

## Runtime and budget management on one H200

The prior estimate of 12–15 GPU-hours is a provisional aggregate from another plan, not a measured H200 runtime. The expanded controls can add cost. Use the following model:

    total wall time ≈ setup/tests
                      + sum(actual fits × measured seconds per fit)
                      + sum(student steps × measured seconds per step)
                      + reference-generation time, if any
                      + sampling/evaluation/I/O time.

For one exclusively used GPU, aggregate GPU-hours are approximately GPU-active wall hours; do not double the estimate because the earlier plan mentioned two GPUs. Do not assume an H200 speedup without benchmarking the actual workload.

Separate CPU implementation/test time from GPU execution time. Report ETA for the pilot alone, target fitting, each student run, and evaluation. Save progress and resumable checkpoints. Do not silently expand into many seeds, new reference trajectories, combined covariance families, or a large hyperparameter search. If the measured full plan substantially exceeds the provisional planning range, report the bottleneck and a reduced-scope option before expanding the experiment.

## Required deliverables

1. An exp6 branch with local commits, reproducible configuration, and preserved exp5 behavior.
2. Mathematical and numerical test results, including the band multiplicity and Gaussian spectrum tests.
3. A data/split manifest identifying development screen data, validation data, and independent test data.
4. A pilot report with paired uncertainty, iteration/score-budget curves, costs, and explicit Gate L/G decisions.
5. If gates pass, cached targets, student checkpoints, exact reproduction commands, and matched evaluation results.
6. A final interpretation separating:
   - discrete-teacher versus Bayes-target mismatch;
   - covariance-family representation/finite-sample estimation;
   - local optimizer performance;
   - student amortization error;
   - accumulation over ten transitions.

Conclude whether DCT covariance helps, whether Fisher adds value in the tested comparisons, and whether the reverse-KL target-fitting route is justified relative to the SAME-family teacher-endpoint student. Do not generalize a single failed configuration into a theorem that all IBW/FR approaches are useless.
