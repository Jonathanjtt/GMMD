# exp6 status — DCT band-diagonal joint-Fisher VI (task spec: `PROMPT.md` in this directory)

Branch `exp6-dct-fisher` (from `exp5-ibw-amortized` @ 16b14f9). **Local commits only; never push**
(the user's exp6 instruction; the earlier one-off push of exp5 does not extend to exp6).
exp5 outputs (`outputs/exp5_ibw_amortized_10step_k8/`) are READ-ONLY inputs: anchors, refs, fits,
endpoints, partition. Untracked `results/conditional_multimodality/ibw_K40_B10*` are earlier work —
do not touch.

## Session handoff (2026-10-27)
The conversation moved from VS Code to the Claude CLI in tmux session `exp6-claude`
(`TMUX_NAME=exp6-claude bash run/exp5_claude_tmux.sh`, same session id). Only ONE copy may work:
the VS Code panel stopped when it launched this. tmux `exp5-claude` is an older idle copy of the same
conversation (Oct 19–20 context only) with an UNSENT draft at its prompt ("try the diagonal
covariance IBW version") — do not type into it; the user decides whether to kill it.

## GPU
One H200. `CUDA_VISIBLE_DEVICES` is unset in the environment and all four GPUs are visible; GPUs 2
and 3 belong to other users on this server, so exp6 uses **GPU 0 only** (`export
CUDA_VISIBLE_DEVICES=0` in every command). GPU 0 also hosts another user's idle 2.4 GB process
(do not touch). Record `nvidia-smi` memory/utilisation with every timing.

## Data roles (record; do not relabel later)
- **Development (used to choose DCT):** test trajectories 0–3, all 10 intervals = 40 conditions,
  both cached reference sets A and B (32 + 32 fp32 rollouts). Scripts as run (outputs printed only,
  not saved — re-run and save with metadata in Stage 0): `dev_screen/spectral_screen_2026-10-27.py`
  (DCT, 48 radial bands x 3 channels = 144 groups, fit on A score B and reverse) and
  `dev_screen/lowrank_screen_2026-10-27.py` (PPCA; uninformative at n = 32: top sample eigenvalue at
  the Marchenko–Pastur edge).
- **Exposed via exp5 diagnostics (motivated structured covariance in general):** all 8 test
  trajectories (exp5 `diag_nll` on 80 pairs; tau / v_anc). So test 4–7 are independent of the DCT
  screen but NOT untouched. No untouched teacher-reference set exists; independent confirmation
  would need new trajectories + references (cost to quantify: ~8 trajectories x 2,000 fp32 NFE +
  80 pairs x 64 x 200 fp32 NFE ≈ 1.04 M fp32 NFE; measure the fp32 rate first).
- **Validation (exp6 selection):** val trajectories 0–3, 10 intervals = 40 (anchor, interval) fits,
  refs A+B. Note: exp5 chose IBW's 25-iteration setting on these same pairs (favours candidate A).
- Clusters for bootstrap = trajectories (only 4 per set) -> report that the CI is crude.

## Audit findings (Stage 0, item "read before editing") — done 2026-10-27
- No AGENTS.md / CLAUDE.md in the repo.
- Oracle `gmmd/ibw_batched.py::VEConditionalScores`: `teacher._score_fn(x, s)` at the END-state grid
  time s (`iv.t_end_state`) plus `(x_t - x)/gap`, gap = sigma(t_start)^2 - sigma(t_end_state)^2; no
  clipping/scaling. VE sigma(t) = 0.01 * 34800^t, sigma_max 348, eps 1e-5, N = 2,000 grid; images in
  [0, 1] (`data.centered = False`). Terminal interval: target at sigma_min = 0.010001 state; the
  teacher's output is T(x) = x + sigma_min^2 s(x, eps) (noise removal) -> refs at j9 are post-T images,
  so the density of a score-based fit's pushforward at j9 is unknown. Still to do: numerical check of
  the oracle against an independent recomputation (Stage 0).
- IBW (`fit_batched`): per anchor one generator; per iteration noise (B=4, d) shared by all K
  components (common random numbers); m <- m - gamma E[delta], gamma = c v_anc (c = 0.5);
  v <- v (1 - gamma E<delta, x - m> / (d v))^2; prior_free init m_k = x + sqrt(gap) z_k, v = gap; seeds
  init = seed_of(82, sid, n, j, vid=0), noise = seed_of(83, sid, n, j, 0). exp5 val fits available:
  `fits/val/prior_free` (300 it, snapshots 25/50/100/200/300, + stage-A evals in `fits_eval/val/`),
  `fits/val/frozen` (= prior_free @ 25), `fits/val/frozen_r1` (replicate), `prior_free_fine` (5..50,
  fresh seeds); test: `frozen`, `frozen_r1` for all 80 pairs.
- Student: NCSN++ from teacher EMA, output-skip convs widened to 3K, global head (K logits + K
  log-var offsets) from pooled 4x4 bottleneck + interval embedding; standardized NLL; AdamW; EMA.
- Metrics: `gmmd/exp5/metrics.py` (DINOv2 on Tweedie-denoised states, 8x pooled pixels, excess
  MMD^2 vs ref B floor, dispersion); refs npz: A (32,3,256,256), B (32,...), dino (64,768) and pixel
  (64,3072) with rows 0–31 = A, 32–63 = B.

## Planned design (to be written into the preregistration file BEFORE any candidate outcome)
- New package `gmmd/exp6/` (dct.py, fisher.py, mle.py, pilot driver), config
  `configs/exp6_dct_fisher.toml`, outputs `outputs/exp6_dct_fisher/`, tests `tests/test_exp6.py`.
- DCT: orthonormal DCT-II matrices per spatial axis, applied per channel; ALWAYS in strict fp32 (or
  fp64 in tests) with TF32 off — under TF32 a 256x256 matmul errs ~1e-3 relative, the size of the
  effects measured. Bands: radial index r = sqrt(fy^2 + fx^2) on DCT indices, 48 bands of width
  r_max/48, per channel -> 144 groups; DC is inside band 0 of its channel (verify counts, hash).
- Solver (fixed weights 1/K, K = 8, M = 4 score samples per component per iteration = IBW's budget):
  same init and noise seeds as IBW; pixel noise eps from the anchor generator exactly as IBW, mapped
  eps_coef = T eps_pix (so with equal band variances the samples equal IBW's); full mixture score;
  Stein band curvature; variance-first splitting (lambda_new = lambda exp(clip(-h lambda hbar, ±1)),
  then m_new = m - h T^T(lambda_new * T g)); record clip hits. Reason: with lambda = gap ≈ 8 v_anc at
  init, an un-split mean step overshoots stiff directions for h > 0.25.
- Candidates: A = exp5 IBW (cached), B = iso joint-Fisher h = 0.5, C = DCT joint-Fisher h in {0.25,
  0.5}; iterations ≤ 200, snapshots {10, 25, 50, 100, 200}; D = DCT ML on endpoints (fit on ref A,
  score B, and reverse), K = 8 EM with 5 restarts, shrinkage nu = 1 toward the pooled band variance,
  floor 1e-6 x pooled; plus K = 1 closed form (labelled diagnostic).
- j9: the primary endpoint in PROMPT.md is j6–j9, but score-based fits have no exact density at j9
  (pushforward T). Plan: primary = equal-weight mean over j6, j7, j8 of exact held-out NLL difference
  C − A; j9 as a predeclared secondary surrogate (256-sample pushforward bank -> K = 1 projection in
  each method's family -> NLL of teacher final images). State this deviation in the prereg.
- Margins: derive from exp5 val replicate variability (frozen vs frozen_r1 NLL) and the exp5
  hybrid mapping (main − ablation ≈ 15e-3 nats/dim over j6–j8 ≈ 6.5–12.6 FID) BEFORE any candidate
  run; tentative primary margin 2e-3 nats/dim; noninferiority for j0–j2 and j3–j5 from replicate SD.
- Gate G composition diagnostic: the repo supports an online chain (`gmmd/exp5/oracle.py`,
  `generate --method ibwchain`, 64 images, fits at visited states); a DCT-Fisher chain is the same
  with the new solver (~8,000 TF32 NFE per image).

## Done (2026-10-27)
- [x] Stage 0: `gmmd/exp6/dct.py` (orthonormal per-channel DCT, 144-group radial band map: 48 bands x 3
      channels, DC inside band c*48, map hash in every fit record), `fisher.py` (fixed-weight joint-Fisher,
      full mixture score, Stein band curvature, variance-first exponential retraction, clip +-1),
      `mle.py` (D), `student.py` (DCT head, exact standardized NLL), `evaluate.py`, `report.py`,
      `fitting.py`, `calibrate.py`, `screen.py`; `tests/test_exp6.py` 15/15 pass (fp64; scipy DCT and
      densities, dense Fisher projection, quadrature finite differences with the FULL mixture score,
      analytic K=1 flows with first-order step refinement, harmonic stationary point, Stein bias and
      1/sqrt(M) spread, isotropic limit, IBW noise pairing, student likelihood, fresh-draw route, MLE).
      Commits cd0167f, 0869a18.
- [x] Calibration (`calibration/*.json`): oracle = direct NCSN++ at closed-form sigma(s) to <= 3e-8, pure-noise
      ratio 0.9996, images in [0, 1]; TF32 vs fp32 (identical seeds) 1.5-5.5e-4 component SDs vs 1.3e-3 to
      8.9e-2 for a noise-seed replicate; 11.3 ms per oracle call, 1.43-1.47 s per 4-anchor iteration for IBW,
      iso and DCT (after replacing a single-band index_add_ by a sum: iso was 1.84 s); eval 4.7-7.5 s per
      (condition, candidate); student step 0.52 s (DCT) / 0.55 s (exp5 iso), peak ~48 GB.
- [x] Dev screen re-run reproduces the original to 2 decimals (`dev_screen/spectral_screen.json`).
- [x] Margins from dev replicate noise (`pilot_dev_replicate_noise.json`) + exp5 FID anchors;
      **`preregistration.md` committed (0869a18) before any candidate outcome.**

## Stage 1 pilot: DONE (2026-10-27 08:39-11:55 UTC) -> `pilot_report.md`
- Selected (preregistered rule): C = DCT joint-Fisher h = 0.25 @ 25 iterations (800 oracle calls = A's budget).
- Gate L (literal): FAILED on L3's overshoot rule only (+0.22 vs +0.005), on val AND confirmation; L1 (j6-j8
  -14.4 / -15.5e-3, 12/12 both), L2, L3-DINOv2 (-0.15 / -0.16) and G1 (j3-j5 -1.95 / -2.04e-3) pass. The
  overshoot rule was mis-specified (vs A, not vs the teacher; teacher's own denoised states overshoot 0.17-0.70
  at j0-j3); post-hoc teacher-referenced overshoot favours C. Rule NOT changed; amendment = user decision.
- Attribution: family helps (C-B late -10.2e-3), geometry alone does not (B-A n.s.; converges faster to the
  worse reverse-KL fixed point); the selected C is an early-stopped transient (converged fits lose DINOv2 and
  j9); D K=1 (teacher-sample ML, estimation cost removed, post-hoc) beats the selected C at every block.
- The expensive branch (full cache + students) is stopped per the preregistration. Awaiting the user's
  decision: stop / amend L3 and run Stage 2 (~7 GPU-h) / run only the DCT teacher-endpoint student (~2.5 GPU-h).
- tmux sessions `exp6-pilot`, `exp6-confirm` are finished (idle shells; safe to kill).

## Addendum A: teacher-endpoint DCT student — DONE 2026-11-02 11:10 UTC -> `student_report.md`
- Primary (preregistered): FID(DCT student) - FID(exp5 iso endpoint student) = +14.4 [+13.6, +18.5] -> worse,
  conclusive (no 5,120 extension). DCT 88.8 vs 74.3; near-black 170 vs 49; precision 0.771 vs 0.660.
- Locally better at j3-j9 (late NLL -4.9e-3, 12/12; band variances ~1.0 of the teacher's), worse at j0-j2
  (4x mean bias at j0, lower contrast, higher DINOv2) -> more dark collapses from the high-noise steps.
- Not separated: family vs fixed weights. Offered follow-ups: hybrid samplers (~20 min GPU), fixed-weight
  isotropic endpoint student (~2 GPU-h). Nothing is running.

## Addendum B: content-space objective at j0-j3 (user chose direction 1 on 2026-11-02) -- DONE 14:31 UTC
- Prereg addendum B committed before fine-tuning (d75ecda); code + tests 17/17.
- tmux `exp6-den` (`run/exp6_den.sh`, started 13:26 UTC): fine-tune lw (learned weights, alpha 0) and lw_den
  (+ content likelihood, alpha 1), 2,000 steps each from dct_endpoints -> 1,024 images each -> FID n1024_den
  -> (5,120 extension if inconclusive) -> chain diversity. ETA ~14:40-15:00 UTC. Log run/logs/exp6_den.log.
- If interrupted: rerun `bash run/exp6_den.sh` (finished fine-tunes and image chunks are skipped).
- Result (student_report.md): content term helps, conclusive: lw_den 83.3 vs lw 94.0 ([-15.4, -8.4]); collapse
  gone (11 near-black), brightness mean/spread = teacher's; learned weights alone do not help (94.0, 156 black).
  Still 9-10 FID behind exp5's isotropic student (74.3): less fine detail (Laplacian 0.054 vs 0.076), low recall.
  Nothing is running.

## Post-hoc C: hybrid samplers lw_den x isotropic (user approved 2026-11-03) -- DONE 08:52
- Readings fixed in student_report.md before generation (68873a3). `gmmd/exp6/diag_hybrid.py`; extremes reproduce
  both students bit-for-bit.
- tmux `exp6-hybrid` (`run/exp6_hybrid.sh`, started 08:33 local): 4 hybrids x 1,024 images -> FID n1024_hybrid ->
  spectrum. ETA ~25 min. Log run/logs/exp6_hybrid.log. If interrupted: rerun the script (chunks are skipped).
- Result (student_report.md): the gap is in the late block. lw_den j0-5 + isotropic j6-9 = FID 65.8 (better than
  isotropic 74.3 [+5.3, +9.2] and lw_den 83.3); isotropic j0-5 + lw_den j6-9 = 82.9. Collapse/brightness follow
  the early block, fine detail (lw_den late x0.44 of teacher power) the late block. Nothing is running.
