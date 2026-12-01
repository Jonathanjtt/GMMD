# Exp6 continuation — 13 November 2026

## Latest continuation: native VQ local covariance

The user chose to keep frozen VQ f4 and **avoid PCA** for the next pilot.
Code and CPU fits are now in
`outputs/exp6_vq_local_covariance_n1024/` (see its README and execution JSON).
The native diagonal K16 GMM is reused unchanged except for shared local
correlations within 4x4 / 8x8 latent blocks. All 12,288 coordinates and all
component marginal variances are retained. This pilot is now **complete**:
smoke22940461 exited0:0 in46s; full22940487 exited0:0 in1:14 on L40S.
The saved-result audit passed for both covariance models and5 evaluation
batches. Validation chose block4. Test DINO MMD² changed from0.36857±0.00505
to0.31450±0.00100; SWD from1.1664 to0.9730. Images remain visibly damaged.
Most decoded component centres are blurred; the singleton centre is sharp.
See the new pilot's REPORT.md and INTERPRETATION.md for figures and limits.
No new teacher generation, encoding or student training is needed.
Four new scientific sampler checks passed. A larger neural density model is
a possible later experiment; none has been trained. Do not confuse this new
pilot's status with the completed study described below.

## Completed data/covariance study

The teacher expansion is complete: **1,024 images**, split into
training768 / validation128 / test128. The exact original64 images are
retained. Read [the current conclusions](outputs/exp6_data_covariance_n1024/INTERPRETATION.md)
and [the numerical report](outputs/exp6_data_covariance_n1024/REPORT.md).
The older `EXP6.md` describes the preserved 64-image baseline snapshot.

The new study is finished, not pending. Encoding smoke22933933 and full
job22934769 both exited0:0. The full job took17:05 on L40S. Five scientific
CPU checks passed (four initial checks, one additional fixed-K design guard).
The saved-array audit passed for61 fitted models and145 saved
validation/test batches; 28 models were evaluated on test after validation
choices were locked. No new teacher generation or student training occurred.

Key observations:

- Native KL f8/K16 singleton components fell from11/16 with training32 to0/16
  with training768, but its isotropic samples remain corrupted.
- Native VQ f4 validation reconstruction SSIM is0.9147; training768/PCA64
  reconstruction SSIM is only0.5170. Global linear compression still loses detail.
- At matched VQ/PCA16/K4/training768, spherical/diag/full test DINO MMD² is
  0.34155/0.34098/0.33871. These changes do not yield useful image quality.
- Validation-selected full-data KL/PCA64/full/K16 scores0.24715±0.00462 MMD²
  and0.9406 SWD; teacher128/test128 comparison is−0.00060 and0.1911.
  Samples are still blurred. Errors are generation MC SD, not confidence intervals.

The size curves refit PCA on each training subset; they measure the combined
data effect on PCA and GMM, not mixture-fitting sample count under one frozen
basis. Covariance controls within each size share the same PCA and K.

That study suggested freezing one PCA basis to isolate mixture sample count,
then testing a small GMM-proposal/teacher-correction pilot. The user's latest
choice is the no-PCA continuation above. Keep student amortization deferred.
[Hybrid plan](outputs/exp6_data_covariance_n1024/HYBRID_NEXT.md) distinguishes
clean proposals from conditional noisy-state interval replacement. The hybrid
has not been run. Do not launch another global K sweep or regenerate teacher
images before inspecting these results.

Local large inputs are `outputs/exp6_teacher_expansion_n1024/teacher_images_1024.npz`
and `outputs/exp6_data_covariance_n1024/cache/`. Immutable encoded blocks,
PCA/GMM parameter arrays and all generated batches remain local and are not
part of ordinary Git storage. Numerical reports, selected figures and code
can be reviewed without them. Preserve the previous reports and arrays.
