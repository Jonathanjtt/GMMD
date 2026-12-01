# Exp6 continuation — data quantity, representation loss and covariance

Resumed 13 November 2026. The old 64-image experiments remain unchanged.
The teacher expansion is complete: all 15 production shards and the CPU
merge exited `0:0`; the 1,024-image bank passed file/per-image hashes,
unique seeds/images, disjoint splits and byte-identical original64 checks.
See `bank_audit.json`. No teacher was sampled in this continuation.

Priority order:

1. Reuse the completed teacher bank and original latent/features; increase
   training size with fixed independent holdouts.
2. Measure native autoencoder reconstruction separately from PCA loss.
3. Compare spherical, diagonal and low-dimensional full covariance while
   holding sample count, PCA16 and K=4 fixed for the main size curves.
4. Consider a teacher/GMM hybrid after the distribution-model checks.
   Student amortization is deferred until there is a useful model to amortize.

## Protocol and outputs

`protocol.json` pins the existing bank hash and 768/128/128 split. The nested
training order is a fixed permutation of training768 (seed20261113).
VQ f4 is the primary representation because it passed reconstruction; KL f8
is a full-data control. PCA16/32/64 transforms use training samples only;
rank must be smaller than training count. Maximum validation reconstruction
SSIM selects rank. Each PCA is saved and reused across covariance families.

The primary size curves compare training64/128/256/512/768 at PCA16, **fixed
K=4**, with spherical/diag/full covariance. K=1 fits are validation-only
controls. At training768, additional validation-selected-rank K=1/4/16 fits
test a less destructive basis. Native K=16 spherical/diag controls revisit
the singleton-component issue. Full covariance is never fitted in raw
4,096/12,288-dimensional codes; it is restricted to PCA dimensions ≤64.
Mixtures use three starts, at most200 iterations and variance regularization
0.05 in the stated normalized coordinates, matching the pilot floor.
Because PCA is refitted on each training subset, the size curves measure
data quantity for the entire PCA+GMM pipeline. They do not isolate the
mixture-fitting sample count under one frozen PCA basis. Covariance
comparisons within a size share the same transform, rank and K.

Each candidate has 128 independently generated validation samples. All model
choices are written in `validation_complete.json` before any new test
evaluation. Selected models, including every fixed-K4 size/covariance point,
then draw three independent128-image batches against fixed test128. MMD
bandwidths use only the training768 teacher feature pool and remain fixed
across sizes. SWD uses the same128 directions (seed725). Errors are MC SD
across generated batches, not confidence intervals over the fixed test set.

Nearest-training examples and component occupancy accompany every model.
The nearest-neighbor gap uses equal numbers of training/held-out candidates
to avoid confusing a larger candidate bank with greater memorization.
Cosine similarity alone does not prove exact copying. The old pilot test
numbers used different references; compare their occupancy/visual evidence
contextually, not as a matched numerical baseline.

`encoded/` contains immutable blocks. The smoke encoded8 new training images;
the full job reused them and encoded only the remaining952 new images.
Original64 codes, features and reconstruction metrics are copied exactly
from `outputs/exp6_latent_feasibility/resume_cache/`. Per-block uint8
reconstructions are visualization caches; metrics were computed from float
reconstructions before visualization quantization. `cache/` holds the complete
1024-image latent/feature bank. New PCA/GMM parameters, sampled arrays and
grids stay under this run directory; none replaces a previous run.

## Execution and recovery

- Encoding smoke: job22933933, completed0:0 in53seconds, L40S, batch4.
- Four scientific CPU tests passed in31.44seconds: full covariance moments,
  equivalence of covariance families in the diagonal limit, PCA whitening/
  inverse and nested-subset/full-covariance guards.
- Full pipeline: job22934769. Check actual scheduler/logs for current status;
  `execution.json` is a timestamped snapshot.
- `validation_smoke.json` verifies six real PCA16/K1,4 covariance fits on
  train64. These fitted models and generated validation batches are reused
  by the full run.

```bash
squeue -j 22934769
sacct -j 22933933,22934769 --format=JobID,State,Elapsed,ExitCode
# Inspect completed files and errors before any retry. This resumes cached work:
sbatch run/exp6_data_covariance.sbatch gmmd.experiments.latent_data_covariance all
# Once experiments are complete, regenerate only the report if needed:
PYTHONPATH=.runtime/vae-deps:. .venv/bin/python -m gmmd.experiments.latent_data_report
```

The final report is `REPORT.md`; curves and CSV are in `report/`.
The complete validation/test results, model parameters and independent
generation seeds remain available for further analysis without rerunning fits.

## Final status

Full job22934769 completed0:0 in17:05. The additional fixed-K design guard
passed in4.93seconds, giving five CPU checks in total. All61 fitted models
converged. The saved-artifact audit passed for145 batches and28 test models,
including exact old64 cache reuse, train-only PCA and recomputed MMD²/SWD.
Read `INTERPRETATION.md` for the conclusions. The teacher hybrid is planned,
not yet executed.
