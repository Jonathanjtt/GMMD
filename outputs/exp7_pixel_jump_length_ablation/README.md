# Pixel-space jump-length ablation

[Full report and six-row table](REPORT.md) · [Comparison figure](jump_length_comparison.png) · [PDF](jump_length_comparison.pdf)

The completed run compares isotropic and DCT K=1 fits for 30, 60 and 100 predictor updates
from the same eight cached x_1000 teacher anchors. The 30/60 endpoints share rollout prefixes;
the audited original 100-step K=1 results are reused, excluding the 64-endpoint diagnostic.

The report contains per-anchor measurements, paired bootstrap intervals, exact settings,
seed protocol, actual commands, runtimes and the continuation-test recommendation.
SUMMARY.json and the CSV tables provide machine-readable results; AUDIT.json records
the saved-data checks and source fingerprints. All 29 focused tests passed.

Raw endpoint/feature arrays and transient rollout checkpoints are intentionally excluded
under the repository's existing ignore rules. To reproduce, first regenerate the source
teacher anchors as described in the original experiment's report, then run:

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 bash run/exp7_jump_length_ablation.sh
```
