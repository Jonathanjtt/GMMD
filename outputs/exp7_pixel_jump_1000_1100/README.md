# Pixel-space x_1000 → x_1100 endpoint experiment

[Full report](REPORT.md) · [Matched continuation grid](continuation/matched_grid.png)

The completed experiment compares isotropic/DCT covariance and K=1/K=8 on eight fixed
teacher anchors, including the nested 64-endpoint diagnostic and four continuation methods.
Exact settings, paired per-anchor results, seeds, source fingerprints and runtimes are in
the report and JSON/CSV artifacts here.

The source files in this commit exactly match the SHA256 fingerprints in AUDIT.json.
Raw endpoint arrays, teacher checkpoints, feature arrays and transient rollout checkpoints
are excluded by the repository's existing ignore rules. Regenerate the cached teacher
anchors and run the commands in REPORT.md to reproduce them.

The later 30/60/100-step ablation is a separate experiment and is not included in this commit.
