"""Audit saved Phase 2A artifacts without loading a model or generating images.

Usage: PYTHONPATH=.runtime/vae-deps:. .venv/bin/python run/verify_exp6_recovery.py
Outputs go into a NEW directory; existing experiment results are read only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/exp6_latent_feasibility"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "recovery_20261102")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Choose a new audit directory: {args.out}")
    manifest = json.loads((BASE / "manifest.json").read_text())
    result = json.loads((BASE / "phase2a/results.json").read_text())
    visual = json.loads((BASE / "phase2a/visual_review.json").read_text())
    source = BASE / "review/outputs/exp5_ibw_amortized_10step_k8/figures/grid_teacher_64.png"
    assert sha(source) == manifest["source_sha256"]
    with np.load(BASE / "teacher_images.npz", allow_pickle=False) as bank:
        images = bank["images"]
        splits = {s: bank[s] for s in ("train", "val", "test")}
    assert images.shape == (64, 3, 256, 256) and images.dtype == np.uint8
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in images] == manifest["image_sha256"]
    mosaic = np.asarray(Image.open(source).convert("RGB"))
    recovered = mosaic.reshape(8, 256, 8, 256, 3).transpose(0, 2, 4, 1, 3).reshape(images.shape)
    np.testing.assert_array_equal(images, recovered)
    np.testing.assert_array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(64))
    for label, ids in splits.items():
        np.testing.assert_array_equal(ids, manifest["splits"][label])
    with np.load(BASE / "phase2a/arrays.npz", allow_pickle=False) as arrays:
        saved = {key: arrays[key] for key in arrays.files}
    np.testing.assert_array_equal(saved["ids"], np.arange(64))
    assert saved["latents"].shape == (64, 4, 32, 32)
    assert saved["reconstructed"].shape == images.shape
    assert all(np.isfinite(v).all() for v in saved.values())
    assert 0 <= saved["reconstructed"].min() <= saved["reconstructed"].max() <= 1
    x, y = images.astype(np.float32) / 255, saved["reconstructed"]
    mse = ((x - y)**2).mean((1, 2, 3))
    metrics = {
        "psnr_db": -10 * np.log10(np.maximum(mse, 1e-15)),
        "ssim": np.array([structural_similarity(a.transpose(1, 2, 0), b.transpose(1, 2, 0),
                         channel_axis=2, data_range=1.) for a, b in zip(x, y)]),
        "dino_cosine": (saved["dino_original"] * saved["dino_reconstructed"]).sum(1)
                      / (np.linalg.norm(saved["dino_original"], axis=1)
                         * np.linalg.norm(saved["dino_reconstructed"], axis=1)),
        "mse": mse,
    }
    for name, saved_name in (("psnr_db", "psnr"), ("ssim", "ssim"), ("dino_cosine", "cosine")):
        np.testing.assert_allclose(metrics[name], saved[saved_name], rtol=1e-6, atol=1e-7)
    for row in result["metrics"]:
        ids = splits[row["split"]]
        assert len(ids) == row["n"]
        for name, values in metrics.items():
            v = values[ids].astype(float)
            recomputed = dict(mean=v.mean(), sd=v.std(ddof=1), min=v.min(),
                              p05=np.quantile(v, .05), median=np.median(v))
            for stat, value in recomputed.items():
                np.testing.assert_allclose(value, row[name][stat], rtol=1e-6, atol=1e-7)
    val = result["metrics"][1]
    checks = {"mean_psnr_ge_28": val["psnr_db"]["mean"] >= 28,
              "p05_psnr_ge_24": val["psnr_db"]["p05"] >= 24,
              "mean_ssim_ge_085": val["ssim"]["mean"] >= .85,
              "mean_dino_cosine_ge_095": val["dino_cosine"]["mean"] >= .95}
    assert all(checks.values()) == result["quantitative_screen_pass"]
    assert sha(BASE / "phase2a/results.json") == visual["results_sha256"]
    weight = ROOT / "data/vae/sd-vae-ft-mse/diffusion_pytorch_model.safetensors"
    assert sha(weight) == result["weight_sha256"]
    tracked = subprocess.check_output(["git", "ls-tree", "-r", "--name-only",
               "origin/exp5-ibw-amortized", "outputs/exp4_interval_replacement/generation/teacher"],
               cwd=ROOT, text=True).splitlines()
    records = [json.loads(subprocess.check_output(["git", "show", f"origin/exp5-ibw-amortized:{p}"],
               cwd=ROOT, text=True)) for p in tracked if p.endswith(".json")]
    assert len(records) == 16 and sum(r["n"] for r in records) == 1024
    audit = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), passed=True,
                 verification="Saved-array audit only; no model inference, fitting or teacher sampling",
                 branch=subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
                 commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                 images=64, splits={s: len(ids) for s, ids in splits.items()},
                 validation_screen=checks, phase2b="deferred: failed representation screen and insufficient data",
                 larger_cache=dict(documented_images=1024, tracked_json_records=16,
                                   expected_path="outputs/exp4_interval_replacement/generation/teacher/chunk*.npz",
                                   arrays_present_at_expected_path=bool(list((ROOT / "outputs/exp4_interval_replacement/generation/teacher").glob("chunk*.npz")))),
                 hashes={str(p.relative_to(ROOT)): sha(p) for p in [source, BASE / "teacher_images.npz",
                         BASE / "phase2a/results.json", BASE / "phase2a/arrays.npz", weight]})
    args.out.mkdir(parents=True)
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    with (args.out / "reconstruction_metrics.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "mosaic_index", *metrics])
        for split, ids in splits.items():
            for idx in ids:
                writer.writerow([split, idx, *(float(v[idx]) for v in metrics.values())])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    colors = ["#64748b", "#d97706", "#2563eb"]
    for ax, name, title, cutoff in zip(axes, ["psnr_db", "ssim", "dino_cosine"],
                                    ["PSNR (dB)", "SSIM", "Paired DINO cosine"], [28, .85, .95]):
        for j, ((split, ids), color) in enumerate(zip(splits.items(), colors)):
            values = metrics[name][ids]
            ax.scatter(j + np.linspace(-.15, .15, len(ids)), values, color=color, alpha=.65, s=18)
            ax.plot([j-.22, j+.22], [values.mean()]*2, color="black", linewidth=2)
        ax.axhline(cutoff, color="#b91c1c", ls="--", lw=1, label="Validation mean threshold")
        ax.set_xticks(range(3), [f"{s}\n(n={len(ids)})" for s, ids in splits.items()])
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Frozen VAE reconstruction pilot: cached 64 teacher images\nDots: images; black bars: means; validation screen failed", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"reconstruction_summary.{ext}", dpi=180)
    plt.close(fig)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
