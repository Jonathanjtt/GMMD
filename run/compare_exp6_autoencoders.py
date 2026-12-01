"""Audit and compare completed cached f8 KL and f4 VQ reconstructions; CPU only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity

from gmmd.experiments.latent_feasibility import OUT, ROOT, sha, stats, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT/"autoencoder_comparison_f4")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Preserving {args.out}; choose a new --out")
    bank = np.load(OUT/"teacher_images.npz", allow_pickle=False)
    x = bank["images"].astype(np.float32)/255
    runs = {"KL f8": OUT/"phase2a", "VQ f4": OUT/"phase2a_vq_f4"}
    results, metrics = {}, {}
    for label, path in runs.items():
        result = results[label] = json.loads((path/"results.json").read_text())
        with np.load(path/"arrays.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(a["ids"], np.arange(64))
            y = a["reconstructed"]
            assert y.shape == x.shape and np.isfinite(y).all() and 0 <= y.min() <= y.max() <= 1
            mse = ((x-y)**2).mean((1, 2, 3))
            cosine = (a["dino_original"]*a["dino_reconstructed"]).sum(1)/(np.linalg.norm(a["dino_original"], axis=1)*np.linalg.norm(a["dino_reconstructed"], axis=1))
            recomputed = dict(psnr_db=-10*np.log10(np.maximum(mse, 1e-15)), mse=mse,
                              ssim=np.array([structural_similarity(t.transpose(1, 2, 0), r.transpose(1, 2, 0),
                                              channel_axis=2, data_range=1.) for t, r in zip(x, y)]),
                              dino_cosine=cosine)
            for name, key in (("psnr_db", "psnr"), ("ssim", "ssim"), ("dino_cosine", "cosine")):
                np.testing.assert_allclose(a[key], recomputed[name], rtol=1e-6, atol=1e-7)
            for row in result["metrics"]:
                for name, values in recomputed.items():
                    for stat, value in stats(values[bank[row["split"]]]).items():
                        np.testing.assert_allclose(value, row[name][stat], rtol=1e-6, atol=1e-7)
            if label == "VQ f4":
                assert a["latents_prequant"].shape == a["latents_quantized"].shape == (64, 3, 64, 64)
                assert a["code_indices"].shape == (64, 64, 64)
                assert all(np.isfinite(a[k]).all() for k in ("latents_prequant", "latents_quantized"))
                assert 0 <= a["code_indices"].min() <= a["code_indices"].max() < 8192
                assert sha(OUT/"teacher_images.npz") == result["teacher_bank_sha256"]
                assert sha(OUT/"phase2a/results.json") == result["baseline_results_sha256"]
                assert sha(ROOT/"data/vae/ldm-celebahq-256-vq-f4/diffusion_pytorch_model.bin") == result["weight_sha256"]
            metrics[label] = recomputed
    with np.load(runs["KL f8"]/"arrays.npz") as a, np.load(runs["VQ f4"]/"arrays.npz") as b:
        np.testing.assert_array_equal(a["dino_original"], b["dino_original"])
    deltas = {split: {name: stats(metrics["VQ f4"][name][bank[split]]-metrics["KL f8"][name][bank[split]])
                      for name in ("psnr_db", "ssim", "dino_cosine")}
              for split in ("train", "val", "test")}
    summary = dict(audit_passed=True, no_new_model_inference=True, images=64,
                   results={k: dict(metrics=v["metrics"], latent_shape=v["latent_shape"],
                                   latent_dim=v["latent_dim"], compression_ratio=v["compression_ratio"],
                                   quantitative_screen_pass=v["quantitative_screen_pass"], cost=v["cost"])
                            for k, v in results.items()}, paired_delta_vq_minus_kl=deltas,
                   limitation="Same image bank and reused original DINO features; exploratory comparison, not fresh held-out model selection.")
    args.out.mkdir(parents=True)
    write_json(args.out/"comparison.json", summary)
    with (args.out/"paired_metrics.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "mosaic_index", "model", "psnr_db", "ssim", "dino_cosine"])
        for split in ("train", "val", "test"):
            for idx in bank[split]:
                for label, values in metrics.items():
                    writer.writerow([split, idx, label, *(float(values[k][idx]) for k in ("psnr_db", "ssim", "dino_cosine"))])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for r, split in enumerate(("val", "test")):
        ids = bank[split]
        for c, (name, title, cutoff) in enumerate(zip(("psnr_db", "ssim", "dino_cosine"),
                                                   ("PSNR (dB)", "SSIM", "DINO cosine"), (28, .85, .95))):
            ax = axes[r, c]
            first, second = (metrics[k][name][ids] for k in runs)
            for a, b in zip(first, second):
                ax.plot([0, 1], [a, b], color="#94a3b8", alpha=.55, lw=.8)
            ax.scatter(np.zeros(len(ids)), first, color="#64748b", s=18)
            ax.scatter(np.ones(len(ids)), second, color="#2563eb", s=18)
            ax.plot([-.18, .18], [first.mean()]*2, color="black", lw=2)
            ax.plot([.82, 1.18], [second.mean()]*2, color="black", lw=2)
            ax.axhline(cutoff, color="#b91c1c", ls="--", lw=.8)
            ax.set_xticks([0, 1], runs)
            ax.set_xlim(-.35, 1.35)
            ax.set_title(f"{split} (n={len(ids)}): {title}\nmean change {second.mean()-first.mean():+.3f}", fontsize=10)
            ax.grid(axis="y", alpha=.2)
    fig.suptitle("Same-image reconstruction comparison\nLines connect the same image; black bars: means; dashed: validation mean thresholds", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(args.out/f"paired_reconstruction_metrics.{ext}", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
