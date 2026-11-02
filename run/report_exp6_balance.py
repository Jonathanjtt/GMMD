"""Make tables and figures from an already completed Phase 2B balance pilot."""
import csv
import json
from pathlib import Path

import numpy as np

from gmmd.experiments.latent_feasibility import OUT, mosaic


def main():
    base = OUT/"phase2b_balance"
    result = json.loads((base/"results.json").read_text())
    sources = {name: base for name in result["models"]}
    extension = OUT/"phase2b_balance_native"
    if (extension/"results.json").exists():
        extra = json.loads((extension/"results.json").read_text())
        assert not (result["models"].keys() & extra["models"].keys())
        sources.update({name: extension for name in extra["models"]})
        result["models"].update(extra["models"])
        result["original_pca_selection"] = result["selected_on_validation"]
        result["selected_on_validation"] = min(result["models"], key=lambda k: result["models"][k]["evaluations"]["val"]["dino"]["mmd2"])
        result["selection"] = "Lowest validation DINO MMD2 across PCA and native families; native K>1 added after rank-4 smoke revealed PCA reconstruction loss. No test metric selects the model."
    dest = base/"report"
    dest.mkdir(exist_ok=False)
    (base/"combined_results.json").write_text(json.dumps(result, indent=2)+"\n")
    columns = ["method", "rank", "K", "fit_s", "val_dino_mmd2", "test_dino_mmd2", "test_dino_swd",
               "test_pixel_mmd2", "test_pixel_swd", "draw_cpu_ms", "inverse_cpu_ms", "decode_gpu_ms", "nearest_train_cosine"]
    with (dest/"results.csv").open("w") as f:
        writer = csv.writer(f); writer.writerow(columns)
        for name, row in result["models"].items():
            t = row["evaluations"]["test"]
            cost = t["costs_ms_per_image"]
            writer.writerow([name, row["dim"], row["K"], row["fit_s"], row["evaluations"]["val"]["dino"]["mmd2"],
                             t["dino"]["mmd2"], t["dino"]["swd"], t["pixel"]["mmd2"], t["pixel"]["swd"],
                             cost["gmm_draw_cpu"], cost["inverse_transform_cpu"], cost["decode_gpu"],
                             t["nearest_training_dino_cosine"]["mean"]])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"kl_f8": "#64748b", "vq_f4": "#2563eb"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for rep, r in result["representations"].items():
        ranks = sorted(map(int, r["rank_candidates"]))
        for ax, metric, title in zip(axes, ("psnr_db", "ssim", "dino_cosine"), ("Validation PSNR (dB)", "Validation SSIM", "Validation DINO cosine")):
            ax.plot(ranks, [r["rank_candidates"][str(k)][metric]["mean"] for k in ranks], "o-", color=colors[rep], label=rep)
            ax.set_title(title); ax.set_xlabel("PCA dimensions (fit on 32 train images)"); ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle("Additional reconstruction loss introduced by train-only PCA")
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(dest/f"pca_reconstruction_tradeoff.{ext}", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for r, feature in enumerate(("dino", "pixel")):
        for c, metric in enumerate(("mmd2", "swd")):
            ax = axes[r, c]
            for rep in colors:
                for kind, style in (("pca", "o-"), ("native", "s:")):
                    models = sorted((m for m in result["models"].values() if m["representation"] == rep and m["kind"] == kind), key=lambda m: m["K"])
                    ax.plot([m["K"] for m in models], [m["evaluations"]["test"][feature][metric] for m in models], style, color=colors[rep], label=f"{rep} {kind}")
            floor = result["controls"]["teacher_train32_vs_test16"][feature][metric]
            ax.axhline(floor, color="black", ls="--", lw=1, label="Train teacher vs test")
            ax.set_title(f"{feature}: test {metric}"); ax.set_xlabel("GMM components K")
            ax.set_xticks([1, 4, 8, 16]); ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Generated samples vs independent teacher test images\n32 generated / 16 reference; exploratory single-draw estimates")
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(dest/f"test_gmm_metrics.{ext}", dpi=170)
    plt.close(fig)
    sample_rows, labels = [], []
    for name, row in result["models"].items():
        with np.load(sources[name]/row["representation"]/name/"test_samples.npz") as a:
            sample_rows.append(a["images"][:6])
        labels.append(name)
    mosaic(sample_rows, dest/"all_test_sample_grids.png", labels)
    selected = result["selected_on_validation"]
    model = result["models"][selected]
    lines = ["**Phase 2B exploratory balance pilot — 2 November 2026**", "",
             "The current user explicitly requested continuing to Phase 2B on the existing small bank. No teacher sampling was performed.", "",
             "32 teacher images fit PCA/GMMs, 16 select the rank and model on validation, and 16 evaluate the final outputs. The already-inspected test bank makes this exploratory, not a fresh confirmatory study.", "",
             "Both cached autoencoders were tested: continuous KL f8 posterior means and VQ f4 continuous prequantization codes. VQ decoding includes nearest-codebook quantization. PCA is whitened and fitted on training only. Ranks 4/8/16 are eligible; rank 31 is a reconstruction diagnostic. The highest validation roundtrip SSIM chooses rank per autoencoder. GMMs use spherical covariance, covariance floor 0.05, three starts and at most 200 iterations. PCA fits use whitened coordinates; native-space fits use one training RMS scale. After the rank-4 smoke showed PCA reconstruction blur, native K=4,8,16 were added as a separate extension, reusing completed native K=1 controls and PCA studies.", "",
             "| Representation | Native dim | Selected PCA dim | Validation PCA PSNR / SSIM / DINO | Test PCA PSNR / SSIM / DINO | PCA fit s |", "|---|---:|---:|---|---|---:|"]
    for rep, row in result["representations"].items():
        v, t = row["rank_candidates"][str(row["selected_rank"])], row["pca_test_reconstruction"]
        fmt = lambda r: " / ".join(f"{r[k]['mean']:.4f}" for k in ("psnr_db", "ssim", "dino_cosine"))
        lines.append(f"| {rep} | {row['native_dim']} | {row['selected_rank']} | {fmt(v)} | {fmt(t)} | {row['pca_fit_s']:.3f} |")
    lines += ["", "| Method | Fit s | Validation DINO MMD² | Test DINO MMD² | Test DINO SWD | Test pixel MMD² | Test pixel SWD |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in result["models"].items():
        v, t = row["evaluations"]["val"], row["evaluations"]["test"]
        lines.append(f"| {name} | {row['fit_s']:.3f} | {v['dino']['mmd2']:.5f} | {t['dino']['mmd2']:.5f} | {t['dino']['swd']:.4f} | {t['pixel']['mmd2']:.5f} | {t['pixel']['swd']:.4f} |")
    lines += ["", f"The validation DINO MMD² rule selects **{selected}** across both families; test scores do not enter this choice. The model family was expanded after the rank-4 smoke test, so this is an exploratory selection.", "",
              "| Teacher reference control | DINO MMD² | DINO SWD | Pixel MMD² | Pixel SWD |", "|---|---:|---:|---:|---:|"]
    for name, row in result["controls"].items():
        lines.append(f"| {name} | {row['dino']['mmd2']:.5f} | {row['dino']['swd']:.4f} | {row['pixel']['mmd2']:.5f} | {row['pixel']['swd']:.4f} |")
    lines += ["", "The train32-versus-test16 control matches generated/reference sample counts and also serves as a training-bank memorization benchmark. It is one finite-sample comparison, not an established lower bound. The val16-versus-test16 control has a different sample count. Negative unbiased MMD² estimates are possible and are not clipped. Gaussian-kernel bandwidths use training teacher features only; SWD uses 128 fixed random unit projections (seed 725). Feature units differ, so DINO SWD and pixel SWD are not directly comparable.", "",
              "| Method | Draw CPU ms/image | Inverse transform CPU ms/image | Decode GPU ms/image | Nearest training DINO cosine |", "|---|---:|---:|---:|---:|"]
    for name, row in result["models"].items():
        t = row["evaluations"]["test"]; cost = t["costs_ms_per_image"]
        lines.append(f"| {name} | {cost['gmm_draw_cpu']:.4f} | {cost['inverse_transform_cpu']:.4f} | {cost['decode_gpu']:.3f} | {t['nearest_training_dino_cosine']['mean']:.4f} |")
    lines += ["", "Costs are warmed decoder/DINO fp32 on L40S, TF32 disabled, batch 4; PCA/GMM and draws are CPU float64. GPU decoding excludes transfers, metrics and I/O. VQ decode includes quantization. No encoder inference was rerun: cached codes were reused. PCA/model-load costs are in results.json.", "",
              "K=16 has only two training images per component on average; component assignments, variances, convergence flags and warnings are saved. Native reconstruction quality does not imply that low-rank PCA codes retain it or that Gaussian samples stay on the decoder's image manifold. Visual quality and PCA reconstruction loss must be assessed alongside distribution metrics. These tiny samples cannot establish a reliable winning K or competitive generation quality.", "",
              "[PCA reconstruction tradeoff](report/pca_reconstruction_tradeoff.png), [test distribution metrics](report/test_gmm_metrics.png), [all generated grids](report/all_test_sample_grids.png), [CSV](report/results.csv), and [complete combined results](combined_results.json) are saved. Every method also has validation/test sample arrays, nearest-training-image grids and fitted mixture parameters, in this directory or the sibling `phase2b_balance_native` extension. The [f4 reconstruction comparison](../AUTOENCODER_F4_REPORT.md) and [teacher cache search](../cache_search_vq_f4/SEARCH_REPORT.md) provide context. No new clean teacher images were recovered; the original atlas path remains pending user follow-up.", ""]
    (base/"REPORT.md").write_text("\n".join(lines))
    print(json.dumps({"selected": selected, "report": str(base/"REPORT.md"), "test": model["evaluations"]["test"]}, indent=2))


if __name__ == "__main__":
    main()
