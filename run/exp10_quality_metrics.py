"""Small paired image diagnostic for the Exp10 final and initialized EMA students.

This is deliberately not an FID evaluation: ten correlated, prefix-matched images are
enough to show whether training visibly changed the initialized sampler, but not enough
to estimate population generation quality.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from gmmd.exp5.evaluation import image_stats


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/exp10_pixel_late400_k1_full_noval"


def load(tag: str) -> np.ndarray:
    folder = OUT / f"samples_{tag}_ema_10"
    return np.stack([
        np.asarray(Image.open(folder / f"sample_{i:02d}.png").convert("RGB"), np.uint8)
        for i in range(1, 11)
    ])


def paired_row(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    delta = a.astype(np.float64) / 255.0 - b.astype(np.float64) / 255.0
    mse = float(np.mean(delta ** 2))
    return {
        "mae": float(np.mean(np.abs(delta))),
        "rmse": mse ** 0.5,
        "psnr_db": float(-10.0 * np.log10(mse)),
        "max_abs": float(np.max(np.abs(delta))),
        "exact_uint8_fraction": float(np.mean(a == b)),
    }


def comparison(init: np.ndarray, final: np.ndarray) -> None:
    margin, tile = 96, 256
    canvas = Image.new("RGB", (margin + 5 * tile, 3 * tile), "white")
    draw = ImageDraw.Draw(canvas)
    rows = (
        ("init", init),
        ("final", final),
        ("20x |diff|", np.clip(np.abs(final.astype(np.int16) - init.astype(np.int16)) * 20, 0, 255).astype(np.uint8)),
    )
    for row, (label, images) in enumerate(rows):
        draw.text((8, row * tile + 120), label, fill="black")
        for col, image in enumerate(images[:5]):
            canvas.paste(Image.fromarray(image), (margin + col * tile, row * tile))
    canvas.save(OUT / "QUALITY_COMPARISON_FIRST5.png")


def main() -> None:
    init, final = load("init"), load("final")
    per_image = [paired_row(a, b) for a, b in zip(init, final)]
    exp5 = json.loads((ROOT / "outputs/exp5_ibw_amortized_10step_k8/fid_n1024.json").read_text())
    result = {
        "protocol": {
            "n_images": 10,
            "pairing": "same cached x1600 prefix, same ordered Gaussian stream, init versus final EMA",
            "prefix_splits": {"test": 8, "validation": 2},
            "teacher_prefix_updates_per_image": 1600,
            "student_forwards_per_image": 10,
            "final_training_step": 6000,
            "population_metric_warning": "No FID, precision, or recall is reported at n=10.",
        },
        "final_vs_init_uint8": {
            "aggregate": paired_row(init, final),
            "per_image": per_image,
        },
        "image_stats": {
            "init_n10": image_stats(init),
            "final_n10": image_stats(final),
            "historical_teacher_n1024": exp5["methods"]["teacher"]["image_stats"],
            "historical_teacher_source": "outputs/exp5_ibw_amortized_10step_k8/fid_n1024.json",
        },
    }
    (OUT / "QUALITY_METRICS.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    comparison(init, final)


if __name__ == "__main__":
    main()
