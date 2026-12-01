"""Export small exact latent/feature caches from completed local Exp6 outputs.

This never reruns encoding, decoding or fitting and refuses to overwrite exports.
Full reconstruction/generated image arrays remain in their existing local files.
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"outputs/exp6_latent_feasibility"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    dest = BASE/"resume_cache"
    dest.mkdir(exist_ok=False)
    records = {}
    common = ["ids", "dino_original", "dino_reconstructed", "psnr", "ssim", "cosine"]
    for label, folder, keys in [
        ("kl_f8", "phase2a", ["latents"]),
        ("vq_f4", "phase2a_vq_f4", ["latents_prequant", "latents_quantized", "code_indices"]),
    ]:
        source = BASE/folder/"arrays.npz"
        with np.load(source, allow_pickle=False) as a:
            contents = {key: a[key] for key in common+keys}
        np.testing.assert_array_equal(contents["ids"], np.arange(64))
        target = dest/f"{label}.npz"
        np.savez_compressed(target, **contents)
        with np.load(target, allow_pickle=False) as b:
            for key, value in contents.items():
                np.testing.assert_array_equal(value, b[key])
        records[label] = dict(source=str(source.relative_to(ROOT)), source_sha256=sha(source),
                              export=str(target.relative_to(ROOT)), export_sha256=sha(target),
                              arrays={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in contents.items()})
    source = BASE/"review/outputs/exp5_ibw_amortized_10step_k8/figures/grid_teacher_64.png"
    target = dest/"source_teacher_grid.png"
    shutil.copyfile(source, target)
    manifest = json.loads((BASE/"manifest.json").read_text())
    assert sha(target) == manifest["source_sha256"]
    (dest/"manifest.json").write_text(json.dumps(dict(records=records,
        source_teacher_grid_sha256=sha(target),
        teacher_bank_sha256=sha(BASE/"teacher_images.npz"),
        note="Exact cached latents/features and source grid; full reconstructed images are retained locally. Do not re-encode these 64 images just to increase the bank."), indent=2)+"\n")
    print(json.dumps({k: v["export"] for k,v in records.items()}, indent=2))


if __name__ == "__main__":
    main()
