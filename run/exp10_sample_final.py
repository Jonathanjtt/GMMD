"""Generate ten RGB images using a full-run EMA checkpoint and the exact teacher prefix."""

import argparse
import time

import numpy as np

import torch
from PIL import Image

from gmmd import pipeline
from gmmd.datasets.celebahq import to_uint8
from gmmd.exp5.grid import SeededGenerators, prior_from_seeds, seed_of
from gmmd.exp6.dct import DCTBasis
from gmmd.exp6.student import DCTMixtureStudent
from gmmd.exp10 import common as C
from gmmd.exp10.student import draw_k1


@torch.inference_mode()
def main(reuse_prefix=False, checkpoint_kind="final", device="cuda:0"):
    start = time.perf_counter()
    cfg = C.cfg("exp10_pixel_late400_k1_full_noval")
    root = C.out_dir(cfg)
    checkpoint = root / f"student/full_noval_a0p0/ckpt_{checkpoint_kind}.pt"
    out = root / f"samples_{checkpoint_kind}_ema_10"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected_step = {"init": 0, "final": 6000}[checkpoint_kind]
    if state["step"] != expected_step or state["arch"]["n_components"] != 1:
        raise ValueError(f"Expected step-{expected_step} K=1 EMA checkpoint")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    nfe = 0
    sources = []
    if reuse_prefix:
        parents = [("test", n) for n in range(8)] + [("val", n) for n in range(2)]
        seeds = [C.xT_seed(cfg, split, n) for split, n in parents]
        sources = [str(C.source_anchor_path(cfg, split, n)) for split, n in parents]
        x = torch.as_tensor(np.stack([C.load_source_state(cfg, split, n, 1600)
                                      for split, n in parents]), device=device)
    else:
        teacher = C.build_teacher(cfg, device)
        if teacher.info["checkpoint_sha256"] != state["meta"]["teacher"]["checkpoint_sha256"]:
            raise ValueError("Teacher checkpoint does not match training")
        seeds = list(range(3400000, 3400010))
        x = prior_from_seeds(teacher.image_shape, teacher.sde.sigma_max, seeds, device)
        rng = SeededGenerators([seed_of(51, s) for s in seeds], device)
        for stop in range(200, 1601, 200):
            x, _, calls = pipeline.fine_steps(teacher, x, stop - 200, stop, rng)
            nfe += calls
            print(f"Teacher prefix {stop}/1600", flush=True)
        del teacher
    model = DCTMixtureStudent.from_arch(state["arch"]).to(device).eval()
    model.load_state_dict(state["ema"])
    basis = DCTBasis((3, 256, 256), 48, device=device, dtype=torch.float32)
    student_seed = 3400010
    rng_student = torch.Generator(device=device).manual_seed(student_seed)
    for j in range(10):
        x, _, _ = draw_k1(model, basis, x, j, rng_student)
    if nfe != (0 if reuse_prefix else 16000) or x.shape != (10, 3, 256, 256) or not torch.isfinite(x).all():
        raise RuntimeError("Invalid sample batch or teacher call count")
    out.mkdir(parents=True, exist_ok=True)
    grid = Image.new("RGB", (5 * 256, 2 * 256))
    for i, pixels in enumerate(to_uint8(x.cpu().numpy())):
        img = Image.fromarray(pixels)
        img.save(out / f"sample_{i + 1:02d}.png")
        grid.paste(img, ((i % 5) * 256, (i // 5) * 256))
    grid.save(out / "grid.png")
    C.dump(dict(checkpoint=str(checkpoint), step=state["step"], seeds=seeds,
                student_seed=student_seed, teacher_updates_per_image=1600,
                teacher_score_examples=nfe, cached_prefix_sources=sources,
                student_forwards_per_image=10,
                seconds=time.perf_counter() - start), out / "samples.json")
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-prefix", action="store_true")
    parser.add_argument("--checkpoint", choices=("init", "final"), default="final")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    main(args.reuse_prefix, args.checkpoint, args.device)
