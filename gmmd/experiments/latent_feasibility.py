"""Frozen-VAE reconstruction pilot using existing clean teacher images.

This module prepares/reconstructs only. The exploratory Phase 2B continuation
is implemented separately in latent_gmm_balance.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/exp6_latent_feasibility"
REVISION = "31f26fdeee1355a5c34592e401dd41e45d25a493"


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def prepare(args):
    for name in ("teacher_images.npz", "manifest.json"):
        if (OUT / name).exists():
            raise FileExistsError(f"Preserving existing input {OUT / name}")
    from PIL import Image
    a = np.asarray(Image.open(args.mosaic).convert("RGB"))
    if a.shape != (2048, 2048, 3):
        raise ValueError("Expected the exact, unresized Exp5 8x8 mosaic")
    x = a.reshape(8, 256, 8, 256, 3).transpose(0, 2, 4, 1, 3).reshape(64, 3, 256, 256)
    assert len({hashlib.sha256(v.tobytes()).hexdigest() for v in x}) == 64
    order = np.random.default_rng(98437).permutation(64)
    splits = dict(train=order[:32], val=order[32:48], test=order[48:])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "teacher_images.npz", images=x, **splits)
    write_json(OUT / "manifest.json", dict(
        source="Exp5 lossless grid_teacher_64.png; save_grid() concatenates uint8 images without resizing",
        source_branch="exp5-ibw-amortized", source_commit="16b14f9caea49d4d2512dd1be6f122526cffed33",
        source_sha256=sha(args.mosaic), n=64, split_seed=98437,
        splits={k: v.tolist() for k, v in splits.items()},
        xT_seeds_by_mosaic_index=list(range(1000000, 1000064)),
        image_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in x],
        limitations="Only 64 independent teacher draws; 32/16/16 pilot, especially underpowered at K=16. No new teacher rollouts."))
    print("Prepared 64 exact teacher images; disjoint 32/16/16 splits", flush=True)


def vae(device):
    import torch
    from diffusers import AutoencoderKL
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoencoderKL.from_pretrained(
        ROOT / "data/vae/sd-vae-ft-mse", local_files_only=True,
        use_safetensors=True, torch_dtype=torch.float32).eval().to(device)
    model.requires_grad_(False)
    assert not any(p.requires_grad for p in model.parameters())
    return model


def sync(device):
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def stats(a):
    a = np.asarray(a, float)
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else 0.,
                min=float(a.min()), p05=float(np.quantile(a, .05)), median=float(np.median(a)))


def mosaic(rows, path, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(rows[0])
    fig, axes = plt.subplots(len(rows), n, figsize=(2*n, 2*len(rows)), squeeze=False)
    for r, (ims, label) in enumerate(zip(rows, labels)):
        for c, im in enumerate(ims):
            axes[r, c].imshow(np.clip(im.transpose(1, 2, 0), 0, 1))
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if c == 0:
                axes[r, c].set_ylabel(label)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def reconstruct(args):
    dest = OUT / ("phase2a_smoke" if args.smoke else "phase2a")
    if (dest / "results.json").exists():
        raise FileExistsError(f"Preserving completed output {dest}")
    import torch
    from skimage.metrics import structural_similarity
    from gmmd.features import extract
    bank = np.load(OUT / "teacher_images.npz")
    ids = bank["val"][:4] if args.smoke else np.arange(64)
    x = bank["images"][ids].astype(np.float32) / 255
    dest.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    model = vae(args.device)
    sync(args.device)
    load_s = time.perf_counter() - start
    b = torch.tensor(x[:1] * 2 - 1, device=args.device)
    with torch.inference_mode():
        model.decode(model.encode(b).latent_dist.mode())
    sync(args.device)
    zs, ys, enc_s, dec_s, clip_rates = [], [], [], [], []
    with torch.inference_mode():
        for i in range(0, len(x), args.batch):
            b = torch.tensor(x[i:i+args.batch] * 2 - 1, device=args.device)
            sync(args.device); t = time.perf_counter()
            z = model.encode(b).latent_dist.mode()
            sync(args.device); enc_s.append(time.perf_counter() - t)
            t = time.perf_counter()
            y = model.decode(z).sample / 2 + .5
            sync(args.device); dec_s.append(time.perf_counter() - t)
            clip_rates.extend(((y < 0) | (y > 1)).float().mean((1,2,3)).cpu().tolist())
            zs.append(z.cpu().numpy()); ys.append(y.clamp(0, 1).cpu().numpy())
    z, y = np.concatenate(zs), np.concatenate(ys)
    assert np.isfinite(z).all() and np.isfinite(y).all()
    mse = ((x-y)**2).mean((1,2,3))
    psnr = -10*np.log10(np.maximum(mse, 1e-15))
    ssim = np.array([structural_similarity(a.transpose(1,2,0), b.transpose(1,2,0),
                     channel_axis=2, data_range=1.) for a,b in zip(x,y)])
    fd_x = extract("dinov2_vitb14", x.copy(), device=args.device, batch_size=args.batch)
    fd_y = extract("dinov2_vitb14", y.copy(), device=args.device, batch_size=args.batch)
    cos = (fd_x*fd_y).sum(1) / (np.linalg.norm(fd_x,axis=1)*np.linalg.norm(fd_y,axis=1))
    rows = []
    for label in (["smoke"] if args.smoke else ["train", "val", "test"]):
        sel = np.arange(len(ids)) if args.smoke else bank[label]
        rows.append(dict(split=label, n=len(sel), psnr_db=stats(psnr[sel]),
                         ssim=stats(ssim[sel]), dino_cosine=stats(cos[sel]), mse=stats(mse[sel])))
    val = rows[0] if args.smoke else rows[1]
    # A pragmatic pilot screen, fixed before observing results; visual review is separate.
    screen = val["psnr_db"]["mean"] >= 28 and val["psnr_db"]["p05"] >= 24 and val["ssim"]["mean"] >= .85 and val["dino_cosine"]["mean"] >= .95
    write_json(dest / "results.json", dict(
        phase="2A: frozen VAE reconstruction only; no GMM", smoke=args.smoke,
        model="stabilityai/sd-vae-ft-mse", revision=REVISION,
        weight_sha256=sha(ROOT/"data/vae/sd-vae-ft-mse/diffusion_pytorch_model.safetensors"),
        encoding="deterministic posterior mean (mode), raw unscaled latent; input RGB [-1,1]; decode -> [0,1] with clipping",
        latent_shape=list(z.shape[1:]), latent_dim=int(np.prod(z.shape[1:])),
        pixel_dim=3*256*256, compression_ratio=3*256*256/int(np.prod(z.shape[1:])),
        metrics=rows, quantitative_screen_pass=bool(screen),
        screen_rule="Validation mean PSNR >=28 dB, p05 >=24 dB, mean SSIM >=0.85, mean DINO cosine >=0.95; also requires visual review",
        cost=dict(device=str(args.device), gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                  precision="fp32, TF32 off", batch=args.batch, model_load_s=load_s,
                  encoder_s=sum(enc_s), decoder_s=sum(dec_s),
                  encoder_ms_per_image=1000*sum(enc_s)/len(x), decoder_ms_per_image=1000*sum(dec_s)/len(x),
                  peak_cuda_gb=torch.cuda.max_memory_allocated()/2**30 if torch.cuda.is_available() else None),
        output_clipped_fraction=stats(clip_rates), python=platform.python_version(), torch=torch.__version__))
    np.savez_compressed(dest / "arrays.npz", ids=ids, latents=z, reconstructed=y,
                        dino_original=fd_x, dino_reconstructed=fd_y, psnr=psnr, ssim=ssim, cosine=cos)
    for label in (["smoke"] if args.smoke else ["val", "test"]):
        sel = np.arange(min(8,len(x))) if args.smoke else bank[label][:8]
        mosaic([x[sel],y[sel],np.abs(x[sel]-y[sel])*5], dest/f"{label}_comparison.png",
               ["Teacher", "VAE reconstruction", "5x absolute error"])
    worst = np.argsort(psnr)[:8]
    mosaic([x[worst],y[worst]], dest/"lowest_psnr.png", ["Teacher (lowest PSNR)","Reconstruction"])
    print(json.dumps(dict(output=str(dest), screen_pass=bool(screen), metrics=rows)), flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","reconstruct"])
    p.add_argument("--mosaic",type=Path,default=ROOT/".runtime/exp5-review/grid_teacher_64.png")
    p.add_argument("--device",default="cuda")
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    {"prepare":prepare,"reconstruct":reconstruct}[a.stage](a)


if __name__=="__main__":
    main()
