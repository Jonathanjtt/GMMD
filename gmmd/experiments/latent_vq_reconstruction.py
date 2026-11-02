"""One frozen f4 VQ reconstruction comparison, reusing the Exp6 teacher bank."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from gmmd.experiments.latent_feasibility import OUT, ROOT, mosaic, sha, stats, sync, write_json

MODEL = "CompVis/ldm-celebahq-256"
REVISION = "03978f22272a3c2502da709c3940e227c9714bdd"
MODEL_DIR = ROOT / "data/vae/ldm-celebahq-256-vq-f4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    assert args.batch > 0
    dest = args.out or OUT / ("phase2a_vq_f4_smoke" if args.smoke else "phase2a_vq_f4")
    if dest.exists():
        raise FileExistsError(f"Preserving existing output directory {dest}; choose --out for a retry")

    import torch
    from diffusers import VQModel
    from skimage.metrics import structural_similarity
    from gmmd.features import extract

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    bank = np.load(OUT / "teacher_images.npz", allow_pickle=False)
    baseline = np.load(OUT / "phase2a/arrays.npz", allow_pickle=False)
    np.testing.assert_array_equal(baseline["ids"], np.arange(64))
    ids = bank["val"][:4] if args.smoke else np.arange(64)
    x = bank["images"][ids].astype(np.float32) / 255
    assert x.shape[1:] == (3, 256, 256) and 0 <= x.min() <= x.max() <= 1
    dest.mkdir(parents=True, exist_ok=False)
    print(f"Loading {MODEL} {REVISION}; images={len(ids)}, batch={args.batch}", flush=True)
    start = time.perf_counter()
    model = VQModel.from_pretrained(MODEL_DIR, local_files_only=True, use_safetensors=False,
                                   torch_dtype=torch.float32, low_cpu_mem_usage=False).eval().to(args.device)
    model.requires_grad_(False)
    assert not any(p.requires_grad for p in model.parameters())
    sync(args.device)
    load_s = time.perf_counter() - start
    with torch.inference_mode():
        warm = torch.tensor(x[:1] * 2 - 1, device=args.device)
        z = model.encode(warm).latents
        q, _, _ = model.quantize(z)
        # Verify that our timed stages reproduce the library's actual VQ route.
        direct = model.decode(z).sample
        staged = model.decode(q, force_not_quantize=True).sample
        torch.testing.assert_close(direct, staged, rtol=1e-5, atol=1e-6)
        assert z.shape[1:] == (3, 64, 64)
    sync(args.device)
    del warm, z, q, direct, staged
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    latents, quantized, indices, recon, clipping = [], [], [], [], []
    enc_s, quant_s, dec_s = [], [], []
    with torch.inference_mode():
        for i in range(0, len(x), args.batch):
            b = torch.tensor(x[i:i+args.batch] * 2 - 1, device=args.device)
            sync(args.device); start = time.perf_counter()
            z = model.encode(b).latents
            sync(args.device); enc_s.append(time.perf_counter() - start)
            start = time.perf_counter()
            q, _, info = model.quantize(z)
            sync(args.device); quant_s.append(time.perf_counter() - start)
            start = time.perf_counter()
            y = model.decode(q, force_not_quantize=True).sample / 2 + .5
            sync(args.device); dec_s.append(time.perf_counter() - start)
            clipping.extend(((y < 0) | (y > 1)).float().mean((1, 2, 3)).cpu().tolist())
            latents.append(z.cpu().numpy()); quantized.append(q.cpu().numpy())
            indices.append(info[2].reshape(len(b), 64, 64).cpu().numpy())
            recon.append(y.clamp(0, 1).cpu().numpy())
            print(f"Reconstructed {min(i+args.batch, len(x))}/{len(x)}", flush=True)
    vae_peak_gib = torch.cuda.max_memory_allocated()/2**30 if args.device.startswith("cuda") else None
    gpu = torch.cuda.get_device_name() if args.device.startswith("cuda") else None
    y, z, q, codes = map(np.concatenate, (recon, latents, quantized, indices))
    assert all(np.isfinite(v).all() for v in (y, z, q))
    assert codes.min() >= 0 and codes.max() < model.config.num_vq_embeddings
    n_codes = model.config.num_vq_embeddings
    del model, b
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    mse = ((x-y)**2).mean((1, 2, 3))
    psnr = -10*np.log10(np.maximum(mse, 1e-15))
    ssim = np.array([structural_similarity(a.transpose(1, 2, 0), b.transpose(1, 2, 0),
                    channel_axis=2, data_range=1.) for a, b in zip(x, y)])
    fd_x = baseline["dino_original"][ids]
    print("Reusing original DINO embeddings; computing reconstruction embeddings", flush=True)
    fd_y = extract("dinov2_vitb14", y.copy(), device=args.device, batch_size=args.batch)
    cos = (fd_x*fd_y).sum(1)/(np.linalg.norm(fd_x, axis=1)*np.linalg.norm(fd_y, axis=1))
    rows = []
    for label in (["smoke"] if args.smoke else ["train", "val", "test"]):
        sel = np.arange(len(ids)) if args.smoke else bank[label]
        rows.append(dict(split=label, n=len(sel), psnr_db=stats(psnr[sel]),
                         ssim=stats(ssim[sel]), dino_cosine=stats(cos[sel]), mse=stats(mse[sel])))
    val = rows[0] if args.smoke else rows[1]
    screen = (val["psnr_db"]["mean"] >= 28 and val["psnr_db"]["p05"] >= 24
              and val["ssim"]["mean"] >= .85 and val["dino_cosine"]["mean"] >= .95)
    np.savez_compressed(dest / "arrays.npz", ids=ids, latents_prequant=z, latents_quantized=q,
                        code_indices=codes, reconstructed=y, dino_original=fd_x,
                        dino_reconstructed=fd_y, psnr=psnr, ssim=ssim, cosine=cos)
    for label in (["smoke"] if args.smoke else ["val", "test"]):
        sel = np.arange(len(ids)) if args.smoke else bank[label][:8]
        mosaic([x[sel], baseline["reconstructed"][ids[sel]], y[sel]], dest/f"{label}_comparison.png",
               ["Teacher", "KL f8 baseline", "VQ f4 quantized"])
    if not args.smoke:
        selected = bank["val"][np.argsort(cos[bank["val"]])[:4]]
        mosaic([x[selected, :, 64:160, 48:208], baseline["reconstructed"][selected, :, 64:160, 48:208],
                y[selected, :, 64:160, 48:208]], dest/"validation_face_details.png",
               ["Teacher face crop", "KL f8 face crop", "VQ f4 face crop"])
        write_json(dest/"detail_crop_ids.json", dict(selection="Four lowest validation VQ DINO cosines; failure cases",
                   mosaic_indices=selected.tolist(), crop=dict(y=[64, 160], x=[48, 208])))
    mosaic([x[np.argsort(psnr)[:8]], y[np.argsort(psnr)[:8]]], dest/"lowest_psnr.png",
           ["Teacher (lowest PSNR)", "VQ f4 quantized"])
    result = dict(phase="2A less compressed autoencoder comparison; no GMM", smoke=args.smoke,
                  model=MODEL, revision=REVISION, model_class="VQModel",
                  weight_sha256=sha(MODEL_DIR/"diffusion_pytorch_model.bin"),
                  teacher_bank_sha256=sha(OUT/"teacher_images.npz"),
                  baseline_results_sha256=sha(OUT/"phase2a/results.json"),
                  encoding="RGB [-1,1], encode continuous prequant latents -> nearest codebook entry -> decoder; no diffusion latent scaling; decode mapped/clipped to [0,1]",
                  quantized_path_verified=True, latent_shape=list(z.shape[1:]), latent_dim=int(np.prod(z.shape[1:])),
                  pixel_dim=3*256*256, compression_ratio=3*256*256/int(np.prod(z.shape[1:])),
                  codebook_entries=n_codes, metrics=rows, quantitative_screen_pass=bool(screen),
                  screen_rule="Same as baseline: validation mean PSNR >=28, p05 >=24, SSIM >=.85, DINO cosine >=.95; visual review also required",
                  cost=dict(gpu=gpu, precision="fp32, TF32 off", batch=args.batch, model_load_s=load_s,
                            encoder_ms_per_image=1000*sum(enc_s)/len(ids),
                            quantizer_ms_per_image=1000*sum(quant_s)/len(ids),
                            decoder_without_quantizer_ms_per_image=1000*sum(dec_s)/len(ids),
                            decoder_with_quantizer_ms_per_image=1000*(sum(quant_s)+sum(dec_s))/len(ids),
                            vae_stage_peak_allocated_gib=vae_peak_gib,
                            note="Warmed synchronized GPU compute; excludes transfers, DINO, metrics and I/O. Peak reset before VQ loop and read before DINO."),
                  output_clipped_fraction=stats(clipping), torch=torch.__version__,
                  limitations="Same 64-image pilot; model choice informed by prior baseline validation/test inspection. Test comparison is exploratory, not a fresh confirmatory evaluation. VQ is not a continuous KL VAE.")
    write_json(dest/"results.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
