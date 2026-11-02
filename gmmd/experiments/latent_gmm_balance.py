"""Bounded exploratory Phase 2B from cached latents; never invokes the teacher."""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from gmmd import diagnostics as D
from gmmd.experiments.latent_feasibility import OUT, ROOT, mosaic, sha, stats, sync, write_json


def draw_gmm(model, n, seed):
    rng = np.random.default_rng(seed)
    component = rng.choice(model.n_components, n, p=model.weights_)
    samples = model.means_[component] + rng.standard_normal((n, model.means_.shape[1])) * np.sqrt(model.covariances_[component, None])
    return samples, component


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--native-extension", action="store_true",
                   help="Reuse completed PCA pilot and add only native-space K=4,8,16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    dest = args.out or OUT/("phase2b_balance_native" if args.native_extension else "phase2b_balance_smoke" if args.smoke else "phase2b_balance")
    if dest.exists():
        raise FileExistsError(f"Preserving {dest}; choose --out for a retry")
    assert args.batch > 0
    assert not (args.smoke and args.native_extension)
    previous = json.loads((OUT/"phase2b_balance/results.json").read_text()) if args.native_extension else None
    import torch
    from diffusers import VQModel
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from skimage.metrics import structural_similarity
    from scipy.spatial.distance import cdist
    from gmmd.features import extract
    from gmmd.experiments.latent_feasibility import vae

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    bank = np.load(OUT/"teacher_images.npz", allow_pickle=False)
    teacher = bank["images"].astype(np.float32)/255
    splits = {s: bank[s][:4] if args.smoke and s != "train" else bank[s] for s in ("train", "val", "test")}
    with np.load(OUT/"phase2a/arrays.npz") as z:
        original_dino = z["dino_original"]
    original_pixel = extract("pixel", teacher, downsample=8)
    train = splits["train"]
    bandwidth = {"dino": D.median_bandwidth(original_dino[train]), "pixel": D.median_bandwidth(original_pixel[train])}
    n_gen = 4 if args.smoke else 32
    ranks = [4] if args.smoke else [4, 8, 16, 31]
    ks = [1] if args.smoke else [1, 4, 8, 16]
    dest.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((OUT/"phase2b_balance_protocol.json").read_text())
    if args.native_extension:
        protocol = dict(protocol, amendment="After the rank-4 smoke showed severe PCA reconstruction blur, add native-space K=4,8,16 for both autoencoders. Reuse completed PCA studies and native K=1 controls; no completed fits/inference rerun. Additional independent generation seeds offset by 1000.")
    write_json(dest/"protocol.json", dict(protocol=protocol, smoke=args.smoke,
               teacher_bank_sha256=sha(OUT/"teacher_images.npz")))

    def features(y):
        return dict(dino=extract("dinov2_vitb14", y.copy(), device=args.device, batch_size=args.batch),
                    pixel=extract("pixel", y, downsample=8))

    def compare(f, ids):
        rows = {}
        for name, ref in (("dino", original_dino), ("pixel", original_pixel)):
            rows[name] = dict(mmd2=D.mmd2_unbiased(f[name], ref[ids], bandwidth[name]),
                              swd=D.sliced_wasserstein(f[name], ref[ids], 128, seed=725)["mean"],
                              bandwidth=bandwidth[name], n_generated=len(f[name]), n_reference=len(ids))
        return rows

    def reconstruction(y, f, ids):
        mse = ((teacher[ids]-y)**2).mean((1, 2, 3))
        cosine = (original_dino[ids]*f["dino"]).sum(1)/(np.linalg.norm(original_dino[ids], axis=1)*np.linalg.norm(f["dino"], axis=1))
        ssim = np.array([structural_similarity(a.transpose(1, 2, 0), b.transpose(1, 2, 0), channel_axis=2, data_range=1.)
                         for a, b in zip(teacher[ids], y)])
        return dict(psnr_db=stats(-10*np.log10(np.maximum(mse, 1e-15))), ssim=stats(ssim), dino_cosine=stats(cosine))

    all_models, representations = {}, {}
    for rep_index, (rep, folder, latent_key) in enumerate((("kl_f8", "phase2a", "latents"),
                                                         ("vq_f4", "phase2a_vq_f4", "latents_prequant"))):
        print(f"Representation {rep}: loading cached latents", flush=True)
        with np.load(OUT/folder/"arrays.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(a["ids"], np.arange(64))
            codes = a[latent_key]
            baseline_y = a["reconstructed"]
        shape = codes.shape[1:]
        flat = codes.reshape(len(codes), -1).astype(np.float64)
        if not args.native_extension:
            t = time.perf_counter()
            pca = PCA(n_components=max(ranks), whiten=True, svd_solver="full").fit(flat[train])
            pca_fit_s = time.perf_counter()-t
            projected = pca.transform(flat)
            assert np.isfinite(projected).all()
        repdir = dest/rep
        repdir.mkdir()
        if not args.native_extension:
            np.savez_compressed(repdir/"pca.npz", mean=pca.mean_, components=pca.components_,
                                explained_variance=pca.explained_variance_, explained_variance_ratio=pca.explained_variance_ratio_, train_ids=train)

        def restore(scores, rank):
            return (scores*np.sqrt(pca.explained_variance_[:rank])) @ pca.components_[:rank] + pca.mean_

        t = time.perf_counter()
        model = vae(args.device) if rep == "kl_f8" else VQModel.from_pretrained(
            ROOT/"data/vae/ldm-celebahq-256-vq-f4", local_files_only=True, use_safetensors=False,
            low_cpu_mem_usage=False, torch_dtype=torch.float32).eval().to(args.device)
        model.requires_grad_(False)
        sync(args.device)
        model_load_s = time.perf_counter()-t
        with torch.inference_mode():
            warm = model.decode(torch.tensor(codes[train[:1]], device=args.device)).sample
        sync(args.device)
        del warm

        def decode(flat_codes):
            images, seconds = [], 0.
            with torch.inference_mode():
                for i in range(0, len(flat_codes), args.batch):
                    z = torch.tensor(flat_codes[i:i+args.batch].reshape(-1, *shape), device=args.device, dtype=torch.float32)
                    sync(args.device); start = time.perf_counter()
                    y = model.decode(z).sample/2+.5
                    sync(args.device); seconds += time.perf_counter()-start
                    images.append(y.clamp(0, 1).cpu().numpy())
            result = np.concatenate(images)
            assert np.isfinite(result).all()
            return result, 1000*seconds/len(result)

        rank_rows, rank_images = {}, []
        for rank in ([] if args.native_extension else ranks):
            print(f"{rep}: validation PCA rank {rank} reconstruction", flush=True)
            y, dec_ms = decode(restore(projected[splits["val"], :rank], rank))
            f = features(y)
            row = reconstruction(y, f, splits["val"])
            row.update(decoder_ms_per_image=dec_ms, train_variance_fraction=float(pca.explained_variance_ratio_[:rank].sum()))
            rank_rows[str(rank)] = row
            rank_images.append(y[:6])
            np.savez_compressed(repdir/f"validation_pca_rank{rank}.npz", ids=splits["val"], reconstructed=y,
                                dino=f["dino"], pixel=f["pixel"])
        if args.native_extension:
            representations[rep] = previous["representations"][rep]
        else:
            eligible = [r for r in ranks if r <= 16]
            rank = max(eligible, key=lambda r: (rank_rows[str(r)]["ssim"]["mean"], -r))
            write_json(repdir/"rank_selection.json", dict(selected_rank=rank, selection="Validation mean roundtrip SSIM; eligible ranks <=16", candidates=rank_rows))
            shown_ids = splits["val"][:6]
            mosaic([teacher[shown_ids], baseline_y[shown_ids], *rank_images], repdir/"validation_rank_comparison.png",
                   ["Teacher", "Native autoencoder", *(f"PCA rank {r}" for r in ranks)])
            test_y, _ = decode(restore(projected[splits["test"], :rank], rank))
            test_f = features(test_y)
            pca_test = reconstruction(test_y, test_f, splits["test"])
            np.savez_compressed(repdir/"test_pca_reconstruction.npz", ids=splits["test"], reconstructed=test_y,
                                dino=test_f["dino"], pixel=test_f["pixel"])
            representations[rep] = dict(latent_shape=list(shape), native_dim=flat.shape[1], selected_rank=rank,
                                        rank_candidates=rank_rows, pca_test_reconstruction=pca_test,
                                        pca_fit_s=pca_fit_s, model_load_s=model_load_s)
        scale = float(np.sqrt(flat[train].var(axis=0).mean()))
        center = flat[train].mean(0)
        # Native K=1 controls expose the loss from a high-dimensional isotropic family.
        if args.native_extension:
            specs = [(f"{rep}_native_k{k}", k, (flat-center)/scale, "native") for k in [4, 8, 16]]
        else:
            specs = [(f"{rep}_pca{rank}_k{k}", k, projected[:, :rank], "pca") for k in ks]
            specs.append((f"{rep}_native_k1", 1, (flat-center)/scale, "native"))
        for method_index, (name, k, data, kind) in enumerate(specs):
            print(f"Fitting {name}: n={len(train)}, d={data.shape[1]}", flush=True)
            fit = GaussianMixture(n_components=k, covariance_type="spherical", reg_covar=.05,
                                  n_init=3, max_iter=200, random_state=337+k)
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit.fit(data[train])
            fit_s = time.perf_counter()-start
            assert np.isfinite(fit.means_).all() and (fit.covariances_ >= .05).all()
            methoddir = repdir/name
            methoddir.mkdir()
            np.savez_compressed(methoddir/"gmm.npz", weights=fit.weights_, means=fit.means_,
                                variances=fit.covariances_, train_ids=train,
                                native_center=center if kind == "native" else np.empty(0),
                                native_scale=scale if kind == "native" else 1.)
            row = dict(representation=rep, kind=kind, K=k, dim=int(data.shape[1]), fit_s=fit_s,
                       converged=bool(fit.converged_), iterations=int(fit.n_iter_),
                       warnings=[str(v.message) for v in caught], weights=fit.weights_.tolist(),
                       training_assignments=np.bincount(fit.predict(data[train]), minlength=k).tolist(),
                       covariances=fit.covariances_.tolist(), evaluations={})
            for split, seed_base in (("val", 202611020), ("test", 202611120)):
                seed = seed_base + 10*rep_index+method_index + (1000 if args.native_extension else 0)
                t = time.perf_counter()
                samples, components = draw_gmm(fit, n_gen, seed)
                draw_ms = 1000*(time.perf_counter()-t)/n_gen
                t = time.perf_counter()
                generated_codes = restore(samples, rank) if kind == "pca" else samples*scale+center
                inverse_ms = 1000*(time.perf_counter()-t)/n_gen
                y, dec_ms = decode(generated_codes)
                f = features(y)
                normalized = f["dino"]/np.linalg.norm(f["dino"], axis=1, keepdims=True)
                train_norm = original_dino[train]/np.linalg.norm(original_dino[train], axis=1, keepdims=True)
                nearest = np.argmax(normalized @ train_norm.T, axis=1)
                closest_cos = (normalized @ train_norm.T).max(1)
                nearest_pixel = cdist(f["pixel"], original_pixel[train], metric="sqeuclidean").min(1)/f["pixel"].shape[1]
                ev = compare(f, splits[split])
                ev.update(seed=seed, nearest_training_dino_cosine=stats(closest_cos),
                          nearest_training_pooled_pixel_mse=stats(nearest_pixel),
                          costs_ms_per_image=dict(gmm_draw_cpu=draw_ms, inverse_transform_cpu=inverse_ms, decode_gpu=dec_ms))
                row["evaluations"][split] = ev
                np.savez_compressed(methoddir/f"{split}_samples.npz", images=y, coefficients=samples,
                                    components=components, dino=f["dino"], pixel=f["pixel"],
                                    nearest_training_ids=train[nearest])
                mosaic([y[:8], teacher[train[nearest[:8]]]], methoddir/f"{split}_samples.png",
                       [f"{name} draws", "Nearest train (DINO)"])
            all_models[name] = row
            write_json(methoddir/"results.json", row)
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    controls = {}
    for split in ("val", "test"):
        controls[f"teacher_train{len(train)}_vs_{split}{len(splits[split])}"] = compare(
            dict(dino=original_dino[train], pixel=original_pixel[train]), splits[split])
    controls["teacher_val_vs_test_different_sample_count"] = compare(
        dict(dino=original_dino[splits["val"]], pixel=original_pixel[splits["val"]]), splits["test"])
    eligible_models = {k: v for k, v in all_models.items() if args.native_extension or v["kind"] == "pca"}
    selected = min(eligible_models, key=lambda k: eligible_models[k]["evaluations"]["val"]["dino"]["mmd2"])
    result = dict(smoke=args.smoke, stage="Exploratory Phase 2B balance pilot", representations=representations,
                  models=all_models, controls=controls, selected_on_validation=selected,
                  selection="Lowest validation DINO MMD2 within this job; original job selects among PCA-GMMs, extension selects native GMMs. No test metric enters the rule.",
                  gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
                  precision="fp32 decoder and DINO, TF32 off; float64 CPU PCA/GMM", batch=args.batch,
                  limitations=protocol["limitations"], no_teacher_generation=True)
    write_json(dest/"results.json", result)
    print(json.dumps(dict(output=str(dest), selected_on_validation=selected,
                         models={k: {"val": v["evaluations"]["val"]["dino"], "test": v["evaluations"]["test"]["dino"]}
                                 for k, v in all_models.items()})), flush=True)


if __name__ == "__main__":
    main()
