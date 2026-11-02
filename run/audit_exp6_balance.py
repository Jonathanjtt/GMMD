"""Verify saved Phase 2B data, sampling seeds and metrics without model inference."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gmmd import diagnostics as D
from gmmd.experiments.latent_feasibility import OUT, stats, write_json
from gmmd.experiments.latent_gmm_balance import draw_gmm
from gmmd.features import extract


def main():
    dest = OUT/"phase2b_balance/audit.json"
    if dest.exists():
        raise FileExistsError(dest)
    bank = np.load(OUT/"teacher_images.npz", allow_pickle=False)
    splits = {s: bank[s] for s in ("train", "val", "test")}
    np.testing.assert_array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(64))
    with np.load(OUT/"phase2a/arrays.npz", allow_pickle=False) as a:
        dino = a["dino_original"]
    pixel = extract("pixel", bank["images"].astype(np.float32)/255, downsample=8)
    reference = dict(dino=dino, pixel=pixel)
    bandwidths = {k: D.median_bandwidth(v[splits["train"]]) for k, v in reference.items()}
    models, origins = {}, {}
    for folder in ("phase2b_balance", "phase2b_balance_native"):
        r = json.loads((OUT/folder/"results.json").read_text())
        for name, row in r["models"].items():
            assert name not in models
            models[name], origins[name] = row, OUT/folder
    assert len(models) == 16
    for rep in ("kl_f8", "vq_f4"):
        for kind in ("pca", "native"):
            assert sorted(v["K"] for v in models.values() if v["representation"] == rep and v["kind"] == kind) == [1,4,8,16]
    for name, row in models.items():
        path = origins[name]/row["representation"]/name
        with np.load(path/"gmm.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(a["train_ids"], splits["train"])
            model = SimpleNamespace(n_components=row["K"], weights_=a["weights"], means_=a["means"], covariances_=a["variances"])
        np.testing.assert_allclose(model.weights_.sum(), 1)
        assert (model.weights_>0).all() and (model.covariances_>=.05).all()
        assert row["converged"], name
        previous = None
        for split in ("val", "test"):
            ev = row["evaluations"][split]
            generated, _ = draw_gmm(model, 32, ev["seed"])
            with np.load(path/f"{split}_samples.npz", allow_pickle=False) as a:
                np.testing.assert_allclose(a["coefficients"], generated, atol=1e-12, rtol=1e-12)
                assert all(np.isfinite(a[k]).all() for k in a.files)
                assert a["images"].shape == (32,3,256,256)
                assert 0<=a["images"].min()<=a["images"].max()<=1
                assert set(a["nearest_training_ids"]).issubset(set(splits["train"]))
                for feature in ("dino", "pixel"):
                    np.testing.assert_allclose(ev[feature]["bandwidth"], bandwidths[feature])
                    mmd = D.mmd2_unbiased(a[feature], reference[feature][splits[split]], bandwidths[feature])
                    swd = D.sliced_wasserstein(a[feature], reference[feature][splits[split]], 128, seed=725)["mean"]
                    np.testing.assert_allclose(mmd, ev[feature]["mmd2"], atol=1e-12)
                    np.testing.assert_allclose(swd, ev[feature]["swd"], atol=1e-12)
                if previous is not None:
                    assert not np.array_equal(previous, a["coefficients"])
                previous = a["coefficients"].copy()
    selected = min(models, key=lambda k: models[k]["evaluations"]["val"]["dino"]["mmd2"])
    write_json(dest, dict(passed=True, n_models=16, decoded_images_checked=1024,
                         checks=["Disjoint complete 32/16/16 teacher split", "Both representations and both covariance-coordinate families have K=1,4,8,16",
                                 "Training-only mixture IDs, positive weights and regularized variances", "All mixtures converged",
                                 "Validation/test coefficients reproduce their independent recorded seeds",
                                 "Finite saved arrays, valid image shapes/ranges and training-only nearest neighbors",
                                 "Recomputed MMD2 and SWD exactly match all saved metrics", "Bandwidths derive from training teacher features only"],
                         selected_on_validation=selected, no_model_inference=True))
    print(f"PASS: 16 mixtures / 1024 cached images audited; validation-selected model {selected}")


if __name__ == "__main__":
    main()
