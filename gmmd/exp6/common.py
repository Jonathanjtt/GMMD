"""exp6 plumbing: paths, the exp5 config it reads from, bases, seeds."""

from __future__ import annotations

from gmmd.config import load_config
from gmmd.exp5 import common as C5
from gmmd.exp6 import dct as DC

__all__ = ["cfg5", "out_dir", "basis_for", "log"]

log = C5.log


def cfg5(cfg):
    """The exp5 config (read-only data source: teacher, partition, splits, anchors, refs, fits)."""
    return load_config(cfg["exp5"]["config"], {})


def out_dir(cfg):
    return C5._REPO / cfg["output"]["dir"]


def basis_for(family, cfg, image_shape, device, dtype=None):
    import torch
    dtype = dtype or torch.float32
    if family == "dct":
        return DC.DCTBasis(image_shape, int(cfg["bands"]["n_radial"]), device=device, dtype=dtype)
    if family == "iso":
        return DC.IdentityBasis(image_shape, device=device, dtype=dtype)
    raise ValueError(f"family must be 'dct' or 'iso', got {family!r}")
