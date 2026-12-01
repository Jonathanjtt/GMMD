"""exp6 pilot figures, rendered from saved evaluations only (no GPU):

    python -m gmmd.exp6.figures --split val [--selected fisher:dct_h0p5@25]

* ``fig_pilot_budget_<split>``: block-mean held-out NLL relative to A (IBW @ 25 iterations) against the
  oracle budget per fit (score-network calls), for IBW's curve, iso joint-Fisher and DCT joint-Fisher
  (both steps); points = mean over trajectories, bars = 95 % cluster-bootstrap intervals; the
  preregistered margin (late block) and non-inferiority tolerances (early, mid) are drawn.
* ``fig_pilot_intervals_<split>``: per-interval NLL difference to A of every non-curve candidate
  (j0-j8 exact; j9 the predeclared pushforward surrogate), with cluster-bootstrap intervals.
* ``fig_pilot_bands_<split>``: band-variance ratio (fit / teacher) against radial band, per block,
  for A and the selected C, averaged over conditions and channels.
PNG (400 dpi) + PDF pairs under ``outputs/exp6_dct_fisher/figures/``.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

from gmmd.config import load_config  # noqa: E402
from gmmd.exp5 import common as C5  # noqa: E402
from gmmd.exp5.publication_style import (PALETTE, FigureStyle, add_panel_labels,  # noqa: E402
                                         apply_publication_style, save_figure, style_for_series)
from gmmd.exp6 import common as C  # noqa: E402
from gmmd.exp6 import report as R  # noqa: E402

FULL = 6.9
CURVES = {"A: IBW (iso, Wasserstein)": ["ibw:prior_free_fine@10", "ibw:frozen@25", "ibw:prior_free@50",
                                       "ibw:prior_free@100", "ibw:prior_free@200", "ibw:prior_free@300"],
          "B: iso joint-Fisher, h = 0.5": [f"fisher:iso_h0p5@{i}" for i in (10, 25, 50, 100, 200)],
          "C: DCT joint-Fisher, h = 0.5": [f"fisher:dct_h0p5@{i}" for i in (10, 25, 50, 100, 200)],
          "C: DCT joint-Fisher, h = 0.25": [f"fisher:dct_h0p25@{i}" for i in (10, 25, 50, 100, 200)]}
ORACLE_PER_IT = 32
LABELS = {"fisher:dct_h0p25@25": "C selected: DCT joint-Fisher, h = 0.25, 25 it",
          "fisher:dct_h0p5@25": "C: DCT joint-Fisher, h = 0.5, 25 it",
          "fisher:iso_h0p5@25": "B: iso joint-Fisher, h = 0.5, 25 it",
          "mle:dct_k1": "D: DCT ML, K = 1 (incl. 32-sample cost ≈ +15.6)",
          "mle:dct_k8": "D: DCT ML, K = 8 (degenerate)",
          "ibw:frozen@25": "A: IBW, 25 it"}


def _fig_dir(cfg):
    return C.out_dir(cfg) / "figures"


def fig_budget(cfg, split, trajs, nb):
    A = cfg["pilot"]["baseline_spec"]
    base = R.values(R.load(cfg, split, A, trajs), "nll")
    style = apply_publication_style(FigureStyle(width_in=FULL, height_in=2.7))
    fig, axes = plt.subplots(1, 3, figsize=(style.width_in, style.height_in), layout="constrained")
    blocks = (("early", "j0–j2", 0.1e-3, "+0.1 non-inferiority"), ("mid", "j3–j5", 0.1e-3, "+0.1 non-inferiority"),
              ("late", "j6–j8 (primary)", -2.0e-3, "−2.0 margin"))
    for i, (label, specs) in enumerate(CURVES.items()):
        color, ls, mk = style_for_series(i)
        for ax, (b, _, _, _) in zip(axes, blocks):
            xs, ys, lo, hi = [], [], [], []
            for s in specs:
                v = R.values(R.load(cfg, split, s, trajs), "nll")
                c = R.cluster_contrast(v, base, trajs, R.BLOCKS[b], nb)
                if c is None:
                    continue
                xs.append(int(s.split("@")[1]) * ORACLE_PER_IT)
                ys.append(1e3 * c["estimate"])
                lo.append(1e3 * (c["estimate"] - c["ci95"][0]))
                hi.append(1e3 * (c["ci95"][1] - c["estimate"]))
            if xs:
                off = 10 ** (0.025 * (i - 1.5))
                ax.errorbar(np.array(xs) * off, ys, yerr=[lo, hi], color=color, ls=ls, marker=mk, ms=3.5, lw=1.0,
                            capsize=1.5, label=label)
    for ax, (b, title, ref, reflab) in zip(axes, blocks):
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=0.5, linscale=1.0)      # 10-iteration IBW is +115..+280: compress
        ax.axhline(0, color=PALETTE["gray"], lw=0.7, ls=":")
        ax.axhline(1e3 * ref, color=PALETTE["gray"], lw=0.8, ls="--")
        ax.text(0.98, 0.02 if ref < 0 else 0.98, reflab, transform=ax.transAxes, ha="right",
                va="bottom" if ref < 0 else "top", fontsize=6, color=PALETTE["gray"])
        ax.axvline(25 * ORACLE_PER_IT, color=PALETTE["gray"], lw=0.5, ls=":")
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("oracle calls per fit")
        lo, hi = ax.get_ylim()
        ticks = [v for v in (-100, -10, -2, 0, 0.1, 1, 10, 100) if lo <= v <= hi]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{v:g}".replace("-", "−") for v in ticks])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[0].set_ylabel("held-out NLL − A@25\n(10$^{-3}$ nats/dim; symlog)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, fontsize=6.5, frameon=False)
    add_panel_labels(axes, x=-0.2)
    return save_figure(fig, _fig_dir(cfg) / f"fig_pilot_budget_{split}")


def fig_intervals(cfg, split, trajs, nb, specs):
    A = cfg["pilot"]["baseline_spec"]
    recA = R.load(cfg, split, A, trajs)
    style = apply_publication_style(FigureStyle(width_in=FULL, height_in=2.6))
    fig, (ax, ax9) = plt.subplots(1, 2, figsize=(style.width_in, style.height_in), layout="constrained",
                                  gridspec_kw=dict(width_ratios=[5, 1]))
    for i, s in enumerate(specs):
        color, _, mk = style_for_series(i + 1)
        rec = R.load(cfg, split, s, trajs)
        v, vb = R.values(rec, "nll"), R.values(recA, "nll")
        xs, ys, lo, hi = [], [], [], []
        for j in range(9):
            c = R.cluster_contrast(v, vb, trajs, (j,), nb)
            if c is None:
                continue
            xs.append(j + (i - (len(specs) - 1) / 2) * 0.12)
            ys.append(1e3 * c["estimate"])
            lo.append(1e3 * (c["estimate"] - c["ci95"][0]))
            hi.append(1e3 * (c["ci95"][1] - c["estimate"]))
        ax.errorbar(xs, ys, yerr=[lo, hi], color=color, ls="none", marker=mk, ms=3.5, capsize=1.5, label=LABELS.get(s, s))
        c = R.cluster_contrast(R.values(rec, "nll_j9_surrogate"), R.values(recA, "nll_j9_surrogate"), trajs, (9,), nb)
        if c is not None:
            ax9.errorbar([i * 0.12], [1e3 * c["estimate"]], yerr=[[1e3 * (c["estimate"] - c["ci95"][0])],
                                                               [1e3 * (c["ci95"][1] - c["estimate"])]],
                         color=color, ls="none", marker=mk, ms=3.5, capsize=1.5)
    ax.axhline(0, color=PALETTE["gray"], lw=0.7, ls=":")
    ax9.axhline(0, color=PALETTE["gray"], lw=0.7, ls=":")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xticks(range(9))
    ax.set_xlabel("interval j (exact held-out NLL)")
    ax.set_ylabel("held-out NLL − A@25\n(10$^{-3}$ nats/dim; symlog)")
    ax9.set_xticks([])
    ax9.set_xlabel("j9 surrogate")
    ax.legend(fontsize=6, loc="lower left", frameon=False)
    add_panel_labels([ax, ax9], x=-0.2, y=1.06)
    return save_figure(fig, _fig_dir(cfg) / f"fig_pilot_intervals_{split}")


def fig_bands(cfg, split, trajs, specs):
    Rr = int(cfg["bands"]["n_radial"])
    style = apply_publication_style(FigureStyle(width_in=FULL, height_in=2.5))
    fig, axes = plt.subplots(1, 3, figsize=(style.width_in, style.height_in), layout="constrained", sharey=True)
    for i, s in enumerate(specs):
        color, ls, mk = style_for_series(i)
        rec = R.load(cfg, split, s, trajs)
        for ax, (b, js) in zip(axes, (("early", (0, 1, 2)), ("mid", (3, 4, 5)), ("late", (6, 7, 8)))):
            rows = [np.asarray(r["band_ratio"]).reshape(-1, Rr).mean(0) for (n, j), r in rec.items()
                    if j in js and "band_ratio" in r]
            if rows:
                ax.plot(np.arange(Rr), np.mean(rows, 0), color=color, ls=ls, lw=1.0, label=LABELS.get(s, s))
            ax.set_title(f"{b}: j{js[0]}–j{js[-1]}", fontsize=7.5)
    for ax in axes:
        ax.axhline(1, color=PALETTE["gray"], lw=0.7, ls=":")
        ax.set_xlabel("radial band (low → high freq.)")
    axes[0].set_ylabel("variance / teacher's")
    axes[1].legend(fontsize=6, frameon=False, loc="lower right")
    add_panel_labels(axes, x=-0.18)
    return save_figure(fig, _fig_dir(cfg) / f"fig_pilot_bands_{split}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="exp6_dct_fisher")
    ap.add_argument("--split", default="val")
    ap.add_argument("--trajs", type=int, nargs="*", default=None)
    ap.add_argument("--selected", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {})
    c5 = C.cfg5(cfg)
    trajs = a.trajs if a.trajs else ([int(t) for t in cfg["pilot"]["confirm_trajs"]] if a.split == "test"
                                     else [n for n, _ in C5.split_seeds(c5, a.split)])
    nb = int(cfg["pilot"]["n_boot"])
    out = []
    if a.split == cfg["pilot"]["selection_split"]:
        out.append(fig_budget(cfg, a.split, trajs, nb))
    specs = [s for s in ([a.selected] if a.selected else []) + ["fisher:iso_h0p5@25", "mle:dct_k1", "mle:dct_k8"]
             if R.load(cfg, a.split, s, trajs)]
    out.append(fig_intervals(cfg, a.split, trajs, nb, specs))
    out.append(fig_bands(cfg, a.split, trajs, [cfg["pilot"]["baseline_spec"]] + ([a.selected] if a.selected else [])))
    for p in out:
        print(p[0])


if __name__ == "__main__":
    main()
