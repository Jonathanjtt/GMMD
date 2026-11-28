"""exp6 driver.

    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.run fit  --variant dct_h0p5 --split val
    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.run eval --split val --specs ibw:frozen@25 fisher:dct_h0p5@25 mle:dct_k8
    python -m gmmd.exp6.run report --split val          (CPU; aggregates evals, cluster bootstrap)

Other entry points: ``python -m gmmd.exp6.calibrate`` (Stage 0 GPU checks), ``python -m gmmd.exp6.screen``.
"""

from __future__ import annotations

import argparse

from gmmd.config import load_config, parse_overrides


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["fit", "eval", "report", "gates", "posthoc"])
    ap.add_argument("--config", default="exp6_dct_fisher")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--variant", default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--trajs", type=int, nargs="*", default=None)
    ap.add_argument("--intervals", type=int, nargs="*", default=None)
    ap.add_argument("--specs", nargs="*", default=[])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--iterations", type=int, default=None, help="fit: stop at this many iterations (<= the variant's)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, parse_overrides(a.set))
    if a.stage == "fit":
        from gmmd.exp6.fitting import stage_fit
        stage_fit(cfg, a)
    elif a.stage == "eval":
        from gmmd.exp6.evaluate import stage_eval
        stage_eval(cfg, a)
    elif a.stage == "report":
        from gmmd.exp6.report import stage_report
        stage_report(cfg, a)
    elif a.stage == "gates":
        from gmmd.exp6.report import stage_gates
        stage_gates(cfg, a)
    else:
        from gmmd.exp6.report import stage_posthoc
        stage_posthoc(cfg, a)


if __name__ == "__main__":
    main()
