"""Command-line stages for the late-400 K=1 DCT student experiment."""

from __future__ import annotations

import argparse

from gmmd.exp10 import common as C


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("stage", choices=["inventory", "anchors", "banks", "stats", "train", "evaluate", "gate",
                                      "prepare-full", "audit-full", "train-full-noval", "finalize-full"])
    ap.add_argument("--config", default="exp10_pixel_late400_k1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", choices=C.SPLITS)
    ap.add_argument("--ids", type=int, nargs="*")
    ap.add_argument("--intervals", type=int, nargs="*")
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--tag")
    ap.add_argument("--main", action="store_true", help="use the full split/ten-interval training protocol")
    a = ap.parse_args(argv)
    c = C.cfg(a.config); C.validate(c)
    if a.stage == "prepare-full":
        from gmmd.exp10.full_run import prepare
        prepare(c)
    elif a.stage == "audit-full":
        from gmmd.exp10.full_run import audit
        audit(c)
    elif a.stage == "train-full-noval":
        from gmmd.exp10.train import train_full_noval
        train_full_noval(c, a.device)
    elif a.stage == "finalize-full":
        from gmmd.exp10.full_run import finalize
        finalize(c)
    elif a.stage == "inventory":
        from gmmd.exp10.data import stage_inventory
        stage_inventory(c, a.device)
    elif a.stage in ("anchors", "banks", "stats"):
        if not a.split: ap.error(f"{a.stage} requires --split")
        ids = a.ids if a.ids is not None else C.split_ids(c, a.split, pilot=not a.main)
        from gmmd.exp10 import data
        if a.stage == "anchors": data.stage_anchors(c, a.split, ids, a.device)
        elif a.stage == "banks": data.stage_banks(c, a.split, ids, a.intervals or [], a.device)
        else: data.stage_stats(c, a.split, ids, a.intervals or [], a.device)
    elif a.stage == "train":
        if a.alpha is None: ap.error("train requires --alpha")
        from gmmd.exp10.train import train
        train(c, a.alpha, pilot=not a.main, device=a.device)
    elif a.stage == "evaluate":
        if not a.tag: ap.error("evaluate requires --tag")
        from gmmd.exp10.evaluate import evaluate_tag
        evaluate_tag(c, a.tag, pilot=not a.main, device=a.device)
    else:
        from gmmd.exp10.evaluate import pilot_gate
        result = pilot_gate(c, a.device)
        print(result)


if __name__ == "__main__":
    main()
