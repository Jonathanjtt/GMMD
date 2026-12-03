#!/usr/bin/env bash
set -euo pipefail

M=(python -m gmmd.experiments.pixel_jump_1000_1100 --config exp7_pixel_jump_1000_1100)
if (( $# )); then
    # Disjoint anchor workers: initialize once with ablate-inventory before starting them.
    "${M[@]}" ablate-banks --anchors "$@"
    "${M[@]}" ablate-fit --anchors "$@"
    "${M[@]}" ablate-evaluate --anchors "$@"
else
    "${M[@]}" ablate
fi
