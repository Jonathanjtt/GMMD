#!/usr/bin/env bash
set -euo pipefail

M="python -m gmmd.experiments.pixel_jump_1000_1100"
C="--config exp7_pixel_jump_1000_1100"

$M $C inventory
$M $C banks --anchors 0 --pilot
$M $C fit --anchors 0
$M $C evaluate --anchors 0 --pilot
$M $C pilot-check

$M $C banks
$M $C fit
$M $C evaluate
$M $C diagnose
$M $C summarize-endpoint
$M $C continuation
$M $C audit
$M $C timing
$M $C report

