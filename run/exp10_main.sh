#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export GMMD_DATA_DIR=${GMMD_DATA_DIR:-/home/juntingwu/.gmmd/data}
export PYTHONUNBUFFERED=1
OUT=outputs/exp10_pixel_late400_k1
M="python -m gmmd.exp10.run"
[[ -f "$OUT/PILOT_GATE.json" ]] || { echo "missing pilot gate"; exit 1; }
python - <<'PY'
import json
p=json.load(open("outputs/exp10_pixel_late400_k1/PILOT_GATE.json"))
if not p["passed"]: raise SystemExit("pilot gate failed; main collection is stopped")
print(p["selected"])
PY
echo "Main runner is gated. Run anchors/banks/stats with --main in four disjoint ID shards, then train --main using the selected alpha."
