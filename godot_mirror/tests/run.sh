#!/usr/bin/env bash
# The mirror, end to end without a headset: recorded person -> private Monado -> Godot -> pose model.
# usage: godot_mirror/tests/run.sh CLIP [START_S] [SECONDS]     (needs ~/code/xrprobe on sayu)
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
probe=${XRPROBE:-$HOME/code/xrprobe}
clip=$1 start=${2:-0} seconds=${3:-20}
out=$repo/.cache/mirror/$(basename "$clip")-$(date +%H%M%S)
mkdir -p "$out"
ln -sfn "$probe/addons/xrprobe" "$repo/godot_mirror/addons/xrprobe"
cd "$repo"
timeout 60 godot --headless --path godot_mirror --import >/dev/null 2>&1 || true
for script in mannequin mirror tests/probe; do
    parse=$(timeout 30 godot --headless --path godot_mirror --xr-mode off --check-only --script "res://$script.gd" 2>&1 | grep -A2 'SCRIPT ERROR' || true)
    if [[ -n $parse ]]; then echo "$parse"; exit 1; fi
done
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$HOME/.cache/venvs/$(basename "$repo")}
CUDA_VISIBLE_DEVICES='' uv run --no-sync python -m validation.scripts.make_mirror_body \
    --clip "$clip" --start "$start" --seconds "$seconds" --out "$out/body.json"
port=$((20000 + RANDOM % 20000))
CUDA_VISIBLE_DEVICES='' uv run --no-sync python -m validation.scripts.run_live_capture_recorder \
    --estimator learned --port "$port" --output-dir "$out/session" --stop-after-client >"$out/sidecar.log" 2>&1 &
sidecar=$!
trap 'kill $sidecar 2>/dev/null || true' EXIT
code=0
# 90 Hz: the test compositor defaults to 20.
(cd "$probe" && env -u UV_PROJECT_ENVIRONMENT XRT_COMPOSITOR_NULL_FPS="${FPS:-90}" MIRROR_BODY="$out/body.json" uv run --no-sync xrprobe-run \
    --project "$repo/godot_mirror" --out "$out/run" --timeout 180 \
    --scenario "$repo/godot_mirror/tests/mirror_scenario.py" \
    -- res://tests/probe.tscn -- --port "$port") || code=$?
grep '\[learned\]' "$out/sidecar.log" | tail -1 || true
echo "result: $out/run/verdict.md (exit $code)"
exit $code
