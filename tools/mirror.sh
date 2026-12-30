#!/usr/bin/env bash
# Stand in front of a mirror in the headset: starts the pose model and the mirror scene, and stops both
# together. Connect the headset first (sayu: wivrn.service running and the headset connected).
# Ctrl+C or closing the window ends it. usage: tools/mirror.sh
# VRHP_FEET=wide stands wider, =quick faster steps, =before the feet S saw on 2026-12-29.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
model=${VRHP_LEARNED_MODEL:-.cache/runtime/live.onnx}
[[ -f $model ]] || { echo "no pose model at $repo/$model (see validation/sprint/RUNTIME.md)"; exit 1; }
if [[ -z ${XR_RUNTIME_JSON:-} ]]; then
    # Use the runtime of the headset service, whatever this shell's default is.
    runtime=$(systemctl --user show wivrn.service -p Environment --value 2>/dev/null | tr ' ' '\n' | sed -n 's/^XR_RUNTIME_JSON=//p')
    [[ -z $runtime ]] || export XR_RUNTIME_JSON=$runtime
fi
if [[ ${XR_RUNTIME_JSON:-} == *wivrn* ]] && ! systemctl --user -q is-active wivrn.service; then
    echo "wivrn.service is not running: start VR and connect the headset first"
    exit 1
fi
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$HOME/.cache/venvs/$(basename "$repo")}
[[ -d $UV_PROJECT_ENVIRONMENT ]] || export UV_PROJECT_ENVIRONMENT=$HOME/.cache/venvs/godot-vr-humanoid-pose-feet
out=$repo/.cache/mirror-sessions/$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"
echo "model=$model feet=${VRHP_FEET:-calm}" >"$out/run.txt"
port=$((20000 + RANDOM % 20000))
CUDA_VISIBLE_DEVICES='' uv run --no-sync python -m validation.scripts.run_live_capture_recorder \
    --estimator learned --port "$port" --output-dir "$out" >"$out/model.log" 2>&1 &
sidecar=$!
trap 'kill $sidecar 2>/dev/null || true; wait $sidecar 2>/dev/null || true' EXIT
sleep 1
kill -0 $sidecar 2>/dev/null || { echo "the pose model did not start:"; tail -5 "$out/model.log"; exit 1; }
godot --headless --path godot_mirror --import >/dev/null 2>&1 || true
code=0
godot --path godot_mirror -- --port "$port" || code=$?
grep '\[learned\]' "$out/model.log" | tail -1 || true
echo "log: $out"
exit $code
