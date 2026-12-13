#!/bin/bash
set -e

COMFY_EXTRA_ARGS="--use-sage-attention"
rm -f /tmp/disable_sageattn

echo "Running SageAttention GPU preflight..."
if ! python - <<'PY'
import torch
from sageattention import sageattn
q = torch.randn(1, 40, 256, 128, device="cuda", dtype=torch.float16)
k = torch.randn(1, 40, 256, 128, device="cuda", dtype=torch.float16)
v = torch.randn(1, 40, 256, 128, device="cuda", dtype=torch.float16)
out = sageattn(q, k, v, tensor_layout="HND", is_causal=False)
assert torch.isfinite(out).all(), "Non-finite sageattn output"
print("SageAttention preflight PASSED on", torch.cuda.get_device_name(0))
PY
then
    echo "WARNING: SageAttention preflight failed; falling back to sdpa"
    touch /tmp/disable_sageattn
    COMFY_EXTRA_ARGS=""
fi

echo "Starting ComfyUI in the background..."
python /ComfyUI/main.py --listen $COMFY_EXTRA_ARGS &
COMFY_PID=$!

echo "Waiting for ComfyUI to be ready..."
max_wait=120
wait_count=0
while [ $wait_count -lt $max_wait ]; do
    if ! kill -0 $COMFY_PID 2>/dev/null; then
        echo "Error: ComfyUI process exited prematurely"
        exit 1
    fi
    if curl -fsS --connect-timeout 1 --max-time 3 http://127.0.0.1:8188/object_info/MultiTalkModelLoader 2>/dev/null | grep -q MultiTalkModelLoader; then
        echo "ComfyUI is ready with WanVideoWrapper loaded!"
        break
    fi
    echo "Waiting for ComfyUI... ($wait_count/$max_wait)"
    sleep 2
    wait_count=$((wait_count + 2))
done

if [ $wait_count -ge $max_wait ]; then
    echo "Error: ComfyUI failed to become ready within $max_wait seconds"
    exit 1
fi

if ! curl -fsS --connect-timeout 1 --max-time 3 http://127.0.0.1:8188/object_info/InfiniteTalkSpeakerMasks 2>/dev/null | grep -q InfiniteTalkSpeakerMasks; then
    echo "Error: InfiniteTalkSpeakerMasks node not registered"
    exit 1
fi

echo "Starting the handler..."
exec python handler.py
