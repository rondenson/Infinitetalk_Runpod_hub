# Native Blackwell SM_120 base image (CUDA 12.8+, PyTorch 2.7+, SageAttention)
FROM wlsdml1114/engui_genai-base_blackwell:1.1 AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends wget curl ffmpeg && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "huggingface_hub[hf_transfer]" runpod websocket-client librosa

WORKDIR /

# Pin ComfyUI and required custom nodes to verified commits (Strategy A: keep modern transformers 5 + diffusers + hub 1.x)
RUN git clone https://github.com/comfyanonymous/ComfyUI.git && \
    cd /ComfyUI && git checkout 6fe8a34635f29664a0e2b12cc135c4426fe24dda && \
    pip install --no-cache-dir -r requirements.txt

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/kijai/ComfyUI-KJNodes && \
    cd ComfyUI-KJNodes && git checkout 2a64f592a9b27166642527dd42f759bc73431286 && \
    pip install --no-cache-dir -r requirements.txt

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite && \
    cd ComfyUI-VideoHelperSuite && git checkout 775ae691ecbab6a6d09a2c186f95d130cf8a10d3 && \
    pip install --no-cache-dir -r requirements.txt

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/kijai/ComfyUI-MelBandRoFormer && \
    cd ComfyUI-MelBandRoFormer && git checkout 92c86854e6654f4aacc97484471af95c98ea16d4 && \
    pip install --no-cache-dir -r requirements.txt

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/kijai/ComfyUI-WanVideoWrapper && \
    cd ComfyUI-WanVideoWrapper && git checkout a7439db30bed0c5b5fa437d77ae8a7bb220dfd00 && \
    pip install --no-cache-dir -r requirements.txt

# Apply vendored WanVideoWrapper PR #2056 (transformers 5 Wav2Vec2 hidden_states),
# 720p multi VRAM split_num=20 fix, and owned InfiniteTalkSpeakerMasks node (Issue #14)
COPY patches/wav2vec2.py /ComfyUI/custom_nodes/ComfyUI-WanVideoWrapper/multitalk/wav2vec2.py
COPY patches/multitalk_split_fix.py /tmp/multitalk_split_fix.py
RUN python /tmp/multitalk_split_fix.py && rm -f /tmp/multitalk_split_fix.py
COPY infinitetalk_masks.py /ComfyUI/custom_nodes/infinitetalk_masks.py

# Fail-fast build-time smoke test BEFORE downloading 31.8 GB of model weights
COPY I2V_single.json I2V_multi.json V2V_single.json V2V_multi.json handler.py entrypoint.sh smoke_test.py /
RUN python -m py_compile /handler.py && bash -n /entrypoint.sh && test "$(head -n 1 /entrypoint.sh)" = '#!/bin/bash'
RUN python /smoke_test.py && rm -f /smoke_test.py

# Download pre-baked InfiniteTalk + Wan 2.1 + MelBandRoFormer + Wav2Vec2 weights ($0 idle, no Network Volume)
RUN wget -q https://huggingface.co/Kijai/WanVideo_comfy_fp8_scaled/resolve/main/InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors -O /ComfyUI/models/diffusion_models/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors
RUN wget -q https://huggingface.co/Kijai/WanVideo_comfy_fp8_scaled/resolve/main/InfiniteTalk/Wan2_1-InfiniteTalk-Multi_fp8_e4m3fn_scaled_KJ.safetensors -O /ComfyUI/models/diffusion_models/Wan2_1-InfiniteTalk-Multi_fp8_e4m3fn_scaled_KJ.safetensors
RUN wget -q https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Wan2_1-I2V-14B-480P_fp8_e4m3fn.safetensors -O /ComfyUI/models/diffusion_models/Wan2_1-I2V-14B-480P_fp8_e4m3fn.safetensors
RUN wget -q https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors -O /ComfyUI/models/loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors
RUN wget -q https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Wan2_1_VAE_bf16.safetensors -O /ComfyUI/models/vae/Wan2_1_VAE_bf16.safetensors
RUN wget -q https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/umt5-xxl-enc-fp8_e4m3fn.safetensors -O /ComfyUI/models/text_encoders/umt5-xxl-enc-fp8_e4m3fn.safetensors
RUN wget -q https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors -O /ComfyUI/models/clip_vision/clip_vision_h.safetensors
RUN wget -q https://huggingface.co/Kijai/MelBandRoFormer_comfy/resolve/main/MelBandRoformer_fp16.safetensors -O /ComfyUI/models/diffusion_models/MelBandRoformer_fp16.safetensors
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('TencentGameMate/chinese-wav2vec2-base', local_dir='/ComfyUI/models/transformers/TencentGameMate/chinese-wav2vec2-base', ignore_patterns=['*.pt', '*.msgpack', '*.h5'])"

COPY . .
RUN chmod +x /entrypoint.sh

CMD ["/entrypoint.sh"]
