#!/usr/bin/env python3
"""Build-time CPU smoke test: runs BEFORE the 31.8 GB model downloads so any import,
validation, wav2vec2 hidden_states, mask, T5 tokenizer, or ffmpeg defect fails in <90s."""
import asyncio
import functools
import importlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import traceback
import wave
from pathlib import Path

os.chdir("/ComfyUI")
sys.path.insert(0, "/ComfyUI")
sys.argv = ["main.py", "--cpu", "--disable-assets"]

STUBS = [
    "/ComfyUI/models/diffusion_models/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors",
    "/ComfyUI/models/diffusion_models/Wan2_1-InfiniteTalk-Multi_fp8_e4m3fn_scaled_KJ.safetensors",
    "/ComfyUI/models/diffusion_models/Wan2_1-I2V-14B-480P_fp8_e4m3fn.safetensors",
    "/ComfyUI/models/diffusion_models/MelBandRoformer_fp16.safetensors",
    "/ComfyUI/models/loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
    "/ComfyUI/models/vae/Wan2_1_VAE_bf16.safetensors",
    "/ComfyUI/models/text_encoders/umt5-xxl-enc-fp8_e4m3fn.safetensors",
    "/ComfyUI/models/clip_vision/clip_vision_h.safetensors",
]


def run():
    # 0. Verify system binaries & CUDA/Blackwell PyTorch prereqs
    for tool in ("ffmpeg", "ffprobe", "wget", "curl"):
        assert shutil.which(tool), f"Missing binary on PATH: {tool}"

    import torch
    import transformers
    import diffusers
    import huggingface_hub
    import sageattention

    print(
        f"Versions: torch={torch.__version__} transformers={transformers.__version__} "
        f"diffusers={diffusers.__version__} hub={huggingface_hub.__version__}",
        flush=True,
    )
    assert hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"), "fp16_fast requires torch>=2.7"
    arch_flags = torch._C._cuda_getArchFlags()
    assert "sm_120" in arch_flags, f"torch build lacks SM_120: {arch_flags}"

    # Verify multitalk.py split_num=20 patch applied
    mt_py = Path("/ComfyUI/custom_nodes/ComfyUI-WanVideoWrapper/multitalk/multitalk.py").read_text(encoding="utf-8")
    assert "split_num=20" in mt_py, "multitalk.py split_num=20 patch missing!"

    # Create zero-byte model stubs so ComfyUI filename combos validate cleanly before wgets
    for s in STUBS:
        Path(s).parent.mkdir(parents=True, exist_ok=True)
        Path(s).touch()

    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes
    import server
    import execution
    import folder_paths

    # 1. Load ALL custom nodes and fail on ANY import error
    root = Path("/ComfyUI/custom_nodes")
    expected = {
        (root / name).resolve()
        for name in (
            "ComfyUI-KJNodes",
            "ComfyUI-VideoHelperSuite",
            "ComfyUI-MelBandRoFormer",
            "ComfyUI-WanVideoWrapper",
            "infinitetalk_masks.py",
        )
    }

    loaded = {}
    orig_load = nodes.load_custom_node

    @functools.wraps(orig_load)
    def tracked(module_path, *args, **kwargs):
        p = Path(module_path).resolve()
        res = orig_load(module_path, *args, **kwargs)
        if inspect.isawaitable(res):
            async def _wrap():
                v = await res
                loaded[p] = bool(v)
                return v
            return _wrap()
        loaded[p] = bool(res)
        return res

    nodes.load_custom_node = tracked

    from app.assets.manager import default_asset_manager

    async def _init():
        server.PromptServer(asyncio.get_running_loop(), default_asset_manager())
        res = nodes.init_extra_nodes(init_custom_nodes=True, init_api_nodes=False)
        if inspect.isawaitable(res):
            await res

    asyncio.run(_init())
    failed = sorted(str(p) for p in expected if not loaded.get(p))
    assert not failed, f"Custom nodes failed or skipped: {failed}"

    # 2. Verify every class_type in all 4 workflows is registered
    M = nodes.NODE_CLASS_MAPPINGS
    wfs = {}
    for name in ("I2V_single.json", "I2V_multi.json", "V2V_single.json", "V2V_multi.json"):
        wf = json.loads(Path("/" + name).read_text(encoding="utf-8"))
        missing = sorted({nd["class_type"] for nd in wf.values()} - set(M))
        assert not missing, f"{name} has unregistered node classes: {missing}"
        assert wf["131"]["inputs"]["save_metadata"] is False, f"{name} save_metadata must be False"
        if "multi" in name:
            assert wf["194"]["inputs"].get("ref_target_masks") == ["900", 0], f"{name} missing ref_target_masks"
        else:
            assert "ref_target_masks" not in wf["194"]["inputs"], f"{name} must not set ref_target_masks"
        wfs[name] = wf

    # 3. Run ComfyUI's own prompt validator on I2V_single & I2V_multi with staged fixtures
    from PIL import Image
    import numpy as np

    inp = Path(folder_paths.get_input_directory())
    inp.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (128, 128, 128)).save(inp / "smoke.png")
    sr = 16000
    pcm = (0.3 * np.sin(2 * np.pi * 220 * np.arange(sr * 2) / sr)).astype(np.float32)
    with wave.open(str(inp / "smoke.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((pcm * 32767).astype("<i2").tobytes())

    for name in ("I2V_single.json", "I2V_multi.json"):
        wf = json.loads(json.dumps(wfs[name]))
        wf["284"]["inputs"]["image"] = "smoke.png"
        wf["125"]["inputs"]["audio"] = "smoke.wav"
        if "307" in wf:
            wf["307"]["inputs"]["audio"] = "smoke.wav"
        sig_n = len(inspect.signature(execution.validate_prompt).parameters)
        async def _val():
            res = execution.validate_prompt(*(("smoke", wf, None) if sig_n == 3 else (wf,)))
            return await res if inspect.isawaitable(res) else res
        vr = asyncio.run(_val())
        assert vr[0], f"{name} ComfyUI validation failed: {json.dumps(vr[1:], default=str)[:3000]}"
        # Validate v7 optimized graphs (480p swap=0 + 720p + clean_speech MelBandRoFormer bypass)
        import handler as _hmod
        for _w, _h, _exp_swap in ((480, 832, 0), (720, 1280, 10 if "single" in name else 20)):
            wf_v7 = json.loads(json.dumps(wf))
            _m = _hmod.apply_v7_optimizations(wf_v7, {"clean_speech": True}, _w, _h, "multi" if "multi" in name else "single")
            assert _m["blocks_to_swap"] == _exp_swap, (name, _w, _h, _m)
            assert not any(nd.get("class_type", "").startswith("MelBandRoFormer") for nd in wf_v7.values()), name
            if _exp_swap == 0:
                assert "134" not in wf_v7 and "block_swap_args" not in wf_v7["122"]["inputs"]
            else:
                assert wf_v7["134"]["inputs"]["blocks_to_swap"] == _exp_swap
            async def _val_v7():
                res = execution.validate_prompt(*(("smoke_v7", wf_v7, None) if sig_n == 3 else (wf_v7,)))
                return await res if inspect.isawaitable(res) else res
            vr_v7 = asyncio.run(_val_v7())
            assert vr_v7[0], f"{name} v7 ({_w}x{_h}) validation failed: {json.dumps(vr_v7[1:], default=str)[:3000]}"

    # 4. Execute patched WanVideoWrapper multitalk/wav2vec2.py forward on transformers 5
    embed_node = M["MultiTalkWav2VecEmbeds"]
    pkg = importlib.import_module(embed_node.__module__).__package__
    wav_mod = importlib.import_module(".wav2vec2", pkg)
    assert hasattr(wav_mod, "_encode_recording_hidden_states"), "PR #2056 not active in multitalk/wav2vec2.py"
    from transformers import Wav2Vec2Config

    cfg = Wav2Vec2Config(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8, 8, 8),
        conv_stride=(5, 4, 4),
        conv_kernel=(10, 8, 8),
        num_conv_pos_embeddings=8,
        num_conv_pos_embedding_groups=2,
        layerdrop=0.0,
        apply_spec_augment=False,
    )
    cfg._attn_implementation = "eager"
    model = wav_mod.Wav2Vec2Model(cfg).cpu().eval()
    with torch.inference_mode():
        out = model(torch.randn(1, 16000), seq_len=12, output_hidden_states=True, return_dict=True)
        assert out.hidden_states is not None and len(out.hidden_states) == cfg.num_hidden_layers + 1
        emb = torch.stack(out.hidden_states[1:], dim=1).squeeze(0)
        assert emb.ndim == 3 and emb.shape[0] == 2 and emb.shape[2] == cfg.hidden_size and torch.isfinite(emb).all()

    # 5. Execute InfiniteTalkSpeakerMasks on 720p portrait & landscape
    mask_node = M["InfiniteTalkSpeakerMasks"]()
    for h, w in ((720, 1280), (1280, 720)):
        (mk,) = mask_node.make(torch.zeros(1, h, w, 3), "null")
        assert mk.shape == (3, h, w) and mk.dtype == torch.float32, (mk.shape, mk.dtype)

    # 6. Verify bundled T5 tokenizer loads cleanly under transformers 5 (node 241)
    from transformers import AutoTokenizer
    t5_dir = Path("/ComfyUI/custom_nodes/ComfyUI-WanVideoWrapper/configs/T5_tokenizer")
    assert t5_dir.is_dir(), f"Missing T5_tokenizer dir: {t5_dir}"
    ids = AutoTokenizer.from_pretrained(str(t5_dir))("a woman is talking", return_tensors="pt").input_ids
    assert ids.shape[1] > 3, f"Unexpected T5 token output: {ids}"

    # 7. Clean up stubs & smoke fixtures
    for s in STUBS:
        Path(s).unlink(missing_ok=True)
    for f in (inp / "smoke.png", inp / "smoke.wav"):
        f.unlink(missing_ok=True)

    print("ALL BUILD-TIME SMOKE CHECKS PASSED", flush=True)


if __name__ == "__main__":
    try:
        run()
        os._exit(0)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
