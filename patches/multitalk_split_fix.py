import pathlib

p = pathlib.Path("/ComfyUI/custom_nodes/ComfyUI-WanVideoWrapper/multitalk/multitalk.py")
src = p.read_text(encoding="utf-8")
old = "def get_attn_map_with_target(visual_q, ref_k, shape, ref_target_masks=None, split_num=2):"
new = "def get_attn_map_with_target(visual_q, ref_k, shape, ref_target_masks=None, split_num=20):"
assert old in src, "Expected get_attn_map_with_target signature not found"
src = src.replace(old, new, 1)
p.write_text(src, encoding="utf-8")
print("PATCHED multitalk.py split_num=2 -> split_num=20")
