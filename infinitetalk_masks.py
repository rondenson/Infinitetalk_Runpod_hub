import json
import math
import torch
import torch.nn.functional as F


class InfiniteTalkSpeakerMasks:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "boxes_json": ("STRING", {"default": "null"}),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("masks",)
    FUNCTION = "make"
    CATEGORY = "InfiniteTalk"

    def make(self, image, boxes_json="null"):
        _, height, width, _ = image.shape
        boxes = json.loads(boxes_json) if boxes_json and boxes_json.strip() else None
        if boxes is None:
            # Default side-by-side 2-speaker layout with background margins + center gap
            boxes = [[0.03, 0.03, 0.48, 0.97], [0.52, 0.03, 0.97, 0.97]]
        if not isinstance(boxes, list) or len(boxes) != 2:
            raise ValueError("Expected two normalized xyxy boxes in audio order [speaker1, speaker2]")

        masks = torch.zeros((2, height, width), dtype=torch.bool)
        for idx, box in enumerate(boxes):
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError(f"Speaker {idx+1} box must have 4 coordinates [x0,y0,x1,y1]")
            x0, y0, x1, y1 = map(float, box)
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                raise ValueError(f"Invalid normalized box for speaker {idx+1}: {box}")
            y_a, y_b = math.floor(y0 * height), math.ceil(y1 * height)
            x_a, x_b = math.floor(x0 * width), math.ceil(x1 * width)
            if (y_b - y_a) < 16 or (x_b - x_a) < 16:
                raise ValueError(f"Speaker {idx+1} box too small after rasterization: {box}")
            masks[idx, y_a:y_b, x_a:x_b] = True

        if (masks[0] & masks[1]).any():
            raise ValueError("Speaker boxes overlap after rasterization")

        background = ~masks.any(dim=0)
        if not background.any():
            raise ValueError("Speaker boxes leave no background region")

        out = torch.cat((masks, background[None]), dim=0).float()  # [3, H, W]

        # Verify all 3 classes survive nearest-neighbor downsampling to Wan token grid (H//16, W//16)
        tok_h, tok_w = max(1, height // 16), max(1, width // 16)
        down = F.interpolate(out.unsqueeze(0), size=(tok_h, tok_w), mode="nearest").squeeze(0) > 0
        for c, label in enumerate(("speaker1", "speaker2", "background")):
            if not down[c].any():
                raise ValueError(f"Mask class '{label}' vanished after token-grid downsampling ({tok_h}x{tok_w})")

        return (out,)


NODE_CLASS_MAPPINGS = {"InfiniteTalkSpeakerMasks": InfiniteTalkSpeakerMasks}
NODE_DISPLAY_NAME_MAPPINGS = {"InfiniteTalkSpeakerMasks": "InfiniteTalk Speaker Masks"}
