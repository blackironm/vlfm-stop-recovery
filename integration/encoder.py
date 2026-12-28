"""Foreground pooling for the local Qwen2.5-VL visual tower. No text generation."""

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image

MODEL_METADATA = {
    "config.json": "7ed3eed5be6924cc800e8a5e53fc405c1aab1aaf36bad65c33403b36c56827f5",
    "model.safetensors.index.json": "c7dd78a4c6bea60b51332f1baf37b8f8124ecab2c35395a29a29825bf2619768",
    "preprocessor_config.json": "f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0",
}

MIN_PIXELS = 64 * 28**2
MAX_PIXELS = 160 * 28**2
MIN_MASK_WEIGHT = 0.20
MIN_FOREGROUND_TOKENS = 3


def region_crop(image, mask):
    rgb = np.asarray(image, dtype=np.uint8)
    fg = np.asarray(mask, dtype=bool)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or fg.shape != rgb.shape[:2] or fg.sum() < 96:
        raise ValueError("Unusable candidate RGB or mask")
    yy, xx = np.where(fg)
    w, h = int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1)
    if min(w, h) < 12:
        raise ValueError("Candidate mask is too thin")
    pad = max(8, round(0.10 * max(w, h)))
    x0, x1 = max(0, int(xx.min()) - pad), min(fg.shape[1], int(xx.max()) + 1 + pad)
    y0, y1 = max(0, int(yy.min()) - pad), min(fg.shape[0], int(yy.max()) + 1 + pad)
    return Image.fromarray(rgb[y0:y1, x0:x1]), Image.fromarray(
        fg[y0:y1, x0:x1].astype(np.uint8) * 255
    )


class RegionEncoder:
    def __init__(self, model, model_path):
        from transformers import AutoProcessor

        self.model = model
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS,
            local_files_only=True,
        )
        self.merge = int(model.config.vision_config.spatial_merge_size)
        self.patch = int(model.config.vision_config.patch_size)


class Encoder:
    def __init__(self):
        from transformers import Qwen2_5_VLForConditionalGeneration

        model_path = Path(os.environ["QWEN_MODEL_DIR"])
        for name, expected in MODEL_METADATA.items():
            if hashlib.sha256((model_path / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"unexpected Qwen metadata file {name}")
        torch.manual_seed(100)
        torch.set_num_threads(2)
        model = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path, torch_dtype="auto", device_map={"": "cpu"}, local_files_only=True
            )
            .eval()
            .requires_grad_(False)
        )
        visual = model.visual.to("cuda:0").eval()
        if str(visual.dtype) != "torch.bfloat16":
            raise RuntimeError("visual precision")
        w = SimpleNamespace(config=model.config, visual=visual, device=torch.device("cuda:0"))
        del model
        self.dim = 2048
        self.region = RegionEncoder(w, str(model_path))
        if (self.region.patch, self.region.merge) != (14, 2):
            raise RuntimeError("grid")

    def _empty(self):
        return dict(valid=False, fg_valid=False, reason=None)

    @torch.inference_mode()
    def encode(self, rgb, mask):
        """Accept raw RGB uint8 HxWx3 and a bool HxW mask. Pool valid foreground tokens into a CPU float16 vector."""
        row = self._empty()
        rgb, mask = np.asarray(rgb), np.asarray(mask)
        if (
            rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or mask.dtype != np.bool_
            or mask.shape != rgb.shape[:2]
            or not mask.size
        ):
            return dict(row, reason="invalid_rgb_or_boolean_mask")
        try:
            ok, packet = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                return dict(row, reason="jpeg95_encode_failed")
            decoded = cv2.imdecode(packet, cv2.IMREAD_ANYCOLOR)
            if decoded is None:
                return dict(row, reason="jpeg95_decode_failed")
            crop, crop_mask = region_crop(decoded, mask)
            # Infer the exact crop origin from the first positive row/column,
            # so padded and image-clipped crops use the deployed geometry.
            yy, xx = np.nonzero(mask)
            ry, rx = np.nonzero(np.asarray(crop_mask))
            x0, y0 = int(xx.min() - rx.min()), int(yy.min() - ry.min())
            row["crop_xyxy"] = [x0, y0, x0 + crop.width, y0 + crop.height]
            row["crop_hw"] = [crop.height, crop.width]
            if min(crop.size) < 28 or max(crop.size) / min(crop.size) > 200:
                return dict(row, reason="incompatible frozen region crop")
            packed = self.region.processor.image_processor(images=[crop], return_tensors="pt")
        except (ValueError, cv2.error) as exc:
            return dict(row, reason=str(exc))

        grid = packed["image_grid_thw"]
        ((time, height, width),) = grid.tolist()
        patch, merge = self.region.patch, self.region.merge
        if time != 1 or height % merge or width % merge:
            raise ValueError("Unexpected Qwen visual grid")
        h, w = height // merge, width // merge
        row["grid_hw"] = [h, w]
        # Identical resize and pixel coverage rule to the frozen RegionEncoder.
        resized = np.asarray(
            crop_mask.resize((width * patch, height * patch), Image.Resampling.BILINEAR)
        )
        coverage = (
            resized.reshape(h, patch * merge, w, patch * merge).mean(axis=(1, 3)).ravel() / 255
        )
        keep = torch.as_tensor(coverage >= MIN_MASK_WEIGHT)

        # Exactly one call, before foreground selection. No language generation.
        model = self.region.model
        all_tokens = (
            model.visual(
                packed["pixel_values"].to(device=model.device, dtype=model.visual.dtype),
                grid_thw=grid.to(model.device),
            )
            .float()
            .cpu()
        )
        if tuple(all_tokens.shape) != (h * w, self.dim):
            raise ValueError("Qwen merged visual output does not match the crop token grid")

        fg = all_tokens[keep]
        if len(fg) < MIN_FOREGROUND_TOKENS:
            return dict(row, reason="insufficient_foreground_tokens")
        row.update(valid=True, fg_valid=True, fg_mean=fg.mean(0).half(), fg_count=len(fg))
        return row
