"""Image pre-processing and mask post-processing shared by every SAM variant.

Both EfficientViT-SAM and EdgeSAM follow original SAM's recipe:

    1. resize so the LONGEST side equals ``encoder_size`` (aspect ratio preserved, PIL bilinear)
    2. normalize with ImageNet mean/std
    3. zero-pad bottom/right to a square ``encoder_size x encoder_size``

We use PIL for the resize on purpose: it is exactly what the PyTorch reference predictors
do (``to_pil_image`` -> ``resize``). The upstream ONNX demo script resizes a torch tensor
instead, which antialiases slightly differently -- a small, avoidable source of ONNX-vs-PyTorch
mismatch when we run the >0.99 IoU reproduction check.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

PIXEL_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
PIXEL_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def longest_side_shape(h: int, w: int, long_side: int) -> tuple[int, int]:
    """(new_h, new_w) after scaling so max(h, w) == long_side. Matches SAM's rounding."""
    scale = long_side * 1.0 / max(h, w)
    return int(h * scale + 0.5), int(w * scale + 0.5)


def preprocess_image(image_rgb: np.ndarray, encoder_size: int) -> np.ndarray:
    """HxWx3 uint8 RGB -> 1x3xSxS float32 tensor ready for the ONNX encoder."""
    if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(
            f"expected HxWx3 uint8 RGB, got {image_rgb.shape} {image_rgb.dtype}"
        )
    h, w = image_rgb.shape[:2]
    nh, nw = longest_side_shape(h, w, encoder_size)
    if (nh, nw) != (h, w):
        image_rgb = np.asarray(
            Image.fromarray(image_rgb).resize((nw, nh), Image.BILINEAR)
        )
    x = (image_rgb.astype(np.float32) - PIXEL_MEAN) / PIXEL_STD
    x = x.transpose(2, 0, 1)  # CHW
    out = np.zeros((1, 3, encoder_size, encoder_size), dtype=np.float32)
    out[0, :, :nh, :nw] = x
    return out


def postprocess_masks(
    low_res_logits: np.ndarray, original_size: tuple[int, int], prompt_size: int = 1024
) -> np.ndarray:
    """Upscale decoder logits (..., 256, 256) back to the original image size.

    Mirrors SAM / EfficientViT-SAM ``postprocess_masks``:
        256x256 -> prompt_size x prompt_size -> crop away the padding -> original HxW.
    Returns float logits with the same leading dims; threshold at 0 to get a binary mask.

    Uses OpenCV so the ONNX path doesn't need torch. INTER_LINEAR has the same half-pixel
    convention as ``F.interpolate(mode="bilinear", align_corners=False)``.
    """
    import cv2

    lead = low_res_logits.shape[:-2]
    low = np.array(low_res_logits, dtype=np.float32).reshape(
        -1, *low_res_logits.shape[-2:]
    )
    ih, iw = longest_side_shape(*original_size, prompt_size)
    h, w = original_size
    out = np.empty((len(low), h, w), dtype=np.float32)
    for i, logits in enumerate(low):
        x = cv2.resize(
            logits, (prompt_size, prompt_size), interpolation=cv2.INTER_LINEAR
        )
        out[i] = cv2.resize(x[:ih, :iw], (w, h), interpolation=cv2.INTER_LINEAR)
    return out.reshape(*lead, h, w)


def load_rgb(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))
