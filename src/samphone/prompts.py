"""Turning human prompts (a click, a box) into the tensors the SAM decoder consumes.

Contains two of the Phase 1 TODOs. Run ``pytest tests/test_todos.py -k "phase1_1 or phase1_2"`` to check them.
"""

from __future__ import annotations

import cv2
import numpy as np

from .preprocess import longest_side_shape

# SAM's point-label vocabulary (see segment_anything/modeling/prompt_encoder.py):
LABEL_PAD = -1  # "not a point" -- padding token
LABEL_NEGATIVE = 0  # background click
LABEL_POSITIVE = 1  # foreground click
LABEL_BOX_TOP_LEFT = 2
LABEL_BOX_BOTTOM_RIGHT = 3


def bbox_xywh_to_xyxy(bbox) -> np.ndarray:
    """COCO stores boxes as [x, y, width, height]; SAM wants [x0, y0, x1, y1]."""
    x, y, w, h = bbox
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def to_decoder_prompt(
    original_size: tuple[int, int],
    prompt_size: int,
    points: np.ndarray | None = None,
    point_labels: np.ndarray | None = None,
    box: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the ``point_coords`` / ``point_labels`` inputs of the exported SAM decoder.

    Args:
        original_size: (H, W) of the image the user clicked on.
        prompt_size: the decoder's coordinate frame (1024 for every model we use).
        points: (N, 2) array of (x, y) pixel coords in the ORIGINAL image, or None.
        point_labels: (N,) array of 1 (foreground) / 0 (background), or None.
        box: (4,) array [x0, y0, x1, y1] in ORIGINAL image pixels, or None.

    Returns:
        coords: float32 array of shape (1, M, 2)  -- batch of 1
        labels: float32 array of shape (1, M)

    ---------------------------------------------------------------------------------------
    Implements the prompt encoding. Three things must happen:

      (a) Coordinate rescaling. The decoder does not know the original image size; it
          assumes prompts live in the frame of the *resized* image whose longest side is
          ``prompt_size``. Scale x by new_w/old_w and y by new_h/old_h, where
          (new_h, new_w) = longest_side_shape(H, W, prompt_size).
          (Note: for EfficientViT-SAM-L0 the encoder sees a 512 image but prompts are
          still in the 1024 frame. Why does that work? Hint: what resolution is the
          image embedding, and what does the decoder's positional encoding normalize by?)

      (b) Boxes become two "points": the top-left corner with label 2 and the
          bottom-right corner with label 3. They are appended AFTER any clicks.

      (c) Padding point. When there is NO box, original SAM's prompt encoder appends one
          dummy point at (0, 0) with label -1 (see ``PromptEncoder._embed_points(pad=...)``).
          The exported ONNX decoders do not add it for you -- and the upstream EfficientViT
          ONNX demo forgets it. Without it, ONNX masks drift away from the PyTorch reference.

      Useful helpers in this repo: ``samphone.preprocess.longest_side_shape`` and the
      LABEL_* constants above. Raise ValueError if neither points nor box is given.
    ---------------------------------------------------------------------------------------
    """
    if points is None and box is None:
        raise ValueError("to_decoder_prompt needs points and/or a box")

    # (a) Rescale from the original image into the decoder's frame (longest side =
    # prompt_size). x and y scale separately because the resized shape is rounded.
    # L0's encoder sees 512 px, but the decoder's positional encoding normalizes by the
    # 1024 frame over the same 64x64 embedding, so prompts always live in 1024 (Q4).
    h, w = original_size
    new_h, new_w = longest_side_shape(h, w, prompt_size)
    scale = np.array([new_w / w, new_h / h], dtype=np.float32)  # (x, y)

    coords: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    if points is not None:  # clicks come first
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if point_labels is None:
            raise ValueError("point_labels is required when points are given")
        lbl = np.asarray(point_labels, dtype=np.float32).reshape(-1)
        if lbl.shape[0] != pts.shape[0]:
            raise ValueError(f"{pts.shape[0]} points but {lbl.shape[0]} point_labels")
        coords.append(pts * scale)
        labels.append(lbl)

    if box is not None:
        # (b) A box is two "points": top-left (label 2), bottom-right (label 3), after clicks.
        corners = np.asarray(box, dtype=np.float32).reshape(2, 2)
        coords.append(corners * scale)
        labels.append(
            np.array([LABEL_BOX_TOP_LEFT, LABEL_BOX_BOTTOM_RIGHT], dtype=np.float32)
        )
    else:
        # (c) No box: SAM's prompt encoder was trained with a padding point here
        # ((0, 0), label -1). The ONNX decoders don't add it, so we must.
        coords.append(np.zeros((1, 2), dtype=np.float32))
        labels.append(np.array([LABEL_PAD], dtype=np.float32))

    return (
        np.concatenate(coords)[None].astype(np.float32),
        np.concatenate(labels)[None].astype(np.float32),
    )


def center_point_from_mask(mask: np.ndarray) -> np.ndarray:
    """Pick the single "object center" click used for the 1-point accuracy protocol.

    Args:
        mask: HxW bool ground-truth mask (non-empty).
    Returns:
        (2,) int array (x, y) in image pixel coordinates.

    ---------------------------------------------------------------------------------------
    Implements the click simulator.

      The proposal says "one point at the object center". The naive choice -- the
      bounding-box center or the mask centroid -- can land OUTSIDE the object (think of a
      donut, a person with arms out, or the letter C). The standard interactive-segmentation
      protocol (used by EfficientViT-SAM's own eval, ``sam_eval_utils.Clicker``) instead picks
      the pixel *inside* the mask that is farthest from the mask boundary:

          1. zero-pad the mask by 1 pixel on every side (so the image border counts as
             boundary),
          2. run a Euclidean distance transform: cv2.distanceTransform(m.astype(np.uint8),
             cv2.DIST_L2, 0)  (or scipy.ndimage.distance_transform_edt),
          3. strip the padding, take the argmax, and convert (row, col) -> (x, y).

      Ties: take the first maximum in row-major order (what np.argmax gives you), so
      everyone's numbers are identical.

      Watch the axis order! NumPy indexes [row=y, col=x]; SAM wants (x, y).
    ---------------------------------------------------------------------------------------
    """
    m = np.asarray(mask).astype(bool)
    if m.ndim != 2 or not m.any():
        raise ValueError(f"expected a non-empty HxW mask, got shape {m.shape}")

    # Pad by one background pixel so the image border counts as boundary, then take
    # each pixel's distance to the nearest background pixel (same as upstream's
    # sam_eval_utils.Clicker).
    padded = np.pad(m, 1, mode="constant", constant_values=False).astype(np.uint8)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 0)[1:-1, 1:-1]

    # np.argmax returns the first maximum in row-major order, so ties break the same
    # way for everyone. NumPy indexes [row=y, col=x]; SAM wants (x, y).
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return np.array([x, y], dtype=np.int64)
