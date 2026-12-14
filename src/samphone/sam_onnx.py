"""ONNX Runtime SAM runner (encoder + decoder) shared by every model variant.

The same class runs the official EfficientViT-SAM exports, EdgeSAM, and -- in Phase 2 --
every compressed variant (pass ``encoder_path`` / ``decoder_path`` overrides).

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SamModelSpec, get_spec
from .preprocess import postprocess_masks, preprocess_image
from .prompts import to_decoder_prompt


def select_mask(masks: np.ndarray, scores: np.ndarray, multimask: bool = True) -> int:
    """Choose which of the decoder's candidate masks to keep for ONE prompt.

    Args:
        masks: (C, H, W) candidate masks (logits) for a single prompt.
        scores: (C,) the decoder's quality score for each candidate: predicted IoU for
            EfficientViT-SAM, a stability score for EdgeSAM.
        multimask: True  -> the prompt is ambiguous; choose among the multimask outputs.
                   False -> use the dedicated single-mask output.
    Returns:
        index into the C axis of the mask to keep.

    ---------------------------------------------------------------------------------------
    Implements SAM's mask-selection convention.

      SAM's mask decoder always predicts C = 4 masks from 4 "mask tokens":
        - token 0  : the single-mask output. Original SAM trains it only on several
                     prompts at once (e.g. multiple clicks).
        - tokens 1-3: three multimask outputs, which original SAM trains on a single
                     prompt, whether that is a click or a box. In L0 they usually run
                     small to large (roughly sub-part / part / whole).
      EfficientViT-SAM's released trainer differs: it picks token 0 or tokens 1-3 at
      random, whatever the prompt.

      Rules to implement:
        * C == 4 and multimask      -> argmax of scores over indices 1..3 (return the index
                                       in the ORIGINAL 0..3 numbering!)
        * C == 4 and not multimask  -> 0
        * C == 1                    -> 0. The decoder was exported with
                                       ``return_single_mask=True`` and already chose for us.
                                       (The official EfficientViT-SAM-L0 decoder on HF is
                                       exported this way -- check its output shape!)
        * anything else             -> raise ValueError

      Our accuracy protocol uses multimask=True for BOTH point and box prompts, matching
      EfficientViT-SAM's own eval script (eval_efficientvit_sam_model.py). Our mIoU is
      still not the paper's COCO mAP, so don't compare the two.

      Think about (write your answer in the notebook): the exported single-mask L0 decoder
      takes argmax over ALL 4 tokens. Why can that give a different mask than our
      multimask rule, and which one should Phase 2 quantize and benchmark?
    ---------------------------------------------------------------------------------------
    """
    c = masks.shape[0]
    if scores.shape[0] != c:
        raise ValueError(f"{c} candidate masks but {scores.shape[0]} scores")
    if c == 1:
        # Exported with return_single_mask=True: the decoder already chose (the
        # official L0 decoder takes argmax over all 4 tokens internally).
        return 0
    if c == 4:
        if not multimask:
            return 0  # the dedicated single-mask token
        # Best of the multimask tokens 1-3. argmax over scores[1:] is a position
        # in that slice, so add 1 to get back to the 0..3 token numbering.
        return 1 + int(np.argmax(scores[1:]))
    raise ValueError(f"expected 1 or 4 candidate masks, got {c}")


SCORE_RULES = ("model", "stability")


def stability_score(
    mask_logits: np.ndarray, threshold: float = 0.0, offset: float = 1.0
) -> np.ndarray:
    """SAM's stability score for each candidate mask: (C, H, W) logits -> (C,) scores.

    |logits > threshold + offset| / |logits > threshold - offset|: the share of the mask
    that survives nudging the cutoff up and down. Crisp masks score near 1. This is the
    score EdgeSAM's released decoder returns. Here it lets EfficientViT-SAM's candidates be
    ranked by the same rule. A candidate with no
    pixels above the lower cutoff scores 0.
    """
    hi = np.count_nonzero(mask_logits > threshold + offset, axis=(-2, -1))
    lo = np.count_nonzero(mask_logits > threshold - offset, axis=(-2, -1))
    return np.where(lo > 0, hi / np.maximum(lo, 1), 0.0).astype(np.float32)


@dataclass
class ImageState:
    """What the encoder produces for one image; reused for every click on it."""

    embeddings: np.ndarray
    original_size: tuple[int, int]


class OnnxSam:
    """Two ORT sessions (encoder, decoder) + the pre/post-processing glue."""

    def __init__(
        self,
        spec: SamModelSpec | str,
        encoder_path: str | Path | None = None,
        decoder_path: str | Path | None = None,
        session_options=None,
        providers: list[str] | None = None,
        variant: str = "fp32",
        score: str = "model",
    ):
        """Open the encoder and decoder sessions for one model variant.

        Args:
            spec: a key of ``config.MODELS`` (e.g. "evit-sam-l0"), or a SamModelSpec.
            encoder_path / decoder_path: your own .onnx files. Either one left as None uses
                the official file, downloaded on first use.
            session_options: defaults to the phone profile (4 threads, no graph opt). Accuracy
                runs pass faster options, since threads don't affect accuracy.
            providers: ORT execution providers, CPU by default.
            variant: a label for results.csv. It does not change which files are loaded.
            score: how candidates are ranked before selection. "model" (default) uses the
                decoder's own score output (predicted IoU for L0, stability for EdgeSAM);
                "stability" recomputes SAM's stability score from the mask logits.
        """
        import onnxruntime as ort

        self.spec = get_spec(spec) if isinstance(spec, str) else spec
        if encoder_path is None or decoder_path is None:
            from .download import fetch_onnx

            enc, dec = fetch_onnx(self.spec)
            encoder_path = encoder_path or enc
            decoder_path = decoder_path or dec
        self.encoder_path, self.decoder_path = Path(encoder_path), Path(decoder_path)
        self.variant = variant
        if score not in SCORE_RULES:
            raise ValueError(f"score must be one of {SCORE_RULES}, got {score!r}")
        self.score = score
        providers = providers or ["CPUExecutionProvider"]

        if session_options is None:
            from .profile import PhoneProfile

            session_options = PhoneProfile().session_options()
        self.encoder = ort.InferenceSession(
            str(self.encoder_path), session_options, providers=providers
        )
        self.decoder = ort.InferenceSession(
            str(self.decoder_path), session_options, providers=providers
        )
        self.encoder_input = self.encoder.get_inputs()[0].name
        # Fail now, not mid-evaluation, if the output names are wrong. We always bind by name,
        # because EdgeSAM and L0 return masks and scores in opposite orders.
        out_names = [o.name for o in self.decoder.get_outputs()]
        for needed in (self.spec.mask_output, self.spec.score_output):
            if needed not in out_names:
                raise ValueError(
                    f"decoder outputs {out_names} missing '{needed}' (check SamModelSpec)"
                )
        self._state: ImageState | None = None

    @property
    def name(self) -> str:
        return f"{self.spec.name}/{self.variant}"

    # ---- encoder -------------------------------------------------------------------
    def encoder_feed(self, image_rgb: np.ndarray) -> dict[str, np.ndarray]:
        """The encoder's input dict. Separate from set_image so benchmarks can time run() alone."""
        return {self.encoder_input: preprocess_image(image_rgb, self.spec.encoder_size)}

    def set_image(self, image_rgb: np.ndarray) -> ImageState:
        """Run the slow encoder once and cache the result for every later click on this image.

        Args:
            image_rgb: HxWx3 uint8 RGB at its original resolution.
        Returns:
            The cached ImageState: the 1x256x64x64 embedding plus the original (H, W), which
            is needed to map prompts in and masks back out.
        """
        emb = self.encoder.run(None, self.encoder_feed(image_rgb))[0]
        self._state = ImageState(
            embeddings=emb, original_size=tuple(image_rgb.shape[:2])
        )
        return self._state

    # ---- decoder -------------------------------------------------------------------
    def decoder_feed(
        self, state: ImageState, points=None, point_labels=None, box=None
    ) -> dict[str, np.ndarray]:
        """The decoder's input dict for one object.

        Args:
            state: what set_image returned.
            points, point_labels, box: the prompt, in ORIGINAL image pixels. to_decoder_prompt
                converts it to the decoder's coordinate frame.
        """
        coords, labels = to_decoder_prompt(
            state.original_size, self.spec.prompt_size, points, point_labels, box
        )
        return {
            "image_embeddings": state.embeddings,
            "point_coords": coords.astype(np.float32),
            "point_labels": labels.astype(np.float32),
        }

    def predict(
        self,
        points: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        box: np.ndarray | None = None,
        multimask: bool = True,
        state: ImageState | None = None,
        return_all: bool = False,
    ):
        """Segment one object. Returns a HxW bool mask (or a dict with extras if return_all)."""
        state = state or self._state
        if state is None:
            raise RuntimeError("call set_image() first")
        # 1. Turn the prompt into decoder inputs. The image embedding is reused, not recomputed.
        feed = self.decoder_feed(state, points, point_labels, box)
        # 2. Run the decoder, keying its outputs by name.
        outs = dict(
            zip(
                [o.name for o in self.decoder.get_outputs()],
                self.decoder.run(None, feed),
            )
        )
        low_res = outs[self.spec.mask_output][0]  # (C, 256, 256)
        scores = outs[self.spec.score_output][0]  # (C,)
        if self.score == "stability":
            scores = stability_score(low_res)
        # 3. Keep one candidate (C is 4, or 1 if the export already chose).
        idx = select_mask(low_res, scores, multimask)
        # 4. Upscale to the original image size. Logit > 0 means "object".
        logits = postprocess_masks(
            low_res[idx], state.original_size, self.spec.prompt_size
        )
        mask = logits > 0.0
        if return_all:
            return {
                "mask": mask,
                "logits": logits,
                "score": float(scores[idx]),
                "index": int(idx),
                "n_candidates": int(low_res.shape[0]),
                "low_res": low_res,
                "scores": scores,
            }
        return mask
