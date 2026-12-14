"""PyTorch FP32 reference for EfficientViT-SAM, plus ONNX (re-)export helpers.

The reference is what every ONNX variant is checked against ("mask IoU > 0.99 vs PyTorch").
It must not call our preprocessing, prompt encoding, mask selection or postprocessing: it
uses upstream's version of each, so a bug in ours shows up as a mismatch.
"""

from __future__ import annotations

import importlib
import sys
import types
import warnings
from pathlib import Path

import numpy as np

from .config import SamModelSpec, get_spec


def _install_import_stubs_if_missing() -> None:
    """Let efficientvit import on any machine. Stubs are only installed for missing modules."""
    try:
        import onnxsim  # noqa: F401  (imported by efficientvit.apps.utils.export; unused for SAM)
    except ImportError:
        stub = types.ModuleType("onnxsim")

        def simplify(*_a, **_k):
            raise RuntimeError("onnxsim is not installed (uv sync --group torch)")

        stub.simplify = simplify
        sys.modules["onnxsim"] = stub
    _install_triton_stub_if_missing()


def _install_triton_stub_if_missing() -> None:
    """efficientvit imports ``triton`` at module load for an RMSNorm kernel SAM never uses.

    Triton ships with CUDA builds of PyTorch on Linux (Colab), but not on macOS/Windows.
    If it's missing we pre-register a stand-in for efficientvit's ``triton_rms_norm`` module
    (NOT for triton itself -- torch inspects that). Using the kernel would raise loudly.
    """
    try:
        import triton  # noqa: F401

        return
    except ImportError:
        pass

    class TritonRMSNorm2dFunc:  # noqa: D401 - placeholder with the same name
        @staticmethod
        def apply(*_a, **_k):
            raise RuntimeError(
                "Triton is not installed; TritonRMSNorm2d is unavailable on this machine."
            )

    stub = types.ModuleType("efficientvit.models.nn.triton_rms_norm")
    stub.TritonRMSNorm2dFunc = TritonRMSNorm2dFunc
    stub.__all__ = ["TritonRMSNorm2dFunc"]
    sys.modules["efficientvit.models.nn.triton_rms_norm"] = stub


def load_torch_model(spec: SamModelSpec | str):
    """Build the PyTorch EfficientViT-SAM model with official weights, in eval mode on CPU."""
    from .download import ensure_efficientvit_repo, fetch_torch_checkpoint

    spec = get_spec(spec) if isinstance(spec, str) else spec
    if spec.torch_model_name is None:
        raise ValueError(f"{spec.name} has no PyTorch reference in this repo")
    ensure_efficientvit_repo()
    _install_import_stubs_if_missing()
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model

    ckpt = fetch_torch_checkpoint(spec)
    return create_efficientvit_sam_model(
        spec.torch_model_name, pretrained=True, weight_url=str(ckpt)
    ).eval()


class TorchEfficientViTSam:
    """Same interface as ``OnnxSam`` (set_image / predict) but runs the PyTorch model."""

    def __init__(
        self,
        spec: SamModelSpec | str = "evit-sam-l0",
        model=None,
        emulate_single_mask_export: bool = False,
    ):
        """
        Args:
            emulate_single_mask_export: if True, choose the mask the way a decoder exported with
                ``return_single_mask=True`` does (argmax over all 4 tokens). Use this ONLY when
                checking agreement against such an export; accuracy numbers use upstream's multimask rule.
        """
        import torch

        self.spec = get_spec(spec) if isinstance(spec, str) else spec
        self.model = model if model is not None else load_torch_model(self.spec)
        sam_mod = importlib.import_module("efficientvit.models.efficientvit.sam")
        self.predictor = sam_mod.EfficientViTSamPredictor(self.model)
        self.emulate_single_mask_export = emulate_single_mask_export
        self._torch = torch
        self.variant = "torch-fp32"

    @property
    def name(self) -> str:
        return f"{self.spec.name}/{self.variant}"

    def set_image(self, image_rgb: np.ndarray):
        self.predictor.set_image(image_rgb)
        return self.predictor.original_size

    def predict(
        self,
        points=None,
        point_labels=None,
        box=None,
        multimask: bool = True,
        return_all: bool = False,
        **_,
    ):
        """Segment one object using only upstream code, as the reference for OnnxSam.predict.

        There are two branches, because there are two kinds of L0 decoder to check against:
          - default: upstream's ``predict_torch``. With multimask it returns tokens 1-3 and we
            keep the best predicted IoU. Compare this with the 4-mask re-export.
          - ``emulate_single_mask_export``: the official export bakes in argmax over all 4
            tokens, so this does the same (and ignores ``multimask``). Compare this with the
            official decoder.

        Don't replace any step here with a samphone helper: a bug in that helper would then
        be on both sides of the reproduction check and cancel out.

        With return_all, "index" counts within the candidates that branch returned (0..2 for
        multimask, 0..3 when emulating), so it isn't always the same numbering as OnnxSam's.
        """
        torch, p, m = self._torch, self.predictor, self.model
        pts = bxs = None
        with torch.inference_mode():
            # Upstream's own coordinate rescaling. Its prompt encoder adds the padding point.
            if points is not None:
                c = torch.as_tensor(
                    p.apply_coords(np.asarray(points, dtype=np.float32)),
                    dtype=torch.float,
                )[None]
                lab = torch.as_tensor(np.asarray(point_labels), dtype=torch.int)[None]
                pts = (c, lab)
            if box is not None:
                bxs = torch.as_tensor(
                    p.apply_boxes(np.asarray(box, dtype=np.float32)), dtype=torch.float
                )
            if self.emulate_single_mask_export:
                # The official export takes argmax over all 4 tokens, which predict_torch can't do.
                sparse, dense = m.prompt_encoder(points=pts, boxes=bxs, masks=None)
                low_res, iou = m.mask_decoder.predict_masks(
                    image_embeddings=p.features,
                    image_pe=m.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse,
                    dense_prompt_embeddings=dense,
                )
                idx = int(iou[0].argmax())
                upscaled = m.postprocess_masks(
                    low_res[:, idx : idx + 1], p.input_size, p.original_size
                )[0, 0]
            else:
                upscaled, iou, low_res = p.predict_torch(
                    *(pts or (None, None)),
                    boxes=bxs,
                    multimask_output=multimask,
                    return_logits=True,
                )
                idx = int(iou[0].argmax())
                upscaled = upscaled[0, idx]
        logits = upscaled.numpy()
        low_res, iou = low_res[0].numpy(), iou[0].numpy()
        mask = logits > 0.0
        if return_all:
            return {
                "mask": mask,
                "logits": logits,
                "score": float(iou[idx]),
                "index": idx,
                "n_candidates": len(iou),
                "low_res": low_res,
                "scores": iou,
            }
        return mask


# --------------------------------------------------------------------------------------
# ONNX export (used when the official files don't suit us: e.g. we want all 4 mask
# tokens from the decoder, or fully static shapes for mobile accelerators in Phase 2).
# --------------------------------------------------------------------------------------
def _onnx_export(
    module, args, out_path, input_names, output_names, dynamic_axes, opset
):
    import torch

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:  # torch >= 2.5: force the TorchScript exporter, which upstream's exports used
            torch.onnx.export(module, args, str(out_path), dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(module, args, str(out_path), **kwargs)
    return out_path


def export_decoder(
    spec: SamModelSpec | str,
    out_path,
    return_single_mask: bool = False,
    opset: int = 17,
    model=None,
):
    """Re-export the prompt-encoder+mask-decoder with upstream's DecoderOnnxModel wrapper.

    Default ``return_single_mask=False`` gives a decoder that outputs all 4 mask tokens, so
    select_mask() -- not the export -- decides, as it does for EdgeSAM's decoder. (The PyTorch
    reference does not call select_mask: it uses upstream's own rule.)
    """
    import torch
    from .download import ensure_efficientvit_repo

    spec = get_spec(spec) if isinstance(spec, str) else spec
    model = model if model is not None else load_torch_model(spec)
    repo = ensure_efficientvit_repo()
    app_dir = str(repo / "applications" / "efficientvit_sam")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    DecoderOnnxModel = importlib.import_module(
        "deployment.onnx.export_decoder"
    ).DecoderOnnxModel
    wrapper = DecoderOnnxModel(
        model=model, return_single_mask=return_single_mask
    ).eval()
    dummy = (
        torch.randn(1, 256, 64, 64),
        torch.randint(0, spec.prompt_size, (1, 2, 2)).float(),
        torch.randint(0, 4, (1, 2)).float(),
    )
    return _onnx_export(
        wrapper,
        dummy,
        out_path,
        input_names=["image_embeddings", "point_coords", "point_labels"],
        output_names=["masks", "iou_predictions"],
        dynamic_axes={
            "point_coords": {1: "num_points"},
            "point_labels": {1: "num_points"},
        },
        opset=opset,
    )


def export_encoder(
    spec: SamModelSpec | str,
    out_path,
    static_batch: bool = True,
    opset: int = 17,
    model=None,
):
    """Re-export the image encoder. ``static_batch=True`` fixes batch=1 (friendlier to NNAPI/Core ML)."""
    import torch

    spec = get_spec(spec) if isinstance(spec, str) else spec
    model = model if model is not None else load_torch_model(spec)

    class _Enc(torch.nn.Module):
        def __init__(self, enc):
            super().__init__()
            self.enc = enc

        def forward(self, input_image):
            return self.enc(input_image)

    s = spec.encoder_size
    return _onnx_export(
        _Enc(model.image_encoder).eval(),
        (torch.randn(1, 3, s, s),),
        out_path,
        input_names=["input_image"],
        output_names=["image_embeddings"],
        dynamic_axes=None if static_batch else {"input_image": {0: "batch_size"}},
        opset=opset,
    )
