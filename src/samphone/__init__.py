"""samphone: shared foundation for 'Segment Anything, Phone-Ready' (6.5940 final project).

Core functions:
    1  prompts.to_decoder_prompt        - click/box -> decoder tensors
    2  prompts.center_point_from_mask   - the "object center" click simulator
    3  sam_onnx.select_mask             - SAM's multimask convention
    4  metrics.mask_iou                 - the metric every accuracy number uses
    5  profile.make_session_options     - the reference "phone profile"
    6  benchmark.time_fn                - the latency measurement loop
Check them with:  uv run pytest
"""

__version__ = "0.1.0"
