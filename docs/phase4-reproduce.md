# Phase 4: accuracy and speed on a phone (how to reproduce)

How every Phase 4 number was produced, and how to produce it again.
Numbers are in
`results/results.csv`; cite them by `session_id` (table at the end).

Phase 4 runs the whole model in a browser with onnxruntime-web 1.31.1 (`demo/web/vendor/ort/`),
on two backends:

- **WebGPU** (the GPU, FP16 compute where the model asks for it), and
- **wasm** (the CPU, 4 threads when the page is cross-origin isolated).

There are three kinds of runs:

| Run | Where the model runs | What it gives | Script |
| --- | --- | --- | --- |
| Laptop-GPU accuracy | Chrome on the laptop, WebGPU (encoder only; Python runs the FP32 decoder) | mIoU, used to **choose** between GPU variants (select split) | `src/eval_webgpu.py` |
| Phone accuracy | Safari on the phone: encoder, decoder and mask step, on WebGPU or wasm | mIoU of the **final** models (eval split) | `src/eval_on_device.py` |
| Phone speed | Safari on the phone, encoder only | encode time, load ("ready") time | `demo/web/test/bench_steps.html` |

Rules (same as Phases 1–3): choices use the select split, never eval; speedups
are only computed within one backend on one device, in one session; `results.csv` is append-only.

## Setup

1. `uv sync`, then build the models and the demo files:
   `uv run src/compress.py --method gpu_ladder --variant <name>` for each GPU rung
   (`--list` shows them; `--method webgpu` builds `headline-webgpu` and `-noact`), then
   `uv run scripts/prepare_web_demo.py`. That builds G3b (`w8-fp16-bc-webgpu`), copies the
   encoders to `demo/web/models/`, and writes `bench.json`, the bench input, the laptop reference
   outputs and the EdgeSAM web decoder.
2. Headless drivers (optional, for laptop-GPU runs without a browser window): Chrome must be
   able to use the GPU, so on WSL run them with **Windows** Node from a Windows folder:
   copy `demo/web/test/drivers/` there, `npm install`, then `node gpu_eval.mjs <url>`.
   Opening the printed URL in Chrome by hand does the same.
3. Phone access: WebGPU needs `https://` (or localhost), so the phone reaches the laptop through a
   Cloudflare quick tunnel (`cloudflared`, no account; photos and masks pass through Cloudflare).
   `eval_on_device.py --tunnel` starts one and prints the link. To keep one link across server
   restarts, run the tunnel separately and pass `--tunnel-url`:

   ```bash
   cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8780   # prints https://<random>.trycloudflare.com
   uv run src/eval_on_device.py --queue <jobs.json> --device "iPhone 16 Pro Max, Safari" \
       --port 8780 --tunnel-url https://<random>.trycloudflare.com
   ```

   The server answers `/api/` requests only when they come through the tunnel host (so a stray
   laptop tab can't post into a phone run). Quick tunnels get rate-limited (HTTP 429) after many
   restarts; wait and retry.

## 1. Laptop-GPU accuracy (choosing GPU variants)

```bash
uv run src/eval_webgpu.py --split select --model evit-sam-l0 --variant w8-fp16-bc-webgpu-conv2048 \
    --encoder models/l0_encoder.w8_fp16_bc_webgpu_conv2048.onnx --decoder models/l0_decoder.fp32_4mask.onnx
# then open the printed URL in Chrome (or: node gpu_eval.mjs <url>)
```

- The label gets `-webgpu` added unless it already has it.
- Each run caches its embeddings (~4 GB) in `.cache/webgpu_emb/` so it can resume, and deletes
  them after logging (`--keep-cache` keeps them). **Check free disk space first**: on WSL the
  virtual disk lives on C:, and a full C: crashes WSL.
- Compare each GPU variant against **FP32 run on the same laptop GPU**
  (`fp32-4mask-webgpu`), so only the compression differs:

  ```bash
  uv run src/compare_variants.py --split select fp32-4mask-webgpu w8-fp16-bc-webgpu-conv2048
  ```

## 2. Phone accuracy (final models)

A queue file lists the jobs (`results/ondevice_queues/*.json`):

```json
[{"model": "evit-sam-l0", "variant": "w8-fp16-bc-webgpu",
  "encoder": "demo/web/models/l0_encoder.w8_fp16_bc_webgpu.onnx",
  "decoder": "models/l0_decoder.fp32_4mask.onnx", "ep": "webgpu"}]
```

Optional keys: `split`, `max_images`, `log` (false = don't write a results row, for spot checks).
Start the server with `--queue`, open `https://<tunnel>/test/phone_eval.html` on the phone, and
leave it in front, plugged in, screen on. Labels become `<variant>-<ep>-ondevice`.

- Results are cached per image in `.cache/ondevice/`, so a crash or server restart resumes; a
  finished job writes `logged.json` next to its cache, so it's never logged twice.
- **iOS Safari kills a tab that uses too much memory.** wasm jobs run through. L0 on WebGPU
  crashes about every 10 images; Safari reloads the page and it resumes, so a 1,000-image GPU
  job takes a few hours. If Safari shows "A problem repeatedly occurred", reopen the link.
  The page does not reload itself between images: a page started by `location.reload()` keeps
  the old page's memory and crashes sooner (measured with `test/gpu_stress.html`).
- **FP32 L0 can't finish a GPU eval on the iPhone** (117 MB of weights plus FP32 activations): it
  crashed right after loading every time. Its GPU accuracy comes from the laptop GPU instead.
- The EdgeSAM-3x decoder uses a web copy (`edge_sam_3x_decoder_web.onnx`): the WebGPU build has no
  INT16 Cast, so its two BOOL→INT16 Casts become BOOL→INT32 (outputs identical).

## 3. Phone speed

One model per fresh tab, with a cool-down between models. Open on the phone (plugged in, cool,
nothing else running):

```text
https://<tunnel>/test/bench_steps.html?ep=webgpu&passes=2&cool=45&models=gpu_fp32,gpu_g1,gpu_g2,...
https://<tunnel>/test/bench_steps.html?ep=wasm&passes=2&cool=45&models=cpu_fp32,cpu_headline,...
```

Model keys are in `demo/web/models/bench.json`. Tap the button. Each tab loads one model,
runs it 3 times untimed and 10 times timed, posts the raw times to the laptop
(`results/device_bench/raw_*.json`) and closes. Tap again when the cool-down ends. Pass 2 runs
in reverse order, so warming up affects every model equally. Progress is saved on the phone
(reopen the link to continue). A tab that crashes is reloaded by Safari and reports "crashed" for
that model. Then pool the passes and log one session:

```bash
uv run scripts/combine_device_bench.py <run id shown on the launcher> > bench.json
uv run scripts/log_device_bench.py bench.json --device "iPhone 16 Pro Max, Safari"
```

Why not one page for all models (`bench.html?auto=1`)? On the iPhone it slowed down about 2× after
the first round and crashed about every third model, whichever model was running, so the timings
measured the phone's state, not the models (raw file `raw_20261211_113250.json`, not logged).

Head-to-head checks of two or three models use the same launcher with more passes (the order
alternates A B B A …), e.g. `passes=4&models=gpu_fp32,gpu_g1,gpu_w8fp16`.

## Checks

- **Is it really on the GPU?** `test/ep_check.html` with `drivers/ep_check.mjs` prints ORT's node
  placement ("All nodes placed on [WebGpuExecutionProvider]. Number of nodes: N") and the same
  input's run time and output on WebGPU vs wasm. All L0 GPU rungs, the WebGPU headline and
  EdgeSAM's encoder were fully on WebGPU on the laptop (Intel Iris Xe), Dec 11. The eval pages list
  only one backend, so a missing GPU fails instead of falling back to the CPU.
- **Does the graph differ from FP32 in more than precision?** After ORT's basic optimization,
  FP32, G1, G2 and G3b have the same compute ops (69 Conv, 182 Mul, 87 Add, 3 Resize, ...);
  they differ only in Casts and the 69 DequantizeLinear nodes. All bench models use
  `graphOptimizationLevel: "all"`. So GPU speed differences come from precision, not from layout
  or optimization differences (unlike the CPU).
- **Does the phone compute the same thing as the laptop?** The bench reports the cosine between the
  phone's embedding and the laptop's (Python, CPU) for the same file. FP32 models agree to
  0.99999; FP16 rungs agree less, by design.

## results.csv columns on phone rows

`machine` names the phone ("iPhone 16 Pro Max, Safari"). `cpu` and `ort_version` are always the
**laptop's** (the machine that wrote the row; for accuracy rows it also scored the masks). The
phone's runtime (onnxruntime-web 1.31.1), GPU adapter and user agent are in `details`.

## Sessions (Dec 10–11, 2026)

| What | session_id |
| --- | --- |
| Laptop GPU, eval: headline-webgpu, w8-fp16-bc-webgpu (G3b), k28-webgpu, EdgeSAM, FP32, noact | 8b68769c0b, 1fbcbb2726, b1b46c4188, 15e074f551, 6c8d228dc1, a8a6cea4a9 |
| Laptop GPU, select: G1, G2, G3a, G3b, conv512/2048/4096, FP32 | 630d42d553, 09f13f6ba8, dc63752db4, 791be3fadc, 960e058ad7, 5060769b60, 9dc7772382, e28a37b784 |
| Laptop CPU, select: FP32, V4-attn | d0f3e93633, c85e3d7fd6 |
| Phone CPU, eval: V4, V4-attn, EdgeSAM (15c110b56a); FP32 (aedae766ad) | 15c110b56a, aedae766ad |
| Phone GPU, eval: EdgeSAM | aedae766ad |
| Phone GPU speed (11 models, 2 passes) | 0551b5669a |
| Phone CPU speed (4 models, 2 passes) | 5c36d1c919 |
