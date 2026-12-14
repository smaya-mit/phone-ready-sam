# Browser demo

Tap-to-segment with EfficientViT-SAM-L0, running **in the browser** with onnxruntime-web
(WebAssembly on the CPU, plus WebGPU for the GPU encoders). The same page works on a laptop and in
Safari on an iPhone.

## Run it on your laptop

```bash
uv run scripts/prepare_web_demo.py     # copies the models, downloads onnxruntime-web, picks sample photos
uv run scripts/serve_web_demo.py       # then open http://localhost:8000
```

`prepare_web_demo.py` needs the headline encoder built in `models/`. If it's missing, build it
with `uv run src/compress.py --method smoothquant --variant w8a8-bc-sq-foldonly-mixed-k28-nr`
(or `--build-all`).

On WSL, open `http://localhost:8000` in the Windows browser.

## Using the page

- **Processor tabs, GPU first.** Each tab has three models: ours, EdgeSAM-3x (the mobile
  baseline) and the FP32 original.
  - **GPU** (WebGPU, where the browser has it): **G4**, INT8 weights + FP16 with its 20 long
    convs in FP32 (29.8 MB; the GPU ladder's choice), EdgeSAM-3x, FP32.
    FP32 on a phone GPU often crashes the tab (out of memory), so the tab warns, and on a touch
    screen the page asks before loading it.
  - **CPU** (WebAssembly, 4 threads): **V4**, the INT8 headline (30.6 MB), EdgeSAM-3x, FP32.
  Without WebGPU the page opens on the CPU tab and the GPU tab is disabled.
- **Results panel:** for the open tab only (speeds are never compared across processors): each
  model's size, its eval mIoU measured on the iPhone, its encode time on this device (after
  you've run it) and our iPhone 16 Pro Max median, with bars. "How to read these numbers"
  explains each figure and lists the sessions they come from.
- **Photo:** a sample (COCO repro images, never eval), or **Your photo** (on a phone, this
  includes the camera).
- **Prompt:** **Object** adds a point on the thing you want, **Background** a point to leave
  out, **Box** draws a box. They combine; **Clear** starts over.
- Switching processor **reloads the page**, so only one onnxruntime-web instance is in memory
  (two crashed the tab on an iPhone). Times and the sample photo carry over; your own photo
  doesn't. `?encoder=gpu_g4` (or `cpu_v4`, `gpu_edgesam`, ...) opens on a model; the old keys
  `headline`, `fp32` and `gpu` still work.
- The GPU models run once on a blank input while loading (the first GPU run compiles shaders);
  that's in their "ready in". EdgeSAM uses its own decoder and a 1024×1024 input.

The page's numbers come from `ENCODERS` in `scripts/prepare_web_demo.py`, each with its
session id in `results/results.csv`.

## The GPU copy of `w8-fp16-bc`

The GPU button doesn't run the registered `w8-fp16-bc` file as is. `prepare_web_demo.py`
(`webgpu_ready`) makes a copy in which 23 operations compute in FP32: a Cast to FP32 goes in
front of each and a Cast back to FP16 after it. Everything else stays FP16. The weights are
still stored as INT8, so the file is the same 29.8 MB. The registered model sets every layer to
FP16, with no FP32 list like the headline's 28 layers.

There are two separate reasons.

**The 3 bicubic upsampling steps (a bug workaround).** The neck enlarges feature maps from three
resolutions to one size with bicubic `Resize`. onnxruntime-web 1.31.1's WebGPU code for FP16
bicubic Resize doesn't compile ("Invalid ShaderModule ResizeBiCubic"), and its FP32 version
works. This has nothing to do with accuracy.

**The 20 longest convs (accuracy).**
- Each output value of a conv is a sum of products, in-channels / groups × kernel height ×
  kernel width long. In this model that's 9 for a depthwise 3×3, 2,304 for a 3×3 over 256
  channels, and at most 6,144.
- 20 of the 69 convs sum 1,024 products or more. Those run in FP32.
- FP16 keeps about 3 significant digits. In a long sum, each new small term is rounded
  against a large running total, and those losses add up over thousands of terms. Short sums
  barely suffer.
- Measured since (`scripts/check_fp16_convs.py`, session `959421c045`): no overflow anywhere.
  The damage is in the 10 stage 3–4 projection convs, whose running sums grow 5–67× larger than
  their outputs and then cancel, so FP16 rounding of the running sum swamps the result. The
  other long convs barely suffer.

What was tried: mean mask IoU against the native CPU run of `w8-fp16-bc` (26 objects from 4
repro images), on Seetha's laptop GPU (Intel Iris Xe) in headless Chrome. The times are rough.

| In FP32 | Mask IoU (mean / worst) | Encode |
| --- | --- | --- |
| nothing but the 3 Resizes (pure FP16 otherwise) | 0.84 / 0.46 | ~0.33 s |
| attention, normalization and Resize | 0.84–0.86 | — |
| all 69 convs | 0.994 | ~0.62 s |
| convs summing ≥ 2,048 products (10) | 0.96 / 0.80 | ~0.39 s |
| **convs summing ≥ 1,024 products (20)** | **0.993 / 0.95** | **~0.44 s** |
| FP32 model on the GPU, for comparison | 1.000 | ~0.45 s |

- Only the long convs matter. The 1,024 cutoff recovers nearly all of the agreement and costs
  less speed than putting every conv in FP32.
- **Why this matches the FP16 eval numbers:** the `w8-fp16-bc` eval (79.33 / 56.44) ran on a laptop CPU.
  ORT there has no FP16 conv, so every conv computed in FP32. The GPU copy stays close
  to what was evaluated instead of adding a new loss.
- **Versus the headline's 28 FP32 layers:** both are mixed precision, chosen differently.
  - The headline's layers came from a sensitivity scan on calibration images and a paired
    comparison on `select`.
  - The GPU copy's convs come from a simple rule (sum length), with the cutoff picked by trying
    two values on 26 repro objects.
- **Since Phase 4** this copy is G4, the GPU ladder's choice, evaluated on the laptop GPU and on
  the iPhone GPU (79.31 / 56.41, the same as FP32). See docs/phase4-reproduce.md.

## Files

| File | What |
| --- | --- |
| `sam.js` | The SAM steps (preprocess, prompts, mask choice, upscaling), the same as `src/samphone`. No browser code. |
| `app.js`, `index.html`, `style.css` | The page |
| `test/make_reference.py`, `test/check.mjs` | Check `sam.js` + onnxruntime-web against the Python pipeline (below) |
| `test/gpu_probe.html` | The same check for one encoder on WebGPU, in a browser (below) |
| `bench.html`, `bench.js` | On-device encoder benchmark: compressed L0 vs EdgeSAM-3x (below) |
| `test/gpu_eval.html` | Worker page for `src/eval_webgpu.py`: mIoU with the encoder on WebGPU (below) |
| `test/phone_eval.html` | The whole model on a phone, for `src/eval_on_device.py` |
| `test/bench_steps.html` | Phone speed bench, one model per fresh tab (docs/phase4-reproduce.md) |
| `test/ep_check.html`, `test/drivers/` | Is every node on WebGPU? Headless-Chrome drivers |
| `models/`, `vendor/`, `samples/` | Filled by `prepare_web_demo.py`; not in git |

## Checking the JavaScript against Python

```bash
uv run demo/web/test/make_reference.py      # Python masks for 4 repro images -> .cache/web_demo_ref/
# then, with Node and `npm install onnxruntime-web@1.31.1` somewhere:
node demo/web/test/check.mjs .cache/web_demo_ref models <path to node_modules/onnxruntime-web>
```

What it requires:
- **FP32** must match Python mask for mask (it does: IoU 1.0000).
- **The INT8 headline** only needs a mean IoU of 0.93 or more. Its masks depend on which integer
  kernels run, and native ORT differs from itself by as much across optimization levels.

For the GPU encoder, link the reference into the page folder and open the probe from the local
server in a browser with WebGPU:

```bash
ln -sfn ../../.cache/web_demo_ref demo/web/ref
uv run scripts/serve_web_demo.py
# http://localhost:8000/test/gpu_probe.html  (defaults: the GPU copy of w8-fp16-bc, webgpu)
# options: ?enc=<file in models/>&ref=fp32|headline|w8fp16&ep=webgpu|wasm
#          &verbose=1 prints ORT's log, incl. which backend each node runs on (browser console)
```

It should give a mean IoU of about 0.99 against `w8fp16`.

## On-device benchmark: compressed L0 vs EdgeSAM-3x

`bench.html` times the image encoders on the device that opens it, on its GPU (WebGPU) or its
CPU (WebAssembly):

- **GPU:** the headline made for WebGPU (`headline-webgpu`) and EdgeSAM-3x by default. You can
  also tick FP32 L0 (it can run out of memory on a phone), the headline's weights with FP16
  activations (`headline-webgpu-noact`) and the demo's GPU copy of `w8-fp16-bc`.
- **CPU:** the headline (V4, INT8 as built), EdgeSAM-3x and FP32 L0.

Only one model is in memory at a time. Each round loads it, runs it 3 times untimed and 10 times
timed, then frees it, and rounds rotate the order. Every model gets the same photo, preprocessed
on the laptop. The table shows:

- "Ready": loading plus the first run, which compiles the GPU shaders;
- the encode median with p10–p90;
- speedups against EdgeSAM-3x and against FP32 L0, on the same backend in the same visit;
- "Agrees": cosine similarity between this device's embedding and the same file run with native
  ORT on the laptop. It shows the device computes what we evaluated.

**Copy results** puts the JSON on the clipboard. Paste it into `results/device_bench/`.

```bash
uv run src/compress.py --method webgpu      # builds headline-webgpu and headline-webgpu-noact
uv run scripts/prepare_web_demo.py          # also writes models/bench.json and models/bench/
uv run scripts/serve_web_demo.py            # http://localhost:8000/bench.html (?ep=wasm for the CPU)
```

On a phone, open `bench.html` on the hosted Space. WebGPU needs HTTPS or localhost, so a laptop's
LAN address won't work. Close other tabs, keep the phone plugged in and wait between runs: phones
throttle when they get warm.

## GPU accuracy: `src/eval_webgpu.py`

The accuracy protocol of `src/eval_miou.py`, except that the encoder runs in a browser on WebGPU.
The script serves the page and the preprocessed images. `test/gpu_eval.html` runs the encoder
and posts each embedding back, then the FP32 decoder and the mIoU run in Python as usual. Rows go
to `results/results.csv` with variant `<label>-webgpu`.

```bash
uv run src/eval_webgpu.py --model evit-sam-l0 --variant headline-webgpu \
    --encoder models/l0_encoder.headline_webgpu.onnx --decoder models/l0_decoder.fp32_4mask.onnx
uv run src/eval_webgpu.py --model edgesam-3x --variant fp32
# open the printed http://localhost:8770/test/gpu_eval.html in Chrome on the same computer
```

Embeddings are cached in `.cache/webgpu_emb/`, so a run that stops can resume.
