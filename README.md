# Segment Anything, Phone-Ready

Compressing EfficientViT-SAM for phone CPUs and GPUs with ONNX Runtime.

[[Report (PDF)](report.pdf)] [[Live demo](https://seetha1510-phone-ready-sam.static.hf.space/)] [[Reproduce the phone numbers](docs/phase4-reproduce.md)]

## TL;DR

We make [EfficientViT-SAM](https://github.com/mit-han-lab/efficientvit)'s smallest model, L0, run
**entirely on a phone, in the browser, with no install**, while staying more accurate than
EdgeSAM, a widely used phone-oriented SAM. We compress the image encoder, which holds 88% of the
model's size; the mask decoder stays in FP32. One training-free compression ladder splits by
hardware:

- **CPU branch (V4):** INT8 weights and activations with bias correction, SmoothQuant, and 28
  sensitive layers kept in FP32. Within 0.4 mIoU of FP32 on an iPhone 16 Pro Max (Safari,
  WebAssembly), with a 3.8× smaller encoder.
- **GPU branch (G4):** INT8 weights, FP16 activations, and the 20 longest convolutions kept in
  FP32. It **matches FP32 exactly** on an iPhone 16 Pro Max (Safari, WebGPU), with a 3.9× smaller
  encoder, and encodes 1.23× faster than FP32 on the phone's GPU.

One finding we didn't expect: much of the laptop CPU speedup came from a memory-layout change in
ONNX Runtime, not from 8-bit arithmetic. On the phone's CPU, the INT8 model is no faster than an
FP32 model given the same layout (1.02×). Details are in the [report](report.pdf).

## Results

Accuracy is mIoU on a fixed 1,000-image COCO val2017 split (7,095 objects), prompted with the
ground-truth box or one point at the object's center. This is **not** the COCO mAP in the
EfficientViT-SAM paper, so don't compare the two.

**On the phone** (iPhone 16 Pro Max, Safari, the whole model on the phone). Encode time is the
median of 20 runs in one session, and speedups are against FP32 L0 in the same session. CPU and
GPU were timed separately, so compare times only within a table.

*Phone GPU (WebGPU)*

| Encoder | Encoder size (MB) | Box mIoU | Point mIoU | Encode (ms) | vs. FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 L0 | 117.4 | 79.31* | 56.34* | 293 | 1.00× |
| EdgeSAM-3x | 21.1 | 77.26 | 52.75 | 154 | 1.90× |
| **G4** (`w8-fp16-bc-webgpu`) | **29.8** | **79.31** | **56.41** | **238** | **1.23×** |

\*FP32's accuracy was measured on the phone's CPU; the laptop GPU reproduces it exactly.

*Phone CPU (WebAssembly, 4 threads)*

| Encoder | Encoder size (MB) | Box mIoU | Point mIoU | Encode (ms) | vs. FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 L0 | 117.4 | 79.31 | 56.34 | 979 | 1.00× |
| EdgeSAM-3x | 21.1 | 77.26 | 52.75 | 617 | 1.59× |
| **V4** (`w8a8-bc-sq-foldonly-mixed-k28-nr`) | **30.6** | 79.17 | 55.95 | **832** | 1.18× |

V4's 1.18× is a memory-layout effect: against an FP32 model with the same layout it is 1.02×
(see below). V4 also scores slightly differently here than on the laptop (79.14 / 56.18 in the
next table), because ONNX Runtime Web's WebAssembly integer kernels round INT8 results slightly
differently from native ONNX Runtime on the same file.

**The CPU ladder** (laptop, ONNX Runtime's CPU provider, 4 threads). Speedup is FP32's median
divided by the variant's median on an Apple M4.

| Rung | Technique | Size (MB) | Box | Point | Laptop speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| FP32 L0 | – | 117.4 | 79.31 | 56.34 | 1.00× |
| V1 `int8-static-percentile` | static W8A8 | 30.7 | 67.09 | 21.46 | 1.39× |
| V2 `w8a8-percentile-aclip-bc` | + bias correction | 30.7 | 69.26 | 28.30 | 1.42× |
| V3 `w8a8-bc-sq` | + SmoothQuant | 31.0 | 75.66 | 45.49 | 1.29× |
| **V4** `w8a8-bc-sq-foldonly-mixed-k28-nr` | + 28 FP32 layers, by sensitivity | **30.6** | **79.14** | **56.18** | **1.42×** |

The 1.42× is relative to an FP32 baseline with ONNX Runtime's graph optimizations off. Against a
layout-matched FP32 baseline, the speedup is 1.63× on x86 and about 1.0× on the M4 (report, §5).

## Installation

The project uses [uv](https://docs.astral.sh/uv/), which installs the pinned Python (3.13) and every
dependency for you.

```bash
# install uv: `brew install uv`, or
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone <this repo> && cd phone-ready-sam
uv sync --group torch        # torch is needed to re-export the FP32 base models
uv run pytest                # unit tests; no models or data needed
```

Model weights and COCO images aren't in the repo. The first steps below download them:
EfficientViT-SAM and EdgeSAM from Hugging Face, and only the ~1,350 COCO images the splits use.

## Usage

### Reproduce everything (one command)

```bash
uv run scripts/reproduce_all.py             # everything: ~5-6 h on an Apple-silicon laptop
uv run scripts/reproduce_all.py --quick     # 100 eval images instead of 1,000: ~1.5 h
uv run scripts/reproduce_all.py --dry-run   # print the commands only
```

It chains the scripts below. In order, it:

1. downloads the models and data;
2. builds every encoder variant;
3. measures accuracy and timing for each variant and both baselines;
4. runs the mobile-readiness check and the per-operator profile;
5. writes `summary.md` (your run next to the reported numbers) and the report's figures to
   `.cache/reproduce/<session>/`.

Run some steps with `--steps` (e.g. `--steps table,figures`), or some variants with `--variants`.

`summary.md` puts your accuracy next to the tables above. Speed depends on the machine, so
compare **speedups**, never milliseconds. For timing, use a laptop with at least 4 physical
cores that is plugged in, cool and otherwise idle.

### Step by step

```bash
# 1. Official ONNX files, plus the two FP32 base files the ladder starts from (~1 min)
uv run scripts/download_models.py --export

# 2. Baseline accuracy on the 1,000-image eval split
uv run src/eval_miou.py --model evit-sam-l0
# expected: box 79.31, point 56.34
uv run src/eval_miou.py --model edgesam-3x
# expected: box 77.25, point 52.75

# 3. Build the CPU headline (V4) and measure it
uv run src/compress.py --method smoothquant --variant w8a8-bc-sq-foldonly-mixed-k28-nr
uv run src/compress.py --final     # prints the exact eval and timing command for every built variant
# expected for V4: box 79.14, point 56.18, 30.6 MB

# 4. Latency under the laptop "phone profile" (4 threads, batch 1); FP32 is re-timed each session
uv run src/benchmark.py
```

`uv run src/compress.py --help` lists every method and variant in the ladder. Each built model
goes to `models/l0_encoder.<variant>.onnx`, with a `.json` file next to it recording its settings.

### Browser demo

```bash
uv run scripts/prepare_web_demo.py     # copies the models, downloads onnxruntime-web, picks sample photos
uv run scripts/serve_web_demo.py       # then open http://localhost:8000
```

The same page runs on a laptop and in Safari on an iPhone. See [demo/web/README.md](demo/web/README.md).
A hosted copy is at <https://seetha1510-phone-ready-sam.static.hf.space/>.

### Phone measurements

The iPhone numbers come from the demo's benchmark and evaluation pages, which run the whole model in
the phone's browser. To repeat them, see [docs/phase4-reproduce.md](docs/phase4-reproduce.md).

## Results data

Every measurement is a row in [results/results.csv](results/results.csv). Each row records the
date, author, machine, ONNX Runtime version and a `session_id`, and per-image scores go to
`results/per_instance/`. New runs append rows: to label yours, set `SAMPHONE_USER=<your-name>`
(the default is your git user name). To discard a test run:
`git checkout results/ && git clean -fd results/per_instance`.

## Model inputs and outputs

All tensors are float32. `B` is the batch size and `N` the number of points (a box is two points,
and a click-only prompt adds one padding point). Bind outputs by name, because their order differs.

| File | Inputs | Outputs, in file order |
| --- | --- | --- |
| L0 encoder (all variants) | `input_image` 1×3×512×512 | `image_embeddings` 1×256×64×64 |
| L0 decoder (`fp32_4mask`) | `image_embeddings` 1×256×64×64, `point_coords` 1×N×2, `point_labels` 1×N | `masks` 1×4×256×256, `iou_predictions` 1×4 |
| EdgeSAM-3x encoder | `image` 1×3×1024×1024 | `image_embeddings` 1×256×64×64 |
| EdgeSAM-3x decoder | `image_embeddings` 1×256×64×64, `point_coords` 1×N×2, `point_labels` 1×N | `scores` 1×4, `masks` 1×4×256×256 |

Point coordinates are (x, y) in the 1024 frame for every model. Labels are 1 foreground,
0 background, 2 and 3 box corners, and -1 padding.

## Repository layout

```text
src/samphone/            shared library: ONNX runners, prompts, metrics, timing, results logging
src/samphone/compress/   the compression ladder, one file per method
src/compress.py          build a variant (--method, --variant, --build-all, --final)
src/eval_miou.py         accuracy (mIoU) on a COCO split
src/benchmark.py         latency under the laptop phone profile
scripts/                 reproduce_all.py, model download, figures, web-demo tooling
demo/web/                the browser demo and the phone benchmark pages
data/                    the frozen COCO val2017 image-ID splits (eval, calib, repro, select)
results/                 every measurement behind the report
docs/                    the report (LaTeX + PDF) and the phone reproduction guide
```

## Team

This was the Fall 2026 final project for MIT 6.5940 (TinyML and Efficient Deep Learning Computing).

- Jack Tanny ([@tannyj17](https://github.com/tannyj17))
- Krish Bhavnani ([@krishbhavnani](https://github.com/krishbhavnani))
- Seetha Senthilnathan ([@seetha15-mit](https://github.com/seetha15-mit))
- Shane Ausmus ([@shaneausmus](https://github.com/shaneausmus))
- Maya Schwarz ([@smaya-mit](https://github.com/smaya-mit))

## Citation

```bibtex
@misc{tanny2026phoneready,
  title  = {Segment Anything, Phone-Ready: Compressing {EfficientViT-SAM} for Phone {CPUs} and {GPUs}},
  author = {Tanny, Jack and Bhavnani, Krish and Senthilnathan, Seetha and Ausmus, Shane and Schwarz, Maya},
  year   = {2026},
  note   = {MIT 6.5940 course project}
}
```

## Acknowledgements and licenses

The code in this repository is released under the [MIT License](LICENSE). The models, data and
libraries it downloads keep their own licenses:

- **EfficientViT-SAM** ([mit-han-lab/efficientvit](https://github.com/mit-han-lab/efficientvit)): Apache-2.0.
- **EdgeSAM** ([chongzhou96/EdgeSAM](https://github.com/chongzhou96/EdgeSAM)): S-Lab License 1.0,
  **non-commercial use only**. It is used here as a baseline.
- **COCO** annotations: CC BY 4.0. The images are Flickr photos under their own Creative Commons
  licenses, and the demo credits each sample photo.
- **ONNX Runtime** and **ONNX Runtime Web** (Microsoft): MIT.
- **Segment Anything** (Meta): Apache-2.0.

This is an independent student project. It is not affiliated with or endorsed by MIT HAN Lab or
the authors of the models above. We thank the 6.5940 course staff for their feedback.

Parts of the code were written with AI assistance (Claude Code). Those files say so on their
first lines.
