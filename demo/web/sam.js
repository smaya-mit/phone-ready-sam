// AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
// SAM glue for the browser demo: the same steps as src/samphone (preprocess.py, prompts.py,
// sam_onnx.py), with no DOM code so test/check.mjs can run it under Node against Python.

export const ENCODER_SIZE = 512; // EfficientViT-SAM-L0's encoder input
export const PROMPT_SIZE = 1024; // the decoder's prompt frame (prompts.py)
const MEAN = [123.675, 116.28, 103.53];
const STD = [58.395, 57.12, 57.375];

/** (newH, newW) after scaling so max(h, w) == longSide. Same rounding as preprocess.py. */
export function longestSideShape(h, w, longSide) {
  const scale = (longSide * 1.0) / Math.max(h, w);
  return [Math.floor(h * scale + 0.5), Math.floor(w * scale + 0.5)];
}

/**
 * Pixels already resized to longestSideShape(h, w, 512) -> 1x3x512x512 float32 data:
 * ImageNet normalization, then zero padding at the bottom/right (preprocess.py).
 * `pixels` is RGBA (canvas ImageData) or RGB, row-major; `channels` says which.
 */
export function encoderInput(pixels, nh, nw, channels = 4, size = ENCODER_SIZE, out = null) {
  const S = size; // 512 for L0; 1024 for EdgeSAM (test/phone_eval.html)
  // zeros = the padding; `out` lets a long run reuse one buffer
  if (out) out.fill(0);
  else out = new Float32Array(3 * S * S);
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const i = (y * nw + x) * channels;
      const o = y * S + x;
      for (let c = 0; c < 3; c++) out[c * S * S + o] = (pixels[i + c] - MEAN[c]) / STD[c];
    }
  }
  return out;
}

/**
 * Decoder prompt tensors, as prompts.to_decoder_prompt:
 * clicks first, then a box as two points (labels 2, 3); with no box, SAM's padding point
 * ((0, 0), label -1). Coordinates move from the original image into the 1024 frame.
 * points: [{x, y, label}] with label 1 (object) or 0 (background); box: [x0, y0, x1, y1].
 */
export function decoderPrompt(origH, origW, points = [], box = null) {
  if (!points.length && !box) throw new Error("need at least one point or a box");
  const [newH, newW] = longestSideShape(origH, origW, PROMPT_SIZE);
  const sx = newW / origW;
  const sy = newH / origH;
  const coords = [];
  const labels = [];
  for (const p of points) {
    coords.push(p.x * sx, p.y * sy);
    labels.push(p.label);
  }
  if (box) {
    coords.push(box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy);
    labels.push(2, 3);
  } else {
    coords.push(0, 0);
    labels.push(-1);
  }
  return { coords: Float32Array.from(coords), labels: Float32Array.from(labels), n: labels.length };
}

/** Best of the 3 multimask outputs (tokens 1-3) by predicted IoU, as select_mask. */
export function selectMask(scores) {
  if (scores.length === 1) return 0;
  if (scores.length !== 4) throw new Error(`expected 1 or 4 masks, got ${scores.length}`);
  let best = 1;
  for (let i = 2; i < 4; i++) if (scores[i] > scores[best]) best = i;
  return best;
}

/** Half-pixel bilinear resize of one float map (cv2 INTER_LINEAR / align_corners=False). */
export function resizeBilinear(src, sh, sw, dh, dw, out = new Float32Array(dh * dw)) {
  const fy = sh / dh;
  const fx = sw / dw;
  const x0s = new Int32Array(dw);
  const x1s = new Int32Array(dw);
  const wxs = new Float32Array(dw);
  for (let x = 0; x < dw; x++) {
    let sxp = (x + 0.5) * fx - 0.5;
    if (sxp < 0) sxp = 0;
    let x0 = Math.floor(sxp);
    if (x0 > sw - 1) x0 = sw - 1;
    x0s[x] = x0;
    x1s[x] = Math.min(x0 + 1, sw - 1);
    wxs[x] = sxp - x0;
  }
  for (let y = 0; y < dh; y++) {
    let syp = (y + 0.5) * fy - 0.5;
    if (syp < 0) syp = 0;
    let y0 = Math.floor(syp);
    if (y0 > sh - 1) y0 = sh - 1;
    const y1 = Math.min(y0 + 1, sh - 1);
    const wy = syp - y0;
    const r0 = y0 * sw;
    const r1 = y1 * sw;
    for (let x = 0; x < dw; x++) {
      const a = src[r0 + x0s[x]] + (src[r0 + x1s[x]] - src[r0 + x0s[x]]) * wxs[x];
      const b = src[r1 + x0s[x]] + (src[r1 + x1s[x]] - src[r1 + x0s[x]]) * wxs[x];
      out[y * dw + x] = a + (b - a) * wy;
    }
  }
  return out;
}

/**
 * Low-res logits (256x256) -> boolean mask at the original size, as postprocess_masks:
 * 256 -> 1024, crop away the padding, resize to (origH, origW), threshold at 0.
 */
// Reused work buffers: a fresh 4 MB + 3 MB + 1 MB per mask, two masks per object, piled up
// faster than iOS Safari collects garbage and the tab was killed every few minutes.
const SCRATCH = {};
function scratch(name, n) {
  if (!SCRATCH[name] || SCRATCH[name].length < n) SCRATCH[name] = new Float32Array(n);
  return SCRATCH[name].subarray(0, n);
}

export function maskFromLogits(lowRes, lowH, lowW, origH, origW) {
  const P = PROMPT_SIZE;
  const big = resizeBilinear(lowRes, lowH, lowW, P, P, scratch("big", P * P));
  const [ih, iw] = longestSideShape(origH, origW, P);
  const crop = scratch("crop", ih * iw);
  for (let y = 0; y < ih; y++) crop.set(big.subarray(y * P, y * P + iw), y * iw);
  const logits = resizeBilinear(crop, ih, iw, origH, origW, scratch("logits", origH * origW));
  const mask = new Uint8Array(origH * origW);
  for (let i = 0; i < mask.length; i++) mask[i] = logits[i] > 0 ? 1 : 0;
  return mask;
}

/**
 * Encoder + decoder sessions for one encoder variant. `ort` is the onnxruntime-web module
 * (passed in, so Node and the browser can each load their own build).
 * opts: encoderSize (512 for L0, 1024 for EdgeSAM) and scoreOutput, the decoder output that
 * ranks the candidates ("iou_predictions" for L0, "scores" for EdgeSAM, as config.py).
 */
export class Sam {
  constructor(ort, encoder, decoder, opts = {}) {
    this.ort = ort;
    this.encoder = encoder;
    this.decoder = decoder;
    this.encoderSize = opts.encoderSize || ENCODER_SIZE;
    this.scoreOutput = opts.scoreOutput || "iou_predictions";
    this.state = null;
  }

  /** One ORT session (URL or bytes) with the demo's default options. */
  static session(ort, model, options = {}) {
    const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all", ...options };
    return ort.InferenceSession.create(model, opts);
  }

  /** encoder / decoder: a URL, bytes, or (decoder only) an existing session to share. */
  static async create(ort, encoder, decoder, options = {}) {
    const [enc, dec] = await Promise.all([
      Sam.session(ort, encoder, options),
      typeof decoder?.run === "function" ? decoder : Sam.session(ort, decoder, options),
    ]);
    return new Sam(ort, enc, dec);
  }

  /** Run the slow encoder once per image. Returns the encoder time in ms. */
  async setImage(inputData, origH, origW) {
    const t = performance.now();
    const S = this.encoderSize;
    const x = new this.ort.Tensor("float32", inputData, [1, 3, S, S]);
    const out = await this.encoder.run({ [this.encoder.inputNames[0]]: x });
    const ms = performance.now() - t;
    // Free what onnxruntime-web holds (wasm heap / GPU buffers): without this a long run of
    // images keeps growing until the browser kills the tab (seen on iOS Safari).
    x.dispose();
    this.state?.embeddings.dispose();
    const keep = this.encoder.outputNames[0];
    for (const [k, v] of Object.entries(out)) if (k !== keep) v.dispose();
    this.state = { embeddings: out[keep], origH, origW };
    return ms;
  }

  /** Segment one object from clicks and/or a box. Returns {mask, score, index, ms}. */
  async predict(points = [], box = null) {
    if (!this.state) throw new Error("call setImage first");
    const { embeddings, origH, origW } = this.state;
    const p = decoderPrompt(origH, origW, points, box);
    const t = performance.now();
    const coords = new this.ort.Tensor("float32", p.coords, [1, p.n, 2]);
    const labels = new this.ort.Tensor("float32", p.labels, [1, p.n]);
    const out = await this.decoder.run({
      image_embeddings: embeddings,
      point_coords: coords,
      point_labels: labels,
    });
    coords.dispose();
    labels.dispose();
    const ms = performance.now() - t;
    const masks = out.masks; // (1, 4, 256, 256)
    const scores = out[this.scoreOutput].data; // (1, 4)
    const [, c, lh, lw] = masks.dims;
    const idx = selectMask(Array.from(scores).slice(0, c));
    const low = masks.data.subarray(idx * lh * lw, (idx + 1) * lh * lw);
    const mask = maskFromLogits(low, lh, lw, origH, origW);
    const score = scores[idx];
    for (const v of Object.values(out)) v.dispose();
    return { mask, score, index: idx, ms };
  }
}
