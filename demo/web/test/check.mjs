// AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
// Checks demo/web/sam.js + onnxruntime-web against the Python pipeline.
// 1. uv run demo/web/test/make_reference.py      (Python masks -> .cache/web_demo_ref/)
// 2. node demo/web/test/check.mjs <ref dir> <models dir> <onnxruntime-web dir>
// FP32 must match Python mask for mask (IoU >= 0.99 each; measured 1.0000): that checks the
// JS glue. INT8 can't match exactly: its results depend on which integer kernels run, and
// native ORT disagrees with itself by as much across optimization levels (mean IoU
// 0.93-0.96 between levels, 2026-12-06). So the headline only needs a mean IoU >= 0.93.

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Sam, encoderInput } from "../sam.js";

const [refDir, modelsDir, ortDir] = process.argv.slice(2);
const ort = await import(pathToFileURL(path.join(ortDir, "dist", "ort.node.min.mjs")).href);
ort.env.wasm.numThreads = 4;
const ENCODERS = {
  fp32: "l0_encoder.fp32_static.onnx",
  headline: "l0_encoder.w8a8_bc_sq_foldonly_mixed_k28_nr.onnx",
};
const MIN_MASK_IOU = { fp32: 0.99 };
const MIN_MEAN_IOU = { fp32: 0.99, headline: 0.93 };

const cases = JSON.parse(fs.readFileSync(path.join(refDir, "cases.json"), "utf8"));
const decoder = fs.readFileSync(path.join(modelsDir, "l0_decoder.fp32_4mask.onnx"));

function unpack(buf, n) {
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = (buf[i >> 3] >> (7 - (i & 7))) & 1;
  return out;
}

function iou(a, b) {
  let inter = 0;
  let union = 0;
  for (let i = 0; i < a.length; i++) {
    inter += a[i] & b[i];
    union += a[i] | b[i];
  }
  return union ? inter / union : 1;
}

let worst = 1;
let failed = 0;
for (const [name, file] of Object.entries(ENCODERS)) {
  const sam = await Sam.create(ort, fs.readFileSync(path.join(modelsDir, file)), decoder);
  let current = null;
  const ious = [];
  const times = [];
  for (const c of cases) {
    if (current !== c.image_id) {
      const rgb = fs.readFileSync(path.join(refDir, `${c.image_id}_rgb.bin`));
      times.push(await sam.setImage(encoderInput(rgb, c.nh, c.nw, 3), c.h, c.w));
      current = c.image_id;
    }
    const { mask } = await sam.predict(c.points, c.box);
    const ref = unpack(fs.readFileSync(path.join(refDir, c.masks[name])), c.h * c.w);
    const v = iou(mask, ref);
    ious.push(v);
    if (v < (MIN_MASK_IOU[name] ?? 0)) {
      failed++;
      console.log(`  LOW ${name} image ${c.image_id} ann ${c.ann_id} ${c.prompt}: IoU ${v.toFixed(4)}`);
    }
    worst = Math.min(worst, v);
  }
  const mean = ious.reduce((a, b) => a + b, 0) / ious.length;
  if (mean < MIN_MEAN_IOU[name]) {
    failed++;
    console.log(`  LOW ${name}: mean IoU ${mean.toFixed(4)} < ${MIN_MEAN_IOU[name]}`);
  }
  const med = times.sort((a, b) => a - b)[Math.floor(times.length / 2)];
  console.log(
    `${name}: ${ious.length} masks, mean IoU vs Python ${mean.toFixed(4)}, min ${Math.min(...ious).toFixed(4)}; ` +
      `encoder ${med.toFixed(0)} ms (median, Node wasm, not a measurement)`,
  );
}
console.log(failed ? `FAIL (${failed} checks)` : `PASS (worst single mask ${worst.toFixed(4)})`);
process.exit(failed ? 1 : 0);
