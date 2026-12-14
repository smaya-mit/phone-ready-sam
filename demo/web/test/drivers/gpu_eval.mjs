// AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
// Drives demo/web/test/gpu_eval.html for src/eval_webgpu.py in headless Chrome (real GPU, WebGPU):
//   node gpu_eval.mjs http://localhost:8770/test/gpu_eval.html
// Same as opening the URL eval_webgpu.py prints in Chrome; this just needs no window.
import { chromium } from "playwright-core";
const b = await chromium.launch({ channel: "chrome", headless: true });
const pg = await b.newPage();
pg.on("console", (m) => console.log(m.text()));
await pg.goto(process.argv[2]);
await pg.waitForFunction(() => /DONE|ERROR/.test(document.getElementById("out").textContent), null, { timeout: 0, polling: 2000 });
await b.close();
