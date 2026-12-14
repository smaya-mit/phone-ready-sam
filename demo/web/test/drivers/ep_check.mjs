// AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
// Drives demo/web/test/ep_check.html: does every node of an encoder run on WebGPU (not the CPU)?
//   node ep_check.mjs "http://localhost:8771/test/ep_check.html?model=l0_encoder.fp32_static.onnx&runs=6&verbose=1"
// Prints ORT's node-placement lines ("All nodes placed on [WebGpuExecutionProvider]. Number of
// nodes: N") and a RESULT line: WebGPU vs wasm run time and the largest output difference.
import { chromium } from "playwright-core";
const b = await chromium.launch({ channel: "chrome", headless: true });
const pg = await b.newPage();
pg.on("console", (m) => {
  const t = m.text();
  if (/placement|placed on|assigned/i.test(t)) console.log("LOG " + t.slice(0, 400));
  else if (t.startsWith("RESULT") || t.startsWith("ERROR")) console.log(t);
});
await pg.goto(process.argv[2]);
await pg.waitForFunction(() => /DONE|ERROR/.test(document.getElementById("out").textContent), null, { timeout: 0, polling: 1000 });
await b.close();
