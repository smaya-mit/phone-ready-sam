// AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
// On-device encoder benchmark: the compressed L0 encoders vs EdgeSAM-3x (and FP32 L0) on
// this device's GPU (WebGPU) or CPU (WebAssembly). One model in memory at a time, interleaved
// rounds, speedups only within one backend on one device. models/bench.json and models/bench/
// come from scripts/prepare_web_demo.py.
//   bench.html?ep=webgpu|wasm&rounds=3&warmup=3&runs=10&models=a,b&auto=1&report=1
// auto=1 keeps progress in localStorage: if the tab dies (iOS Safari does, see
// test/gpu_stress.html), the reloaded page marks that model "crashed" for that round and goes
// on. report=1 posts the summary to the laptop (src/eval_on_device.py saves it). fresh=1 starts
// over (and is then removed from the address). tag=... is copied into the results; close=1 closes
// the tab when done. test/bench_steps.html uses these to run one model per fresh tab.
const signed = (u) => (self.signed ? self.signed(u) : u);
const abs = (u) => new URL(u, import.meta.url).href;
const get = (u) => fetch(signed(abs(u)));
const q = new URLSearchParams(location.search);
const EP = q.get("ep") === "wasm" ? "wasm" : "webgpu";
const WARMUP = +(q.get("warmup") || 3);
const RUNS = +(q.get("runs") || 10);
const $ = (id) => document.getElementById(id);
const logEl = $("log");
// With auto=1 the log lives in the saved state (it survives a tab crash); report=1 also sends
// each line to the laptop's console.
let saved_log = null;
const log = (s) => {
  logEl.textContent += s + "\n"; logEl.scrollTop = 1e9; console.log(s);
  if (saved_log) saved_log.push(s);
  if (q.get("report")) fetch("/api/log", { method: "POST", body: `bench ${EP}: ${s}`, keepalive: true }).catch(() => {});
};
const MAX_CRASHES = 2; // a model that crashed the tab this often is skipped for the remaining rounds
$("warm").textContent = WARMUP;
$("runs").textContent = RUNS;
$("rounds").value = q.get("rounds") || 3;
for (const r of document.querySelectorAll("input[name=ep]")) {
  r.checked = r.value === EP;
  r.onchange = () => { q.set("ep", r.value); q.delete("models"); location.search = q; };
}

const ort = await import(signed(abs(EP === "webgpu" ? "./vendor/ort/ort.webgpu.min.mjs" : "./vendor/ort/ort.wasm.min.mjs")));
const build = EP === "webgpu" ? "ort-wasm-simd-threaded.asyncify" : "ort-wasm-simd-threaded";
ort.env.wasm.wasmPaths = {
  mjs: signed(abs(`./vendor/ort/${build}.mjs`)),
  wasm: signed(abs(`./vendor/ort/${build}.wasm`)),
};
ort.env.wasm.numThreads = self.crossOriginIsolated ? 4 : 1;
ort.env.logLevel = "warning";

const bench = await (await get("models/bench.json")).json();
const entries = bench.models.filter((m) => m.ep === EP);
const wanted = q.get("models") ? q.get("models").split(",") : entries.filter((m) => m.default).map((m) => m.key);
for (const m of entries) {
  const l = document.createElement("label");
  l.innerHTML = `<input type="checkbox" value="${m.key}" ${wanted.includes(m.key) ? "checked" : ""}> ${m.label} <span class="note">(${m.size_mb} MB)</span>`;
  $("models").append(l);
}

const pct = (xs, p) => { const s = [...xs].sort((a, b) => a - b); const i = (s.length - 1) * p; const lo = Math.floor(i); return s[lo] + (s[Math.ceil(i)] - s[lo]) * (i - lo); };
const cosine = (a, b) => { let d = 0, na = 0, nb = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return d / Math.sqrt(na * nb); };
const inputs = {};
async function input(size) {
  if (!inputs[size]) inputs[size] = new Float32Array(await (await get(`models/bench/input_${size}.bin`)).arrayBuffer());
  return inputs[size];
}

async function adapterInfo() {
  if (EP !== "webgpu" || !navigator.gpu) return "";
  const a = await navigator.gpu.requestAdapter();
  const i = a?.info || {};
  return [i.vendor, i.architecture, i.device, i.description].filter(Boolean).join(" ");
}

async function once(m) {
  const bytes = new Uint8Array(await (await get(`models/${m.file}`)).arrayBuffer());
  const x = await input(m.size);
  const tensor = new ort.Tensor("float32", x, [1, 3, m.size, m.size]);
  const free = (o) => { for (const v of Object.values(o)) v.dispose(); };
  let t = performance.now();
  const s = await ort.InferenceSession.create(bytes, { executionProviders: [EP], graphOptimizationLevel: m.opt || "all" }); // per model, see bench.json
  const createMs = performance.now() - t;
  const feed = { [s.inputNames[0]]: tensor };
  t = performance.now();
  let out = await s.run(feed);
  const firstMs = performance.now() - t;
  const emb = Float32Array.from(out[s.outputNames[0]].data);
  free(out);
  for (let i = 1; i < WARMUP; i++) free(await s.run(feed));
  const times = [];
  for (let i = 0; i < RUNS; i++) {
    t = performance.now();
    out = await s.run(feed);
    times.push(performance.now() - t);
    free(out);
  }
  await s.release();
  return { createMs, firstMs, times, emb };
}

function render(res) {
  const ref = (fam) => res.find((r) => r.family === fam && r.reference && r.times.length);
  const edge = ref("edgesam"), fp32 = ref("l0-fp32");
  let h = "<tr><th>Model</th><th>MB</th><th>Ready ms</th><th>Encode median</th><th>p10–p90</th><th>vs EdgeSAM-3x</th><th>vs FP32 L0</th><th>Agrees</th><th>Status</th></tr>";
  for (const r of res) {
    const status = r.error ? "error" : r.crashes ? `crashed ×${r.crashes}` : "ok";
    if (!r.times.length) { h += `<tr><td>${r.label}</td><td colspan="7">${r.error || (r.crashes ? "no completed rounds" : "not run yet")}</td><td>${status}</td></tr>`; continue; }
    const med = pct(r.times, 0.5);
    const sp = (b) => (b ? (pct(b.times, 0.5) / med).toFixed(2) + "×" : "–");
    h += `<tr><td>${r.label}</td><td>${r.size_mb}</td><td>${pct(r.ready, 0.5).toFixed(0)}</td><td>${med.toFixed(0)} ms</td>` +
      `<td>${pct(r.times, 0.1).toFixed(0)}–${pct(r.times, 0.9).toFixed(0)}</td><td>${sp(edge)}</td><td>${sp(fp32)}</td>` +
      `<td>${r.cosine == null ? "–" : r.cosine.toFixed(4)}</td><td>${status}</td></tr>`;
  }
  $("table").innerHTML = h;
}

async function run() {
  $("go").disabled = true;
  const keys = [...document.querySelectorAll("#models input:checked")].map((c) => c.value);
  const rounds = +$("rounds").value;
  const KEY = `bench:${EP}:${rounds}:${keys.join(",")}`;
  if (q.get("auto") && localStorage.getItem(KEY + ":done")) {
    // Safari reloaded the tab after the run finished: don't start it again
    log("This run already finished and its results were sent. Add fresh=1 to the address to run it again.");
    $("go").disabled = false;
    return;
  }
  const saved = q.get("auto") && JSON.parse(localStorage.getItem(KEY) || "null");
  const st = saved || {
    k: 0, j: 0, running: false, log: [],
    res: entries.filter((m) => keys.includes(m.key)).map((m) => ({ ...m, ready: [], times: [], cosine: null, crashes: 0 })),
    meta: { ep: EP, adapter: await adapterInfo(), userAgent: navigator.userAgent, crossOriginIsolated: self.crossOriginIsolated, warmup: WARMUP, runs: RUNS, rounds, date: new Date().toISOString(), ort: ort.env.versions?.web },
  };
  const res = st.res, meta = st.meta;
  st.log ||= [];
  if (saved) logEl.textContent = st.log.map((l) => l + "\n").join(""); // the log from before the crash
  saved_log = q.get("auto") ? st.log : null;
  const save = () => q.get("auto") && localStorage.setItem(KEY, JSON.stringify(st));
  const next = () => { if (++st.j >= res.length) { st.j = 0; st.k++; } };
  if (st.running) { // the tab died while this model ran: skip it this round
    const r = res[(st.j + st.k) % res.length];
    r.crashes++;
    log(`round ${st.k + 1}: ${r.key} CRASHED the tab (crash ${r.crashes}${r.crashes >= MAX_CRASHES ? ", skipped from now on" : ""})`);
    st.running = false;
    next();
    save();
  }
  log(`${EP} ${meta.adapter} · ${rounds} rounds × ${res.length} models${saved ? " (resumed)" : ""}`);
  render(res);
  for (; st.k < rounds; next()) {
    {
      const r = res[(st.j + st.k) % res.length];
      if (r.error || r.crashes >= MAX_CRASHES) continue;
      log(`round ${st.k + 1}: ${r.key} starting`);
      st.running = true;
      save();
      try {
        const o = await once(r);
        r.ready.push(o.createMs + o.firstMs);
        r.times.push(...o.times);
        if (r.cosine == null) {
          const refBuf = await (await get(`models/bench/${r.ref}`)).arrayBuffer();
          r.cosine = cosine(o.emb, new Float32Array(refBuf));
        }
        log(`round ${st.k + 1}: ${r.key} ready ${(o.createMs + o.firstMs).toFixed(0)} ms, median ${pct(o.times, 0.5).toFixed(0)} ms`);
      } catch (e) {
        r.error = String(e.message || e);
        log(`${r.key}: ERROR ${r.error}`);
      }
      st.running = false;
      save();
      render(res);
    }
  }
  const summary = res.map((r) => ({
    key: r.key, label: r.label, variant: r.variant, family: r.family, input_size: r.size, file: r.file, size_mb: r.size_mb, error: r.error,
    ready_ms_median: r.ready.length ? pct(r.ready, 0.5) : null,
    median_ms: r.times.length ? pct(r.times, 0.5) : null,
    p10_ms: r.times.length ? pct(r.times, 0.1) : null,
    p90_ms: r.times.length ? pct(r.times, 0.9) : null,
    n_runs: r.times.length, cosine_vs_laptop: r.cosine, crashes: r.crashes,
    times_ms: r.times, ready_ms: r.ready, // raw, so passes from separate tabs can be pooled
  }));
  if (q.get("tag")) meta.tag = q.get("tag");
  $("json").value = JSON.stringify({ meta, results: summary }, null, 1);
  localStorage.removeItem(KEY);
  if (q.get("auto")) localStorage.setItem(KEY + ":done", new Date().toISOString());
  if (q.get("report")) {
    try {
      await fetch("/api/bench", { method: "POST", body: $("json").value });
      log("sent to the laptop");
    } catch (e) { log(`could not send: ${e.message || e}`); }
  }
  $("copy").disabled = false;
  $("go").disabled = false;
  log("DONE");
  if (q.get("close")) { log("closing this tab…"); setTimeout(() => window.close(), 1500); }
}
$("go").onclick = run;
$("copy").onclick = async () => { $("json").select(); try { await navigator.clipboard.writeText($("json").value); } catch { document.execCommand("copy"); } };
if (q.get("fresh")) {
  for (const k of Object.keys(localStorage)) if (k.startsWith("bench:")) localStorage.removeItem(k);
  // drop fresh=1 from the address, so Safari's reload after a crash resumes instead of restarting
  q.delete("fresh");
  history.replaceState(null, "", `${location.pathname}?${q}`);
}
if (q.get("auto")) run();
