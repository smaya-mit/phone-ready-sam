// AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
// Browser demo UI: pick a processor (GPU or CPU) and one of its three models (ours, EdgeSAM-3x,
// FP32), pick a photo, tap or drag to segment. The SAM steps live in sam.js (checked against
// Python by test/check.mjs); this file is the canvas, the controls and the results panel.

// Every file goes through signed(): on a private Hugging Face Space it adds the page's signed
// key (see index.html); locally it returns the URL unchanged.
const signed = (u) => (self.signed ? self.signed(u) : u);
const abs = (u) => new URL(u, import.meta.url).href;
const { Sam, encoderInput, longestSideShape } = await import(signed(abs("./sam.js")));

const MAX_SIDE = 1024; // big phone photos are scaled down first; masks are made at this size
const THREADS = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;
// A browser can have the WebGPU API but no usable GPU (a blocklisted driver, hardware
// acceleration off): only an actual adapter counts.
const HAS_GPU = await (async () => {
  try {
    return !!(navigator.gpu && (await navigator.gpu.requestAdapter()));
  } catch {
    return false;
  }
})();
const TOUCH = matchMedia("(pointer: coarse)").matches;
const OLD_KEYS = { headline: "cpu_v4", fp32: "cpu_fp32", gpu: "gpu_g4" }; // earlier links

// One onnxruntime-web build per page: the plain one for the CPU, the WebGPU one for the GPU
// (switching processor reloads the page, see buildTabs). Loaded once the processor is known.
async function loadRuntime(ep) {
  const gpu = ep === "webgpu";
  const ort = await import(signed(abs(gpu ? "./vendor/ort/ort.webgpu.min.mjs" : "./vendor/ort/ort.wasm.min.mjs")));
  const build = gpu ? "ort-wasm-simd-threaded.asyncify" : "ort-wasm-simd-threaded";
  // Exact, absolute URLs: ORT resolves relative paths against its own file
  ort.env.wasm.wasmPaths = { mjs: signed(abs(`./vendor/ort/${build}.mjs`)), wasm: signed(abs(`./vendor/ort/${build}.wasm`)) };
  ort.env.wasm.numThreads = THREADS; // 4 = the project's phone profile; 1 if not isolated
  return ort;
}

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d", { willReadFrequently: true });

const app = {
  manifest: null,
  ort: null,
  ep: null, // "webgpu" / "wasm": the processor this page runs on
  current: null, // encoder key
  sam: null, // the loaded encoder's Sam (one at a time)
  samKey: null,
  decoders: {}, // "l0" / "edgesam" -> decoder session (CPU side)
  decoderBytes: {},
  image: null,
  imageKey: null,
  encodedFor: null, // imageKey the loaded encoder last encoded
  times: {}, // encoder key -> last encode ms on this device
  load: {}, // encoder key -> ms from download start to ready (first load)
  sample: null,
  mode: "object",
  points: [],
  box: null,
  drag: null,
  mask: null,
};
const E = (k) => app.manifest.encoders[k];
const keysFor = (ep) => Object.keys(app.manifest.encoders).filter((k) => E(k).ep === ep);

function busy(text) {
  $("busy").hidden = !text;
  if (text) $("busy-text").textContent = text;
}

async function fetchWithProgress(url, label) {
  const res = await fetch(signed(url));
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const buf = new Uint8Array(total);
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf.set(value, got);
    got += value.length;
    busy(`Downloading ${label}… ${Math.round((100 * got) / total)}%`);
  }
  return buf;
}

async function getSam(key) {
  if (app.samKey === key) return app.sam;
  // One encoder session at a time: frees its GPU buffers, and lets ORT reuse its WebAssembly
  // memory for the next one instead of growing (it never shrinks).
  if (app.sam) await app.sam.encoder.release();
  app.sam = app.samKey = app.encodedFor = null;
  const m = E(key);
  const fam = m.decoder;
  for (const f of Object.keys(app.decoders)) {
    if (f !== fam) { // L0 and EdgeSAM have different decoders; keep only the one in use
      await app.decoders[f].release();
      delete app.decoders[f];
    }
  }
  if (!app.decoders[fam]) {
    // The decoder is loaded first and not counted in the encoder's time.
    const d = app.manifest.decoders[fam];
    app.decoderBytes[fam] ??= await fetchWithProgress(`models/${d.file}`, `the ${fam === "l0" ? "L0" : "EdgeSAM"} decoder`);
    busy("Preparing the decoder…");
    app.decoders[fam] = await Sam.session(app.ort, app.decoderBytes[fam]);
  }
  let t = performance.now();
  const enc = await fetchWithProgress(`models/${m.file}`, `${m.label} (${m.size_mb} MB)`);
  busy(`Preparing ${m.label}…`);
  const encoder = await Sam.session(app.ort, enc, { executionProviders: [app.ep] });
  const sam = new Sam(app.ort, encoder, app.decoders[fam], { encoderSize: m.size, scoreOutput: m.score_output });
  if (app.ep === "webgpu") {
    // The first GPU run compiles its shaders (seconds); do it now, as part of "ready in".
    busy(`Preparing ${m.label} (first GPU run)…`);
    await sam.setImage(new Float32Array(3 * m.size * m.size), m.size, m.size);
  }
  app.load[key] ??= performance.now() - t; // keep the first load: later ones come from the cache
  app.sam = sam;
  app.samKey = key;
  render();
  return sam;
}

/** Scale the photo so its longest side is at most MAX_SIDE; returns a canvas. */
function workingImage(bitmap) {
  const s = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const c = document.createElement("canvas");
  c.width = Math.round(bitmap.width * s);
  c.height = Math.round(bitmap.height * s);
  const g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.drawImage(bitmap, 0, 0, c.width, c.height);
  return c;
}

/** Resize to the encoder's frame (longest side 512 for L0, 1024 for EdgeSAM) and normalize. */
function encoderData(img, size) {
  const [nh, nw] = longestSideShape(img.height, img.width, size);
  const c = document.createElement("canvas");
  c.width = nw;
  c.height = nh;
  const g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.drawImage(img, 0, 0, nw, nh);
  return encoderInput(g.getImageData(0, 0, nw, nh).data, nh, nw, 4, size);
}

async function ensureEncoded() {
  if (!app.image) return null;
  const key = app.current;
  const sam = await getSam(key);
  if (app.encodedFor !== app.imageKey) {
    busy(`Encoding with ${E(key).label}…`);
    await new Promise((r) => setTimeout(r, 30)); // let the overlay paint
    app.times[key] = await sam.setImage(encoderData(app.image, E(key).size), app.image.height, app.image.width);
    app.encodedFor = app.imageKey;
    render();
  }
  return sam;
}

async function segment() {
  if (!app.points.length && !app.box) {
    app.mask = null;
    draw();
    return;
  }
  try {
    const sam = await ensureEncoded();
    if (!sam) return;
    busy(null);
    const r = await sam.predict(app.points, app.box);
    app.mask = r.mask;
    const score = E(app.current).decoder === "edgesam" ? "stability score" : "predicted IoU";
    $("last").textContent = `${E(app.current).label}: mask in ${r.ms.toFixed(0)} ms (decoder), ${score} ${r.score.toFixed(3)}.`;
  } catch (e) {
    showError(e);
  } finally {
    busy(null);
    draw();
  }
}

function draw() {
  if (!app.image) return;
  const { width: w, height: h } = app.image;
  canvas.width = w;
  canvas.height = h;
  ctx.drawImage(app.image, 0, 0);
  if (app.mask) {
    const overlay = ctx.getImageData(0, 0, w, h);
    const d = overlay.data;
    for (let i = 0; i < app.mask.length; i++) {
      if (app.mask[i]) {
        const j = i * 4;
        d[j] = d[j] * 0.4 + 109 * 0.6;
        d[j + 1] = d[j + 1] * 0.4 + 94 * 0.6;
        d[j + 2] = d[j + 2] * 0.4 + 252 * 0.6;
      }
    }
    ctx.putImageData(overlay, 0, 0);
  }
  const r = Math.max(5, Math.round(w / 120));
  for (const p of app.points) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
    ctx.fillStyle = p.label ? "#16a34a" : "#dc2626";
    ctx.fill();
    ctx.lineWidth = Math.max(2, r / 3);
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
  }
  const b = app.drag || app.box;
  if (b) {
    ctx.lineWidth = Math.max(2, w / 400);
    ctx.strokeStyle = "#facc15";
    ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
  }
}

const ROLE = { ours: "Ours", baseline: "Mobile baseline", original: "Original" };
const sec = (ms, d = 2) => (ms == null ? "–" : ms >= 1000 ? `${(ms / 1000).toFixed(d)} s` : `${ms.toFixed(0)} ms`);

const nums = (miou) => miou.split("/").map(Number); // "79.31 / 56.41" -> [79.31, 56.41]
const signed2 = (d) => (Math.abs(d) < 0.005 ? "±0.00" : (d > 0 ? "+" : "−") + Math.abs(d).toFixed(2));

function render() {
  const keys = keysFor(app.ep);
  for (const c of $("cards").children) c.classList.toggle("on", c.dataset.key === app.current);
  const gpu = app.ep === "webgpu";
  $("panel-title").textContent = gpu ? "GPU: accuracy, size and speed" : "CPU: accuracy, size and speed";
  const [ours, fp32] = [keys.find((k) => E(k).role === "ours"), keys.find((k) => E(k).role === "original")];
  const ref = nums(E(fp32).miou);
  // One scale for every bar in the panel, so a longer bar always means a longer time.
  const scale = Math.max(...keys.flatMap((k) => [app.times[k] || 0, E(k).phone_ms]));
  const bar = (label, v, max) =>
    `<div class="bar-line"><span>${label}</span><div class="bar"><i style="width:${v ? Math.max(4, (100 * v) / max) : 0}%"></i></div><span class="val">${sec(v)}</span></div>`;
  // Accuracy and size lead (the project's claims); speed follows, smaller.
  $("rows").innerHTML = keys
    .map((k) => {
      const m = E(k);
      const [b, p] = nums(m.miou);
      const isRef = k === fp32;
      const db = b - ref[0], dp = p - ref[1];
      const same = Math.abs(db) < 0.1 && Math.abs(dp) < 0.1; // within noise on the eval split
      const acc = isRef
        ? `<span class="delta">the reference${m.miou_note ? "*" : ""}</span>`
        : `<span class="delta ${same ? "same" : "down"}">${same ? "= FP32: " : ""}${signed2(db)} / ${signed2(dp)} vs FP32</span>`;
      const size = isRef ? `<span class="delta">—</span>` : `<span class="delta good">${(E(fp32).size_mb / m.size_mb).toFixed(1)}× smaller</span>`;
      return `<div class="row ${m.role} ${k === app.current ? "on" : ""}">
        <div class="row-head"><span class="row-name">${m.label}</span><span class="tag ${m.role}">${ROLE[m.role]}</span></div>
        <div class="kpis">
          <div class="kpi"><span class="kpi-label">Accuracy · box / point</span><b>${m.miou}</b>${acc}</div>
          <div class="kpi"><span class="kpi-label">Encoder size</span><b>${m.size_mb} MB</b>${size}</div>
        </div>
        <div class="speed">
          <span class="kpi-label">Encode time${app.load[k] ? ` · ready in ${sec(app.load[k], 1)} here` : ""}</span>
          ${bar("This device", app.times[k], scale)}
          ${bar("iPhone", m.phone_ms, scale)}
        </div>
      </div>`;
    })
    .join("");
  // The summary: accuracy and size first, then speed (ratios only within this processor).
  const O = E(ours), F = E(fp32);
  const smaller = (F.size_mb / O.size_mb).toFixed(1);
  const name = O.short;
  const say = [
    gpu
      ? `${name} keeps FP32's accuracy (${O.miou} vs ${F.miou}) in a ${smaller}× smaller file, and on the iPhone's GPU it encodes ${(F.phone_ms / O.phone_ms).toFixed(2)}× as fast.`
      : `${name} is ${smaller}× smaller and within 0.4 mIoU of FP32 (${O.miou} vs ${F.miou}). On the iPhone's CPU it is about as fast as FP32 once FP32 gets the same memory layout (1.02×, see below).`,
  ];
  if (app.times[ours] && app.times[fp32])
    say.push(`On this device's ${gpu ? "GPU" : "CPU"}: ${(app.times[fp32] / app.times[ours]).toFixed(2)}× as fast as FP32.`);
  $("verdict").hidden = false;
  $("verdict").textContent = say.join(" ");
  $("explain-body").innerHTML = explanation(gpu, keys);
}

function explanation(gpu, keys) {
  const fp32 = keys.find((k) => E(k).role === "original");
  return `
    <ul>
      <li><b>This device</b>: one encode of the photo, timed in this browser. It changes from run to
        run and with the phone's temperature; compare models only within this panel.</li>
      <li><b>iPhone</b>: our measured median on an iPhone 16 Pro Max (Safari), one model per
        fresh tab, 20+ timed runs each, all three models in one session (<code>${E(keys[0]).phone_session}</code>).</li>
      <li><b>Ready in</b>: download plus setup of the encoder${gpu ? ", plus a first run that compiles the GPU code" : ""}.
        It depends on the network and is shorter when the file is cached.</li>
      <li><b>mIoU box / point</b>: accuracy on our 1,000 COCO eval images, prompted with each object's
        box or with one point at its center, measured on the iPhone (sessions ${[...new Set(keys.map((k) => E(k).miou_session))].map((x) => `<code>${x}</code>`).join(", ")}).
        ${E(fp32).miou_note ? `*FP32: ${E(fp32).miou_note}.` : ""}</li>
      <li><b>Speedups</b> are only computed within one processor. GPU and CPU runs come from
        different sessions and setups, so this page never compares them.</li>
    </ul>
    ${gpu
      ? `<p><b>Why G4 is faster</b>: it computes in FP16 (half precision), which is what speeds it up
          (all-FP16 is about 1.6–1.7× faster than FP32 on the iPhone GPU). Its INT8 weights make the file
          4× smaller but not faster. Its 20 long convolutions stay in FP32: in FP16 the stage 3–4
          projection convs lose precision (large partial sums that cancel), which costs accuracy.
          With them in FP32, G4 matches FP32's accuracy on the iPhone.</p>
         <p><b>Why FP32 may crash</b>: 117 MB of weights plus FP32 activations is close to what iOS
          Safari allows a tab, so the tab can be killed (it did 3 times out of 4 in our runs).</p>`
      : `<p><b>About V4's CPU speed</b>: on the iPhone's CPU, V4 encodes about 1.18× as fast as
          this FP32 file. That gain is a memory-layout effect: ONNX Runtime runs the neck's
          upsampling in a faster channels-last layout for the INT8 model only. Given the same layout,
          FP32 is within 2% of V4 (session <code>3cae03386b</code>). So on this CPU, INT8 makes the
          model 3.8× smaller, not faster.</p>`}
    <p>EdgeSAM-3x is a different, smaller model (1024×1024 input); it is faster but less accurate.</p>`;
}

function showError(e) {
  console.error(e);
  busy(null);
  $("last").textContent = `Error: ${e.message || e}` + (app.ep === "webgpu" ? " (the CPU tab works in every browser)" : "");
}

async function setImageFrom(source, key) {
  try {
    busy("Opening the photo…");
    const bitmap = await createImageBitmap(source, { imageOrientation: "from-image" });
    app.image = workingImage(bitmap);
    app.imageKey = key;
    app.points = [];
    app.box = null;
    app.mask = null;
    draw();
    await ensureEncoded();
  } catch (e) {
    showError(e);
  } finally {
    busy(null);
  }
}

function toImage(ev) {
  const r = canvas.getBoundingClientRect();
  return { x: ((ev.clientX - r.left) / r.width) * canvas.width, y: ((ev.clientY - r.top) / r.height) * canvas.height };
}

function wireCanvas() {
  canvas.addEventListener("pointerdown", (ev) => {
    if (!app.image) return;
    const p = toImage(ev);
    if (app.mode === "box") {
      canvas.setPointerCapture(ev.pointerId);
      app.drag = [p.x, p.y, p.x, p.y];
      app.dragStart = p;
    } else {
      app.points.push({ x: p.x, y: p.y, label: app.mode === "object" ? 1 : 0 });
      segment();
    }
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (!app.drag) return;
    const p = toImage(ev);
    const s = app.dragStart;
    app.drag = [Math.min(s.x, p.x), Math.min(s.y, p.y), Math.max(s.x, p.x), Math.max(s.y, p.y)];
    draw();
  });
  const end = () => {
    if (!app.drag) return;
    const b = app.drag;
    app.drag = null;
    if (b[2] - b[0] > 4 && b[3] - b[1] > 4) {
      app.box = b;
      segment();
    } else draw();
  };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
}

function wireControls() {
  for (const b of document.querySelectorAll("[data-mode]")) {
    b.addEventListener("click", () => {
      app.mode = b.dataset.mode;
      document.querySelectorAll("[data-mode]").forEach((x) => x.classList.toggle("on", x === b));
    });
  }
  $("clear").addEventListener("click", () => {
    app.points = [];
    app.box = null;
    app.mask = null;
    $("last").textContent = "";
    draw();
  });
  $("file").addEventListener("change", (ev) => {
    const f = ev.target.files[0];
    if (f) {
      document.querySelectorAll(".samples img").forEach((x) => x.classList.remove("on"));
      app.sample = null;
      setImageFrom(f, `file:${f.name}:${f.size}:${f.lastModified}`);
    }
  });
}

/** Reload on the other processor (one onnxruntime-web instance per page: two crashed an iPhone tab). */
function switchTo(key) {
  sessionStorage.setItem("samDemoSwitch", JSON.stringify({ load: app.load, times: app.times, sample: app.sample }));
  const u = new URL(location.href);
  u.searchParams.set("encoder", key); // keeps the Space's signed key
  busy("Switching processor (reloading the page)…");
  location.replace(u.href);
}

function buildTabs() {
  for (const b of document.querySelectorAll(".tabs button")) {
    const ep = b.dataset.ep;
    b.classList.toggle("on", ep === app.ep);
    b.setAttribute("aria-selected", ep === app.ep);
    if (ep === "webgpu" && !HAS_GPU) {
      b.disabled = true;
      b.querySelector(".tab-sub").textContent = navigator.gpu ? "no usable GPU in this browser" : "no WebGPU in this browser";
    }
    b.addEventListener("click", () => ep !== app.ep && switchTo(app.manifest.default[ep]));
  }
  const note = $("tab-note");
  if (app.ep === "webgpu") {
    note.className = "tab-note warn";
    note.textContent = "⚠ FP32 on the GPU often crashes phone browsers (it runs out of memory). We don't suggest trying it on a phone; G4 and EdgeSAM run fine.";
  } else {
    note.className = "tab-note";
    note.textContent = `Runs on the CPU with WebAssembly (${THREADS} thread${THREADS > 1 ? "s" : ""}). Works in every browser; slower than the GPU on phones.`;
  }
}

function buildCards() {
  const box = $("cards");
  for (const key of keysFor(app.ep)) {
    const m = E(key);
    const b = document.createElement("button");
    b.className = "card";
    b.dataset.key = key;
    b.setAttribute("role", "radio");
    // Full card on wide screens; on a phone (CSS) only the tag, the short name and the size.
    b.innerHTML = `<span class="tag ${m.role}"><span class="long">${ROLE[m.role]}</span><span class="short">${m.role === "baseline" ? "Baseline" : ROLE[m.role]}</span></span>
      <span class="name"><span class="long">${m.label}</span><span class="short">${m.short}${m.warn ? " ⚠" : ""}</span></span>
      <span class="facts"><span class="fact-size">${m.size_mb} MB</span><span class="fact-more"> · mIoU ${m.miou} · iPhone ${sec(m.phone_ms)}</span></span>
      ${m.warn ? `<span class="warn-badge">⚠ ${m.warn}</span>` : ""}`;
    b.addEventListener("click", async () => {
      if (key === app.current) return;
      if (m.warn && TOUCH && !confirm(`${m.label} on the GPU: ${m.warn.toLowerCase()}. Load it anyway?`)) return;
      app.current = key;
      render();
      await segment(); // re-encodes this photo with the new encoder if needed
      if (!app.points.length && !app.box) {
        try {
          await ensureEncoded();
        } catch (e) {
          showError(e);
        } finally {
          busy(null);
        }
      }
    });
    box.appendChild(b);
  }
}

function buildSamples() {
  const credits = app.manifest.sample_credits || [];
  $("photo-credits").innerHTML = credits
    .map((c, i) => `<a href="${c.flickr}" target="_blank" rel="noopener">photo ${i + 1}</a> (<a href="${c.license_url}" target="_blank" rel="noopener">${c.license}</a>)`)
    .join(", ");
  const box = $("samples");
  for (const s of app.manifest.samples) {
    const img = document.createElement("img");
    img.crossOrigin = "anonymous"; // the Space serves photos from a CDN; COEP needs CORS mode
    img.src = signed(`samples/${s}`);
    img.alt = "Sample photo";
    img.addEventListener("click", async () => {
      box.querySelectorAll("img").forEach((x) => x.classList.toggle("on", x === img));
      app.sample = s;
      const blob = await (await fetch(img.src)).blob(); // img.src is already signed
      setImageFrom(blob, `sample:${s}`);
    });
    box.appendChild(img);
  }
}

async function main() {
  try {
    app.manifest = await (await fetch(signed("models/models.json"))).json();
    // ?encoder=gpu_g4 (etc.) opens on that model; otherwise G4 on the GPU, or V4 without WebGPU
    let asked = new URLSearchParams(location.search).get("encoder");
    asked = OLD_KEYS[asked] || asked;
    const ok = (k) => app.manifest.encoders[k] && (E(k).ep !== "webgpu" || HAS_GPU);
    app.current = ok(asked) ? asked : app.manifest.default[HAS_GPU ? "webgpu" : "wasm"];
    app.ep = E(app.current).ep;
    busy(app.ep === "webgpu" ? "Loading the WebGPU runtime…" : "Loading the runtime…");
    app.ort = await loadRuntime(app.ep);
    const carried = JSON.parse(sessionStorage.getItem("samDemoSwitch") || "null");
    sessionStorage.removeItem("samDemoSwitch");
    if (carried) Object.assign(app, { load: carried.load, times: carried.times });
    buildTabs();
    buildCards();
    buildSamples();
    wireControls();
    wireCanvas();
    render();
    $("env").textContent =
      `onnxruntime-web ${app.ort.env.versions?.web ?? ""} · ${app.ep === "webgpu" ? "WebGPU" : "WebAssembly"}` +
      ` · ${THREADS} CPU thread${THREADS > 1 ? "s" : ""}` +
      (self.crossOriginIsolated ? "" : " (page not cross-origin isolated)") +
      (HAS_GPU ? "" : navigator.gpu ? " · WebGPU is present but found no usable GPU, so the CPU only" : " · no WebGPU in this browser");
    if (self !== top) {
      // Inside Hugging Face's frame: offer the same (signed) page in its own tab, full screen.
      $("fullscreen").href = location.href;
      $("fullscreen").hidden = false;
    }
    const imgs = [...$("samples").querySelectorAll("img")];
    const i = Math.max(0, app.manifest.samples.indexOf(carried?.sample));
    if (imgs[i]) imgs[i].click();
    else busy(null);
  } catch (e) {
    showError(e);
  }
}

main();
