# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Make report v2's Phase 4 figures (phone and GPU ladder). Writes docs/report-v2/figures/r*.

Data figures read results/results.csv, results/per_instance/ and results/fp16_convs/; the only
hand-typed input is which logged run (session) each figure shows, listed below with the
decision that reports it. r1 is a schematic of the method, not a measurement.

    r1_ladder_tree       the shared trunk, the CPU branch (V1-V4) and the GPU branch (G1-G4)
    r2_gpu_ladder        GPU rungs vs FP32, select split, laptop GPU, paired 95% CIs
    r3_conv_sweep        how many long convs stay FP32: accuracy and iPhone GPU time
    r4_phone             accuracy vs iPhone encode time, CPU and GPU panels apart
    r5_speed_sources     where the phone speedups come from: layout (CPU), FP16 math (GPU)
    r6_fp16_error        why the long convs fail in FP16: lost precision, not overflow

Usage: uv run scripts/make_report_v2_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_poster_figures as P  # noqa: E402  (palette, rcParams, results.csv reader)

plt = P.plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = ROOT / "docs" / "report-v2" / "figures"
INK, INK2, OTHER = P.INK, P.INK2, P.OTHER
CPU_C = P.HEAD  # V4, ours on the CPU (blue, as in the v1 figures)
GPU_C = P.GPU  # G4, ours on the GPU (aqua, as V5 was)
EDGE = P.EDGE
FAIL = "#c9c9c9"

# --- the runs each figure shows -------------------------------------------------------------
# Laptop GPU (Intel Iris Xe, Chrome, onnxruntime-web 1.31.1), select split.
GPU_SELECT = {
    "FP32": ("fp32-4mask-webgpu", "e28a37b784"),
    "G1": ("fp16-webgpu", "630d42d553"),
    "G2": ("w8-fp16-bc-webgpu-all16", "09f13f6ba8"),
    "G3a": ("w8-fp16-bc-webgpu-attn32", "dc63752db4"),
    "conv4096": ("w8-fp16-bc-webgpu-conv4096", "9dc7772382"),
    "conv2048": ("w8-fp16-bc-webgpu-conv2048", "5060769b60"),
    "G4": ("w8-fp16-bc-webgpu", "791be3fadc"),
    "conv512": ("w8-fp16-bc-webgpu-conv512", "960e058ad7"),
}
# Convs kept in FP32 by each reduction threshold (in-channels / groups x kh x kw).
SWEEP = [
    ("conv4096", 1, "≥ 4096"),
    ("conv2048", 10, "≥ 2048"),
    ("G4", 20, "≥ 1024"),
    ("conv512", 33, "≥ 512"),
]
PHONE_GPU_BENCH = "0551b5669a"  # all GPU rungs, one model per fresh tab
PHONE_CPU_BENCH = "5c36d1c919"
CPU_LAYOUT = "3cae03386b"  # fair FP32 (channels-last Resizes) vs V4
GPU_MEMORY = "1086e8f4be"  # G0b (INT8 weights, all FP32) vs FP32, G1, G4
# Eval split, on the iPhone.
PHONE_ACC = {
    "FP32": ("evit-sam-l0", "fp32-4mask-wasm-ondevice", "aedae766ad"),
    "V4": (
        "evit-sam-l0",
        "w8a8-bc-sq-foldonly-mixed-k28-nr-wasm-ondevice",
        "15c110b56a",
    ),
    "V4-attn": (
        "evit-sam-l0",
        "w8a8-bc-sq-foldonly-attn24-wasm-ondevice",
        "15c110b56a",
    ),
    "EdgeSAM CPU": ("edgesam-3x", "fp32-wasm-ondevice", "15c110b56a"),
    "EdgeSAM GPU": ("edgesam-3x", "fp32-webgpu-ondevice", "aedae766ad"),
    "G4": ("evit-sam-l0", "w8-fp16-bc-webgpu-ondevice", "16f50a32e0"),
}
FP16_CHECK = "959421c045"


def row(session: str, kind: str, variant: str, model: str = "evit-sam-l0") -> dict:
    for r in P.R:
        if (
            r["session_id"] == session
            and r["kind"] == kind
            and r["variant"] == variant
            and r["model"] == model
        ):
            return r
    raise KeyError((session, kind, variant, model))


def ms(
    session: str, variant: str, model: str = "evit-sam-l0"
) -> tuple[float, float, float]:
    r = row(session, "latency", variant, model)
    return float(r["median_ms"]), float(r["p10_ms"]), float(r["p90_ms"])


def per_instance(variant: str, session: str) -> dict:
    d = json.loads(row(session, "accuracy", variant)["details"])
    return P.load(ROOT / d["per_instance_file"])


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# --- r1: the ladder as a tree ------------------------------------------------------------------
def r1() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(-7, 62)
    ax.axis("off")

    def box(x, y, w, h, title, sub, color, fill="white", bold=False, dashed=False):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.4,rounding_size=1.6",
                fc=fill,
                ec=color,
                lw=2.2 if bold else 1.3,
                ls="--" if dashed else "-",
            )
        )
        ax.text(
            x + w / 2,
            y + h * 0.66,
            title,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            x + w / 2,
            y + h * 0.27,
            sub,
            ha="center",
            va="center",
            fontsize=8.3,
            color=INK2,
        )

    def arrow(x0, y0, x1, y1, color=INK2):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=11,
                color=color,
                lw=1.2,
            )
        )

    # trunk
    box(
        22,
        51,
        56,
        9,
        "Shared trunk (any chip)",
        "INT8 weights per channel · bias correction · clipping",
        INK,
        fill="#f3f3f3",
    )
    ax.text(
        25,
        44.5,
        "CPU branch: INT8 activations",
        ha="center",
        fontsize=10,
        fontweight="bold",
        color=CPU_C,
    )
    ax.text(25, 41.3, "iPhone CPU (WebAssembly)", ha="center", fontsize=8.5, color=INK2)
    ax.text(
        75,
        44.5,
        "GPU branch: FP16 activations",
        ha="center",
        fontsize=10,
        fontweight="bold",
        color=GPU_C,
    )
    ax.text(75, 41.3, "iPhone GPU (WebGPU)", ha="center", fontsize=8.5, color=INK2)
    arrow(42, 50.5, 27, 46.5, CPU_C)
    arrow(58, 50.5, 73, 46.5, GPU_C)

    cpu = [
        ("V1", "static INT8 calibration"),
        ("V2", "+ bias-corrected weights"),
        ("V3", "+ SmoothQuant"),
        ("V4", "+ 28 sensitive layers FP32"),
    ]
    gpu = [
        ("G1", "all FP16"),
        ("G2", "+ INT8 weights (trunk)"),
        ("G3", "+ some layers FP32"),
        ("G4", "+ 20 long convs FP32"),
    ]
    ys = [31, 22, 13, 4]
    for (n, s), y in zip(cpu, ys):
        last = n == "V4"
        box(8, y, 34, 6.2, n, s, CPU_C, fill="#e8f2fd" if last else "white", bold=last)
    for (n, s), y in zip(gpu, ys):
        last = n == "G4"
        box(58, y, 34, 6.2, n, s, GPU_C, fill="#e0f6f0" if last else "white", bold=last)
    for y0, y1 in zip(ys, ys[1:]):
        arrow(25, y0 - 0.5, 25, y1 + 6.8, CPU_C)
        arrow(75, y0 - 0.5, 75, y1 + 6.8, GPU_C)
    arrow(25, 40.3, 25, 37.8, CPU_C)
    arrow(75, 40.3, 75, 37.8, GPU_C)
    # side rungs, as notes under each branch
    notes = [
        (25, "Side rung V4-attn: only attention\nin FP32. Fails."),
        (
            75,
            "G3a: attention in FP32 (fails)\nG3b: sweep of how many long convs stay FP32 (picks 20)\n"
            "G0b: INT8 weights, all FP32 (speed control)",
        ),
    ]
    for x, t in notes:
        ax.text(
            x, -1.2, t, ha="center", va="top", fontsize=7.6, color=INK2, linespacing=1.3
        )
    fig.tight_layout()
    save(fig, "r1_ladder_tree")


# --- r2: the GPU ladder on the select split ------------------------------------------------------
def r2() -> dict:
    ref = per_instance(*GPU_SELECT["FP32"])
    rungs = [
        ("G1\nFP16", "G1"),
        ("G2\n+INT8 w", "G2"),
        ("G3a\n+attn", "G3a"),
        ("G4\n+20 convs", "G4"),
    ]
    res = {
        k: {p: P.paired(ref, per_instance(*GPU_SELECT[k]), p) for p in ("box", "point")}
        for _, k in rungs
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=False)
    for ax, p, title in [
        (axes[0], "box", "Box prompt"),
        (axes[1], "point", "Point prompt"),
    ]:
        xs = list(range(len(rungs)))
        d = [res[k][p]["diff"] for _, k in rungs]
        lo = [res[k][p]["diff"] - res[k][p]["ci95"][0] for _, k in rungs]
        hi = [res[k][p]["ci95"][1] - res[k][p]["diff"] for _, k in rungs]
        cols = [OTHER, OTHER, FAIL, GPU_C]
        ax.bar(xs, d, color=cols, width=0.62, zorder=3)
        ax.errorbar(
            xs, d, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=3, lw=1.1, zorder=4
        )
        pad = 0.25 if p == "point" else 0.1
        for x, v, l, h in zip(xs, d, lo, hi):
            ax.text(
                x,
                v - l - pad if v < 0 else v + h + pad,
                f"{v:+.2f}",
                ha="center",
                va="top" if v < 0 else "bottom",
                fontsize=10.5,
                fontweight="bold",
            )
        ax.axhline(0, color=INK, lw=1.4, zorder=5)
        ax.axhline(-1, color=GPU_C, ls="--", lw=1.2, zorder=2)
        ax.text(
            3.45, -1.08, "target: ≥ −1", fontsize=9, color=INK2, ha="right", va="top"
        )
        ax.set_xticks(xs, [r[0] for r in rungs], fontsize=9.5)
        ax.set_ylim(-6.6 if p == "point" else -2.75, 0.9)
        ax.set_ylabel("mIoU vs FP32 (points)")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "r2_gpu_ladder")
    return {
        k: {p: (v["diff"], v["ci95"]) for p, v in r.items()} for k, r in res.items()
    }


# --- r3: the conv-threshold sweep ----------------------------------------------------------------
def r3() -> dict:
    ref = per_instance(*GPU_SELECT["FP32"])
    g2 = per_instance(*GPU_SELECT["G2"])
    pts = [
        (
            0,
            "none (G2)",
            P.paired(ref, g2, "point"),
            ms(PHONE_GPU_BENCH, "w8-fp16-bc-webgpu-all16-ondevice"),
        )
    ]
    for k, n, lab in SWEEP:
        v = GPU_SELECT[k][0]
        pts.append(
            (
                n,
                lab,
                P.paired(ref, per_instance(*GPU_SELECT[k]), "point"),
                ms(PHONE_GPU_BENCH, v + "-ondevice"),
            )
        )
    fp32_ms = ms(PHONE_GPU_BENCH, "fp32-static-webgpu-ondevice")[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    n = [p[0] for p in pts]
    d = [p[2]["diff"] for p in pts]
    a.errorbar(
        n,
        d,
        yerr=[
            [p[2]["diff"] - p[2]["ci95"][0] for p in pts],
            [p[2]["ci95"][1] - p[2]["diff"] for p in pts],
        ],
        fmt="-o",
        color=OTHER,
        ecolor=INK2,
        capsize=3,
        ms=6,
        zorder=3,
    )
    a.scatter([20], [d[3]], s=120, color=GPU_C, zorder=5, edgecolor="white", lw=1.5)
    a.annotate(
        "G4",
        (20, d[3]),
        (6, -14),
        textcoords="offset points",
        fontweight="bold",
        color=GPU_C,
    )
    a.axhline(0, color=INK, lw=1.2)
    a.axhline(-1, color=GPU_C, ls="--", lw=1.1)
    a.set_xlabel("Long convs kept in FP32")
    a.set_ylabel("Point mIoU vs FP32")
    a.set_title("Accuracy (select split)", loc="left")
    t = [p[3][0] for p in pts]
    b.errorbar(
        n,
        t,
        yerr=[[p[3][0] - p[3][1] for p in pts], [p[3][2] - p[3][0] for p in pts]],
        fmt="-o",
        color=OTHER,
        ecolor=INK2,
        capsize=3,
        ms=6,
        zorder=3,
    )
    b.scatter([20], [t[3]], s=120, color=GPU_C, zorder=5, edgecolor="white", lw=1.5)
    b.axhline(fp32_ms, color=INK, lw=1.2)
    b.text(33, fp32_ms + 4, f"FP32 {fp32_ms:.0f} ms", ha="right", fontsize=9.5)
    b.set_xlabel("Long convs kept in FP32")
    b.set_ylabel("iPhone GPU encode (ms)")
    b.set_title("Speed (iPhone GPU)", loc="left")
    b.set_ylim(150, 330)
    for ax in (a, b):
        ax.set_xticks([0, 10, 20, 33])
        ax.set_xlim(-2, 35)
    fig.tight_layout(w_pad=2.0)
    save(fig, "r3_conv_sweep")
    return {
        p[1]: {"n": p[0], "point": (p[2]["diff"], p[2]["ci95"]), "ms": p[3]}
        for p in pts
    }


# --- r4: the phone results, CPU and GPU apart ----------------------------------------------------
def r4() -> dict:
    def accp(k):
        m, v, s = PHONE_ACC[k]
        r = row(s, "accuracy", v, m)
        return float(r["miou_box"]), float(r["miou_point"]), float(r["size_mb"])

    fp32 = accp("FP32")
    panels = [
        (
            "iPhone CPU (WebAssembly)",
            [
                (
                    "FP32 L0",
                    fp32,
                    ms(PHONE_CPU_BENCH, "fp32-static-wasm-ondevice")[0],
                    INK,
                    117.4,
                ),
                (
                    "V4 (ours)",
                    accp("V4"),
                    ms(
                        PHONE_CPU_BENCH,
                        "w8a8-bc-sq-foldonly-mixed-k28-nr-wasm-ondevice",
                    )[0],
                    CPU_C,
                    None,
                ),
                (
                    "EdgeSAM-3x",
                    accp("EdgeSAM CPU"),
                    ms(PHONE_CPU_BENCH, "edgesam-3x-wasm-ondevice", "edgesam-3x")[0],
                    EDGE,
                    None,
                ),
            ],
        ),
        (
            "iPhone GPU (WebGPU)",
            [
                (
                    "FP32 L0*",
                    fp32,
                    ms(PHONE_GPU_BENCH, "fp32-static-webgpu-ondevice")[0],
                    INK,
                    117.4,
                ),
                (
                    "G4 (ours)",
                    accp("G4"),
                    ms(PHONE_GPU_BENCH, "w8-fp16-bc-webgpu-ondevice")[0],
                    GPU_C,
                    None,
                ),
                (
                    "EdgeSAM-3x",
                    accp("EdgeSAM GPU"),
                    ms(PHONE_GPU_BENCH, "edgesam-3x-webgpu-ondevice", "edgesam-3x")[0],
                    EDGE,
                    None,
                ),
            ],
        ),
    ]
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, (title, pts) in zip(axes, panels):
        ax.axhspan(fp32[1] - 1, fp32[1] + 1.5, color="#eef6ee", lw=0, zorder=0)
        ax.axhline(fp32[1] - 1, color=INK2, ls="--", lw=1)
        for name, a, t, c, _ in pts:
            size = a[2] if a[2] == a[2] else 117.4
            ax.scatter(
                [t],
                [a[1]],
                s=40 + 2.6 * size,
                color=c,
                edgecolor="white",
                lw=1.5,
                zorder=4,
                alpha=0.95,
            )
            ax.annotate(
                f"{name}\n{a[1]:.2f} · {size:.0f} MB",
                (t, a[1]),
                (0, 22 if name.startswith("FP32") else -24),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8.8,
                fontweight="bold" if "ours" in name else None,
                color=INK,
            )
            out[f"{title}: {name}"] = {
                "ms": t,
                "box": a[0],
                "point": a[1],
                "size_mb": size,
            }
        xs = [p[2] for p in pts]
        ax.set_xlim(min(xs) * 0.8, max(xs) * 1.15)
        ax.set_ylim(50.8, 58.2)
        ax.set_xlabel("Encode time on the iPhone (ms)")
        ax.set_ylabel("Point mIoU (eval)")
        ax.set_title(title, loc="left", fontsize=11.5)
    fig.text(
        0.5,
        -0.03,
        "Marker area ∝ encoder size. Shaded: within 1 point of FP32. Speeds compare only within a panel. *FP32 accuracy from the phone CPU run (same model).",
        ha="center",
        fontsize=8.3,
        color=INK2,
    )
    fig.tight_layout(w_pad=2.0)
    save(fig, "r4_phone")
    return out


# --- r5: where the phone speedups come from -----------------------------------------------------
def r5() -> dict:
    cpu = [
        ("FP32", "fp32-static-wasm-ondevice", INK),
        (
            "FP32, fair\nlayout",
            "fp32-static-nhwc-resize-optdisabled-wasm-ondevice",
            OTHER,
        ),
        ("V4", "w8a8-bc-sq-foldonly-mixed-k28-nr-wasm-ondevice", CPU_C),
    ]
    gpu = [
        ("FP32", "fp32-static-webgpu-ondevice", INK),
        ("G0b: INT8 w,\nall FP32", "w8-fp16-bc-webgpu-all32-ondevice", OTHER),
        ("G1: all\nFP16", "fp16-webgpu-ondevice", OTHER),
        ("G4", "w8-fp16-bc-webgpu-ondevice", GPU_C),
    ]
    out = {}
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [3, 4]}
    )
    for ax, sess, bars, title in [
        (axes[0], CPU_LAYOUT, cpu, "iPhone CPU: memory layout"),
        (axes[1], GPU_MEMORY, gpu, "iPhone GPU: FP16 math"),
    ]:
        base = ms(sess, bars[0][1])[0]
        xs = list(range(len(bars)))
        vals = [ms(sess, v) for _, v, _ in bars]
        ax.bar(
            xs, [v[0] for v in vals], color=[c for *_, c in bars], width=0.62, zorder=3
        )
        ax.errorbar(
            xs,
            [v[0] for v in vals],
            yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]],
            fmt="none",
            ecolor=INK2,
            capsize=3,
            lw=1,
            zorder=4,
        )
        for x, (lab, v, _), m in zip(xs, bars, vals):
            ax.text(
                x,
                m[2] + base * 0.03,
                f"{base / m[0]:.2f}×",
                ha="center",
                fontsize=10,
                fontweight="bold",
            )
            out[f"{title}: {lab}"] = {"ms": m[0], "vs_fp32": round(base / m[0], 3)}
        if sess == CPU_LAYOUT:  # the fair comparison
            fair, v4 = vals[1][0], vals[2][0]
            top = max(v[2] for v in vals) * 1.1
            ax.plot([1, 1, 2, 2], [top * 0.97, top, top, top * 0.97], color=CPU_C, lw=1)
            ax.text(
                1.5,
                top * 1.02,
                f"V4 vs fair FP32: {fair / v4:.2f}×",
                ha="center",
                fontsize=9,
                color=CPU_C,
                fontweight="bold",
            )
        ax.set_xticks(xs, [b[0] for b in bars], fontsize=9)
        ax.set_ylim(0, max(v[2] for v in vals) * 1.25)
        ax.set_ylabel("Encode time (ms)")
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "r5_speed_sources")
    return out


# --- r6: why the long convs fail in FP16 ---------------------------------------------------------
def r6() -> dict:
    d = json.load(open(ROOT / "results" / "fp16_convs" / f"{FP16_CHECK}.json"))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    groups = {
        "short (reduction < 1024)": [],
        "long, ratio ≤ 2": [],
        "long, ratio > 2 (stage 3–4 point_convs)": [],
    }
    for c in d["convs"]:
        ratio = c["max_run"] / max(c["max_abs_out"], 1e-9)
        k = (
            "short (reduction < 1024)"
            if not c["long"]
            else (
                "long, ratio ≤ 2"
                if ratio <= 2
                else "long, ratio > 2 (stage 3–4 point_convs)"
            )
        )
        groups[k].append((ratio, c["err_acc16_seq"]))
    for (k, pts), col in zip(groups.items(), [OTHER, INK2, GPU_C]):
        if pts:
            ax.scatter(
                *zip(*pts),
                s=36,
                color=col,
                label=f"{k} ({len(pts)})",
                edgecolor="white",
                lw=0.8,
                zorder=3,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Largest running sum ÷ largest output")
    ax.set_ylabel("Error, FP16 accumulation")
    mx = max(c["max_run"] for c in d["convs"])
    ax.set_title(
        f"No overflow (largest sum {mx:.0f} ≪ 65,504)", loc="left", fontsize=11
    )
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "r6_fp16_error")
    return {k: len(v) for k, v in groups.items()} | {"max_running_sum": mx}


def main() -> None:
    r1()
    nums = {"r2": r2(), "r3": r3(), "r4": r4(), "r5": r5(), "r6": r6()}
    (OUT / "r_numbers.json").write_text(json.dumps(nums, indent=1))
    print(json.dumps(nums, indent=1))


if __name__ == "__main__":
    main()
