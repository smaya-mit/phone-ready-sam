# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Make the poster's figures from results/ (de-duplicated). Writes docs/poster/figures/.

Data figures read results/results.csv, results/per_instance/, results/mixed_scan*.json and
results/profiles/final_jack_1129.json; nothing is typed in by hand except which variant each
figure shows. The two figures named `illus_*` are schematic illustrations, not measurements.

Model names on the poster:
    FP32  original encoder                       fp32-4mask
    V1    plain INT8                             int8-static-percentile
    V2    V1 + bias correction                   w8a8-percentile-aclip-bc
    V3    V2 + SmoothQuant                       w8a8-bc-sq
    V4    V3 + 28 layers kept in FP32 (ours)     w8a8-bc-sq-foldonly-mixed-k28-nr
    V5    INT8 weights, FP16 math (GPU/Core ML)  w8-fp16-bc
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "poster" / "figures"
sys.path.insert(0, str(ROOT / "src"))
from compare_variants import load, paired  # noqa: E402

# Palette (dataviz reference palette, light mode). Colour follows the entity in every figure.
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
HEAD = "#257de0"  # V4, ours (slot 1, blue)
EDGE = "#f47230"  # EdgeSAM-3x (slot 2, orange)
GPU = "#00b894"  # V5 (slot 3, aqua)
OTHER = "#b3b3b3"
FP32C = INK
CAT4 = ["#257de0", "#f47230", "#00b894", "#f2a600"]

V = {
    "FP32": "fp32-4mask",
    "V1": "int8-static-percentile",
    "V2": "w8a8-percentile-aclip-bc",
    "V3": "w8a8-bc-sq",
    "V4": "w8a8-bc-sq-foldonly-mixed-k28-nr",
    "V5": "w8-fp16-bc",
}
# eval session per variant: V4 from its timed file; the rest from their single eval run.
ACC_SESSION = {
    "FP32": "a4b25db83d",
    "V1": "wround11260047",
    "V2": "final11261838",
    "V3": "final11261838",
    "V4": "eval_jack_1129",
    "V5": "final11261838",
}
TIMING = "final_jack_1129"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlesize": 14.5,
        "axes.titleweight": "bold",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "svg.fonttype": "path",
    }
)


def rows() -> list[dict]:
    """results.csv without the exact-duplicate lines left by merges."""
    seen, out = set(), []
    with open(RES / "results.csv") as f:
        for r in csv.DictReader(f):
            k = tuple(r.values())
            if k not in seen:
                seen.add(k)
                out.append(r)
    return out


R = rows()


def acc(variant: str, session: str, model: str = "evit-sam-l0") -> tuple[float, float]:
    for r in R:
        if (
            r["kind"] == "accuracy"
            and r["split"] == "eval"
            and r["model"] == model
            and r["variant"] == variant
            and r["session_id"] == session
        ):
            return float(r["miou_box"]), float(r["miou_point"])
    raise KeyError((variant, session))


def vacc(name: str) -> tuple[float, float]:
    return acc(V[name], ACC_SESSION[name])


def speedup(variant: str) -> float:
    for r in R:
        if (
            r["session_id"] == TIMING
            and r["kind"] == "latency"
            and r["component"] == "encoder"
            and r["variant"] == variant
        ):
            return float(r["speedup"])
    raise KeyError(variant)


def enc_ms(session: str, model: str) -> float:
    for r in R:
        if (
            r["session_id"] == session
            and r["kind"] == "latency"
            and r["component"] == "encoder"
            and r["model"] == model
        ):
            return float(r["median_ms"])
    raise KeyError((session, model))


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=220, facecolor="white")
    plt.close(fig)


# --- F1: speed vs accuracy --------------------------------------------------------------------
# Other mixed-precision settings we tried, shown as unlabeled gray points (x86-build accuracy).
TRIED = {
    "w8a8-bc-mixed-k32": "mixed11261205",
    "w8a8-bc-mixed-k32-nr": "mixed11261205",
    "w8a8-bc-mixed-k28-nr": "final11261838",
    "w8a8-bc-sq-fold-mixed-k32-nr": "final11261838",
    "w8a8-bc-sq-foldonly-mixed-k32-nr": "final11261838",
    "w8a8-bc-sq-foldonly-a16-k28-nr": "final11261838",
    "w8a8-bc-sq-foldonly-rescan-k24-nr": "final11261838",
}


def f1() -> dict:
    fb, fp = vacc("FP32")
    ours = (speedup(V["V4"]), *vacc("V4"))
    tried = {v: (speedup(v), *acc(v, s)) for v, s in TRIED.items()}
    e_sessions = ["34bcb7235f", "8f64be2d71"]
    e_ratio = [enc_ms(s, "evit-sam-l0") / enc_ms(s, "edgesam-3x") for s in e_sessions]
    eb, ep = acc("fp32", "548f9c93a4", model="edgesam-3x")
    ex = sum(e_ratio) / 2

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5))
    for ax, (i, title, ref, eacc, ylo, yhi) in zip(
        axes,
        [
            (1, "Box prompt", fb, eb, 76.4, 80.2),
            (2, "Point prompt", fp, ep, 52.0, 57.4),
        ],
    ):
        ax.axhspan(ref - 1, yhi, color="#e8f2fd", zorder=0, lw=0)
        ax.axhline(ref - 1, color=HEAD, ls="--", lw=1.6, zorder=1)
        ax.text(
            1.88,
            ref - 1.08,
            "target: ≤ 1 point below FP32",
            color=INK2,
            fontsize=10.5,
            va="top",
            ha="right",
        )
        for sx, b, p in tried.values():
            ax.scatter(
                [sx],
                [(b, p)[i - 1]],
                s=55,
                color=OTHER,
                zorder=3,
                edgecolor="white",
                lw=1.2,
            )
        ax.scatter([1.0], [ref], s=170, color=FP32C, zorder=4, edgecolor="white", lw=2)
        ax.annotate(
            "FP32\n(original)",
            (1.0, ref),
            (-8, -34),
            textcoords="offset points",
            fontsize=12,
            ha="center",
            fontweight="bold",
        )
        ax.scatter(
            [ours[0]], [ours[i]], s=300, color=HEAD, zorder=5, edgecolor="white", lw=2
        )
        ax.annotate(
            "Ours (V4)",
            (ours[0], ours[i]),
            (10, 10),
            textcoords="offset points",
            fontsize=13,
            fontweight="bold",
            color=HEAD,
        )
        ax.scatter(
            [ex], [eacc], s=190, facecolor="white", edgecolor=EDGE, lw=3, zorder=5
        )
        ax.annotate(
            "EdgeSAM-3x",
            (ex, eacc),
            (-12, 0),
            textcoords="offset points",
            fontsize=12.5,
            ha="right",
            va="center",
            color=INK,
            fontweight="bold",
        )
        ax.set_ylim(ylo, yhi)
        ax.set_xlim(0.85, 1.92)
        ax.set_xlabel("Speedup vs FP32 (laptop CPU)")
        ax.set_ylabel("mIoU")
        ax.set_title(title, loc="left")
    fig.tight_layout(w_pad=2.5)
    save(fig, "f1_speed_vs_accuracy")
    return {"edgesam_ratio": e_ratio, "ours": ours}


# --- F2: accuracy ladder V1 -> V4 -------------------------------------------------------------
def f2() -> None:
    fb, fp = vacc("FP32")
    steps = [
        ("V1\nplain", vacc("V1")),
        ("V2\n+ bias", vacc("V2")),
        ("V3\n+ SQ", vacc("V3")),
        ("V4\n+ FP32", vacc("V4")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, i, ref, title in [
        (axes[0], 0, fb, "Box prompt"),
        (axes[1], 1, fp, "Point prompt"),
    ]:
        xs = list(range(len(steps)))
        vals = [s[1][i] for s in steps]
        cols = [OTHER] * (len(steps) - 1) + [HEAD]
        ax.bar(xs, vals, color=cols, width=0.66, zorder=3)
        for x, v, c in zip(xs, vals, cols):
            ax.text(
                x,
                v - 9,
                f"{v:.0f}",
                ha="center",
                fontsize=14,
                fontweight="bold",
                color="white" if c == HEAD else INK,
                zorder=5,
            )
        ax.axhline(ref, color=FP32C, lw=1.8, zorder=4)
        ax.text(
            -0.5,
            ref + 2.5,
            f"FP32 = {ref:.0f}",
            fontsize=12,
            color=INK,
            fontweight="bold",
        )
        ax.set_xticks(xs, [s[0] for s in steps], fontsize=12.5)
        ax.set_ylim(0, 92)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_ylabel("mIoU")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "f2_ladder")


# --- F3: per-layer damage before vs after SmoothQuant -----------------------------------------
def f3() -> None:
    a = json.load(open(RES / "mixed_scan.json"))["single"]
    b = json.load(open(RES / "mixed_scan_sq.json"))["single"]
    keys = [k for k in a if k in b]
    fig, ax = plt.subplots(figsize=(4.3, 3.9))
    groups = [
        ("1×1 projection layers", lambda k: "point_conv" in k, HEAD),
        ("all other layers", lambda k: "point_conv" not in k, OTHER),
    ]
    for label, pred, col in groups[::-1]:
        ks = [k for k in keys if pred(k)]
        ax.scatter(
            [a[k]["damage"] for k in ks],
            [b[k]["damage"] for k in ks],
            s=70,
            color=col,
            edgecolor="white",
            lw=1.3,
            label=label,
            zorder=3,
        )
    m = max(max(a[k]["damage"] for k in keys), max(b[k]["damage"] for k in keys)) * 1.05
    ax.plot([0, m], [0, m], color=INK2, lw=1.2, ls=":", zorder=2)
    ax.text(m * 0.6, m * 0.66, "no change", rotation=41, color=INK2, fontsize=11)
    ax.annotate(
        "fixed by\nSmoothQuant",
        (0.235, 0.022),
        (0.14, 0.085),
        fontsize=12.5,
        fontweight="bold",
        color=HEAD,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=HEAD, lw=1.5),
    )
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    ax.set_xticks([0, 0.1, 0.2])
    ax.set_yticks([0, 0.1, 0.2])
    ax.set_xlabel("Damage before SmoothQuant")
    ax.set_ylabel("Damage after SmoothQuant")
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="upper left", fontsize=11.5, handletextpad=0.2)
    fig.tight_layout()
    save(fig, "f3_sensitivity")


# --- F4: where the time goes -----------------------------------------------------------------
CONV = {"Conv", "FusedConv", "NhwcFusedConv", "QLinearConv", "ConvInteger"}
QDQ = {"QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear"}
ELEM = {"Mul", "Tanh", "Add"}


def f4() -> dict:
    prof = json.load(open(RES / "profiles" / "final_jack_1129.json"))["profiles"]
    want = {
        "l0_encoder.fp32_static.onnx": "FP32",
        f"l0_encoder.{V['V4'].replace('-', '_')}.onnx": "Ours (V4)",
    }
    cats = [
        "Convolutions",
        "Upsampling",
        "INT8↔FP32 conversion",
        "Activation math",
        "Other",
    ]
    data = {}
    for e in prof:
        if e["encoder"] in want:
            g = dict.fromkeys(cats, 0.0)
            for o in e["by_op_type"]:
                op = o["op"]
                k = (
                    cats[0]
                    if op in CONV
                    else (
                        cats[2]
                        if op in QDQ
                        else (
                            cats[1]
                            if op == "Resize"
                            else cats[3] if op in ELEM else cats[4]
                        )
                    )
                )
                g[k] += o["ms"]
            data[want[e["encoder"]]] = g
    cols = CAT4 + [OTHER]
    names = ["FP32", "Ours (V4)"]
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    for yi, n in enumerate(names):
        left = 0.0
        for c, col in zip(cats, cols):
            w = data[n][c]
            ax.barh(
                yi,
                w - 1.2 if w > 2 else w,
                left=left,
                color=col,
                height=0.62,
                zorder=3,
                label=c if yi == 0 else None,
            )
            if w > 15:
                ax.text(
                    left + w / 2,
                    yi,
                    f"{w:.0f}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color="white" if col == HEAD else INK,
                    zorder=4,
                )
            left += w
        ax.text(left + 3, yi, f"{left:.0f} ms", va="center", fontsize=13, color=INK)
    r0, r1 = data["FP32"]["Upsampling"], data["Ours (V4)"]["Upsampling"]
    x1 = data["Ours (V4)"]["Convolutions"] + r1 / 2
    ax.annotate(
        f"upsampling {r0:.0f} → {r1:.0f} ms",
        (x1, 1.32),
        (x1 + 35, 1.72),
        textcoords="data",
        fontsize=13,
        fontweight="bold",
        color=EDGE,
        arrowprops=dict(arrowstyle="->", color=EDGE, lw=1.6),
        va="center",
    )
    ax.set_ylim(1.95, -0.5)
    ax.set_yticks([0, 1], names, fontsize=13)
    ax.set_xlabel("Time per photo (ms, laptop CPU)")
    ax.grid(axis="y", visible=False)
    ax.legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.45, 1.42),
        fontsize=11.5,
        columnspacing=1.0,
        handlelength=1.2,
    )
    ax.set_xlim(0, 270)
    fig.tight_layout()
    save(fig, "f4_where_time_goes")
    return data


# --- F5: Core ML pieces, one square per piece ------------------------------------------------
def f5() -> dict:
    enc = [("FP32", FP32C), ("V1", OTHER), ("V4", HEAD), ("V5", GPU)]
    label = {
        "FP32": "FP32",
        "V1": "V1 plain INT8",
        "V4": "V4 ours (CPU)",
        "V5": "V5 INT8 weights\n+ FP16 math",
    }
    mob = {}
    for r in R:
        if r["kind"] == "mobile" and r["session_id"] == TIMING:
            mob[r["variant"]] = json.loads(r["details"])["mobile"]
    per_row = 30
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    y = 0.0
    yt = []
    for name, col in enc:
        n = mob[V[name]]["CoreML MLProgram"]["partitions"]
        rows_ = int(np.ceil(n / per_row))
        for j in range(n):
            r, c = divmod(j, per_row)
            ax.add_patch(plt.Rectangle((c, -(y + r)), 0.82, 0.82, color=col, lw=0))
        ax.text(
            per_row + 0.6,
            -(y + (rows_ - 1) / 2) + 0.41,
            f"{n}",
            va="center",
            fontsize=15,
            fontweight="bold",
            color=INK,
        )
        yt.append((-(y + (rows_ - 1) / 2) + 0.41, label[name]))
        y += rows_ + 0.9
    ax.set_xlim(-0.3, per_row + 3)
    ax.set_ylim(-y + 0.5, 1.2)
    ax.set_aspect("equal")
    ax.set_yticks([t[0] for t in yt], [t[1] for t in yt], fontsize=12.5)
    ax.set_xticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, "f5_coreml_pieces")
    return {k: mob[V[k]] for k, _ in enc}


# --- illustrations (schematic, not measurements) ---------------------------------------------
def illus_int8() -> None:
    """Share of the 256 INT8 levels that typical values (|x| <= 1) get, set by the largest value."""
    typical, n_levels = 1.0, 256
    fig, ax = plt.subplots(figsize=(6.8, 2.3))
    rows = [
        (25.0, "Before: largest value 25"),
        (5.0, "After smoothing: largest value 5"),
    ]
    for r, (big, title) in enumerate(rows):
        y = -r * 1.25
        step = 2 * big / (n_levels - 1)
        used = int(round(2 * typical / step))
        left = (n_levels - used) / 2
        ax.add_patch(plt.Rectangle((0, y), n_levels, 0.45, color="#e4e4e4", lw=0))
        ax.add_patch(plt.Rectangle((left, y), used, 0.45, color=HEAD, lw=0))
        ax.scatter([n_levels - 1], [y + 0.225], s=90, color=EDGE, zorder=3)
        ax.text(0, y + 0.6, title, fontsize=12.5, fontweight="bold", va="bottom")
        ax.text(
            n_levels,
            y + 0.6,
            f"typical values get {used} levels",
            fontsize=12.5,
            va="bottom",
            ha="right",
            color=HEAD,
            fontweight="bold",
        )
    ax.text(
        n_levels,
        -1.25 - 0.25,
        "bar = all 256 INT8 levels  ·  illustration",
        fontsize=10.5,
        color=INK2,
        ha="right",
        va="top",
    )
    ax.set_xlim(-2, n_levels + 4)
    ax.set_ylim(-1.75, 1.15)
    ax.axis("off")
    fig.tight_layout()
    save(fig, "illus_int8_levels")


def illus_smoothquant() -> None:
    """Per-channel max |activation| and max |weight|, before and after scaling (alpha=0.5)."""
    x = np.array([1.0, 1.2, 0.8, 25.0, 1.1, 0.9, 1.3, 1.0])
    w = np.array([1.0, 0.9, 1.1, 1.0, 1.2, 0.8, 1.0, 1.1])
    s = np.sqrt(x / w)
    fig, axes = plt.subplots(2, 2, figsize=(5.4, 3.0), sharey=True)
    ch = np.arange(len(x))
    cols = [(x, w, "Before"), (x / s, w * s, "After: x ÷ s, w × s")]
    for c, (xa, wa, title) in enumerate(cols):
        for r, (vals, col, name) in enumerate(
            [(xa, EDGE, "activation"), (wa, HEAD, "weight")]
        ):
            ax = axes[r, c]
            ax.bar(ch, vals, width=0.7, color=col, zorder=3)
            top = vals.max()
            ax.axhline(top, color=INK, ls="--", lw=1.2, zorder=4)
            ax.text(
                len(x) - 0.4,
                top + 0.8,
                f"INT8 range ±{top:.0f}",
                ha="right",
                va="bottom",
                fontsize=11,
                color=INK,
            )
            ax.set_xticks([])
            ax.set_ylim(0, 30)
            ax.set_yticks([])
            ax.grid(False)
            if c == 0:
                ax.set_ylabel(name, fontsize=12.5, color=col, fontweight="bold")
            if r == 0:
                ax.set_title(title, loc="left")
            if r == 1:
                ax.set_xlabel("channels")
    axes[0, 0].annotate(
        "one huge channel",
        (3, 25),
        (4.3, 17),
        fontsize=11.5,
        color=INK,
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.2),
    )
    fig.tight_layout(w_pad=1.5, h_pad=0.6)
    save(fig, "illus_smoothquant")


def cis() -> dict:
    P = RES / "per_instance"
    fp32 = load(P / "evit-sam-l0__fp32-4mask__eval__a4b25db83d-085cda.jsonl")
    files = {
        "V4": "evit-sam-l0__w8a8-bc-sq-foldonly-mixed-k28-nr__eval__eval_jack_1129-9c15f3.jsonl",
        "V5": "evit-sam-l0__w8-fp16-bc__eval__final11261838-af179c.jsonl",
        "edgesam-3x": "edgesam-3x__fp32__eval__548f9c93a4-6747db.jsonl",
    }
    return {
        k: {p: paired(fp32, load(P / f), p) for p in ("box", "point")}
        for k, f in files.items()
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write figures + numbers.json here instead of docs/poster/ (the printed poster's)",
    )
    args = ap.parse_args()
    numbers = OUT.parent / "numbers.json"
    if args.out:
        OUT = args.out
        numbers = OUT / "numbers.json"
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*"):
        old.unlink()
    info = {"f1": f1()}
    f2()
    f3()
    info["f4"] = f4()
    info["f5"] = f5()
    illus_int8()
    illus_smoothquant()
    info["accuracy"] = {k: vacc(k) for k in V}
    info["ci_vs_fp32"] = cis()
    numbers.write_text(json.dumps(info, indent=1, default=str))
    print("ok")
