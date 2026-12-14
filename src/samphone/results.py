# AI USE DISCLAIMER - Edited with Claude Opus 5.5 (Claude Code)
"""The shared results file: ``results/results.csv``, append-only, one row per measurement.

Columns follow the measurement rules (date, who, model, variant, machine/CPU, ORT
version, threads, median/p10/p90 ms, speedup, mIoU box/point, file size), plus a few
bookkeeping columns. Anything that doesn't fit a column (area buckets, IQR, peak-memory
breakdown, ...) goes into the ``details`` JSON column.

Rules: never edit or delete old rows; resolve merge conflicts by keeping both sides' rows.
Speedups are only meaningful WITHIN one ``session_id`` (same machine, same sitting), against
the FP32 baseline measured in that same session.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import platform
import subprocess
import uuid
from pathlib import Path

from .config import REPO_ROOT, RESULTS_DIR, RESULTS_FILE, resolve_who

SESSION_ID = os.environ.get("SAMPHONE_SESSION_ID") or uuid.uuid4().hex[:10]
KINDS = ("latency", "accuracy", "model_stats", "reproduction", "mobile")

COLUMNS = [
    "date",  # UTC ISO timestamp
    "who",
    "session_id",  # speedups are only valid within one session
    "kind",  # one of KINDS
    "model",  # e.g. evit-sam-l0, edgesam-3x
    "variant",  # e.g. fp32, fp32-4mask, int8-static-entropy
    "component",  # encoder / decoder / both
    "machine",  # host label + arch
    "cpu",
    "ort_version",
    "threads",
    "graph_opt",
    "profile",  # PhoneProfile.name, e.g. phone-4t-opt_disable-v1
    "median_ms",
    "p10_ms",
    "p90_ms",
    "speedup",  # FP32 median / variant median, same session
    "miou_box",  # 0-100
    "miou_point",  # 0-100
    "size_mb",
    "params_m",
    "gmacs",
    "peak_mem_mb",  # peak RSS increase while loading + running (fresh subprocess)
    "split",  # COCO split for accuracy / reproduction rows
    "n_images",
    "repo_commit",
    "details",  # JSON: everything else
]


def _git_commit(path: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
        )
        dirty = subprocess.run(
            # results/ is excluded: appending a row must not mark the next row's code as dirty.
            ["git", "-C", str(path), "status", "--porcelain", "--", ".", ":!results"],
            capture_output=True,
            text=True,
        )
        return (out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")) or None
    except FileNotFoundError:
        return None


def _cpu_model() -> str:
    try:
        if platform.system() == "Darwin":
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
            ).stdout.strip()
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor()


def _ver(mod: str) -> str | None:
    try:
        return __import__(mod).__version__
    except Exception:  # noqa: BLE001
        return None


def env_info() -> dict:
    """Who ran this, on what machine, with which versions and code.

    append_row stores all of it in every row (``details.env``), so any number can be traced
    back and reproduced. ``who`` comes from ``config.resolve_who()``. ``repo_commit`` ends in "-dirty"
    if there were uncommitted changes outside results/. Note that ``host`` is the computer's
    hostname, and it gets committed with the results.
    """
    try:
        import psutil

        phys, logical = psutil.cpu_count(logical=False), psutil.cpu_count()
    except ImportError:
        phys, logical = None, os.cpu_count()
    from .download import efficientvit_commit

    return {
        "session_id": SESSION_ID,
        "who": resolve_who(),
        "host": (
            "colab"
            if "COLAB_RELEASE_TAG" in os.environ
            else platform.node().split(".")[0]
        ),
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu": _cpu_model(),
        "cores_physical": phys,
        "cores_logical": logical,
        "python": platform.python_version(),
        "onnxruntime": _ver("onnxruntime"),
        "onnx": _ver("onnx"),
        "numpy": _ver("numpy"),
        "torch": _ver("torch"),
        "repo_commit": _git_commit(REPO_ROOT),
        "efficientvit_commit": efficientvit_commit(),
    }


def new_records_path(model: str, variant: str, split: str) -> Path:
    """A fresh per-instance file for each evaluation, so reruns never overwrite older records."""
    run = uuid.uuid4().hex[:6]
    name = f"{model}__{variant}__{split}__{SESSION_ID}-{run}.jsonl"
    return RESULTS_DIR / "per_instance" / name


def _json_default(o):
    import numpy as np

    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def append_row(
    kind: str,
    model: str,
    variant: str,
    component: str = "",
    profile=None,
    details: dict | None = None,
    path: Path = RESULTS_FILE,
    **cols,
) -> dict:
    """Append one row to results.csv and return it.

    Args:
        kind: one of KINDS.
        profile: a PhoneProfile (fills threads / graph_opt / profile columns), or None.
        details: free-form dict stored as JSON (environment details are added automatically).
        **cols: values for any other column in COLUMNS (unknown names raise, so typos can't
            silently create a new schema).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    unknown = set(cols) - set(COLUMNS)
    if unknown:
        raise ValueError(
            f"unknown results columns {sorted(unknown)}; add new columns to COLUMNS first"
        )
    env = env_info()
    row = {c: "" for c in COLUMNS}
    row.update(
        date=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        who=env["who"],
        session_id=SESSION_ID,
        kind=kind,
        model=model,
        variant=variant,
        component=component,
        machine=f"{env['host']} ({env['arch']}, {env['cores_physical']}p/{env['cores_logical']}l cores)",
        cpu=env["cpu"],
        ort_version=env["onnxruntime"],
        repo_commit=env["repo_commit"] or "",
    )
    if profile is not None:
        row.update(
            threads=profile.threads,
            graph_opt=profile.graph_optimization,
            profile=profile.name,
        )
    for k, v in cols.items():
        row[k] = "" if v is None else (round(v, 4) if isinstance(v, float) else v)
    row["details"] = json.dumps(
        {**(details or {}), "env": env}, default=_json_default, sort_keys=True
    )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with path.open(newline="") as f:
            header = next(csv.reader(f))
        if header != COLUMNS:
            raise RuntimeError(
                f"{path} has a different header than COLUMNS; don't mix schemas"
            )
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def load_results(path: Path = RESULTS_FILE):
    """results.csv as a pandas DataFrame (``details`` parsed into dicts)."""
    import pandas as pd

    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path)
    df["details"] = df["details"].map(
        lambda s: json.loads(s) if isinstance(s, str) and s else {}
    )
    return df


def speedup_table(df, baseline_variant: str = "fp32"):
    """Recompute median-latency speedups vs. the FP32 baseline from the SAME session."""
    lat = df[df["kind"] == "latency"].copy()
    if lat.empty:
        return lat
    key = ["session_id", "model", "component", "threads"]
    is_base = (lat["variant"] == baseline_variant) & (lat["graph_opt"] == "disable")
    base = lat[is_base].groupby(key)["median_ms"].median().rename("baseline_ms")
    lat = lat.join(base, on=key)
    lat["speedup_recomputed"] = lat["baseline_ms"] / lat["median_ms"]
    cols = key + [
        "variant",
        "graph_opt",
        "median_ms",
        "p10_ms",
        "p90_ms",
        "baseline_ms",
        "speedup_recomputed",
        "cpu",
        "who",
    ]
    return lat[cols]
