#!/usr/bin/env python
# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Build compression-ladder variants without the notebook (same code as notebooks/04).

Builds models/l0_encoder.<variant>.onnx (skips if it exists unless --force), then runs the
quick check against FP32 on the repro split. Reported numbers come from src/eval_miou.py and
src/benchmark.py; --final prints those commands for every built variant.

Examples:
    uv run src/compress.py --list
    uv run src/compress.py --method fp16
    uv run src/compress.py --method int8_static --variant int8-static-minmax --force
    uv run src/compress.py --final
    uv run src/compress.py --build-all          # every variant, in order (final run)
    uv run src/compress.py --method fp16 --mobile        # + mobile check, logs a 'mobile' row
    uv run src/compress.py --mobile-all                  # mobile table: FP32 base + all built
    uv run src/compress.py --method int8_static --variant int8-static-entropy --ort
"""

import argparse
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from samphone.compress import (  # noqa: E402
    HEADLINE,
    LADDER,
    build_all,
    existing,
    final_commands,
    mobile,
)
from samphone.compress.common import (  # noqa: E402
    BASE_ENCODER,
    BASE_VARIANT,
    quick_check,
)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--method", choices=sorted(LADDER))
    ap.add_argument("--variant", help="default: the method's first variant")
    ap.add_argument(
        "--force", action="store_true", help="rebuild even if the file exists"
    )
    ap.add_argument(
        "--check-images", type=int, default=20, help="0 skips the quick check"
    )
    ap.add_argument(
        "--list", action="store_true", help="list methods, variants, built files"
    )
    ap.add_argument("--final", action="store_true", help="print the final-run commands")
    ap.add_argument(
        "--build-all",
        action="store_true",
        help="build every registered variant in ladder order (skips existing files)",
    )
    ap.add_argument(
        "--mobile",
        action="store_true",
        help="after building, run the mobile usability check and log a 'mobile' row",
    )
    ap.add_argument(
        "--mobile-all",
        action="store_true",
        help="mobile check + 'mobile' row for the FP32 base and every built variant",
    )
    ap.add_argument(
        "--ort",
        action="store_true",
        help="after building, convert to .ort (final models)",
    )
    args = ap.parse_args()

    if args.mobile_all:
        targets = {BASE_VARIANT: BASE_ENCODER, **existing()}
        print(mobile.format_table(mobile.check_all(targets)))
        return
    if args.list:
        built = existing()
        for name, mod in LADDER.items():
            tag = " (optional)" if getattr(mod, "OPTIONAL", False) else ""
            print(f"{name}{tag}")
            for v in mod.VARIANTS:
                mark = "  <- HEADLINE" if v == HEADLINE else ""
                print(f"    {v:36s} {'built' if v in built else '-'}{mark}")
        return
    if args.final:
        for cmd in final_commands(prefix=["uv", "run"]):
            print(shlex.join(cmd))
        return
    if args.build_all:
        res = build_all(force=args.force)
        bad = {v: r for v, r in res.items() if isinstance(r, str)}
        print(f"\n{len(res) - len(bad)} built or already there, {len(bad)} not built")
        for v, r in bad.items():
            print(f"  {v}: {r[:120]}")
        return
    if not args.method:
        ap.error("give --method, --list, --final, --build-all or --mobile-all")

    mod = LADDER[args.method]
    variant = args.variant or mod.VARIANTS[0]
    if variant not in mod.VARIANTS:
        ap.error(f"{args.method} variants: {mod.VARIANTS}")
    path = mod.build(variant, force=args.force)
    if args.check_images:
        print(json.dumps(quick_check(path, variant, args.check_images), indent=2))
    if args.mobile:
        print(mobile.format_table(mobile.check_all({variant: path})))
    if args.ort:
        print(f"wrote {mobile.to_ort(path)}")
        if note := mobile.ort_note(variant):
            print(f"note: {note}")


if __name__ == "__main__":
    main()
