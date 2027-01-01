"""Command-line interface for RawMatch."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

from rawmatch import __version__
from rawmatch.pipeline import (
    VALID_FORMATS,
    VALID_METHODS,
    MatchConfig,
    MatchResult,
    discover_raw_files,
    inspect_raw,
    process_batch,
)


def _cmd_run(args: argparse.Namespace) -> int:
    files = discover_raw_files(args.inputs, recursive=args.recursive)
    if not files:
        print("No supported RAW files found in the specified input(s).", file=sys.stderr)
        return 1

    cfg = MatchConfig(
        method=args.method,
        strength=args.strength,
        clarity=args.clarity,
        sharpness=args.sharpness,
        output_format=args.format,
        jpg_quality=args.quality,
        auto_align=not args.no_auto_align,
        crop_to_preview_aspect=not args.no_aspect_crop,
        preserve_exif=not args.no_exif,
        bgu_spatial_grid=args.bgu_spatial_grid,
        bgu_luma_grid=args.bgu_luma_grid,
        lut_size=args.lut_size,
        auto_fallback_on_misalign=not args.no_fallback,
        suffix=args.suffix,
        overwrite=not args.skip_existing,
    )

    out_dir = Path(args.output)
    workers = args.workers or max(1, min(os.cpu_count() or 4, 6))
    print(
        f"RawMatch v{__version__} | {len(files)} file(s) | method={cfg.method} "
        f"| strength={cfg.strength:.0%} | format={cfg.output_format} | workers={workers}"
    )
    print(f"Output directory: {out_dir.resolve()}\n")

    t0 = time.perf_counter()

    def on_progress(done: int, total: int, r: MatchResult):
        name = os.path.basename(r.input_path)
        if not r.success:
            print(f"[{done:>{len(str(total))}}/{total}] FAIL  {name} -> {r.error}")
            return
        if r.warning and r.output_size == (0, 0):
            print(f"[{done:>{len(str(total))}}/{total}] SKIP  {name} ({r.warning})")
            return
        flip_tag = f" | {r.transform_name}" if r.transform_name != "identity" else ""
        exif_tag = " | EXIF" if r.exif_preserved else ""
        warn_tag = f" | WARN: {r.warning}" if r.warning else ""
        print(
            f"[{done:>{len(str(total))}}/{total}] OK    {name} "
            f"({r.preview_size[0]}x{r.preview_size[1]} -> {r.output_size[0]}x{r.output_size[1]}) "
            f"| {r.method_used} | PSNR={r.psnr_db:.1f}dB dE={r.delta_e:.2f}{flip_tag}{exif_tag} "
            f"({r.elapsed_s:.2f}s){warn_tag}"
        )

    results = process_batch(
        files,
        out_dir,
        config=cfg,
        workers=workers,
        recursive=False,
        progress_cb=on_progress,
    )

    dt = time.perf_counter() - t0
    ok_count = sum(1 for r in results if r.success)
    fail_count = len(results) - ok_count
    print(f"\nDone in {dt:.2f}s — {ok_count} succeeded, {fail_count} failed.")
    return 0 if fail_count == 0 else 2


def _cmd_info(args: argparse.Namespace) -> int:
    files = discover_raw_files(args.inputs, recursive=False)
    if not files:
        print("No supported RAW files found.", file=sys.stderr)
        return 1

    for f in files:
        info = inspect_raw(f)
        print(f"File:      {f.name}")
        print(f"Camera:    {info.make} {info.model}".strip())
        print(f"RAW Size:  {info.raw_size[0]} x {info.raw_size[1]}")
        if info.preview_size:
            print(
                f"Preview:   {info.preview_size[0]} x {info.preview_size[1]} "
                f"({info.preview_kb:.1f} KB, source={info.preview_source})"
            )
            print(
                f"Alignment: {info.transform_name} (NCC={info.ncc_score:.3f}, "
                f"shift=({info.phase_shift_px[0]:.2f}, {info.phase_shift_px[1]:.2f}) px)"
            )
        else:
            print("Preview:   None found")
        if info.opcodes:
            print(f"DNG Ops:   {', '.join(info.opcodes)}")
        if info.warning:
            print(f"Warning:   {info.warning}")
        print()
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    try:
        from rawmatch.web.server import run_server
    except ImportError as exc:
        print(
            "Web UI dependencies are not installed. Install them with:\n"
            "  pip install 'rawmatch[ui]'  # or: pip install fastapi uvicorn python-multipart",
            file=sys.stderr,
        )
        print(f"Details: {exc}", file=sys.stderr)
        return 1

    run_server(host=args.host, port=args.port, open_browser=not args.no_open)
    return 0


def _add_match_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("inputs", nargs="+", help="RAW file(s) or directory(ies) to process.")
    p.add_argument("-o", "--output", default="./rawmatch_output", help="Output directory (default: ./rawmatch_output).")
    p.add_argument("-m", "--method", choices=VALID_METHODS, default="bgu", help="Color matching algorithm (default: bgu).")
    p.add_argument("-s", "--strength", type=float, default=1.0, help="Color match strength 0.0..1.0 (default: 1.0).")
    p.add_argument("--clarity", type=float, default=0.90, help="Guided highlight & local clarity transfer 0.0..1.5 (default: 0.90).")
    p.add_argument("--sharpness", type=float, default=0.75, help="Auto-calibrated RAW luminance sharpness 0.0..2.0 (default: 0.75).")
    p.add_argument("-f", "--format", choices=VALID_FORMATS, default="jpg", help="Output format: jpg, png, tiff16 (default: jpg).")
    p.add_argument("-q", "--quality", type=int, default=95, help="JPEG quality 1..100 (default: 95).")
    p.add_argument("-w", "--workers", type=int, default=0, help="Parallel worker threads (0 = auto).")
    p.add_argument("-r", "--recursive", action="store_true", help="Recursively scan subdirectories.")
    p.add_argument("--suffix", default="_matched", help="Filename suffix (default: _matched; use '' for same name).")
    p.add_argument("--skip-existing", action="store_true", help="Skip files whose output already exists.")
    p.add_argument("--no-exif", action="store_true", help="Do not copy EXIF metadata to output.")
    p.add_argument("--no-auto-align", action="store_true", help="Disable automatic orientation & mirror detection.")
    p.add_argument("--no-aspect-crop", action="store_true", help="Do not crop RAW to match preview aspect ratio.")
    p.add_argument("--no-fallback", action="store_true", help="Disable automatic fallback from BGU to 3D LUT on large shift.")
    p.add_argument("--bgu-spatial-grid", type=int, default=18, help="BGU max spatial grid resolution (default: 18).")
    p.add_argument("--bgu-luma-grid", type=int, default=12, help="BGU luminance grid bins (default: 12).")
    p.add_argument("--lut-size", type=int, default=17, help="3D LUT cube resolution per channel (default: 17).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rawmatch",
        description="Restore in-camera embedded preview color & local HDR to full-resolution RAW photos.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"rawmatch {__version__}")

    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Batch-match RAW file(s) or folder(s) to their embedded previews.")
    _add_match_args(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_info = sub.add_parser("info", help="Inspect RAW resolution, embedded preview, orientation, and alignment.")
    p_info.add_argument("inputs", nargs="+", help="RAW file(s) or folder(s) to inspect.")
    p_info.set_defaults(func=_cmd_info)

    p_ui = sub.add_parser("ui", help="Launch the local interactive Web UI (Before/After slider & batch studio).")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    p_ui.add_argument("--port", type=int, default=8765, help="Port number (default: 8765).")
    p_ui.add_argument("--no-open", action="store_true", help="Do not automatically open the browser.")
    p_ui.set_defaults(func=_cmd_ui)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Ergonomic shorthand: allow `rawmatch ./photos -o ./out` without typing `run`
    known_cmds = {"run", "info", "ui", "-h", "--help", "-V", "--version"}
    if raw_argv and raw_argv[0] not in known_cmds and not raw_argv[0].startswith("-"):
        raw_argv = ["run"] + raw_argv

    parser = build_parser()
    if not raw_argv:
        parser.print_help()
        return 0

    args = parser.parse_args(raw_argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
