"""End-to-end single-file and multi-threaded batch RAW color-matching pipeline."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import rawpy
from PIL import Image

from rawmatch.align import AlignmentResult, align_raw_to_preview
from rawmatch.color_match import (
    fit_and_apply_bgu,
    fit_and_apply_lut3d,
    match_cdf,
    match_hybrid,
    match_lab,
    refine_clarity_and_sharpness,
)
from rawmatch.exif import extract_sanitized_exif_bytes
from rawmatch.preview import DngGeometryInfo, PreviewCandidate, extract_best_preview


SUPPORTED_RAW_EXTENSIONS = frozenset(
    {
        ".dng",
        ".arw",
        ".cr2",
        ".cr3",
        ".nef",
        ".nrw",
        ".raf",
        ".orf",
        ".rw2",
        ".pef",
        ".srw",
        ".3fr",
        ".rwl",
        ".iiq",
        ".erf",
        ".dcr",
        ".kdc",
        ".mrw",
        ".x3f",
    }
)

VALID_METHODS = ("bgu", "lut3d", "hybrid", "cdf", "lab")
VALID_FORMATS = ("jpg", "png", "tiff16")


@dataclass
class MatchConfig:
    method: str = "bgu"
    strength: float = 1.0
    clarity: float = 0.90
    sharpness: float = 0.75
    output_format: str = "jpg"
    jpg_quality: int = 95
    auto_align: bool = True
    crop_to_preview_aspect: bool = True
    preserve_exif: bool = True
    bgu_spatial_grid: int = 18
    bgu_luma_grid: int = 12
    lut_size: int = 17
    auto_fallback_on_misalign: bool = True
    misalign_threshold_px: float = 4.0
    suffix: str = "_matched"
    overwrite: bool = True


@dataclass
class InspectResult:
    input_path: str
    make: str
    model: str
    raw_size: Tuple[int, int]
    preview_size: Optional[Tuple[int, int]]
    preview_source: Optional[str]
    preview_kb: float
    transform_name: str
    ncc_score: float
    phase_shift_px: Tuple[float, float]
    crop_size: Optional[Tuple[float, float]] = None
    opcodes: List[str] = field(default_factory=list)
    warning: Optional[str] = None


@dataclass
class MatchResult:
    input_path: str
    output_path: Optional[str]
    success: bool
    error: Optional[str] = None
    make: str = ""
    model: str = ""
    raw_size: Tuple[int, int] = (0, 0)
    output_size: Tuple[int, int] = (0, 0)
    preview_size: Tuple[int, int] = (0, 0)
    preview_source: str = ""
    transform_name: str = "identity"
    phase_shift_px: Tuple[float, float] = (0.0, 0.0)
    method_requested: str = "bgu"
    method_used: str = "bgu"
    psnr_db: float = 0.0
    delta_e: float = 0.0
    exif_preserved: bool = False
    elapsed_s: float = 0.0
    warning: Optional[str] = None


def is_raw_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_RAW_EXTENSIONS


def discover_raw_files(inputs: Sequence[str | Path], recursive: bool = False) -> List[Path]:
    """Expand files and directories into a sorted, deduplicated list of RAW file paths."""
    found: List[Path] = []
    seen = set()
    for item in inputs:
        p = Path(item)
        if p.is_file() and is_raw_file(p):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(p)
        elif p.is_dir():
            iterator = p.rglob("*") if recursive else p.glob("*")
            for child in sorted(iterator):
                if child.is_file() and is_raw_file(child):
                    rp = child.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        found.append(child)
    return found


def _decode_raw_16bit_bgr(raw_obj, info: DngGeometryInfo) -> np.ndarray:
    """Decode RAW to 16-bit sRGB float32 BGR in [0, 1] with DCB demosaic and Blend highlights."""
    try:
        raw_rgb16 = raw_obj.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=16,
            output_color=rawpy.ColorSpace.sRGB,
            demosaic_algorithm=rawpy.DemosaicAlgorithm.DCB,
            highlight_mode=rawpy.HighlightMode.Blend,
            user_flip=0,
        )
    except Exception:
        raw_rgb16 = raw_obj.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=16,
            output_color=rawpy.ColorSpace.sRGB,
            demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
            user_flip=0,
        )
    if info.crop_size and info.crop_origin:
        ox, oy = int(round(info.crop_origin[0])), int(round(info.crop_origin[1]))
        cw, ch = int(round(info.crop_size[0])), int(round(info.crop_size[1]))
        h, w = raw_rgb16.shape[:2]
        if w >= ox + cw and h >= oy + ch and (w != cw or h != ch):
            raw_rgb16 = raw_rgb16[oy : oy + ch, ox : ox + cw]
    return cv2.cvtColor(raw_rgb16, cv2.COLOR_RGB2BGR).astype(np.float32) / 65535.0


def _compute_accuracy(matched_f32: np.ndarray, preview_f32: np.ndarray) -> Tuple[float, float]:
    ph, pw = preview_f32.shape[:2]
    m_small = cv2.resize(matched_f32, (pw, ph), interpolation=cv2.INTER_AREA)
    mse = float(np.mean((m_small - preview_f32) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-10)))
    lab_m = cv2.cvtColor(m_small.astype(np.float32), cv2.COLOR_BGR2LAB)
    lab_p = cv2.cvtColor(preview_f32.astype(np.float32), cv2.COLOR_BGR2LAB)
    delta_e = float(np.mean(np.linalg.norm(lab_m - lab_p, axis=-1)))
    return psnr, delta_e


def _save_image_with_exif(
    bgr_f32: np.ndarray,
    output_path: Path,
    output_format: str,
    jpg_quality: int,
    exif_bytes: Optional[bytes],
) -> bool:
    """Save float32 BGR image as JPG, PNG, or 16-bit TIFF with optional EXIF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = output_format.lower()

    if fmt == "tiff16":
        rgb16 = np.clip(bgr_f32[:, :, ::-1] * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        # OpenCV reliably writes 16-bit 3-channel TIFF; Pillow handles 8-bit/EXIF
        bgr16 = rgb16[:, :, ::-1]
        cv2.imwrite(str(output_path), bgr16)
        return False

    rgb8 = np.clip(bgr_f32[:, :, ::-1] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(rgb8, mode="RGB")

    if fmt == "png":
        kwargs = {"compress_level": 6}
        if exif_bytes:
            kwargs["exif"] = exif_bytes
        pil_img.save(str(output_path), format="PNG", **kwargs)
        return bool(exif_bytes)

    # Default: high-quality JPEG (4:4:4 chroma subsampling=0 for crisp edges)
    kwargs = {"quality": int(np.clip(jpg_quality, 1, 100)), "subsampling": 0, "optimize": True}
    if exif_bytes:
        kwargs["exif"] = exif_bytes
    pil_img.save(str(output_path), format="JPEG", **kwargs)
    return bool(exif_bytes)


def inspect_raw(file_path: str | Path) -> InspectResult:
    """Inspect a RAW file's sensor size, embedded preview, orientation, and alignment."""
    path_str = str(file_path)
    with rawpy.imread(path_str) as raw:
        preview_u8, cand, info = extract_best_preview(raw, path_str)
        raw_half = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            half_size=True,
            output_bps=8,
            user_flip=0,
        )
        raw_w = int(raw.sizes.width)
        raw_h = int(raw.sizes.height)
        if info.crop_size:
            raw_w, raw_h = int(round(info.crop_size[0])), int(round(info.crop_size[1]))

    if preview_u8 is None or cand is None:
        return InspectResult(
            input_path=path_str,
            make=info.make,
            model=info.model,
            raw_size=(raw_w, raw_h),
            preview_size=None,
            preview_source=None,
            preview_kb=0.0,
            transform_name="none",
            ncc_score=0.0,
            phase_shift_px=(0.0, 0.0),
            crop_size=info.crop_size,
            opcodes=info.opcode_summary,
            warning="No embedded JPEG preview found in this RAW file.",
        )

    raw_f32 = cv2.cvtColor(raw_half, cv2.COLOR_RGB2BGR).astype(np.float32) / 255.0
    _, align = align_raw_to_preview(raw_f32, preview_u8, crop_aspect=True)

    shift_mag = float(np.hypot(*align.ecc_shift_px))
    warning = None
    if shift_mag > 4.0:
        warning = (
            f"Detected geometric shift ({align.ecc_shift_px[0]:.1f}, {align.ecc_shift_px[1]:.1f}) px "
            "between RAW and embedded preview (likely in-camera lens distortion correction). "
            "Consider using --method lut3d."
        )

    return InspectResult(
        input_path=path_str,
        make=info.make,
        model=info.model,
        raw_size=(raw_w, raw_h),
        preview_size=(preview_u8.shape[1], preview_u8.shape[0]),
        preview_source=cand.source,
        preview_kb=len(cand.jpeg_bytes) / 1024.0,
        transform_name=align.transform_name,
        ncc_score=align.ncc_score,
        phase_shift_px=align.ecc_shift_px,
        crop_size=info.crop_size,
        opcodes=info.opcode_summary,
        warning=warning,
    )


def process_file_in_memory(
    input_path: str | Path,
    config: Optional[MatchConfig] = None,
) -> Tuple[MatchResult, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[bytes]]:
    """Run full color-matching pipeline and return arrays in memory (for CLI save or Web UI).

    Returns:
        (result, matched_bgr_f32, aligned_raw_bgr_f32, preview_bgr_u8, exif_bytes)
    """
    cfg = config or MatchConfig()
    path_str = str(input_path)
    t0 = time.perf_counter()

    method = cfg.method.lower()
    if method not in VALID_METHODS:
        return (
            MatchResult(
                input_path=path_str,
                output_path=None,
                success=False,
                error=f"Unsupported method '{cfg.method}'. Choose from: {', '.join(VALID_METHODS)}",
            ),
            None,
            None,
            None,
            None,
        )

    try:
        with rawpy.imread(path_str) as raw:
            preview_u8, cand, info = extract_best_preview(raw, path_str)
            if preview_u8 is None or cand is None:
                return (
                    MatchResult(
                        input_path=path_str,
                        output_path=None,
                        success=False,
                        error="No embedded JPEG preview found inside this RAW file.",
                    ),
                    None,
                    None,
                    None,
                    None,
                )
            raw_bgr_f32 = _decode_raw_16bit_bgr(raw, info)
    except Exception as exc:
        return (
            MatchResult(
                input_path=path_str,
                output_path=None,
                success=False,
                error=f"Failed to read RAW file: {exc}",
            ),
            None,
            None,
            None,
            None,
        )

    raw_h, raw_w = raw_bgr_f32.shape[:2]
    prev_h, prev_w = preview_u8.shape[:2]

    if cfg.auto_align:
        raw_aligned, align = align_raw_to_preview(
            raw_bgr_f32,
            preview_u8,
            crop_aspect=cfg.crop_to_preview_aspect,
        )
    else:
        raw_aligned = raw_bgr_f32
        align = AlignmentResult(0, "identity", 1.0, 0.0, False, (0.0, 0.0))

    preview_f32 = preview_u8.astype(np.float32) / 255.0

    # Auto-safety fallback: if spatial alignment shift is large, switch BGU/Hybrid to global 3D LUT
    method_used = method
    warning = None
    shift_mag = float(np.hypot(*align.ecc_shift_px))
    if (
        cfg.auto_fallback_on_misalign
        and method in ("bgu", "hybrid")
        and shift_mag > cfg.misalign_threshold_px
    ):
        method_used = "lut3d"
        warning = (
            f"Geometric shift {shift_mag:.1f}px > {cfg.misalign_threshold_px:.1f}px; "
            "auto-switched to global 3D LUT to prevent spatial ghosting."
        )

    if method_used == "bgu":
        matched = fit_and_apply_bgu(
            raw_aligned,
            preview_f32,
            grid_spatial_max=cfg.bgu_spatial_grid,
            grid_luma=cfg.bgu_luma_grid,
        )
    elif method_used == "lut3d":
        matched = fit_and_apply_lut3d(raw_aligned, preview_f32, lut_size=cfg.lut_size)
    elif method_used == "hybrid":
        matched = match_hybrid(
            raw_aligned,
            preview_f32,
            lut_size=cfg.lut_size,
            grid_spatial_max=cfg.bgu_spatial_grid,
            grid_luma=cfg.bgu_luma_grid,
        )
    elif method_used == "lab":
        matched = match_lab(raw_aligned, preview_f32)
    else:
        matched = match_cdf(raw_aligned, preview_f32)

    strength = float(np.clip(cfg.strength, 0.0, 1.0))
    if strength < 0.999:
        blended_bgr = np.clip(matched * strength + raw_aligned * (1.0 - strength), 0.0, 1.0).astype(np.float32)
    else:
        blended_bgr = matched

    # Transfer mid-frequency highlight/texture clarity (only when spatially aligned) + optical RAW sharpening
    effective_clarity = 0.0 if (cfg.auto_fallback_on_misalign and shift_mag > cfg.misalign_threshold_px) else cfg.clarity * strength
    final_bgr = refine_clarity_and_sharpness(
        blended_bgr,
        preview_f32,
        clarity=effective_clarity,
        sharpness=cfg.sharpness,
    )

    psnr_db, delta_e = _compute_accuracy(final_bgr, preview_f32)
    exif_bytes = extract_sanitized_exif_bytes(path_str, cand.jpeg_bytes) if cfg.preserve_exif else None
    elapsed = time.perf_counter() - t0

    res = MatchResult(
        input_path=path_str,
        output_path=None,
        success=True,
        make=info.make,
        model=info.model,
        raw_size=(raw_w, raw_h),
        output_size=(final_bgr.shape[1], final_bgr.shape[0]),
        preview_size=(prev_w, prev_h),
        preview_source=cand.source,
        transform_name=align.transform_name,
        phase_shift_px=align.ecc_shift_px,
        method_requested=method,
        method_used=method_used,
        psnr_db=psnr_db,
        delta_e=delta_e,
        exif_preserved=bool(exif_bytes),
        elapsed_s=elapsed,
        warning=warning,
    )
    return res, final_bgr, raw_aligned, preview_u8, exif_bytes


def build_output_path(input_path: Path, output_dir: Path, config: MatchConfig) -> Path:
    ext_map = {"jpg": ".jpg", "png": ".png", "tiff16": ".tiff"}
    ext = ext_map.get(config.output_format.lower(), ".jpg")
    return output_dir / f"{input_path.stem}{config.suffix}{ext}"


def process_file(
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
    config: Optional[MatchConfig] = None,
) -> MatchResult:
    """Process a single RAW file and write the matched full-resolution output image."""
    cfg = config or MatchConfig()
    in_p = Path(input_path)
    out_p = Path(output_path) if output_path else build_output_path(in_p, in_p.parent / "rawmatch_output", cfg)

    if out_p.exists() and not cfg.overwrite:
        return MatchResult(
            input_path=str(in_p),
            output_path=str(out_p),
            success=True,
            warning="Skipped (output already exists; pass --overwrite to replace).",
        )

    res, final_bgr, _, _, exif_bytes = process_file_in_memory(in_p, cfg)
    if not res.success or final_bgr is None:
        return res

    exif_written = _save_image_with_exif(
        final_bgr,
        out_p,
        cfg.output_format,
        cfg.jpg_quality,
        exif_bytes,
    )
    res.output_path = str(out_p)
    res.exif_preserved = exif_written
    return res


def process_batch(
    inputs: Sequence[str | Path],
    output_dir: str | Path,
    config: Optional[MatchConfig] = None,
    workers: Optional[int] = None,
    recursive: bool = False,
    progress_cb: Optional[Callable[[int, int, MatchResult], None]] = None,
) -> List[MatchResult]:
    """Process a batch of RAW files/directories in parallel using threads."""
    cfg = config or MatchConfig()
    files = discover_raw_files(inputs, recursive=recursive)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    total = len(files)
    if total == 0:
        return []

    max_workers = workers if workers and workers > 0 else max(1, min(os.cpu_count() or 4, 6))
    results: List[MatchResult] = []
    done = 0

    def _run_one(f: Path) -> MatchResult:
        return process_file(f, build_output_path(f, out_root, cfg), cfg)

    if max_workers == 1 or total == 1:
        for f in files:
            r = _run_one(f)
            done += 1
            results.append(r)
            if progress_cb:
                progress_cb(done, total, r)
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_run_one, f): f for f in files}
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            results.append(r)
            if progress_cb:
                progress_cb(done, total, r)

    results.sort(key=lambda r: r.input_path)
    return results
