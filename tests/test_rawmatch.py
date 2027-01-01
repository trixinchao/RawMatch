"""Automated unit tests for RawMatch using synthetic test fixtures (no private photos needed)."""

from __future__ import annotations

import io
import numpy as np
import pytest
from PIL import Image

from rawmatch.align import align_raw_to_preview, apply_dihedral
from rawmatch.color_match import (
    fit_and_apply_bgu,
    fit_and_apply_lut3d,
    match_cdf,
    match_hybrid,
    match_lab,
    refine_clarity_and_sharpness,
)
from rawmatch.exif import _build_exif_bytes_from_pil
from rawmatch.preview import _scan_structural_jpegs


def _make_synthetic_pair(h: int = 240, w: int = 320):
    """Create a rich synthetic RAW image and a spatially-varying HDR + color-graded target."""
    yy, xx = np.meshgrid(np.linspace(0, 1, h, dtype=np.float32), np.linspace(0, 1, w, dtype=np.float32), indexing="ij")
    raw = np.zeros((h, w, 3), dtype=np.float32)
    raw[:, :, 2] = 0.15 + 0.45 * xx + 0.12 * np.sin(yy * 12.0) * np.cos(xx * 8.0)
    raw[:, :, 1] = 0.12 + 0.40 * yy + 0.10 * np.cos(xx * 10.0)
    raw[:, :, 0] = 0.10 + 0.35 * (1.0 - xx) * yy + 0.08 * np.sin((xx + yy) * 15.0)
    raw = np.clip(raw, 0.02, 0.75)

    # Simulate an in-camera ISP look: warm color matrix + gamma lift + local face/center HDR boost
    center_boost = 1.0 + 0.25 * np.exp(-((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.12)
    target = np.empty_like(raw)
    target[:, :, 2] = np.clip((raw[:, :, 2] * 1.15 + 0.04) ** 0.85 * center_boost, 0.0, 1.0)
    target[:, :, 1] = np.clip((raw[:, :, 1] * 1.08 + 0.03) ** 0.88 * center_boost, 0.0, 1.0)
    target[:, :, 0] = np.clip((raw[:, :, 0] * 0.96 + 0.02) ** 0.90 * center_boost, 0.0, 1.0)
    return raw, target


def test_dihedral_alignment_recovers_all_8_orientations():
    raw, target = _make_synthetic_pair(180, 240)
    preview_u8 = np.clip(target * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # Apply every dihedral transform to RAW and verify align_raw_to_preview recovers target orientation
    for tid in range(8):
        distorted = apply_dihedral(raw, tid)
        aligned, res = align_raw_to_preview(distorted, preview_u8, crop_aspect=True)
        assert aligned.shape[:2] == raw.shape[:2]
        assert res.ncc_score > 0.85
        # Verify spatial correlation with un-transformed RAW is very high
        corr = np.corrcoef(aligned.ravel(), raw.ravel())[0, 1]
        assert corr > 0.99, f"Failed to recover dihedral transform {tid} (got {res.transform_name})"


@pytest.mark.parametrize(
    "fn,min_psnr",
    [
        (fit_and_apply_bgu, 34.0),
        (fit_and_apply_lut3d, 26.0),
        (match_hybrid, 33.0),
        (match_cdf, 18.0),
        (match_lab, 18.0),
    ],
)
def test_color_match_algorithms_accuracy(fn, min_psnr):
    raw, target = _make_synthetic_pair(240, 320)
    # Downscale target to simulate low-res embedded preview (1/2 resolution)
    preview_low = target[::2, ::2].copy()
    matched = fn(raw, preview_low)
    assert matched.shape == raw.shape
    assert matched.dtype == np.float32
    assert float(matched.min()) >= 0.0 and float(matched.max()) <= 1.0

    mse = float(np.mean((matched - target) ** 2))
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-10))
    assert psnr >= min_psnr, f"{fn.__name__} PSNR={psnr:.2f} dB < expected {min_psnr} dB"


def test_bgu_beats_global_methods_on_local_hdr():
    raw, target = _make_synthetic_pair(240, 320)
    preview_low = target[::2, ::2].copy()
    bgu_out = fit_and_apply_bgu(raw, preview_low)
    cdf_out = match_cdf(raw, preview_low)
    lut_out = fit_and_apply_lut3d(raw, preview_low)

    mse_bgu = float(np.mean((bgu_out - target) ** 2))
    mse_lut = float(np.mean((lut_out - target) ** 2))
    mse_cdf = float(np.mean((cdf_out - target) ** 2))
    assert mse_bgu < mse_lut < mse_cdf


def test_structural_jpeg_scanner_ignores_nested_exif_eoi():
    # Build a valid synthetic JPEG larger than 15KB with random noise so size > 15KB
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(200, 240, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=92)
    jpeg_bytes = buf.getvalue()
    assert len(jpeg_bytes) > 15000

    # Inject a fake APP1 segment containing an inner FF D9 marker (simulating embedded EXIF thumbnail)
    fake_app1_payload = b"Exif\x00\x00\xff\xd8\xff\xdbDUMMY\xff\xd9"
    app1_len = len(fake_app1_payload) + 2
    app1_seg = b"\xff\xe1" + app1_len.to_bytes(2, "big") + fake_app1_payload
    crafted = b"GARBAGE_RAW_HEADER" + jpeg_bytes[:2] + app1_seg + jpeg_bytes[2:] + b"RAW_SENSOR_DATA"

    found = _scan_structural_jpegs(crafted, min_bytes=10000)
    assert len(found) == 1
    assert found[0].width == 240 and found[0].height == 200


def test_guided_clarity_and_sharpness_boosts_micro_detail():
    import cv2

    raw, target = _make_synthetic_pair(240, 320)
    # Add crisp high-frequency geometric texture (checker blocks & fine stripes)
    target[60:180, 80:240] = np.clip(target[60:180, 80:240] + 0.18, 0.0, 1.0)
    target[80:160:4, 100:220] = np.clip(target[80:160:4, 100:220] - 0.15, 0.0, 1.0)

    soft = cv2.GaussianBlur(target, (0, 0), 1.4)
    preview_low = target[::2, ::2].copy()
    refined = refine_clarity_and_sharpness(soft, preview_low, clarity=0.90, sharpness=0.75)

    assert refined.shape == target.shape
    assert refined.dtype == np.float32
    assert float(refined.min()) >= 0.0 and float(refined.max()) <= 1.0

    lv_soft = float(cv2.Laplacian(cv2.cvtColor(soft, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    lv_ref = float(cv2.Laplacian(cv2.cvtColor(refined, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    assert lv_ref > lv_soft * 1.4


def test_exif_sanitization_forces_orientation_one():
    ex = Image.Exif()
    ex[271] = "DJI"
    ex[272] = "PP-041"
    ex[274] = 6  # Rotated 90 CW in source
    ex[306] = "2026:12:31 21:16:57"

    raw_bytes = _build_exif_bytes_from_pil(ex)
    assert raw_bytes is not None

    # Embed into a synthetic JPEG and verify Orientation == 1 and Make/Model preserved
    out = io.BytesIO()
    Image.new("RGB", (16, 16), (120, 130, 140)).save(out, format="JPEG", exif=raw_bytes)
    out.seek(0)
    with Image.open(out) as reloaded:
        re_ex = reloaded.getexif()
        assert re_ex.get(271) == "DJI"
        assert re_ex.get(272) == "PP-041"
        assert re_ex.get(274) == 1
