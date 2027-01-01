"""Geometry alignment between decoded full-res RAW and embedded preview.

Handles:
  - All 8 dihedral symmetries (rotations 0/90/180/270 x horizontal flip)
  - Optional aspect-ratio center crop if camera preview crops the RAW sensor
  - Alignment quality measurement (normalized cross-correlation + residual shift check)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


DIHEDRAL_NAMES = [
    "identity",
    "rot90_cw",
    "rot180",
    "rot90_ccw",
    "flip_h",
    "flip_h_rot90_cw",
    "flip_v",
    "flip_h_rot90_ccw",
]


@dataclass
class AlignmentResult:
    transform_id: int
    transform_name: str
    ncc_score: float
    second_best_ncc: float
    cropped_to_aspect: bool
    ecc_shift_px: Tuple[float, float]


def apply_dihedral(img: np.ndarray, transform_id: int) -> np.ndarray:
    """Apply one of the 8 dihedral transforms (0..7)."""
    t = transform_id % 8
    if t == 0:
        return img
    if t == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if t == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    if t == 3:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if t == 4:
        return cv2.flip(img, 1)
    if t == 5:
        return cv2.rotate(cv2.flip(img, 1), cv2.ROTATE_90_CLOCKWISE)
    if t == 6:
        return cv2.flip(img, 0)
    if t == 7:
        return cv2.rotate(cv2.flip(img, 1), cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _to_norm_gray(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Convert float32 [0,1] or uint8 BGR image to zero-mean unit-variance grayscale."""
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    gray = 0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    # Use gradient magnitude + luminance so strong color shifts don't fool alignment
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy + 1e-8)

    s_norm = (small - small.mean()) / (small.std() + 1e-6)
    g_norm = (grad - grad.mean()) / (grad.std() + 1e-6)
    feat = 0.6 * s_norm + 0.4 * g_norm
    return (feat - feat.mean()) / (feat.std() + 1e-6)


def _crop_to_aspect(img: np.ndarray, target_aspect: float) -> Tuple[np.ndarray, bool]:
    """Center-crop image if aspect ratio differs meaningfully (>1.5%) from target."""
    h, w = img.shape[:2]
    cur_aspect = w / float(h)
    if abs(cur_aspect - target_aspect) / target_aspect <= 0.015:
        return img, False
    if cur_aspect > target_aspect:
        new_w = int(round(h * target_aspect))
        x0 = (w - new_w) // 2
        return img[:, x0 : x0 + new_w], True
    else:
        new_h = int(round(w / target_aspect))
        y0 = (h - new_h) // 2
        return img[y0 : y0 + new_h, :], True


def align_raw_to_preview(
    raw_bgr_f32: np.ndarray,
    preview_bgr_u8: np.ndarray,
    crop_aspect: bool = True,
) -> Tuple[np.ndarray, AlignmentResult]:
    """Find best dihedral orientation (rotation + mirror) matching RAW to embedded preview."""
    ph, pw = preview_bgr_u8.shape[:2]
    p_aspect = pw / float(ph)

    # Thumbnail comparison size preserving preview aspect ratio
    max_side = 160
    if pw >= ph:
        tw, th = max_side, max(32, int(round(max_side * ph / pw)))
    else:
        th, tw = max_side, max(32, int(round(max_side * pw / ph)))

    # Downscale raw once first so testing 8 transforms is instant
    rh, rw = raw_bgr_f32.shape[:2]
    scale = min(1.0, 320.0 / max(rh, rw))
    raw_probe = cv2.resize(
        raw_bgr_f32,
        (max(32, int(round(rw * scale))), max(32, int(round(rh * scale)))),
        interpolation=cv2.INTER_AREA,
    )

    p_feat = _to_norm_gray(preview_bgr_u8.astype(np.float32) / 255.0, (tw, th))

    # Filter candidate transforms by aspect ratio compatibility (unless image is nearly square)
    r_aspect = rw / float(rh)
    is_square = (0.92 <= r_aspect <= 1.08) or (0.92 <= p_aspect <= 1.08)
    same_orient = (rw >= rh) == (pw >= ph)
    if is_square:
        cand_ids = list(range(8))
    elif same_orient:
        cand_ids = [0, 2, 4, 6]
    else:
        cand_ids = [1, 3, 5, 7]

    scores = []
    for tid in cand_ids:
        cand = apply_dihedral(raw_probe, tid)
        if crop_aspect:
            cand, _ = _crop_to_aspect(cand, p_aspect)
        r_feat = _to_norm_gray(cand, (tw, th))
        ncc = float(np.mean(r_feat * p_feat))
        scores.append((ncc, tid))

    scores.sort(reverse=True)
    best_ncc, best_tid = scores[0]
    second_ncc = scores[1][0] if len(scores) > 1 else -1.0

    aligned = apply_dihedral(raw_bgr_f32, best_tid)
    did_crop = False
    if crop_aspect:
        aligned, did_crop = _crop_to_aspect(aligned, p_aspect)

    # Measure sub-pixel translation shift on preview resolution to detect lens/crop offset
    raw_at_prev = cv2.resize(aligned, (pw, ph), interpolation=cv2.INTER_AREA)
    rg = (0.114 * raw_at_prev[:, :, 0] + 0.587 * raw_at_prev[:, :, 1] + 0.299 * raw_at_prev[:, :, 2]).astype(np.float32)
    pg = cv2.cvtColor(preview_bgr_u8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # Use Sobel edges for shift check so exposure/HDR differences don't bias phase correlation
    rg_e = np.hypot(cv2.Sobel(rg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(rg, cv2.CV_32F, 0, 1, ksize=3))
    pg_e = np.hypot(cv2.Sobel(pg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(pg, cv2.CV_32F, 0, 1, ksize=3))
    (dx, dy), _ = cv2.phaseCorrelate(rg_e, pg_e)

    return aligned, AlignmentResult(
        transform_id=best_tid,
        transform_name=DIHEDRAL_NAMES[best_tid],
        ncc_score=best_ncc,
        second_best_ncc=second_ncc,
        cropped_to_aspect=did_crop,
        ecc_shift_px=(float(dx), float(dy)),
    )
