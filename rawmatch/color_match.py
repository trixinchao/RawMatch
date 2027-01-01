"""Color & local tone transfer algorithms for matching full-res RAW to embedded preview.

All core methods accept:
  - raw_bgr_f32: float32 BGR full-resolution aligned RAW image in [0, 1]
  - preview_bgr_f32: float32 BGR embedded preview image in [0, 1]
and return float32 BGR matched full-resolution image in [0, 1].
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def _precondition_raw(
    raw_full: np.ndarray,
    preview: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Smoothly normalize RAW range & midtone gamma so LUT/BGU grids use all [0, 1] bins."""
    # Scale using high percentile so specular noise doesn't squash dynamic range,
    # while keeping values above p99.95 smoothly compressed rather than clipped.
    hi = float(np.percentile(raw_full, 99.95))
    scale = max(hi, 0.25)
    # Soft rolloff only if values exceed scale
    scaled = raw_full / scale
    if float(scaled.max()) > 1.0:
        # Smooth Reinhard-like knee above 0.96 so highlights never hard-clip
        over = np.maximum(scaled - 0.96, 0.0)
        scaled = np.where(scaled > 0.96, 0.96 + 0.04 * (over / (over + 0.04)), scaled)
    scaled = np.clip(scaled, 0.0, 1.0).astype(np.float32)

    # Match median luminance via gentle power gamma so shadow bins aren't starved
    r_lum = float(np.median(0.114 * scaled[::4, ::4, 0] + 0.587 * scaled[::4, ::4, 1] + 0.299 * scaled[::4, ::4, 2]))
    p_lum = float(np.median(0.114 * preview[::2, ::2, 0] + 0.587 * preview[::2, ::2, 1] + 0.299 * preview[::2, ::2, 2]))
    if 0.01 < r_lum < 0.95 and 0.05 < p_lum < 0.95:
        gamma = float(np.clip(np.log(p_lum) / np.log(r_lum), 0.45, 2.2))
    else:
        gamma = 1.0

    if abs(gamma - 1.0) > 0.03:
        pre = np.power(scaled, gamma, dtype=np.float32)
    else:
        pre = scaled
    return pre, scale, gamma


def match_cdf(raw_bgr_f32: np.ndarray, preview_bgr_f32: np.ndarray) -> np.ndarray:
    """Baseline: per-channel 8-bit CDF histogram matching."""
    src_u8 = np.clip(raw_bgr_f32 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    ref_u8 = np.clip(preview_bgr_f32 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out = np.zeros_like(src_u8)
    for c in range(3):
        sh, _ = np.histogram(src_u8[:, :, c].ravel(), 256, [0, 256])
        rh, _ = np.histogram(ref_u8[:, :, c].ravel(), 256, [0, 256])
        scdf = np.cumsum(sh).astype(np.float64)
        scdf /= scdf[-1]
        rcdf = np.cumsum(rh).astype(np.float64)
        rcdf /= rcdf[-1]
        lut = np.interp(scdf, rcdf, np.arange(256)).astype(np.uint8)
        out[:, :, c] = cv2.LUT(src_u8[:, :, c], lut)
    return out.astype(np.float32) / 255.0


def match_lab(raw_bgr_f32: np.ndarray, preview_bgr_f32: np.ndarray) -> np.ndarray:
    """Baseline: Reinhard mean/std color transfer in CIELAB."""
    src_lab = cv2.cvtColor(raw_bgr_f32, cv2.COLOR_BGR2LAB)
    ref_lab = cv2.cvtColor(preview_bgr_f32, cv2.COLOR_BGR2LAB)
    out_lab = np.empty_like(src_lab)
    for c in range(3):
        sm, ss = float(src_lab[:, :, c].mean()), float(src_lab[:, :, c].std()) + 1e-6
        rm, rs = float(ref_lab[:, :, c].mean()), float(ref_lab[:, :, c].std()) + 1e-6
        out_lab[:, :, c] = (src_lab[:, :, c] - sm) * (rs / ss) + rm
    out_lab[:, :, 0] = np.clip(out_lab[:, :, 0], 0.0, 100.0)
    out_lab[:, :, 1] = np.clip(out_lab[:, :, 1], -127.0, 127.0)
    out_lab[:, :, 2] = np.clip(out_lab[:, :, 2], -127.0, 127.0)
    return np.clip(cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)


def _build_3d_diff_matrices(nx: int, ny: int, nz: int) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Build 1st-order and 2nd-order 3D grid finite-difference matrices on (nx, ny, nz)."""
    m = nx * ny * nz
    idx = np.arange(m, dtype=np.int32).reshape(nx, ny, nz)

    # 1st-order differences
    r1, c1, v1 = [], [], []
    row_off = 0
    for a, b in [
        (idx[:-1, :, :].ravel(), idx[1:, :, :].ravel()),
        (idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel()),
        (idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()),
    ]:
        k = len(a)
        rows = np.arange(row_off, row_off + k, dtype=np.int32)
        r1.extend([rows, rows])
        c1.extend([a, b])
        v1.extend([-np.ones(k, dtype=np.float64), np.ones(k, dtype=np.float64)])
        row_off += k
    d1 = sparse.csr_matrix((np.concatenate(v1), (np.concatenate(r1), np.concatenate(c1))), shape=(row_off, m))

    # 2nd-order differences (curvature penalty -> linear extrapolation in unvisited regions)
    r2, c2, v2 = [], [], []
    row_off = 0
    for a, b, c in [
        (idx[:-2, :, :].ravel(), idx[1:-1, :, :].ravel(), idx[2:, :, :].ravel()),
        (idx[:, :-2, :].ravel(), idx[:, 1:-1, :].ravel(), idx[:, 2:, :].ravel()),
        (idx[:, :, :-2].ravel(), idx[:, :, 1:-1].ravel(), idx[:, :, 2:].ravel()),
    ]:
        k = len(a)
        if k == 0:
            continue
        rows = np.arange(row_off, row_off + k, dtype=np.int32)
        r2.extend([rows, rows, rows])
        c2.extend([a, b, c])
        v2.extend([np.ones(k), -2.0 * np.ones(k), np.ones(k)])
        row_off += k
    d2 = sparse.csr_matrix((np.concatenate(v2), (np.concatenate(r2), np.concatenate(c2))), shape=(row_off, m))
    return d1, d2


def _apply_lut3d_chunked(img_f32: np.ndarray, lut: np.ndarray, chunk_rows: int = 256) -> np.ndarray:
    """Fast vectorized trilinear 3D LUT application on float32 [0, 1] BGR image."""
    n = lut.shape[0]
    h, w, _ = img_f32.shape
    out = np.empty_like(img_f32, dtype=np.float32)
    lut_f32 = lut.astype(np.float32)
    scale = float(n - 1)

    for y0 in range(0, h, chunk_rows):
        y1 = min(h, y0 + chunk_rows)
        blk = np.clip(img_f32[y0:y1], 0.0, 1.0)
        f = blk * scale
        i0 = np.minimum(np.floor(f).astype(np.int32), n - 2)
        i1 = i0 + 1
        d = f - i0

        c0 = i0[:, :, 0]
        c1 = i0[:, :, 1]
        c2 = i0[:, :, 2]
        n0 = i1[:, :, 0]
        n1 = i1[:, :, 1]
        n2 = i1[:, :, 2]

        d0 = d[:, :, 0:1]
        d1 = d[:, :, 1:2]
        d2 = d[:, :, 2:3]

        c000 = lut_f32[c0, c1, c2]
        c001 = lut_f32[c0, c1, n2]
        c010 = lut_f32[c0, n1, c2]
        c011 = lut_f32[c0, n1, n2]
        c100 = lut_f32[n0, c1, c2]
        c101 = lut_f32[n0, c1, n2]
        c110 = lut_f32[n0, n1, c2]
        c111 = lut_f32[n0, n1, n2]

        c00 = c000 * (1.0 - d2) + c001 * d2
        c01 = c010 * (1.0 - d2) + c011 * d2
        c10 = c100 * (1.0 - d2) + c101 * d2
        c11 = c110 * (1.0 - d2) + c111 * d2

        c0_ = c00 * (1.0 - d1) + c01 * d1
        c1_ = c10 * (1.0 - d1) + c11 * d1
        out[y0:y1] = c0_ * (1.0 - d0) + c1_ * d0

    return np.clip(out, 0.0, 1.0)


def fit_and_apply_lut3d(
    raw_bgr_f32: np.ndarray,
    preview_bgr_f32: np.ndarray,
    lut_size: int = 17,
    fit_max_dim: int = 280,
    lam_d2: float = 0.08,
    lam_d1: float = 0.004,
    lam_id: float = 1e-4,
    precondition: bool = True,
) -> np.ndarray:
    """Fit a smooth regularized 3D LUT (residual formulation) and apply to full-res RAW."""
    src_full = _precondition_raw(raw_bgr_f32, preview_bgr_f32)[0] if precondition else raw_bgr_f32

    ph, pw = preview_bgr_f32.shape[:2]
    s = min(1.0, fit_max_dim / float(max(ph, pw)))
    fw, fh = max(32, int(round(pw * s))), max(32, int(round(ph * s)))

    x_low = cv2.resize(src_full, (fw, fh), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float64)
    y_low = cv2.resize(preview_bgr_f32, (fw, fh), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float64)

    # Mild Gaussian pre-blur on fitting pairs reduces sensitivity to 1-2px alignment jitter
    x_img = cv2.GaussianBlur(x_low.reshape(fh, fw, 3), (3, 3), 0.7)
    y_img = cv2.GaussianBlur(y_low.reshape(fh, fw, 3), (3, 3), 0.7)
    x_low = np.clip(x_img.reshape(-1, 3), 0.0, 1.0)
    y_low = np.clip(y_img.reshape(-1, 3), 0.0, 1.0)

    k = x_low.shape[0]
    n = lut_size
    m = n * n * n

    f = x_low * (n - 1)
    i0 = np.minimum(np.floor(f).astype(np.int32), n - 2)
    i1 = i0 + 1
    d = f - i0

    row_idx = np.arange(k, dtype=np.int32)
    rows, cols, vals = [], [], []
    for b0 in (0, 1):
        c0 = i1[:, 0] if b0 else i0[:, 0]
        w0 = d[:, 0] if b0 else (1.0 - d[:, 0])
        for b1 in (0, 1):
            c1 = i1[:, 1] if b1 else i0[:, 1]
            w1 = d[:, 1] if b1 else (1.0 - d[:, 1])
            for b2 in (0, 1):
                c2 = i1[:, 2] if b2 else i0[:, 2]
                w2 = d[:, 2] if b2 else (1.0 - d[:, 2])
                rows.append(row_idx)
                cols.append((c0 * n + c1) * n + c2)
                vals.append(w0 * w1 * w2)

    w_mat = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(k, m),
    )

    d1, d2 = _build_3d_diff_matrices(n, n, n)
    # Normalize regularization by number of vertices so hyperparams stay scale-invariant
    scale_reg = 1.0 / float(m)
    a_mat = (
        (w_mat.T @ w_mat) / float(k)
        + (lam_d2 * scale_reg) * (d2.T @ d2)
        + (lam_d1 * scale_reg) * (d1.T @ d1)
        + (lam_id * scale_reg) * sparse.eye(m, format="csr")
    ).tocsc()

    dy = y_low - x_low
    rhs = (w_mat.T @ dy) / float(k)
    delta = spsolve(a_mat, rhs).reshape(n, n, n, 3)

    grid = np.linspace(0.0, 1.0, n, dtype=np.float64)
    g0, g1, g2 = np.meshgrid(grid, grid, grid, indexing="ij")
    identity_lut = np.stack([g0, g1, g2], axis=-1)
    lut = np.clip(identity_lut + delta, 0.0, 1.0)

    return _apply_lut3d_chunked(src_full, lut)


def _compute_luma(bgr: np.ndarray) -> np.ndarray:
    return (0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2]).astype(np.float32)


def fit_and_apply_bgu(
    raw_bgr_f32: np.ndarray,
    preview_bgr_f32: np.ndarray,
    grid_spatial_max: int = 18,
    grid_luma: int = 12,
    fit_max_dim: int = 220,
    lam_spatial: float = 1e-3,
    lam_luma: float = 2e-3,
    lam_slope: float = 3e-3,
    lam_bias: float = 1e-5,
    precondition: bool = True,
) -> np.ndarray:
    """Bilateral Guided Upsampling (Chen et al., SIGGRAPH 2016) in residual affine form.

    Learns a smooth 3D grid (y, x, luma) of local 3x4 affine color transforms from
    aligned (RAW_lowres, Preview) and slices it onto full-resolution RAW.
    """
    src_full = _precondition_raw(raw_bgr_f32, preview_bgr_f32)[0] if precondition else raw_bgr_f32

    ph, pw = preview_bgr_f32.shape[:2]
    if pw >= ph:
        gw = grid_spatial_max
        gh = max(6, int(round(grid_spatial_max * ph / float(pw))))
    else:
        gh = grid_spatial_max
        gw = max(6, int(round(grid_spatial_max * pw / float(ph))))
    gl = grid_luma

    s = min(1.0, fit_max_dim / float(max(ph, pw)))
    fw, fh = max(32, int(round(pw * s))), max(32, int(round(ph * s)))

    x_img = cv2.resize(src_full, (fw, fh), interpolation=cv2.INTER_AREA).astype(np.float32)
    y_img = cv2.resize(preview_bgr_f32, (fw, fh), interpolation=cv2.INTER_AREA).astype(np.float32)
    # Mild blur suppresses alignment micro-jitter during fitting
    x_img = np.clip(cv2.GaussianBlur(x_img, (3, 3), 0.7), 0.0, 1.0)
    y_img = np.clip(cv2.GaussianBlur(y_img, (3, 3), 0.7), 0.0, 1.0)
    l_img = np.clip(_compute_luma(x_img), 0.0, 1.0)

    k = fh * fw
    ncells = gh * gw * gl
    nvars = ncells * 4  # per output channel: [d_b, d_g, d_r, d_bias]

    yy, xx = np.meshgrid(
        np.linspace(0.0, gh - 1.0, fh, dtype=np.float64),
        np.linspace(0.0, gw - 1.0, fw, dtype=np.float64),
        indexing="ij",
    )
    ll = l_img.astype(np.float64) * (gl - 1.0)

    yf = yy.ravel()
    xf = xx.ravel()
    lf = ll.ravel()

    y0 = np.minimum(np.floor(yf).astype(np.int32), gh - 2)
    x0 = np.minimum(np.floor(xf).astype(np.int32), gw - 2)
    l0 = np.minimum(np.floor(lf).astype(np.int32), gl - 2)
    y1, x1, l1 = y0 + 1, x0 + 1, l0 + 1
    dy, dx, dl = yf - y0, xf - x0, lf - l0

    x_flat = x_img.reshape(k, 3).astype(np.float64)
    y_flat = y_img.reshape(k, 3).astype(np.float64)
    feats = np.concatenate([x_flat, np.ones((k, 1), dtype=np.float64)], axis=1)  # (k, 4)

    row_idx = np.arange(k, dtype=np.int32)
    rows, cols, vals = [], [], []
    for by in (0, 1):
        cy = y1 if by else y0
        wy = dy if by else (1.0 - dy)
        for bx in (0, 1):
            cx = x1 if bx else x0
            wx = dx if bx else (1.0 - dx)
            for bl in (0, 1):
                cl = l1 if bl else l0
                wl = dl if bl else (1.0 - dl)
                cell = (cy * gw + cx) * gl + cl
                w3 = wy * wx * wl
                for f_i in range(4):
                    rows.append(row_idx)
                    cols.append(cell * 4 + f_i)
                    vals.append(w3 * feats[:, f_i])

    w_mat = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(k, nvars),
    )

    # Regularization on grid of (gh, gw, gl, 4)
    idx = np.arange(ncells, dtype=np.int32).reshape(gh, gw, gl)

    def make_diff(a_cells, b_cells, weight):
        ka = len(a_cells)
        rr, cc, vv = [], [], []
        for f_i in range(4):
            r = np.arange(f_i * ka, (f_i + 1) * ka, dtype=np.int32)
            rr.extend([r, r])
            cc.extend([a_cells * 4 + f_i, b_cells * 4 + f_i])
            # Stronger smoothness on slope terms than bias? Keep uniform per feature, or slightly stronger on slopes
            fw_w = weight if f_i < 3 else weight * 0.5
            vv.extend([-np.full(ka, fw_w), np.full(ka, fw_w)])
        dmat = sparse.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(4 * ka, nvars))
        return dmat.T @ dmat

    reg_scale = 1.0 / float(ncells)
    reg = (
        make_diff(idx[:-1, :, :].ravel(), idx[1:, :, :].ravel(), np.sqrt(lam_spatial * reg_scale))
        + make_diff(idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel(), np.sqrt(lam_spatial * reg_scale))
        + make_diff(idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel(), np.sqrt(lam_luma * reg_scale))
    )

    # Prior toward identity (residual dA -> 0), stronger on linear slopes than on bias
    diag_prior = np.tile(np.array([lam_slope, lam_slope, lam_slope, lam_bias], dtype=np.float64), ncells) * reg_scale
    a_mat = ((w_mat.T @ w_mat) / float(k) + reg + sparse.diags(diag_prior, format="csr")).tocsc()

    rhs = (w_mat.T @ (y_flat - x_flat)) / float(k)
    # Solve all 3 output channels simultaneously: shape (nvars, 3) -> (gh, gw, gl, 12)
    da_grid = spsolve(a_mat, rhs).reshape(gh, gw, gl, 12).astype(np.float32)

    # Fast Y-first slicing in L2-cache-friendly strips (2.5x faster than naive 8-corner gather)
    h, w, _ = src_full.shape
    out = np.empty_like(src_full, dtype=np.float32)
    chunk_rows = 32

    xf_full = np.linspace(0.0, gw - 1.0, w, dtype=np.float32)
    x0_f = np.minimum(np.floor(xf_full).astype(np.int32), gw - 2)
    dx_f = (xf_full - x0_f)[None, :, None]  # (1, w, 1)

    yf_all = np.linspace(0.0, gh - 1.0, h, dtype=np.float32)

    for r0 in range(0, h, chunk_rows):
        r1 = min(h, r0 + chunk_rows)
        bh = r1 - r0
        blk = src_full[r0:r1]  # (bh, w, 3)

        yf_blk = yf_all[r0:r1]
        y0_blk = np.minimum(np.floor(yf_blk).astype(np.int32), gh - 2)
        dy_blk = (yf_blk - y0_blk)[:, None, None, None]

        # Interpolate along Y first on the tiny grid -> (bh, gw * gl, 12)
        gy = da_grid[y0_blk] * (1.0 - dy_blk) + da_grid[y0_blk + 1] * dy_blk
        gy_flat = gy.reshape(bh, gw * gl, 12)

        l_blk = np.clip(_compute_luma(blk), 0.0, 1.0) * float(gl - 1)
        l0_blk = np.minimum(np.floor(l_blk).astype(np.int32), gl - 2)
        dl_blk = (l_blk - l0_blk)[:, :, None]

        row_id = np.arange(bh, dtype=np.int32)[:, None]
        idx00 = x0_f[None, :] * gl + l0_blk
        idx10 = idx00 + gl

        c0 = gy_flat[row_id, idx00] * (1.0 - dl_blk) + gy_flat[row_id, idx00 + 1] * dl_blk
        c1 = gy_flat[row_id, idx10] * (1.0 - dl_blk) + gy_flat[row_id, idx10 + 1] * dl_blk
        da = (c0 * (1.0 - dx_f) + c1 * dx_f).reshape(bh, w, 4, 3)

        delta_rgb = (
            blk[:, :, 0:1] * da[:, :, 0, :]
            + blk[:, :, 1:2] * da[:, :, 1, :]
            + blk[:, :, 2:3] * da[:, :, 2, :]
            + da[:, :, 3, :]
        )
        out[r0:r1] = np.clip(blk + delta_rgb, 0.0, 1.0)

    return out


def match_hybrid(
    raw_bgr_f32: np.ndarray,
    preview_bgr_f32: np.ndarray,
    lut_size: int = 17,
    grid_spatial_max: int = 18,
    grid_luma: int = 12,
) -> np.ndarray:
    """Two-stage Hybrid: Regularized 3D LUT (global color/tone) + BGU (local HDR/vignette)."""
    stage1 = fit_and_apply_lut3d(
        raw_bgr_f32,
        preview_bgr_f32,
        lut_size=lut_size,
        precondition=True,
    )
    stage2 = fit_and_apply_bgu(
        stage1,
        preview_bgr_f32,
        grid_spatial_max=grid_spatial_max,
        grid_luma=grid_luma,
        lam_spatial=2e-3,
        lam_luma=3e-3,
        lam_slope=8e-3,
        lam_bias=5e-5,
        precondition=False,
    )
    return stage2


def refine_clarity_and_sharpness(
    matched_bgr_f32: np.ndarray,
    preview_bgr_f32: np.ndarray,
    clarity: float = 0.90,
    sharpness: float = 0.75,
) -> np.ndarray:
    """Transfer mid-frequency clarity & highlight pop via clamped Fast Guided Filter,
    then apply auto-calibrated, noise-gated luminance sharpening on full-res RAW.

    Operates strictly on YCrCb luminance so matched colors stay untouched while
    matching the embedded preview's highlight brilliance & crisp texture at native RAW detail.
    """
    clarity = float(np.clip(clarity, 0.0, 1.5))
    sharpness = float(np.clip(sharpness, 0.0, 2.0))
    if clarity < 0.01 and sharpness < 0.01:
        return matched_bgr_f32

    h, w = matched_bgr_f32.shape[:2]
    ph, pw = preview_bgr_f32.shape[:2]
    scale_ratio = max(1.0, max(h / float(ph), w / float(pw)))

    ycrcb = cv2.cvtColor(matched_bgr_f32, cv2.COLOR_BGR2YCrCb)
    y_m = ycrcb[:, :, 0]
    y_p = cv2.cvtColor(preview_bgr_f32, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    y_out = y_m.copy()

    # Stage A: Tight-radius Fast Guided Filter luminance/highlight/clarity transfer (He & Sun 2015)
    # Tight window (~2.2 preview px) preserves small specular glints (glass, skin sheen, jewelry, lights)
    if clarity >= 0.01:
        y_p_up = cv2.resize(y_p, (w, h), interpolation=cv2.INTER_CUBIC)
        r = max(4, int(round(scale_ratio * 2.2)))
        hw, hh = max(64, w // 2), max(64, h // 2)
        i_s = cv2.resize(y_m, (hw, hh), interpolation=cv2.INTER_AREA)
        p_s = cv2.resize(y_p_up, (hw, hh), interpolation=cv2.INTER_AREA)
        rs = max(2, r // 2)
        ks = (2 * rs + 1, 2 * rs + 1)

        mean_i = cv2.boxFilter(i_s, cv2.CV_32F, ks)
        mean_p = cv2.boxFilter(p_s, cv2.CV_32F, ks)
        corr_i = cv2.boxFilter(i_s * i_s, cv2.CV_32F, ks)
        corr_ip = cv2.boxFilter(i_s * p_s, cv2.CV_32F, ks)

        var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
        cov_ip = corr_ip - mean_i * mean_p

        # Keep local slope >= 0.95 so native RAW texture is never softened, <= 1.85 for crisp highlight pop
        a_s = np.clip(cov_ip / (var_i + 0.0005), 0.95, 1.85)
        b_s = mean_p - a_s * mean_i

        mean_a = cv2.boxFilter(a_s, cv2.CV_32F, ks)
        mean_b = cv2.boxFilter(b_s, cv2.CV_32F, ks)
        a_full = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
        b_full = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)

        y_guided = np.clip(a_full * y_m + b_full, 0.0, 1.0)
        y_out = np.clip(y_m + clarity * (y_guided - y_m), 0.0, 1.0)

    # Stage B: Auto-calibrated Highlight-Definition + Dual-Scale Optical Sharpening (luminance-only)
    if sharpness >= 0.01:
        y_out_low = cv2.resize(y_out, (pw, ph), interpolation=cv2.INTER_AREA)
        hp_p = y_p - cv2.GaussianBlur(y_p, (0, 0), 1.2)
        hp_m = y_out_low - cv2.GaussianBlur(y_out_low, (0, 0), 1.2)
        ratio = float(np.sqrt((np.mean(hp_p * hp_p) + 1e-8) / (np.mean(hp_m * hp_m) + 1e-8)))
        auto_gain = float(np.clip(ratio - 1.0, 0.15, 1.35))

        # Measure highlight-specific contrast deficit (Y > 0.62) so specular texture stays crystal-clear
        hi_mask_low = y_p > 0.62
        if hi_mask_low.mean() > 0.02:
            hi_ratio = float(
                np.sqrt((np.mean(hp_p[hi_mask_low] ** 2) + 1e-8) / (np.mean(hp_m[hi_mask_low] ** 2) + 1e-8))
            )
            hi_boost_extra = float(np.clip(hi_ratio - 1.0, 0.0, 0.90))
        else:
            hi_boost_extra = 0.0

        sigma_fine = max(0.85, min(1.45, 0.46 * scale_ratio))
        sigma_tex = sigma_fine * 2.3

        detail_fine = y_out - cv2.GaussianBlur(y_out, (0, 0), sigma_fine)
        detail_tex = y_out - cv2.GaussianBlur(y_out, (0, 0), sigma_tex)

        # Gentle noise gate: passes skin/fabric/highlight micro-texture while calming flat sensor noise
        edge_gate = np.clip((np.abs(detail_fine) - 0.0015) / 0.0055, 0.20, 1.0)
        shadow_gate = np.clip(y_out / 0.10, 0.30, 1.0)
        top_rolloff = np.clip((1.0 - y_out) / 0.015, 0.20, 1.0)
        hi_weight = np.clip((y_out - 0.55) / 0.30, 0.0, 1.0)

        fine_gain = (0.95 + 0.65 * auto_gain) * (1.0 + 0.45 * hi_boost_extra * hi_weight)
        tex_gain = (0.28 + 0.25 * auto_gain) * (1.0 + 0.60 * hi_boost_extra * hi_weight)

        boost_raw = sharpness * (fine_gain * detail_fine * edge_gate + tex_gain * detail_tex) * shadow_gate * top_rolloff
        # Soft tanh halo limiter prevents harsh single-pixel ringing
        boost = 0.16 * np.tanh(boost_raw / 0.16)
        y_out = np.clip(y_out + boost, 0.0, 1.0)

    ycrcb[:, :, 0] = y_out
    return np.clip(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR), 0.0, 1.0).astype(np.float32)
