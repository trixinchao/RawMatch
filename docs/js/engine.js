/**
 * RawMatch Browser Engine — Pure JS Float32 Computational Photography Core
 *
 * Parity implementation of the Python RawMatch pipeline:
 *  - 3-layer embedded JPEG preview extraction (TIFF/SubIFD + LibRaw thumb + structural JPEG scanner)
 *  - 8-way dihedral orientation & selfie-mirror detection (gradient + luminance NCC)
 *  - Residual affine Bilateral Guided Upsampling (BGU) solved via Matrix-Free Jacobi-PCG
 *  - Regularized 3D LUT solved via Matrix-Free Jacobi-PCG
 *  - Tight-radius Clamped Fast Guided Filter (highlights & local clarity)
 *  - Auto-calibrated highlight-definition & dual-scale luminance sharpening
 *  - Zero-dependency JPEG APP1 EXIF preservation (forcing Orientation = 1)
 */

export const DIHEDRAL_NAMES = [
  "identity",
  "rot90_cw",
  "rot180",
  "rot90_ccw",
  "flip_h",
  "flip_h_rot90_cw",
  "flip_v",
  "flip_h_rot90_ccw",
];

// ---------------------------------------------------------------------------
// 1. Structural JPEG & TIFF/SubIFD Preview Extraction + EXIF Helpers
// ---------------------------------------------------------------------------

export function parseJpegHeaderInfo(bytes) {
  if (!bytes || bytes.length < 16 || bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;
  let width = 0;
  let height = 0;
  let orientation = 1;
  let p = 2;
  const n = bytes.length;

  while (p < n - 3) {
    if (bytes[p] !== 0xff) break;
    while (p < n && bytes[p] === 0xff) p++;
    if (p >= n) break;
    const marker = bytes[p++];
    if (marker === 0xd9 || marker === 0xda) break;
    if (marker === 0xd8 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
    if (p + 2 > n) break;
    const segLen = (bytes[p] << 8) | bytes[p + 1];
    if (segLen < 2 || p + segLen > n) break;

    // SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15
    if (
      (marker >= 0xc0 && marker <= 0xc3) ||
      (marker >= 0xc5 && marker <= 0xc7) ||
      (marker >= 0xc9 && marker <= 0xcb) ||
      (marker >= 0xcd && marker <= 0xcf)
    ) {
      if (p + 7 <= n) {
        height = (bytes[p + 3] << 8) | bytes[p + 4];
        width = (bytes[p + 5] << 8) | bytes[p + 6];
      }
    } else if (marker === 0xe1 && segLen > 14) {
      // APP1 Exif
      if (
        bytes[p + 2] === 0x45 &&
        bytes[p + 3] === 0x78 &&
        bytes[p + 4] === 0x69 &&
        bytes[p + 5] === 0x66
      ) {
        orientation = readTiffOrientation(bytes, p + 8, p + segLen) || 1;
      }
    }
    p += segLen;
  }

  return width > 0 && height > 0 ? { width, height, orientation } : null;
}

function readU16(bytes, off, le) {
  return le ? bytes[off] | (bytes[off + 1] << 8) : (bytes[off] << 8) | bytes[off + 1];
}

function readU32(bytes, off, le) {
  return le
    ? (bytes[off] | (bytes[off + 1] << 8) | (bytes[off + 2] << 16) | (bytes[off + 3] << 24)) >>> 0
    : ((bytes[off] << 24) | (bytes[off + 1] << 16) | (bytes[off + 2] << 8) | bytes[off + 3]) >>> 0;
}

function readTiffOrientation(bytes, base, end) {
  if (base + 8 > end) return 1;
  const le = bytes[base] === 0x49 && bytes[base + 1] === 0x49;
  const be = bytes[base] === 0x4d && bytes[base + 1] === 0x4d;
  if (!le && !be) return 1;
  const ifdOff = base + readU32(bytes, base + 4, le);
  if (ifdOff + 2 > end) return 1;
  const cnt = readU16(bytes, ifdOff, le);
  let pos = ifdOff + 2;
  for (let i = 0; i < cnt && pos + 12 <= end; i++, pos += 12) {
    const tag = readU16(bytes, pos, le);
    if (tag === 274) {
      return readU16(bytes, pos + 8, le) || 1;
    }
  }
  return 1;
}

export function parseTiffPreviewsAndMeta(bytes) {
  const candidates = [];
  const meta = { make: "", model: "", orientation: 1 };
  const n = bytes.length;
  if (n < 16) return { candidates, meta };

  const le = bytes[0] === 0x49 && bytes[1] === 0x49;
  const be = bytes[0] === 0x4d && bytes[1] === 0x4d;
  if (!le && !be) return { candidates, meta };

  const magic = readU16(bytes, 2, le);
  if (magic !== 42 && magic !== 0x4f52 && magic !== 0x5352) return { candidates, meta };

  const visited = new Set();
  const typeSizes = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8 };

  function readAscii(num, valOff, fieldOff) {
    const start = num <= 4 ? fieldOff + 8 : valOff;
    if (start + num > n) return "";
    let s = "";
    for (let i = 0; i < num; i++) {
      const ch = bytes[start + i];
      if (ch === 0) break;
      s += String.fromCharCode(ch);
    }
    return s.trim();
  }

  function readInts(typ, num, valOff, fieldOff) {
    const sz = typeSizes[typ] || 1;
    const total = sz * num;
    const start = total <= 4 ? fieldOff + 8 : valOff;
    if (start + total > n) return null;
    const out = [];
    for (let i = 0; i < num; i++) {
      if (typ === 3) out.push(readU16(bytes, start + i * 2, le));
      else if (typ === 4) out.push(readU32(bytes, start + i * 4, le));
      else out.push(bytes[start + i]);
    }
    return out;
  }

  function walkIfd(off, label) {
    if (!off || visited.has(off) || off + 2 > n) return;
    visited.add(off);
    const cnt = readU16(bytes, off, le);
    if (off + 2 + cnt * 12 + 4 > n) return;

    const tags = {};
    let pos = off + 2;
    for (let i = 0; i < cnt; i++, pos += 12) {
      const tag = readU16(bytes, pos, le);
      const typ = readU16(bytes, pos + 2, le);
      const num = readU32(bytes, pos + 4, le);
      const valOff = readU32(bytes, pos + 8, le);
      if (
        tag === 259 ||
        tag === 271 ||
        tag === 272 ||
        tag === 273 ||
        tag === 274 ||
        tag === 279 ||
        tag === 330 ||
        tag === 513 ||
        tag === 514
      ) {
        if (typ === 2) tags[tag] = readAscii(num, valOff, pos);
        else if (typ === 3 || typ === 4) tags[tag] = readInts(typ, num, valOff, pos);
      }
    }
    const nextIfd = readU32(bytes, pos, le);

    if (label === "IFD0") {
      if (typeof tags[271] === "string") meta.make = tags[271];
      if (typeof tags[272] === "string") meta.model = tags[272];
      if (Array.isArray(tags[274]) && tags[274].length) meta.orientation = tags[274][0];
    }

    const ifdOri = Array.isArray(tags[274]) && tags[274].length ? tags[274][0] : meta.orientation;
    const comp = Array.isArray(tags[259]) ? tags[259][0] : 0;

    if (Array.isArray(tags[513]) && Array.isArray(tags[514])) {
      const jOff = tags[513][0];
      const jLen = tags[514][0];
      if (jLen > 10000 && jOff + jLen <= n) {
        const slice = bytes.subarray(jOff, jOff + jLen);
        const dims = parseJpegHeaderInfo(slice);
        if (dims) {
          candidates.push({
            source: `tiff:${label}:jpeg_if`,
            bytes: slice,
            width: dims.width,
            height: dims.height,
            orientation: dims.orientation !== 1 ? dims.orientation : ifdOri,
          });
        }
      }
    }

    if ((comp === 6 || comp === 7) && Array.isArray(tags[273]) && Array.isArray(tags[279])) {
      if (tags[273].length === 1 && tags[279].length === 1) {
        const jOff = tags[273][0];
        const jLen = tags[279][0];
        if (jLen > 10000 && jOff + jLen <= n) {
          const slice = bytes.subarray(jOff, jOff + jLen);
          const dims = parseJpegHeaderInfo(slice);
          if (dims) {
            candidates.push({
              source: `tiff:${label}:strip`,
              bytes: slice,
              width: dims.width,
              height: dims.height,
              orientation: dims.orientation !== 1 ? dims.orientation : ifdOri,
            });
          }
        }
      }
    }

    if (Array.isArray(tags[330])) {
      tags[330].forEach((soff, idx) => walkIfd(soff, `${label}.SubIFD[${idx}]`));
    }
    if (nextIfd) walkIfd(nextIfd, `${label}->Next`);
  }

  walkIfd(readU32(bytes, 4, le), "IFD0");
  return { candidates, meta };
}

export function scanStructuralJpegs(bytes, minBytes = 15000) {
  const candidates = [];
  const n = bytes.length;
  let pos = 0;

  while (pos < n - 4) {
    let start = -1;
    for (let i = pos; i < n - 3; i++) {
      if (bytes[i] === 0xff && bytes[i + 1] === 0xd8 && bytes[i + 2] === 0xff) {
        start = i;
        break;
      }
    }
    if (start === -1) break;

    let p = start + 2;
    let end = -1;
    let valid = true;

    while (p < n - 1) {
      if (bytes[p] !== 0xff) {
        valid = false;
        break;
      }
      while (p < n && bytes[p] === 0xff) p++;
      if (p >= n) {
        valid = false;
        break;
      }
      const marker = bytes[p++];
      if (marker === 0xd9) {
        end = p;
        break;
      }
      if (marker === 0xd8 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
      if (p + 2 > n) {
        valid = false;
        break;
      }
      const segLen = (bytes[p] << 8) | bytes[p + 1];
      if (segLen < 2 || p + segLen > n) {
        valid = false;
        break;
      }
      p += segLen;
      if (marker === 0xda) {
        while (p < n - 1) {
          if (bytes[p] === 0xff) {
            const nxt = bytes[p + 1];
            if (nxt === 0x00 || (nxt >= 0xd0 && nxt <= 0xd7) || nxt === 0xff) {
              p += 2;
            } else {
              break;
            }
          } else {
            p++;
          }
        }
      }
    }

    if (valid && end > start && end - start >= minBytes) {
      const slice = bytes.subarray(start, end);
      const dims = parseJpegHeaderInfo(slice);
      if (dims) {
        candidates.push({
          source: "jpeg_scan",
          bytes: slice,
          width: dims.width,
          height: dims.height,
          orientation: dims.orientation,
        });
      }
      pos = end;
    } else {
      pos = start + 3;
    }
  }
  return candidates;
}

export function pickBestPreviewCandidate(rawBytes, librawThumbBytes = null) {
  const { candidates, meta } = parseTiffPreviewsAndMeta(rawBytes);

  if (librawThumbBytes && librawThumbBytes.length > 10000) {
    const dims = parseJpegHeaderInfo(librawThumbBytes);
    if (dims) {
      candidates.push({
        source: "libraw:thumb",
        bytes: librawThumbBytes,
        width: dims.width,
        height: dims.height,
        orientation: dims.orientation,
      });
    }
  }

  const maxPx = candidates.reduce((m, c) => Math.max(m, c.width * c.height), 0);
  if (maxPx < 320 * 240) {
    candidates.push(...scanStructuralJpegs(rawBytes));
  }

  if (!candidates.length) return { best: null, meta };
  candidates.sort((a, b) => b.width * b.height - a.width * a.height || b.bytes.length - a.bytes.length);
  return { best: candidates[0], meta };
}

/** Extract APP1 EXIF segment from a JPEG and normalize its IFD0 Orientation tag to 1. */
export function extractNormalizedExifApp1(jpegBytes) {
  if (!jpegBytes || jpegBytes.length < 20 || jpegBytes[0] !== 0xff || jpegBytes[1] !== 0xd8) return null;
  let p = 2;
  const n = jpegBytes.length;
  while (p < n - 4) {
    if (jpegBytes[p] !== 0xff) break;
    const marker = jpegBytes[p + 1];
    if (marker === 0xda || marker === 0xd9) break;
    const segLen = (jpegBytes[p + 2] << 8) | jpegBytes[p + 3];
    if (segLen < 2 || p + 2 + segLen > n) break;
    if (
      marker === 0xe1 &&
      segLen > 16 &&
      jpegBytes[p + 4] === 0x45 &&
      jpegBytes[p + 5] === 0x78 &&
      jpegBytes[p + 6] === 0x69 &&
      jpegBytes[p + 7] === 0x66
    ) {
      const seg = new Uint8Array(jpegBytes.subarray(p, p + 2 + segLen));
      // Patch Orientation tag (274) inside APP1 TIFF IFD0 to 1
      const base = 10;
      const end = seg.length;
      if (base + 8 < end) {
        const le = seg[base] === 0x49 && seg[base + 1] === 0x49;
        const be = seg[base] === 0x4d && seg[base + 1] === 0x4d;
        if (le || be) {
          const ifdOff = base + readU32(seg, base + 4, le);
          if (ifdOff + 2 < end) {
            const cnt = readU16(seg, ifdOff, le);
            let pos = ifdOff + 2;
            for (let i = 0; i < cnt && pos + 12 <= end; i++, pos += 12) {
              if (readU16(seg, pos, le) === 274) {
                if (le) {
                  seg[pos + 8] = 1;
                  seg[pos + 9] = 0;
                } else {
                  seg[pos + 8] = 0;
                  seg[pos + 9] = 1;
                }
                break;
              }
            }
          }
        }
      }
      return seg;
    }
    p += 2 + segLen;
  }
  return null;
}

/** Insert a normalized APP1 EXIF segment right after SOI (FF D8) of an encoded JPEG. */
export function injectExifApp1IntoJpeg(jpegBytes, app1Seg) {
  if (!app1Seg || !jpegBytes || jpegBytes.length < 4 || jpegBytes[0] !== 0xff || jpegBytes[1] !== 0xd8) {
    return jpegBytes;
  }
  // Skip existing APP0 (JFIF) if right after SOI so JFIF stays first
  let insertPos = 2;
  if (jpegBytes[2] === 0xff && jpegBytes[3] === 0xe0 && jpegBytes.length > 6) {
    const app0Len = (jpegBytes[4] << 8) | jpegBytes[5];
    if (2 + 2 + app0Len < jpegBytes.length) insertPos = 4 + app0Len;
  }
  const out = new Uint8Array(jpegBytes.length + app1Seg.length);
  out.set(jpegBytes.subarray(0, insertPos), 0);
  out.set(app1Seg, insertPos);
  out.set(jpegBytes.subarray(insertPos), insertPos + app1Seg.length);
  return out;
}

// ---------------------------------------------------------------------------
// 2. Fast Float32 RGB Image Primitives (Resize, BoxFilter, Gaussian, Dihedral)
// ---------------------------------------------------------------------------

export function resizeRgbF32(src, sw, sh, dw, dh) {
  if (sw === dw && sh === dh) return new Float32Array(src);
  const dst = new Float32Array(dw * dh * 3);

  // Use area averaging when downscaling >= 1.5x for clean anti-aliasing
  if (sw >= dw * 1.5 && sh >= dh * 1.5) {
    const sx = sw / dw;
    const sy = sh / dh;
    for (let dy = 0; dy < dh; dy++) {
      const y0 = Math.floor(dy * sy);
      const y1 = Math.min(sh, Math.ceil((dy + 1) * sy));
      for (let dx = 0; dx < dw; dx++) {
        const x0 = Math.floor(dx * sx);
        const x1 = Math.min(sw, Math.ceil((dx + 1) * sx));
        let r = 0,
          g = 0,
          b = 0,
          cnt = 0;
        for (let y = y0; y < y1; y++) {
          let idx = (y * sw + x0) * 3;
          for (let x = x0; x < x1; x++, idx += 3) {
            r += src[idx];
            g += src[idx + 1];
            b += src[idx + 2];
            cnt++;
          }
        }
        const inv = 1 / Math.max(cnt, 1);
        const o = (dy * dw + dx) * 3;
        dst[o] = r * inv;
        dst[o + 1] = g * inv;
        dst[o + 2] = b * inv;
      }
    }
    return dst;
  }

  // Bilinear interpolation
  const xRatio = sw > 1 && dw > 1 ? (sw - 1) / (dw - 1) : 0;
  const yRatio = sh > 1 && dh > 1 ? (sh - 1) / (dh - 1) : 0;
  for (let dy = 0; dy < dh; dy++) {
    const fy = dy * yRatio;
    const y0 = Math.min(Math.floor(fy), sh - 1);
    const y1 = Math.min(y0 + 1, sh - 1);
    const wy = fy - y0;
    const iwy = 1 - wy;
    for (let dx = 0; dx < dw; dx++) {
      const fx = dx * xRatio;
      const x0 = Math.min(Math.floor(fx), sw - 1);
      const x1 = Math.min(x0 + 1, sw - 1);
      const wx = fx - x0;
      const iwx = 1 - wx;

      const i00 = (y0 * sw + x0) * 3;
      const i01 = (y0 * sw + x1) * 3;
      const i10 = (y1 * sw + x0) * 3;
      const i11 = (y1 * sw + x1) * 3;
      const o = (dy * dw + dx) * 3;

      for (let c = 0; c < 3; c++) {
        const top = src[i00 + c] * iwx + src[i01 + c] * wx;
        const bot = src[i10 + c] * iwx + src[i11 + c] * wx;
        dst[o + c] = top * iwy + bot * wy;
      }
    }
  }
  return dst;
}

export function resizePlaneF32(src, sw, sh, dw, dh) {
  if (sw === dw && sh === dh) return new Float32Array(src);
  const dst = new Float32Array(dw * dh);
  if (sw >= dw * 1.5 && sh >= dh * 1.5) {
    const sx = sw / dw;
    const sy = sh / dh;
    for (let dy = 0; dy < dh; dy++) {
      const y0 = Math.floor(dy * sy);
      const y1 = Math.min(sh, Math.ceil((dy + 1) * sy));
      for (let dx = 0; dx < dw; dx++) {
        const x0 = Math.floor(dx * sx);
        const x1 = Math.min(sw, Math.ceil((dx + 1) * sx));
        let sum = 0,
          cnt = 0;
        for (let y = y0; y < y1; y++) {
          const row = y * sw;
          for (let x = x0; x < x1; x++) {
            sum += src[row + x];
            cnt++;
          }
        }
        dst[dy * dw + dx] = sum / Math.max(cnt, 1);
      }
    }
    return dst;
  }

  const xRatio = sw > 1 && dw > 1 ? (sw - 1) / (dw - 1) : 0;
  const yRatio = sh > 1 && dh > 1 ? (sh - 1) / (dh - 1) : 0;
  for (let dy = 0; dy < dh; dy++) {
    const fy = dy * yRatio;
    const y0 = Math.min(Math.floor(fy), sh - 1);
    const y1 = Math.min(y0 + 1, sh - 1);
    const wy = fy - y0;
    const iwy = 1 - wy;
    const r0 = y0 * sw;
    const r1 = y1 * sw;
    const doff = dy * dw;
    for (let dx = 0; dx < dw; dx++) {
      const fx = dx * xRatio;
      const x0 = Math.min(Math.floor(fx), sw - 1);
      const x1 = Math.min(x0 + 1, sw - 1);
      const wx = fx - x0;
      const top = src[r0 + x0] * (1 - wx) + src[r0 + x1] * wx;
      const bot = src[r1 + x0] * (1 - wx) + src[r1 + x1] * wx;
      dst[doff + dx] = top * iwy + bot * wy;
    }
  }
  return dst;
}

/** O(N) separable sliding-window box filter on a single Float32 plane. */
export function boxFilterPlane(src, w, h, radius) {
  const r = Math.max(1, radius | 0);
  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);

  // Horizontal pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    let cnt = 0;
    for (let x = 0; x <= Math.min(r, w - 1); x++) {
      sum += src[row + x];
      cnt++;
    }
    tmp[row] = sum / cnt;
    for (let x = 1; x < w; x++) {
      const addX = x + r;
      const remX = x - r - 1;
      if (addX < w) {
        sum += src[row + addX];
        cnt++;
      }
      if (remX >= 0) {
        sum -= src[row + remX];
        cnt--;
      }
      tmp[row + x] = sum / cnt;
    }
  }

  // Vertical pass
  for (let x = 0; x < w; x++) {
    let sum = 0;
    let cnt = 0;
    for (let y = 0; y <= Math.min(r, h - 1); y++) {
      sum += tmp[y * w + x];
      cnt++;
    }
    dst[x] = sum / cnt;
    for (let y = 1; y < h; y++) {
      const addY = y + r;
      const remY = y - r - 1;
      if (addY < h) {
        sum += tmp[addY * w + x];
        cnt++;
      }
      if (remY >= 0) {
        sum -= tmp[remY * w + x];
        cnt--;
      }
      dst[y * w + x] = sum / cnt;
    }
  }
  return dst;
}

/** Fast separable 1D Gaussian blur on a single Float32 plane. */
export function gaussianBlurPlane(src, w, h, sigma) {
  const rad = Math.max(1, Math.ceil(sigma * 2.5));
  const ksize = rad * 2 + 1;
  const kernel = new Float32Array(ksize);
  let ksum = 0;
  const inv2s2 = 1 / (2 * sigma * sigma);
  for (let i = -rad; i <= rad; i++) {
    const v = Math.exp(-i * i * inv2s2);
    kernel[i + rad] = v;
    ksum += v;
  }
  for (let i = 0; i < ksize; i++) kernel[i] /= ksum;

  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -rad; k <= rad; k++) {
        let sx = x + k;
        if (sx < 0) sx = 0;
        else if (sx >= w) sx = w - 1;
        acc += src[row + sx] * kernel[k + rad];
      }
      tmp[row + x] = acc;
    }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -rad; k <= rad; k++) {
        let sy = y + k;
        if (sy < 0) sy = 0;
        else if (sy >= h) sy = h - 1;
        acc += tmp[sy * w + x] * kernel[k + rad];
      }
      dst[row + x] = acc;
    }
  }
  return dst;
}

export function applyDihedralRgb(src, w, h, tid) {
  const t = ((tid % 8) + 8) % 8;
  if (t === 0) return { data: src, width: w, height: h };
  const swap = t === 1 || t === 3 || t === 5 || t === 7;
  const dw = swap ? h : w;
  const dh = swap ? w : h;
  const out = new Float32Array(dw * dh * 3);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let dx, dy;
      if (t === 1) { dx = h - 1 - y; dy = x; } // rot90_cw
      else if (t === 2) { dx = w - 1 - x; dy = h - 1 - y; } // rot180
      else if (t === 3) { dx = y; dy = w - 1 - x; } // rot90_ccw
      else if (t === 4) { dx = w - 1 - x; dy = y; } // flip_h
      else if (t === 5) { dx = h - 1 - y; dy = w - 1 - x; } // flip_h + rot90_cw
      else if (t === 6) { dx = x; dy = h - 1 - y; } // flip_v
      else { dx = y; dy = x; } // flip_h + rot90_ccw

      const si = (y * w + x) * 3;
      const di = (dy * dw + dx) * 3;
      out[di] = src[si];
      out[di + 1] = src[si + 1];
      out[di + 2] = src[si + 2];
    }
  }
  return { data: out, width: dw, height: dh };
}

export function applyExifOrientationRgb(src, w, h, orientation) {
  const map = { 1: 0, 2: 4, 3: 2, 4: 6, 5: 7, 6: 1, 7: 5, 8: 3 };
  return applyDihedralRgb(src, w, h, map[orientation] ?? 0);
}

function cropToAspectRgb(src, w, h, targetAspect) {
  const cur = w / h;
  if (Math.abs(cur - targetAspect) / targetAspect <= 0.015) {
    return { data: src, width: w, height: h, cropped: false };
  }
  let x0 = 0, y0 = 0, nw = w, nh = h;
  if (cur > targetAspect) {
    nw = Math.round(h * targetAspect);
    x0 = Math.floor((w - nw) / 2);
  } else {
    nh = Math.round(w / targetAspect);
    y0 = Math.floor((h - nh) / 2);
  }
  const out = new Float32Array(nw * nh * 3);
  for (let y = 0; y < nh; y++) {
    const srcStart = ((y + y0) * w + x0) * 3;
    out.set(src.subarray(srcStart, srcStart + nw * 3), y * nw * 3);
  }
  return { data: out, width: nw, height: nh, cropped: true };
}

// ---------------------------------------------------------------------------
// 3. 8-Way Dihedral Auto-Alignment & Sub-pixel Shift Check
// ---------------------------------------------------------------------------

function buildNormGradFeature(rgb, w, h) {
  const n = w * h;
  const gray = new Float32Array(n);
  let meanG = 0;
  for (let i = 0; i < n; i++) {
    const v = 0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2];
    gray[i] = v;
    meanG += v;
  }
  meanG /= n;

  const grad = new Float32Array(n);
  let meanE = 0;
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const gx = gray[row + x + 1] - gray[row + x - 1];
      const gy = gray[row + w + x] - gray[row - w + x];
      const mag = Math.sqrt(gx * gx + gy * gy + 1e-8);
      grad[row + x] = mag;
      meanE += mag;
    }
  }
  meanE /= n;

  let varG = 0, varE = 0;
  for (let i = 0; i < n; i++) {
    const dg = gray[i] - meanG;
    const de = grad[i] - meanE;
    varG += dg * dg;
    varE += de * de;
  }
  const invStdG = 1 / (Math.sqrt(varG / n) + 1e-6);
  const invStdE = 1 / (Math.sqrt(varE / n) + 1e-6);

  const feat = new Float32Array(n);
  let meanF = 0;
  for (let i = 0; i < n; i++) {
    const v = 0.6 * (gray[i] - meanG) * invStdG + 0.4 * (grad[i] - meanE) * invStdE;
    feat[i] = v;
    meanF += v;
  }
  meanF /= n;
  let varF = 0;
  for (let i = 0; i < n; i++) {
    const d = feat[i] - meanF;
    varF += d * d;
  }
  const invStdF = 1 / (Math.sqrt(varF / n) + 1e-6);
  for (let i = 0; i < n; i++) feat[i] = (feat[i] - meanF) * invStdF;
  return feat;
}

export function alignRawToPreview(rawF32, rw, rh, prevF32, pw, ph, cropAspect = true) {
  const pAspect = pw / ph;
  const maxSide = 144;
  const tw = pw >= ph ? maxSide : Math.max(32, Math.round((maxSide * pw) / ph));
  const th = pw >= ph ? Math.max(32, Math.round((maxSide * ph) / pw)) : maxSide;

  const scale = Math.min(1, 240 / Math.max(rw, rh));
  const prw = Math.max(32, Math.round(rw * scale));
  const prh = Math.max(32, Math.round(rh * scale));
  const rawProbe = resizeRgbF32(rawF32, rw, rh, prw, prh);
  const prevSmall = resizeRgbF32(prevF32, pw, ph, tw, th);
  const pFeat = buildNormGradFeature(prevSmall, tw, th);

  const rAspect = rw / rh;
  const isSquare = (rAspect >= 0.92 && rAspect <= 1.08) || (pAspect >= 0.92 && pAspect <= 1.08);
  const sameOrient = (rw >= rh) === (pw >= ph);
  const candIds = isSquare ? [0, 1, 2, 3, 4, 5, 6, 7] : sameOrient ? [0, 2, 4, 6] : [1, 3, 5, 7];

  const scores = [];
  for (const tid of candIds) {
    let c = applyDihedralRgb(rawProbe, prw, prh, tid);
    if (cropAspect) c = cropToAspectRgb(c.data, c.width, c.height, pAspect);
    const rs = resizeRgbF32(c.data, c.width, c.height, tw, th);
    const rFeat = buildNormGradFeature(rs, tw, th);
    let dot = 0;
    for (let i = 0; i < pFeat.length; i++) dot += rFeat[i] * pFeat[i];
    scores.push({ ncc: dot / pFeat.length, tid });
  }
  scores.sort((a, b) => b.ncc - a.ncc);
  const best = scores[0];
  const second = scores[1] ? scores[1].ncc : -1;

  let aligned = applyDihedralRgb(rawF32, rw, rh, best.tid);
  let cropped = false;
  if (cropAspect) {
    const cr = cropToAspectRgb(aligned.data, aligned.width, aligned.height, pAspect);
    aligned = { data: cr.data, width: cr.width, height: cr.height };
    cropped = cr.cropped;
  }

  // Coarse integer shift check on 144px grid to detect large lens warp / crop mismatch
  const alignedSmall = resizeRgbF32(aligned.data, aligned.width, aligned.height, tw, th);
  const aFeat = buildNormGradFeature(alignedSmall, tw, th);
  let bestDx = 0, bestDy = 0, bestCorr = -1e9;
  const maxShift = 4;
  for (let dy = -maxShift; dy <= maxShift; dy++) {
    for (let dx = -maxShift; dx <= maxShift; dx++) {
      let s = 0, cnt = 0;
      const y0 = Math.max(0, -dy), y1 = Math.min(th, th - dy);
      const x0 = Math.max(0, -dx), x1 = Math.min(tw, tw - dx);
      for (let y = y0; y < y1; y++) {
        const ra = y * tw;
        const rp = (y + dy) * tw;
        for (let x = x0; x < x1; x++) {
          s += aFeat[ra + x] * pFeat[rp + x + dx];
          cnt++;
        }
      }
      const c = s / Math.max(cnt, 1);
      if (c > bestCorr) {
        bestCorr = c;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }
  const shiftScale = pw / tw;
  return {
    data: aligned.data,
    width: aligned.width,
    height: aligned.height,
    transformId: best.tid,
    transformName: DIHEDRAL_NAMES[best.tid],
    nccScore: best.ncc,
    secondBestNcc: second,
    cropped,
    shiftPx: [bestDx * shiftScale, bestDy * shiftScale],
  };
}

// ---------------------------------------------------------------------------
// 4. Preconditioning, BGU (Matrix-Free Jacobi-PCG), 3D LUT, CDF
// ---------------------------------------------------------------------------

function preconditionRaw(rawF32, w, h, prevF32, pw, ph) {
  // Sample every 16th pixel for fast p99.95 & median estimation
  const nPx = w * h;
  const step = Math.max(1, Math.floor(nPx / 16000));
  const samples = [];
  for (let i = 0; i < nPx; i += step) {
    const o = i * 3;
    samples.push(rawF32[o], rawF32[o + 1], rawF32[o + 2]);
  }
  samples.sort((a, b) => a - b);
  const hi = samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.9995))] || 1;
  const scale = Math.max(hi, 0.25);
  const invScale = 1 / scale;

  // Estimate RAW & Preview median luminance for smooth pre-gamma
  const rLums = [];
  for (let i = 0; i < nPx; i += step) {
    const o = i * 3;
    let r = rawF32[o] * invScale;
    let g = rawF32[o + 1] * invScale;
    let b = rawF32[o + 2] * invScale;
    if (r > 0.96) r = 0.96 + 0.04 * ((r - 0.96) / (r - 0.96 + 0.04));
    if (g > 0.96) g = 0.96 + 0.04 * ((g - 0.96) / (g - 0.96 + 0.04));
    if (b > 0.96) b = 0.96 + 0.04 * ((b - 0.96) / (b - 0.96 + 0.04));
    rLums.push(0.299 * r + 0.587 * g + 0.114 * b);
  }
  rLums.sort((a, b) => a - b);
  const rMed = rLums[Math.floor(rLums.length * 0.5)] || 0.25;

  const pPx = pw * ph;
  const pStep = Math.max(1, Math.floor(pPx / 8000));
  const pLums = [];
  for (let i = 0; i < pPx; i += pStep) {
    const o = i * 3;
    pLums.push(0.299 * prevF32[o] + 0.587 * prevF32[o + 1] + 0.114 * prevF32[o + 2]);
  }
  pLums.sort((a, b) => a - b);
  const pMed = pLums[Math.floor(pLums.length * 0.5)] || 0.5;

  let gamma = 1.0;
  if (rMed > 0.01 && rMed < 0.95 && pMed > 0.05 && pMed < 0.95) {
    gamma = Math.max(0.45, Math.min(2.2, Math.log(pMed) / Math.log(rMed)));
  }

  // Use a 4096-entry LUT for ultra-fast full-res gamma + soft-knee preconditioning
  const lutN = 4096;
  const gammaLut = new Float32Array(lutN + 1);
  for (let i = 0; i <= lutN; i++) {
    const x = i / lutN;
    gammaLut[i] = Math.abs(gamma - 1.0) > 0.03 ? Math.pow(x, gamma) : x;
  }

  const out = new Float32Array(rawF32.length);
  for (let i = 0; i < rawF32.length; i++) {
    let v = rawF32[i] * invScale;
    if (v <= 0) v = 0;
    else if (v > 0.96) {
      const over = v - 0.96;
      v = 0.96 + 0.04 * (over / (over + 0.04));
      if (v > 1) v = 1;
    }
    const idx = v * lutN;
    const i0 = idx | 0;
    const frac = idx - i0;
    out[i] = i0 >= lutN ? gammaLut[lutN] : gammaLut[i0] * (1 - frac) + gammaLut[i0 + 1] * frac;
  }
  return out;
}

/**
 * Bilateral Guided Upsampling (Chen et al., SIGGRAPH 2016) solved via
 * Matrix-Free Jacobi-Preconditioned Conjugate Gradient (exact residual affine model).
 */
export function fitAndApplyBgu(rawF32, w, h, prevF32, pw, ph, opts = {}) {
  const gridSpatialMax = opts.gridSpatialMax ?? 18;
  const gridLuma = opts.gridLuma ?? 12;
  const fitMaxDim = opts.fitMaxDim ?? 200;
  const lamSpatial = opts.lamSpatial ?? 1e-3;
  const lamLuma = opts.lamLuma ?? 2e-3;
  const lamSlope = opts.lamSlope ?? 3e-3;
  const lamBias = opts.lamBias ?? 1e-5;
  const maxIters = opts.maxIters ?? 65;

  const srcFull = opts.precondition === false ? rawF32 : preconditionRaw(rawF32, w, h, prevF32, pw, ph);

  const gw = pw >= ph ? gridSpatialMax : Math.max(6, Math.round((gridSpatialMax * pw) / ph));
  const gh = pw >= ph ? Math.max(6, Math.round((gridSpatialMax * ph) / pw)) : gridSpatialMax;
  const gl = gridLuma;

  const s = Math.min(1, fitMaxDim / Math.max(pw, ph));
  const fw = Math.max(32, Math.round(pw * s));
  const fh = Math.max(32, Math.round(ph * s));
  const k = fw * fh;

  const xImg = resizeRgbF32(srcFull, w, h, fw, fh);
  const yImg = resizeRgbF32(prevF32, pw, ph, fw, fh);

  const nCells = gh * gw * gl;
  const nVars = nCells * 4; // per output channel: [dR, dG, dB, dBias]
  const invK = 1 / k;
  const regScale = 1 / nCells;

  // Precompute per-pixel trilinear indices & weights + RHS + diagonal preconditioner
  const pixCell = new Int32Array(k * 8);
  const pixW = new Float32Array(k * 8);
  const rhs = [new Float64Array(nVars), new Float64Array(nVars), new Float64Array(nVars)];
  const diag = new Float64Array(nVars);

  for (let i = 0; i < nCells; i++) {
    const o = i * 4;
    diag[o] = lamSlope * regScale;
    diag[o + 1] = lamSlope * regScale;
    diag[o + 2] = lamSlope * regScale;
    diag[o + 3] = lamBias * regScale;
  }

  for (let py = 0; py < fh; py++) {
    const yf = fh > 1 ? (py * (gh - 1)) / (fh - 1) : 0;
    const y0 = Math.min(Math.floor(yf), gh - 2);
    const dy = yf - y0;
    const iwy0 = 1 - dy;
    for (let px = 0; px < fw; px++) {
      const xf = fw > 1 ? (px * (gw - 1)) / (fw - 1) : 0;
      const x0 = Math.min(Math.floor(xf), gw - 2);
      const dx = xf - x0;
      const iwx0 = 1 - dx;

      const pi = py * fw + px;
      const p3 = pi * 3;
      const r = xImg[p3], g = xImg[p3 + 1], b = xImg[p3 + 2];
      const luma = Math.max(0, Math.min(1, 0.299 * r + 0.587 * g + 0.114 * b));
      const lf = luma * (gl - 1);
      const l0 = Math.min(Math.floor(lf), gl - 2);
      const dl = lf - l0;
      const iwl0 = 1 - dl;

      const dr = yImg[p3] - r;
      const dg = yImg[p3 + 1] - g;
      const db = yImg[p3 + 2] - b;

      const base = pi * 8;
      let idx = 0;
      for (let by = 0; by < 2; by++) {
        const cy = y0 + by;
        const wy = by ? dy : iwy0;
        for (let bx = 0; bx < 2; bx++) {
          const cx = x0 + bx;
          const wyx = wy * (bx ? dx : iwx0);
          for (let bl = 0; bl < 2; bl++) {
            const cl = l0 + bl;
            const w3 = wyx * (bl ? dl : iwl0);
            const cell = (cy * gw + cx) * gl + cl;
            pixCell[base + idx] = cell;
            pixW[base + idx] = w3;
            idx++;

            const v = cell * 4;
            const w3k = w3 * invK;
            const w3sq = w3 * w3 * invK;
            rhs[0][v] += w3k * r * dr;
            rhs[0][v + 1] += w3k * g * dr;
            rhs[0][v + 2] += w3k * b * dr;
            rhs[0][v + 3] += w3k * dr;

            rhs[1][v] += w3k * r * dg;
            rhs[1][v + 1] += w3k * g * dg;
            rhs[1][v + 2] += w3k * b * dg;
            rhs[1][v + 3] += w3k * dg;

            rhs[2][v] += w3k * r * db;
            rhs[2][v + 1] += w3k * g * db;
            rhs[2][v + 2] += w3k * b * db;
            rhs[2][v + 3] += w3k * db;

            diag[v] += w3sq * r * r;
            diag[v + 1] += w3sq * g * g;
            diag[v + 2] += w3sq * b * b;
            diag[v + 3] += w3sq;
          }
        }
      }
    }
  }

  // Add regularization diagonal contribution
  const wSp = lamSpatial * regScale;
  const wLu = lamLuma * regScale;
  const featMult = [1, 1, 1, 0.25];
  for (let cy = 0; cy < gh; cy++) {
    const ny = (cy > 0 ? 1 : 0) + (cy < gh - 1 ? 1 : 0);
    for (let cx = 0; cx < gw; cx++) {
      const nx = (cx > 0 ? 1 : 0) + (cx < gw - 1 ? 1 : 0);
      for (let cl = 0; cl < gl; cl++) {
        const nl = (cl > 0 ? 1 : 0) + (cl < gl - 1 ? 1 : 0);
        const v = ((cy * gw + cx) * gl + cl) * 4;
        const regD = (ny + nx) * wSp + nl * wLu;
        for (let f = 0; f < 4; f++) diag[v + f] += regD * featMult[f];
      }
    }
  }

  const invDiag = new Float64Array(nVars);
  for (let i = 0; i < nVars; i++) invDiag[i] = 1 / Math.max(diag[i], 1e-12);

  // Matrix-free operator y = A * x (shared for each channel)
  function applyA(x, out) {
    out.fill(0);
    // Data term: (W^T W x) / k
    for (let pi = 0; pi < k; pi++) {
      const p3 = pi * 3;
      const r = xImg[p3], g = xImg[p3 + 1], b = xImg[p3 + 2];
      const base = pi * 8;
      let pred = 0;
      for (let j = 0; j < 8; j++) {
        const v = pixCell[base + j] * 4;
        const wj = pixW[base + j];
        pred += wj * (x[v] * r + x[v + 1] * g + x[v + 2] * b + x[v + 3]);
      }
      const pk = pred * invK;
      for (let j = 0; j < 8; j++) {
        const v = pixCell[base + j] * 4;
        const wj = pixW[base + j] * pk;
        out[v] += wj * r;
        out[v + 1] += wj * g;
        out[v + 2] += wj * b;
        out[v + 3] += wj;
      }
    }
    // Prior toward identity
    for (let i = 0; i < nCells; i++) {
      const v = i * 4;
      out[v] += lamSlope * regScale * x[v];
      out[v + 1] += lamSlope * regScale * x[v + 1];
      out[v + 2] += lamSlope * regScale * x[v + 2];
      out[v + 3] += lamBias * regScale * x[v + 3];
    }
    // Smoothness along y, x, l
    const strideY = gw * gl * 4;
    const strideX = gl * 4;
    for (let cy = 0; cy < gh; cy++) {
      for (let cx = 0; cx < gw; cx++) {
        for (let cl = 0; cl < gl; cl++) {
          const v = ((cy * gw + cx) * gl + cl) * 4;
          if (cy + 1 < gh) {
            const vn = v + strideY;
            for (let f = 0; f < 4; f++) {
              const d = (x[v + f] - x[vn + f]) * wSp * featMult[f];
              out[v + f] += d;
              out[vn + f] -= d;
            }
          }
          if (cx + 1 < gw) {
            const vn = v + strideX;
            for (let f = 0; f < 4; f++) {
              const d = (x[v + f] - x[vn + f]) * wSp * featMult[f];
              out[v + f] += d;
              out[vn + f] -= d;
            }
          }
          if (cl + 1 < gl) {
            const vn = v + 4;
            for (let f = 0; f < 4; f++) {
              const d = (x[v + f] - x[vn + f]) * wLu * featMult[f];
              out[v + f] += d;
              out[vn + f] -= d;
            }
          }
        }
      }
    }
  }

  // Solve 3 channels with Jacobi-PCG
  const sol = [new Float64Array(nVars), new Float64Array(nVars), new Float64Array(nVars)];
  const rVec = new Float64Array(nVars);
  const zVec = new Float64Array(nVars);
  const pVec = new Float64Array(nVars);
  const apVec = new Float64Array(nVars);

  for (let ch = 0; ch < 3; ch++) {
    const x = sol[ch];
    const bVec = rhs[ch];
    let bNorm = 0;
    for (let i = 0; i < nVars; i++) {
      rVec[i] = bVec[i];
      bNorm += bVec[i] * bVec[i];
      zVec[i] = invDiag[i] * rVec[i];
      pVec[i] = zVec[i];
    }
    if (bNorm < 1e-20) continue;
    let rz = 0;
    for (let i = 0; i < nVars; i++) rz += rVec[i] * zVec[i];
    const tolSq = bNorm * 1e-8;

    for (let iter = 0; iter < maxIters; iter++) {
      applyA(pVec, apVec);
      let pAp = 0;
      for (let i = 0; i < nVars; i++) pAp += pVec[i] * apVec[i];
      if (pAp <= 1e-24) break;
      const alpha = rz / pAp;
      let rNorm = 0;
      for (let i = 0; i < nVars; i++) {
        x[i] += alpha * pVec[i];
        rVec[i] -= alpha * apVec[i];
        rNorm += rVec[i] * rVec[i];
      }
      if (rNorm <= tolSq) break;
      let rzNew = 0;
      for (let i = 0; i < nVars; i++) {
        zVec[i] = invDiag[i] * rVec[i];
        rzNew += rVec[i] * zVec[i];
      }
      const beta = rzNew / Math.max(rz, 1e-24);
      for (let i = 0; i < nVars; i++) pVec[i] = zVec[i] + beta * pVec[i];
      rz = rzNew;
    }
  }

  // Pack grid into interleaved Float32Array (gh * gw * gl * 12) for fast cache-friendly Y-first slicing
  const grid = new Float32Array(nCells * 12);
  for (let i = 0; i < nCells; i++) {
    const gOff = i * 12;
    const vOff = i * 4;
    for (let ch = 0; ch < 3; ch++) {
      grid[gOff + ch * 4] = sol[ch][vOff];
      grid[gOff + ch * 4 + 1] = sol[ch][vOff + 1];
      grid[gOff + ch * 4 + 2] = sol[ch][vOff + 2];
      grid[gOff + ch * 4 + 3] = sol[ch][vOff + 3];
    }
  }

  // Slice onto full-resolution RAW (Y-first interpolation per row)
  const out = new Float32Array(w * h * 3);
  const x0Arr = new Int32Array(w);
  const dxArr = new Float32Array(w);
  for (let x = 0; x < w; x++) {
    const xf = w > 1 ? (x * (gw - 1)) / (w - 1) : 0;
    const x0 = Math.min(Math.floor(xf), gw - 2);
    x0Arr[x] = x0;
    dxArr[x] = xf - x0;
  }

  const rowGridLen = gw * gl * 12;
  const gy = new Float32Array(rowGridLen);
  const lScale = gl - 1;

  for (let y = 0; y < h; y++) {
    const yf = h > 1 ? (y * (gh - 1)) / (h - 1) : 0;
    const y0 = Math.min(Math.floor(yf), gh - 2);
    const dy = yf - y0;
    const iwy = 1 - dy;
    const r0 = y0 * rowGridLen;
    const r1 = r0 + rowGridLen;
    for (let i = 0; i < rowGridLen; i++) {
      gy[i] = grid[r0 + i] * iwy + grid[r1 + i] * dy;
    }

    const rowPix = y * w * 3;
    for (let x = 0; x < w; x++) {
      const p3 = rowPix + x * 3;
      const r = srcFull[p3], g = srcFull[p3 + 1], b = srcFull[p3 + 2];
      const luma = Math.max(0, Math.min(1, 0.299 * r + 0.587 * g + 0.114 * b));
      const lf = luma * lScale;
      const l0 = Math.min(Math.floor(lf), gl - 2);
      const dl = lf - l0;
      const idl = 1 - dl;

      const x0 = x0Arr[x];
      const dx = dxArr[x];
      const idx = 1 - dx;

      const i00 = (x0 * gl + l0) * 12;
      const i01 = i00 + 12;
      const i10 = ((x0 + 1) * gl + l0) * 12;
      const i11 = i10 + 12;

      const w00 = idx * idl, w01 = idx * dl, w10 = dx * idl, w11 = dx * dl;

      const dr =
        (gy[i00] * w00 + gy[i01] * w01 + gy[i10] * w10 + gy[i11] * w11) * r +
        (gy[i00 + 1] * w00 + gy[i01 + 1] * w01 + gy[i10 + 1] * w10 + gy[i11 + 1] * w11) * g +
        (gy[i00 + 2] * w00 + gy[i01 + 2] * w01 + gy[i10 + 2] * w10 + gy[i11 + 2] * w11) * b +
        (gy[i00 + 3] * w00 + gy[i01 + 3] * w01 + gy[i10 + 3] * w10 + gy[i11 + 3] * w11);

      const dg =
        (gy[i00 + 4] * w00 + gy[i01 + 4] * w01 + gy[i10 + 4] * w10 + gy[i11 + 4] * w11) * r +
        (gy[i00 + 5] * w00 + gy[i01 + 5] * w01 + gy[i10 + 5] * w10 + gy[i11 + 5] * w11) * g +
        (gy[i00 + 6] * w00 + gy[i01 + 6] * w01 + gy[i10 + 6] * w10 + gy[i11 + 6] * w11) * b +
        (gy[i00 + 7] * w00 + gy[i01 + 7] * w01 + gy[i10 + 7] * w10 + gy[i11 + 7] * w11);

      const db =
        (gy[i00 + 8] * w00 + gy[i01 + 8] * w01 + gy[i10 + 8] * w10 + gy[i11 + 8] * w11) * r +
        (gy[i00 + 9] * w00 + gy[i01 + 9] * w01 + gy[i10 + 9] * w10 + gy[i11 + 9] * w11) * g +
        (gy[i00 + 10] * w00 + gy[i01 + 10] * w01 + gy[i10 + 10] * w10 + gy[i11 + 10] * w11) * b +
        (gy[i00 + 11] * w00 + gy[i01 + 11] * w01 + gy[i10 + 11] * w10 + gy[i11 + 11] * w11);

      out[p3] = Math.max(0, Math.min(1, r + dr));
      out[p3 + 1] = Math.max(0, Math.min(1, g + dg));
      out[p3 + 2] = Math.max(0, Math.min(1, b + db));
    }
  }
  return out;
}

/** Regularized Residual 3D LUT solved via Matrix-Free Jacobi-PCG (safe fallback on lens warp). */
export function fitAndApplyLut3d(rawF32, w, h, prevF32, pw, ph, opts = {}) {
  const n = opts.lutSize ?? 13;
  const fitMaxDim = opts.fitMaxDim ?? 220;
  const lamD1 = opts.lamD1 ?? 0.015;
  const lamId = opts.lamId ?? 2e-4;
  const maxIters = opts.maxIters ?? 60;

  const srcFull = preconditionRaw(rawF32, w, h, prevF32, pw, ph);
  const s = Math.min(1, fitMaxDim / Math.max(pw, ph));
  const fw = Math.max(32, Math.round(pw * s));
  const fh = Math.max(32, Math.round(ph * s));
  const k = fw * fh;
  const m = n * n * n;

  const xImg = resizeRgbF32(srcFull, w, h, fw, fh);
  const yImg = resizeRgbF32(prevF32, pw, ph, fw, fh);
  const invK = 1 / k;
  const regScale = 1 / m;

  const pixIdx = new Int32Array(k * 8);
  const pixW = new Float32Array(k * 8);
  const rhs = [new Float64Array(m), new Float64Array(m), new Float64Array(m)];
  const diag = new Float64Array(m);
  diag.fill(lamId * regScale);

  const n1 = n - 1;
  for (let pi = 0; pi < k; pi++) {
    const p3 = pi * 3;
    const r = xImg[p3], g = xImg[p3 + 1], b = xImg[p3 + 2];
    const fr = r * n1, fg = g * n1, fb = b * n1;
    const r0 = Math.min(Math.floor(fr), n - 2);
    const g0 = Math.min(Math.floor(fg), n - 2);
    const b0 = Math.min(Math.floor(fb), n - 2);
    const drf = fr - r0, dgf = fg - g0, dbf = fb - b0;

    const tr = yImg[p3] - r, tg = yImg[p3 + 1] - g, tb = yImg[p3 + 2] - b;
    const base = pi * 8;
    let c = 0;
    for (let br = 0; br < 2; br++) {
      const wr = br ? drf : 1 - drf;
      for (let bg = 0; bg < 2; bg++) {
        const wrg = wr * (bg ? dgf : 1 - dgf);
        for (let bb = 0; bb < 2; bb++) {
          const w3 = wrg * (bb ? dbf : 1 - dbf);
          const idx = ((r0 + br) * n + (g0 + bg)) * n + (b0 + bb);
          pixIdx[base + c] = idx;
          pixW[base + c] = w3;
          c++;
          const wk = w3 * invK;
          rhs[0][idx] += wk * tr;
          rhs[1][idx] += wk * tg;
          rhs[2][idx] += wk * tb;
          diag[idx] += w3 * wk;
        }
      }
    }
  }

  const wD1 = lamD1 * regScale;
  for (let r = 0; r < n; r++) {
    const nr = (r > 0 ? 1 : 0) + (r < n - 1 ? 1 : 0);
    for (let g = 0; g < n; g++) {
      const ng = (g > 0 ? 1 : 0) + (g < n - 1 ? 1 : 0);
      for (let b = 0; b < n; b++) {
        const nb = (b > 0 ? 1 : 0) + (b < n - 1 ? 1 : 0);
        diag[(r * n + g) * n + b] += (nr + ng + nb) * wD1;
      }
    }
  }
  const invDiag = new Float64Array(m);
  for (let i = 0; i < m; i++) invDiag[i] = 1 / Math.max(diag[i], 1e-12);

  function applyA(x, out) {
    out.fill(0);
    for (let pi = 0; pi < k; pi++) {
      const base = pi * 8;
      let pred = 0;
      for (let j = 0; j < 8; j++) pred += pixW[base + j] * x[pixIdx[base + j]];
      const pk = pred * invK;
      for (let j = 0; j < 8; j++) out[pixIdx[base + j]] += pixW[base + j] * pk;
    }
    for (let i = 0; i < m; i++) out[i] += lamId * regScale * x[i];
    const sR = n * n;
    for (let r = 0; r < n; r++) {
      for (let g = 0; g < n; g++) {
        for (let b = 0; b < n; b++) {
          const i = (r * n + g) * n + b;
          if (r + 1 < n) { const d = (x[i] - x[i + sR]) * wD1; out[i] += d; out[i + sR] -= d; }
          if (g + 1 < n) { const d = (x[i] - x[i + n]) * wD1; out[i] += d; out[i + n] -= d; }
          if (b + 1 < n) { const d = (x[i] - x[i + 1]) * wD1; out[i] += d; out[i + 1] -= d; }
        }
      }
    }
  }

  const sol = [new Float64Array(m), new Float64Array(m), new Float64Array(m)];
  const rVec = new Float64Array(m), zVec = new Float64Array(m), pVec = new Float64Array(m), apVec = new Float64Array(m);

  for (let ch = 0; ch < 3; ch++) {
    const x = sol[ch], bVec = rhs[ch];
    let bNorm = 0, rz = 0;
    for (let i = 0; i < m; i++) {
      rVec[i] = bVec[i];
      bNorm += bVec[i] * bVec[i];
      zVec[i] = invDiag[i] * rVec[i];
      pVec[i] = zVec[i];
      rz += rVec[i] * zVec[i];
    }
    if (bNorm < 1e-20) continue;
    const tolSq = bNorm * 1e-8;
    for (let it = 0; it < maxIters; it++) {
      applyA(pVec, apVec);
      let pAp = 0;
      for (let i = 0; i < m; i++) pAp += pVec[i] * apVec[i];
      if (pAp <= 1e-24) break;
      const alpha = rz / pAp;
      let rNorm = 0;
      for (let i = 0; i < m; i++) {
        x[i] += alpha * pVec[i];
        rVec[i] -= alpha * apVec[i];
        rNorm += rVec[i] * rVec[i];
      }
      if (rNorm <= tolSq) break;
      let rzNew = 0;
      for (let i = 0; i < m; i++) {
        zVec[i] = invDiag[i] * rVec[i];
        rzNew += rVec[i] * zVec[i];
      }
      const beta = rzNew / Math.max(rz, 1e-24);
      for (let i = 0; i < m; i++) pVec[i] = zVec[i] + beta * pVec[i];
      rz = rzNew;
    }
  }

  // Build final RGB LUT (m * 3)
  const lut = new Float32Array(m * 3);
  for (let r = 0; r < n; r++) {
    for (let g = 0; g < n; g++) {
      for (let b = 0; b < n; b++) {
        const i = (r * n + g) * n + b;
        lut[i * 3] = Math.max(0, Math.min(1, r / n1 + sol[0][i]));
        lut[i * 3 + 1] = Math.max(0, Math.min(1, g / n1 + sol[1][i]));
        lut[i * 3 + 2] = Math.max(0, Math.min(1, b / n1 + sol[2][i]));
      }
    }
  }

  const out = new Float32Array(w * h * 3);
  const sR = n * n;
  for (let i = 0; i < out.length; i += 3) {
    const fr = srcFull[i] * n1, fg = srcFull[i + 1] * n1, fb = srcFull[i + 2] * n1;
    const r0 = Math.min(Math.floor(fr), n - 2), g0 = Math.min(Math.floor(fg), n - 2), b0 = Math.min(Math.floor(fb), n - 2);
    const dr = fr - r0, dg = fg - g0, db = fb - b0;
    const idr = 1 - dr, idg = 1 - dg, idb = 1 - db;

    const i000 = ((r0 * n + g0) * n + b0) * 3;
    const i001 = i000 + 3;
    const i010 = i000 + n * 3;
    const i011 = i010 + 3;
    const i100 = i000 + sR * 3;
    const i101 = i100 + 3;
    const i110 = i100 + n * 3;
    const i111 = i110 + 3;

    for (let c = 0; c < 3; c++) {
      const c00 = lut[i000 + c] * idb + lut[i001 + c] * db;
      const c01 = lut[i010 + c] * idb + lut[i011 + c] * db;
      const c10 = lut[i100 + c] * idb + lut[i101 + c] * db;
      const c11 = lut[i110 + c] * idb + lut[i111 + c] * db;
      const c0 = c00 * idg + c01 * dg;
      const c1 = c10 * idg + c11 * dg;
      out[i + c] = c0 * idr + c1 * dr;
    }
  }
  return out;
}

export function matchCdf(rawF32, w, h, prevF32, pw, ph) {
  const nSrc = w * h, nRef = pw * ph;
  const out = new Float32Array(rawF32.length);
  for (let c = 0; c < 3; c++) {
    const sh = new Float64Array(256), rh = new Float64Array(256);
    for (let i = c; i < rawF32.length; i += 3) sh[Math.min(255, Math.max(0, (rawF32[i] * 255 + 0.5) | 0))]++;
    for (let i = c; i < prevF32.length; i += 3) rh[Math.min(255, Math.max(0, (prevF32[i] * 255 + 0.5) | 0))]++;
    for (let i = 1; i < 256; i++) { sh[i] += sh[i - 1]; rh[i] += rh[i - 1]; }
    const lut = new Float32Array(256);
    let rj = 0;
    for (let i = 0; i < 256; i++) {
      const sv = sh[i] / nSrc;
      while (rj < 255 && rh[rj] / nRef < sv) rj++;
      lut[i] = rj / 255;
    }
    for (let i = c; i < rawF32.length; i += 3) {
      out[i] = lut[Math.min(255, Math.max(0, (rawF32[i] * 255 + 0.5) | 0))];
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// 5. v4 Tight-Radius Clamped Fast Guided Filter + Highlight-Definition Sharpening
// ---------------------------------------------------------------------------

export function refineClarityAndSharpness(matchedRgbF32, w, h, prevRgbF32, pw, ph, clarity = 0.9, sharpness = 0.75) {
  clarity = Math.max(0, Math.min(1.5, clarity));
  sharpness = Math.max(0, Math.min(2.0, sharpness));
  if (clarity < 0.01 && sharpness < 0.01) return matchedRgbF32;

  const n = w * h;
  const pn = pw * ph;
  const scaleRatio = Math.max(1, Math.max(h / ph, w / pw));

  // BT.601 YCrCb luminance (matches OpenCV BGR2YCrCb)
  const yM = new Float32Array(n);
  const crM = new Float32Array(n);
  const cbM = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = matchedRgbF32[i * 3], g = matchedRgbF32[i * 3 + 1], b = matchedRgbF32[i * 3 + 2];
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    yM[i] = y;
    crM[i] = (r - y) * 0.713;
    cbM[i] = (b - y) * 0.564;
  }

  const yP = new Float32Array(pn);
  for (let i = 0; i < pn; i++) {
    yP[i] = 0.299 * prevRgbF32[i * 3] + 0.587 * prevRgbF32[i * 3 + 1] + 0.114 * prevRgbF32[i * 3 + 2];
  }

  let yOut = new Float32Array(yM);

  // Stage A: Tight-radius Fast Guided Filter (half-res)
  if (clarity >= 0.01) {
    const r = Math.max(4, Math.round(scaleRatio * 2.2));
    const hw = Math.max(64, Math.floor(w / 2));
    const hh = Math.max(64, Math.floor(h / 2));
    const rs = Math.max(2, Math.floor(r / 2));

    const iS = resizePlaneF32(yM, w, h, hw, hh);
    const pS = resizePlaneF32(yP, pw, ph, hw, hh);
    const hn = hw * hh;
    const iiS = new Float32Array(hn);
    const ipS = new Float32Array(hn);
    for (let i = 0; i < hn; i++) {
      iiS[i] = iS[i] * iS[i];
      ipS[i] = iS[i] * pS[i];
    }

    const meanI = boxFilterPlane(iS, hw, hh, rs);
    const meanP = boxFilterPlane(pS, hw, hh, rs);
    const corrI = boxFilterPlane(iiS, hw, hh, rs);
    const corrIP = boxFilterPlane(ipS, hw, hh, rs);

    const aS = new Float32Array(hn);
    const bS = new Float32Array(hn);
    for (let i = 0; i < hn; i++) {
      const varI = Math.max(0, corrI[i] - meanI[i] * meanI[i]);
      const covIP = corrIP[i] - meanI[i] * meanP[i];
      const a = Math.max(0.95, Math.min(1.85, covIP / (varI + 0.0005)));
      aS[i] = a;
      bS[i] = meanP[i] - a * meanI[i];
    }

    const meanA = boxFilterPlane(aS, hw, hh, rs);
    const meanB = boxFilterPlane(bS, hw, hh, rs);
    const aFull = resizePlaneF32(meanA, hw, hh, w, h);
    const bFull = resizePlaneF32(meanB, hw, hh, w, h);

    for (let i = 0; i < n; i++) {
      const yGuided = Math.max(0, Math.min(1, aFull[i] * yM[i] + bFull[i]));
      yOut[i] = Math.max(0, Math.min(1, yM[i] + clarity * (yGuided - yM[i])));
    }
  }

  // Stage B: Auto-calibrated Highlight-Definition + Dual-Scale Optical Sharpening
  if (sharpness >= 0.01) {
    const yOutLow = resizePlaneF32(yOut, w, h, pw, ph);
    const blurP = gaussianBlurPlane(yP, pw, ph, 1.2);
    const blurM = gaussianBlurPlane(yOutLow, pw, ph, 1.2);

    let sumP = 0, sumM = 0, sumHiP = 0, sumHiM = 0, hiCnt = 0;
    for (let i = 0; i < pn; i++) {
      const dp = yP[i] - blurP[i];
      const dm = yOutLow[i] - blurM[i];
      sumP += dp * dp;
      sumM += dm * dm;
      if (yP[i] > 0.62) {
        sumHiP += dp * dp;
        sumHiM += dm * dm;
        hiCnt++;
      }
    }
    const ratio = Math.sqrt((sumP / pn + 1e-8) / (sumM / pn + 1e-8));
    const autoGain = Math.max(0.15, Math.min(1.35, ratio - 1.0));
    let hiBoostExtra = 0;
    if (hiCnt / pn > 0.02) {
      const hiRatio = Math.sqrt((sumHiP / hiCnt + 1e-8) / (sumHiM / hiCnt + 1e-8));
      hiBoostExtra = Math.max(0, Math.min(0.9, hiRatio - 1.0));
    }

    const sigmaFine = Math.max(0.85, Math.min(1.45, 0.46 * scaleRatio));
    const sigmaTex = sigmaFine * 2.3;
    const blurFine = gaussianBlurPlane(yOut, w, h, sigmaFine);
    const blurTex = gaussianBlurPlane(yOut, w, h, sigmaTex);

    const baseFine = 0.95 + 0.65 * autoGain;
    const baseTex = 0.28 + 0.25 * autoGain;

    for (let i = 0; i < n; i++) {
      const yv = yOut[i];
      const dFine = yv - blurFine[i];
      const dTex = yv - blurTex[i];
      const edgeGate = Math.max(0.2, Math.min(1.0, (Math.abs(dFine) - 0.0015) / 0.0055));
      const shadowGate = Math.max(0.3, Math.min(1.0, yv / 0.1));
      const topRolloff = Math.max(0.2, Math.min(1.0, (1.0 - yv) / 0.015));
      const hiWeight = Math.max(0.0, Math.min(1.0, (yv - 0.55) / 0.3));

      const fineGain = baseFine * (1.0 + 0.45 * hiBoostExtra * hiWeight);
      const texGain = baseTex * (1.0 + 0.6 * hiBoostExtra * hiWeight);
      const boostRaw = sharpness * (fineGain * dFine * edgeGate + texGain * dTex) * shadowGate * topRolloff;
      const boost = 0.16 * Math.tanh(boostRaw / 0.16);
      yOut[i] = Math.max(0, Math.min(1, yv + boost));
    }
  }

  // Recombine YCrCb -> RGB
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const y = yOut[i], cr = crM[i], cb = cbM[i];
    out[i * 3] = Math.max(0, Math.min(1, y + 1.403 * cr));
    out[i * 3 + 1] = Math.max(0, Math.min(1, y - 0.714 * cr - 0.344 * cb));
    out[i * 3 + 2] = Math.max(0, Math.min(1, y + 1.773 * cb));
  }
  return out;
}

// ---------------------------------------------------------------------------
// 6. Quantitative Accuracy Metrics (PSNR & CIELAB DeltaE)
// ---------------------------------------------------------------------------

function srgbToLab(r, g, b) {
  const lin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
  const R = lin(r), G = lin(g), B = lin(b);
  let X = (0.4124564 * R + 0.3575761 * G + 0.1804375 * B) / 0.95047;
  let Y = 0.2126729 * R + 0.7151522 * G + 0.072175 * B;
  let Z = (0.0193339 * R + 0.119192 * G + 0.9503041 * B) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(X), fy = f(Y), fz = f(Z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

export function computeMetrics(matchedF32, w, h, prevF32, pw, ph) {
  const mLow = resizeRgbF32(matchedF32, w, h, pw, ph);
  const n = pw * ph;
  let mse = 0, deSum = 0;
  for (let i = 0; i < n; i++) {
    const o = i * 3;
    const dr = mLow[o] - prevF32[o];
    const dg = mLow[o + 1] - prevF32[o + 1];
    const db = mLow[o + 2] - prevF32[o + 2];
    mse += dr * dr + dg * dg + db * db;
    const l1 = srgbToLab(mLow[o], mLow[o + 1], mLow[o + 2]);
    const l2 = srgbToLab(prevF32[o], prevF32[o + 1], prevF32[o + 2]);
    deSum += Math.hypot(l1[0] - l2[0], l1[1] - l2[1], l1[2] - l2[2]);
  }
  mse /= n * 3;
  const psnr = 10 * Math.log10(1 / Math.max(mse, 1e-10));
  return { psnrDb: psnr, deltaE: deSum / n };
}

export function float32RgbToRgba8(rgbF32, w, h) {
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0, j = 0; i < rgbF32.length; i += 3, j += 4) {
    rgba[j] = Math.max(0, Math.min(255, (rgbF32[i] * 255 + 0.5) | 0));
    rgba[j + 1] = Math.max(0, Math.min(255, (rgbF32[i + 1] * 255 + 0.5) | 0));
    rgba[j + 2] = Math.max(0, Math.min(255, (rgbF32[i + 2] * 255 + 0.5) | 0));
    rgba[j + 3] = 255;
  }
  return rgba;
}
