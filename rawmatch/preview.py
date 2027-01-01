"""Universal embedded JPEG preview extractor and RAW/DNG metadata parser.

Supports DNG, ARW, CR2, CR3, NEF, RAF, ORF, RW2, PEF, 3FR, RWL, etc.
Combines three extraction strategies and selects the highest-resolution valid JPEG:
  1. Structural TIFF / SubIFD parsing (exact strip/JPEGInterchange offsets, no byte-scan bugs)
  2. LibRaw (`rawpy.extract_thumb()`) for proprietary containers like Canon CR3 & Fujifilm RAF
  3. Structural JPEG stream parser fallback (properly parses APP/SOS markers so embedded EXIF
     thumbnails inside APP1 do not prematurely truncate the JPEG at an inner FF D9)
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class PreviewCandidate:
    source: str
    jpeg_bytes: bytes
    width: int
    height: int
    orientation: int = 1

    @property
    def pixels(self) -> int:
        return self.width * self.height


@dataclass
class DngGeometryInfo:
    raw_width: Optional[int] = None
    raw_height: Optional[int] = None
    crop_origin: Optional[Tuple[float, float]] = None
    crop_size: Optional[Tuple[float, float]] = None
    orientation: int = 1
    make: str = ""
    model: str = ""
    has_non_identity_opcodes: bool = False
    opcode_summary: List[str] = field(default_factory=list)


def _decode_jpeg_dimensions(jpeg_bytes: bytes) -> Optional[Tuple[int, int, int]]:
    """Validate JPEG bytes and return (width, height, exif_orientation)."""
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            w, h = img.size
            exif = img.getexif()
            orientation = int(exif.get(274, 1)) if exif else 1
            if w > 0 and h > 0:
                return w, h, orientation
    except Exception:
        pass
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None and bgr.size > 0:
        return bgr.shape[1], bgr.shape[0], 1
    return None


def _parse_tiff_candidates_and_info(data: bytes) -> Tuple[List[PreviewCandidate], DngGeometryInfo]:
    """Parse TIFF/DNG IFDs and SubIFDs to find all embedded JPEGs and DNG crop/opcode metadata."""
    candidates: List[PreviewCandidate] = []
    info = DngGeometryInfo()

    if len(data) < 16 or data[:2] not in (b"II", b"MM"):
        return candidates, info

    bo = "<" if data[:2] == b"II" else ">"
    magic, ifd0_off = struct.unpack(bo + "HI", data[2:8])
    if magic not in (42, 0x4F52, 0x5352):  # Standard TIFF, Olympus ORF
        return candidates, info

    visited = set()

    def read_values(typ: int, num: int, val_off: int, raw4: bytes):
        type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
        sz = type_sizes.get(typ, 1)
        total = sz * num
        buf = raw4[:total] if total <= 4 else data[val_off : val_off + total]
        if len(buf) < total:
            return None
        if typ == 2:
            return buf.rstrip(b"\x00").decode("utf-8", errors="ignore").strip()
        if typ == 3:
            return list(struct.unpack(f"{bo}{num}H", buf))
        if typ == 4:
            return list(struct.unpack(f"{bo}{num}I", buf))
        if typ == 5:
            pairs = struct.unpack(f"{bo}{num * 2}I", buf)
            return [pairs[i] / pairs[i + 1] if pairs[i + 1] else 0.0 for i in range(0, len(pairs), 2)]
        return buf

    def inspect_opcode_list3(op_bytes: bytes):
        if len(op_bytes) < 4:
            return
        num_ops = struct.unpack(">I", op_bytes[:4])[0]
        p = 4
        op_names = {1: "WarpRectilinear", 2: "WarpFisheye", 3: "FixVignetteRadial", 9: "GainMap"}
        for _ in range(num_ops):
            if p + 16 > len(op_bytes):
                break
            op_id, _, _, psize = struct.unpack(">IIII", op_bytes[p : p + 16])
            p += 16
            payload = op_bytes[p : p + psize]
            p += psize
            name = op_names.get(op_id, f"Op{op_id}")
            if op_id == 9 and len(payload) >= 76:
                _, _, _, _, _, _, _, _, mv, mh = struct.unpack(">IIIIIIIIII", payload[:40])
                mplanes = struct.unpack(">I", payload[72:76])[0]
                count = mv * mh * mplanes
                if len(payload) >= 76 + 4 * count:
                    gains = struct.unpack(f">{count}f", payload[76 : 76 + 4 * count])
                    gmin, gmax = min(gains), max(gains)
                    non_id = abs(gmin - 1.0) > 1e-3 or abs(gmax - 1.0) > 1e-3
                    if non_id:
                        info.has_non_identity_opcodes = True
                    info.opcode_summary.append(f"{name}({mv}x{mh}, [{gmin:.3f}..{gmax:.3f}])")
            elif op_id == 1 and len(payload) >= 68:
                n_planes = struct.unpack(">I", payload[:4])[0]
                vals = struct.unpack(f">{n_planes * 6}d", payload[4 : 4 + n_planes * 48])
                # Identity is (1, 0, 0, 0, 0, 0) per plane
                non_id = any(
                    abs(vals[i * 6] - 1.0) > 1e-5 or any(abs(vals[i * 6 + j]) > 1e-5 for j in range(1, 6))
                    for i in range(n_planes)
                )
                if non_id:
                    info.has_non_identity_opcodes = True
                info.opcode_summary.append(f"{name}(planes={n_planes}, non_identity={non_id})")
            else:
                info.opcode_summary.append(name)

    def walk_ifd(off: int, label: str):
        if off == 0 or off in visited or off + 2 > len(data):
            return
        visited.add(off)
        cnt = struct.unpack(bo + "H", data[off : off + 2])[0]
        if off + 2 + cnt * 12 + 4 > len(data):
            return

        tags: Dict[int, object] = {}
        pos = off + 2
        for _ in range(cnt):
            tag, typ, num, val_off = struct.unpack(bo + "HHII", data[pos : pos + 12])
            raw4 = data[pos + 8 : pos + 12]
            pos += 12
            if tag in (
                254, 256, 257, 259, 271, 272, 273, 274, 279,
                330, 513, 514, 50719, 50720, 51022,
            ):
                tags[tag] = read_values(typ, num, val_off, raw4)

        next_ifd = struct.unpack(bo + "I", data[pos : pos + 4])[0]

        if label == "IFD0":
            if isinstance(tags.get(271), str):
                info.make = tags[271]
            if isinstance(tags.get(272), str):
                info.model = tags[272]
            if isinstance(tags.get(274), list) and tags[274]:
                info.orientation = int(tags[274][0])

        subfile_type = tags[254][0] if isinstance(tags.get(254), list) and tags[254] else None
        compression = tags[259][0] if isinstance(tags.get(259), list) and tags[259] else None
        ifd_orient = int(tags[274][0]) if isinstance(tags.get(274), list) and tags[274] else info.orientation

        # Capture RAW main SubIFD geometry
        if subfile_type == 0 or (50720 in tags) or (51022 in tags):
            if isinstance(tags.get(256), list) and isinstance(tags.get(257), list):
                info.raw_width = int(tags[256][0])
                info.raw_height = int(tags[257][0])
            if isinstance(tags.get(50719), list) and len(tags[50719]) >= 2:
                info.crop_origin = (float(tags[50719][0]), float(tags[50719][1]))
            if isinstance(tags.get(50720), list) and len(tags[50720]) >= 2:
                info.crop_size = (float(tags[50720][0]), float(tags[50720][1]))
            if isinstance(tags.get(51022), (bytes, bytearray)):
                inspect_opcode_list3(tags[51022])

        # Extract embedded JPEG from JPEGInterchangeFormat (513/514)
        if isinstance(tags.get(513), list) and isinstance(tags.get(514), list):
            j_off, j_len = int(tags[513][0]), int(tags[514][0])
            if j_len > 10000 and j_off + j_len <= len(data):
                jb = data[j_off : j_off + j_len]
                dims = _decode_jpeg_dimensions(jb)
                if dims:
                    w, h, j_ori = dims
                    candidates.append(PreviewCandidate(f"tiff:{label}:jpeg_if", jb, w, h, j_ori if j_ori != 1 else ifd_orient))

        # Extract embedded JPEG from StripOffsets/StripByteCounts with JPEG compression (6 or 7)
        if compression in (6, 7) and isinstance(tags.get(273), list) and isinstance(tags.get(279), list):
            offs, lens = tags[273], tags[279]
            if len(offs) == 1 and len(lens) == 1:
                j_off, j_len = int(offs[0]), int(lens[0])
                if j_len > 10000 and j_off + j_len <= len(data):
                    jb = data[j_off : j_off + j_len]
                    dims = _decode_jpeg_dimensions(jb)
                    if dims:
                        w, h, j_ori = dims
                        candidates.append(PreviewCandidate(f"tiff:{label}:strip", jb, w, h, j_ori if j_ori != 1 else ifd_orient))

        # Recurse SubIFDs and Next IFD
        if isinstance(tags.get(330), list):
            for idx, soff in enumerate(tags[330]):
                walk_ifd(int(soff), f"{label}.SubIFD[{idx}]")
        if next_ifd:
            walk_ifd(next_ifd, f"{label}->Next")

    walk_ifd(ifd0_off, "IFD0")
    return candidates, info


def _scan_structural_jpegs(data: bytes, min_bytes: int = 15000) -> List[PreviewCandidate]:
    """Structural JPEG scanner that skips APP segment payloads so nested EXIF FF D9 won't truncate."""
    candidates: List[PreviewCandidate] = []
    n = len(data)
    pos = 0

    while pos < n - 4:
        start = data.find(b"\xff\xd8\xff", pos)
        if start == -1:
            break

        p = start + 2
        end = -1
        valid = True
        while p < n - 1:
            if data[p] != 0xFF:
                valid = False
                break
            while p < n and data[p] == 0xFF:
                p += 1
            if p >= n:
                valid = False
                break
            marker = data[p]
            p += 1
            if marker == 0xD9:  # EOI
                end = p
                break
            if marker == 0xD8 or (0xD0 <= marker <= 0xD7) or marker == 0x01:
                continue
            if p + 2 > n:
                valid = False
                break
            seg_len = (data[p] << 8) | data[p + 1]
            if seg_len < 2 or p + seg_len > n:
                valid = False
                break
            p += seg_len
            if marker == 0xDA:  # Start of Scan (entropy-coded data until real marker)
                while p < n - 1:
                    ff = data.find(b"\xff", p)
                    if ff == -1 or ff + 1 >= n:
                        valid = False
                        break
                    nxt = data[ff + 1]
                    if nxt == 0x00 or (0xD0 <= nxt <= 0xD7) or nxt == 0xFF:
                        p = ff + 2
                    else:
                        p = ff
                        break
                if not valid:
                    break

        if valid and end > start and (end - start) >= min_bytes:
            jb = data[start:end]
            dims = _decode_jpeg_dimensions(jb)
            if dims:
                w, h, ori = dims
                candidates.append(PreviewCandidate("jpeg_scan", jb, w, h, ori))
            pos = end
        else:
            pos = start + 3

    return candidates


def apply_exif_orientation(bgr: np.ndarray, orientation: int) -> np.ndarray:
    """Apply standard EXIF orientation tag (1..8) to a BGR image."""
    if orientation == 2:
        return cv2.flip(bgr, 1)
    if orientation == 3:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(bgr, 0)
    if orientation == 5:
        return cv2.flip(cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE), 1)
    if orientation == 6:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE), 1)
    if orientation == 8:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def extract_best_preview(raw_obj, file_path: str) -> Tuple[Optional[np.ndarray], Optional[PreviewCandidate], DngGeometryInfo]:
    """Extract the highest-resolution embedded preview from any RAW file.

    Returns:
        (preview_bgr_oriented, best_candidate, dng_geometry_info)
    """
    with open(file_path, "rb") as f:
        data = f.read()

    candidates, info = _parse_tiff_candidates_and_info(data)

    # Also query LibRaw's native thumbnail extractor (critical for CR3, RAF, etc.)
    try:
        thumb = raw_obj.extract_thumb()
        import rawpy

        if thumb.format == rawpy.ThumbFormat.JPEG and len(thumb.data) > 10000:
            dims = _decode_jpeg_dimensions(thumb.data)
            if dims:
                w, h, ori = dims
                candidates.append(PreviewCandidate("rawpy:extract_thumb", thumb.data, w, h, ori))
    except Exception:
        pass

    # Fallback structural JPEG scanner if needed
    if not candidates or max(c.pixels for c in candidates) < 320 * 240:
        candidates.extend(_scan_structural_jpegs(data))

    if not candidates:
        return None, None, info

    best = max(candidates, key=lambda c: (c.pixels, len(c.jpeg_bytes)))
    arr = np.frombuffer(best.jpeg_bytes, dtype=np.uint8)
    preview_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if preview_bgr is None:
        return None, None, info

    preview_bgr = apply_exif_orientation(preview_bgr, best.orientation)
    return preview_bgr, best, info
