"""Zero-dependency EXIF preservation from RAW files to exported JPEG/PNG/TIFF.

Reads standard photographic metadata from TIFF-based RAW files (DNG, ARW, NEF, CR2,
ORF, RW2, PEF, RWL, ...) via Pillow, with automatic fallback to the embedded JPEG
preview's EXIF block for non-TIFF containers (Canon CR3, Fujifilm RAF, etc.).

Always normalizes Orientation to 1 because output pixels are already geometrically
aligned and un-mirrored.
"""

from __future__ import annotations

import io
from typing import Optional, Set

import piexif
from PIL import Image


# Safe, photographic IFD0 tags (excludes TIFF structural & DNG-only tags)
_SAFE_IFD0_TAGS: Set[int] = {
    270,    # ImageDescription
    271,    # Make
    272,    # Model
    274,    # Orientation (forced to 1)
    305,    # Software
    306,    # DateTime
    315,    # Artist
    33432,  # Copyright
}

# Safe ExifIFD photographic tags (excludes huge vendor MakerNote 37500 which can break JPEG 64KB limit)
_SAFE_EXIF_TAGS: Set[int] = {
    33434,  # ExposureTime
    33437,  # FNumber
    34850,  # ExposureProgram
    34855,  # ISOSpeedRatings
    34864,  # SensitivityType
    34866,  # RecommendedExposureIndex
    36864,  # ExifVersion
    36867,  # DateTimeOriginal
    36868,  # DateTimeDigitized
    36880,  # OffsetTime
    36881,  # OffsetTimeOriginal
    36882,  # OffsetTimeDigitized
    37377,  # ShutterSpeedValue
    37378,  # ApertureValue
    37379,  # BrightnessValue
    37380,  # ExposureBiasValue
    37381,  # MaxApertureValue
    37382,  # SubjectDistance
    37383,  # MeteringMode
    37384,  # LightSource
    37385,  # Flash
    37386,  # FocalLength
    40961,  # ColorSpace
    41486,  # FocalPlaneXResolution
    41487,  # FocalPlaneYResolution
    41488,  # FocalPlaneResolutionUnit
    41728,  # FileSource
    41729,  # SceneType
    41985,  # CustomRendered
    41986,  # ExposureMode
    41987,  # WhiteBalance
    41988,  # DigitalZoomRatio
    41989,  # FocalLengthIn35mmFilm
    41990,  # SceneCaptureType
    41991,  # GainControl
    41992,  # Contrast
    41993,  # Saturation
    41994,  # Sharpness
    42033,  # BodySerialNumber
    42034,  # LensSpecification
    42035,  # LensMake
    42036,  # LensModel
}

_SAFE_GPS_TAGS: Set[int] = set(range(0, 32))


def _to_rational(val: float, max_denom: int = 10000) -> tuple[int, int]:
    """Convert float or IFDRational into a clean (num, den) integer tuple for piexif."""
    if hasattr(val, "numerator") and hasattr(val, "denominator"):
        n, d = int(val.numerator), int(val.denominator)
        if d == 0:
            return (0, 1)
        return (n, d)
    if isinstance(val, tuple) and len(val) == 2:
        return (int(val[0]), int(val[1]) if int(val[1]) != 0 else 1)
    f = float(val)
    if f == 0.0:
        return (0, 1)
    if abs(f) < 1.0:
        inv = round(1.0 / abs(f))
        if inv > 0 and abs(1.0 / inv - abs(f)) < 1e-4:
            return (-1 if f < 0 else 1, int(inv))
    num = int(round(f * max_denom))
    return (num, max_denom)


def _encode_piexif_value(tag: int, val, ifd_name: str):
    """Coerce Pillow EXIF values into strict types accepted by piexif.dump()."""
    if val is None:
        return None

    tag_info = piexif.TAGS.get(ifd_name, {}).get(tag)
    if tag_info is None:
        return None
    expected_type = tag_info["type"]

    if expected_type == piexif.TYPES.Ascii:
        if isinstance(val, bytes):
            return val.rstrip(b"\x00")
        return str(val).encode("utf-8", errors="ignore")

    if expected_type == piexif.TYPES.Undefined:
        if isinstance(val, bytes):
            return val
        if isinstance(val, (tuple, list)):
            return bytes(int(x) & 0xFF for x in val)
        return str(val).encode("utf-8", errors="ignore")

    if expected_type == piexif.TYPES.Byte:
        if isinstance(val, bytes):
            return tuple(val)
        if isinstance(val, (tuple, list)):
            return tuple(int(x) & 0xFF for x in val)
        return int(val) & 0xFF

    if expected_type in (piexif.TYPES.Short, piexif.TYPES.Long):
        if isinstance(val, (tuple, list)):
            return tuple(max(0, int(round(float(x)))) for x in val)
        return max(0, int(round(float(val))))

    if expected_type == piexif.TYPES.SLong:
        if isinstance(val, (tuple, list)):
            return tuple(int(round(float(x))) for x in val)
        return int(round(float(val)))

    if expected_type == piexif.TYPES.Rational:
        if isinstance(val, (tuple, list)) and not (
            len(val) == 2 and isinstance(val[0], int) and isinstance(val[1], int)
        ):
            out = []
            for item in val:
                n, d = _to_rational(item)
                out.append((max(0, n), max(1, d)))
            return tuple(out)
        n, d = _to_rational(val)
        return (max(0, n), max(1, d))

    if expected_type == piexif.TYPES.SRational:
        if isinstance(val, (tuple, list)) and not (
            len(val) == 2 and isinstance(val[0], int) and isinstance(val[1], int)
        ):
            return tuple(_to_rational(item) for item in val)
        return _to_rational(val)

    return None


def _build_exif_bytes_from_pil(exif_obj: Image.Exif) -> Optional[bytes]:
    """Serialize sanitized photographic EXIF metadata into valid APP1 JPEG EXIF bytes."""
    if not exif_obj:
        return None

    exif_dict = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}

    for tag, val in exif_obj.items():
        if tag in _SAFE_IFD0_TAGS:
            enc = _encode_piexif_value(tag, val, "0th")
            if enc is not None:
                exif_dict["0th"][tag] = enc

    # Always force Orientation = 1 since output pixels are already aligned/un-mirrored
    exif_dict["0th"][piexif.ImageIFD.Orientation] = 1

    try:
        sub_exif = exif_obj.get_ifd(0x8769)
        if sub_exif:
            for tag, val in sub_exif.items():
                if tag in _SAFE_EXIF_TAGS:
                    enc = _encode_piexif_value(tag, val, "Exif")
                    if enc is not None:
                        exif_dict["Exif"][tag] = enc
    except Exception:
        pass

    try:
        sub_gps = exif_obj.get_ifd(0x8825)
        if sub_gps:
            # Skip all-zero dummy GPS coordinates emitted by some DJI firmware
            lat = sub_gps.get(2)
            lon = sub_gps.get(4)
            is_dummy_zero = (
                isinstance(lat, (tuple, list))
                and isinstance(lon, (tuple, list))
                and all(float(x) == 0.0 for x in lat)
                and all(float(x) == 0.0 for x in lon)
            )
            if not is_dummy_zero:
                for tag, val in sub_gps.items():
                    if tag in _SAFE_GPS_TAGS:
                        enc = _encode_piexif_value(tag, val, "GPS")
                        if enc is not None:
                            exif_dict["GPS"][tag] = enc
    except Exception:
        pass

    if len(exif_dict["0th"]) <= 1 and not exif_dict["Exif"] and not exif_dict["GPS"]:
        return None

    try:
        return piexif.dump(exif_dict)
    except Exception:
        # Retry without GPS in case of quirky vendor GPS tags
        exif_dict["GPS"] = {}
        try:
            return piexif.dump(exif_dict)
        except Exception:
            return None


def extract_sanitized_exif_bytes(
    raw_path: str,
    preview_jpeg_bytes: Optional[bytes] = None,
) -> Optional[bytes]:
    """Extract clean JPEG-compatible EXIF bytes from a RAW file or its embedded preview."""
    # Tier 1: Direct TIFF/EXIF read from RAW file (DNG, ARW, NEF, CR2, ORF, RW2, PEF, ...)
    try:
        with Image.open(raw_path) as im:
            ex = im.getexif()
            data = _build_exif_bytes_from_pil(ex)
            if data:
                return data
    except Exception:
        pass

    # Tier 2: Fallback to embedded JPEG preview EXIF (Canon CR3, Fujifilm RAF, etc.)
    if preview_jpeg_bytes:
        try:
            with Image.open(io.BytesIO(preview_jpeg_bytes)) as pim:
                ex = pim.getexif()
                data = _build_exif_bytes_from_pil(ex)
                if data:
                    return data
        except Exception:
            pass

    return None
