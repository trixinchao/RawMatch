<div align="center">

<p><img src="docs/favicon.svg" width="56" height="56" alt="RawMatch Logo"></p>

<h1>RawMatch</h1>

<p><strong>Restore your camera's in-camera color, skin tones, highlights, and local HDR from the embedded preview onto full-resolution 16-bit RAW photos — 100% locally.</strong></p>

<p>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.9%2B-18181b.svg" alt="Python 3.9+"></a>
  <a href="https://trixinchao.github.io/RawMatch/"><img src="https://img.shields.io/badge/web%20studio-Live%20WASM-10b981.svg" alt="Web Studio Live WASM"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-52525b.svg" alt="License: MIT"></a>
  <a href="#choosing-web-vs-local-edition"><img src="https://img.shields.io/badge/platform-macOS%20%7C%20Windows%20%7C%20Linux%20%7C%20Web-71717a.svg" alt="Platform"></a>
  <a href="#privacy--local-first-design"><img src="https://img.shields.io/badge/privacy-100%25%20local-f59e0b.svg" alt="100% Local"></a>
</p>

<p>
  <a href="https://trixinchao.github.io/RawMatch/"><strong>▶ Launch RawMatch Web Studio (Zero Install)</strong></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://tringuyen.io.vn/tools/"><strong>More Tools</strong></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://github.com/trixinchao"><strong>GitHub (@trixinchao)</strong></a>
</p>

<p>
  <strong>English</strong> &nbsp;·&nbsp; <a href="https://github.com/trixinchao/RawMatch/blob/main/README.vi.md">Tiếng Việt</a>
</p>

</div>

---

## Why RawMatch?

Modern cameras, pocket gimbals, action cameras, drones, and smartphones often leave photographers with an annoying gap when shooting **RAW-only**:

- **On the camera screen**, your photo looks bright, crisp, with flattering skin tones and balanced HDR — because the camera displays its **embedded JPEG preview** processed by the manufacturer's proprietary ISP.
- **When you open the RAW file on your computer** (Lightroom, Camera Raw, Photoshop, Preview), raw sensor data often looks **dark, flat, muddy, color-shifted**, and on selfie modes (like DJI Osmo Pocket) **horizontally mirrored**.
- **If you extract the embedded JPEG preview directly**, the color matches 100% — **but the resolution is tiny** (e.g., `1280×720` or `720×1280` on DJI Osmo Pocket instead of full `3840×2160` 4K / `1728×3072` RAW).

**RawMatch solves this automatically for ANY camera RAW format that embeds a preview** (`.DNG`, `.ARW`, `.CR2`/`.CR3`, `.NEF`, `.RAF`, `.ORF`, `.RW2`, `.PEF`, `.RWL`, and more):

1. Extracts the highest-resolution embedded preview directly from the RAW container.
2. Decodes full-resolution **16-bit RAW** without highlight clipping (`no_auto_bright=True`).
3. Automatically detects **all 8 orientation & mirror states** (`0°/90°/180°/270°` × horizontal flip) and sensor crop bounds.
4. Transfers **both global color science AND spatially-varying local HDR** (such as face brightening and highlight recovery) from the low-res preview onto the full-res RAW using **Bilateral Guided Upsampling (BGU)** (Chen et al., SIGGRAPH 2016) — keeping **100% of full-res RAW sharpness with zero halos**.
5. Preserves original **EXIF metadata** (camera, lens, shutter, aperture, ISO, timestamp, GPS) with normalized `Orientation = 1`.

![RawMatch Before/After Studio Comparison — Unmatched RAW vs RawMatch BGU 4K](docs/assets/studio_before_after.jpg)

---

## Choosing: Web Edition vs. Python Local Edition

RawMatch ships in **two editions** that run the exact same mathematical core (**16-bit LibRaw DCB + Blend highlights → 8-way Auto-Align → BGU `18×12` → Tight-Radius Guided Highlight Clarity → Auto-Calibrated Luminance Sharpness**), both **100% local on your own device (zero server uploads)**:

| Feature | 🌐 Web Edition (`docs/` · GitHub Pages) | 💻 Python Local Edition (`rawmatch` CLI & Studio) |
|---|---|---|
| **Try / Install** | **Zero install** — open [trixinchao.github.io/RawMatch](https://trixinchao.github.io/RawMatch/) | `pip install -e ".[ui]"` (Python 3.9+) |
| **Image Quality (Color, Highlights, Sharpness)** | **~99–100% parity** (`LibRaw` 16-bit WASM + Matrix-Free PCG BGU) | **100% reference** (`rawpy` 16-bit + SciPy sparse solver) |
| **Speed (1 × 4K DJI `.DNG`)** | ~3.3s in browser Web Worker | ~2.1–3.1s single-threaded (**~2–3 photos/sec** multi-threaded) |
| **Batch Scale** | Best for **1–20 photos** (sequential queue to protect browser RAM) | **50–500+ photos** in parallel across all CPU cores |
| **Ultra-Large RAWs (50–100 MP)** | May hit browser tab RAM limit (~1–2 GB on Safari/Mobile) | Smooth & rock-solid (chunked streaming) |
| **Output Formats** | JPEG (+ EXIF `Orientation=1`), PNG | JPEG (4:4:4 + EXIF), PNG, **16-bit TIFF** |
| **Disk Access** | Browser file picker & downloads | Direct local folder read/write + recursive scan |
| **First-Load Overhead** | Downloads `833 KB` `libraw.wasm` once (cached thereafter) | 100% offline after install |

> **Recommendation:** Use the **Web Edition** to instantly test your camera's RAW files or fix a handful of shots on any computer with zero setup. Use the **Python Local Edition** for full shoots (50–500 photos), 50MP+ sensors, or 16-bit TIFF workflows.

---

## Key Features

- **Universal RAW Support** — Powered by `LibRaw` (`rawpy` / `@colorhythm/libraw-wasm`) + a 3-layer embedded preview extractor (TIFF/SubIFD parser → LibRaw thumb → structural JPEG segment scanner). Works across DJI, Sony, Canon, Nikon, Fujifilm, Olympus/OM, Panasonic, Leica, Pentax, Hasselblad, Apple ProRAW, and Samsung Expert RAW.
- **State-of-the-Art Color, Local HDR & Highlight Clarity (`BGU` + Tight-Radius Guided Filter)** — Learns a smooth 3D bilateral grid `(y, x, luminance)` of local 3×4 affine color transforms in residual form, transfers fine specular highlight brilliance via a tight-radius clamped Fast Guided Filter (`r ≈ 2.2 × scale`), and applies highlight-aware auto-calibrated luminance sharpening (16-bit `DCB` demosaic + `Blend` highlights) — outperforming classic histogram matching (`CDF`) by **+7 to +10.7 dB PSNR** with **CIELAB $\Delta E \approx 1.4\text{–}2.1$** and crisper highlights & micro-texture than the embedded preview.
- **Automatic Orientation & Selfie-Mirror Fix** — Tests compatible dihedral symmetries via gradient + luminance normalized cross-correlation; fixes mirrored DJI selfie DNGs automatically.
- **Misalignment Safety Fallback** — Measures geometric shift between RAW and embedded preview. If an in-camera preview applied strong lens distortion correction not present in RAW, RawMatch automatically falls back to a regularized global **3D LUT** to prevent ghosting.
- **Zero-Dependency EXIF Preservation** — Copies photographic EXIF tags natively (no `exiftool` required) and resets `Orientation = 1` so viewers never double-rotate your image.
- **Flexible Export** — Export crisp **4:4:4 JPEG**, lossless **PNG**, or **16-bit TIFF** (Local Edition), with adjustable Color Strength, Highlights & Clarity, and Texture & Sharpness sliders.
- **Light Studio Minimalism UI (Local & Web)** — Dot-Grid Canvas (`#f5f5f5`), collapsible Stitch floating controls, default **Unmatched RAW vs. Matched Full-Res** split slider (with 1-click toggle to **Embedded Preview**), `Space` hold-to-compare, **100% / 200% zoom & pan**, and batch progress telemetry.

---

## Benchmarks (Real 16-bit RAW Photos)

Tested on real **DJI Osmo Pocket 4 Pro (`PP-041`)** `.DNG` files — transferring `720×1280` / `1280×720` embedded previews onto full-resolution `1728×3072` (9:16) and `3840×2160` (4K 16:9) 16-bit RAW images (single-threaded on Apple Silicon):

| Test Scene | Method | PSNR ↑ | CIELAB $\Delta E$ ↓ | Visual Quality at 100% Crop |
|---|---|---:|---:|---|
| **Indoor Still Life**<br>`1728×3072` (preview `720×1280`) | `CDF` (histogram baseline) | 32.23 dB | 2.73 | Slight shadow contrast shift |
| | `LAB` (Reinhard baseline) | 31.10 dB | 3.37 | Flat contrast & hue drift |
| | `3D LUT` (regularized 17³) | 33.82 dB | 2.11 | Clean colors, accurate tones |
| | **`BGU + Highlight Clarity` (Python)** | **38.34 dB** | **1.67** | **Crisp glass/waffle highlights & texture sharper than preview** |
| | **`BGU + Highlight Clarity` (Web WASM)** | **37.36 dB** | **1.64** | **2.47s in browser; near-identical parity with Python** |
| **4K Dual Portrait (Mirrored Selfie)**<br>`3840×2160` (preview `1280×720`, auto `flip_h`) | `CDF` (histogram baseline) | 27.61 dB | 4.56 | Blotchy red skin patches, harsh contrast |
| | `LAB` (Reinhard baseline) | 23.38 dB | 6.31 | Noticeably off exposure & skin tone |
| | `3D LUT` (regularized 17³) | 30.00 dB | 2.82 | Slightly darker faces, subtle edge rim |
| | **`BGU + Highlight Clarity` (Python)** | **38.36 dB** | **1.41** | **Highlight contrast exceeds preview; clean 4K skin & hair** |
| | **`BGU + Highlight Clarity` (Web WASM)** | **38.52 dB** | **1.39** | **3.35s in browser; identical visual quality, zero server** |
| **Vertical Portrait (Mirrored Selfie)**<br>`1728×3072` (preview `720×1280`, auto `flip_h`) | `CDF` (histogram baseline) | 25.90 dB | 5.89 | Greenish/muddy cast in dark hair |
| | `LAB` (Reinhard baseline) | 21.70 dB | 10.01 | Severe exposure & saturation mismatch |
| | `3D LUT` (regularized 17³) | 29.10 dB | 3.25 | Darker skin vs local face HDR |
| | **`BGU + Highlight Clarity` (Python)** | **33.87 dB** | **2.09** | **Crisp specular nose sheen & eyelashes sharper than preview** |

> **Speed:** After Y-first L2-cache-friendly slicing optimization + Fast Guided Filter, **`BGU + Guided Clarity` runs in ~2.2s per 3K photo and ~3.1s per 4K photo** on a single thread (~2–3 photos/sec in multi-threaded batch mode).

---

## How It Works

```mermaid
flowchart LR
    A["RAW File\n(.DNG / .ARW / .CR3 / .NEF / .RAF ...)"] --> B["3-Layer Preview Extractor\n(TIFF SubIFD -> LibRaw -> JPEG Scanner)"]
    A --> C["16-bit RAW Decoder\n(LibRaw DCB, Blend Highlights, DNG Crop)"]
    B --> D["8-Way Dihedral Auto-Align\n(Rotation + Mirror + Sub-pixel Shift Check)"]
    C --> D
    D -->|"shift <= 4px"| E["Bilateral Guided Upsampling (BGU)\n3D Grid (y, x, luma) Local Affine Fit"]
    D -->|"shift > 4px\n(lens warp)"| F["Regularized 3D LUT (17^3)\nGlobal Residual Trilinear Fit"]
    E --> G["Clamped Guided Clarity + Auto Luma Sharpening\n& Sanitized EXIF (Orientation = 1)"]
    F --> G
    G --> H["Full-Res Output\n(JPG 4:4:4 / PNG / 16-bit TIFF)"]
```

### Why BGU beats Histogram Matching (`CDF`), `LAB`, and Global `3D LUT`

1. **Per-channel `CDF`** matches R, G, and B histograms independently, breaking cross-channel ratios and introducing hue shifts (e.g., green cast in dark hair, blotchy skin).
2. **Global `3D LUT`** preserves cross-channel color science cleanly, but cannot model **spatially-varying ISP operations** (like face-aware HDR brightening or vignette compensation). When two regions share similar RAW RGB values but have different target brightness in the preview, a global LUT is forced to compromise or oscillate near edges.
3. **Bilateral Guided Upsampling (`BGU`)** solves a regularized sparse least-squares system over a 3D bilateral grid `(y, x, luminance)` where each grid cell stores a local residual 3×4 affine color transform. Slicing this smooth grid onto full-resolution 16-bit RAW reproduces **both color science and local HDR** while preserving every high-frequency pixel edge untouched.

---

## Supported RAW Formats

Any RAW format supported by `LibRaw` that contains an embedded JPEG preview:

| Brand / Ecosystem | Extensions | Notes |
|---|---|---|
| **DJI** (Osmo Pocket 3/4, Action, Mini/Air/Mavic) | `.DNG` | Full auto-crop (`DefaultCropSize`), auto selfie mirror fix, local HDR match |
| **Apple / Samsung / Google / Ricoh / Leica** | `.DNG` | Supports ProRAW, Expert RAW, and standard Adobe DNG |
| **Sony** | `.ARW` | Extracts largest `PreviewImage` from TIFF/SubIFD |
| **Canon** | `.CR2`, `.CR3` | Uses `LibRaw` extractor for ISOBMFF `.CR3` containers |
| **Nikon** | `.NEF`, `.NRW` | Extracts largest embedded JPEG preview |
| **Fujifilm** | `.RAF` | Transfers in-camera Film Simulations onto full-res RAW |
| **Olympus / OM System** | `.ORF` | TIFF-based preview extraction + EXIF copy |
| **Panasonic / Lumix** | `.RW2` | Supported via LibRaw + preview scanner |
| **Pentax / Hasselblad / Leica / Sigma** | `.PEF`, `.3FR`, `.RWL`, `.SRW`, `.IIQ`, `.X3F` | Supported via universal 3-layer extractor |

> **Tip for Mirrorless / DSLR Users:** Some mirrorless cameras apply strong electronic distortion correction to their embedded JPEG while leaving the RAW uncorrected. RawMatch detects the pixel shift automatically and switches to global `3D LUT` (`--method lut3d`) when needed, or you can choose `lut3d` manually.

---

## Installation

Requires **Python 3.9+**. Works natively on **macOS (Apple Silicon & Intel)**, **Windows**, and **Linux**.

```bash
# 1. Clone the repository
git clone https://github.com/trixinchao/RawMatch.git
cd RawMatch

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell

# 3. Install RawMatch (with Local Web UI support)
pip install -e ".[ui]"
```

If you only need the CLI & Python library without the Web UI:

```bash
pip install -e .
```

---

## Quick Start

### 1. Command-Line Interface (CLI)

Process an entire folder of RAW files with one command (uses **BGU**, auto-alignment, multi-threading, and EXIF preservation by default):

```bash
rawmatch ./my_raw_photos -o ./matched_jpg
```

Process a single file, export 16-bit TIFF, or tune match strength:

```bash
# Export 16-bit TIFF at 90% strength
rawmatch photo.DNG -o ./out --format tiff16 --strength 0.90

# Recursive folder scan with 8 worker threads, keep original filenames
rawmatch ./trip_2026 -o ./trip_matched --recursive --workers 8 --suffix ""

# Use global 3D LUT (useful if a camera applies heavy lens warp to its JPEG preview)
rawmatch ./sony_raws -o ./out --method lut3d
```

Inspect any RAW file's sensor resolution, embedded preview size, orientation, and alignment shift before processing:

```bash
rawmatch info ./my_raw_photos/DJI_0679.DNG
```

Example output:

```text
File:      DJI_0679.DNG
Camera:    DJI PP-041
RAW Size:  3840 x 2160
Preview:   1280 x 720 (325.4 KB, source=rawpy:extract_thumb)
Alignment: flip_h (NCC=0.975, shift=(0.36, -0.11) px)
DNG Ops:   GainMap(32x32, [1.000..1.000]), WarpRectilinear(planes=3, non_identity=False)
```

<details>
<summary><strong>Full CLI Options Reference</strong></summary>

| Flag | Default | Description |
|---|---|---|
| `-o, --output` | `./rawmatch_output` | Output directory |
| `-m, --method` | `bgu` | Algorithm: `bgu`, `lut3d`, `hybrid`, `cdf`, `lab` |
| `-s, --strength` | `1.0` | Blend strength between matched result and aligned RAW (`0.0`–`1.0`) |
| `--clarity` | `0.90` | Guided highlight pop & mid-frequency local clarity transfer (`0.0`–`1.5`) |
| `--sharpness` | `0.75` | Auto-calibrated, noise-gated RAW luminance sharpness (`0.0`–`2.0`) |
| `-f, --format` | `jpg` | Output format: `jpg` (4:4:4), `png`, or `tiff16` |
| `-q, --quality` | `95` | JPEG quality (`1`–`100`) |
| `-w, --workers` | `0` (auto) | Parallel worker threads |
| `-r, --recursive` | `false` | Scan subdirectories recursively |
| `--suffix` | `_matched` | Output filename suffix (`""` keeps original stem) |
| `--skip-existing` | `false` | Skip files that already exist in output directory |
| `--no-exif` | `false` | Disable EXIF metadata preservation |
| `--no-auto-align` | `false` | Disable automatic orientation & mirror detection |
| `--no-aspect-crop` | `false` | Keep full RAW sensor aspect ratio without matching preview crop |
| `--no-fallback` | `false` | Disable auto-fallback from `bgu` to `lut3d` on large geometric shift |
| `--bgu-spatial-grid` | `18` | BGU max spatial grid resolution |
| `--bgu-luma-grid` | `12` | BGU luminance bins |
| `--lut-size` | `17` | 3D LUT grid resolution per channel (`N×N×N`) |

</details>

---

### 2. Local Web Studio (`rawmatch ui`)

Launch the built-in interactive web interface right on your machine:

```bash
rawmatch ui
```

This opens **`http://127.0.0.1:8765`** in your browser with two tabs:

- **Single Photo Studio:** Drag & drop any RAW file, compare **Matched Full-Res RAW** against either **Unmatched RAW** (default) or the **Upscaled Embedded Preview** using an interactive split slider, hold `Space` to flash-compare, zoom **100% / 200% & pan** to inspect sharpness pixel-by-pixel, tweak method/strength/clarity/sharpness live, and download full-res output with EXIF.
- **Batch Folder:** Click **Browse** to pick local input & output directories natively (zero file upload overhead) and watch real-time progress, PSNR, CIELAB $\Delta E$, and auto-flip telemetry for every photo.

![RawMatch Multi-Threaded Local Batch Processing](docs/assets/batch_processing.jpg)

---

### 3. Python API

```python
from rawmatch import MatchConfig, process_batch, process_file

# Single file
cfg = MatchConfig(method="bgu", strength=1.0, output_format="jpg", jpg_quality=95)
res = process_file("photo.DNG", "photo_matched.jpg", config=cfg)
print(f"Done: {res.output_size}, PSNR={res.psnr_db:.2f} dB, dE={res.delta_e:.2f}, EXIF={res.exif_preserved}")

# Multi-threaded folder batch
results = process_batch(["./raw_folder"], "./matched_folder", config=cfg, workers=6)
```

---

## Choosing an Algorithm

| Method | Best For | Pros | Trade-offs |
|---|---|---|---|
| **`bgu`** *(default)* | Almost all photos (especially DJI, smartphones, HDR portraits) | Reproduces both color & local HDR; cleanest 100% edges; ~1.4–2.1s/photo | Requires aligned RAW & preview (auto-falls back to `lut3d` if shift > 4 px) |
| **`lut3d`** | Cameras whose preview has strong lens distortion correction vs RAW | 100% immune to spatial misalignment; smooth global color science | Global only (cannot lift shadowed faces independently of background) |
| **`hybrid`** | Vivid scenes with many small saturated colors + local HDR | Combines global 3D LUT hue twists with local BGU refinement | Slower (~2× `bgu`); can slightly amplify micro-contrast on high-contrast edges |
| **`cdf`** | Ultra-fast previews / baseline comparison | Instant (< 0.2s) | Independent channel mapping can cause hue shifts & blotchy skin |
| **`lab`** | Soft, mild tonal transfer | Very fast (< 0.15s) | Linear mean/std cannot capture non-linear camera tone curves |

---

## Privacy & Local-First Design

RawMatch runs **100% locally on your own CPU**. No photos, previews, or metadata ever leave your device:

- Multi-gigabyte RAW albums process at local disk speed with zero upload latency.
- The Local Web UI binds strictly to `127.0.0.1` and deletes its temporary session workspace on exit.

---

## Development & Testing

```bash
# Install dev dependencies
pip install -e ".[all]"

# Run automated test suite (uses synthetic fixtures, no external RAW files required)
pytest -v
```

### Project Structure

```text
rawmatch/
├── docs/                  # Pure-Browser Web Edition (GitHub Pages: LibRaw WASM + JS PCG BGU)
│   ├── index.html         # Light Studio Minimalism UI (Dot-Grid, RAW vs Final default, Queue)
│   └── js/
│       ├── engine.js      # Pure-JS Float32 BGU (Matrix-Free PCG), 3D LUT, Highlight Clarity & EXIF
│       └── worker.js      # Single-threaded Web Worker loading @colorhythm/libraw-wasm (833 KB)
├── rawmatch/              # Python Local Edition (CLI + FastAPI Studio + Multi-threaded Batch)
│   ├── __init__.py        # Public Python API
│   ├── preview.py         # 3-layer universal embedded JPEG preview extractor & DNG metadata parser
│   ├── align.py           # 8-way dihedral orientation/mirror detection & sub-pixel shift measurement
│   ├── color_match.py     # BGU (fast Y-first slicing), 3D LUT, Hybrid, Tight-Radius Guided Clarity
│   ├── exif.py            # Zero-dependency EXIF extraction, sanitization & Orientation=1 normalization
│   ├── pipeline.py        # Single-file & multi-threaded batch processing engine
│   ├── cli.py             # CLI (`rawmatch`, `rawmatch info`, `rawmatch ui`)
│   └── web/
│       ├── server.py      # Local FastAPI server
│       └── static/
│           └── index.html # Light Studio Minimalism UI (Dot-Grid, RAW vs Final default, Batch)
├── tests/
│   └── test_rawmatch.py   # Synthetic unit tests for alignment, BGU/LUT/Clarity, JPEG scanner & EXIF
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Roadmap

- [ ] Apply non-identity DNG `OpcodeList3` (`WarpRectilinear` & `GainMap`) natively when present in third-party DNGs
- [ ] Optional `exiftool` backend toggle for full vendor MakerNote preservation (e.g. Sony/Fuji recipes)
- [ ] 16-bit PNG & Adobe `.cube` 3D LUT export (for reusing a matched look in Lightroom / DaVinci Resolve)
- [ ] Pre-built standalone installers for macOS (`.dmg`) & Windows (`.exe`) via GitHub Releases
- [ ] Publish to PyPI (`pip install rawmatch`)

---

## References & Acknowledgments

- **Bilateral Guided Upsampling (BGU):** Jiawen Chen, Andrew Adams, Neal Wadhwa, and Samuel W. Hasinoff, *"Bilateral Guided Upsampling"*, ACM Transactions on Graphics (SIGGRAPH Asia 2016).
- **RAW Decoding:** [LibRaw](https://www.libraw.org/) & [rawpy](https://github.com/letmaik/rawpy).

## License

Released under the [MIT License](LICENSE). Contributions, camera RAW test reports, and pull requests are warmly welcome!
