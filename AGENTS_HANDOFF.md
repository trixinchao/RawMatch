# AGENTS_HANDOFF.md — RawMatch

Last commit: release-v0.1.0

## 1. Tóm tắt dự án & Tech Stack
- **Tên dự án:** `RawMatch` (`rawmatch`) — Công cụ mã nguồn mở chạy 100% local giúp khôi phục màu sắc, tông da và HDR cục bộ từ lớp Embedded JPEG Preview lên file RAW 16-bit độ phân giải đầy đủ cho mọi hãng máy ảnh (`.DNG`, `.ARW`, `.CR2`/`.CR3`, `.NEF`, `.RAF`, `.ORF`, `.RW2`, `.PEF`, `.RWL`...).
- **Tech Stack:** Python 3.9+, `rawpy` (LibRaw), `opencv-python-headless`, `numpy`, `scipy` (sparse linear solver cho BGU/3D LUT), `Pillow`, `piexif`, `FastAPI` + `Uvicorn` (Local Web UI), `pytest`.
- **Cấu trúc thư mục chính:**
  - `rawmatch/preview.py`: Trích xuất preview 3 lớp (TIFF/SubIFD -> `rawpy.extract_thumb()` -> structural JPEG parser) + đọc DNG `DefaultCropSize` & `OpcodeList3`.
  - `rawmatch/align.py`: Tự động căn chỉnh đủ 8 phép xoay/lật (dihedral) + đo dịch chuyển sub-pixel `phaseCorrelate`.
  - `rawmatch/color_match.py`: `bgu` (Bilateral Guided Upsampling residual affine `18×12` + Y-first L2-cache slicing, mặc định), `lut3d`, `hybrid`, `cdf`, `lab`, và `refine_clarity_and_sharpness` (Clamped Fast Guided Filter chuyển highlight/clarity + auto-calibrated noise-gated luminance sharpening).
  - `rawmatch/exif.py`: Sao chép EXIF thuần Python (TIFF/DNG IFD0/ExifIFD/GPSIFD + fallback EXIF preview), ép `Orientation = 1`.
  - `rawmatch/pipeline.py`: Giải mã RAW 16-bit (`DCB` demosaic + `Blend` highlights), pipeline đơn file & batch đa luồng (`ThreadPoolExecutor`), tự fallback `bgu -> lut3d` và tắt guided clarity nếu lệch hình học > 4 px, xuất `jpg` (4:4:4), `png`, `tiff16`.
  - `rawmatch/cli.py`: CLI `rawmatch` (kèm `--clarity`, `--sharpness`), `rawmatch info`, `rawmatch ui`.
  - `docs/`: Phiên bản Web thuần chạy 100% trong trình duyệt cho GitHub Pages (`index.html`, `js/engine.js` Float32 BGU Matrix-Free PCG + Guided Highlight Clarity + EXIF APP1, `js/worker.js` tải `@colorhythm/libraw-wasm` 833 KB đơn luồng, không cần COOP/COEP).
  - `rawmatch/web/`: Local Web Studio (`server.py`, `static/index.html`) thiết kế theo phong cách Light Studio Minimalism (`#f5f5f5` Dot-Grid Canvas, Manrope, Stitch Floating Surface), mặc định so sánh `Unmatched RAW` vs `RawMatch Full-Res`, hỗ trợ chuyển sang `Preview`, `Space` hold-to-compare, zoom 100%/200%, batch folder.
  - `tests/test_rawmatch.py`: 10 unit tests tổng hợp (không dùng ảnh cá nhân).
  - `README.md`, `README.vi.md`, `LICENSE` (MIT), `pyproject.toml`, `.gitignore`.

## 2. Trạng thái hiện tại
- Đã hoàn thiện core engine (`BGU` + Guided Clarity + Auto-calibrated Luma Sharpness + DCB/Blend RAW), CLI, EXIF preservation, Local Web Studio (Light Studio Minimalism Dot-Grid đồng bộ `@trixinchao/Pinterest-Portfolio`), packaging (`pyproject.toml`), 10/10 unit tests (`pytest`), tài liệu song ngữ (`README.md`, `README.vi.md`), và đồng bộ lên `https://github.com/trixinchao/RawMatch.git`.
- Thư mục `.venv/` đã cài editable `rawmatch[ui]` + `pytest` + `httpx`.

## 3. Thay đổi gần nhất
- **2027-01-01:** Thêm 2 ảnh demo `docs/assets/studio_before_after.jpg` & `docs/assets/batch_processing.jpg` (đã làm sạch đường dẫn macOS sang `/Users/demo/Photos/...`) vào `README.md` và `README.vi.md`.
- **2027-01-01:** Tích hợp chính thức logo & favicon SVG Option 4 (Chamfer Card `RAW` vát góc 45°) vào `docs/favicon.svg`, `rawmatch/web/static/favicon.svg`, `/favicon.svg`, brand-chip cả 2 bản UI và đầu `README.md`/`README.vi.md`.
- **2027-01-01:** Sửa header HTML & link `README.vi.md` trên GitHub Pages; thêm nút chọn thư mục native OS (`Browse` qua `/api/browse-folder`) cho Local Batch UI.
- **2027-01-01:** Hoàn thiện bản Web WASM chạy 100% trên trình duyệt (`docs/` cho GitHub Pages, `PSNR 38.52 dB` / `3.35s` cho 4K DJI DNG), nâng cấp `v4` tight-radius highlight clarity + highlight micro-contrast (`PSNR 38.36 dB`, $\Delta E$ `1.41`), đổi mặc định so sánh sang `RAW vs Final` trên cả 2 bản UI.

## 4. Hướng dẫn cho AI/máy tiếp theo
- **Kích hoạt môi trường & chạy test:**
  ```bash
  source .venv/bin/activate
  pytest -v
  rawmatch ui
  ```
- **Việc có thể làm tiếp:**
  1. Dọn file thử nghiệm `benchmark_samples.py` (hoặc chuyển thành `scripts/benchmark.py`) trước khi push GitHub.
  2. Thay `<your-username>` trong `README.md` / `README.vi.md` bằng GitHub username thật và tạo repo công khai.
  3. (Tùy chọn) Thêm ảnh demo công khai (không chứa ảnh cá nhân nhạy cảm) vào `docs/assets/hero_comparison.jpg` và mở comment ảnh minh họa trong `README.md`.
  4. (Tùy chọn) Triển khai áp dụng `OpcodeList3` (`WarpRectilinear` / `GainMap` non-identity) cho các file DNG bên thứ ba có độ méo ống kính.
