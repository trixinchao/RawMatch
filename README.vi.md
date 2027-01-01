<div align="center">

<p><img src="docs/favicon.svg" width="56" height="56" alt="RawMatch Logo"></p>

<h1>RawMatch</h1>

<p><strong>Khôi phục màu gốc, tông da, highlight và HDR cục bộ từ ảnh Embedded Preview lên file RAW 16-bit độ phân giải tối đa — chạy 100% trên máy của bạn.</strong></p>

<p>
  <a href="https://trixinchao.github.io/RawMatch/"><strong>▶ Mở RawMatch Web Studio (Dùng ngay không cần cài)</strong></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://tringuyen.io.vn/tools/"><strong>Nhiều công cụ hơn</strong></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://github.com/trixinchao"><strong>GitHub (@trixinchao)</strong></a>
</p>

<p>
  <a href="https://github.com/trixinchao/RawMatch#readme">English</a> &nbsp;·&nbsp; <strong>Tiếng Việt</strong>
</p>

</div>

---

## Hai phiên bản: Web (Trình duyệt) vs. Python Local

RawMatch cung cấp **cả 2 phiên bản** dùng chung cùng thuật toán (**LibRaw 16-bit DCB + Blend highlights → Auto-Align 8 chiều → BGU `18×12` → Clamped Guided Highlight Clarity → Auto Luminance Sharpness**), và **cả hai đều xử lý 100% cục bộ trên máy bạn (không upload ảnh lên server)**:

| Tiêu chí | 🌐 Bản Web (`docs/` · GitHub Pages) | 💻 Bản Python Local (`rawmatch` CLI & Studio) |
|---|---|---|
| **Cách dùng** | Mở link [trixinchao.github.io/RawMatch](https://trixinchao.github.io/RawMatch/) dùng ngay, không cần cài Python | Cài 1 lần bằng `pip install -e ".[ui]"` (Python 3.9+) |
| **Chất lượng ảnh (màu, highlight, độ nét)** | **~99–100% tương đương** (`LibRaw` 16-bit WASM + JS PCG BGU) | **100% chuẩn gốc** (`rawpy` 16-bit + SciPy sparse solver) |
| **Tốc độ xử lý 1 ảnh DJI 4K** | ~3.3 giây trong Web Worker | ~2.1–3.1 giây đơn luồng (**~2–3 ảnh/giây** đa luồng) |
| **Giới hạn Batch** | Phù hợp **1–20 ảnh** (chạy tuần tự tránh tràn RAM tab trình duyệt) | **50–500+ ảnh** song song tối đa nhân CPU |
| **File RAW siêu nặng (50–100 MP)** | Dễ chạm trần RAM trình duyệt (~1–2 GB trên Safari/Mobile) | Ổn định, tiết kiệm RAM |
| **Định dạng xuất** | JPG (+ EXIF `Orientation=1`), PNG | JPG (4:4:4 + EXIF), PNG, **TIFF 16-bit** |
| **Ghi file ra ổ cứng** | Chọn file & tải về qua trình duyệt | Đọc/ghi trực tiếp thư mục ổ cứng, hỗ trợ đệ quy thư mục con |
| **Lần mở đầu tiên** | Tải 1 lần file `libraw.wasm` (`833 KB`, sau đó cache) | 100% offline sau khi cài |

> **Khuyên dùng:** Dùng **bản Web** để test nhanh 1–20 ảnh trên bất kỳ máy nào không cần cài đặt; dùng **bản Python Local** khi cần xử lý cả album 50–500 ảnh RAW, máy ảnh 50–100 MP, hoặc xuất **TIFF 16-bit**.

---

## Bài toán RawMatch giải quyết

Khi chụp chế độ **chỉ lưu RAW** trên DJI Osmo Pocket 3/4, máy ảnh không gương lật, action cam hay điện thoại:

- **Xem trên màn hình máy:** ảnh sáng đẹp, trong trẻo, da hồng tự nhiên, HDR cân bằng — vì máy hiển thị lớp **Embedded JPEG Preview** đã qua thuật toán màu của hãng.
- **Mở file RAW trên máy tính (Lightroom / Photoshop / Preview):** ảnh bị **tối, xỉn, sai màu**, và ở chế độ selfie (như DJI Osmo Pocket) còn bị **lật ngang (mirror)**.
- **Trích thẳng lớp Preview ra:** màu giống 100%, **nhưng độ phân giải rất nhỏ** (ví dụ `1280×720` / `720×1280` thay vì `3840×2160` 4K / `1728×3072`).

**RawMatch** tự động trích xuất ảnh preview độ phân giải cao nhất nhúng trong mọi file RAW (`.DNG`, `.ARW`, `.CR2`/`.CR3`, `.NEF`, `.RAF`, `.ORF`, `.RW2`, `.PEF`, `.RWL`...), giải mã RAW **16-bit không cắt cháy sáng**, tự phát hiện **đủ 8 chiều xoay/lật**, rồi dùng thuật toán **Bilateral Guided Upsampling (BGU)** để chuyển trọn vẹn màu sắc lẫn HDR cục bộ lên ảnh RAW full-res mà **giữ nguyên 100% độ nét gốc và bảo toàn EXIF**.

![So sánh Trước/Sau trên RawMatch Studio — RAW gốc vs RawMatch BGU 4K](docs/assets/studio_before_after.jpg)

---

## Kết quả thực tế trên ảnh DJI `.DNG`

Thử nghiệm trên ảnh `.DNG` 16-bit thực tế từ DJI Osmo Pocket 4 Pro (`PP-041`):

| Bối cảnh ảnh | Thuật toán | PSNR ↑ | CIELAB $\Delta E$ ↓ | Đánh giá soi 100% |
|---|---|---:|---:|---|
| **Chân dung 4K selfie** (`3840×2160`, tự `flip_h`) | `CDF` (histogram cơ bản) | 27.61 dB | 4.56 | Da loang đỏ, tương phản gắt |
| | `3D LUT` (17³) | 30.00 dB | 2.82 | Mặt hơi tối hơn preview |
| | **`BGU + Highlight Clarity` (Python)** | **38.36 dB** | **1.41** | **Highlight rõ vượt Preview, texture da tự nhiên, nét 4K** |
| | **`BGU + Highlight Clarity` (Web WASM)** | **38.52 dB** | **1.39** | **3.35s ngay trong trình duyệt, chất lượng y hệt bản Local** |
| **Chân dung dọc selfie** (`1728×3072`, tự `flip_h`) | `CDF` (histogram cơ bản) | 25.90 dB | 5.89 | Tóc ám xanh rêu xỉn |
| | `3D LUT` (17³) | 29.10 dB | 3.25 | Da hơi tối so với face HDR |
| | **`BGU + Highlight Clarity` (Python)** | **33.87 dB** | **2.09** | **Highlight sống mũi trong trẻo, nét căng từng sợi mi & tóc** |

> **Tốc độ:** ~2.2s/ảnh 3K và ~3.1s/ảnh 4K trên 1 luồng (~2–3 ảnh/giây khi chạy batch đa luồng).

---

## Cài đặt nhanh

Yêu cầu **Python 3.9+** (chạy trên macOS, Windows, Linux):

```bash
git clone https://github.com/trixinchao/RawMatch.git
cd RawMatch
python3 -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[ui]"
```

## Cách sử dụng

### 1. Chạy dòng lệnh (CLI)
```bash
# Xử lý hàng loạt cả thư mục RAW (mặc định dùng BGU, tự lật, giữ EXIF, đa luồng)
rawmatch ./thu_muc_anh_raw -o ./anh_da_khop_mau

# Kiểm tra thông tin độ phân giải RAW vs Preview & chiều lật của 1 file
rawmatch info ./thu_muc_anh_raw/DJI_0679.DNG

# Xuất TIFF 16-bit hoặc giảm cường độ khớp màu xuống 85%
rawmatch ./thu_muc_anh_raw -o ./out --format tiff16 --strength 0.85
```

### 2. Mở giao diện Web Local (`rawmatch ui`)
```bash
rawmatch ui
```
Trình duyệt sẽ mở **`http://127.0.0.1:8765`** với:
- **Single Photo Studio:** kéo-thả file RAW, thanh trượt Before/After so sánh trực tiếp với Preview phóng to hoặc RAW gốc, zoom **100% / 200%** soi độ nét, chỉnh thuật toán/cường độ và tải file full-res kèm EXIF.
- **Batch Folder:** bấm nút **Browse** chọn thẳng thư mục ảnh trên máy để xử lý hàng loạt đa luồng kèm thanh tiến độ trực tiếp (không upload ảnh lên mạng, đảm bảo tuyệt đối quyền riêng tư).

![Xử lý hàng loạt đa luồng trên RawMatch Local Studio](docs/assets/batch_processing.jpg)

Chi tiết đầy đủ về thuật toán, Python API và bảng tham số vui lòng xem tại [README.md](README.md).
