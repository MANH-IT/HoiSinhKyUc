# Audit dự án Hồi Sinh Ký Ức

## 1. Phạm vi và môi trường

- Thời điểm audit: 2026-11-14.
- Thư mục dự án: `/mnt/d/Baitapopencv/DuAn_HoiSinhKyUc`.
- Phạm vi: Giai đoạn 0 (audit hiện trạng) và Giai đoạn 1 (bổ sung API DIP bằng NumPy).
- Không nằm trong phạm vi: thay đổi pipeline AI, chạy model thật, đánh giá chất lượng ảnh đầu ra, Giai đoạn 2.
- Môi trường test trên WSL:
  - Python 3.14.6
  - NumPy 2.5.4
  - SciPy 1.18.1
  - pytest 9.1.1
  - OpenCV 4.14.0.94 và Pillow 13.0.0 được cài tạm trong `/tmp/hsk-deps`
- `.venv` của dự án là venv Windows nên không chạy trực tiếp trên WSL. Lệnh test dùng:

```bash
PYTHONPATH=/tmp/hsk-deps:. python3 -m pytest -q
```

## 2. Hiện trạng repository

Repository đang có nhiều thay đổi chưa commit từ trước và trong quá trình làm việc. Các nhóm chính:

- File đã sửa: `README.md`, `app/streamlit_app.py`, `config/settings.py`, `scripts/download_models.py`, `scripts/run_pipeline.py`, `src/ai_models.py`, `src/inpainting.py`, `src/pipeline.py`, `src/preprocessing.py`, một số test cũ.
- File mới: `src/dip.py`, `src/postprocess.py`, `src/quality.py`, `src/metrics.py`, `src/benchmark.py`, `src/color_rules.py`, `src/export.py`, `src/batch.py`, `src/metadata.py`, các script CLI tương ứng và nhiều test mới.
- Trong lúc audit, các file thuộc Giai đoạn 2 (`src/metrics.py`, `src/benchmark.py`, `scripts/benchmark.py`, `tests/test_metrics.py`, `tests/test_benchmark.py`) đã xuất hiện. Các file này được giữ nguyên, không chỉnh sửa trong Giai đoạn 1.

Không có commit/push nào được thực hiện.

## 3. Cấu trúc module

| Module | Trách nhiệm chính |
| --- | --- |
| `src/io_utils.py` | Đọc/ghi ảnh, chuyển đổi BGR, hỗ trợ đường dẫn Unicode |
| `src/preprocessing.py` | Khử nhiễu, CLAHE, gamma, unsharp mask, upscale Lanczos |
| `src/dip.py` | Thuật toán DIP tự cài: convolution, lọc, histogram, Sobel, morphology, CLAHE |
| `src/inpainting.py` | Vá mask, phát hiện vết bẩn/xước |
| `src/ai_models.py` | Adapter GFPGAN, CodeFormer, Real-ESRGAN, Caffe, DeOldify |
| `src/postprocess.py` | Làm mượt chroma, cân bằng trắng, làm nét |
| `src/quality.py` | Đo độ sáng, tương phản, độ nét, nhiễu, màu |
| `src/metrics.py` | PSNR, SSIM, MSE, MAE, entropy, BRISQUE/NIQE tùy chọn |
| `src/benchmark.py` | Tạo ảnh suy giảm, chạy phương pháp, tổng hợp bảng |
| `src/color_rules.py` | Áp dụng quy tắc màu theo vùng/mask |
| `src/export.py` | Xuất PNG/TIFF/JPEG kèm DPI |
| `src/batch.py` | Xử lý hàng loạt, gom báo cáo |
| `src/metadata.py` | Sidecar JSON, hash ảnh gốc, trạng thái kiểm duyệt |
| `src/pipeline.py` | Ghép các bước theo `PipelineConfig` |
| `src/preview.py` | Tạo HTML slider trước/sau |
| `app/streamlit_app.py` | Giao diện upload, slider, tải kết quả |
| `scripts/*.py` | CLI chạy pipeline, batch, benchmark, audit metadata, tải model |

## 4. Luồng pipeline hiện tại

`src/pipeline.py` thực hiện:

1. Tiền xử lý: khử nhiễu, CLAHE, gamma.
2. Inpaint nếu có mask hoặc bật `auto_inpaint`.
3. Phục hồi khuôn mặt nếu bật `face_restore`.
4. Tô màu nếu bật `colorize`.
5. Áp dụng quy tắc màu nếu có.
6. Upscale bằng Lanczos hoặc Real-ESRGAN.
7. Hậu kỳ: làm nét, làm mượt chroma, cân bằng trắng.
8. Ghi ảnh và metadata nếu được yêu cầu.

Backend DIP có thể chọn `opencv` hoặc `manual`. Với `manual`, median và CLAHE dùng `src/dip.py`; bilateral/NLM vẫn dùng OpenCV.

## 5. Kết quả kiểm thử

- Trước khi thêm test Giai đoạn 1: **118 passed**.
- Sau khi thêm API và test Giai đoạn 1: **137 passed in 2.62s**.
- File test mới: `tests/test_dip_opencv.py` gồm 19 test.
- Không có test cũ nào bị xóa, sửa để ép pass.
- Không có lint/typecheck riêng trong repo; kiểm tra chính là pytest.

## 6. API DIP sau Giai đoạn 1

### API mới

| Hàm | Hành vi |
| --- | --- |
| `convolution(image, kernel, padding="reflect")` | Tích chập thật, lật kernel, trả `float64`, không clip |
| `correlation(image, kernel, padding="reflect")` | Tương quan, không lật kernel, trả `float64` |
| `gaussian_kernel(kernel_size=5, sigma=1.0, *, size=None)` | Kernel lẻ, `sigma > 0`, tổng bằng 1 |
| `gaussian_filter(image, kernel_size=5, sigma=1.0, padding="reflect")` | Lọc Gaussian, giữ dtype đầu vào |
| `median_filter(image, kernel_size=3, padding="edge")` | Trung vị, kernel lẻ, giữ dtype đầu vào |
| `histogram_equalization(image)` | Cân bằng histogram; uint8 khớp OpenCV, float/int được chuẩn hóa theo miền giá trị |
| `sobel_edge_detection(image, normalize=True, return_gradients=False)` | Sobel; mặc định trả uint8 0..255, `normalize=False` trả float64 |
| `erosion(image, kernel_size=3, iterations=1, padding="edge")` | Erosion, hỗ trợ kernel chẵn/lẻ, giữ dtype |
| `dilation(image, kernel_size=3, iterations=1, padding="edge")` | Dilation, hỗ trợ kernel chẵn/lẻ, giữ dtype |

### API cũ được giữ

`convolve2d`, `filter2d`, `box_kernel`, `gaussian_blur`, `gaussian_blur_float`, `box_blur`, `histogram`, `sobel_gradients`, `sobel_magnitude`, `erode`, `dilate`, `opening`, `closing`, `morphological_gradient`, `top_hat`, `black_hat`, `clahe`.

Các alias tham số được hỗ trợ:

- `median_filter(..., size=...)` tương đương `kernel_size=...`
- `gaussian_kernel(size=...)` tương đương `kernel_size=...`
- `gaussian_filter(size=...)` tương đương `kernel_size=...`
- `gaussian_blur(kernel_size=...)`, `gaussian_blur_float(kernel_size=...)`, `box_blur(kernel_size=...)`

### Quy ước dtype

- `convolution`, `correlation`, `gaussian_blur_float`, gradient Sobel: `float64`.
- `median_filter`, `gaussian_filter`, `erosion`, `dilation`: giữ dtype đầu vào.
- Ảnh `uint8`: clip và làm tròn về 0..255.
- Ảnh `float`: không clip về 0..255.
- Ảnh `bool`: trả `bool`.
- Ảnh số nguyên khác: clip theo `np.iinfo(dtype)`.

## 7. Đối chiếu với OpenCV

Các test mới đối chiếu:

- `convolution` với `cv2.filter2D` dùng kernel đã lật, `BORDER_REFLECT_101`.
- `gaussian_filter` với `cv2.GaussianBlur`.
- `median_filter` với `cv2.medianBlur`.
- `histogram_equalization` với `cv2.equalizeHist` cho uint8.
- `sobel_edge_detection` với `cv2.Sobel` ở `CV_64F`, `ksize=3`.
- `erosion`/`dilation` với `cv2.erode`/`cv2.dilate`, `BORDER_REPLICATE`.

Kết quả hiện tại: toàn bộ test đối chiếu pass.

## 8. Rủi ro và điểm cần lưu ý

1. **README đã cũ**: README ghi `118/118 test pass`, trong khi hiện tại là 137 test. README cũng mô tả `src/dip.py` là "NumPy thuần", nhưng module vẫn dùng OpenCV cho chuyển đổi màu và CLAHE.
2. **CLAHE vẫn dùng OpenCV ở một phần**: `_as_gray`, `clahe` và nhánh màu của `histogram_equalization` dùng `cv2.cvtColor`. Phần lõi convolution/median/Gaussian/Sobel/morphology là NumPy.
3. **`gaussian_kernel` thay đổi hành vi cũ**: trước đây `sigma <= 0` được tự tính; hiện tại `sigma <= 0` báo lỗi theo yêu cầu API mới. Các caller hiện tại đều truyền `sigma > 0`, nhưng đây là thay đổi cần ghi nhận.
4. **Sobel với ảnh màu float**: `_as_gray` dùng `cv2.cvtColor`; OpenCV có thể yêu cầu `float32` thay vì `float64`. Chưa có test cho trường hợp này.
5. **Histogram equalization cho float/int**: không tương đương từng mức với OpenCV; chỉ uint8 được đối chiếu chính xác. Float/int được chuẩn hóa theo min/max.
6. **Morphology kernel chẵn**: hỗ trợ nhưng anchor lấy `size // 2`, có thể khác OpenCV ở một số cấu hình kernel chẵn.
7. **AI pipeline chưa chạy end-to-end trong audit**: model `.pth`/Caffe không có trong repo; test AI dùng mock/kiểm tra adapter. Không có kết luận nào về chất lượng phục hồi thật.
8. **Các chỉ số benchmark chưa được xác minh độc lập**: `src/metrics.py` và `src/benchmark.py` đã có test, nhưng báo cáo số liệu thực tế cần chạy trên dữ liệu và model cụ thể.
9. **Thiếu cấu hình lint/typecheck**: repo chưa có `pyproject.toml`, `ruff`, `mypy` hoặc CI; chất lượng hiện được kiểm tra chủ yếu bằng pytest.
10. **Phụ thuộc môi trường**: `pytest` không nằm trong `requirements.txt`; cần cài riêng khi chạy test.

## 9. Kết luận Giai đoạn 0 + 1

- Đã audit cấu trúc, luồng pipeline, API DIP, test và các rủi ro chính.
- Đã bổ sung API DIP theo yêu cầu, giữ backward compatibility với caller và test cũ.
- Đã thêm 19 test đối chiếu OpenCV.
- Toàn bộ 137 test pass.
- Giai đoạn 2 hiện đã có một phần trong repo nhưng không được mở rộng trong báo cáo này.
