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

- File đã sửa: `README.md`, `giao_dien/ung_dung.py`, `cau_hinh/thiet_lap.py`, `kich_ban/tai_ve_cac_mo_hinh.py`, `kich_ban/chay_quy_trinh.py`, `ma_nguon/cac_mo_hinh_ai.py`, `ma_nguon/va_anh.py`, `ma_nguon/quy_trinh.py`, `ma_nguon/tien_xu_ly.py`, một số test cũ.
- File mới: `ma_nguon/dip.py`, `ma_nguon/hau_ky.py`, `ma_nguon/chat_luong.py`, `ma_nguon/cac_chi_so_do.py`, `ma_nguon/danh_gia.py`, `ma_nguon/cac_quy_tac_mau.py`, `ma_nguon/xuat.py`, `ma_nguon/lo.py`, `ma_nguon/sieu_du_lieu.py`, các script CLI tương ứng và nhiều test mới.
- Trong lúc audit, các file thuộc Giai đoạn 2 (`ma_nguon/cac_chi_so_do.py`, `ma_nguon/danh_gia.py`, `kich_ban/danh_gia.py`, `kiem_thu/test_chi_so_do.py`, `kiem_thu/test_danh_gia.py`) đã xuất hiện. Các file này được giữ nguyên, không chỉnh sửa trong Giai đoạn 1.

Không có commit/push nào được thực hiện.

## 3. Cấu trúc module

| Module | Trách nhiệm chính |
| --- | --- |
| `ma_nguon/tien_ich_io.py` | Đọc/ghi ảnh, chuyển đổi BGR, hỗ trợ đường dẫn Unicode |
| `ma_nguon/tien_xu_ly.py` | Khử nhiễu, CLAHE, gamma, unsharp mask, upscale Lanczos |
| `ma_nguon/dip.py` | Thuật toán DIP tự cài: convolution, lọc, histogram, Sobel, morphology, CLAHE |
| `ma_nguon/va_anh.py` | Vá mask, phát hiện vết bẩn/xước |
| `ma_nguon/cac_mo_hinh_ai.py` | Adapter GFPGAN, CodeFormer, Real-ESRGAN, Caffe, DeOldify |
| `ma_nguon/hau_ky.py` | Làm mượt chroma, cân bằng trắng, làm nét |
| `ma_nguon/chat_luong.py` | Đo độ sáng, tương phản, độ nét, nhiễu, màu |
| `ma_nguon/cac_chi_so_do.py` | PSNR, SSIM, MSE, MAE, entropy, BRISQUE/NIQE tùy chọn |
| `ma_nguon/danh_gia.py` | Tạo ảnh suy giảm, chạy phương pháp, tổng hợp bảng |
| `ma_nguon/cac_quy_tac_mau.py` | Áp dụng quy tắc màu theo vùng/mask |
| `ma_nguon/xuat.py` | Xuất PNG/TIFF/JPEG kèm DPI |
| `ma_nguon/lo.py` | Xử lý hàng loạt, gom báo cáo |
| `ma_nguon/sieu_du_lieu.py` | Sidecar JSON, hash ảnh gốc, trạng thái kiểm duyệt |
| `ma_nguon/quy_trinh.py` | Ghép các bước theo `CauHinhQuyTrinh` |
| `ma_nguon/xem_truoc.py` | Tạo HTML slider trước/sau |
| `giao_dien/ung_dung.py` | Giao diện upload, slider, tải kết quả |
| `kich_ban/*.py` | CLI chạy pipeline, batch, benchmark, audit metadata, tải model |

## 4. Luồng pipeline hiện tại

`ma_nguon/quy_trinh.py` thực hiện:

1. Tiền xử lý: khử nhiễu, CLAHE, gamma.
2. Inpaint nếu có mask hoặc bật `auto_inpaint`.
3. Phục hồi khuôn mặt nếu bật `face_restore`.
4. Tô màu nếu bật `colorize`.
5. Áp dụng quy tắc màu nếu có.
6. Upscale bằng Lanczos hoặc Real-ESRGAN.
7. Hậu kỳ: làm nét, làm mượt chroma, cân bằng trắng.
8. Ghi ảnh và metadata nếu được yêu cầu.

Backend DIP có thể chọn `opencv` hoặc `manual`. Với `manual`, median và CLAHE dùng `ma_nguon/dip.py`; bilateral/NLM vẫn dùng OpenCV.

## 5. Kết quả kiểm thử

- Trước khi thêm test Giai đoạn 1: **118 passed**.
- Sau khi thêm API và test Giai đoạn 1: **137 passed in 2.62s**.
- File test mới: `kiem_thu/test_dip_opencv.py` gồm 19 test.
- Không có test cũ nào bị xóa, sửa để ép pass.
- Không có lint/typecheck riêng trong repo; kiểm tra chính là pytest.

## 6. API DIP sau Giai đoạn 1

### API mới

| Hàm | Hành vi |
| --- | --- |
| `convolution(image, kernel, padding="reflect")` | Tích chập thật, lật kernel, trả `float64`, không clip |
| `correlation(image, kernel, padding="reflect")` | Tương quan, không lật kernel, trả `float64` |
| `nhan_gauss(kernel_size=5, sigma=1.0, *, size=None)` | Kernel lẻ, `sigma > 0`, tổng bằng 1 |
| `loc_gauss(image, kernel_size=5, sigma=1.0, padding="reflect")` | Lọc Gaussian, giữ dtype đầu vào |
| `loc_trung_vi(image, kernel_size=3, padding="edge")` | Trung vị, kernel lẻ, giữ dtype đầu vào |
| `can_bang_luoc_do(image)` | Cân bằng histogram; uint8 khớp OpenCV, float/int được chuẩn hóa theo miền giá trị |
| `phat_hien_canh_sobel(image, normalize=True, return_gradients=False)` | Sobel; mặc định trả uint8 0..255, `normalize=False` trả float64 |
| `erosion(image, kernel_size=3, iterations=1, padding="edge")` | Erosion, hỗ trợ kernel chẵn/lẻ, giữ dtype |
| `dilation(image, kernel_size=3, iterations=1, padding="edge")` | Dilation, hỗ trợ kernel chẵn/lẻ, giữ dtype |

### API cũ được giữ

`convolve2d`, `filter2d`, `nhan_hop`, `lam_mo_gauss`, `lam_mo_gauss_thuc`, `lam_mo_hop`, `histogram`, `cac_gradient_sobel`, `bien_do_sobel`, `erode`, `dilate`, `opening`, `closing`, `gradient_hinh_thai`, `mu_tren`, `mu_den`, `clahe`.

Các alias tham số được hỗ trợ:

- `loc_trung_vi(..., size=...)` tương đương `kernel_size=...`
- `nhan_gauss(size=...)` tương đương `kernel_size=...`
- `loc_gauss(size=...)` tương đương `kernel_size=...`
- `lam_mo_gauss(kernel_size=...)`, `lam_mo_gauss_thuc(kernel_size=...)`, `lam_mo_hop(kernel_size=...)`

### Quy ước dtype

- `convolution`, `correlation`, `lam_mo_gauss_thuc`, gradient Sobel: `float64`.
- `loc_trung_vi`, `loc_gauss`, `erosion`, `dilation`: giữ dtype đầu vào.
- Ảnh `uint8`: clip và làm tròn về 0..255.
- Ảnh `float`: không clip về 0..255.
- Ảnh `bool`: trả `bool`.
- Ảnh số nguyên khác: clip theo `np.iinfo(dtype)`.

## 7. Đối chiếu với OpenCV

Các test mới đối chiếu:

- `convolution` với `cv2.filter2D` dùng kernel đã lật, `BORDER_REFLECT_101`.
- `loc_gauss` với `cv2.GaussianBlur`.
- `loc_trung_vi` với `cv2.medianBlur`.
- `can_bang_luoc_do` với `cv2.equalizeHist` cho uint8.
- `phat_hien_canh_sobel` với `cv2.Sobel` ở `CV_64F`, `ksize=3`.
- `erosion`/`dilation` với `cv2.erode`/`cv2.dilate`, `BORDER_REPLICATE`.

Kết quả hiện tại: toàn bộ test đối chiếu pass.

## 8. Rủi ro và điểm cần lưu ý

1. **README đã cũ**: README ghi `118/118 test pass`, trong khi hiện tại là 137 test. README cũng mô tả `ma_nguon/dip.py` là "NumPy thuần", nhưng module vẫn dùng OpenCV cho chuyển đổi màu và CLAHE.
2. **CLAHE vẫn dùng OpenCV ở một phần**: `_nhu_xam`, `clahe` và nhánh màu của `can_bang_luoc_do` dùng `cv2.cvtColor`. Phần lõi convolution/median/Gaussian/Sobel/morphology là NumPy.
3. **`nhan_gauss` thay đổi hành vi cũ**: trước đây `sigma <= 0` được tự tính; hiện tại `sigma <= 0` báo lỗi theo yêu cầu API mới. Các caller hiện tại đều truyền `sigma > 0`, nhưng đây là thay đổi cần ghi nhận.
4. **Sobel với ảnh màu float**: `_nhu_xam` dùng `cv2.cvtColor`; OpenCV có thể yêu cầu `float32` thay vì `float64`. Chưa có test cho trường hợp này.
5. **Histogram equalization cho float/int**: không tương đương từng mức với OpenCV; chỉ uint8 được đối chiếu chính xác. Float/int được chuẩn hóa theo min/max.
6. **Morphology kernel chẵn**: hỗ trợ nhưng anchor lấy `size // 2`, có thể khác OpenCV ở một số cấu hình kernel chẵn.
7. **AI pipeline chưa chạy end-to-end trong audit**: model `.pth`/Caffe không có trong repo; test AI dùng mock/kiểm tra adapter. Không có kết luận nào về chất lượng phục hồi thật.
8. **Các chỉ số benchmark chưa được xác minh độc lập**: `ma_nguon/cac_chi_so_do.py` và `ma_nguon/danh_gia.py` đã có test, nhưng báo cáo số liệu thực tế cần chạy trên dữ liệu và model cụ thể.
9. **Thiếu cấu hình lint/typecheck**: repo chưa có `pyproject.toml`, `ruff`, `mypy` hoặc CI; chất lượng hiện được kiểm tra chủ yếu bằng pytest.
10. **Phụ thuộc môi trường**: `pytest` không nằm trong `requirements.txt`; cần cài riêng khi chạy test.

## 9. Kết luận Giai đoạn 0 + 1

- Đã audit cấu trúc, luồng pipeline, API DIP, test và các rủi ro chính.
- Đã bổ sung API DIP theo yêu cầu, giữ backward compatibility với caller và test cũ.
- Đã thêm 19 test đối chiếu OpenCV.
- Toàn bộ 137 test pass.
- Giai đoạn 2 hiện đã có một phần trong repo nhưng không được mở rộng trong báo cáo này.
