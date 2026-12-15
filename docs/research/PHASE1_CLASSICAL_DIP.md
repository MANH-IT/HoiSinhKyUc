# Phase 1 — Classical DIP Research & Engineering

## 1. Phạm vi và mục tiêu

Phase 1 xây dựng một nhóm module DIP cổ điển **độc lập** bằng NumPy, phục vụ nghiên cứu và kiểm chứng trước khi đưa vào bất kỳ pipeline phục chế nào.

Phạm vi đã làm:

- Chuyển đổi không gian màu: RGB/BGR → grayscale, grayscale → RGB, RGB → HSV.
- Lọc bilateral với công thức range × spatial đầy đủ.
- Gamma correction theo định nghĩa forward `I_out = I_in ^ gamma`.
- Unsharp masking có `strength`, `sigma`, `threshold`.
- Ước tính nhiễu bằng MAD của high-pass residual.
- Unit test số học, test biên, test đối chiếu OpenCV và benchmark thật.

Không làm trong Phase 1:

- Không dùng pretrained model/weight, không tải tài nguyên mạng.
- Không cài dependency mới.
- Không sửa `ma_nguon/`, `giao_dien/`, CLI/UI, test cũ, `requirements*.txt`.
- Không thay baseline benchmark cũ của dự án.

## 2. Quy ước dữ liệu và API

Tất cả hàm công khai nằm ở `nghien_cuu/dip/__init__.py`. Quy ước được ghi trực tiếp trong docstring và kiểm tra bằng test:

| Tham số | Quy ước |
|---|---|
| Ảnh `uint8` | Giá trị `0..255`; kết quả `uint8` được làm tròn bằng `np.rint` và clip |
| Ảnh `float` | Giá trị `0..1`; kết quả là `float64` trừ khi ghi rõ `output_dtype` |
| Hình dạng | Grayscale `(H, W)`; màu `(H, W, 3)`; `(H, W, 1)` được chấp nhận ở primitive |
| Giá trị không hợp lệ | NaN/Inf bị từ chối; float ngoài `[0, 1]` bị từ chối |
| Kênh màu | Mặc định là `RGB`; `BGR` chỉ dùng khi truyền rõ `thu_tu_kenh="bgr"` hoặc gọi `bgr_sang_xam` |
| HSV | `H` tính bằng độ `[0, 360)`, `S`/`V` trong `[0, 1]`; pixel achromatic có `H = 0` |
| Bilateral | `sigma_range` tính theo cấp 8-bit `0..255`; chỉ nhận grayscale 2D |
| Gamma | Forward gamma; `gamma > 1` tối hơn, `gamma < 1` sáng hơn |
| Unsharp | `threshold` tính theo cấp 8-bit; `strength = 0` trả về bản copy |
| Noise | `uint8` trả về sigma theo cấp `0..255`; `float` trả về sigma theo đơn vị `0..1` |

Validation được tập trung trong `nghien_cuu/dip/_chung.py` để tránh quy ước rời rạc giữa các module.

## 3. Kiến trúc module

| File | Vai trò |
|---|---|
| `nghien_cuu/dip/_chung.py` | Validate ảnh, chuyển `uint8/float` ↔ levels, kiểm tra tham số |
| `nghien_cuu/dip/mau.py` | `rgb_sang_xam`, `bgr_sang_xam`, `xam_sang_rgb`, `rgb_sang_hsv` |
| `nghien_cuu/dip/bo_loc.py` | `nhan_gauss`, `cac_muc_do_lam_mo`, `loc_gauss` |
| `nghien_cuu/dip/song_phuong.py` | `loc_song_phuong` exact với row chunking |
| `nghien_cuu/dip/gamma.py` | `dung_gamma` |
| `nghien_cuu/dip/lam_net.py` | `mat_na_unsharp` |
| `nghien_cuu/dip/nhieu.py` | `uoc_luong_mad_nhieu`, alias `uoc_luong_nhieu` |
| `kich_ban/danh_gia_giai_doan1.py` | Tạo `docs/research/phase1_benchmark.json` |

Test architectural `kiem_thu/test_nghien_cuu_tich_hop.py` kiểm tra rằng `nghien_cuu/dip/*.py` **không** chứa `cv2` hoặc `torch`.

## 4. Chuyển đổi không gian màu

Công thức grayscale:

```text
Y = 0.299 * R + 0.587 * G + 0.114 * B
```

Điểm cần phân biệt:

- `rgb_sang_xam(image)` dùng đúng thứ tự R,G,B.
- `bgr_sang_xam(image)` đảo kênh trước khi áp công thức; đây là nguồn lỗi thường gặp với ảnh OpenCV.
- Với `uint8`, kết quả là `np.rint(Y)` sau clip `0..255`.
- Với `float`, đầu vào được coi là `0..1` và kết quả trả về `float64`.

HSV được tính trực tiếp từ RGB, không gọi OpenCV. Test đối chiếu quy ước của OpenCV bằng cách đổi `H_ours / 2` làm tròn sang thang `0..179`, `S`/`V` nhân 255. Kết quả benchmark có `max_hue_diff = 1` ở mọi kích thước.

## 5. Bilateral filtering

Công thức đã cài đặt:

```text
w(i, j) = exp(-||p_i - p_j||² / (2 * sigma_space²))
        * exp(-||I_i - I_j||² / (2 * sigma_range²))
```

Đặc điểm kỹ thuật:

- Grayscale 2D trước; ảnh màu bị từ chối rõ ràng thay vì âm thầm xử lý sai.
- Biên dùng `np.pad(mode="reflect")`, tương đương `BORDER_REFLECT_101`.
- Dùng `sliding_window_view`, cộng dồn từng tap của kernel.
- `row_chunk` giới hạn bộ nhớ tạm; `row_chunk=7` cho kết quả giống hệt `row_chunk=64`.
- Độ phức tạp là `O(H * W * radius²)`, không phải bilateral approximation.

Test phủ: ảnh hằng số, impulse, step edge, ảnh nhiễu synthetic, float, chunking và invalid input. Đối chiếu OpenCV có `mean_abs_diff ≈ 2.03` và `max_abs_diff 15..16` cấp xám — khác biệt nằm ở thứ tự làm tròn và chi tiết implementation của OpenCV, không phải sai công thức.

## 6. Gamma correction

Research module dùng **forward gamma**:

```text
I_norm_out = I_norm_in ** gamma
```

Điều này khác với `src/preprocessing.adjust_gamma` hiện tại dùng table `(i / 255) ** (1 / gamma) * 255`. Hai quy ước này không được trộn lẫn; Phase 1 ghi rõ sự khác biệt nhưng **không sửa** pipeline cũ.

Test khẳng định:

- `gamma = 1` là identity nhưng vẫn trả bản copy.
- `gamma > 1` làm tối, `gamma < 1` làm sáng.
- So với công thức NumPy trực tiếp: `max_abs_diff = 0` ở 256/512/1024.
- Ảnh đầu vào không bị sửa in-place.

## 7. Unsharp masking

Công thức:

```text
I_sharp = I + strength * (I - Gaussian(I, sigma))
```

`threshold > 0` dùng high-pass magnitude đã làm mịn để tạo mask, theo hướng giảm khuếch đại nhiễu ở vùng bằng phẳng. Đây không phải bằng chứng rằng ảnh "đẹp hơn"; nó chỉ là kiểm soát độ khuếch đại chi tiết.

Đối chiếu với reference `cv2.GaussianBlur` + cộng trọng số cho thấy `mean_abs_diff ≈ 0.124` và `max_abs_diff = 1`, tức là implementation NumPy khớp công thức. Tuy nhiên tốc độ chậm hơn OpenCV đáng kể vì Gaussian dùng vòng lặp tap trên mảng NumPy; đây là điểm cần tối ưu ở phase sau nếu module được đưa vào pipeline lớn.

## 8. Ước tính nhiễu

Phương pháp chọn cho Phase 1: MAD của residual giữa ảnh và Gaussian-blurred ảnh, kèm hệ số hiệu chỉnh phương sai.

```text
residual = I - Gaussian(I, sigma)
sigma_hat = 1.4826 * MAD(residual) / sqrt(1 - 2*h_center + sum(h²))
```

Giả thiết và giới hạn đã đo bằng benchmark:

| Trường hợp `256x256` | Sigma thật | Kết quả | Sai số |
|---|---:|---:|---:|
| Nhiễu Gaussian, flat | 3 | 3.0169 | 0.56% |
| Nhiễu Gaussian, flat | 8 | 7.9916 | 0.10% |
| Nhiễu Gaussian, flat | 15 | 14.9037 | 0.64% |
| Nhiễu Gaussian, flat | 25 | 24.9892 | 0.04% |
| Step edge, không nhiễu | — | 0.0 | sparse edge bị MAD bỏ qua |
| Texture dày, không nhiễu | — | 91.4152 | residual bị structure chiếm ưu thế |

Kết luận đã ghi trong code/doc: ước tính này đáng tin cho vùng bằng phẳng có nhiễu Gaussian xấp xỉ trắng; không được trình bày như forensic noise signature hay dùng làm bằng chứng chỉnh sửa ảnh.

## 9. Test và validation

Lệnh đã chạy:

```bash
python3 -m pytest -q
```

Kết quả: `200 passed in 5.09s`.

Trong đó:

- 157 test cũ vẫn pass — pipeline hiện tại không bị phá.
- 43 test research mới pass.
- Không mock phép toán số học ở test numerical; OpenCV chỉ xuất hiện trong `kiem_thu/test_nghien_cuu_tham_chieu.py`.
- Test invalid input kiểm tra shape, dtype, gamma/radius/sigma không hợp lệ, NaN/Inf và giá trị ngoài miền.

Các file test research:

- `kiem_thu/test_nghien_cuu_mau.py`
- `kiem_thu/test_nghien_cuu_song_phuong.py`
- `kiem_thu/test_nghien_cuu_gamma.py`
- `kiem_thu/test_nghien_cuu_lam_net.py`
- `kiem_thu/test_nghien_cuu_nhieu.py`
- `kiem_thu/test_nghien_cuu_tham_chieu.py`
- `kiem_thu/test_nghien_cuu_tich_hop.py`

## 10. Benchmark Phase 1

Lệnh tái tạo:

```bash
python3 kich_ban/danh_gia_giai_doan1.py --output docs/research/phase1_benchmark.json --repeat 3
```

Môi trường: Python `3.14.6`, NumPy `2.5.4`, OpenCV `5.0.0`, 12 CPU, seed `20261125`, mỗi case lấy median của 3 lần chạy. Artifact gốc: `docs/research/phase1_benchmark.json`.

### Chuyển đổi màu

| Kích thước | Gray NumPy (ms) | Gray OpenCV (ms) | Max diff | HSV NumPy (ms) | HSV OpenCV (ms) | Max hue diff |
|---|---:|---:|---:|---:|---:|---:|
| 256×256 | 0.978 | 0.025 | 1 | 11.121 | 0.073 | 1 |
| 512×512 | 10.332 | 0.040 | 1 | 52.521 | 0.129 | 1 |
| 1024×1024 | 37.387 | 0.510 | 1 | 201.832 | 0.559 | 1 |

### Bilateral, radius 2, sigma_space 1.5, sigma_range 25

| Kích thước | NumPy (ms) | OpenCV (ms) | Mean diff | Max diff | Peak NumPy (MiB) |
|---|---:|---:|---:|---:|---:|
| 64×64 | 1.863 | 0.036 | 2.0291 | 15 | 2.476 |
| 128×128 | 8.196 | 0.070 | 2.0588 | 15 | 6.824 |
| 256×256 | 20.759 | 0.162 | 2.0267 | 16 | 14.644 |

Bilateral chỉ benchmark tới 256×256 vì implementation exact có chi phí bậc hai theo radius và chậm hơn OpenCV native.

### Gamma, gamma = 1.7

| Kích thước | NumPy (ms) | NumPy reference (ms) | Max diff |
|---|---:|---:|---:|
| 256×256 | 0.353 | 0.288 | 0 |
| 512×512 | 2.568 | 1.357 | 0 |
| 1024×1024 | 15.865 | 25.567 | 0 |

### Unsharp, strength 0.8, sigma 1.5

| Kích thước | NumPy (ms) | OpenCV reference (ms) | Mean diff | Max diff | Peak NumPy (MiB) |
|---|---:|---:|---:|---:|---:|
| 256×256 | 9.858 | 0.402 | 0.1253 | 1 | 3.001 |
| 512×512 | 123.293 | 2.979 | 0.1242 | 1 | 12.001 |
| 1024×1024 | 607.867 | 14.364 | 0.1237 | 1 | 48.001 |

Các số trên là benchmark Phase 1 mới, **không thay thế** `docs/research/BASELINE.md` và không được dùng làm bằng chứng cải thiện chất lượng phục chế.

## 11. So sánh với pipeline cũ và giới hạn

| Tiêu chí | Pipeline cũ | Research Phase 1 |
|---|---|---|
| Chuyển màu | `cv2.cvtColor` trong `ma_nguon/dip.py`, `ma_nguon/chat_luong.py` | NumPy thuần, RGB/BGR tường minh |
| Gamma | Table `(i/255)^(1/gamma)` | Forward `(i/255)^gamma` |
| Bilateral | `cv2.bilateralFilter` trong `ma_nguon/tien_xu_ly.py` | NumPy exact, grayscale, có chunking |
| Unsharp | `cv2.GaussianBlur` + `cv2.addWeighted` | NumPy Gaussian + công thức tường minh |
| Nhiễu | MAD trên residual OpenCV | MAD với hệ số hiệu chỉnh, có đo bias |
| Model | Có adapter pretrained ở `ma_nguon/cac_mo_hinh_ai.py` | Không có model/weight |
| Tốc độ | OpenCV native nhanh hơn | NumPy chậm hơn, đặc biệt Gaussian/unsharp |

Giới hạn cần giữ nguyên khi báo cáo:

- Không có ground-truth restoration pair trong Phase 1, nên **không** tính PSNR/SSIM/FID và không tái sử dụng số liệu benchmark cũ.
- Bilateral grayscale-only; chưa hỗ trợ RGB.
- Gaussian hiện chưa tách separable; chi phí tăng theo `kernel_size²`.
- Noise estimator nhạy với texture; không dùng như công cụ định tuổi/forensic.
- Chưa có module Lab; HSV được chọn vì định nghĩa đơn giản, dễ kiểm chứng và không cần white point.

## 12. Kết luận và hướng tiếp theo

Phase 1 đã hoàn thành phần nền tảng: các primitive DIP cổ điển được cài đặt trong namespace riêng, có quy ước rõ ràng, có test số học/reference và có benchmark thật. Pipeline cũ không thay đổi và toàn bộ 200 test pass.

Hướng kỹ thuật tiếp theo nếu tiếp tục:

1. Tối ưu Gaussian bằng separable convolution trước khi đưa unsharp vào pipeline.
2. Mở rộng bilateral sang RGB bằng fusion trên luminance/chroma có kiểm soát.
3. Xây dataset ground-truth cho PSNR/SSIM trước khi nói về "chất lượng phục chế".
4. Nghiên cứu Lab và white point riêng trong Phase chuyển màu mở rộng.
5. Chỉ tích hợp vào `ma_nguon/` khi đã có criterion đo lường và A/B chống regression.
