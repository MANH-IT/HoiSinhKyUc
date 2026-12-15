# Phát hiện khuyết điểm và chỉnh sửa mask

## 1. Mục tiêu

GĐ3 cải thiện `phat_hien_cac_khuyet_diem()` để không chỉ dựa vào ngưỡng xám cố định,
bổ sung lọc theo connected components, tương phản cục bộ, và cho phép người
dùng chỉnh sửa mask trước khi inpainting. Mục tiêu là tăng khả năng phát hiện
vết xước, vết rách, đốm bụi tout vẫn tránh nhầm mắt, tóc, lông mày, nếp nhăn
và vùng tối tự nhiên.

## 2. Nguyên lý

Pipeline phát hiện khuyết điểm:

```text
ảnh đầu vào
  -> chuyển xám
  -> tính local mean (Gaussian blur)
  -> phát hiện khuyết điểm tối
  -> phát hiện khuyết điểm sáng
  -> black-hat cho vết xước dài
  -> gộp mask nhị phân
  -> lọc connected components
  -> giãn nở mask
  -> confidence map + thống kê
```

Các thành phần:

- `mat_na_tu_cac_khuyet_diem_toi`: phát hiện pixel tối. Có chế độ thích nghi theo
  local mean, kèm ràng buộc pixel phải tối hơn nền và không quá sáng.
- `mat_na_tu_cac_khuyet_diem_sang`: phát hiện pixel sáng theo nguyên lý tương tự.
- `phat_hien_cac_vet_xuoc`: dùng black-hat morphology với kernel chữ nhật.
- `phat_hien_cac_khuyet_diem`: gộp ba nguồn trên, lọc connected components, giãn nở.

## 3. Đặc trưng connected components

Mỗi vùng được đo:

- `area`: diện tích pixel.
- `bbox`: hộp bao `(x, y, w, h)`.
- `aspect_ratio`: `max(w, h) / max(1, min(w, h))`.
- `extent`: `area / (w * h)`.
- `solidity`: `area / hull_area` với `hull_area` là diện tích convex hull.
- `local_contrast`: độ lệch tuyệt đối trung bình giữa pixel và local mean.
- `kind`: phân loại heuristic `scratch`, `dust`, `peeling`, `defect`.

Ngưỡng lọc mặc định:

- `min_area = 8`
- `max_area = 0.25 * số pixel ảnh` nếu không truyền
- `aspect_ratio >= 1.0` mặc định
- `local_contrast >= max(2.0, 6.0 / sensitivity)`
- loại bỏ vùng lớn, gần đặc (`0.9 <= solidity <= 1.1`, diện tích lớn)
- loại bỏ vùng lớn, đặc, tỷ lệ khung hình nhỏ (vùng tối tự nhiên/khuôn mặt)

## 4. Công thức và ngưỡng quan trọng

Ngưỡng thích nghi:

```text
local_mean = GaussianBlur(gray, sigma = max(3, min(height, width) / 20))
dark_adaptive = local_mean - gray >= max(8, dark_threshold * sensitivity * 0.5)
dark = (gray < dark_threshold) OR dark_adaptive
dark = dark AND (gray < local_mean - 3)
dark = dark AND (gray < min(dark_threshold * 2, 96))

light_adaptive = gray - local_mean >= max(8, (255 - light_threshold) * sensitivity * 0.5)
light = (gray > light_threshold) OR light_adaptive
light = light AND (gray > local_mean + 3)
light = light AND (gray > max(light_threshold - 40, 192))
```

Black-hat:

```text
blackhat = morphologyEx(gray, MORPH_BLACKHAT, rect_kernel)
scratch = blackhat > max(4, scratch_threshold * sensitivity)
```

Confidence map là heuristic, không phải xác suất:

```text
confidence(component) = min(1.0, local_contrast / 64.0)
```

## 5. Kết quả trả về

`phat_hien_cac_khuyet_diem(..., return_details=False)` trả mask nhị phân.

`phat_hien_chi_tiet_khuyet_diem(...)` trả dictionary:

- `mask`: mask nhị phân đã chuẩn hóa (0/255).
- `confidence_map`: bản đồ độ tin cậy heuristic.
- `components`: danh sách vùng phát hiện và đặc trưng.
- `stats`: số vùng, số pixel khuyết điểm, tỷ lệ khuyết điểm, kích thước.
- `parameters`: toàn bộ tham số đã dùng.

Các hàm hỗ trợ:

- `chuan_hoa_mat_na`: chuẩn hóa mask và kiểm tra kích thước.
- `thong_ke_mat_na`: thống kê mask.
- `cac_chi_so_do_phan_doan` / `cac_chi_so_do_khuyet_diem` / `tinh_cac_chi_so_do_khuyet_diem` /
  `cac_chi_so_do_mat_na`: Precision, Recall, F1, IoU, Accuracy.
- `gop_cac_mat_na`: gộp mask tự động và mask chỉnh tay.
- `ap_dung_co_ve`: vẽ/xóa vùng trên mask.

## 6. Chỉnh sửa mask thủ công

Giao diện Streamlit tích hợp canvas tự cài (không phụ thuộc thư viện canvas
bên thứ ba):

- Xem ảnh gốc và mask overlay.
- Vẽ thêm vùng cần phục hồi.
- Xóa vùng phát hiện nhầm.
- Điều chỉnh nét vẽ.
- Quay về mask tự động.
- Xem trước kết quả inpainting (Telea/Navier-Stokes).
- Điều chỉnh bán kính inpaint và phương pháp.

Nếu mask chạm vùng trung tâm ảnh, hệ thống cảnh báo và yêu cầu xác nhận trước
khi vá. Mask rỗng được xử lý an toàn (không gọi inpainting). Mask sai kích
thước bị từ chối.

## 7. Kiểm thử

Kết quả test:

- Trước GĐ3: 118/118 test pass.
- Sau GĐ3: 153/153 test pass (đã thêm `test_phat_hien_khuyet_diem.py`).

Các trường hợp kiểm thử:

- ảnh sạch không có khuyết điểm.
- vết xước tổng hợp.
- đốm bụi sáng/tối.
- vùng tối tự nhiên (ellipse).
- ảnh grayscale và RGB.
- mask rỗng, mask toàn ảnh, mask sai kích thước.
- Precision/Recall/F1/IoU với ground truth.
- gộp mask và brush.

## 8. Kết quả thực nghiệm trên dữ liệu tổng hợp

Bộ dữ liệu: `kich_ban/sinh_bo_du_lieu_khuyet_diem.py` tạo 10 ảnh 128×128, mỗi ảnh
có vết xước, đốm bụi và một vùng tối tự nhiên không thuộc ground truth. Kết quả
phát hiện với `dilate=0`, `min_area=8`, `sensitivity=1.0`:

- Precision: 0.347
- Recall: 0.931
- F1-score: 0.438
- IoU: 0.338

Recall cao cho thấy các khuyết điểm tổng hợp được phát hiện tốt. Precision thấp
hơn do black-hat và ngưỡng thích nghi còn bắt thêm một số vùng tương phản cao
gần vết xước. Đây là kết quả trên dữ liệu tổng hợp; ảnh thực tế cần kiểm tra
thủ công.

## 9. Hạn chế

- Phân biệt vết xước thật và nếp nhăn/vết chân chim còn khó vì cùng là cấu trúc
  tối, mảnh.
- Vùng tối tự nhiên lớn được lọc bằng heuristic kích thước/hình dạng, nhưng
  có thể loại bỏ cả khuyết điểm lớn.
- Confidence map là độ tin cậy heuristic, không phải xác suất hiệu chuẩn.
- BRISQUE/NIQE chỉ khả dụng khi cài `opencv-contrib-python`.
- Canvas chỉnh mask tự cài truyền mask qua base64; ảnh rất lớn có thể chậm.

## 10. Thử nghiệm

Chi tiết ablation và kết quả thực nghiệm ở `docs/DEFECT_DETECTION_EXPERIMENTS.md`.

## 11. File liên quan

- `ma_nguon/va_anh.py`
- `giao_dien/ung_dung.py`
- `thanh_phan/trinh_sua_mat_na/`
- `kiem_thu/test_phat_hien_khuyet_diem.py`
- `kich_ban/sinh_bo_du_lieu_khuyet_diem.py`
- `docs/DEFECT_DETECTION.md`
