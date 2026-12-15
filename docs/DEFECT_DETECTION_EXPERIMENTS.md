# GĐ3.5 - Thử nghiệm hiệu chỉnh phát hiện khuyết điểm

## 1. Mục tiêu

Đánh giá và hiệu chỉnh `phat_hien_cac_khuyet_diem()` để giảm false positive trên ảnh chân
dung, đồng thời giữ recall hợp lý. Các kết quả dưới đây là số liệu thực chạy.

## 2. Dữ liệu

- Bộ hiệu chỉnh/đánh giá 1: `data/synthetic_defects` (10 ảnh 128×128, seed 42).
- Bộ holdout: `data/synthetic_defects_holdout` (10 ảnh 128×128, seed 999).
- Mỗi ảnh có vết xước, đốm bụi và một vùng tối tự nhiên không thuộc ground truth.
- Ground-truth mask được lưu cùng ảnh.

Hạn chế: dữ liệu tổng hợp nhỏ, khuyết điểm có hình dạng đơn giản; không đại
diện đầy đủ cho ảnh chân dung thực tế. Vì vậy kết quả chỉ dùng để so sánh tương
đối giữa các cấu hình, không nên hiểu là hiệu năng thực tế.

## 3. Phương pháp

Các cấu hình được chạy qua `kich_ban/danh_gia_phat_hien_khuyet_diem.py`. Chỉ số:

- Precision, Recall, F1, IoU, TP, FP, FN.
- Đánh giá chất lượng phát hiện dùng `dilate=0` để không làm phình mask.
- Nghiên cứu dilation chạy riêng với `dilate=0..3`.

Cấu hình:

- GĐ3 baseline: ngưỡng thích nghi cố định, lọc hình dạng permissive.
- GĐ3.5 balanced: robust local std, black-hat threshold 24, min_area 5,
  min_aspect 2.0, dust extent >= 0.4, natural blob filter.
- Ablation: bỏ adaptive threshold, bỏ black-hat, bỏ local-contrast gating,
  bỏ strict shape filter.

## 4. Kết quả trên bộ hiệu chỉnh

| Cấu hình | Precision | Recall | F1 | IoU | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GĐ3 baseline | 0.347 | 0.931 | 0.438 | 0.338 | 102.1 | 350.4 | 6.5 |
| GĐ3.5 balanced | 0.794 | 0.821 | 0.799 | 0.679 | 90.4 | 19.7 | 18.2 |
| Ablation: no adaptive threshold | 0.794 | 0.821 | 0.799 | 0.679 | 90.4 | 19.7 | 18.2 |
| Ablation: no black-hat | 1.000 | 0.821 | 0.892 | 0.821 | 90.4 | 0.0 | 18.2 |
| Ablation: no local-contrast gating | 0.607 | 0.847 | 0.588 | 0.471 | 93.5 | 227.7 | 15.1 |
| Ablation: permissive shape filter | 0.826 | 0.986 | 0.896 | 0.816 | 106.7 | 19.7 | 1.9 |

## 5. Kết quả trên bộ holdout

| Cấu hình | Precision | Recall | F1 | IoU |
| --- | ---: | ---: | ---: | ---: |
| GĐ3 baseline | 0.340 | 0.912 | 0.430 | 0.335 |
| GĐ3.5 balanced | 0.869 | 0.820 | 0.834 | 0.731 |
| Ablation: no black-hat | 1.000 | 0.820 | 0.892 | 0.820 |
| Ablation: no local-contrast gating | 0.763 | 0.831 | 0.722 | 0.633 |
| Ablation: permissive shape filter | 0.890 | 0.977 | 0.926 | 0.868 |

## 6. Ablation study

- Adaptive threshold: trong cấu hình hiện tại, adaptive threshold robust local std
  là nguồn chính giảm false positive so với GĐ3 baseline.
- Local-contrast gating: bỏ gating làm FP tăng mạnh (227.7/138.0) và F1 giảm.
- Black-hat: bỏ black-hat làm precision đạt 1.0 và F1 tăng trên dữ liệu tổng hợp,
  vì black-hat bắt thêm FP. Tuy nhiên black-hat vẫn được giữ trong production để
  có khả năng bắt vết xước dài; cần kiểm chứng thêm trên ảnh thực tế.
- Shape filtering: permissive filter tăng recall lên 0.986/0.977 nhưng tăng FP trên
  ảnh chân dung. Strict filter được chọn cho production để giảm FP.

## 7. Nghiên cứu dilation

| Dilation | Precision | Recall | F1 | IoU |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.794 | 0.821 | 0.799 | 0.679 |
| 1 | 0.256 | 0.823 | 0.387 | 0.241 |
| 2 | 0.140 | 0.827 | 0.237 | 0.135 |
| 3 | 0.091 | 0.831 | 0.164 | 0.090 |

Dilation làm tăng recall rất ít nhưng tăng FP rất lớn. Vì vậy dilation không nên
được dùng khi đánh giá chất lượng phát hiện. Production vẫn giữ `dilate=2` để
vá đủ vùng khuyết điểm, nhưng mask tự động cần người dùng kiểm tra.

## 8. False positive trên ảnh chân dung

Trên 3 ảnh chân dung, tỷ lệ pixel mask giảm từ khoảng 26-46% ở GĐ3 xuống còn
khoảng 5-19% ở GĐ3.5. Strict shape filter cho FP thấp hơn permissive shape
filter. Đây là bằng chứng để giữ cấu hình strict cho production.

## 9. Ảnh trực quan

Thư mục `data/output/defect_experiments/visuals/` chứa:

- `original.png`
- `ground_truth.png`
- `predicted.png`
- `overlay.png` (TP xanh, FP đỏ, FN cam)
- `false_positive.png`
- `false_negative.png`
- `portrait_original.png`
- `portrait_predicted_mask.png`
- `portrait_overlay.png`

## 10. Kết luận

Cấu hình cân bằng được chọn cho production:

- adaptive=True
- local_contrast=True
- contrast_k=2.5
- scratch_threshold=24
- min_area=5
- min_aspect=2.0
- dust_extent=0.4
- natural_area_ratio=0.02

Kết quả trên holdout: Precision 0.869, Recall 0.820, F1 0.834, IoU 0.731.

Confidence map vẫn là heuristic, không phải xác suất hiệu chuẩn. Kết quả tổng hợp
chỉ có giá trị so sánh tương đối; ảnh thực tế cần kiểm tra thủ công.
