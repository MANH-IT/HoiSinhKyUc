# Baseline thực nghiệm — Phase 0

Mục đích: ghi lại **điểm xuất phát có bằng chứng** để các phase sau so sánh. Không tạo kết quả mới, không chạy lại benchmark nặng, không chạy AI model. Mọi số liệu dưới đây đều kèm nguồn và nhãn trạng thái.

## 1. Môi trường đo được (đã chạy trong Phase 0)

| Hạng mục | Giá trị | Lệnh / nguồn |
| --- | --- | --- |
| Hệ điều hành | Linux (WSL), workspace `/mnt/d/Baitapopencv/DuAn_HoiSinhKyUc` | env |
| Python | 3.14.6 | `python3 --version` |
| NumPy | 2.5.4 | `python3 -c "import numpy; print(numpy.__version__)"` |
| OpenCV | 5.0.0 | `python3 -c "import cv2; print(cv2.__version__)"` |
| Pillow | có | import check |
| SciPy | có | import check |
| pytest | 9.1.1 | `python3 -m pytest --version` |
| `cv2.quality` | `False` | `python3 -c "import cv2; print(hasattr(cv2,'quality'))"` |
| torch / torchvision / basicsr / realesrgan / deoldify | không cài | import check |
| Streamlit | không cài | import check |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, driver 610.62 | `nvidia-smi --query-gpu=...` |
| CUDA runtime cho PyTorch | **không có** | torch không cài → GPU chưa dùng được cho model |

## 2. Baseline sức khỏe code (đã chạy trong Phase 0)

```bash
python3 -m pytest -q
```

Kết quả:

```
........................................................................ [ 45%]
........................................................................ [ 91%]
.............                                                            [100%]
157 passed in 8.45s
```

- Khớp `README.md:67,708` và 157 hàm `test_*` đếm tĩnh trong 16 file `tests/test_*.py`.
- Khác snapshot cũ: `docs/PROJECT_AUDIT.md:70-71` ghi 118 → 137 test. Snapshot đó dated 2026-11-14; Phase 0 dùng số hiện tại.
- Đây là baseline **chức năng**, không phải baseline chất lượng ảnh hay AI.

## 3. Baseline pipeline hiện tại (từ mã nguồn)

| Thuộc tính | Giá trị mặc định | Nguồn |
| --- | --- | --- |
| Denoise | `median`, strength 3 | `ma_nguon/quy_trinh.py:38-39`, `cau_hinh/thiet_lap.py:18-19` |
| DIP backend | `opencv` (có thể chọn `manual`) | `ma_nguon/quy_trinh.py:40`, `kich_ban/chung_cli.py:28-33` |
| CLAHE / gamma | 2.0 / 1.08 | `ma_nguon/quy_trinh.py:42-43`, `cau_hinh/thiet_lap.py:20-21` |
| Sharpen | 0.2, radius 1.5, threshold 4.0 | `ma_nguon/quy_trinh.py:62-64`, `cau_hinh/thiet_lap.py:22-24` |
| Upscale | 1 (CLI); UI mặc định 2 | `ma_nguon/quy_trinh.py:61`, `giao_dien/ung_dung.py:88-92` |
| Face restore | `False` (CLI), **`True` (UI)** | `ma_nguon/quy_trinh.py:67`, `giao_dien/ung_dung.py:173-177` |
| Colorize | `False` (CLI), **`True` (UI, engine `caffe`)** | `ma_nguon/quy_trinh.py:70-71`, `giao_dien/ung_dung.py:196-206` |
| AI upscale | `False` (CLI), mặc định theo `upscale > 1` trong UI | `ma_nguon/quy_trinh.py:76`, `giao_dien/ung_dung.py:265-269` |
| Auto defect | `False`; `dark=35`, `light=235`, `dilate=2`, `min_area=5`, `sensitivity=1.0`, `scratch=12` (config) / CLI `24` | `ma_nguon/quy_trinh.py:47-60`, `kich_ban/chung_cli.py:150-188` |
| Conditional | `False`; ngưỡng brightness 95, contrast 35, sharpness 120, noise 6, defect_ratio 0.015 | `ma_nguon/quy_trinh.py:41,85-140` |
| Export | PNG/TIFF/JPEG, batch luôn 300 DPI | `ma_nguon/xuat.py:39-70`, `ma_nguon/lo.py:94` |

Thứ tự stage: preprocess → inpaint → face AI → color AI → color rules → upscale → finish (`ma_nguon/quy_trinh.py:156-285`).

## 4. Baseline benchmark DIP (artifact có sẵn, **không chạy lại**)

Nguồn: `data/output/benchmark/report.md:1-14`, khớp chính xác bảng trong `README.md:274-296`. Cấu hình suy giảm theo `README.md:260-262` và `kich_ban/danh_gia.py:50-80`: blur Gaussian `σ=1.2`, nhiễu Gaussian `σ=12`, contrast `0.7`, brightness `-10`, seed mặc định `0`, repeat `3`, cạnh dài tối đa 512, 4 ảnh trong `data/input`.

| Method | PSNR (dB) | SSIM | Entropy | Sharpness | Noise | Colorfulness | BRISQUE | NIQE | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| identity | 20.28 | 0.5754 | 7.150 | 1296.0 | 7.41 | 23.46 | - | - | 0.2 |
| median_opencv | 21.22 | 0.7656 | 7.041 | 81.3 | 1.85 | 10.60 | - | - | 0.5 |
| median_manual | 21.22 | 0.7656 | 7.041 | 81.3 | 1.85 | 10.60 | - | - | 103.3 |
| gaussian_opencv | 21.29 | 0.7883 | 7.020 | 14.9 | 1.48 | 7.84 | - | - | 0.4 |
| gaussian_manual | 21.29 | 0.7884 | 7.020 | 14.6 | 1.48 | 7.81 | - | - | 97.9 |
| clahe_opencv | 17.93 | 0.3518 | 7.593 | 6674.4 | 15.57 | 23.64 | - | - | 3.8 |
| clahe_manual | 17.74 | 0.3468 | 7.595 | 6913.0 | 15.94 | 23.61 | - | - | 23.0 |
| histeq_opencv | 17.52 | 0.3971 | 7.928 | 5124.9 | 12.23 | 23.40 | - | - | 1.4 |
| histeq_manual | 17.52 | 0.3971 | 7.928 | 5124.9 | 12.23 | 23.40 | - | - | 4.0 |
| unsharp | 18.61 | 0.3979 | 7.297 | 4151.9 | 12.97 | 40.14 | - | - | 1.2 |
| preprocess_opencv | 20.52 | 0.6597 | 7.514 | 419.8 | 4.45 | 10.74 | - | - | 4.6 |
| preprocess_manual | 20.27 | 0.6543 | 7.510 | 432.0 | 4.45 | 10.72 | - | - | 137.9 |

Giải thích có sẵn (`README.md:291-296`): median/Gaussian tăng PSNR/SSIM; CLAHE/histeq tăng entropy/độ nét nhưng giảm PSNR/SSIM do đổi phân bố sáng; bản manual gần trùng OpenCV nhưng chậm hơn (vòng lặp NumPy so với C++).

Hạn chế của baseline này:
- Ground truth là ảnh **suy giảm tổng hợp**, không phải hư hại lưu trữ thật (`ma_nguon/danh_gia.py:60-78`).
- BRISQUE/NIQE là `-` vì môi trường gốc thiếu OpenCV-contrib; Phase 0 xác nhận `cv2.quality = False`.
- `data/output/` bị gitignore (`.gitignore:19`) → báo cáo không có trong Git; cần lưu artifact có track ở phase sau.
- `kich_ban/danh_gia.py:103-132` không ghi seed/repeat/thông số suy giảm vào artifact.

## 5. Baseline phát hiện khuyết điểm (artifact có sẵn, **không chạy lại**)

Dataset: `data/synthetic_defects/manifest.json` — 10 ảnh 128×128, seed 42–51, defect dạng scratch/dust/vùng tối, ground truth là mask tổng hợp (`kich_ban/sinh_bo_du_lieu_khuyet_diem.py:12-51`). Holdout nằm ở `data/synthetic_defects_holdout/`.

Kết quả từ `docs/DEFECT_DETECTION_EXPERIMENTS.md:37-54,69-78` và `data/output/defect_experiments/summary.md`, `data/output/defect_experiments_holdout/summary.md`:

| Cấu hình | Tập | Precision | Recall | F1 | IoU |
| --- | --- | ---: | ---: | ---: | ---: |
| GĐ3 baseline | synthetic | 0.347 | 0.931 | 0.438 | 0.338 |
| GĐ3.5 balanced | synthetic | 0.794 | 0.821 | 0.799 | 0.679 |
| GĐ3.5 balanced | holdout | 0.869 | 0.820 | 0.834 | 0.731 |
| Ablation: no black-hat | holdout | 1.000 | 0.820 | 0.892 | 0.820 |
| Ablation: permissive shape | holdout | 0.890 | 0.977 | 0.926 | 0.868 |
| Dilation = 2 (production) | synthetic | 0.140 | 0.827 | 0.237 | 0.135 |

Hạn chế ghi rõ trong docs:
- Confidence map là heuristic, không phải xác suất (`docs/DEFECT_DETECTION.md:81-85`).
- Đánh giá dùng `dilate=0`, production giữ `dilate=2` (`docs/DEFECT_DETECTION_EXPERIMENTS.md:76-78`).
- Ảnh tổng hợp đơn giản không đại diện ảnh lưu trữ thật (`docs/DEFECT_DETECTION_EXPERIMENTS.md:15-17`).

## 6. Baseline dataset cho fine-tune (artifact có sẵn)

`data/face_dataset/meta.json:1-12`:

| Trường | Giá trị |
| --- | --- |
| input | `data\raw\public\pouya-haghi__celeba-hq-1k` |
| count_images | 200 |
| splits | train 180 / val 20 |
| pairs | 400 |
| size | 512 |
| variants | 2 |
| seed | 42 |

Cấu trúc: `train/gt`, `train/lq`, `val/gt`, `val/lq`, `manifest.csv`, `meta.json` (`kich_ban/chuan_bi_bo_du_lieu_mat.py:131-184`). LQ được tạo bằng blur/downscale/noise/JPEG/scratch (`:63-102`), detector Haar của OpenCV có fallback center crop (`:21-60`).

**Không được coi là dataset của nhánh research from-scratch** vì (1) nguồn là dataset công khai ngoài, chưa có kiểm chứng license trong code; (2) script phục vụ fine-tune GFPGAN/CodeFormer (`docs/FINETUNE_FACE.md:3-5`); (3) chưa có kiểm tra leakage giữa các biến thể của cùng một ảnh gốc trong manifest.

## 7. Baseline kết quả phục chế ghi trong README (**chưa xác minh**)

`README.md:81-88` nêu ví dụ 388×515 → 776×1030, colorfulness 5.61 → 29.02, brightness 119.51 → 134.40, Laplacian sharpness 63.54 → 1657.58; lệnh tạo ảnh tại `README.md:94-116` dùng GFPGAN → Caffe → Real-ESRGAN 2x.

Trạng thái:
- Ảnh input/output tồn tại trên đĩa (`data/input/phandinhgiot.jpg`, `data/output/readme_restored.png`) nhưng bị gitignore.
- Không có log chạy nào khớp đúng lệnh đó; Phase 0 **không chạy lại** vì môi trường thiếu torch.
- Không được dùng các con số này làm bằng chứng so sánh chất lượng cho đến khi tái lập được.

Tương tự, `README.md:66,598` nói GFPGAN/Real-ESRGAN/Caffe đã chạy CPU thành công; `docs/PROJECT_AUDIT.md:8,133` lại loại trừ "chạy model thật" khỏi audit cũ. Hai tuyên bố này cần experiment log riêng.

## 8. Baseline CPU/GPU cho phase sau

| Khả năng | Trạng thái |
| --- | --- |
| Pipeline classical + 157 test trên CPU | Đã chạy, ổn định |
| Benchmark DIP trên CPU | Có artifact cũ; có thể chạy lại rẻ (`kich_ban/danh_gia.py`) |
| Inference GFPGAN/CodeFormer/Real-ESRGAN/Caffe | Chưa chạy ở môi trường audit; thiếu torch, Caffe DNN có thể chạy nhưng chưa thử |
| Training từ đầu | Chưa có code; GPU RTX 3050 4 GB có sẵn nhưng cần cài torch/CUDA trước |
| BRISQUE/NIQE | Không dùng được (`cv2.quality = False`) |

## 9. Cách tái lập baseline này

```bash
cd /mnt/d/Baitapopencv/DuAn_HoiSinhKyUc
python3 --version
python3 -m pytest --version
python3 -m pytest -q
python3 -c "import cv2, numpy; print(cv2.__version__, numpy.__version__); print(hasattr(cv2, 'quality'))"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
```

Không chạy `tai_ve_cac_mo_hinh.py`, không tải dataset, không training trong Phase 0. Các lệnh benchmark/defect nếu cần chạy lại ở phase sau phải ghi seed, params, commit hash và artifact vào thư mục được track.
