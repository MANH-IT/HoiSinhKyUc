# Audit Phase 0 — Dự án Hồi Sinh Ký Ức

- Ngày audit: 2026-11-25.
- Phạm vi: toàn bộ repository tại `/mnt/d/Baitapopencv/DuAn_HoiSinhKyUc`.
- Mục tiêu: audit thực tế trước khi thiết kế nhánh nghiên cứu độc lập, không dùng trọng số pretrained.
- Ràng buộc Phase 0: **không sửa code hiện hữu**, không tải model/dataset, không huấn luyện, không chạy benchmark nặng. Chỉ tạo 4 tài liệu dưới `docs/research/`.

## 1. Phương pháp và lệnh đã chạy

| Hoạt động | Lệnh / cách làm | Kết quả |
| --- | --- | --- |
| Trạng thái Git | `git status --short` | Không có output: working tree sạch |
| Lịch sử | `git log --oneline -10`, `git branch --show-current` | `main`, HEAD `3ae6ea3 feat: add low-VRAM fine-tune config generator` |
| Môi trường | `python3 --version` | Python 3.14.6 |
| Phụ thuộc | `python3 -c "import importlib.util as u; ..."` | có `numpy`, `cv2`, `scipy`, `PIL`, `pytest`; không có `torch`, `torchvision`, `basicsr`, `realesrgan`, `deoldify`, `streamlit` |
| Test | `python3 -m pytest -q` | **157 passed in 8.45s** |
| GPU | `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader` | `NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, 610.62` |
| Chi tiết runtime | `python3 -c "import cv2, numpy, gfpgan; ..."` | `cv2 5.0.0`, `numpy 2.5.4`, `gfpgan.__file__ = None` (namespace local, không phải thư viện GFPGAN cài đặt) |
| Metric tùy chọn | `python3 -c "import cv2; print(hasattr(cv2,'quality'))"` | `False` → BRISQUE/NIQE không chạy trong môi trường này |

Ngoài ra đã đọc fully static: `README.md`, `requirements*.txt`, `config/`, `src/`, `scripts/`, `app/`, `components/`, `tests/`, các file `docs/*.md`, `.gitignore`, `run.bat`, `setup_ai.bat`. Không có file code nào bị thay đổi trong Phase 0.

## 2. Trạng thái repository và artifact

- Repository đang **sạch**, khác với snapshot cũ ghi trong `docs/PROJECT_AUDIT.md:23-29` (thời điểm đó có nhiều thay đổi chưa commit). Đây là điểm khác biệt giữa audit cũ và audit hiện tại.
- Các artifact lớn nằm trên đĩa nhưng **không được track**:
  - `models/GFPGANv1.4.pth` (348,632,874 bytes), `models/RealESRGAN_x4plus.pth` (67,040,989 bytes).
  - `models/colorization/colorization_release_v2.caffemodel` (128,946,764 bytes), `colorization_deploy_v2.prototxt`, `pts_in_hull.npy`.
  - `data/output/`, `data/synthetic_defects/`, `data/synthetic_defects_holdout/`, `data/face_dataset/`, `data/raw/`.
  - Loại trừ bởi `.gitignore:18-30`; chỉ `models/.gitkeep` và `data/output/.gitkeep` được track.
- Không có `pyproject.toml`, `ruff`, `mypy`, CI hay lockfile. `pytest` không nằm trong `requirements.txt:1-5`.
- `docs/PROJECT_AUDIT.md` là audit điểm thời gian 2026-11-14; số liệu 137 test tại `docs/PROJECT_AUDIT.md:70-71,143` đã cũ so với 157 test hiện tại.

## 3. Môi trường chạy thực tế

| Thành phần | Phiên bản / trạng thái | Hệ quả |
| --- | --- | --- |
| Python | 3.14.6 | Khác khuyến nghị 3.10/3.11 cho AI tại `README.md:141,590-591`; chỉ phù hợp pipeline CPU |
| NumPy | 2.5.4 | Ổn định cho `src/dip.py`, `src/metrics.py` |
| OpenCV | 5.0.0 | `cv2.quality` không có → BRISQUE/NIQE trả `None` (`src/metrics.py:121-157`) |
| SciPy | có, nhưng **không được import ở đâu trong repo** | `README.md:142` ghi SciPy là stack; `requirements.txt:3` khai báo nhưng mã không dùng |
| Pillow | có | Cần cho `src/export.py` |
| pytest | 9.1.1 | Chạy được toàn bộ 157 test |
| torch / torchvision / basicsr / realesrgan | không cài | Mọi nhánh AI tại `src/ai_models.py` không chạy được ở môi trường này |
| GFPGAN | `find_spec` đúng nhưng `__file__ = None` | Đây là thư mục local `gfpgan/weights/`, không phải package GFPGAN; không dùng được để inference |
| Streamlit | không cài | Không thể mở UI `app/streamlit_app.py` ở môi trường audit |
| GPU | RTX 3050 Laptop 4 GB, driver 610.62 | Có phần cứng, nhưng không có PyTorch/CUDA runtime → **chưa xác minh được GPU inference/training** |

Kết luận CPU/GPU: pipeline DIP và toàn bộ test chạy tốt trên CPU. GPU chỉ xác minh ở mức phần cứng (`nvidia-smi`); không chạy được model AI vì thiếu dependency.

## 4. Kiến trúc hiện tại

### 4.1 Luồng xử lý

`src/pipeline.py:36-82` định nghĩa `PipelineConfig`; `src/pipeline.py:143-285` là `restore_array()`; `src/pipeline.py:288-337` là `restore_image()`. Thứ tự thực tế:

1. Điều chỉnh có điều kiện (`--conditional`): `src/pipeline.py:85-140`, ngưỡng cứng tại `:110-124`; lỗi `detect_defects` bị nuốt thành `defect_ratio = 0.0` tại `:90-96`.
2. Tiền xử lý: `src/pipeline.py:156-163` → `src/preprocessing.py:12-149` (denoise, CLAHE, gamma, unsharp, Lanczos).
3. Vá lỗi: `src/pipeline.py:167-212` → `src/inpainting.py:70-93,204-412`.
4. Phục hồi khuôn mặt: `src/pipeline.py:214-225` → GFPGAN/CodeFormer.
5. Tô màu: `src/pipeline.py:231-247` → Caffe/DeOldify.
6. Quy tắc màu theo vùng: `src/pipeline.py:253-257` → `src/color_rules.py`.
7. Upscale: `src/pipeline.py:259-270` → Lanczos hoặc Real-ESRGAN.
8. Hậu kỳ: `src/pipeline.py:272-285` → `src/postprocess.py`.
9. Ghi ảnh, stage, metadata: `src/pipeline.py:288-337`.

### 4.2 Vai trò module

| Module | Vai trò chính | Trọng số pretrained? |
| --- | --- | --- |
| `src/io_utils.py` | Đọc/ghi ảnh Unicode-safe | Không |
| `src/dip.py` | Convolution, median, histogram/CLAHE, Sobel, morphology tự cài | Không, nhưng dùng `cv2.cvtColor` ở `:79-85,275-277,359-361` |
| `src/preprocessing.py` | Denoise/CLAHE/gamma/unsharp/upscale | Không; backend `manual` chỉ áp dụng cho median + CLAHE |
| `src/inpainting.py` | Mask, phát hiện khuyết điểm heuristic, `cv2.inpaint` | Không |
| `src/postprocess.py` | Chroma smoothing, percentile stretch, unsharp | Không |
| `src/quality.py` | Độ sáng/tương phản/độ nét/nhiễu/màu | Không |
| `src/metrics.py` | MSE/MAE/PSNR/SSIM/entropy; BRISQUE/NIQE tùy chọn | Có điều kiện: OpenCV-contrib quality models (`src/metrics.py:121-157`) |
| `src/benchmark.py` | Suy giảm tổng hợp + registry phương pháp + bảng so sánh | Không |
| `src/color_rules.py` | HSV recoloring + 10 preset quân chủng | Không |
| `src/export.py` | PNG/TIFF/JPEG + DPI/ICC | Không |
| `src/batch.py`, `src/metadata.py`, `src/preview.py` | Hàng loạt, provenance, HTML so sánh | Không |
| `src/ai_models.py` | Adapter GFPGAN, CodeFormer, Real-ESRGAN, Caffe, DeOldify | **Có** |
| `scripts/*.py`, `app/streamlit_app.py`, `components/mask_editor/` | CLI, UI, dataset/download/fine-tune support | Gián tiếp qua `src/pipeline.py` |

## 5. Nơi phụ thuộc pretrained xuất hiện

- Đường dẫn cố định: `config/settings.py:7-16`.
- Bind vào config: `src/pipeline.py:77-82`.
- Điểm gọi inference: `src/pipeline.py:214-225` (face), `:231-247` (color), `:259-265` (upscale).
- Adapter cụ thể:
  - GFPGAN: `src/ai_models.py:15-49`, `GFPGANer(...).enhance(...)`.
  - CodeFormer: `src/ai_models.py:52-150`, `torch.load(..., strict=False)` tại `:108-114`.
  - Real-ESRGAN: `src/ai_models.py:153-192`, `RRDBNet` + `RealESRGANer`.
  - Caffe colorization: `src/ai_models.py:195-212,215-275`, `cv2.dnn.readNetFromCaffe` + `forward()`.
  - DeOldify: `src/ai_models.py:278-305`, `get_image_colorizer()`; trọng số do package tự quản.
- Tải xuống rõ ràng: `scripts/download_models.py:10-44` (GitHub URLs), `:47-80` (urllib, không checksum/atomic rename).
- Tải ngầm: facexlib detection/parsing (`README.md:640-642`) và DeOldify (`README.md:674-675`).
- Fine-tune hiện tại **không phải train trong repo**: `docs/FINETUNE_FACE.md:3-5` nói rõ project chỉ chuẩn bị dữ liệu/config, training nằm ở repo upstream với trọng số ngoài.

Chi tiết hơn xem `docs/research/DEPENDENCY_MAP.md`.

## 6. Mức độ "tự cài" của DIP

Có thật (NumPy) trong `src/dip.py`:
- Tích chập/tương quan `_filter_float` `:108-137`, kernel `:160-176`, median `:204-222`, histogram/CDF `:225-277`, CLAHE tile LUT + nội suy `:280-361`, Sobel `:364-400`, morphology `:403-501`.

Không phải tự cài hoàn toàn:
- Chuyển màu BGR↔GRAY/LAB dùng `cv2.cvtColor` (`src/dip.py:9,79-85,275-277,359-361`).
- `README.md:226-227` khẳng định "NumPy thuần, không gọi API xử lý ảnh của OpenCV" — **không đúng hoàn toàn**; `README.md:246-247` đã tự sửa một phần cho bilateral/NLM.
- `--dip-backend manual` chỉ đổi median và CLAHE (`src/preprocessing.py:16-19,40-50`); bilateral/NLM bỏ qua backend (`src/preprocessing.py:21-35`), gamma dùng `cv2.LUT` (`:67-78`).
- `src/inpainting.py` dùng hoàn toàn OpenCV morphology/threshold/`cv2.inpaint`; phát hiện khuyết điểm là heuristic ngưỡng + black-hat, không phải mô hình học được.

## 7. Kiểm thử

- Lệnh `python3 -m pytest -q` → **157 passed in 8.45s**. Con số này khớp `README.md:67,708` và đếm tĩnh 157 hàm `test_*` trong 16 file.
- Không có mock/monkeypatch nào: các test chạy NumPy thật, file tạm thật, đối chiếu OpenCV thật.
- Tuy nhiên:
  - `tests/test_ai_models.py:25-47` chỉ test 4 đường dẫn model **không tồn tại**; không test load thật, inference, dependency bị thiếu hay success path.
  - Không có test cho `scripts/` (dataset, downloader, benchmark script, fine-tune config), không có test training/model/checkpoint/seed reproducibility.
  - `tests/test_pipeline.py:54` dùng `PipelineConfig` mà không có skip guard như các class khác → `NameError` nếu thiếu cv2.
  - Nhiều test chỉ kiểm tra shape/key, ví dụ `tests/test_color_rules.py:110-119,133-135,141-147,185-192`, `tests/test_preprocessing.py:33-37,39-43`, `tests/test_postprocess.py:30-38,94-102`.
  - `tests/test_inpainting.py:61-71` tạo mask `tiny` nhưng không dùng; không kiểm chứng `min_area`.
  - `tests/test_metrics.py:84-89` chấp nhận `None` hoặc bất kỳ float nào cho BRISQUE/NIQE.
  - `docs/PROJECT_AUDIT.md:133` nói "test AI dùng mock" là không chính xác; thực tế chỉ dùng sentinel path.
- Đây là baseline sức khỏe code, **không phải bằng chứng chất lượng phục chế**.

## 8. Điểm mạnh tái dùng được cho nhánh nghiên cứu

1. `src/dip.py` — lõi toán học đã đối chiếu OpenCV (`tests/test_dip.py`, `tests/test_dip_opencv.py`).
2. `src/metrics.py:45-118` — PSNR/SSIM/entropy thuần NumPy, dùng được làm evaluation cơ bản.
3. `src/benchmark.py:60-78,95-160` + `scripts/benchmark.py` — khung suy giảm có kiểm soát và registry phương pháp.
4. `src/inpainting.py:144-201,204-412` — đặc trưng thành phần và heuristic phát hiện vết hỏng, dùng làm reference specification.
5. `src/io_utils.py`, `src/export.py`, `src/batch.py`, `src/metadata.py`, `src/preview.py` — hạ tầng I/O, provenance, so sánh trực quan.
6. `src/pipeline.py:143-285` — giữ nguyên để làm nhánh đối chiếu "original pipeline".

## 9. Điểm yếu, rủi ro và tuyên bố chưa có bằng chứng

### 9.1 Kỹ thuật

- `src/ai_models.py:8` đặt biến môi trường toàn cục `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` lúc import → ảnh hưởng toàn process, rủi ro với checkpoint không tin cậy.
- `src/ai_models.py:112` load `strict=False`; `:147-150` chuyển mọi exception thành `ModelUnavailable` → không phân biệt lỗi code, shape, OOM, thiếu dependency.
- Engine tạo lại mỗi lần gọi (`:33-39`, `:174-190`) → tải lại trọng số cho từng ảnh trong batch.
- Nhiều `except Exception` nuốt lỗi: `src/pipeline.py:90-96`, `src/batch.py:114-120`, `src/metrics.py:133-138,145-150`.
- `src/pipeline.py:215-225` fallback im lặng sang GFPGAN nếu engine name sai; `:243-247` lại raise cho colorize engine — không nhất quán.
- `src/pipeline.py:313-321` tự gán 300 DPI khi chỉ truyền ICC; `src/batch.py:94` luôn export 300 DPI.
- `src/color_rules.py:17-20` mask `None` → toàn ảnh 255; preset không có mask có thể recolor toàn ảnh.
- `src/download_models.py:47-80` không checksum/krename nguyên tử; file tải dở vẫn qua `exists()`.
- UI: AI bật mặc định (`app/streamlit_app.py:173-177,196,265-269`) trong khi `requirements.txt` không có AI packages; mask editor dùng CDN (`components/mask_editor/frontend/index.html:37`); brush_size từ Python không được JS đọc (`components/mask_editor/__init__.py:12-18` so với HTML `:48-49`); overlay dùng `base_mask` trong khi inpainting dùng `final_mask` (`app/streamlit_app.py:382-396,402-406`).

### 9.2 Reproducibility / provenance

- `src/metadata.py:35-64` **không ghi** `auto_inpaint_*`, model paths, DPI/ICC, `condition_info`, degradation seed, thông tin conditional sau điều chỉnh → sidecar chưa đủ để tái lập một lần chạy.
- `scripts/benchmark.py:103-132` không lưu seed/repeat/tham số suy giảm/danh sách ảnh cạnh `metrics.csv`/`report.md`.
- `data/output/benchmark/report.md` khớp bảng README `:274-296`, nhưng nằm trong thư mục bị gitignore.
- `data/face_dataset/meta.json` ghi nguồn `data\raw\public\pouya-haghi__celeba-hq-1k`, 200 ảnh, 180/20, 400 pairs, seed 42 — nhưng `docs/FINETUNE_FACE.md:3-5` nhấn mạnh repo không chứa training code; không có kiểm chứng license/consent trong code.
- `scripts/download_public_dataset.py:28-30,164-171` có token và cảnh báo license nhưng không enforce.

### 9.3 Tuyên bố chưa có bằng chứng

| Tuyên bố | Nguồn | Đánh giá Phase 0 |
| --- | --- | --- |
| "157/157 test pass" | `README.md:67,708` | Đã xác minh bằng lệnh chạy thực tế |
| "NumPy thuần, không gọi OpenCV" | `README.md:226-227` | Sai một phần, xem §6 |
| "GFPGAN/Real-ESRGAN/Caffe đã chạy thử thành công trên CPU" | `README.md:66,598` | Có file weight trên đĩa, **không có log**; môi trường audit không có torch; không xác minh |
| Bảng benchmark 12 phương pháp | `README.md:274-296` | Khớp artifact `data/output/benchmark/report.md`, nhưng artifact không track; **không chạy lại** trong Phase 0 |
| "Tự động tải model" | `README.md:736` | `src/` không tải; chỉ `scripts/download_models.py` và download ngầm của thư viện bên thứ ba |
| "Cân bằng trắng" | `README.md:737` | Thực chất là percentile stretch từng kênh (`src/postprocess.py:51-80`) |
| SSIM "Wang et al. 2004" | `src/metrics.py:3-5,79-95` | Công thức tương tự nhưng global-mean/padding reflect, không phải phép lấy cửa sổ 11×11 kinh điển; số sẽ không khớp `skimage` |
| 10 preset màu quân chủng | `src/color_rules.py:152-215` | Hardcoded HSV, không có tư liệu/đo lịch sử trong repo |
| RTX 3050 + torch cu130 | `docs/FINETUNE_FACE.md:7-12` | GPU có thật, nhưng torch không cài ở môi trường hiện tại; không kiểm chứng train |

### 9.4 Đạo đức / quyền riêng tư

- `README.md:126-135` và `app/streamlit_app.py:566-569` chỉ là cảnh báo procedural; không có code kiểm tra đồng ý gia đình, không khóa việc thêm huy hiệu/quân hàm, không lưu bằng chứng nguồn lịch sử cho màu quân phục.
- Đây là rủi ro lớn nhất của dự án; nhánh research phải giữ nguyên nguyên tắc "AI tạo nháp, con người kiểm duyệt" và không được gán chi tiết suy đoán thành dữ liệu lịch sử.

## 10. Kết luận Phase 0

- Đã audit repository thực tế bằng đọc mã + chạy test + kiểm tra môi trường/GPU.
- Không sửa code hiện hữu. Deliverable chỉ là 4 file mới trong `docs/research/`.
- Pipeline hiện tại chạy ổn ở mức CPU/classical; phần AI là adapter mỏng phụ thuộc trọng số ngoài, chưa được kiểm chứng trong môi trường này.
- Nền tảng tốt nhất để xây nhánh độc lập: `src/dip.py`, `src/metrics.py`, `src/benchmark.py`, hạ tầng I/O/metadata, và giữ nguyên `src/pipeline.py` làm đối chiếu.
- Quyết định thiết kế: tách nhánh research vào namespace riêng, **không import** `src/ai_models.py`, không tải pretrained weight, không dùng `cv2.quality` làm metric bắt buộc, và không đụng pipeline/CLI/UI hiện tại cho đến khi có bằng chứng thực nghiệm.
- Đề xuất phase tiếp theo: **Phase 1 — Classical DIP research modules**, bắt đầu từ phần còn dùng OpenCV trong `src/dip.py` (chuyển màu) và các phần `manual` chưa phủ (bilateral, gamma/unsharp), kèm unit test đối chiếu.

Xem thêm: `docs/research/DEPENDENCY_MAP.md`, `docs/research/BASELINE.md`, `docs/research/ROADMAP.md`.
