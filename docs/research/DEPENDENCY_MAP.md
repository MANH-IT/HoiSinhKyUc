# Bản đồ phụ thuộc — Dự án Hồi Sinh Ký Ức

Mục đích: phân loại từng phần của hệ thống theo ba nhóm **(A) pretrained/ngoài**, **(B) thuật toán tự cài/classical**, **(C) hạ tầng không liên quan trọng số**. Đây là cơ sở để tách nhánh research "from scratch" mà không làm hỏng pipeline hiện tại.

## 1. Phụ thuộc thư viện

| Thư viện | Khai báo | Dùng ở đâu | Trạng thái trong môi trường audit | Có trọng số ngoài? |
| --- | --- | --- | --- | --- |
| NumPy | `requirements.txt:1` | gần như mọi module | Có (2.5.4) | Không |
| OpenCV Python | `requirements.txt:2` | I/O, DIP một phần, inpaint, quality, metrics, benchmark | Có (5.0.0) | Không cho phần lọc; **có** cho `cv2.quality` (BRISQUE/NIQE) |
| SciPy | `requirements.txt:3` | **Không import ở đâu** | Có | Không |
| Pillow | `requirements.txt:4` | `src/export.py` DPI/ICC; `research/datasets/` I/O, JPEG degradation, comparison sheet | Có (13.0.0) | Không |
| Streamlit | `requirements.txt:5` | `app/streamlit_app.py`, `components/mask_editor/` | Không cài | Không |
| pytest | không khai báo | chạy test | Có (9.1.1) | Không |
| torch / torchvision | `requirements-ai.txt:1-2` | CodeFormer, Real-ESRGAN, GFPGAN runtime | **Không cài** | Không, nhưng là runtime của model |
| gfpgan / basicsr / facexlib / realesrgan | `requirements-ai.txt:3-6` | `src/ai_models.py:15-192` | **Không cài** (thư mục `gfpgan/` local chỉ chứa weight) | Có |
| deoldify | không khai báo, cài riêng | `src/ai_models.py:278-305` | **Không cài** | Có (tự quản lý weight) |
| CodeFormer package | không khai báo, clone upstream | `src/ai_models.py:52-150`, `docs/FINETUNE_FACE.md` | **Không cài** | Có |
| `requests`, `pyarrow` | không khai báo | `scripts/download_public_dataset.py:28-30` | Chưa kiểm tra | Không |

## 2. Trọng số pretrained đăng ký trong repo

| Key | File | Kích thước trên đĩa | Nguồn | Cấu hình | Adapter | Track bởi Git? |
| --- | --- | ---: | --- | --- | --- | --- |
| GFPGAN | `models/GFPGANv1.4.pth` | 348,632,874 B | `scripts/download_models.py:11-15` | `config/settings.py:9` → `src/pipeline.py:77` | `src/ai_models.py:15-49` | Không (`.gitignore:25-26`) |
| Real-ESRGAN | `models/RealESRGAN_x4plus.pth` | 67,040,989 B | `scripts/download_models.py:16-20` | `config/settings.py:10` → `src/pipeline.py:79` | `src/ai_models.py:153-192` | Không |
| CodeFormer | `models/codeformer.pth` | **không có trên đĩa** | `scripts/download_models.py:21-25` | `config/settings.py:11` → `src/pipeline.py:78` | `src/ai_models.py:52-150` | Không |
| Caffe prototxt | `models/colorization/colorization_deploy_v2.prototxt` | 9,945 B | `scripts/download_models.py:28-33` | `config/settings.py:14` → `src/pipeline.py:80` | `src/ai_models.py:195-212` | Không |
| Caffe caffemodel | `models/colorization/colorization_release_v2.caffemodel` | 128,946,764 B | `scripts/download_models.py:34-38` | `config/settings.py:15` → `src/pipeline.py:81` | `src/ai_models.py:215-275` | Không |
| Caffe pts | `models/colorization/pts_in_hull.npy` | 5,088 B | `scripts/download_models.py:39-43` | `config/settings.py:16` → `src/pipeline.py:82` | `src/ai_models.py:195-212` | Không |
| facexlib detect/parse | `gfpgan/weights/detection_Resnet50_Final.pth`, `parsing_parsenet.pth` | ~109 MB + ~85 MB | Tự tải ở lần chạy GFPGAN đầu tiên (`README.md:640-642`) | Không có trong `settings.py` | Bên trong GFPGAN/facexlib | Không (`.gitignore:28`) |
| DeOldify | do package self-managed | không rõ | `README.md:674-675` | Không có path config | `src/ai_models.py:278-305` | Không |

Tổng dung lượng weight hiện có trên đĩa: khoảng **645 MB** (chưa tính facexlib trong `gfpgan/weights/` và CodeFormer khi tải). Đây là lý do nhánh research không nên tải thêm model lớn khi chưa có kế hoạch.

## 3. Điểm trọng số đi vào pipeline

```
config/settings.py:7-16          (đường dẫn model)
        ↓
src/pipeline.py:36-82            (PipelineConfig gồm 6 field model path)
        ↓  restore_array()
src/pipeline.py:214-225  ──face_restore──→ src/ai_models.py:15-150   (GFPGAN / CodeFormer)
src/pipeline.py:231-247  ──colorize─────→ src/ai_models.py:195-305   (Caffe / DeOldify)
src/pipeline.py:259-265  ──use_ai_upscale→ src/ai_models.py:153-192   (Real-ESRGAN)
        ↓
src/pipeline.py:288-337          (ghi file + sidecar metadata)
```

Điểm gọi CLI/UI tới các nhánh này:
- `scripts/cli_common.py:79-103,189-192,234-239` — flag `--face-restore`, `--colorize`, `--use-ai-upscale`, override path model.
- `app/streamlit_app.py:173-196,265-269` — AI bật mặc định trong UI.
- `src/batch.py:93` — gọi chung `restore_array()` nên kế thừa toàn bộ dependency AI nếu config bật.

## 4. Module/classical **không** dùng trọng số pretrained

| Module | Mức tự cài | Ghi chú |
| --- | --- | --- |
| `src/dip.py:108-501` | Cao | Convolution/median/histogram/CLAHE/Sobel/morphology bằng NumPy; trừ `cv2.cvtColor` tại `:79-85,275-277,359-361` |
| `src/preprocessing.py` | Trung bình | Median + CLAHE có backend `manual`; bilateral/NLM/gamma/unsharp/Lanczos vẫn OpenCV (`:16-35,67-126`) |
| `src/inpainting.py` | Thấp | Heuristic ngưỡng + morphology + `cv2.inpaint`; không học, không weight |
| `src/postprocess.py` | Thấp | Percentile stretch, chroma smoothing, unsharp |
| `src/quality.py` | Trung bình | Thống kê Laplacian/MAD trực tiếp |
| `src/metrics.py:45-118` | Cao | MSE/MAE/PSNR/SSIM/entropy thuần NumPy |
| `src/metrics.py:121-157` | Ngoài | BRISQUE/NIQE cần model đi kèm OpenCV-contrib; môi trường hiện tại `cv2.quality = False` |
| `src/benchmark.py` | Cao | Suy giảm synthetic + registry + tổng hợp; không AI |
| `src/color_rules.py` | Thấp | HSV rule-based; 10 preset hardcoded (`src/color_rules.py:152-215`) |
| `src/export.py`, `src/batch.py`, `src/metadata.py`, `src/preview.py`, `src/io_utils.py` | Hạ tầng | Không thuật toán AI |
| `research/dip/` | Cao | Phase 1; pure NumPy RGB/BGR/HSV, bilateral, gamma, unsharp, noise estimation; source không import `cv2`/`torch` |
| `research/datasets/` | Cao | Phase 2; seed degradation, manifest, split, validation, analysis; NumPy + Pillow cho I/O/JPEG, không model/network |
| `research/models/hkr_net/` | Cao | Phase 3; HKR-Net residual U-Net + spatial attention, pure NumPy autograd, random init; không torch/pretrained/checkpoint ngoài |
| `research/training/` | Cao | Phase 4; config/loss/SGD-Adam/data loader/patch sampler/trainer/checkpoint, NumPy + Pillow I/O; checkpoint do dự án tự train, không torch/network |

## 5. Scripts theo nhóm dependency

| Nhóm | Script | Dependency |
| --- | --- | --- |
| Inference/CLI | `run_pipeline.py`, `batch_pipeline.py`, `cli_common.py` | Gián tiếp qua `PipelineConfig` |
| Đánh giá classical | `benchmark.py`, `compare_quality.py`, `defect_detection_benchmark.py` | NumPy/OpenCV; không model |
| Tạo dữ liệu tổng hợp | `generate_defect_dataset.py`, `prepare_face_dataset.py` | OpenCV (Haar cascade trong `prepare_face_dataset.py:21-60` là detector pretrained đi kèm OpenCV) |
| Tải dữ liệu công khai | `download_public_dataset.py` | Mạng + `requests`/`pyarrow`; có `HF_TOKEN`; license không enforce (`:28-30,164-171`) |
| Hỗ trợ fine-tune ngoài | `make_finetune_config.py`, `patch_basicsr.py` | Không load model, nhưng phục vụ repo upstream (`docs/FINETUNE_FACE.md`) |
| Tải trọng số | `download_models.py` | `urllib`; URL GitHub tại `:10-44`; không checksum |
| Provenance | `audit_metadata.py` | Không model |
| Research DIP | `benchmark_phase1.py` | NumPy + OpenCV chỉ để đối chiếu trong test/benchmark; module research thuần NumPy |
| Research degradation | `phase2_prepare_storage.py`, `phase2_generate.py`, `phase2_inspect.py`, `benchmark_phase2.py` | NumPy + Pillow; không network/model; benchmark dùng ảnh synthetic trong temp |
| Research model | `benchmark_phase3.py` | NumPy thuần; CPU smoke/timing; nvidia-smi chỉ để ghi chú GPU, không dùng CUDA runtime |
| Research training | `phase4_tiny_overfit.py` | NumPy + Pillow gián tiếp qua data loader; synthetic 32×32, không dataset thật/network/GPU |

## 6. Điểm phát sinh mạng khác

1. `scripts/download_models.py:47-80` — tải 4 họ trọng số.
2. GFPGAN/facexlib — tải detect/parse model ở lần chạy đầu (`README.md:640-642`).
3. DeOldify — tự resolve weight (`README.md:674-675`).
4. `scripts/download_public_dataset.py:33-68` — Hugging Face parquet + token tùy chọn.
5. `components/mask_editor/frontend/index.html:37` — CDN Streamlit component JS (không có SRI, cần mạng khi mở UI).

## 7. Ranh giới cho nhánh research độc lập

### Cho phép
- `src/dip.py` (cô lập phần `cv2.cvtColor` nếu muốn "pure NumPy"), `src/metrics.py:45-118`, `src/benchmark.py`, `src/io_utils.py`, `src/export.py`, `src/batch.py`, `src/metadata.py`, `src/preview.py`.
- `research/dip/`, `research/datasets/`, `research/models/hkr_net/` và `research/training/` đã tạo ở Phase 1–4; opt-in, không import pipeline cũ, không pretrained asset.
- `src/pipeline.py:143-285` chỉ làm **reference pipeline để đối chiếu**, không import trực tiếp từ module research.
- NumPy/OpenCV/SciPy/Pillow như công cụ toán học nền tảng, với điều kiện ghi rõ phần nào là tự cài, phần nào là thư viện.

### Cấm trong nhánh research độc lập
- Import/call `src/ai_models.py`, `gfpgan`, `codeformer`, `realesrgan`, `deoldify`, `basicsr`, `torch` pretrained zoo.
- Dùng bất kỳ file trong `models/`, `gfpgan/weights/` hoặc checkpoint tải từ mạng.
- Dùng `cv2.quality` BRISQUE/NIQE như metric bắt buộc; nếu dùng phải ghi rõ dependency và tách khỏi metric tự cài.
- Dùng Haar cascade của OpenCV và gọi hệ thống "pretrained-free"; nếu cần face detector, tách riêng thành dependency có ghi chú (`docs/research/AUDIT.md:9.4`).
- Gán màu quân phục/preset lịch sử khi chưa có tư liệu; chỉ coi là giả thuyết trực quan.

### Cấu trúc research (Phase 0 đề xuất; Phase 1–4 đã tạo)
```
research/
  dip/             # đã tạo Phase 1: pure NumPy classical DIP
  datasets/        # đã tạo Phase 2: degradation + manifest + split
  models/hkr_net/  # đã tạo Phase 3: HKR-Net pure NumPy, random init
  training/        # đã tạo Phase 4: loss, optimizer, loader, trainer, checkpoint
  evaluation/      # chưa tạo: metrics tự cài + benchmark layer
  pipelines/       # chưa tạo: research-only pipeline
tests/
  test_research_*.py  # unit/integration/smoke theo convention root tests/
docs/research/     # tài liệu hiện tại + ARCHITECTURE/METHODOLOGY/...
```

Mọi module research phải có config xác định seed; device (`cpu`/`cuda`) chỉ khai báo khi backend hỗ trợ, và checkpoint phải **do chính dự án huấn luyện**. Không có fallback âm thầm sang model pretrained.
