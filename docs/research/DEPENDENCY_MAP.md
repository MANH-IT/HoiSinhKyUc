# Bản đồ phụ thuộc — Dự án Hồi Sinh Ký Ức

Mục đích: phân loại từng phần của hệ thống theo ba nhóm **(A) pretrained/ngoài**, **(B) thuật toán tự cài/classical**, **(C) hạ tầng không liên quan trọng số**. Đây là cơ sở để tách nhánh research "from scratch" mà không làm hỏng pipeline hiện tại.

## 1. Phụ thuộc thư viện

| Thư viện | Khai báo | Dùng ở đâu | Trạng thái trong môi trường audit | Có trọng số ngoài? |
| --- | --- | --- | --- | --- |
| NumPy | `requirements.txt:1` | gần như mọi module | Có (2.5.4) | Không |
| OpenCV Python | `requirements.txt:2` | I/O, DIP một phần, inpaint, quality, metrics, benchmark | Có (5.0.0) | Không cho phần lọc; **có** cho `cv2.quality` (BRISQUE/NIQE) |
| SciPy | `requirements.txt:3` | **Không import ở đâu** | Có | Không |
| Pillow | `requirements.txt:4` | `ma_nguon/xuat.py` DPI/ICC; `nghien_cuu/bo_du_lieu/` I/O, JPEG degradation, comparison sheet | Có (13.0.0) | Không |
| Streamlit | `requirements.txt:5` | `giao_dien/ung_dung.py`, `thanh_phan/trinh_sua_mat_na/` | Không cài | Không |
| pytest | không khai báo | chạy test | Có (9.1.1) | Không |
| torch / torchvision | `requirements-ai.txt:1-2` | CodeFormer, Real-ESRGAN, GFPGAN runtime | **Không cài** | Không, nhưng là runtime của model |
| gfpgan / basicsr / facexlib / realesrgan | `requirements-ai.txt:3-6` | `ma_nguon/cac_mo_hinh_ai.py:15-192` | **Không cài** (thư mục `gfpgan/` local chỉ chứa weight) | Có |
| deoldify | không khai báo, cài riêng | `ma_nguon/cac_mo_hinh_ai.py:278-305` | **Không cài** | Có (tự quản lý weight) |
| CodeFormer package | không khai báo, clone upstream | `ma_nguon/cac_mo_hinh_ai.py:52-150`, `docs/FINETUNE_FACE.md` | **Không cài** | Có |
| `requests`, `pyarrow` | không khai báo | `kich_ban/tai_ve_bo_du_lieu_cong_khai.py:28-30` | Chưa kiểm tra | Không |

## 2. Trọng số pretrained đăng ký trong repo

| Key | File | Kích thước trên đĩa | Nguồn | Cấu hình | Adapter | Track bởi Git? |
| --- | --- | ---: | --- | --- | --- | --- |
| GFPGAN | `models/GFPGANv1.4.pth` | 348,632,874 B | `kich_ban/tai_ve_cac_mo_hinh.py:11-15` | `cau_hinh/thiet_lap.py:9` → `ma_nguon/quy_trinh.py:77` | `ma_nguon/cac_mo_hinh_ai.py:15-49` | Không (`.gitignore:25-26`) |
| Real-ESRGAN | `models/RealESRGAN_x4plus.pth` | 67,040,989 B | `kich_ban/tai_ve_cac_mo_hinh.py:16-20` | `cau_hinh/thiet_lap.py:10` → `ma_nguon/quy_trinh.py:79` | `ma_nguon/cac_mo_hinh_ai.py:153-192` | Không |
| CodeFormer | `models/codeformer.pth` | **không có trên đĩa** | `kich_ban/tai_ve_cac_mo_hinh.py:21-25` | `cau_hinh/thiet_lap.py:11` → `ma_nguon/quy_trinh.py:78` | `ma_nguon/cac_mo_hinh_ai.py:52-150` | Không |
| Caffe prototxt | `models/colorization/colorization_deploy_v2.prototxt` | 9,945 B | `kich_ban/tai_ve_cac_mo_hinh.py:28-33` | `cau_hinh/thiet_lap.py:14` → `ma_nguon/quy_trinh.py:80` | `ma_nguon/cac_mo_hinh_ai.py:195-212` | Không |
| Caffe caffemodel | `models/colorization/colorization_release_v2.caffemodel` | 128,946,764 B | `kich_ban/tai_ve_cac_mo_hinh.py:34-38` | `cau_hinh/thiet_lap.py:15` → `ma_nguon/quy_trinh.py:81` | `ma_nguon/cac_mo_hinh_ai.py:215-275` | Không |
| Caffe pts | `models/colorization/pts_in_hull.npy` | 5,088 B | `kich_ban/tai_ve_cac_mo_hinh.py:39-43` | `cau_hinh/thiet_lap.py:16` → `ma_nguon/quy_trinh.py:82` | `ma_nguon/cac_mo_hinh_ai.py:195-212` | Không |
| facexlib detect/parse | `gfpgan/weights/detection_Resnet50_Final.pth`, `parsing_parsenet.pth` | ~109 MB + ~85 MB | Tự tải ở lần chạy GFPGAN đầu tiên (`README.md:640-642`) | Không có trong `settings.py` | Bên trong GFPGAN/facexlib | Không (`.gitignore:28`) |
| DeOldify | do package self-managed | không rõ | `README.md:674-675` | Không có path config | `ma_nguon/cac_mo_hinh_ai.py:278-305` | Không |

Tổng dung lượng weight hiện có trên đĩa: khoảng **645 MB** (chưa tính facexlib trong `gfpgan/weights/` và CodeFormer khi tải). Đây là lý do nhánh research không nên tải thêm model lớn khi chưa có kế hoạch.

## 3. Điểm trọng số đi vào pipeline

```
cau_hinh/thiet_lap.py:7-16          (đường dẫn model)
        ↓
ma_nguon/quy_trinh.py:36-82            (CauHinhQuyTrinh gồm 6 field model path)
        ↓  phuc_che_mang()
ma_nguon/quy_trinh.py:214-225  ──face_restore──→ ma_nguon/cac_mo_hinh_ai.py:15-150   (GFPGAN / CodeFormer)
ma_nguon/quy_trinh.py:231-247  ──colorize─────→ ma_nguon/cac_mo_hinh_ai.py:195-305   (Caffe / DeOldify)
ma_nguon/quy_trinh.py:259-265  ──use_ai_upscale→ ma_nguon/cac_mo_hinh_ai.py:153-192   (Real-ESRGAN)
        ↓
ma_nguon/quy_trinh.py:288-337          (ghi file + sidecar metadata)
```

Điểm gọi CLI/UI tới các nhánh này:
- `kich_ban/chung_cli.py:79-103,189-192,234-239` — flag `--face-restore`, `--colorize`, `--use-ai-upscale`, override path model.
- `giao_dien/ung_dung.py:173-196,265-269` — AI bật mặc định trong UI.
- `ma_nguon/lo.py:93` — gọi chung `phuc_che_mang()` nên kế thừa toàn bộ dependency AI nếu config bật.

## 4. Module/classical **không** dùng trọng số pretrained

| Module | Mức tự cài | Ghi chú |
| --- | --- | --- |
| `ma_nguon/dip.py:108-501` | Cao | Convolution/median/histogram/CLAHE/Sobel/morphology bằng NumPy; trừ `cv2.cvtColor` tại `:79-85,275-277,359-361` |
| `ma_nguon/tien_xu_ly.py` | Trung bình | Median + CLAHE có backend `manual`; bilateral/NLM/gamma/unsharp/Lanczos vẫn OpenCV (`:16-35,67-126`) |
| `ma_nguon/va_anh.py` | Thấp | Heuristic ngưỡng + morphology + `cv2.inpaint`; không học, không weight |
| `ma_nguon/hau_ky.py` | Thấp | Percentile stretch, chroma smoothing, unsharp |
| `ma_nguon/chat_luong.py` | Trung bình | Thống kê Laplacian/MAD trực tiếp |
| `ma_nguon/cac_chi_so_do.py:45-118` | Cao | MSE/MAE/PSNR/SSIM/entropy thuần NumPy |
| `ma_nguon/cac_chi_so_do.py:121-157` | Ngoài | BRISQUE/NIQE cần model đi kèm OpenCV-contrib; môi trường hiện tại `cv2.quality = False` |
| `ma_nguon/danh_gia.py` | Cao | Suy giảm synthetic + registry + tổng hợp; không AI |
| `ma_nguon/cac_quy_tac_mau.py` | Thấp | HSV rule-based; 10 preset hardcoded (`ma_nguon/cac_quy_tac_mau.py:152-215`) |
| `ma_nguon/xuat.py`, `ma_nguon/lo.py`, `ma_nguon/sieu_du_lieu.py`, `ma_nguon/xem_truoc.py`, `ma_nguon/tien_ich_io.py` | Hạ tầng | Không thuật toán AI |
| `nghien_cuu/dip/` | Cao | Phase 1; pure NumPy RGB/BGR/HSV, bilateral, gamma, unsharp, noise estimation; source không import `cv2`/`torch` |
| `nghien_cuu/bo_du_lieu/` | Cao | Phase 2; seed degradation, manifest, split, validation, analysis; NumPy + Pillow cho I/O/JPEG, không model/network |
| `nghien_cuu/mo_hinh/hkr_net/` | Cao | Phase 3; HKR-Net residual U-Net + spatial attention, pure NumPy autograd, random init; không torch/pretrained/checkpoint ngoài |
| `nghien_cuu/huan_luyen/` | Cao | Phase 4; config/loss/SGD-Adam/data loader/patch sampler/trainer/checkpoint, NumPy + Pillow I/O; checkpoint do dự án tự train, không torch/network |

## 5. Scripts theo nhóm dependency

| Nhóm | Script | Dependency |
| --- | --- | --- |
| Inference/CLI | `chay_quy_trinh.py`, `quy_trinh_lo.py`, `chung_cli.py` | Gián tiếp qua `CauHinhQuyTrinh` |
| Đánh giá classical | `benchmark.py`, `so_sanh_chat_luong.py`, `danh_gia_phat_hien_khuyet_diem.py` | NumPy/OpenCV; không model |
| Tạo dữ liệu tổng hợp | `sinh_bo_du_lieu_khuyet_diem.py`, `chuan_bi_bo_du_lieu_mat.py` | OpenCV (Haar cascade trong `chuan_bi_bo_du_lieu_mat.py:21-60` là detector pretrained đi kèm OpenCV) |
| Tải dữ liệu công khai | `tai_ve_bo_du_lieu_cong_khai.py` | Mạng + `requests`/`pyarrow`; có `HF_TOKEN`; license không enforce (`:28-30,164-171`) |
| Hỗ trợ fine-tune ngoài | `tao_cau_hinh_tinh_chinh.py`, `va_basicsr.py` | Không load model, nhưng phục vụ repo upstream (`docs/FINETUNE_FACE.md`) |
| Tải trọng số | `tai_ve_cac_mo_hinh.py` | `urllib`; URL GitHub tại `:10-44`; không checksum |
| Provenance | `kiem_toan_sieu_du_lieu.py` | Không model |
| Research DIP | `danh_gia_giai_doan1.py` | NumPy + OpenCV chỉ để đối chiếu trong test/benchmark; module research thuần NumPy |
| Research degradation | `luu_tru_chuan_bi_giai_doan2.py`, `sinh_giai_doan2.py`, `kiem_tra_giai_doan2.py`, `danh_gia_giai_doan2.py` | NumPy + Pillow; không network/model; benchmark dùng ảnh synthetic trong temp |
| Research model | `danh_gia_giai_doan3.py` | NumPy thuần; CPU smoke/timing; nvidia-smi chỉ để ghi chú GPU, không dùng CUDA runtime |
| Research training | `qua_khop_rat_nho_giai_doan4.py` | NumPy + Pillow gián tiếp qua data loader; synthetic 32×32, không dataset thật/network/GPU |

## 6. Điểm phát sinh mạng khác

1. `kich_ban/tai_ve_cac_mo_hinh.py:47-80` — tải 4 họ trọng số.
2. GFPGAN/facexlib — tải detect/parse model ở lần chạy đầu (`README.md:640-642`).
3. DeOldify — tự resolve weight (`README.md:674-675`).
4. `kich_ban/tai_ve_bo_du_lieu_cong_khai.py:33-68` — Hugging Face parquet + token tùy chọn.
5. `thanh_phan/trinh_sua_mat_na/frontend/index.html:37` — CDN Streamlit component JS (không có SRI, cần mạng khi mở UI).

## 7. Ranh giới cho nhánh research độc lập

### Cho phép
- `ma_nguon/dip.py` (cô lập phần `cv2.cvtColor` nếu muốn "pure NumPy"), `ma_nguon/cac_chi_so_do.py:45-118`, `ma_nguon/danh_gia.py`, `ma_nguon/tien_ich_io.py`, `ma_nguon/xuat.py`, `ma_nguon/lo.py`, `ma_nguon/sieu_du_lieu.py`, `ma_nguon/xem_truoc.py`.
- `nghien_cuu/dip/`, `nghien_cuu/bo_du_lieu/`, `nghien_cuu/mo_hinh/hkr_net/` và `nghien_cuu/huan_luyen/` đã tạo ở Phase 1–4; opt-in, không import pipeline cũ, không pretrained asset.
- `ma_nguon/quy_trinh.py:143-285` chỉ làm **reference pipeline để đối chiếu**, không import trực tiếp từ module research.
- NumPy/OpenCV/SciPy/Pillow như công cụ toán học nền tảng, với điều kiện ghi rõ phần nào là tự cài, phần nào là thư viện.

### Cấm trong nhánh research độc lập
- Import/call `ma_nguon/cac_mo_hinh_ai.py`, `gfpgan`, `codeformer`, `realesrgan`, `deoldify`, `basicsr`, `torch` pretrained zoo.
- Dùng bất kỳ file trong `models/`, `gfpgan/weights/` hoặc checkpoint tải từ mạng.
- Dùng `cv2.quality` BRISQUE/NIQE như metric bắt buộc; nếu dùng phải ghi rõ dependency và tách khỏi metric tự cài.
- Dùng Haar cascade của OpenCV và gọi hệ thống "pretrained-free"; nếu cần face detector, tách riêng thành dependency có ghi chú (`docs/research/AUDIT.md:9.4`).
- Gán màu quân phục/preset lịch sử khi chưa có tư liệu; chỉ coi là giả thuyết trực quan.

### Cấu trúc research (Phase 0 đề xuất; Phase 1–4 đã tạo)
```
nghien_cuu/
  dip/             # đã tạo Phase 1: pure NumPy classical DIP
  datasets/        # đã tạo Phase 2: degradation + manifest + split
  models/hkr_net/  # đã tạo Phase 3: HKR-Net pure NumPy, random init
  training/        # đã tạo Phase 4: loss, optimizer, loader, trainer, checkpoint
  evaluation/      # chưa tạo: metrics tự cài + benchmark layer
  pipelines/       # chưa tạo: research-only pipeline
kiem_thu/
  test_research_*.py  # unit/integration/smoke theo convention root kiem_thu/
docs/research/     # tài liệu hiện tại + ARCHITECTURE/METHODOLOGY/...
```

Mọi module research phải có config xác định seed; device (`cpu`/`cuda`) chỉ khai báo khi backend hỗ trợ, và checkpoint phải **do chính dự án huấn luyện**. Không có fallback âm thầm sang model pretrained.
