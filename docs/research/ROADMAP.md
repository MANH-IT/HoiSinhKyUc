# Lộ trình nghiên cứu — Hồi Sinh Ký Ức

Phiên bản: Phase 0, Phase 1, Phase 2 và Phase 3 hoàn thành 2026-11-25; Phase 4 hoàn thành 2026-11-27. Các phase 5–10 vẫn là kế hoạch dựa trên bằng chứng trong `AUDIT.md`, `DEPENDENCY_MAP.md`, `BASELINE.md`.

## Nguyên tắc đi kèm lộ trình

1. Audit trước, sửa sau; mỗi phase có deliverable + test + report + resource note.
2. Không phá vỡ `ma_nguon/quy_trinh.py`, CLI, UI; nhánh research nằm riêng.
3. Không pretrained weight trong nhánh research độc lập; không model zoo; không inference GFPGAN/CodeFormer/Real-ESRGAN/DeOldify.
4. Không benchmark giả, không test giả, không tuyên bố vượt baseline khi chưa có comparative experiment.
5. Không tải dataset lớn hay train quá tài nguyên khi chưa có ước lượng và kế hoạch.
6. Mỗi kết quả phải có seed, config, commit hash, artifact và cách tái lập.

## Trạng thái Phase 0

| Hạng mục | Trạng thái |
| --- | --- |
| Đọc toàn bộ repo (README, requirements, config, src, scripts, app, components, tests, docs) | Xong |
| Chạy `python3 -m pytest -q` | Xong: 157 passed in 8.45s |
| Kiểm tra CPU/GPU | Xong: CPU OK; GPU RTX 3050 4 GB có thật nhưng torch chưa cài |
| Audit pretrained dependency | Xong, xem `DEPENDENCY_MAP.md` |
| Baseline sẵn có | Xong, xem `BASELINE.md` |
| Sửa code hiện hữu | **Không** |
| Tài liệu tạo mới | `docs/research/AUDIT.md`, `DEPENDENCY_MAP.md`, `BASELINE.md`, `ROADMAP.md` |

Gate sang Phase 1: các tài liệu này phản ánh đúng code hiện tại. Không cần cài thêm dependency để sang Phase 1. Gate sang Phase 2: `PHASE1_CLASSICAL_DIP.md`, `phase1_benchmark.json`, 200 test pass và module `nghien_cuu/dip/` không phụ thuộc `cv2`/`torch`. Gate sang Phase 3: `PHASE2_DATASET_ENGINE.md`, `phase2_benchmark.json`, 243 test pass, manifest/split audit OK, chưa có dataset thực được commit. Gate sang Phase 4: `PHASE3_HKR_NET.md`, `phase3_benchmark.json`, 258 test pass, forward/backward finite, 321,892 parameters random-init, không torch/CUDA runtime được sử dụng. Gate sang Phase 5: `PHASE4_TRAINING_ENGINE.md`, `qua_khop_rat_nho_giai_doan4.json`, 310 test pass + 3 subtest, loss synthetic giảm `0.690494 → 0.363186`, parameters đổi, resume/checkpoint khớp, vẫn không torch/CUDA/pretrained weight.

## Bảng phase

| Phase | Mục tiêu | Deliverable chính | Test bắt buộc | Báo cáo | Tài nguyên ước lượng | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| 0. Audit | Hiện trạng, dependency, baseline, roadmap | 4 file `docs/research/*` | `pytest` 157 pass (đã chạy) | `AUDIT.md` | Thấp, CPU | Đã xong |
| 1. Classical DIP | Hoàn thiện phần tự cài: chuyển màu RGB/BGR/HSV, bilateral, gamma, unsharp, noise estimation | `nghien_cuu/dip/`; `kich_ban/danh_gia_giai_doan1.py`; `docs/research/phase1_benchmark.json` | 43 test research + 157 test cũ; đối chiếu OpenCV; dtype/shape/edge case | `PHASE1_CLASSICAL_DIP.md` | CPU, vài phút; không model | **Đã xong**; mọi hàm tự cài có định nghĩa rõ, 200 test pass |
| 2. Dataset & degradation | Pipeline LQ/GT có seed, manifest, split theo ảnh gốc | `nghien_cuu/bo_du_lieu/`, `scripts/phase2_*.py`, `docs/research/phase2_benchmark.json` | 43 test Phase 2 + 200 test cũ; determinism, không leakage, corrupt/empty, seed, split ratio | `PHASE2_DATASET_ENGINE.md` | CPU; benchmark 12 ảnh synthetic 128×128 | **Đã xong engine**; dataset thực chưa build, validation OK trên synthetic temp |
| 3. HKR-Net restoration | Residual U-Net 2 level + bottleneck spatial attention + residual output, random init | `nghien_cuu/mo_hinh/hkr_net/`, `kich_ban/danh_gia_giai_doan3.py`, `docs/research/phase3_benchmark.json` | 15 test Phase 2 + 243 test cũ; shape/dtype, seed, mask-aware, backward numerical gradient, finite/NaN/Inf, CPU smoke | `PHASE3_HKR_NET.md` | CPU 64×64 trung bình 45.7 ms; 128×128 279.7 ms; 321,892 params; không torch | **Đã xong kiến trúc**; không training, chưa có chất lượng phục hồi |
| 4. Training engine | Loop train, checkpoint/resume, logging, seed, patch sampler, clip grad | `nghien_cuu/huan_luyen/`, `kich_ban/qua_khop_rat_nho_giai_doan4.py`, `docs/research/qua_khop_rat_nho_giai_doan4.json` | 310 test pass + 3 subtest toàn repo; loss giảm, resume equal, seed reproducibility, clip grad, provenance/mask validation | `PHASE4_TRAINING_ENGINE.md` | CPU; tiny 40 step 32×32, 991 params; checkpoint ngoài Git | **Đã xong engine**; chưa scheduler/val loop/early stop, chưa train dataset thật |
| 5. Experiments & benchmark | So sánh DIP vs HKR-Net theo mức suy giảm | `research/evaluation/`, scripts benchmark research, `docs/research/EVALUATION.md`, `EXPERIMENTS.md` | PSNR/SSIM/MAE/MSE/entropy tự cài; runtime/model size; không dùng BRISQUE/NIQE bắt buộc | `EVALUATION.md`, `LIMITATIONS.md` (sơ bộ) | CPU baseline + GPU nếu có; ghi thời gian thực | Chỉ kết luận khi có bảng comparative có artifact |
| 6. Face restoration | Localize mặt, restore tự huấn luyện, identity preservation | `research/models/face/`, config detector riêng | Face localization test, identity drift check bằng tiêu chí đã định nghĩa, artifact prevention | `METHODOLOGY.md` mục face | Cần dataset mặt được phép; GPU khuyến nghị | Nếu dùng detector pretrained phải ghi rõ; không gọi toàn hệ thống là pretrained-free |
| 7. Colorization | Lab chrominance prediction từ đầu | `research/models/color/`, inference + visualization | Lab↔RGB roundtrip, output range, grayscale input, eval trên split có GT | `METHODOLOGY.md` mục color | Trung bình; cần GT màu hợp pháp | Phân biệt rõ màu AI vs màu tư liệu; không áp đặt quân phục |
| 8. Super-resolution | Baseline bicubic/Lanczos + CNN SR nhỏ (residual) | `research/models/sr/`, config scale 2/4 | Shape scale factor, compare bicubic baseline, PSNR/SSIM | `EXPERIMENTS.md` mục SR | GPU 4 GB hoặc CPU chậm; patch nhỏ trước | Không dùng Real-ESRGAN trong nhánh research |
| 9. Hybrid pipeline integration | Chọn DIP / HKR-Net / hybrid / original | `research/pipelines/` + CLI mode mới, Streamlit mode tùy chọn | Integration test 4 mode, original pipeline regression 157 test vẫn pass | `ARCHITECTURE.md` cập nhật | CPU + GPU tùy chọn | Không đụng flag cũ; mode research opt-in |
| 10. Full testing & docs | Hoàn thiện test và tài liệu | `docs/research/LIMITATIONS.md`, README cập nhật, test matrix | Unit/integration/smoke/model/quality + empty/corrupt/grayscale/RGB/resolution/missing file/CPU-only/invalid params | Tất cả docs research | Trung bình | Mọi tuyên bố trong README khớp code và artifact |

## Chi tiết Phase 1 (đề xuất cụ thể nhất)

Dựa trên `AUDIT.md:6`, các điểm cần tách bạch trước khi nghiên cứu mô hình:

1. Chuyển màu: thay `cv2.cvtColor` trong `ma_nguon/dip.py:79-85,275-277,359-361` bằng phiên bản NumPy có test đối chiếu.
2. Bilateral filter: hiện luôn OpenCV (`ma_nguon/tien_xu_ly.py:27-35`); tự cài với kernel không gian + cường độ, test trên ảnh synth.
3. Gamma/unsharp: hiện `cv2.LUT`/`cv2.addWeighted` (`ma_nguon/tien_xu_ly.py:67-110`); tự cài LUT + thresholded unsharp, test dtype uint8/float.
4. Adaptive filtering / noise estimation: dùng MAD Gaussian residual hiện có trong `ma_nguon/chat_luong.py:40-44` làm reference, cải tiến có kiểm chứng.
5. Edge/texture: Sobel đã có; bổ sung gradient magnitude orientation, texture energy, test ảnh tổng hợp.

Deliverable tối thiểu cho Phase 1:
- Module research riêng, không sửa `ma_nguon/dip.py` trực tiếp nếu sợ regression; nếu sửa thì giữ backward compatibility.
- Unit test cho từng hàm mới + đối chiếu OpenCV (có tolerance rõ).
- File `docs/research/METHODOLOGY.md` phần DIP ghi công thức, input dtype, output dtype, giới hạn.
- Ví dụ chạy CLI/script nhỏ và bảng evaluation tái lập được.
- Không có pretrained weight, không network call.

## Chi tiết Phase 2 (quy tắc dataset)

- Split theo **ảnh gốc**, không theo patch: mọi crop/variant của một source id phải cùng train hoặc cùng val/test.
- Manifest bắt buộc: `source_id`, `source_path`, `license/consent`, `seed`, `degradation params`, `split`, `sha256` (hoặc id ổn định).
- Degradation được tham số hóa: blur σ, noise σ, JPEG quality, scratch count/length, mask, contrast/brightness, downscale factor; ghi lại từng mức.
- Không dùng `data/face_dataset` làm GT research khi chưa kiểm chứng license/consent (`BASELINE.md:6`).
- Bắt đầu synthetic nhỏ do dự án tự tạo; chỉ mở rộng sau khi có đánh giá dung lượng/thời gian.

## Chi tiết Phase 3–4 (nguyên tắc mô hình/toolchain)

- Kiến trúc khởi đầu: residual CNN encoder-decoder ~ lightweight, multi-scale, **không attention mặc định** (`AUDIT.md` khuyến nghị kiến trúc có cơ sở, không novelty claim).
- Loss đề xuất: Charbonnier hoặc L1 làm reconstruction; SSIM loss nếu có evidence cải thiện cấu trúc; edge/gradient loss chỉ khi có ablation chứng minh. Không bật tất cả cùng lúc.
- Config: `seed`, `device`, `epochs`, `batch_size`, `lr`, `patch_size`, `loss weights`, `checkpoint_dir`, `resume_from`.
- Logging: step/epoch loss, val metrics, LR, thời gian, memory nếu lấy được; mọi run có `run_id`.
- Checkpoint do dự án tự huấn luyện, nằm ngoài `models/` cũ để tránh nhầm với weight pretrained.

## Chi tiết Phase 5–10 (kiểm chứng)

- Metrics tự cài: PSNR, SSIM, MAE, MSE, entropy, runtime, model size. LPIPS nếu dùng thì phải ghi dependency mạng pretrained và tách riêng.
- So sánh bắt buộc: identity/degraded, DIP classical, HKR-Net, hybrid/original. Mỗi bảng kèm artifact + seed + commit hash.
- Face/color/SR chỉ triển khai sau khi restoration cơ bản có kết quả reproducible; mỗi phase có LIMITATIONS riêng.
- Integration mode research là **opt-in**, CLI/UI cũ giữ nguyên; regression `python3 -m pytest -q` phải vẫn 157+ pass.
- README chỉ cập nhật khi số liệu khớp artifact được track.

## Rủi ro lộ trình cần theo dõi

| Rủi ro | Nguồn | Cách giảm |
| --- | --- | --- |
| Thiếu torch/CUDA | `BASELINE.md:1,8` | Cài PyTorch phù hợp Python/GPU trước Phase 3; nếu không, train CPU tiny theo kế hoạch |
| Python 3.14 khác khuyến nghị 3.10/3.11 | `README.md:141`, `AUDIT.md:3` | Tách venv research riêng; không đụng `.venv` Windows hiện tại |
| Dataset bản quyền/consent | `docs/FINETUNE_FACE.md:160-164`, `BASELINE.md:6` | Chỉ dùng nguồn có giấy phép rõ; ghi consent; không tải lớn trước khi duyệt |
| Nhầm lẫn pretrained-free | `DEPENDENCY_MAP.md:7` | Mọi dependency ngoài được ghi trong doc; metric/detector tách riêng |
| Regression pipeline cũ | `AUDIT.md:4,9` | Chạy full pytest sau mỗi phase; research opt-in |
| Kết quả không tái lập | `AUDIT.md:9.2` | Ghi seed/config/commit/artifact; artifact được track |

## Đề xuất phase tiếp theo

Phase 4 đã xong ở mức engine trên synthetic. **Phase 5 — Experiments & benchmark** chỉ nên bắt đầu sau khi có dataset có license/consent rõ, resource estimate và split audit thực; cần metrics tự cài PSNR/SSIM/MAE/MSE/entropy và bảng so sánh DIP/HKR-Net có artifact. Không dùng pretrained loss/weight, không tuyên bố chất lượng phục hồi khi chưa có comparative experiment. Chi tiết Phase 4 xem `PHASE4_TRAINING_ENGINE.md`.
