# Phase 4.1 — Kiểm toán độc lập Training Engine

Ngày audit: 2026-11-27. HEAD: `3ae6ea39425f9ca6ab42cb4e387cf210aaff4547` (`3ae6ea3`). Phạm vi: Phase 4 training engine và bằng chứng `docs/research/qua_khop_rat_nho_giai_doan4.json`. Không sửa source HKR-Net, không thêm PyTorch/pretrained/network, không chạy training trên ảnh thật, không commit/push, không xoá/reset/checkout thay đổi hiện có. Trong quá trình audit **không sửa file source hay test nào**; chỉ tạo báo cáo này.

## 1. Tổng quan kiến trúc Training Engine

Luồng dữ liệu và điều khiển:

```
BoDuLieuCap.from_config -> item {lq, gt, mask, provenance}
        -> BoLayMauManh.sample (cùng top/left cho 3 ảnh) -> NCHW float32 [0,1]
        -> Trainer._batch -> HKRNet.forward -> mask-aware loss
        -> loss.backward -> chuan_hoa_dao_ham_toan_cuc/clip -> optimizer.step
        -> BoGhiLogChiSoDo (JSONL) -> luu_diem_luu (JSON atomic)
```

Các quyết thiết kế chính:

- Config là dataclass `frozen`, serialize qua `to_dict`/`from_dict` (`nghien_cuu/huan_luyen/cau_hinh.py`).
- Loss dùng custom `Tensor` node vì autograd Phase 3 chưa có `pow/abs/div` (`nghien_cuu/huan_luyen/ham_mat_mat.py:60-68`).
- Optimizer là SGD/Adam tự cài, state lưu theo index parameter (`nghien_cuu/huan_luyen/cac_bo_toi_uu.py`).
- Checkpoint là JSON, ghi qua `.tmp` rồi `os.replace` (`nghien_cuu/huan_luyen/diem_luu.py:63-68`).
- `max_steps` là target global step tuyệt đối; có thể vượt số sample của một epoch (`nghien_cuu/huan_luyen/bo_huan_luyen.py:136-159`).

## 2. Các file đã kiểm tra

| Nhóm | Files |
| --- | --- |
| Phase 4 source | `nghien_cuu/huan_luyen/cau_hinh.py`, `losses.py`, `optimizers.py`, `bo_nap_du_lieu.py`, `bo_lay_mau_manh.py`, `checkpoint.py`, `trainer.py`, `experiment.py`, `__init__.py` |
| Script/artifact | `kich_ban/qua_khop_rat_nho_giai_doan4.py`, `docs/research/qua_khop_rat_nho_giai_doan4.json`, `docs/research/PHASE4_TRAINING_ENGINE.md`, `docs/research/ROADMAP.md`, `docs/research/DEPENDENCY_MAP.md` |
| Test Phase 4 | `kiem_thu/test_nghien_cuu_huan_luyen_ham_mat_mat.py`, `test_nghien_cuu_huan_luyen_bo_toi_uu.py`, `test_nghien_cuu_huan_luyen_bo_nap_du_lieu.py`, `test_nghien_cuu_huan_luyen_bo_lay_mau_manh.py`, `test_nghien_cuu_huan_luyen_diem_luu.py`, `test_nghien_cuu_huan_luyen_bo_huan_luyen.py`, `test_nghien_cuu_huan_luyen_thi_nghiem.py` |
| HKR-Net (read-only) | `nghien_cuu/mo_hinh/hkr_net/loi.py`, `architecture.py`, `config.py` |
| Phase 2 (tham chiếu mask/manifest) | `nghien_cuu/bo_du_lieu/manifest.py`, `nghien_cuu/bo_du_lieu/cau_hinh.py`, `nghien_cuu/bo_du_lieu/quy_trinh.py` |

## 3. Kết quả kiểm toán từng thành phần

### A. Optimizer và Gradient — PASS với cảnh báo

| Kiểm tra | Kết quả | Bằng chứng |
| --- | --- | --- |
| Mọi Parameter được đưa vào optimizer | Đúng. `Trainer` truyền `model.parameters()`; optimizer duyệt toàn bộ danh sách và chặn list rỗng/sai kiểu/`requires_grad=False` (`optimizers.py:22-34`, `trainer.py:48-50`). Thực đo 1 step tiny model: **8/8 Parameter tensor đổi**, **968/991 scalar element đổi**; 23 element không đổi do gradient bằng 0 tại step đầu. | source + script kiểm chứng ngoài repo |
| Công thức SGD | Đúng dạng decoupled decay: `v ← m·v + g`, `θ ← θ − lr·decay·θ − lr·v`; nhánh `m=0` dùng `θ ← θ − lr·g` (`optimizers.py:101-122`). Test so với tính tay có momentum (`test_nghien_cuu_huan_luyen_bo_toi_uu.py:31-40`). | source + test |
| Công thức Adam | Đúng EMA `m/v`, bias correction `1-β^t`, `θ ← θ − lr·decay·θ − lr·m̂/(sqrt(v̂)+ε)` (`optimizers.py:130-156`). Test 2 step khớp tính tay (`test_nghien_cuu_huan_luyen_bo_toi_uu.py:42-58`). | source + test |
| Gradient cộng dồn ngoài ý muốn | Không xảy ra trong `Trainer`: gọi `model.zero_grad()` trước mỗi forward/backward (`trainer.py:79-80`; `core.py:156-158`). `Tensor.backward()` vẫn cộng dồn nếu gọi nhiều lần không zero — đây là thiết kế autograd, không phải lỗi trong luồng train. | source |
| None/NaN/Inf gradient | `_xac_thuc_gradient` chặn shape sai và NaN/Inf (`optimizers.py:39-45`); `Trainer` còn gọi `chuan_hoa_dao_ham_toan_cuc` trước `step()` (`trainer.py:93-96`). Config chặn hyperparam NaN/Inf (`config.py:7-11,77-95`). | source + test |
| LR / optimizer state | LR lấy từ config frozen, không scheduler; state gồm `version/name/config` và mảng `m/v/velocity/step`; `load_state_dict` kiểm tra schema/config/độ dài (`optimizers.py:52-93`). LR dạng chuỗi số vượt validation rồi lỗi lúc chạy — xem lỗi L2. | source + script |
| Gradient clipping | Global L2, trả norm trước clip, scale mọi gradient (`optimizers.py:169-198`). Trainer tính norm hai lần (một lần để log, một lần trong clip) nhưng kết quả đúng. | source + test |

### B. Loss và Mask — PASS với cảnh báo

| Kiểm tra | Kết quả | Bằng chứng |
| --- | --- | --- |
| L1/MSE | Đúng `mean|d|` / `mean(d²)` và gradient `sign(d)/N`, `2d/N`; subgradient tại `d=0` bằng 0 (`losses.py:72-115`). Có numeric-gradient test (`test_nghien_cuu_huan_luyen_ham_mat_mat.py:55-80`). | source + test |
| Broadcast grayscale → RGB | Đúng cho mask `2D HW`, `3D BHW`, `4D B1HW`; sau fix Phase 4, mask được broadcast sang `(B,C,H,W)` (`losses.py:10-44,148`). Có regression test RGB batch (`test_nghien_cuu_huan_luyen_ham_mat_mat.py:147-160`). | source + test |
| Mask toàn 0/toàn 1 | Không chia cho 0: vùng rỗng fallback sang toàn ảnh, gắn cờ `mask_fallback` (`losses.py:157-175`). Test bao phủ (`test_nghien_cuu_huan_luyen_ham_mat_mat.py:120-134`). | source + test |
| Quy ước 0/255 | Đúng: uint8 chia 255, float `[0,1]` giữ; `damaged = mask >= threshold` với mặc định `0.5` (`losses.py:31-44,151`). Khớp Phase 2 (`nghien_cuu/bo_du_lieu/suy_giam.py`, `docs/research/PHASE2_DATASET_ENGINE.md`). | source + docs |
| Shape/alignment | Prediction phải NCHW 4D, target cùng shape, mask kiểm tra batch/spatial/1 kênh; data loader kiểm tra LQ/GT/mask cùng kích thước (`losses.py:47-57`, `bo_nap_du_lieu.py:115-123`). | source + test |
| Direct-call edge cases | Gọi trực tiếp với trọng số NaN/Inf vẫn tạo loss NaN (xem lỗi L1); `CauHinhMatMat` chặn nên luồng `Trainer` an toàn. | script kiểm chứng |

### C. Data Loader và Patch Sampler — PASS với cảnh báo

| Kiểm tra | Kết quả | Bằng chứng |
| --- | --- | --- |
| Cùng tọa độ crop | Đúng: một cặp `(top,left)` dùng cho cả LQ/GT/mask (`bo_lay_mau_manh.py:98-110`). | source + test |
| Không vượt biên | `rng.integers(0, H-size+1)` và `patch_size > ảnh` bị từ chối; fixed crop lấy tâm (`bo_lay_mau_manh.py:61-79`). | source + test |
| Seed/tái lập | Sampler chỉ dùng generator do caller truyền; `Trainer.rng = default_rng(config.seed)` (`trainer.py:51`). Script reproducibility ở mục 6 xác nhận random-patch + permutation resume khớp chính xác. | source + script |
| Dataset nhỏ hơn batch/max_steps | `len(dataset) < batch_size` vẫn chạy: `_batch` lấy `batch_size` patch từ cùng item (`trainer.py:59-73`); `max_steps` có thể vượt epoch bằng vòng `while` (`trainer.py:146-159`). Dataset rỗng bị chặn (`trainer.py:42`). | source + test |
| Train/val leakage | `BoDuLieuCap` chỉ lọc `row["split"] == config.split` (`bo_nap_du_lieu.py:72-74`), không tự dedup `sample_id/source_id/file` giữa các split. Hiện trainer không có val loop nên chưa gây leakage thực tế; rủi ro khi thêm val. Phase 2 `xac_thuc_chia` là lớp bảo vệ hiện tại. | source |
| Corrupt/path/provenance | Chặn path tuyệt đối và `..`, file thiếu, ảnh hỏng, mask không nhị phân, mismatch kích thước, thiếu license/consent (`bo_nap_du_lieu.py:30-56,72-93,115-123`). Không resolve symlink; metadata `width/height` không đối chiếu với ảnh thực. | source + test |

### D. Trainer — PASS với cảnh báo

| Kiểm tra | Kết quả | Bằng chứng |
| --- | --- | --- |
| Thứ tự | Đúng: `zero_grad → forward → loss → backward → norm/clip → optimizer.step → global_step += 1` (`trainer.py:75-108`). | source |
| max_steps/epochs/exhaustion | Target là absolute step, override `config.max_steps`; dừng giữa epoch; không target thì dừng ở `config.epochs`. Có lỗi ngữ nghĩa `epoch` vượt `config.epochs` khi dùng target (xem M4). | source + script |
| Logging global step | Record dùng `step` sau tăng; ghi append JSONL theo `logging_interval` (`trainer.py:100-114`). `best_loss` lấy min mọi step, kể cả step không log. | source + test |
| Validation update params | Không có validation loop/eval mode; không có đường nào cập nhật parameter ngoài `buoc_nhay_huan_luyen`. Hai lần `buoc_nhay_huan_luyen` trong experiment là kiểm chứng resume, không phải validation. | source |
| Loss/gradient không hữu hạn | Gradient được chặn bởi `_du_doan_va_muc_tieu`, `chuan_hoa_dao_ham_toan_cuc` và optimizer. `loss.data` **không** được kiểm tra trực tiếp (`trainer.py:81-90`); trong pipeline chuẩn output HKR-Net bị `clip(0,1)` nên loss có biên, nhưng custom model/config có thể log `NaN`/`Inf` (xem L3). | source |

### E. Checkpoint và Resume — PASS với cảnh báo quan trọng

| Kiểm tra | Kết quả | Bằng chứng |
| --- | --- | --- |
| Model parameters | Lưu `index/shape/data`, load kiểm tra số lượng, index, shape, finite (`checkpoint.py:37-48,95-111`). Restore exact trong cả 2 kịch bản reproducibility. | source + script |
| Optimizer state | Lưu/check version, name, config, state; load kiểm tra schema (`optimizers.py:52-93`, `checkpoint.py:113-117`). Restore exact. Không kiểm tra finite của state (xem L4). | source + script |
| Epoch/global step | Lưu và load, chặn âm (`checkpoint.py:55-56,126-131`). Epoch có thể là `39` với `epochs=1, max_steps=40` (xem M4). | source + checkpoint artifact |
| RNG state | Lưu từ `rng.bit_generator.state`; restore exact khi có state. Thiếu `rng_state` được chấp nhận im lặng (xem M3). | source + script |
| Training config | Lưu đầy đủ `CauHinhHuanLuyen` including `CauHinhDuLieu`; `Trainer.load` so sánh strict và raise nếu khác (xem M2 về thứ tự ghi đè). | source + script |
| Model version | `cau_hinh_mo_hinh` lưu và so sánh exact (`checkpoint.py:54,88-89`). Không có git SHA / NumPy/Pillow/Python version trong checkpoint. | source |
| Dataset manifest | **Không lưu** sample_ids, checksum `samples.jsonl`, hash file ảnh, engine/Pillow version của dataset. `CauHinhDuLieu` chỉ lưu đường dẫn/split/limit (`config.py:112-140`). Payload keys thực đo không có field fingerprint. Đây là giới hạn lớn nhất cho reproducibility khi manifest thay đổi. | script reproducibility mục 6 |
| Atomic save | Ghi `.tmp` rồi `os.replace`; script xác nhận không còn file `.tmp` sau save. Test cũng kiểm tra (`test_nghien_cuu_huan_luyen_diem_luu.py:70`). | source + test + script |
| Resume strict | Đạt exact equality trong 2 kịch bản, xem mục 6. Bằng chứng cũ trong artifact chỉ phủ `fixed_patch=True`, 1 sample, cùng process (`docs/research/qua_khop_rat_nho_giai_doan4.json:51-55`). | artifact + script |

## 4. Các lỗi tìm thấy và mức độ nghiêm trọng

| ID | Mức | Lỗi / bằng chứng | Tác động | Khuyến nghị |
| --- | --- | --- | --- | --- |
| H1 | **High (reproducibility)** | Checkpoint không lưu dataset manifest identity/fingerprint (`checkpoint.py:49-62`; payload keys thực đo chỉ gồm `config, created_at, epoch, format, history, metadata, cau_hinh_mo_hinh, optimizer, parameters, rng_state, step, version`). | Resume vẫn đúng nếu manifest không đổi, nhưng không thể chứng minh đã train/evaluate trên cùng dữ liệu khi metadata hoặc file ảnh thay đổi. | Thêm `dau_van_tay_bo_du_lieu` (sha256 của metadata + danh sách sample_id + sha256 file) vào checkpoint và validate khi load. |
| M1 | Medium | `SGD.step`/`Adam.step` validate gradient **trong** vòng lặp; với 2 param, param 1 hợp lệ, param 2 NaN → param 1 đã đổi rồi mới raise (`optimizers.py:101-122,130-156`; thực đo `first_parameter_changed=true`). | Không tới được từ `Trainer` vì `chuan_hoa_dao_ham_toan_cuc` pre-validate, nhưng API optimizer trực tiếp không nguyên tử. | Validate tất cả gradient trước vòng update. |
| M2 | Medium | `Trainer.load` gọi `tai_diem_luu` (đã ghi model/optimizer) rồi mới so sánh config; thực đo config mismatch vẫn làm **8/8 parameter bị đổi** rồi raise `ValueError` (`trainer.py:161-166`; `checkpoint.py:109-117`). | State bị sửa dù load “thất bại”. | Truyền `expected_config` vào `tai_diem_luu` và validate trước khi ghi đè. |
| M3 | Medium | `rng_state=None` được lưu và load im lặng; `phuc_che_bo_sinh_ngau_nhien` trả nguyên generator (`checkpoint.py:143-151`; thực đo `info["rng_state"] is None`). | Resume không tái lập RNG nếu checkpoint thiếu/không hợp lệ. | Bắt buộc `rng_state` với checkpoint do Trainer tạo; raise nếu thiếu. |
| M4 | Medium | `max_steps` là target absolute, override config; epoch có thể vượt `config.epochs` (`checkpoint-40.json` có `epoch=39`, `epochs=1`). Resume cùng config sau khi đạt target là no-op (`trainer.py:139-145`). | Ngữ nghĩa epoch khó đọc; muốn tiếp huấn luyện phải override `max_steps` hoặc đổi config (mà config equality lại chặn đổi). | Tách `target_step` khỏi config hoặc ghi rõ `epoch` là epoch index tại điểm dừng. |
| L1 | Low | Loss nhận trọng số NaN/Inf khi gọi trực tiếp: `mat_mat_tai_tao(..., l1_weight=nan, mse_weight=1)` trả loss NaN (`losses.py:109-112,137-147`). | Không ảnh hưởng `Trainer` vì `CauHinhMatMat` chặn; ảnh hưởng API trực tiếp. | Dùng `_thuc_huu_han` cho weight. |
| L2 | Low | Config validation convert cục bộ nhưng frozen dataclass không ghi đè: `CauHinhBoToiUu(name="sgd", learning_rate="0.01")` vẫn giữ `str`, lúc step raise `UFuncTypeError` (`config.py:7-11,77-95`). | Lỗi trễ, thông điệp khó hiểu. | `object.__setattr__(self, ...)` sau validate như `HKRNetConfig`. |
| L3 | Low | `Trainer.train_step` không kiểm tra `isfinite(loss.data)` (`trainer.py:81-108`). | Pipeline chuẩn an toàn do output clip `[0,1]`; custom model có thể log `NaN` vào JSONL và cập nhật `best_loss`. | Raise `FloatingPointError` ngay sau loss nếu không finite. |
| L4 | Low | `load_state_dict` không kiểm tra finite của state và không chặn thiếu key `step`; Adam có thể reset bias correction về 0 (`optimizers.py:85-92,141`). | Checkpoint bị tamper/corrupt có thể đưa NaN vào optimizer. | Validate finite và đầy đủ key theo optimizer name. |
| L5 | Low | Mask 3D `(C,H,W)` với `C == B` bị hiểu là `(B,H,W)` và chấp nhận (`losses.py:24`); docs nói mask `(1,1,H,W)` broadcast sang `B>1` nhưng code từ chối (`losses.py:27`). Thực đo: mask 3D ambiguous accepted; mask `(1,1,H,W)` với `B=2` → `ValueError`. | Input sai có thể được tiêu hóa lặng lẽ; tài liệu không khớp API. | Chỉ nhận 2D/3D-first-channel/4D một kênh rõ ràng; sửa docs. |

Không có lỗi Critical. Các lỗi Medium trở xuống không làm tiny-overfit thất bại, nhưng H1/M2/M3/M4 cần xử lý trước khi gọi Phase 4 là “hoàn toàn reproducible”.

## 5. Kết quả kiểm thử và lệnh đã chạy

| Lệnh | Kết quả |
| --- | --- |
| `PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q -p no:cacheprovider tests/test_research_training_*.py` | `52 passed in 9.31s` |
| `PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q -p no:cacheprovider` | `310 passed, 3 subtests passed in 39.67s` |
| `PYTHONDONTWRITEBYTECODE=1 python3 -B /tmp/opencode/phase4_audit_repro.py` | Xem mục 6; chạy ngoài repo, không sửa source |
| `PYTHONDONTWRITEBYTECODE=1 python3 -B /tmp/opencode/phase4_audit_checks.py` | Xác nhận M1, L1, L2, L3(gián tiếp), L4(gián tiếp), L5 và đếm parameter; chạy ngoài repo |

Không test nào bị skip/xfail, không sửa test cũ, không bỏ qua test thất bại.

## 6. Kết quả kiểm chứng reproducibility

Thiết kế so sánh: chạy liên tục `N` steps; chạy `K` steps → `luu_diem_luu` → fresh model/optimizer/trainer → `load` → `N-K` steps. So sánh **từng bước** (loss trajectory), parameter tensors, optimizer state, RNG state, config. Dùng **equality tuyệt đối** (`np.array_equal` cho float32/state, `==` cho loss), không nới ngưỡng; `max_abs_diff` được ghi lại nhưng bằng `0.0`.

| Kịch bản | N/K | Dataset / batch / patch | Kết quả |
| --- | --- | --- | --- |
| `fixed_patch_single_sample` | 12 / 5 | 1 sample, batch 1, patch 32, `fixed_patch=True`, seed 20261125 | Params, optimizer state, RNG, loss trajectory đều exact; `max_abs_diff=0.0`; save/load exact; không còn `.tmp` |
| `random_patch_two_samples_batch2` | 10 / 4 | 2 samples, batch 2, patch 8, `fixed_patch=False`, seed 31 | Params, optimizer state, RNG (permutation + patch coordinates), loss trajectory đều exact; `max_abs_diff=0.0`; save/load exact; không còn `.tmp` |

Payload checkpoint thực đo khẳng định `dataset_manifest_fingerprint_present=false` và `dataset_fingerprint_in_metadata=false` → reproducibility chỉ được chứng minh **trong cùng manifest/config/code đã lưu**, không phải khi dữ liệu thay đổi.

Yếu tố có thể làm hai lần chạy không giống nhau:

- Đổi nội dung `samples.jsonl` hoặc file ảnh dù `CauHinhDuLieu` không đổi (H1).
- Đổi seed model/trainer/dataset, `fixed_patch`, `batch_size`, `patch_size`, loss/optimizer config.
- Không lưu/không restore `rng_state` (M3) hoặc checkpoint bị thiếu/hỏng state (L4).
- Đổi code Phase 4/NumPy/Pillow/Python giữa hai lần chạy (checkpoint không lưu version/gitsha).
- Di chuyển `data.root` hoặc `checkpoint_dir`: config equality strict sẽ chặn resume dù semantics training giữ nguyên.
- Thread/BLAS không deterministic nếu sau này thay phép toán thuần NumPy bằng backend khác; hiện không dùng backend đó.

Kết luận reproducibility: **đạt strict resume trong phạm vi đã kiểm chứng**, nhưng **không đạt mức “hoàn toàn reproducible”** do H1.

## 7. Các giới hạn chưa được kiểm chứng

- Chưa train trên dataset thật có license/consent; mọi bằng chứng là synthetic 32×32/16×16 trong bộ nhớ.
- Chưa có val loop, scheduler, early stopping; leakage giữa split chỉ được giảm nhờ Phase 2 validation, không tự kiểm tra trong Phase 4 loader.
- Chưa thử checkpoint bị tamper/corrupt optimizer state, symlink path trỏ ra ngoài `root`, manifest JSONL hỏng, duplicate `sample_id` giữa split.
- Chưa kiểm tra crash trong lúc ghi `.tmp`, concurrent writer, cross-process resume, cross-machine resume.
- Chưa pin git SHA / Python / NumPy / Pillow version trong checkpoint.
- Chưa đánh giá chất lượng phục hồi (PSNR/SSIM/MAE) hay comparative DIP/HKR-Net; tiny-overfit chỉ chứng minh engine huấn luyện được.
- Chưa kiểm chứng GPU/CPU khác, long run, full 321,892-parameter model; tiny model dùng 991 scalar parameter.

## 8. Git status trước và sau audit

Trước audit:

```
3ae6ea39425f9ca6ab42cb4e387cf210aaff4547
 M .gitignore
?? docs/research/
?? nghien_cuu/
?? kich_ban/danh_gia_giai_doan1.py
?? kich_ban/danh_gia_giai_doan2.py
?? kich_ban/danh_gia_giai_doan3.py
?? kich_ban/sinh_giai_doan2.py
?? kich_ban/kiem_tra_giai_doan2.py
?? kich_ban/luu_tru_chuan_bi_giai_doan2.py
?? kich_ban/qua_khop_rat_nho_giai_doan4.py
?? kiem_thu/test_nghien_cuu_song_phuong.py
?? kiem_thu/test_nghien_cuu_mau.py
?? kiem_thu/test_nghien_cuu_bo_du_lieu_phan_tich.py
?? kiem_thu/test_nghien_cuu_bo_du_lieu_suy_giam.py
?? kiem_thu/test_nghien_cuu_bo_du_lieu_nap.py
?? kiem_thu/test_nghien_cuu_bo_du_lieu_quy_trinh.py
?? kiem_thu/test_nghien_cuu_bo_du_lieu_chia.py
?? kiem_thu/test_nghien_cuu_bo_du_lieu_kiem_dinh.py
?? kiem_thu/test_nghien_cuu_gamma.py
?? kiem_thu/test_nghien_cuu_hkr_net.py
?? kiem_thu/test_nghien_cuu_tich_hop.py
?? kiem_thu/test_nghien_cuu_nhieu.py
?? kiem_thu/test_nghien_cuu_tham_chieu.py
?? kiem_thu/test_nghien_cuu_lam_net.py
?? kiem_thu/test_nghien_cuu_huan_luyen_diem_luu.py
?? kiem_thu/test_nghien_cuu_huan_luyen_bo_nap_du_lieu.py
?? kiem_thu/test_nghien_cuu_huan_luyen_thi_nghiem.py
?? kiem_thu/test_nghien_cuu_huan_luyen_ham_mat_mat.py
?? kiem_thu/test_nghien_cuu_huan_luyen_bo_toi_uu.py
?? kiem_thu/test_nghien_cuu_huan_luyen_bo_lay_mau_manh.py
?? kiem_thu/test_nghien_cuu_huan_luyen_bo_huan_luyen.py
```

Sau audit: HEAD không đổi; `git diff --stat` vẫn chỉ có `.gitignore` như cũ (thay đổi có từ trước audit). Không có file source/test nào bị sửa. Thay đổi duy nhất do audit là file báo cáo `docs/research/PHASE4_1_TRAINING_ENGINE_AUDIT.md` nằm trong thư mục `docs/research/` vốn đã untracked; `git status --short --untracked-files=normal` vì thế giữ nguyên dòng `?? docs/research/`. Status chi tiết tại thời điểm kết thúc audit được ghi ở cuối báo cáo này. Không commit, không push.

## 9. Kết luận

**PASS WITH WARNINGS.**

Training engine chạy đúng luồng, tất cả test Phase 4 và full regression đều pass, tiny-overfit giảm loss thật, và resume strict đã được kiểm chứng bằng equality tuyệt đối trong hai kịch bản. Tuy nhiên không thể kết luận “Phase 4 hoàn toàn reproducible” vì checkpoint chưa lưu dataset manifest fingerprint (H1), load config mismatch để lại state bị đổi (M2), RNG state có thể thiếu im lặng (M3), và ngữ nghĩa `max_steps`/`epoch` gây nhầm (M4). Các lỗi Low chủ yếu là hardening cho API gọi trực tiếp.

## 10. Điều kiện để bắt đầu Phase 5

Chỉ bắt đầu Phase 5 sau khi:

1. Xử lý ít nhất H1, M2, M3 và rà soát lại M4; ghi changelog Phase 4.1 nếu sửa code.
2. Chạy lại full suite và reproducibility script sau khi sửa; yêu cầu vẫn `310+` pass và strict resume `max_abs_diff=0.0`.
3. Có dataset thật với license/consent rõ, resource estimate, split audit; không dùng ảnh chân dung người thật khi chưa có quyền.
4. Định nghĩa metrics tự cài (PSNR/SSIM/MAE/MSE/entropy), bảng so sánh DIP/HKR-Net, artifact có seed/config/HEAD/manifest fingerprint.
5. Giữ nguyên ranh giới research opt-in: không torch/pretrained/network, không đụng CLI/UI/pipeline cũ.

## Phụ lục — status chi tiết sau audit

```
3ae6ea39425f9ca6ab42cb4e387cf210aaff4547
 .gitignore | 2 ++
 1 file changed, 2 insertions(+)
 M .gitignore
?? docs/research/
?? nghien_cuu/
?? kich_ban/danh_gia_giai_doan1.py
?? kich_ban/danh_gia_giai_doan2.py
?? kich_ban/danh_gia_giai_doan3.py
?? kich_ban/sinh_giai_doan2.py
?? kich_ban/kiem_tra_giai_doan2.py
?? kich_ban/luu_tru_chuan_bi_giai_doan2.py
?? kich_ban/qua_khop_rat_nho_giai_doan4.py
?? kiem_thu/test_nghien_cuu_song_phuong.py
?? kiem_thu/test_nghien_cuu_mau.py
?? kiem_thu/test_nghien_cuu_bo_du_lieu_phan_tich.py
?? kiem_thu/test_nghien_cuu_bo_du_lieu_suy_giam.py
?? kiem_thu/test_nghien_cuu_bo_du_lieu_nap.py
?? kiem_thu/test_nghien_cuu_bo_du_lieu_quy_trinh.py
?? kiem_thu/test_nghien_cuu_bo_du_lieu_chia.py
?? kiem_thu/test_nghien_cuu_bo_du_lieu_kiem_dinh.py
?? kiem_thu/test_nghien_cuu_gamma.py
?? kiem_thu/test_nghien_cuu_hkr_net.py
?? kiem_thu/test_nghien_cuu_tich_hop.py
?? kiem_thu/test_nghien_cuu_nhieu.py
?? kiem_thu/test_nghien_cuu_tham_chieu.py
?? kiem_thu/test_nghien_cuu_lam_net.py
?? kiem_thu/test_nghien_cuu_huan_luyen_diem_luu.py
?? kiem_thu/test_nghien_cuu_huan_luyen_bo_nap_du_lieu.py
?? kiem_thu/test_nghien_cuu_huan_luyen_thi_nghiem.py
?? kiem_thu/test_nghien_cuu_huan_luyen_ham_mat_mat.py
?? kiem_thu/test_nghien_cuu_huan_luyen_bo_toi_uu.py
?? kiem_thu/test_nghien_cuu_huan_luyen_bo_lay_mau_manh.py
?? kiem_thu/test_nghien_cuu_huan_luyen_bo_huan_luyen.py
```

`docs/research/PHASE4_1_TRAINING_ENGINE_AUDIT.md` là file mới duy nhất do audit tạo ra, nằm trong thư mục `docs/research/` đã untracked từ trước. Không có file `.tmp`, `__pycache__`, `.pytest_cache` hoặc artifact training nào được tạo thêm trong repo.
