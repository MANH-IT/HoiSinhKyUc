# Phase 4 — Training engine (KRMLS)

Phiên bản: 2026-11-27. Trạng thái: **đã xong engine + tiny-overfit synthetic**. HEAD cơ sở: `3ae6ea3`; các file Phase 4 đang ở working tree, chưa commit.

## 1. Phạm vi

Đã làm:

- Config training có seed và serialize được.
- Loss reconstruction L1/MSE và loss theo mask damage/intact.
- SGD (có momentum) và Adam (bias correction, decoupled weight decay).
- Data loader đọc metadata Phase 2, kiểm tra provenance/path/file/dimension/mask.
- Patch sampler lấy cùng tọa độ cho LQ/GT/mask, chế độ random có seed hoặc centre-crop cố định.
- Trainer CPU với gradient clipping, logging JSONL, checkpoint/resume.
- Tiny-overfit synthetic có artifact và kiểm chứng resume.

Không làm trong phase này:

- Không train trên ảnh cá nhân hoặc dataset thật chưa duyệt license/consent.
- Không dùng torch/CUDA, pretrained weight, network call.
- Không sửa `nghien_cuu/mo_hinh/hkr_net/` và không đụng pipeline/CLI/UI cũ.
- Không có LR scheduler, validation loop, early stopping, đánh giá PSNR/SSIM chất lượng; các mục này thuộc phase sau.

## 2. Module

| File | Vai trò |
| --- | --- |
| `nghien_cuu/huan_luyen/cau_hinh.py` | `CauHinhMatMat`, `CauHinhBoToiUu`, `CauHinhDuLieu`, `CauHinhHuanLuyen`; validate + `to_dict`/`from_dict` |
| `nghien_cuu/huan_luyen/ham_mat_mat.py` | `mat_mat_l1`, `mat_mat_mse`, `mat_mat_tai_tao`, `mat_mat_tai_tao_nhan_biet_mat_na`, `chuan_hoa_mat_na` |
| `nghien_cuu/huan_luyen/cac_bo_toi_uu.py` | `Optimizer`, `SGD`, `Adam`, `dung_bo_toi_uu`, `chuan_hoa_dao_ham_toan_cuc`, `kep_chuan_hoa_dao_ham` |
| `nghien_cuu/huan_luyen/bo_nap_du_lieu.py` | `BoDuLieuCap.from_config`, provenance + path safety + corrupt/empty/mismatch checks |
| `nghien_cuu/huan_luyen/bo_lay_mau_manh.py` | `BoLayMauManh`, `sang_nchw`, `gom_cac_manh`; crop căn chỉnh LQ/GT/mask |
| `nghien_cuu/huan_luyen/diem_luu.py` | `luu_diem_luu`, `tai_diem_luu`, `phuc_che_bo_sinh_ngau_nhien`, `diem_luu_moi_nhat`; JSON atomic |
| `nghien_cuu/huan_luyen/bo_huan_luyen.py` | `Trainer`, `BoGhiLogChiSoDo`; vòng lặp train, log, checkpoint |
| `nghien_cuu/huan_luyen/thi_nghiem.py` | `chay_qua_khop_rat_nho`, synthetic fixture và báo cáo acceptance |
| `kich_ban/qua_khop_rat_nho_giai_doan4.py` | CLI tái lập thí nghiệm và ghi artifact |

## 3. Dữ liệu và mask

- Metadata đọc từ `<root>/metadata/samples.jsonl`, lọc theo `split`, file nằm dưới `<root>/generated/` theo `clean_filename`, `degraded_filename`, `mask_filename`.
- Path tuyệt đối hoặc chứa `..` bị từ chối. File thiếu/hỏng, kích thước LQ/GT/mask lệch, mask không nhị phân `0/255` đều bị từ chối.
- `require_provenance=True` mặc định: mỗi sample phải có `license` và `consent` khác rỗng.
- Quy ước mask kế thừa Phase 2: `0` = nguyên vẹn, `255` = hư; `chuan_hoa_mat_na` chia `255` cho mask uint8, giữ nguyên float đã nằm trong `[0, 1]`.
- `BoLayMauManh` trả về `float32`, NCHW, đã chia `255`; mask `(1, 1, H, W)` được broadcast sang `(N, C, H, W)` trong loss.

## 4. Loss và optimizer

- `L1 = mean(|prediction - target|)`, `MSE = mean((prediction - target)^2)`.
- `mat_mat_tai_tao = alpha * L1 + beta * MSE`, với `alpha + beta > 0`.
- `mat_mat_tai_tao_nhan_biet_mat_na = masked_weight * mean(loss[pixel hư]) + unmasked_weight * mean(loss[pixel nguyên vẹn])`.
- Nếu một vùng rỗng (mask toàn `0` hoặc toàn `1`) và trọng số tương ứng lớn hơn `0`, loss dùng toàn ảnh cho vùng đó và gắn cờ `mask_fallback` để không có gradient bằng 0 hàng loạt.
- Gradient của loss được tính tay bằng custom `Tensor` node vì Tensor Phase 3 chưa có `pow`/`abs`/`div`.
- SGD: `v <- momentum*v + grad`, `theta <- theta - lr*(theta*weight_decay + v)`; Adam: `m/v` bias-corrected, `theta <- theta - lr*decay*theta - lr*m_hat/(sqrt(v_hat)+eps)`.
- `kep_chuan_hoa_dao_ham` scaling theo global L2 norm, trả về norm trước clip; `chuan_hoa_dao_ham_toan_cuc` vẫn log được ngay cả khi không clip.

## 5. Checkpoint và resume

`luu_diem_luu` ghi JSON nguyên tử qua file `.tmp` rồi `os.replace`. Nội dung:

- `format = "hkr-phase4-checkpoint"`, `version = 1`, `created_at`, `config`, `cau_hinh_mo_hinh`, `epoch`, `step`.
- `parameters`: danh sách `{index, shape, data}` theo đúng thứ tự `model.parameters()`.
- `optimizer`: state dict của SGD/Adam, kèm `version`, `name`, `config`.
- `rng_state`: state của `np.random.Generator`, `history`, `metadata`.

`tai_diem_luu` kiểm tra format/version/model config/số lượng và shape parameter/state optimizer trước khi ghi đè parameter. `Trainer.load` bổ sung kiểm tra config, khôi phục RNG, epoch/step/history. Checkpoint nằm ở `research_data/phase4/checkpoints/` (đã nằm trong `.gitignore`).

## 6. Bằng chứng tiny-overfit

Lệnh tái lập:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B kich_ban/qua_khop_rat_nho_giai_doan4.py \
  --output-root research_data/phase4 \
  --report docs/research/qua_khop_rat_nho_giai_doan4.json \
  --steps 40
```

Artifact: `docs/research/qua_khop_rat_nho_giai_doan4.json`. Kết quả:

| Chỉ số | Giá trị |
| --- | ---: |
| Nguồn | synthetic, `personal_data=false`, seed `20261125` |
| Model | HKR-Net mask-aware, `991` parameters |
| Steps | `40`, patch `32×32` cố định, Adam lr `0.02`, clip `1.0` |
| Loss đầu → cuối | `0.6904939413` → `0.3631863296` |
| Best loss | `0.3609512448` |
| Parameters đổi | `true` |
| Gradient hữu hạn | `true` |
| Checkpoints | `checkpoint-10.json`, `checkpoint-20.json`, `checkpoint-30.json`, `checkpoint-40.json` |
| Resume parameter khớp chính xác | `true` |
| Cùng một step sau resume khớp loss | `true` |

Regression: `PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q -p no:cacheprovider` → **310 passed, 3 subtests passed**.

## 7. Hạn chế đã biết

- Tiny-overfit chỉ chứng minh engine huấn luyện được; không phải bằng chứng phục hồi ảnh thật hay vượt baseline.
- Output của HKR-Net vẫn `clip(..., 0, 1)` như Phase 3 nên gradient có thể bằng `0` ở giá trị biên `0`/`1`.
- Chưa có validation split chạy trong trainer; `BoDuLieuCap` đọc `split` nhưng trainer chỉ train split được cấu hình.
- Chưa có scheduler/early stopping; `max_steps` là target tuyệt đối và có thể vượt số sample trong một epoch bằng cách lặp qua nhiều epoch.
- Checkpoint do dự án tự train, không phải weight pretrained; không được nạp vào pipeline inference cũ.
