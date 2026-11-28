# PHASE 4.2 — DATASET FINGERPRINT & CHECKPOINT INTEGRITY

## 1. High issue ban đầu

Phase 4.1 xác nhận Strict Resume khớp tuyệt đối trong 2 kịch bản (`max_abs_diff = 0.0`) nhưng checkpoint chưa lưu bất kỳ định danh dataset/config dữ liệu nào. Hệ quả: resume trong cùng manifest/config/code là đúng, nhưng có thể âm thầm tiếp tục training nếu manifest, split, preprocessing hoặc sampler config đã thay đổi.

Trạng thái audit trước khi sửa: HEAD `3ae6ea39425f9ca6ab42cb4e387cf210aaff4547`, `git diff --stat` chỉ có `.gitignore | 2 ++`, không có commit/push, không xóa/reset dữ liệu.

High issue này được coi là **đã xử lý** vì đã có kiểm thử thực tế chứng minh resume bị từ chối khi manifest thay đổi (`test_pair_dataset_flow_through_trainer_detects_manifest_change`) và khi dataset in-memory/sampler config thay đổi, trong khi resume cùng fingerprint vẫn thành công.

## 2. Thiết kế fingerprint

Module mới: `research/training/fingerprint.py:1`, `FINGERPRINT_VERSION = 1`.

Nguyên tắc chuẩn hóa (`canonical_json`/`hash_value`, `research/training/fingerprint.py:107`):

- JSON được sort key, separator tối giản, `ensure_ascii=False`, `allow_nan=False`.
- Bỏ field volatile `created_at`; timestamp tạo manifest không làm đổi fingerprint.
- Đường dẫn: `\\` → `/`, bỏ drive (`D:`), gộp `//`, bỏ `./`, và xử lý absolute path bằng cách cắt theo segment `generated` cuối cùng hoặc reduce theo `root/generated`.
- Hash không chứa `root` tuyệt đối; hai manifest dùng path tương đối thì cho fingerprint giống nhau dù repo nằm ở Windows/WSL/Linux.
- `dataset_manifest_hash` là hash nội dung manifest đã chuẩn hóa, **không phải checksum toàn bộ nội dung ảnh**.

Các field fingerprint:

| Field | Nguồn |
|---|---|
| `dataset_manifest_hash` | Toàn bộ rows của `samples.jsonl` đã canonical, trừ `created_at` |
| `dataset_version` | Chỉ các row thuộc subset đã selected |
| `split_hash` | `split` + `limit` + danh sách `sample_id` theo thứ tự selected |
| `preprocessing_config_hash` | `profile`, `operations`, `seed`, `width`, `height`, `mode`, `engine_version`, `pillow_version` từ selected rows |
| `data_config_hash` | `split`, `limit`, `require_provenance`, `metadata_filename`, `generated_dirname`, `lq_field`, `gt_field`, `mask_field`; cố tình không hash `root` |
| `sampler_config_hash` | sampler type, `patch_size`, `batch_size`, `fixed_patch`, `seed` |
| `format_version` | `1` |

`PairDataset.from_config` lưu lại toàn bộ rows, selected rows và `DataConfig` để tạo fingerprint (`research/training/data_loader.py:149`). Với dataset in-memory không có manifest, fallback hash dtype/shape/bytes của `lq`, `gt`, `mask` theo từng sample; đây là cơ chế cho synthetic dataset và không thay thế manifest hash.

## 3. Metadata checkpoint mới

`save_checkpoint` nhận thêm `integrity: Optional[Dict[str, Any]] = None` (`research/training/checkpoint.py:76`). Payload có key mới `integrity`; top-level `format` và `version` vẫn giữ nguyên (`hkr-phase4-checkpoint`, `1`) để không phá checkpoint cũ.

Ví dụ từ tiny-overfit chạy ở temp path:

```json
{
  "format_version": 1,
  "dataset_kind": "SyntheticOverfitDataset",
  "dataset_manifest_hash": "7856287817d715cf702ef214cd70945fd1dd8eecd1cd8e4404bc0c6664f2d4ec",
  "dataset_version": "7856287817d715cf702ef214cd70945fd1dd8eecd1cd8e4404bc0c6664f2d4ec",
  "split_hash": "a04d28072800110fee83964da617c4c60190bc9e0fe87badcf2356f4aaff6a06",
  "preprocessing_config_hash": "4040dc74b0dae7ef020dd9e98752e079476578c04cfb6b34ed0d8eb5cd4e81a9",
  "data_config_hash": "a6e3aca463ad5ea8fe9186ddfb23cde81be17bd374895a185bd675b81f812c9b",
  "sample_count": 1,
  "split": "train",
  "metadata_filename": "metadata/samples.jsonl",
  "sampler_config_hash": "4060a8071ab42a55afc8d752f077e6ae7c4835b23a3b228a9c55c3dd6247423a"
}
```

`Trainer.save_checkpoint` luôn gọi `build_training_fingerprint(dataset, config, sampler=self.sampler)` (`research/training/trainer.py:60`). `load_checkpoint` trả thêm `integrity` và `integrity_status`.

## 4. Chính sách resume và compatibility

`load_checkpoint` nhận `expected_integrity` và `integrity_policy` (`research/training/checkpoint.py:129`); kiểm tra được thực hiện **trước khi ghi đè parameter**. `Trainer.load` mặc định `integrity_policy="strict"` (`research/training/trainer.py:166`).

| Policy | Hành vi |
|---|---|
| `strict` (mặc định) | Thiếu metadata, sai `format_version` hoặc mismatch → `CheckpointIntegrityError`; không mutate parameter |
| `legacy` | Thiếu metadata → `RuntimeWarning` `CHECKPOINT_INTEGRITY_MISSING` rồi tiếp tục; mismatch/version vẫn là lỗi |
| `warn` | Thiếu/mismatch/version → `RuntimeWarning` rồi tiếp tục; dùng khi người dùng cố ý override |
| `ignore` | Bỏ qua kiểm tra |

Phân biệt rõ bằng `CheckpointIntegrityError.reason` (`missing`, `version`, `mismatch`) hoặc mã warning tương ứng. Checkpoint cũ không có key `integrity` vẫn đọc được qua `load_checkpoint(path, model=..., optimizer=...)` như trước, hoặc qua `Trainer.load(path, integrity_policy="legacy")` với warning tường minh. Không tự động ghi đè checkpoint cũ.

## 5. Các file thay đổi

| File | Thay đổi |
|---|---|
| `research/training/fingerprint.py` | Mới: canonicalization, path normalize, hash functions, `build_training_fingerprint` |
| `research/training/data_loader.py` | `PairDataset` lưu manifest rows/selected rows/config, thêm `fingerprint()` |
| `research/training/checkpoint.py` | Thêm `integrity` payload, `CheckpointIntegrityError`, policy check trước restore, trả `integrity_status` |
| `research/training/trainer.py` | Save fingerprint vào checkpoint; load truyền expected fingerprint theo policy |
| `research/training/__init__.py` | Export `CheckpointIntegrityError`, `build_training_fingerprint` |
| `tests/test_research_training_fingerprint.py` | Mới: 11 test cho fingerprint, mismatch, legacy, strict resume |
| `docs/research/PHASE4_2_DATASET_FINGERPRINT.md` | Báo cáo này |

Không sửa source HKR-Net, không sửa test cũ, không thêm PyTorch/pretrained/network, không xóa/ghi đè dataset/checkpoint/thí nghiệm, không commit/push.

## 6. Test cases và kết quả

`tests/test_research_training_fingerprint.py` — `11 passed`:

1. `canonical_json` bỏ thứ tự key và field `created_at`.
2. Path normalize ổn định giữa `\\`, `/`, `./`, absolute path có `generated`, drive `D:`.
3. Cùng manifest cho cùng fingerprint; đổi thứ tự key không đổi; đổi `source_id` làm `dataset_manifest_hash` đổi.
4. Đổi split làm `split_hash` đổi; đổi `profile`/`operations` làm `preprocessing_config_hash` đổi.
5. Resume cùng fingerprint: `integrity_status=ok`, payload integrity khớp `build_training_fingerprint`.
6. Dataset khác fingerprint: `CheckpointIntegrityError.reason=mismatch`, parameter replica không bị mutate.
7. Đổi `patch_size` trong sampler config → mismatch bị từ chối.
8. Checkpoint cũ thiếu integrity: strict báo `missing`; `legacy` cảnh báo rồi restore đúng state.
9. Đường đi thật `PairDataset → Trainer → checkpoint → resume`: cùng manifest OK, đổi manifest bị từ chối.
10. Save/load trọn vẹn: parameters, optimizer state, RNG, history, step/epoch và integrity đều được giữ.
11. Strict Resume regression với integrity: params/optimizer/RNG/loss trajectory khớp chính xác.

Regression:

```text
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q -p no:cacheprovider tests/test_research_training_fingerprint.py
11 passed in 1.62s

PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q -p no:cacheprovider tests/test_research_training_*.py
63 passed in 4.72s

PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q -p no:cacheprovider
321 passed, 3 subtests passed in 20.53s
```

## 7. Strict Resume regression

Script ngoài repo `/tmp/opencode/phase4_audit_repro.py` được chạy lại sau khi đổi code:

- `fixed_patch_single_sample`: `12` steps, split tại `5`; params/optimizer/RNG/after-load/loss trajectory `exact=true`, `max_abs_diff=0.0`.
- `random_patch_two_samples_batch2`: `10` steps, split tại `4`; cùng kết quả `exact=true`, `max_abs_diff=0.0`.
- Payload mới có key `integrity`. Bool `dataset_manifest_fingerprint_present=false` trong script cũ chỉ vì script tìm tên key cũ, không phải fingerprint mới; nội dung `integrity` được test trực tiếp ở mục 6.

Tiny-overfit chạy ở temp path, không ghi đè artifact cũ:

```text
PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/phase4_tiny_overfit.py \
  --output-root /tmp/opencode/phase4_2_tiny \
  --report /tmp/opencode/phase4_2_tiny_overfit.json

Steps: 40
Loss: 0.690494 -> 0.363186
Parameters changed: True
Checkpoints: 4
Resume exact: True
```

## 8. Git status

Trước và sau đều HEAD `3ae6ea39425f9ca6ab42cb4e387cf210aaff4547`; `git diff --stat` vẫn chỉ:

```text
 .gitignore | 2 ++
 1 file changed, 2 insertions(+)
```

`git status --short --untracked-files=normal` sau Phase 4.2:

```text
 M .gitignore
?? docs/research/
?? research/
?? scripts/benchmark_phase1.py
?? scripts/benchmark_phase2.py
?? scripts/benchmark_phase3.py
?? scripts/phase2_generate.py
?? scripts/phase2_inspect.py
?? scripts/phase2_prepare_storage.py
?? scripts/phase4_tiny_overfit.py
?? tests/test_research_bilateral.py
?? tests/test_research_color.py
?? tests/test_research_dataset_analysis.py
?? tests/test_research_dataset_degradation.py
?? tests/test_research_dataset_ingest.py
?? tests/test_research_dataset_pipeline.py
?? tests/test_research_dataset_split.py
?? tests/test_research_dataset_validation.py
?? tests/test_research_gamma.py
?? tests/test_research_hkr_net.py
?? tests/test_research_integration.py
?? tests/test_research_noise.py
?? tests/test_research_reference.py
?? tests/test_research_sharpen.py
?? tests/test_research_training_checkpoint.py
?? tests/test_research_training_data_loader.py
?? tests/test_research_training_experiment.py
?? tests/test_research_training_fingerprint.py
?? tests/test_research_training_losses.py
?? tests/test_research_training_optimizers.py
?? tests/test_research_training_patch_sampler.py
?? tests/test_research_training_trainer.py
```

Các file mới của Phase 4.2 nằm trong các thư mục untracked ở trên: `research/training/fingerprint.py`, `tests/test_research_training_fingerprint.py`, `docs/research/PHASE4_2_DATASET_FINGERPRINT.md`.

## 9. Những giới hạn còn lại

- Manifest hash không phải checksum ảnh; nếu file ảnh đổi bytes nhưng manifest row giữ nguyên thì fingerprint không đổi.
- `created_at` bị loại cố tình; hai manifest chỉ khác timestamp nhưng các field nội dung khác không đổi thì vẫn cùng fingerprint.
- Absolute path được chuẩn hóa theo segment `generated` hoặc `root/generated`; nên giữ filename tương đối trong manifest và tránh custom generated dirname lạ.
- Checkpoint cũ cần `integrity_policy="legacy"` hoặc `"warn"` để load qua `Trainer.load`; mặc định là `strict`.
- Generic in-memory fingerprint hash bytes của từng sample; có thể tốn CPU với dataset lớn, nên dùng `PairDataset` cho Manifest thật.
- Các warning khác của Phase 4.1 (M1–M4, L1–L5) nằm ngoài phạm vi Phase 4.2 và chưa xử lý; đặc biệt config mismatch trong `Trainer.load` vẫn được kiểm tra sau khi `load_checkpoint` đọc state.

## 10. Kết luận

**PASS WITH WARNINGS.**

High issue “checkpoint chưa lưu dataset manifest fingerprint” đã được xử lý và chứng minh bằng test thực tế: resume cùng fingerprint thành công, resume khác manifest/dataset/sampler bị từ chối trước khi mutate parameter, checkpoint cũ có compatibility policy rõ ràng. Strict Resume và tiny-overfit vẫn đạt. Cảnh báo còn lại là các giới hạn đã nêu ở mục 9; không có Critical issue mới, không commit/push.
