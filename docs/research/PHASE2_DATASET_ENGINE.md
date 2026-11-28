# Phase 2 — Dataset & Synthetic Degradation Engine

## 1. Dataset architecture

Phase 2 chỉ xây **engine**. Đến thời điểm này:

- Đã có: loader, manifest, split, degradation primitives, composed pipeline, validation, visual inspection, quality statistics, benchmark.
- **Chưa có** dataset thực được build từ ảnh liệt sĩ/ảnh cá nhân.
- **Chưa có** training. Không model, không weight, không download.

Cấu trúc code:

| Module | Vai trò |
|---|---|
| `research/datasets/config.py` | Engine version, profile ranges, seed derivation, storage dirs |
| `research/datasets/ingest.py` | Scan/load ảnh, corrupt/empty/duplicate/collision checks, source manifest |
| `research/datasets/manifest.py` | JSON/JSONL IO, sample metadata schema, timestamp |
| `research/datasets/split.py` | Split theo `source_id`, seed, ratio proposal, leakage guard |
| `research/datasets/degradation.py` | Noise, blur, scratches, missing mask, fading, JPEG, resolution |
| `research/datasets/pipeline.py` | Sampling params, random order, compose, generate pair/dataset |
| `research/datasets/validation.py` | Validate manifest, metadata, pair, mask, split, seed |
| `research/datasets/analysis.py` | Synthetic degradation statistics |
| `research/datasets/visualization.py` | Clean/degraded/mask comparison sheet |

Engine tái sử dụng Phase 1 thay vì copy:

- `research.dip._common`: `validate`, `to_float_levels`, `from_levels`.
- `research.dip.filters`: `gaussian_kernel`, `blur_levels`.
- `research.dip.gamma`: `gamma_correct`.
- Không dùng `bilateral_filter` hay `unsharp_mask` làm degradation vì chúng là restoration primitives.

## 2. Data sources

Nguồn ảnh chỉ được phép là:

- Ảnh do người dùng tự cung cấp có quyền sử dụng rõ.
- Dataset có nguồn và điều khoản sử dụng được kiểm tra trước khi đưa vào manifest.

Loader không tải ảnh từ mạng, không thu thập ảnh liệt sĩ, không đọc `data/face_dataset/` làm GT research khi chưa có license/consent audit.

Mỗi source entry ghi:

- `source_id`, `relative_path`, `source_path`
- `dataset_source`, `license`, `consent`
- `width`, `height`, `mode`, `format`
- `sha256`, `bytes`
- `issues`, `valid`

Nếu `license` hoặc `consent` là `unknown`, validation phát warning `provenance_unknown`. Ảnh synthetic trong benchmark được ghi rõ là `benchmark-synthetic`, không phải ảnh lịch sử thật.

## 3. Dataset split

Split luôn theo **ảnh gốc** (`source_id`), không theo patch. Cùng một ảnh gốc không thể nằm ở hai split. Seed được ghi trong `splits/split_manifest.json`.

Tỷ lệ không cố định cứng; engine đề xuất theo số ảnh nguồn:

| Số ảnh nguồn | Train / Val / Test | Ghi chú |
|---:|---|---|
| `< 3` | từ chối | Không đủ để tạo 3 split |
| `3..9` | `0.60 / 0.20 / 0.20` | Dataset nhỏ, độ biến động cao |
| `10..49` | `0.70 / 0.15 / 0.15` | Dataset trung bình |
| `>= 50` | `0.80 / 0.10 / 0.10` | Dataset đủ lớn hơn |

Có thể override bằng `--split-ratios` dạng JSON. `allocate_counts` đảm bảo tổng số ảnh đúng bằng `count`, không âm và không vượt quá số source.

## 4. Degradation models

Ký hiệu `I` là ảnh sạch, làm việc ở level `0..255` cho `uint8` và `0..1` cho `float`.

### A. Gaussian noise

```text
I_noisy = clip(I + ε),  ε ~ N(0, sigma²)
```

- `sigma` tính theo cấp 8-bit, seed-controlled bằng `np.random.default_rng`.
- `sigma = 0` trả bản copy.

### B. Gaussian blur

```text
I_blur = G_sigma * I
```

- Dùng lại `research.dip.filters.blur_levels` và `gaussian_kernel`.
- `radius = max(1, ceil(3 * sigma))` được ghi vào metadata để tái lập.

### C. Scratches

- Ngẫu nhiên line scratches: vị trí, góc, chiều dài, độ dày, cường độ và dấu sáng/tối đều do seed quyết định.
- `length_range` là tỷ lệ theo `min(H, W)`; pixel thực được ghi trong `details`.
- Mask scratches là binary `0/255`, không phải intensity map.

### D. Missing regions / masks

- Mỗi vùng là polygon không đều được tạo từ bán kính tương đương diện tích và nhiễu bán kính theo `irregularity`.
- `count`, `area_range`, `irregularity_range`, `fill_level` được ghi rõ.
- Mask semantics: `0 = intact`, `255 = damaged`.
- `apply_missing_mask` trộn ảnh gốc và fill level theo `alpha = mask / 255`.

### E. Fading / contrast

```text
I_1 = (I - 127.5) * contrast + 127.5
I_2 = I_1 * brightness
I_3 = (I_2 / 255) ^ gamma
```

Bước gamma dùng lại `research.dip.gamma.gamma_correct` theo convention forward gamma của Phase 1. Không dùng inverse gamma của `src/preprocessing.py`.

### F. JPEG compression

- Dùng Pillow `Image.save(format="JPEG", quality=..., subsampling=...)`.
- Không dùng OpenCV, không dùng model.
- Kết quả phụ thuộc phiên bản Pillow/libjpeg; `pillow_version` được ghi trong metadata.

### G. Resolution degradation

```text
I_down = resize(I, (round(W*s), round(H*s)), down_filter)
I_out  = resize(I_down, (W, H), up_filter)
```

- `0 < scale <= 1`, output luôn cùng kích thước input.
- Đây là resolution loss tổng quát; KHÔNG tự động trở thành super-resolution training pair.

## 5. Parameter ranges

Ba profile được định nghĩa trong `research/datasets/config.py`. Đây là synthetic profiles, không phải phân loại ảnh lịch sử thực tế.

| Operation | Mild | Moderate | Severe |
|---|---|---|---|
| Noise sigma | 2..6 | 6..14 | 14..28 |
| Blur sigma | 0.4..1.0 | 1.0..2.2 | 2.2..4.0 |
| Scratch count | 0..2 | 0..4 | 1..7 |
| Scratch width | 1..1 | 1..2 | 1..3 |
| Scratch length fraction | 0.02..0.10 | 0.04..0.20 | 0.08..0.35 |
| Scratch intensity | 8..25 | 25..60 | 50..100 |
| Missing count | 0..1 | 0..2 | 1..4 |
| Missing area fraction | 0.0005..0.004 | 0.002..0.015 | 0.010..0.050 |
| Irregularity | 0.30..0.60 | 0.40..0.75 | 0.55..0.90 |
| Missing fill level | 200..255 | 160..255 | 120..255 |
| Brightness | 0.92..1.05 | 0.82..1.08 | 0.70..1.10 |
| Contrast | 0.85..1.00 | 0.65..0.95 | 0.40..0.80 |
| Gamma | 0.95..1.15 | 0.90..1.35 | 0.80..1.60 |
| JPEG quality | 85..95 | 60..85 | 25..60 |
| Resolution scale | 0.80..0.95 | 0.55..0.80 | 0.30..0.55 |

Xác suất áp dụng cũng nằm trong profile, từ `0.15` đến `0.90` tùy operation. Không phải ảnh nào cũng nhận mọi degradation. Thứ tự được shuffle cho các op không phải JPEG; JPEG luôn đứng cuối để mô phỏng bước lưu file.

## 6. Reproducibility

Seed không dùng global RNG.

```text
sample_seed = SHA256(base_seed : "sample" : source_index)[:8]
op_seed     = SHA256(sample_seed : op_name : op_index)[:8]
```

Mỗi sample metadata chứa:

- `sample_id`, `source_id`, `dataset_source`, `source_filename`
- `license`, `consent`
- `width`, `height`, `mode`
- `seed`, `profile`, `split`
- `operations`: tên, params, `seed_index`, `seed`, details nếu có
- `clean_filename`, `degraded_filename`, `mask_filename`
- `sha256_clean`, `sha256_degraded`, `sha256_mask`
- `engine_version`, `pillow_version`, `created_at`

Không ghi thông tin cá nhân không cần thiết. Khi source image còn, sample có thể tái tạo từ metadata + profile + seed + engine version.

## 7. Storage

Cấu trúc do `scripts/phase2_prepare_storage.py` tạo:

```text
research_data/
    source/
    generated/
        clean/
        degraded/
        masks/
        inspection/
    manifests/
    splits/
    metadata/
    reports/
```

`research_data/` đã được thêm vào `.gitignore`. Không commit ảnh cá nhân hay dataset có quyền hạn chế. Clean/degraded được lưu PNG để tránh nén lại ngoài degradation JPEG đã mô phỏng.

Lệnh chuẩn bị:

```bash
python3 scripts/phase2_prepare_storage.py --root research_data
```

Lệnh sinh dataset từ ảnh người dùng cung cấp:

```bash
python3 scripts/phase2_generate.py \
  --source-dir research_data/source \
  --output-root research_data \
  --profile moderate \
  --seed 20261125 \
  --split train \
  --limit 8 \
  --license "<license>" \
  --consent "<consent>"
```

Lệnh kiểm tra trực quan:

```bash
python3 scripts/phase2_inspect.py --output-root research_data --limit 8
```

## 8. Validation

`validate_dataset(output_root)` trả `{ok, errors, warnings, checks}` và kiểm tra:

- Source manifest fields, duplicate `source_id`, duplicate path, file tồn tại.
- Sample metadata fields, duplicate `sample_id`.
- Profile tồn tại, operation hợp lệ, params nằm trong range.
- `op.seed == derive_seed(sample.seed, op.name, op.seed_index)`.
- File clean/degraded tồn tại, đọc được, đúng shape/channels/dtype/range.
- Mask cùng kích thước, `uint8`, `0/255`; giá trị trung gian chỉ là warning.
- Split không leakage, sample split khớp `split_index`.

Validation là gate trước Phase 3; nghiệm thu bằng test và benchmark đều có `validation_ok = true`.

## 9. Tests

Lệnh đã chạy:

```bash
python3 -m pytest -q
```

Kết quả: `243 passed in 6.48s`.

- 157 test cũ Phase 0.
- 43 test Phase 1.
- 43 test Phase 2.

File test Phase 2:

- `tests/test_research_dataset_ingest.py`
- `tests/test_research_dataset_split.py`
- `tests/test_research_dataset_degradation.py`
- `tests/test_research_dataset_pipeline.py`
- `tests/test_research_dataset_validation.py`
- `tests/test_research_dataset_analysis.py`

Test dùng `tempfile` và ảnh synthetic tự tạo. Không mock phép toán degradation; kiểm tra output thật, seed thật, file thật.

## 10. Benchmark

Lệnh tái tạo:

```bash
python3 scripts/benchmark_phase2.py \
  --output docs/research/phase2_benchmark.json \
  --repeat 3
```

Artifact: `docs/research/phase2_benchmark.json`. Môi trường: Python `3.14.6`, NumPy `2.5.4`, Pillow `13.0.0`, 12 CPU, seed `20261125`, 12 ảnh synthetic `128×128`, median 3 lần.

| Hạng mục | Median |
|---|---:|
| Ingest 12 ảnh | 12.5827 ms |
| Split | 0.0484 ms |
| Gaussian noise | 0.9535 ms |
| Gaussian blur | 4.2327 ms |
| Scratches | 2.6391 ms |
| Missing mask | 1.0989 ms |
| Fading | 3.6429 ms |
| JPEG | 1.0918 ms |
| Resolution | 1.0722 ms |
| Composed moderate | 12.8715 ms |
| 1 pair | 22.8211 ms |
| 4 pairs | 62.4137 ms |
| Validation | 8.3176 ms |
| Analysis | 1.9404 ms |
| Peak memory khi generate 1 pair severe | 2.772 MiB |

Benchmark chỉ đo engine trên synthetic data trong temp; không phải số liệu chất lượng phục chế và không thay `BASELINE.md`.

## 11. Limitations

- Chưa có dataset thực; engine chưa được chạy trên ảnh có license đã duyệt.
- Profiles là giả định synthetic, chưa có nghiên cứu đối chiếu với ảnh lịch sử thật.
- JPEG có thể khác giữa Pillow/libjpeg versions; đã ghi `pillow_version`.
- Dataset nhỏ có split tỷ lệ đề xuất nhưng độ biến động cao.
- Scratches/missing masks là mô hình đơn giản; không mô phỏng được mọi cơ chế hư hại vật lý.
- Chưa có PSNR/SSIM/MAE tự cài; Phase 2 không tuyên bố chất lượng restoration.
- Chưa patch-level loader, chưa streaming dataset class cho training.
- Không có torch/CUDA trong môi trường research; Phase 3 cần quyết định hạ tầng trước khi train.

## 12. Future work

1. Nhận dataset có license/consent rõ từ người dùng, chạy `phase2_generate.py` với giới hạn nhỏ trước.
2. Review `provenance_unknown` và loại bỏ duplicate trước khi training.
3. Implement patch extraction có seed nhưng split vẫn theo source image.
4. Implement metrics tự cài PSNR/SSIM/MAE/MSE/entropy ở Phase evaluation.
5. Quyết định Phase 3: cài torch trong venv research riêng hay huấn luyện CPU tiny.
6. Nếu cần motion blur/dust realism cao hơn, nghiên cứu riêng từ tài liệu có trích dẫn trước khi mở rộng profile.
7. Giữ `research_data/` ngoài Git; chỉ commit manifest/schema/doc/artifact benchmark nhỏ.
