# Phase 3 — HKR-Net từ ngẫu nhiên

## 1. Research motivation

Mục tiêu của Phase 3 là tạo một nền tảng phục hồi ảnh chân dung lịch sử **do dự án tự định nghĩa và tự khởi tạo**, không model zoo, không pretrained weight, không tải dataset. Phase này chỉ thiết kế, triển khai và kiểm chứng hoạt động của kiến trúc; **không training** và không tuyên bố chất lượng phục hồi.

Môi trường đã kiểm tra:

| Hạng mục | Kết quả thực tế |
|---|---|
| Python | `3.14.6` |
| NumPy | `2.5.4` |
| torch | `find_spec("torch") = None` |
| torchvision | `find_spec("torchvision") = None` |
| CUDA runtime qua PyTorch | Không tồn tại vì torch chưa cài |
| `nvidia-smi` | `NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, 610.62` |
| CPU | 12 logical CPUs |

Vì torch không có và Phase 3 không cho phép tự thêm dependency lớn, HKR-Net được triển khai bằng **NumPy thuần với autograd tối giản**. Đây là lợi thế cho yêu cầu "from scratch": mọi phép convolution, backward, khởi tạo và forward pass đều do code trong repo định nghĩa. GPU vật lý có thật nhưng không được dùng trong phase này vì không có runtime PyTorch.

## 2. Problem formulation

Đầu vào là ảnh suy giảm `I_in ∈ [0,1]^(B×3×H×W)`, RGB, NCHW. Đầu ra là ảnh phục hồi cùng kích thước:

```text
I_out = clip(I_in + s · F(I_in; θ), 0, 1)
```

Trong đó:

- `F` là phần residual do mạng dự đoán.
- `s = residual_scale`, mặc định `1.0`.
- `θ` khởi tạo ngẫu nhiên từ seed, không có weight ngoài.
- `clip` giúp output luôn nằm trong khoảng hợp lệ của ảnh.

Residual learning được chọn vì:

- Với input đã gần đúng, mạng chỉ cần học phần hiệu chỉnh, không học lại toàn bộ ảnh.
- Gradient ban đầu tập trung vào sai lệch thay vì tái tạo nền.
- Identity mapping là baseline mặc định an toàn trước khi training.

Mask-aware được chuẩn bị dưới dạng config `mask_aware=True`. Khi bật, model nhận thêm mask `B×1×H×W`, nối vào input để shallow convolution có 4 kênh. Phase 3 chỉ kiểm chứng forward path này; chưa huấn luyện cơ chế mask.

## 3. Architecture overview

HKR-Net Phase 3 là **compact residual U-Net with bottleneck spatial attention**. Đây không phải bản copy đổi tên của U-Net, HKR-Net, GFPGAN hay Real-ESRGAN; đây là tổ hợp tối giản được chọn từ các hướng đã so sánh ở mục 10.

```text
RGB [B,3,H,W]
      │
      ▼
Shallow Conv-ReLU [B,C,H,W] ─────────────── skip0
      │
      ▼
Encoder0: stride-2 Conv + KhoiPhanDu [B,2C,H/2,W/2] ─ skip1
      │
      ▼
Encoder1: stride-2 Conv + KhoiPhanDu [B,4C,H/4,W/4]
      │
      ▼
Bottleneck ResidualBlocks [B,4C,H/4,W/4]
      │
      ▼
Spatial Attention [B,4C,H/4,W/4]
      │
      ▼
Nearest interp → concat(skip1) → Decoder Conv + KhoiPhanDu [B,2C,H/2,W/2]
      │
      ▼
Nearest interp → concat(skip0) → Decoder Conv + KhoiPhanDu [B,C,H,W]
      │
      ▼
Head Conv [B,3,H,W] → residual_scale → I_in + residual → clip → I_out
```

Config mặc định:

| Tham số | Giá trị |
|---|---|
| `base_channels` | 16 |
| `levels` | 2 |
| `encoder_blocks` | `(1, 1)` |
| `decoder_blocks` | `(1, 1)` |
| `bottleneck_blocks` | 2 |
| `use_attention` | `True` |
| `mask_aware` | `False` |
| `kernel_size` | 3 |
| `residual_scale` | 1.0 |
| `seed` | 20261125 |
| Input channels | 3 hoặc 4 nếu mask-aware |
| Output channels | 3 |

Số channel theo level là `16, 32, 64`. Có thể đổi `base_channels`, số block, số level, kernel size, attention và mask-aware qua `HKRNetConfig`.

## 4. Sơ đồ luồng dữ liệu và shape

| Giai đoạn | Shape ví dụ với input `1×3×64×64` |
|---|---|
| Input RGB | `(1, 3, 64, 64)` |
| Shallow | `(1, 16, 64, 64)` |
| Encoder 0 | `(1, 32, 32, 32)` |
| Encoder 1 | `(1, 64, 16, 16)` |
| Bottleneck + attention | `(1, 64, 16, 16)` |
| Decoder 1 sau concat skip | `(1, 96, 32, 32)` → `(1, 32, 32, 32)` |
| Decoder 0 sau concat skip | `(1, 48, 64, 64)` → `(1, 16, 64, 64)` |
| Head | `(1, 3, 64, 64)` |
| Output | `(1, 3, 64, 64)` |

Upsample dùng nearest-neighbor interpolation có backward bằng scatter-add. Vì interpolation lấy target shape trực tiếp từ skip, model xử lý được chiều cao/rộng lẻ mà không cần hardcode kích thước. Các shape đã test gồm `32×32`, `24×40`, `16×16`, batch size 2.

## 5. Giải thích từng module

### `nghien_cuu/mo_hinh/hkr_net/cau_hinh.py`

`HKRNetConfig` là frozen dataclass, validate:

- `base_channels > 0`.
- `0 <= levels <= 3`.
- `encoder_blocks`/`decoder_blocks` có độ dài bằng `levels`.
- Số block không âm.
- `kernel_size` lẻ.
- `residual_scale` hữu hạn và dương.
- `seed` không âm.

`to_dict()` trả config dễ ghi vào artifact hoặc checkpoint sau này.

### `nghien_cuu/mo_hinh/hkr_net/loi.py`

Autograd tối giản gồm:

- `Tensor`: data dtype `float32`, grad, parent graph, `backward()`.
- `Parameter`: `Tensor` có `requires_grad=True`.
- `Module.parameters()`: thu thập parameter đệ quy, kể cả list lồng nhau.
- Phép toán: `+`, `-`, `*`, `relu`, `sigmoid`, `clip`, `sum`, `mean`, `concatenate`, `conv2d`, `noi_suy_gan_nhat`.
- `conv2d` dùng im2col với stride/padding và backward cho input, weight, bias.
- `backward()` xây topological order trước khi đẩy gradient, nên xử lý đúng các node có nhiều đường dẫn.

### `nghien_cuu/mo_hinh/hkr_net/cac_khoi.py`

- `Conv2d`: He-normal init `N(0, sqrt(2/(C_in·k²)))`, bias zero, lưu `last_output_shape` để ước lượng FLOPs và activation bytes.
- `ReluTichChap`: convolution + ReLU cho shallow feature.
- `KhoiPhanDu`: `Conv → ReLU → Conv`, cộng residual rồi ReLU. Không dùng BatchNorm để tránh state training/inference và giảm bộ nhớ.

### `nghien_cuu/mo_hinh/hkr_net/chu_y.py`

`ChuYKhongGian` tạo một score map `B×1×H×W` bằng conv `1×1`, qua sigmoid rồi nhân với feature map:

```text
A = σ(W_att * X)
X' = A ⊙ X
```

Đây là attention đơn giản, học được từ random init. Chỉ đặt ở bottleneck để kiểm soát chi phí và tránh lan truyền attention không ổn định khi chưa training.

### `nghien_cuu/mo_hinh/hkr_net/kien_truc.py`

- `HKRNet`: assemble shallow encoder, bottleneck, attention, decoder, head.
- `forward()`: validate input RGB NCHW, finite, mask consistency, apply residual reconstruction.
- `tom_tat_mo_hinh()`: chạy forward thật trên input giả, trả shape, parameter count, FLOPs, parameter bytes, activation bytes và engine name.

## 6. Công thức toán học

Convolution:

```text
Y[n,o,u,v] = Σ_c Σ_i Σ_j W[o,c,i,j] · X[n,c,u·s+i-p, v·s+j-p] + b[o]
```

Residual block:

```text
R(X) = ReLU(Conv2(ReLU(Conv1(X))) + X)
```

Spatial attention:

```text
A = σ(Conv_1x1(X))
X_att = A ⊙ X
```

Decoder concat:

```text
D_l = KhoiPhanDu(Conv(Concat(Upsample(F_{l+1}), Skip_l)))
```

Output:

```text
I_out = clip(I_in + s · Conv_head(D_0), 0, 1)
```

Backward của clip:

```text
∂L/∂z = ∂L/∂I_out · 1[0 < z < 1]
```

Vì vậy output nằm ở biên `0` hoặc `1` sẽ có gradient zero; đây là giới hạn đã biết của residual clip.

## 7. Số lượng parameters thực tế

Benchmark artifact: `docs/research/phase3_benchmark.json`.

| Hạng mục | Giá trị thực |
|---|---:|
| Parameters | 321,892 |
| Trainable parameters | 321,892 |
| Parameter bytes (`float32`) | 1,287,568 B (~1.23 MiB) |
| Conv layers | 19 |
| Input shape summary | `(1, 3, 64, 64)` |
| Output shape summary | `(1, 3, 64, 64)` |

Parameter count nhỏ hơn mô hình restoration thông thường nhưng đủ để kiểm chứng seam kiến trúc, backward và khả năng mở rộng Phase 4.

## 8. Memory estimation

Ước lượng analytic trong `tom_tat_mo_hinh` với input `1×3×64×64`:

| Hạng mục | Giá trị |
|---|---:|
| Parameter bytes | 1,287,568 B |
| Activation bytes của conv outputs | 2,343,936 B |
| Tổng analytic | 3,631,504 B (~3.46 MiB) |

Đây là ước lượng **thấp** vì không tính im2col tạm thời, graph trung gian, allocator overhead và NumPy array metadata. `tracemalloc` đo thực tế:

| Shape | Forward median | Peak tracemalloc |
|---|---:|---:|
| `(1, 3, 64, 64)` | 45.7355 ms | 42.966 MiB |
| `(1, 3, 128, 128)` | 279.665 ms | 171.004 MiB |

Backward smoke với cấu hình nhỏ `base_channels=4`, 1 level, không attention, input `(1,3,32,32)`:

| Hạng mục | Giá trị |
|---|---:|
| Backward median | 84.3712 ms |
| Peak tracemalloc | 4.047 MiB |
| Gradient finite | True |
| Gradient nonzero | True |
| Max gradient | 0.11097 |

Kết luận thực tế: CPU có thể chạy smoke, nhưng pure NumPy im2col không phù hợp training dài. Phase 4 nên bắt đầu patch `64×64` hoặc nhỏ hơn, batch nhỏ, hoặc chuyển sang torch trong venv research riêng nếu được duyệt.

## 9. Computational complexity

`tom_tat_mo_hinh` ước lượng FLOPs = `2 × MACs` cho mọi conv:

```text
MACs = B · C_out · C_in · k_h · k_w · H_out · W_out
```

Với cấu hình mặc định và input `1×3×64×64`:

- `estimated_flops = 365,723,648`.
- FLOPs tỷ lệ xấp xỉ theo `H·W`.
- Input `128×128` tăng khoảng 4 lần về lý thuyết; benchmark đo 279.665 ms so với 45.7355 ms ở `64×64`, phản ánh chi phí im2col và bộ nhớ tăng nhanh hơn FLOPs thuần.

Không có GPU timing vì torch/CUDA runtime không có trong môi trường. Không ghi VRAM đã dùng vì model không chạy được trên CUDA.

## 10. So sánh các lựa chọn kiến trúc

| Hướng | Ưu điểm | Nhược điểm | Quyết định |
|---|---|---|---|
| CNN Encoder-Decoder | Đơn giản, dễ kiểm soát params, input biến đổi được | Nếu không có skip thì mất chi tiết nhỏ | Chọn dạng encoder-decoder làm khung |
| Residual CNN | Identity path ổn định, hợp restoration, dễ backward | Thiếu ngữ cảnh đa tỷ lệ nếu đứng riêng | Dùng residual block ở mọi level và head |
| U-Net | Skip giữ chi tiết, phù hợp restoration ảnh | Memory tăng do concat và feature map nông | Chọn biến thể 2 level, không sâu quá |
| Attention-based | Focus vùng hư hỏng, học trọng số không cần pretrained | Thêm params, có thể tạo artifact nếu quá mạnh | Chọn spatial attention tối giản ở bottleneck |
| Multi-scale feature | Bắt nhiễu/vết xước/hư hỏng ở scale khác nhau | Cần interpolation và kiểm soát shape lẻ | Chọn 2 level stride-2 + nearest interp |
| Gated convolution / mask-aware | Hợp inpainting và mask người dùng dùng | Phức tạp, cần training có mask, dễ quá khớp | Chỉ để extension flag, chưa bật mặc định |

Lý do không dùng thiết kế lớn hơn:

- RTX 3050 chỉ 4 GB, torch chưa có, CPU benchmark đã tốn 171 MiB cho `128×128`.
- Chưa có dataset thực đã duyệt license/consent.
- Chưa có loss và metrics tự cài được kiểm chứng.
- Mục tiêu Phase 3 là seam đúng và reproducible, không phải SOTA.

## 11. Hạn chế hiện tại

- Không training, không checkpoint, không optimizer.
- Không có PSNR/SSIM/MAE hay tiêu chí chất lượng; benchmark chỉ đo smoke/timing.
- Pure NumPy autograd chậm và tốn memory hơn torch do im2col/graph trung gian.
- Không có BatchNorm/LayerNorm/dropout; chưa biết stability khi training thật.
- Attention chưa có bằng chứng hiệu quả, chỉ kiểm chứng shape/gradient.
- Mask-aware chỉ có forward path, chưa có loss hoặc dữ liệu có mask.
- Residual clip tạo gradient zero ở output saturation.
- Chưa có patch extraction, Dataloader, resume, logging experiment.
- Không tuyên bố đóng góp khoa học mới hay vượt SOTA.
- Không đo VRAM vì CUDA runtime không khả dụng.

## 12. Hướng phát triển cho Phase 4

1. Quyết định hạ tầng: giữ pure NumPy với im2col tối ưu, hoặc cài torch trong venv research riêng sau khi được duyệt.
2. Dùng dataset Phase 2 có license/consent rõ; slice patch seed-controlled nhưng split vẫn theo `source_id`.
3. Implement loss tự cài tối giản: L1/MSE + edge/TV regularization; tránh perceptual loss pretrained.
4. Implement training loop: config, seed, checkpoint/resume, gradient clipping, early stopping, logging artifact.
5. Chạy tiny overfit trước trên vài ảnh synthetic để kiểm chứng loss giảm, không dùng kết quả này để tuyên bố chất lượng thật.
6. Thêm `state_dict`/`load_state_dict` và metadata experiment trước khi benchmark Phase 5.
7. Đo lại memory/time trên patch size thực tế; nếu dùng CUDA, ghi rõ torch version, CUDA version và VRAM đo được.
8. Mở rộng mask-aware sau khi có mask GT hoặc mask người dùng đã duyệt.

## 13. File và test liên quan

Package:

- `nghien_cuu/mo_hinh/__init__.py`
- `nghien_cuu/mo_hinh/hkr_net/__init__.py`
- `nghien_cuu/mo_hinh/hkr_net/cau_hinh.py`
- `nghien_cuu/mo_hinh/hkr_net/loi.py`
- `nghien_cuu/mo_hinh/hkr_net/cac_khoi.py`
- `nghien_cuu/mo_hinh/hkr_net/chu_y.py`
- `nghien_cuu/mo_hinh/hkr_net/kien_truc.py`

Script và artifact:

- `kich_ban/danh_gia_giai_doan3.py`
- `docs/research/phase3_benchmark.json`
- `docs/research/PHASE3_HKR_NET.md`

Test:

- `kiem_thu/test_nghien_cuu_hkr_net.py`

Lệnh đã chạy:

```bash
python3 -m pytest -q
```

Kết quả: `258 passed, 3 subtests passed in 6.41s`.

Lệnh tái tạo benchmark:

```bash
python3 kich_ban/danh_gia_giai_doan3.py --output docs/research/phase3_benchmark.json --repeat 3
```
