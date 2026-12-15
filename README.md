# Dự án Hồi Sinh Ký Ức

Phục chế, tô màu và tái tạo chân dung liệt sĩ / chiến sĩ đã mất.

> Dự án kết hợp Xử lý ảnh số, Thị giác máy tính, Deep Learning và giá trị nhân văn:
> giúp các gia đình có một bức di ảnh trang nghiêm, rõ nét và chân thực nhất.

<p align="center">
  <img src="docs/images/before-after.jpg" alt="So sánh ảnh gốc và ảnh sau phục chế" width="100%">
</p>

<p align="center">
  <em>Ảnh thử nghiệm do người dùng cung cấp: phục hồi khuôn mặt, tô màu và upscale 2x.</em>
</p>

## Mục lục

- [Trạng thái hiện tại](#trạng-thái-hiện-tại)
- [Kết quả thực tế](#kết-quả-thực-tế)
- [Mục tiêu](#mục-tiêu)
- [Nguyên tắc quan trọng](#nguyên-tắc-quan-trọng)
- [Tech stack](#tech-stack)
- [Pipeline 5 bước](#pipeline-5-bước)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Thuật toán DIP tự cài](#thuật-toán-dip-tự-cài)
- [Inpainting tự cài](#inpainting-tự-cài)
- [Thuật toán tự cài đặt](#thuật-toán-tự-cài-đặt)
- [Đánh giá khoa học](#đánh-giá-khoa-học)
- [Chạy nhanh trên Windows](#chạy-nhanh-trên-windows)
- [Cài đặt cơ bản](#cài-đặt-cơ-bản)
- [Chạy CLI](#chạy-cli)
- [Quy tắc màu theo vùng](#quy-tắc-màu-theo-vùng)
- [Xử lý hàng loạt & xuất in ấn](#xử-lý-hàng-loạt--xuất-in-ấn)
- [Kiểm duyệt & metadata](#kiểm-duyệt--metadata)
- [Chạy giao diện Streamlit](#chạy-giao-diện-streamlit)
- [Cài đặt AI](#cài-đặt-ai-tùy-chọn)
- [Tham số khuyến nghị](#tham-số-khuyến-nghị)
- [Xử lý sự cố](#xử-lý-sự-cố)
- [Kiểm thử](#kiểm-thử)
- [Bản quyền ảnh và model](#bản-quyền-ảnh-và-model)
- [Hướng phát triển](#hướng-phát-triển)
- [Định hướng xã hội](#định-hướng-xã-hội)
- [Tác giả](#tác-giả)
- [Lời cảm ơn](#lời-cảm-ơn)

## Trạng thái hiện tại

Pipeline đã chạy end-to-end trên CPU với đầy đủ các bước chính:

- Đọc/ghi ảnh hỗ trợ đường dẫn Unicode trên Windows.
- Khử nhiễu trung vị / Non-Local Means.
- Cân bằng tương phản CLAHE, chỉnh gamma, làm nét unsharp mask.
- Vá vùng hỏng bằng mask có sẵn (OpenCV Telea / Navier-Stokes).
- Upscale bằng Lanczos (fallback CPU) hoặc Real-ESRGAN.
- Adapter cho GFPGAN, CodeFormer, Real-ESRGAN, Caffe Colorization và DeOldify.
- Phục hồi khuôn mặt: GFPGAN (mặc định) hoặc CodeFormer (tùy chọn).
- Tô màu ảnh đen trắng bằng Caffe (nhẹ, mặc định) hoặc DeOldify (tùy chọn).
- CLI xử lý một ảnh và ứng dụng Streamlit để so sánh trước/sau.
- Hậu kỳ nâng cao: làm mượt kênh màu, cân bằng trắng, làm nét có ngưỡng.
- Quy tắc màu theo vùng (quân phục, phù hiệu) bằng file JSON và 10 preset binh chủng.
- Tự phát hiện vết xước/rách và vá tự động (`phat_hien_cac_khuyet_diem`).
- Xử lý hàng loạt + xuất PNG/TIFF/JPEG kèm DPI và báo cáo JSON.
- Sidecar metadata (hash ảnh gốc, tham số, trạng thái kiểm duyệt) + CLI audit.
- Thuật toán DIP tự cài (`ma_nguon/dip.py`) + backend `manual` chọn được từ CLI/UI.
- Inpainting tự cài FMM/Telea, Exemplar/Criminisi và Diffusion (NumPy/heapq).
- Chế độ `--no-ai` cho demo: tắt mọi AI và ép backend `manual`.
- Chỉ số khoa học PSNR/SSIM/Entropy và benchmark phương pháp × thời gian.
- Phát hiện khuyết điểm thích nghi + canvas chỉnh mask trong Streamlit.
- Pipeline có điều kiện (`--conditional`) + xem kết quả trung gian trong Streamlit/`--save-stages`.
- GFPGAN, Real-ESRGAN và Caffe Colorization đã chạy thử thành công trên CPU.
- Pipeline 7 bước không AI (`ma_nguon/quy_trinh_thu_cong.py`): CLI `kich_ban/chay_thu_cong.py`
  và trang Streamlit **Phục chế 7 bước (không AI)**, vẽ nét màu trực tiếp trên ảnh.
- Bộ test hiện có **450/450 test pass** (20 subtests).
- Model AI được tải cục bộ vào `models/` (không commit vì dung lượng lớn).
  Xem phần [Cài đặt AI](#cài-đặt-ai-tùy-chọn).

## Kết quả thực tế

<p align="center">
  <img src="docs/images/restored.jpg" alt="Ảnh sau phục chế" width="420">
</p>

<p align="center">
  <em>Kết quả sau GFPGAN → Caffe Colorization → Real-ESRGAN 2x, đã tăng độ sáng và độ tươi.</em>
</p>

| Hạng mục | Ảnh gốc | Sau phục chế |
|---|---:|---:|
| Kích thước | 388 × 515 | 776 × 1030 |
| Khuôn mặt phát hiện | 1 | 1 |
| Colorfulness | 5.61 | 29.02 |
| Độ sáng trung bình | 119.51 | 134.40 |
| Laplacian sharpness | 63.54 | 1657.58 |
| Định dạng | JPG | PNG |

> Các chỉ số trên chỉ dùng để kiểm tra kỹ thuật, không thay thế đánh giá bằng
> mắt. Màu da, quân phục và phù hiệu vẫn cần con người kiểm tra theo ảnh gốc và
> tư liệu lịch sử.

Lệnh đã dùng để tạo kết quả:

```bash
python kich_ban/chay_quy_trinh.py \
  --input data/input/phandinhgiot.jpg \
  --output data/output/readme_restored.png \
  --face-restore \
  --fidelity 0.7 \
  --colorize \
  --colorize-engine caffe \
  --gamma 1.08 \
  --color-strength 0.95 \
  --color-saturation 1.15 \
  --chroma-smooth 0.5 \
  --white-balance 0.3 \
  --sharpen 0.2 \
  --sharpen-radius 1.5 \
  --sharpen-threshold 4 \
  --use-ai-upscale \
  --upscale 2 \
  --dpi 300 \
  --icc-profile srgb
```

## Mục tiêu

- Số hóa, làm sạch nhiễu, phục hồi chi tiết bị mờ/rách/ố vàng trên ảnh cũ.
- Tái tạo khuôn mặt bằng AI nhưng vẫn giữ nét mặt gốc.
- Tô màu có kiểm soát cho ảnh trắng đen.
- Xuất file chất lượng cao để in di ảnh thờ hoặc trưng bày.
- Bảo đảm tính lịch sử của quân phục, phù hiệu, cấp hiệu.

## Nguyên tắc quan trọng

Đây là dự án nhạy cảm về ký ức và danh dự của người đã khuất.

- Luôn có sự đồng ý của gia đình trước khi xử lý hoặc công bố ảnh.
- Không để AI tự ý thay đổi cấu trúc khuôn mặt, giới tính, tuổi tác.
- Không tự ý thêm huy hiệu, quân hàm, phù hiệu hoặc chi tiết không có trong ảnh gốc.
- Màu quân phục phải được kiểm chứng theo từng thời kỳ lịch sử.
- Kết quả AI chỉ là bản nháp; con người phải kiểm tra lần cuối.
- Lưu trữ ảnh gốc riêng tư, không đưa lên mạng khi chưa được phép.

## Tech stack

| Thành phần | Công nghệ |
|------------|-----------|
| Ngôn ngữ | Python 3.10/3.11 cho AI; 3.13 chỉ nên dùng cho pipeline CPU |
| Xử lý ảnh cơ bản | OpenCV, NumPy, SciPy, Pillow |
| Deep Learning | PyTorch |
| Phục hồi khuôn mặt | GFPGAN / CodeFormer |
| Super-resolution | Real-ESRGAN |
| Tô màu | Caffe Colorization (mặc định) / DeOldify |
| Inpainting | OpenCV Inpainting, LaMa / LaBRIM mở rộng |
| Giao diện | Streamlit |

## Pipeline 5 bước

1. **Tiền xử lý**: khử nhiễu muối tiêu/Gauss (median, bilateral, NLM), cân bằng histogram, gamma.
2. **Vá lỗi cấu trúc**: dùng mask vùng rách/xước và inpainting.
3. **Phục hồi khuôn mặt**: GFPGAN/CodeFormer với mức fidelity phù hợp.
4. **Tô màu**: Caffe/DeOldify tạo màu nền, sau đó chỉnh tay quân phục/phù hiệu.
5. **Super-resolution & hậu kỳ**: Real-ESRGAN, làm mượt kênh màu, cân bằng
   trắng (tùy chọn), làm nét có ngưỡng để giảm halo/nhiễu, xuất PNG/TIFF.

## Cấu trúc dự án

```
DuAn_HoiSinhKyUc/
├── README.md
├── requirements.txt              # thư viện CPU/UI cơ bản
├── requirements-ai.txt           # PyTorch + model AI (tùy chọn)
├── chay.bat                      # tạo venv, cài thư viện, mở Streamlit
├── cai_dat_ai.bat                # tạo venv Python 3.11 + cài AI
├── .gitignore
├── giao_dien/
│   ├── ung_dung.py               # điểm vào: st.navigation (Trang chính, Phục chế 7 bước)
│   ├── trang_chinh.py            # upload / slider trước-sau / tải về
│   └── phuc_che_7_buoc.py        # trang pipeline 7 bước không AI + vẽ nét màu
├── cau_hinh/
│   ├── thiet_lap.py              # đường dẫn model, tham số mặc định
│   └── quy_tac_mau.vi_du.json    # mẫu quy tắc màu theo vùng
├── data/
│   ├── input/                    # ảnh gốc (không commit)
│   └── output/                   # ảnh kết quả (không commit)
├── docs/
│   └── images/                   # ảnh minh họa cho README
├── models/                       # chứa file .pth (không commit)
│   └── colorization/             # model Caffe tô màu (không commit)
├── kich_ban/
│   ├── chay_quy_trinh.py         # CLI xử lý một ảnh
│   ├── chay_thu_cong.py          # CLI pipeline 7 bước không AI
│   ├── do_toc_do.py              # đo tốc độ Gauss / IBP / pipeline 7 bước
│   ├── quy_trinh_lo.py           # CLI xử lý hàng loạt + xuất bản in
│   ├── chung_cli.py              # tham số CLI dùng chung
│   ├── kiem_toan_sieu_du_lieu.py # xem/cập nhật metadata & kiểm duyệt
│   ├── so_sanh_chat_luong.py     # so sánh chỉ số chất lượng trước/sau
│   ├── danh_gia.py               # benchmark phương pháp × PSNR/SSIM/thời gian
│   ├── tai_ve_cac_mo_hinh.py     # tải GFPGAN / Real-ESRGAN / CodeFormer / colorization
│   └── va_basicsr.py             # vá tương thích torchvision mới
├── ma_nguon/
│   ├── __init__.py
│   ├── tien_ich_io.py            # đọc/ghi ảnh Unicode-safe
│   ├── tien_xu_ly.py             # khử nhiễu, CLAHE, gamma, sharpen
│   ├── dip.py                    # thuật toán DIP tự cài (NumPy thuần)
│   ├── hau_ky.py                 # làm mượt màu, cân bằng trắng, hoàn thiện
│   ├── chat_luong.py             # đo độ nét, tương phản, nhiễu, màu
│   ├── cac_chi_so_do.py          # PSNR, SSIM, entropy, BRISQUE/NIQE tùy chọn
│   ├── danh_gia.py               # tạo suy giảm, chạy phương pháp, tổng hợp bảng
│   ├── cac_quy_tac_mau.py        # điều chỉnh màu theo vùng/mask và preset quân phục
│   ├── xuat.py                   # xuất PNG/TIFF/JPEG kèm DPI cho in ấn
│   ├── lo.py                     # xử lý hàng loạt, gom báo cáo JSON
│   ├── sieu_du_lieu.py           # sidecar JSON, hash ảnh gốc, trạng thái kiểm duyệt
│   ├── va_anh.py                 # vá vùng hỏng bằng mask (OpenCV + manual)
│   ├── va_anh_thu_cong.py        # FMM/Telea, Exemplar, Diffusion tự cài
│   ├── cac_mo_hinh_ai.py         # adapter GFPGAN, CodeFormer, Real-ESRGAN, Caffe, DeOldify
│   ├── xem_truoc.py              # tạo HTML slider so sánh trước/sau
│   └── quy_trinh.py              # ghép các bước theo cấu hình
└── kiem_thu/
    ├── test_tien_xu_ly.py
    ├── test_hau_ky.py
    ├── test_chat_luong.py
    ├── test_quy_tac_mau.py
    ├── test_xuat.py
    ├── test_lo.py
    ├── test_sieu_du_lieu.py
    ├── test_va_anh.py
    ├── test_va_anh_thu_cong.py
    ├── test_quy_trinh.py
    ├── test_xem_truoc.py
    ├── test_dip.py
    ├── test_chi_so_do.py
    ├── test_danh_gia.py
    └── test_mo_hinh_ai.py
```

## Thuật toán DIP tự cài

`ma_nguon/dip.py` cài đặt bằng NumPy thuần các thuật toán nền tảng, không gọi API
xử lý ảnh của OpenCV:

| Nhóm | Hàm | Đối chiếu |
| --- | --- | --- |
| Tích chập | `convolve2d`, `filter2d`, `nhan_hop`, `tich_chap_tach_duoc` | `cv2.filter2D` / `cv2.sepFilter2D` |
| Lọc nhiễu | `nhan_gauss`, `lam_mo_gauss`, `lam_mo_hop`, `loc_trung_vi` | `cv2.GaussianBlur` / `cv2.medianBlur` |
| Histogram | `histogram`, `can_bang_luoc_do` | `cv2.equalizeHist` |
| CLAHE | `clahe` (chia tile, clip, nội suy song tuyến) | `cv2.createCLAHE` |
| Biên | `cac_gradient_sobel`, `bien_do_sobel` | `cv2.Sobel` |
| Hình thái học | `erode`, `dilate`, `opening`, `closing`, `mu_tren`, `mu_den` | `cv2.erode` / `cv2.dilate` |

Chọn backend khi chạy CLI hoặc trên giao diện:

```bash
python kich_ban/chay_quy_trinh.py data/input/anh.jpg -o data/output/anh.png --dip-backend manual
```

`kiem_thu/test_dip.py` so khớp từng hàm với OpenCV (sai lệch ≤ 1–2 mức xám với
lọc/histogram/Sobel/hình thái học; CLAHE kiểm tra bằng tương quan > 0.8 và độ
tương phản cục bộ tăng). Với `--dip-backend manual`, khử nhiễu median và CLAHE
dùng thuật toán tự cài; bilateral/NLM vẫn dùng OpenCV vì chưa có bản tự cài.

Nhân Gauss, box và Sobel tách được (`K = ky·kxᵀ`), nên `lam_mo_gauss_thuc`,
`loc_gauss`, `lam_mo_hop` và `cac_gradient_sobel` dùng `tich_chap_tach_duoc`:
hai lượt 1D (theo hàng rồi theo cột) thay cho một lượt 2D, tức `kh + kw` thay vì
`kh·kw` phép nhân mỗi pixel. Kết quả trùng cách 2D cũ (sai lệch < 1e-9,
`kiem_thu/test_dip_tach_duoc.py`).

## Inpainting tự cài

`ma_nguon/va_anh_thu_cong.py` cài đặt ba phương pháp vá bằng NumPy/`heapq`, không gọi
API inpainting của OpenCV:

| Method | Ý tưởng | Tham chiếu |
| --- | --- | --- |
| `fmm_manual` | Fast Marching, Eikonal `|∇T| = 1`, trọng số Telea | Telea, *Journal of Graphic Tools* 9(1), 2004 |
| `exemplar` | Ưu tiên `C(p)·D(p)`, ghép patch SSD | Criminisi, Perez, Toyama, *IEEE TIP* 13(9), 2004 |
| `diffusion` | Khuếch tán nhiệt `∂I/∂t = ∇²I` | Fourier, *Théorie analytique de la chaleur*, 1822 |

Khi chọn `--dip-backend manual`, phát hiện khuyết điểm dùng
`mu_den`/`dilation` từ `ma_nguon/dip.py` và gán nhãn liên thông tự cài (BFS +
convex hull), còn `telea`/`ns` cũ được thay bằng `fmm_manual`. Mọi method mới
đều có trong `--inpaint-method` và trong giao diện Streamlit.

Chế độ demo không dùng AI:

```bash
python kich_ban/chay_quy_trinh.py data/input/anh.jpg -o data/output/anh.png --no-ai
```

`--no-ai` tắt GFPGAN, CodeFormer, Caffe Colorization, DeOldify và Real-ESRGAN,
đồng thời ép `dip_backend=manual`. Trên Streamlit dùng checkbox
**Chế độ demo không dùng AI**.

Benchmark riêng cho inpainting (5 phương pháp, cùng mask xước giả lập):

```bash
python kich_ban/danh_gia.py --inpaint --input data/input --max-size 512 --repeat 1 --output data/output/benchmark
```

Kết quả trên 4 ảnh `data/input` (xem đầy đủ tại
`data/output/benchmark/inpaint.md`). Mask PSNR tính trên các pixel thuộc mask;
Mask SSIM tính trên hình chữ nhật bao quanh vết xước vì SSIM cần cấu trúc 2D:

| Method | PSNR (dB) | SSIM | Mask PSNR (dB) | Mask SSIM | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| telea_opencv | 49.79 | 0.9983 | 29.08 | 0.9957 | 4.5 |
| ns_opencv | 50.71 | 0.9987 | 30.00 | 0.9966 | 3.6 |
| fmm_manual | 47.98 | 0.9980 | 27.27 | 0.9947 | 244.9 |
| exemplar | 46.18 | 0.9964 | 25.47 | 0.9903 | 4511.1 |
| diffusion | 52.26 | 0.9989 | 31.55 | 0.9972 | 3068.2 |

`fmm_manual` gần OpenCV Telea về chất lượng nhưng chậm hơn do chạy Python;
`exemplar` và `diffusion` là các mốc đối chiếu, chưa tối ưu tốc độ CPU.

## Thuật toán tự cài đặt

Pipeline phục chế 7 bước **không dùng AI** ghép từ 6 module tự cài đặt bằng
NumPy (không gọi hàm xử lý ảnh của OpenCV):

| Module | Nội dung | Tham chiếu |
| --- | --- | --- |
| `ma_nguon/bo_loc_thu_cong.py` | Chuyển xám BT.601, lọc song phương, unsharp mask có ngưỡng, gamma | Tomasi & Manduchi, ICCV 1998 |
| `ma_nguon/cac_khuyet_diem_thu_cong.py` | Phát hiện vết xước/bụi: black-hat/top-hat, ngưỡng robust `median + k·MAD` (mặc định k = 5), gán nhãn liên thông, lọc theo độ thuôn dài | — |
| `ma_nguon/tan_so.py` | Khử lưới in tuần hoàn: tự phát hiện đỉnh phổ Fourier + lọc notch | Gonzalez & Woods, ch. 4 |
| `ma_nguon/to_mau_thu_cong.py` | Tô màu có hướng dẫn từ nét gợi ý (giữ nguyên độ sáng Y) | Levin, Lischinski & Weiss, SIGGRAPH 2004 |
| `ma_nguon/sieu_phan_giai_thu_cong.py` | Nội suy bicubic Keys (ma trận thưa `scipy.sparse`, ≤ 4 phần tử/hàng), siêu phân giải lặp chiếu ngược (IBP) | Keys 1981; Irani & Peleg 1991 |
| `ma_nguon/quy_trinh_thu_cong.py` | Ghép 7 bước: xám → FFT notch → song phương → (vá FMM) → CLAHE + gamma → tô màu → IBP + làm nét | — |

### Chạy bằng CLI

```bash
python kich_ban/chay_thu_cong.py --input data/samples/chan_dung_goc.png \
    --output data/output/ket_qua.png --strokes cau_hinh/net_vi_du.json \
    --save-stages data/output/stages
```

| Tham số | Ý nghĩa |
| --- | --- |
| `--input`, `--output` | Ảnh gốc và ảnh kết quả |
| `--strokes` | File JSON nét màu gợi ý (tùy chọn; không có thì kết quả là ảnh xám) |
| `--no-fft` | Tắt bước khử lưới in FFT |
| `--auto-inpaint` | Tự phát hiện và vá vết hỏng (mặc định tắt vì mask tự động có thể báo nhầm) |
| `--upscale 1\|2` | Hệ số phóng to IBP (mặc định 2) |
| `--save-stages DIR` | Lưu ảnh từng bước (`01_gray.png`, `02_fft.png`, ...) |

Script in bảng thời gian từng bước và số đỉnh phổ FFT đã triệt tiêu. Toạ độ
trong `cau_hinh/net_vi_du.json` ứng với ảnh mẫu 388×515; với ảnh khác cần
vẽ lại nét theo toạ độ pixel của ảnh đó, hoặc vẽ trực tiếp trên giao diện (bên dưới).

**Phát hiện vết hỏng (`--auto-inpaint`)** dùng ngưỡng `median + k·MAD` với
k = 5. Số liệu từ `kich_ban/bao_cao/chay_cac_thi_nghiem.py`:

| k | F1 holdout (seed 999) | F1 hiệu chỉnh (seed 42) | Báo nhầm trên ảnh thật |
| ---: | ---: | ---: | ---: |
| 4 (cũ) | 0.8452 | 0.8658 | 11.55% |
| **5** | **0.8466** | **0.8689** | **6.13%** |

**Thời gian** trên `chan_dung_goc.png` (388×515, CPU, trung vị 5 lần,
`python kich_ban/do_toc_do.py`; số liệu: `docs/report/speed_separable.json`):

| Phép đo | Tích chập 2D (cũ) | Tách được (mới) | Nhanh hơn |
| --- | ---: | ---: | ---: |
| `lam_mo_gauss_thuc` 7×7, ảnh xám | 29.1 ms | 10.6 ms | 2.7× |
| `lam_mo_gauss_thuc` 7×7, ảnh 3 kênh | 110.6 ms | 36.0 ms | 3.1× |
| IBP x2 (10 vòng), ảnh xám | 1838 ms | 661 ms | 2.8× |
| IBP x2 (10 vòng), ảnh màu | 5441 ms | 2001 ms | 2.7× |
| Tổng pipeline `chay_thu_cong.py` (nét mẫu, x2) | 10.6 s | 6.6 s | 1.6× |

Bước tốn thời gian nhất hiện nay là tô màu Levin (~3.8 s, giải hệ thưa).

### Chạy trên Streamlit

`streamlit run giao_dien/ung_dung.py` (hoặc `chay.bat`), rồi chọn
**Phục chế 7 bước** ở thanh bên trái (file `giao_dien/phuc_che_7_buoc.py`;
trang đầu tiên là **Trang chính**). Trên trang này có thể tải ảnh và file nét
JSON, hoặc bấm **Dùng ảnh mẫu + nét mẫu**; bật/tắt khử lưới FFT, tự vá vết hỏng,
phóng to x2 IBP; xem lưới ảnh từng bước, bảng thời gian, số đỉnh phổ FFT và tải
PNG kết quả.

**Vẽ nét màu** (mục *Vẽ nét màu gợi ý*, dùng `streamlit-drawable-canvas`):

1. Chọn màu: bấm một màu gợi ý **Da**, **Tóc**, **Áo**, **Nền** hoặc tự chọn ở ô màu.
2. Chỉnh **Độ dày nét**, rồi vẽ vài nét ngắn lên ảnh xám: mỗi vùng (da mặt, tóc,
   quân phục, nền) chỉ cần 1–3 nét nằm gọn bên trong vùng, không chạm biên.
3. Bấm **Tô màu với nét đã vẽ** để chạy lại pipeline với nét vừa vẽ
   (thanh công cụ của canvas có hoàn tác/làm lại).
4. **Xóa nét** để vẽ lại từ đầu. Không vẽ gì thì trang dùng nét mẫu hoặc file JSON.

Nét vẽ được chuyển thành ảnh nét + mask đúng định dạng `to_mau_levin` nhận
(`to_mau_thu_cong.cac_net_ve_tu_rgba`). Màu từ nét là giả định của người vẽ,
không phải màu thật của ảnh gốc.

<p align="center">
  <img src="docs/report/figures/ui_manual_3.png" alt="Vẽ nét màu trên trang Phục chế 7 bước" width="85%">
</p>

## Đánh giá khoa học

`ma_nguon/cac_chi_so_do.py` tự cài các chỉ số có tham chiếu và không tham chiếu:

- **PSNR** = `10·log10(255² / MSE)` (dB); bằng `inf` khi hai ảnh giống hệt.
- **SSIM** theo Wang et al. (2004), cửa sổ Gaussian 11×11, `σ = 1.5`,
  `C1 = (0.01·255)²`, `C2 = (0.03·255)²`.
- **Entropy Shannon** trên histogram 256 mức: `-Σ p·log2(p)` (bit/pixel).
- **BRISQUE/NIQE** chỉ chạy khi có `opencv-contrib-python`; nếu thiếu, cột
  hiển thị `-` thay vì báo lỗi.

Benchmark tạo ground-truth có kiểm soát: từ ảnh sạch, thêm mờ Gaussian
(`σ = 1.2`), nhiễu Gaussian (`σ = 12`), giảm tương phản (`0.7`) và dịch sáng
(`-10`), rồi đo mức phục hồi của từng phương pháp so với ảnh sạch:

```bash
python kich_ban/danh_gia.py --max-size 512 --repeat 3 --output data/output/benchmark
```

Đánh giá một cặp ảnh theo ảnh sạch tham chiếu:

```bash
python kich_ban/so_sanh_chat_luong.py --before anh_goc.jpg --after anh_phuc_che.png --reference anh_sach.jpg
```

Kết quả trên 4 ảnh trong `data/input` (thu nhỏ cạnh dài 512 px, trung vị 3 lần):

| Method | PSNR (dB) | SSIM | Entropy | Sharpness | Noise | Colorfulness | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| identity (ảnh suy giảm) | 20.28 | 0.5754 | 7.150 | 1296.0 | 7.41 | 23.46 | 0.2 |
| median_opencv | 21.22 | 0.7656 | 7.041 | 81.3 | 1.85 | 10.60 | 0.5 |
| median_manual | 21.22 | 0.7656 | 7.041 | 81.3 | 1.85 | 10.60 | 103.3 |
| gaussian_opencv | 21.29 | 0.7883 | 7.020 | 14.9 | 1.48 | 7.84 | 0.4 |
| gaussian_manual | 21.29 | 0.7884 | 7.020 | 14.6 | 1.48 | 7.81 | 97.9 |
| clahe_opencv | 17.93 | 0.3518 | 7.593 | 6674.4 | 15.57 | 23.64 | 3.8 |
| clahe_manual | 17.74 | 0.3468 | 7.595 | 6913.0 | 15.94 | 23.61 | 23.0 |
| histeq_opencv | 17.52 | 0.3971 | 7.928 | 5124.9 | 12.23 | 23.40 | 1.4 |
| histeq_manual | 17.52 | 0.3971 | 7.928 | 5124.9 | 12.23 | 23.40 | 4.0 |
| unsharp | 18.61 | 0.3979 | 7.297 | 4151.9 | 12.97 | 40.14 | 1.2 |
| preprocess_opencv | 20.52 | 0.6597 | 7.514 | 419.8 | 4.45 | 10.74 | 4.6 |
| preprocess_manual | 20.27 | 0.6543 | 7.510 | 432.0 | 4.45 | 10.72 | 137.9 |

Nhận xét: median/Gaussian tăng PSNR và SSIM rõ rệt so với ảnh suy giảm;
CLAHE và cân bằng histogram làm tăng entropy/độ nét nhưng **giảm** PSNR/SSIM
vì thay đổi phân bố sáng toàn cục — đúng bản chất, không phải lỗi. Bản manual
cho kết quả gần như trùng OpenCV; chênh lệch thời gian phản ánh chi phí vòng
lặp NumPy so với C++ đã tối ưu. Chi tiết đầy đủ ở `data/output/benchmark/`
(`metrics.csv`, `report.md`).

## Chạy nhanh trên Windows

```bat
cai_dat_ai.bat
.venv\Scripts\python.exe kich_ban\tai_ve_cac_mo_hinh.py --all
chay.bat
```

Sau đó mở trình duyệt tại địa chỉ Streamlit in ra, tải ảnh lên và giữ mặc định:

- **Phục hồi khuôn mặt (GFPGAN)**: bật.
- **Tô màu bằng AI**: bật, engine `caffe`.
- **Upscale bằng Real-ESRGAN**: bật, `2x`.

Nếu chỉ muốn chạy pipeline CPU nhẹ, bỏ chọn cả ba mục AI.

## Cài đặt cơ bản

Windows PowerShell:

```powershell
cd D:\Baitapopencv\DuAn_HoiSinhKyUc
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux/WSL:

```bash
cd /mnt/d/Baitapopencv/DuAn_HoiSinhKyUc
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy CLI

```bash
python kich_ban/chay_quy_trinh.py \
  --input data/input/chan_dung.jpg \
  --output data/output/chan_dung_phuc_che.png \
  --denoise median \
  --upscale 2 \
  --sharpen 0.6
```

Các tham số chính:

| Tham số | Ý nghĩa |
|---------|---------|
| `--denoise none\|median\|bilateral\|nlm` | Chọn bộ lọc khử nhiễu |
| `--denoise-strength` | Kích thước median hoặc cường độ NLM/bilateral |
| `--dip-backend` | `opencv` (mặc định) hoặc `manual` dùng thuật toán tự cài trong `ma_nguon/dip.py` |
| `--no-ai` | Tắt mọi AI, ép `manual` + `fmm_manual` để demo không cần model |
| `--clahe` | Cường độ cân bằng tương phản, `0` để tắt |
| `--gamma` | `1.0` giữ nguyên; `>1` sáng hơn, `<1` tối hơn |
| `--inpaint-mask` | Ảnh mask trắng đen, vùng trắng là vùng cần vá |
| `--inpaint-method` | `telea`, `ns`, `fmm_manual`, `exemplar`, `diffusion` |
| `--inpaint-patch-size` | Kích thước patch cho `exemplar` (mặc định `9`) |
| `--inpaint-search-radius` | Bán kính tìm patch cho `exemplar` (mặc định `15`) |
| `--inpaint-diffusion-iterations` | Số vòng lặp cho `diffusion` (mặc định `300`) |
| `--upscale 1\|2\|4` | Hệ số phóng to |
| `--sharpen` | Cường độ làm nét, `0` để tắt |
| `--sharpen-radius` | Bán kính làm nét; nhỏ hơn giảm halo (mặc định `1.5`) |
| `--sharpen-threshold` | Chỉ làm nét vùng có chi tiết; `0` để tắt |
| `--chroma-smooth` | Làm mượt kênh màu sau tô màu, `0..1` |
| `--white-balance` | Cân bằng trắng nhẹ sau tô màu, `0..1` (mặc định `0`) |
| `--face-restore` | Bật phục hồi khuôn mặt (cần cài AI) |
| `--face-restore-engine gfpgan\|codeformer` | Chọn bộ phục hồi khuôn mặt (mặc định `gfpgan`) |
| `--fidelity` | Mức giữ nét gốc, `0..1` |
| `--gfpgan-model` | Đường dẫn model GFPGAN (mặc định trong `models/`) |
| `--codeformer-model` | Đường dẫn model CodeFormer (mặc định trong `models/`) |
| `--colorize` | Bật tô màu AI |
| `--colorize-engine caffe\|deoldify` | Chọn bộ tô màu |
| `--color-strength` | Cường độ màu, `0..1` (mặc định `0.95`) |
| `--color-saturation` | Độ bão hòa, `0..2` (mặc định `1.15`) |
| `--color-rules` | File JSON quy tắc màu theo vùng (quân phục, phù hiệu) |
| `--color-preset` | Preset màu quân phục dựng sẵn (xem bảng bên dưới) |
| `--color-preset-mask` | File mask vùng áo cho preset (bỏ trống = toàn ảnh) |
| `--color-preset-strength` | Ghi đè cường độ preset, `0..1` |
| `--auto-inpaint` | Tự phát hiện vết xước/rách/tối và vá |
| `--auto-inpaint-dark-threshold` | Ngưỡng phát hiện vết tối, `0..255` (mặc định `35`) |
| `--auto-inpaint-light-threshold` | Ngưỡng phát hiện vết sáng, `0..255` (mặc định `235`) |
| `--auto-inpaint-dilate` | Giãn nở mask tự động (mặc định `2`) |
| `--use-ai-upscale` | Dùng Real-ESRGAN thay Lanczos |
| `--realesrgan-model` | Đường dẫn model Real-ESRGAN (mặc định trong `models/`) |
| `--dpi` | Nhúng DPI khi xuất file in (mặc định `0` = tắt) |
| `--icc-profile` | Nhúng profile màu: `srgb` hoặc đường dẫn `.icc/.icm` |
| `--write-metadata` | Ghi sidecar JSON cho ảnh xuất |
| `--metadata-status draft\|reviewed\|approved` | Trạng thái kiểm duyệt trong metadata |

Ví dụ có mask vá ảnh:

```bash
python kich_ban/chay_quy_trinh.py \
  --input data/input/chan_dung.jpg \
  --inpaint-mask data/input/chan_dung_mask.png \
  --output data/output/chan_dung_phuc_che.png \
  --denoise nlm \
  --denoise-strength 7
```

Mask phải cùng kích thước với ảnh gốc. Tạo mask bằng GIMP/Photoshop hoặc bằng
ngưỡng sáng nếu vết hỏng có màu sắc rõ ràng.

## Quy tắc màu theo vùng

Khi tô màu AI chưa khớp màu quân phục / phù hiệu lịch sử, dùng `--color-rules`
với file JSON để chỉnh màu theo từng vùng mask. Không cần train lại model.

```json
{
  "rules": [
    {
      "mask": "data/input/ao_mask.png",
      "target_color": [45, 90, 80],
      "strength": 0.6
    },
    {
      "mask": null,
      "hue_shift": 0,
      "saturation": 1.05,
      "value": 1.0
    }
  ]
}
```

- `mask`: đường dẫn ảnh mask trắng đen (vùng trắng được chỉnh), `null` = toàn ảnh.
- `target_color`: `[H, S, V]` theo thang OpenCV (`H 0..179`, `S/V 0..255`),
  kéo màu vùng đó về màu mục tiêu và giữ nguyên độ sáng.
- `strength`: mức pha màu `0..1`.
- `hue_shift`, `saturation`, `value`: dịch màu / tăng giảm bão hòa / độ sáng.

Preset màu quân phục dựng sẵn (không cần train model):

| Preset | Binh chủng | Màu |
| --- | --- | --- |
| `olive_uniform` | Lục quân | Xanh olive |
| `jungle_green` | Rằn ri / rừng núi | Xanh rêu đậm |
| `khaki_uniform` | Kaki thời kháng chiến | Kaki vàng |
| `navy_uniform` | Hải quân | Xanh nước biển đậm |
| `coast_guard_blue` | Cảnh sát biển | Xanh biển |
| `air_force_blue` | Phòng không - Không quân | Xanh da trời |
| `border_guard_green` | Bộ đội biên phòng | Xanh lá đậm |
| `police_green` | Công an nhân dân | Xanh rêu |
| `militia_brown` | Dân quân tự vệ | Nâu đất |
| `dark_green` | Ảnh tối / mờ | Xanh rêu tối |

Áp preset cho vùng áo đã tách mask:

```bash
python kich_ban/chay_quy_trinh.py \
  --input data/input/chan_dung.jpg \
  --output data/output/chan_dung_preset.png \
  --colorize --colorize-engine caffe \
  --color-preset border_guard_green \
  --color-preset-mask data/input/ao_mask.png \
  --color-preset-strength 0.65
```

Có thể dùng đồng thời `--color-rules` (file JSON) và `--color-preset`; preset
được nối vào cuối danh sách quy tắc. Xem file mẫu
`cau_hinh/quy_tac_mau.vi_du.json`.

```bash
python kich_ban/chay_quy_trinh.py \
  --input data/input/chan_dung.jpg \
  --output data/output/chan_dung_rules.png \
  --colorize --colorize-engine caffe \
  --color-rules cau_hinh/quy_tac_mau.vi_du.json
```

## Xử lý hàng loạt & xuất in ấn

Dùng `kich_ban/quy_trinh_lo.py` để phục chế cả thư mục và xuất file in kèm DPI:

```bash
python kich_ban/quy_trinh_lo.py \
  --input data/input \
  --output data/output/print \
  --format tif \
  --dpi 300 \
  --recursive
```

- `--format png|tif|jpg`: nên dùng `png` hoặc `tif` khi in.
- `--dpi`: nhúng thông số DPI vào file (mặc định `300`; in di ảnh nên `300`–`600`).
- `--icc-profile`: nhúng profile màu — `srgb` hoặc đường dẫn file `.icc/.icm`
  (bỏ trống nếu không cần).
- `--recursive`: quét cả thư mục con, giữ nguyên cấu trúc thư mục.
- `--skip-existing`: bỏ qua ảnh đã có kết quả.
- `--limit N`: chỉ xử lý N ảnh đầu (để thử nhanh).
- `--report`: đường dẫn báo cáo JSON (mặc định `<output>/report.json`).

Mọi tham số xử lý của `chay_quy_trinh.py` (`--denoise`, `--colorize`,
`--color-rules`, `--upscale`, ...) đều dùng được cho batch. Báo cáo JSON ghi
trạng thái từng ảnh, lỗi (nếu có) và chỉ số chất lượng trước/sau.

Xuất một ảnh có DPI bằng CLI đơn:

```bash
python kich_ban/chay_quy_trinh.py \
  --input data/input/chan_dung.jpg \
  --output data/output/chan_dung_300dpi.tif \
  --dpi 300 \
  --icc-profile srgb
```

Lưu ý: DPI chỉ là metadata kích thước in, không thêm điểm ảnh. Muốn in lớn hơn
phải tăng `--upscale` hoặc dùng `--use-ai-upscale` trước khi xuất.

## Kiểm duyệt & metadata

Mỗi ảnh xuất có thể kèm sidecar JSON (`.png.json`) ghi hash SHA-256 của ảnh
gốc, tham số pipeline, chỉ số chất lượng và trạng thái kiểm duyệt:

```bash
python kich_ban/chay_quy_trinh.py \
  --input data/input/chan_dung.jpg \
  --output data/output/chan_dung.png \
  --write-metadata
```

Quản lý trạng thái kiểm duyệt:

```bash
python kich_ban/kiem_toan_sieu_du_lieu.py show data/output/chan_dung.png
python kich_ban/kiem_toan_sieu_du_lieu.py verify data/output/chan_dung.png --source data/input/chan_dung.jpg
python kich_ban/kiem_toan_sieu_du_lieu.py approve data/output/chan_dung.png --status approved --reviewer "ten"
python kich_ban/kiem_toan_sieu_du_lieu.py pending data/output
```

Trạng thái hợp lệ: `draft` → `reviewed` → `approved`. Chỉ ảnh đã duyệt nên dùng
để in ấn. Hash ảnh gốc giúp phát hiện nếu file nguồn bị thay đổi sau khi xử lý.

## Tham số khuyến nghị

Đây là điểm khởi đầu, không phải công thức cố định. Luôn giữ ảnh gốc để so sánh.

| Trường hợp | Gợi ý |
|---|---|
| Chân dung cũ, mờ nhẹ | `--denoise median --clahe 2 --gamma 1.08 --fidelity 0.7 --sharpen 0.4` |
| Ảnh nhiễu hạt, xước nhẹ | `--denoise nlm --denoise-strength 7 --clahe 2 --fidelity 0.6` |
| Ảnh đã khá nét | `--denoise none --clahe 1 --fidelity 0.8 --sharpen 0.2` |
| Ảnh quá tối | `--gamma 1.2 --clahe 2` |
| Màu bị nhân tạo / da bị gắt | Giảm `--color-strength 0.8`, `--color-saturation 1.0` |
| Muốn giữ nét gốc tối đa | Tăng `--fidelity 0.85`, giảm `--sharpen 0.2` |
| Chỉ cần phóng to, không AI | `--upscale 2` và bỏ `--use-ai-upscale` |

Với ảnh in di ảnh, nên xuất PNG rồi kiểm tra ở kích thước in thật. Không nên
upscale quá 2x nếu ảnh gốc quá nhỏ, vì AI có thể tạo chi tiết không có thật.

## Chạy giao diện Streamlit

Cách nhanh trên Windows: nhấp đúp `chay.bat`, hoặc chạy:

```bat
chay.bat
```

Script tự tạo `.venv`, cài `requirements.txt` nếu cần và mở Streamlit.

Hoặc chạy thủ công:

```bash
streamlit run giao_dien/ung_dung.py
```

Giao diện cho phép:

- Tải ảnh chân dung và mask vùng hỏng (tùy chọn).
- Chỉnh khử nhiễu, CLAHE, gamma, độ phóng to, làm nét.
- Bật/tắt phục hồi khuôn mặt (GFPGAN hoặc CodeFormer), tô màu AI (Caffe/DeOldify), Real-ESRGAN.
- Chọn preset màu quân phục kèm mask vùng áo và cường độ.
- Mặc định bật phục hồi khuôn mặt, tô màu và upscale 2x bằng Real-ESRGAN.
- Mặc định màu đã tăng sáng/tươi: `gamma 1.08`, `color-strength 0.95`, `color-saturation 1.15`.
- Kéo thanh trượt để so sánh trực tiếp ảnh gốc / ảnh phục chế.
- Xem cạnh nhau và tải kết quả PNG.
- Trang riêng **Phục chế 7 bước (không AI)**: xem [Thuật toán tự cài đặt](#thuật-toán-tự-cài-đặt).

Nếu chưa cài AI, bỏ chọn các mục trong nhóm **AI nâng cao** để dùng pipeline CPU.
Khi bật AI nhưng thiếu model/thư viện, giao diện sẽ báo lỗi và hướng dẫn cài đặt.

## Cài đặt AI (tùy chọn)

Trên Windows, cách nhanh nhất là chạy:

```bat
cai_dat_ai.bat
```

Script sẽ tạo lại `.venv` bằng **Python 3.11**, cài thư viện AI, vá lỗi tương
thích `basicsr`/`torchvision` và kiểm tra import. Script dùng thư mục tạm/cache
trong chính dự án (`.tmp/`, `.pip-cache/`, `wheels/`) để tránh lỗi file bị khóa
khi `%TEMP%` nằm ở ổ khác.

> Không dùng Python 3.13 để cài `basicsr==1.4.2`: bản này lỗi
> `KeyError: '__version__'` khi build. Dùng Python 3.10 hoặc 3.11.

Cấu hình đã chạy thử thành công:

- Python 3.11.9, venv tại `.venv/`
- `torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`, `opencv-python 4.14.0.94`
- `gfpgan 1.3.8`, `basicsr 1.4.2`, `facexlib 0.3.0`, `realesrgan 0.3.0`
- GFPGAN, Real-ESRGAN và Caffe Colorization đã chạy thử thành công.

Cài thủ công bằng Python 3.11:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -r requirements-ai.txt
python kich_ban\va_basicsr.py
```

Tải model vào thư mục `models/`:

```bash
python kich_ban/tai_ve_cac_mo_hinh.py --all
```

Hoặc tải riêng:

```bash
python kich_ban/tai_ve_cac_mo_hinh.py --gfpgan
python kich_ban/tai_ve_cac_mo_hinh.py --realesrgan
python kich_ban/tai_ve_cac_mo_hinh.py --colorization
python kich_ban/tai_ve_cac_mo_hinh.py --codeformer
```

Các file chính:

- GFPGAN v1.4: `models/GFPGANv1.4.pth` (~350 MB)
- Real-ESRGAN x4plus: `models/RealESRGAN_x4plus.pth` (~64 MB)
- CodeFormer: `models/codeformer.pth` (~1.5 GB, tùy chọn)
- Caffe Colorization: `models/colorization/` (~123 MB)
  - `colorization_deploy_v2.prototxt`
  - `colorization_release_v2.caffemodel`
  - `pts_in_hull.npy`

Nguồn model: GFPGAN (TencentARC), Real-ESRGAN (xinntao),
Caffe Colorization của Richard Zhang và cộng sự (BSD-2-Clause; bản mirror
`spmallick/learnopencv`).

Lần chạy GFPGAN đầu tiên, `facexlib` tự tải thêm model phát hiện/parsing khuôn
mặt (~186 MB) vào `gfpgan/weights/`. Cần kết nối mạng cho lần chạy đó; thư mục
này đã được gitignore.

Ví dụ CLI đầy đủ (phục hồi + tô màu + upscale):

```bash
python kich_ban/chay_quy_trinh.py \
  --input data/input/chan_dung.jpg \
  --output data/output/chan_dung_ai.png \
  --face-restore \
  --fidelity 0.7 \
  --colorize \
  --colorize-engine caffe \
  --color-strength 0.85 \
  --color-saturation 1.0 \
  --use-ai-upscale \
  --upscale 2
```

Caffe là bộ tô màu nhẹ, không cần thêm thư viện ngoài. DeOldify cho màu đậm hơn
nhưng cần cài riêng và dễ gặp lỗi phiên bản; chỉ dùng khi đã cài thành công.

Bộ mặc định mới ưu tiên ảnh sáng, màu dễ nhìn: `gamma 1.08`,
`color-strength 0.95`, `color-saturation 1.15`. Nếu ảnh bị ám màu hoặc da quá
gắt, giảm `color-strength`/`color-saturation` trước khi giảm `gamma`.

Lưu ý:

- Bản đã cài dùng PyTorch CPU. Máy có GPU NVIDIA (ví dụ RTX 3050) có thể cài
  thêm bản CUDA của PyTorch để chạy nhanh hơn.
- Chạy CPU rất chậm; nên dùng GPU CUDA nếu có.
- GFPGAN có thể làm khuôn mặt "trẻ hơn" hoặc thay đổi nét gốc nếu fidelity thấp.
- Real-ESRGAN có thể tạo chi tiết không có trong ảnh; cần kiểm tra thủ công.
- DeOldify cần cài riêng theo hướng dẫn của repo gốc và tải model colorize;
  adapter trong `ma_nguon/cac_mo_hinh_ai.py` chỉ hoạt động khi môi trường đã có DeOldify.
- CodeFormer cài từ source (`sczhou/CodeFormer`); tải weight bằng
  `python kich_ban/tai_ve_cac_mo_hinh.py --codeformer` và chọn
  `--face-restore-engine codeformer`. Nếu chưa cài, hệ thống báo lỗi rõ ràng
  thay vì crash.
- Màu do AI tạo chỉ là gợi ý; cần chỉnh tay màu da, quân phục, phù hiệu theo
  ảnh gốc và tư liệu lịch sử.
- Với PyTorch mới, dự án tự đặt `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` để nạp
  checkpoint GFPGAN/Real-ESRGAN cũ. Chỉ dùng model tải từ nguồn tin cậy.
- Nếu `basicsr` báo thiếu `torchvision.transforms.functional_tensor`, chạy:
  `python kich_ban\va_basicsr.py`.

## Xử lý sự cố

| Lỗi / hiện tượng | Cách xử lý |
|---|---|
| `AttributeError: module 'cv2.dnn' has no attribute 'readNetFromCaffe'` | OpenCV 5 đã bỏ Caffe. Cài OpenCV 4.x: `pip install "opencv-python>=4.9,<5"` |
| `KeyError: '__version__'` khi cài `basicsr` | Dùng Python 3.10/3.11, không dùng 3.13 |
| Thiếu `torchvision.transforms.functional_tensor` | Chạy `python kich_ban\va_basicsr.py` |
| `Failed to remove contents in ... ~v2` | Cảnh báo vô hại; có thể xóa thủ công thư mục `~v2` trong `site-packages` |
| Pip báo file bị khóa / `Access denied` | Đóng tiến trình đang dùng file, chạy `cai_dat_ai.bat` để dùng cache trong dự án |
| GFPGAN không tìm thấy khuôn mặt | Dùng ảnh chân dung rõ mặt, hoặc tắt `--face-restore` |
| Màu da / quân phục sai | Giảm cường độ màu, bật `deoldify` nếu đã cài, hoặc chỉnh tay sau khi xuất |
| Chạy CPU quá chậm | Cài PyTorch bản CUDA tương ứng; kiểm tra bằng `python -c "import torch; print(torch.cuda.is_available())"` |
| Streamlit báo cổng đang dùng | Chạy `streamlit run giao_dien/ung_dung.py --server.port 8502` |
| Ảnh kết quả quá nét | Giảm `--sharpen` xuống `0.2` hoặc tắt upscale AI |

## Kiểm thử

```bash
python -m unittest discover -s tests -v
```

Kết quả hiện tại: **450/450 test pass** (20 subtests). Bộ test kiểm tra tiền xử
lý, inpainting (kể cả FMM/Exemplar/Diffusion và IoU detection manual vs OpenCV),
pipeline CPU, chế độ `--no-ai`, hậu kỳ, đo chất lượng, quy tắc màu, xuất bản in,
xử lý hàng loạt, metadata/kiểm duyệt, preview HTML, thuật toán DIP tự cài,
PSNR/SSIM/entropy, benchmark, việc thiếu model AI, CLI `chay_thu_cong.py`,
trang Streamlit pipeline 7 bước (kể cả vẽ nét màu), điều hướng trang,
tích chập tách được và ma trận thưa của IBP (so với cách tính cũ, sai lệch < 1e-6).
Nếu chưa cài OpenCV, một số test sẽ được bỏ qua thay vì báo lỗi.

Kiểm tra nhanh môi trường AI:

```bash
python -c "import torch, cv2, gfpgan, realesrgan; print(torch.__version__, cv2.__version__)"
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
python -m pip check
```

## Bản quyền ảnh và model

- **Ảnh minh họa trong README** do người dùng cung cấp cho mục đích thử nghiệm.
  Không tái sử dụng ngoài dự án khi chưa được phép.
- **Model GFPGAN, Real-ESRGAN, Caffe Colorization** thuộc bản quyền của các tác
  giả gốc và tuân theo giấy phép của từng dự án. Xem phần
  [Cài đặt AI](#cài-đặt-ai-tùy-chọn) để biết nguồn tải.
- **Mã nguồn dự án** hiện chưa kèm file `LICENSE`. Nếu muốn cho phép tái sử
  dụng, nên bổ sung giấy phép phù hợp trước khi công bố rộng rãi.
- Không đưa ảnh của người đã khuất lên mạng nếu gia đình chưa đồng ý.

## Hướng phát triển

- [x] Giao diện so sánh trước/sau bằng thanh trượt.
- [x] Tích hợp GFPGAN / Real-ESRGAN qua adapter và tải model tự động.
- [x] Hậu kỳ nâng cao: làm mượt màu, cân bằng trắng, làm nét có ngưỡng.
- [x] Bộ lọc màu quân phục theo vùng mask (`cac_quy_tac_mau.py`) + 10 preset binh chủng.
- [x] Tự phát hiện vùng hỏng (scratch/crack) và vá tự động.
- [x] Xử lý hàng loạt (batch) kèm báo cáo JSON.
- [x] Xuất PNG/TIFF/JPEG 300-600 DPI, nhúng profile màu ICC (`--icc-profile`).
- [x] Sidecar metadata + quy trình kiểm duyệt draft/reviewed/approved.
- [x] Tích hợp CodeFormer như lựa chọn phục hồi khuôn mặt (cần cài từ source).
- [ ] Bổ sung preset màu ICC cho từng nhà in (CMYK, máy in cụ thể).

## Định hướng xã hội

Dự án có thể phát triển thành chiến dịch tình nguyện công nghệ, phối hợp với
Đoàn thanh niên và cơ quan thương binh xã hội để tiếp nhận ảnh từ các gia đình
liệt sĩ, Bà mẹ Việt Nam Anh hùng trên toàn quốc.

## Tác giả

- **Phan Đình Mạnh** — [@MANH-IT](https://github.com/MANH-IT)
- Repository: <https://github.com/MANH-IT/HoiSinhKyUc>

Đóng góp, báo lỗi hoặc đề xuất cải thiện xin gửi qua GitHub Issues.

## Lời cảm ơn

Dự án sử dụng và kế thừa ý tưởng từ các dự án mã nguồn mở:

- [GFPGAN](https://github.com/TencentARC/GFPGAN)
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- [Colorization](https://github.com/richzhang/colorization) của Richard Zhang
- [facexlib](https://github.com/xinntao/facexlib)
- [Streamlit](https://streamlit.io/) và [OpenCV](https://opencv.org/)
