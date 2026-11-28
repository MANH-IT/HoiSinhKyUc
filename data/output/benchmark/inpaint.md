# So sanh phuong phap inpaint

Mask xoc duoc tao ngau nhien bang `synthetic_scratch_mask`, giong nhau cho moi phuong phap tren cung mot anh. Mask PSNR/SSIM duoc tinh tren hinh chu nhat bao quanh vung xoc.

| Method | PSNR (dB) | SSIM | Mask PSNR (dB) | Mask SSIM | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| telea_opencv | 49.79 | 0.9983 | 45.79 | 0.9957 | 3.5 |
| ns_opencv | 50.71 | 0.9987 | 46.71 | 0.9966 | 2.5 |
| fmm_manual | 47.98 | 0.9980 | 43.98 | 0.9947 | 204.4 |
| exemplar | 45.76 | 0.9963 | 41.76 | 0.9901 | 1391.0 |
| diffusion | 52.26 | 0.9989 | 48.26 | 0.9972 | 1729.0 |
