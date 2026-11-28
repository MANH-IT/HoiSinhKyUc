# So sanh phuong phap inpaint

Mask xoc duoc tao ngau nhien bang `synthetic_scratch_mask`, giong nhau cho moi phuong phap tren cung mot anh. Mask PSNR tinh tren cac pixel thuoc mask; Mask SSIM tinh tren hinh chu nhat bao quanh vung xoc vi SSIM can cau truc 2D.

| Method | PSNR (dB) | SSIM | Mask PSNR (dB) | Mask SSIM | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| telea_opencv | 49.79 | 0.9983 | 29.08 | 0.9957 | 4.5 |
| ns_opencv | 50.71 | 0.9987 | 30.00 | 0.9966 | 3.6 |
| fmm_manual | 47.98 | 0.9980 | 27.27 | 0.9947 | 244.9 |
| exemplar | 46.18 | 0.9964 | 25.47 | 0.9903 | 4511.1 |
| diffusion | 52.26 | 0.9989 | 31.55 | 0.9972 | 3068.2 |
