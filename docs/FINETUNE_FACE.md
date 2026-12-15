# Fine-tune phục hồi khuôn mặt (GFPGAN / CodeFormer)

> Tài liệu này hướng dẫn fine-tune model phục hồi khuôn mặt bằng repo gốc.
> Dự án này **không chứa code huấn luyện**; chỉ dùng để chuẩn bị dữ liệu và chạy
> inference.

## 0. Môi trường hiện tại

- GPU: RTX 3050 Laptop, **4 GB VRAM**.
- PyTorch: `2.14.1+cu130`, CUDA khả dụng.
- Dataset đã chuẩn bị: `data/face_dataset/` (GT/LQ 512px), sinh từ
  `kich_ban/chuan_bi_bo_du_lieu_mat.py`.

> **Cảnh báo thực tế:** 4 GB VRAM **không đủ** để train GFPGAN/CodeFormer ở cấu
> hình gốc (512px, StyleGAN2 + arcface). Có thể thử batch 1 nhưng rất dễ OOM.
> Nên coi đây là thử nghiệm nhỏ; train nghiêm túc cần GPU ≥ 12–24 GB hoặc cloud.

## 1. Điểm quan trọng về dữ liệu

Cả GFPGAN và CodeFormer **sinh ảnh suy giảm (LQ) on-the-fly** khi train. Vì vậy
chỉ cần trỏ vào thư mục **GT**:

```
data/face_dataset/train/gt   # ảnh mặt sạch 512x512
data/face_dataset/val/gt
data/face_dataset/val/lq
```

Các thư mục `lq` chỉ dùng cho validation/đánh giá, không bắt buộc khi train.

Tạo dataset (nếu chưa có):

```bash
python kich_ban/chuan_bi_bo_du_lieu_mat.py \
  --input data/raw/public/pouya-haghi__celeba-hq-1k \
  --output data/face_dataset --size 512 --variants 2 --val-ratio 0.1 --no-detect
```

> Với ảnh chân dung thật của dự án, đặt vào `data/raw/portraits/` và bỏ
> `--no-detect` để tự crop khuôn mặt. Phải có sự đồng ý của gia đình.

### Sinh config low-VRAM tự động

Sau khi clone repo gốc, dùng script để tạo config `num_gpu: 1`,
`batch_size_per_gpu: 1`, `num_worker_per_gpu: 2` và trỏ đúng dataset:

```bash
# GFPGAN
python kich_ban/tao_cau_hinh_tinh_chinh.py --kind gfpgan \
  --base /path/to/GFPGAN/options/train_gfpgan_v1_simple.yml

# CodeFormer
python kich_ban/tao_cau_hinh_tinh_chinh.py --kind codeformer \
  --base /path/to/CodeFormer/options/CodeFormer_stage2.yml
```

File `<ten_goc>_finetune.yml` được tạo cạnh config gốc. Kiểm tra lại
`dataroot_gt`/`num_gpu` trước khi chạy.

## 2. Fine-tune GFPGAN

Repo: <https://github.com/TencentARC/GFPGAN>

```bash
git clone https://github.com/TencentARC/GFPGAN.git
cd GFPGAN
pip install -r requirements.txt
python setup.py develop
```

Tải model khởi tạo vào `experiments/pretrained_models/`:

- `StyleGAN2_512_Cmul1_FFHQ_B12G4_scratch_800k.pth`
- `FFHQ_eye_mouth_landmarks_512.pth`
- `arcface_resnet18.pth`

(link tải trong mục **Training → Procedures** của README repo gốc)

Sửa `options/train_gfpgan_v1_simple.yml` (bản không cần landmarks):

```yaml
num_gpu: 1
datasets:
  train:
    type: FFHQDegradationDataset
    dataroot_gt: /duong/dan/DuAn_HoiSinhKyUc/data/face_dataset/train/gt
    out_size: 512
    batch_size_per_gpu: 1      # 4GB VRAM
    num_worker_per_gpu: 2
  val:
    type: PairedImageDataset
    dataroot_lq: /duong/dan/DuAn_HoiSinhKyUc/data/face_dataset/val/lq
    dataroot_gt: /duong/dan/DuAn_HoiSinhKyUc/data/face_dataset/val/gt
```

Chạy train (1 GPU):

```bash
python -m torch.distributed.launch --nproc_per_node=1 --master_port=22021 \
  gfpgan/train.py -opt options/train_gfpgan_v1_simple.yml --launcher pytorch
```

Nếu OOM: giảm `batch_size_per_gpu` (đã là 1), giảm `num_worker_per_gpu`,
hoặc chuyển sang 256px + StyleGAN2 bản 256 (cần đổi `out_size` tương ứng).

## 3. Fine-tune CodeFormer

Repo: <https://github.com/sczhou/CodeFormer>

```bash
git clone https://github.com/sczhou/CodeFormer.git
cd CodeFormer
pip install -r requirements.txt
python basicsr/setup.py develop
```

Tải trước VQGAN + latent code (Releases v0.1.0) để bỏ qua Stage I, hoặc tự train
VQGAN nếu cần.

Sửa `options/CodeFormer_stage2.yml`:

```yaml
num_gpu: 1
datasets:
  train:
    type: FFHQBlindDataset
    dataroot_gt: /duong/dan/DuAn_HoiSinhKyUc/data/face_dataset/train/gt
    in_size: 512
    gt_size: 512
    batch_size_per_gpu: 1      # 4GB VRAM
    num_worker_per_gpu: 2
```

Train Stage II (CodeFormer w=0):

```bash
python -m torch.distributed.launch --nproc_per_node=1 --master_port=4322 \
  basicsr/train.py -opt options/CodeFormer_stage2.yml --launcher pytorch
```

Sau đó Stage III (`options/CodeFormer_stage3.yml`, cổng 4323) để học module điều
khiển w=1.

## 4. Gợi ý giảm VRAM

- `--nproc_per_node=1`, `batch_size_per_gpu: 1`.
- Giảm `num_worker_per_gpu` xuống 1–2.
- Dùng ảnh 256px thay 512px (đổi cả `out_size`/`gt_size` và model StyleGAN/VQGAN
  tương ứng).
- Tắt validation trong lúc train nếu OOM.
- Đóng ứng dụng khác dùng GPU (trình duyệt, Streamlit…).

## 5. Sau khi train

- Checkpoint nằm trong `experiments/` của repo train.
- Copy `.pth` về `models/` của dự án và dùng qua adapter:
  `--face-restore --face-restore-engine gfpgan --gfpgan-model models/<file>.pth`.
- Luôn so sánh output với ảnh gốc và kiểm duyệt thủ công trước khi in.

## 6. Giấy phép

- GFPGAN: Apache-2.0.
- CodeFormer: NTU S-Lab License 1.0 (hạn chế thương mại — đọc kỹ).
- Dataset công khai (CelebA-HQ/FFHQ): kiểm tra license từng bộ trước khi dùng.
