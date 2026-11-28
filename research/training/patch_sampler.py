"""Deterministic, aligned patch sampling for LQ/GT/mask triplets."""

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np


class PatchSamplerError(ValueError):
    """Raised for invalid patch geometry or misaligned inputs."""


def to_nchw(image: Any, *, name: str = "image") -> np.ndarray:
    """Convert an H×W or H×W×C image into a float32 [0, 1] 1CHW array."""

    data = np.asarray(image)
    if data.ndim == 2:
        data = data[:, :, None]
    if data.ndim != 3 or data.shape[2] not in (1, 3):
        raise PatchSamplerError(f"{name} phai co dang HW hoac HWC voi 1/3 kenh")
    if data.shape[0] <= 0 or data.shape[1] <= 0:
        raise PatchSamplerError(f"{name} co kich thuoc khong hop le")
    if data.dtype == np.bool_:
        result = data.astype(np.float32)
    elif np.issubdtype(data.dtype, np.integer):
        if data.min() < 0 or data.max() > 255:
            raise PatchSamplerError(f"{name} nguyen phai nam trong [0, 255]")
        result = data.astype(np.float32) / 255.0
    else:
        values = data.astype(np.float32)
        if not np.isfinite(values).all():
            raise PatchSamplerError(f"{name} chua NaN hoac Inf")
        result = values / 255.0 if values.max() > 1.0 else values
        if result.min() < 0.0 or result.max() > 1.0:
            raise PatchSamplerError(f"{name} phai nam trong [0, 1] sau chuan hoa")
    channels = np.transpose(result, (2, 0, 1))
    return np.ascontiguousarray(channels[None, ...], dtype=np.float32)


def collate_patches(patches: Tuple[np.ndarray, ...]) -> np.ndarray:
    """Stack 1CHW patches into an NCHW batch."""

    if not patches:
        raise PatchSamplerError("danh sach patch rong")
    shapes = {tuple(patch.shape) for patch in patches}
    if len(shapes) != 1:
        raise PatchSamplerError("cac patch khong cung shape")
    return np.concatenate(patches, axis=0).astype(np.float32)


@dataclass(frozen=True)
class PatchSampler:
    """Sample equal coordinates from all three inputs of one pair."""

    patch_size: int

    def __post_init__(self) -> None:
        if int(self.patch_size) <= 0:
            raise PatchSamplerError("patch_size phai lon hon 0")

    def coordinates(
        self,
        height: int,
        width: int,
        rng: Optional[np.random.Generator] = None,
        *,
        fixed: bool = False,
    ) -> Tuple[int, int]:
        """Return (top, left); fixed mode always returns the centre crop."""

        size = int(self.patch_size)
        if size > height or size > width:
            raise PatchSamplerError("patch_size lon hon kich thuoc anh")
        if fixed:
            return (height - size) // 2, (width - size) // 2
        if rng is None:
            raise PatchSamplerError("can rng khi fixed=False")
        top = int(rng.integers(0, height - size + 1))
        left = int(rng.integers(0, width - size + 1))
        return top, left

    def sample(
        self,
        lq: np.ndarray,
        gt: np.ndarray,
        mask: Optional[np.ndarray],
        rng: Optional[np.random.Generator] = None,
        *,
        fixed: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Crop LQ, GT and mask at identical coordinates and return NCHW arrays."""

        lq_array = np.asarray(lq)
        gt_array = np.asarray(gt)
        if lq_array.shape[:2] != gt_array.shape[:2]:
            raise PatchSamplerError("LQ va GT khong khop kich thuoc khong gian")
        height, width = lq_array.shape[:2]
        top, left = self.coordinates(height, width, rng, fixed=fixed)
        size = int(self.patch_size)
        lq_patch = to_nchw(lq_array[top : top + size, left : left + size, :], name="lq")
        gt_patch = to_nchw(gt_array[top : top + size, left : left + size, :], name="gt")
        if mask is None:
            mask_patch = np.zeros((1, 1, size, size), dtype=np.float32)
        else:
            mask_array = np.asarray(mask)
            if mask_array.ndim == 3 and mask_array.shape[2] == 1:
                mask_array = mask_array[:, :, 0]
            if mask_array.ndim != 2 or mask_array.shape != (height, width):
                raise PatchSamplerError("mask phai co dang HW va khop anh")
            mask_patch = to_nchw(mask_array[top : top + size, left : left + size], name="mask")
            if mask_patch.max() > 1.0:
                mask_patch = mask_patch / 255.0
        return lq_patch, gt_patch, mask_patch
