import json
from pathlib import Path

import cv2
import numpy as np


def _as_bgr(image):
    image = np.asarray(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _normalize_mask(mask, shape):
    if mask is None:
        return np.ones(shape[:2], dtype=np.uint8) * 255

    if isinstance(mask, (str, Path)):
        from src.io_utils import load_image

        mask = load_image(str(mask), grayscale=True)

    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.shape[:2] != shape[:2]:
        mask = cv2.resize(
            mask,
            (shape[1], shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    return (mask > 0).astype(np.uint8) * 255


def adjust_region_hsv(
    image,
    mask,
    hue_shift=0.0,
    saturation=1.0,
    value=1.0,
):
    bgr = _as_bgr(image)
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)

    binary = _normalize_mask(mask, bgr.shape)
    if not np.any(binary):
        return bgr.copy()

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
    hue = hsv[:, :, 0].astype(np.int16)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    hue = (hue + int(round(hue_shift))) % 180
    sat = np.clip(sat * float(saturation), 0, 255)
    val = np.clip(val * float(value), 0, 255)

    region = binary > 0
    hsv_result = hsv.copy()
    hsv_result[:, :, 0] = np.where(region, hue, hsv[:, :, 0])
    hsv_result[:, :, 1] = np.where(region, sat, hsv[:, :, 1])
    hsv_result[:, :, 2] = np.where(region, val, hsv[:, :, 2])

    hsv_result = np.clip(hsv_result, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv_result, cv2.COLOR_HSV2BGR)


def recolor_region(
    image,
    mask,
    target_hsv,
    strength=0.5,
):
    bgr = _as_bgr(image)
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)

    binary = _normalize_mask(mask, bgr.shape)
    if not np.any(binary):
        return bgr.copy()

    strength = float(np.clip(strength, 0.0, 1.0))
    target = np.asarray(target_hsv, dtype=np.float32).reshape(3)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    region = binary > 0

    # Circular hue blend.
    hue_diff = target[0] - hsv[:, :, 0]
    hue_diff = ((hue_diff + 90) % 180) - 90
    new_hue = hsv[:, :, 0] + hue_diff * strength
    new_hue = new_hue % 180

    new_sat = hsv[:, :, 1] + (target[1] - hsv[:, :, 1]) * strength
    new_sat = np.clip(new_sat, 0, 255)

    # Keep luminance (V) mostly intact to preserve texture.
    new_val = hsv[:, :, 2]

    hsv[:, :, 0] = np.where(region, new_hue, hsv[:, :, 0])
    hsv[:, :, 1] = np.where(region, new_sat, hsv[:, :, 1])
    hsv[:, :, 2] = np.where(region, new_val, hsv[:, :, 2])

    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def apply_color_rules(image, rules):
    result = _as_bgr(image).copy()
    if not rules:
        return result

    for rule in rules:
        rule = dict(rule)
        mask = rule.get("mask", None)
        if "target_color" in rule or "target_hsv" in rule:
            target = rule.get("target_color", rule.get("target_hsv"))
            result = recolor_region(
                result,
                mask,
                target,
                strength=rule.get("strength", 0.5),
            )
        else:
            result = adjust_region_hsv(
                result,
                mask,
                hue_shift=rule.get("hue_shift", 0.0),
                saturation=rule.get("saturation", 1.0),
                value=rule.get("value", 1.0),
            )
    return result


def load_rules(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay file quy tac mau: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = data.get("rules", [])
    if not isinstance(data, list):
        raise ValueError("File quy tac mau phai la danh sach hoac object co khoa 'rules'")
    return data


# Preset color references for common Vietnamese military uniforms
# (OpenCV HSV scale: H 0-179, S 0-255, V 0-255).
PRESETS = {
    "olive_uniform": {
        "label": "Lục quân (xanh olive)",
        "description": "Áo lính bộ binh màu xanh olive, phổ biến nhất.",
        "target_color": [45, 90, 80],
        "strength": 0.6,
    },
    "jungle_green": {
        "label": "Rằn ri / rừng núi",
        "description": "Xanh rêu đậm cho quân phục dã chiến rừng núi.",
        "target_color": [60, 130, 60],
        "strength": 0.6,
    },
    "khaki_uniform": {
        "label": "Kaki vàng",
        "description": "Quân phục kaki thời kháng chiến chống Pháp.",
        "target_color": [25, 60, 140],
        "strength": 0.6,
    },
    "navy_uniform": {
        "label": "Hải quân (xanh đen)",
        "description": "Quân phục hải quân xanh nước biển đậm.",
        "target_color": [110, 120, 60],
        "strength": 0.6,
    },
    "coast_guard_blue": {
        "label": "Cảnh sát biển",
        "description": "Xanh biển sáng hơn, dùng cho lực lượng cảnh sát biển.",
        "target_color": [100, 150, 110],
        "strength": 0.6,
    },
    "air_force_blue": {
        "label": "Không quân (xanh da trời)",
        "description": "Quân phục phòng không - không quân màu xanh da trời.",
        "target_color": [105, 95, 140],
        "strength": 0.55,
    },
    "border_guard_green": {
        "label": "Biên phòng (xanh lá đậm)",
        "description": "Quân phục bộ đội biên phòng xanh lá đậm.",
        "target_color": [55, 120, 70],
        "strength": 0.6,
    },
    "police_green": {
        "label": "Công an (xanh rêu)",
        "description": "Trang phục công an nhân dân màu xanh rêu.",
        "target_color": [40, 110, 75],
        "strength": 0.6,
    },
    "militia_brown": {
        "label": "Dân quân tự vệ (nâu đất)",
        "description": "Áo dân quân tự vệ màu nâu đất.",
        "target_color": [15, 90, 95],
        "strength": 0.6,
    },
    "dark_green": {
        "label": "Xanh rêu đậm",
        "description": "Tông xanh lá tối cho ảnh mờ, thiếu sáng.",
        "target_color": [50, 100, 55],
        "strength": 0.55,
    },
}


def preset_names():
    return list(PRESETS)


def preset_rule(preset_name, mask=None, strength=None):
    if preset_name not in PRESETS:
        raise ValueError(f"Preset khong ho tro: {preset_name}")
    preset = PRESETS[preset_name]
    rule = {
        "name": preset["label"],
        "mask": mask,
        "target_color": list(preset["target_color"]),
        "strength": preset["strength"] if strength is None else strength,
    }
    return rule


def apply_preset(image, mask, preset_name, strength=None):
    return apply_color_rules(image, [preset_rule(preset_name, mask, strength)])
