from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_icc_profile(profile):
    if profile is None:
        return None
    if isinstance(profile, (bytes, bytearray)):
        return bytes(profile)
    text = str(profile).strip()
    if not text or text.lower() in ("none", "off", "false"):
        return None
    if text.lower() in ("srgb", "srgb-iec61966-2.1", "srgb (default)"):
        from PIL import ImageCms

        created = ImageCms.createProfile("sRGB")
        return ImageCms.ImageCmsProfile(created).tobytes()

    path = Path(text)
    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay ICC profile: {path}")
    return path.read_bytes()


def _to_rgb(image):
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_print(path, image, dpi=300, quality=95, icc_profile=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extension = path.suffix.lower()

    if dpi is not None and dpi <= 0:
        dpi = None

    save_options = {}
    if dpi:
        save_options["dpi"] = (int(dpi), int(dpi))

    if extension in (".tif", ".tiff"):
        save_options["compression"] = "tiff_lzw"
    elif extension == ".png":
        save_options["optimize"] = True
    elif extension in (".jpg", ".jpeg"):
        save_options["quality"] = int(np.clip(quality, 1, 100))
        save_options["subsampling"] = 0
    else:
        raise ValueError(
            f"Dinh dang in an khong ho tro: {extension} "
            "(chon .png, .tif hoac .jpg)"
        )

    profile_bytes = load_icc_profile(icc_profile)
    if profile_bytes:
        save_options["icc_profile"] = profile_bytes

    pil_image = Image.fromarray(_to_rgb(image))
    pil_image.save(str(path), **save_options)
    return path


def print_size(path, dpi=300):
    with Image.open(str(path)) as pil_image:
        width, height = pil_image.size
    if not dpi:
        raise ValueError("DPI phai lon hon 0")
    return (width / dpi, height / dpi)
