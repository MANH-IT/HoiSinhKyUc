"""Benchmark phuc che anh: tao suy giam tong hop, chay tung phuong phap va
do PSNR/SSIM so voi anh sach cung cac chi so khong tham chieu.

Cach lam nay tao ground-truth co kiem soat: tu anh sach, them mo + nhieu +
giam tuong phan, sau do do muc phuc hoi cua tung thuat toan.
"""

import csv
import time
from pathlib import Path

import cv2
import numpy as np

from src import dip
from src.batch import collect_images
from src.inpainting import inpaint
from src.io_utils import load_image
from src.metrics import evaluate, no_reference_metrics
from src.preprocessing import enhance_contrast, preprocess, unsharp_mask
from src.quality import colorfulness, noise, sharpness


def _histeq_opencv(image):
    if image.ndim == 2:
        return cv2.equalizeHist(image)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def method_registry():
    return {
        "identity": lambda image: image.copy(),
        "median_opencv": lambda image: cv2.medianBlur(image, 3),
        "median_manual": lambda image: dip.median_filter(image, 3),
        "gaussian_opencv": lambda image: cv2.GaussianBlur(image, (5, 5), 1.0),
        "gaussian_manual": lambda image: dip.gaussian_blur(image, 5, 1.0),
        "clahe_opencv": lambda image: enhance_contrast(image, clip_limit=2.0),
        "clahe_manual": lambda image: dip.clahe(image, 2.0, (8, 8)),
        "histeq_opencv": _histeq_opencv,
        "histeq_manual": dip.histogram_equalization,
        "unsharp": lambda image: unsharp_mask(image, amount=0.8, radius=1.5),
        "preprocess_opencv": lambda image: preprocess(
            image,
            gamma=1.0,
            implementation="opencv",
        ),
        "preprocess_manual": lambda image: preprocess(
            image,
            gamma=1.0,
            implementation="manual",
        ),
    }


def default_methods():
    return list(method_registry())


def degrade(
    image,
    seed=0,
    blur_sigma=1.2,
    noise_sigma=12.0,
    contrast=0.7,
    brightness=-10.0,
):
    array = np.asarray(image).astype(np.float64)
    if blur_sigma > 0:
        array = dip.gaussian_blur_float(array, size=5, sigma=blur_sigma)

    array = (array - 127.5) * float(contrast) + 127.5 + float(brightness)

    if noise_sigma > 0:
        rng = np.random.default_rng(seed)
        array = array + rng.normal(0.0, float(noise_sigma), array.shape)

    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def _measure(reference, result, elapsed_ms):
    values = evaluate(reference, result)
    values.update(
        {
            "sharpness": sharpness(result),
            "noise": noise(result),
            "colorfulness": colorfulness(result),
            "time_ms": elapsed_ms,
        }
    )
    values.update(no_reference_metrics(result))
    return values


def benchmark_images(
    images,
    methods=None,
    seed=0,
    repeat=3,
    degrade_params=None,
):
    registry = method_registry()
    selected = list(methods) if methods is not None else list(registry)

    unknown = [name for name in selected if name not in registry]
    if unknown:
        raise ValueError(f"Phuong phap khong ho tro: {', '.join(unknown)}")

    params = dict(degrade_params or {})
    params.pop("seed", None)

    rows = []
    for index, reference in enumerate(images):
        degraded = degrade(reference, seed=seed + index, **params)
        for name in selected:
            func = registry[name]
            elapsed = []
            result = None
            for _ in range(max(1, int(repeat))):
                start = time.perf_counter()
                result = func(degraded.copy())
                elapsed.append((time.perf_counter() - start) * 1000.0)
            values = _measure(reference, result, float(np.median(elapsed)))
            values["method"] = name
            values["image"] = index
            rows.append(values)
    return rows


def summarize(rows):
    order = []
    grouped = {}
    for row in rows:
        method = row["method"]
        if method not in grouped:
            grouped[method] = []
            order.append(method)
        grouped[method].append(row)

    summary = []
    for method in order:
        group = grouped[method]
        item = {"method": method, "images": len(group)}
        for key in (
            "psnr",
            "ssim",
            "mse",
            "mae",
            "entropy",
            "sharpness",
            "noise",
            "colorfulness",
            "brisque",
            "niqe",
            "time_ms",
        ):
            values = [row.get(key) for row in group if row.get(key) is not None]
            item[key] = float(np.mean(values)) if values else None
        summary.append(item)
    return summary


def _fmt(value, digits=2):
    if value is None:
        return "-"
    if isinstance(value, float) and not np.isfinite(value):
        return "inf"
    return f"{value:.{digits}f}"


def format_markdown(summary):
    header = (
        "| Method | PSNR (dB) | SSIM | Entropy | Sharpness | Noise "
        "| Colorfulness | BRISQUE | NIQE | Time (ms) |"
    )
    separator = (
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [header, separator]
    for row in summary:
        lines.append(
            "| {method} | {psnr} | {ssim} | {entropy} | {sharpness} "
            "| {noise} | {colorfulness} | {brisque} | {niqe} | {time} |".format(
                method=row["method"],
                psnr=_fmt(row.get("psnr")),
                ssim=_fmt(row.get("ssim"), 4),
                entropy=_fmt(row.get("entropy"), 3),
                sharpness=_fmt(row.get("sharpness"), 1),
                noise=_fmt(row.get("noise")),
                colorfulness=_fmt(row.get("colorfulness")),
                brisque=_fmt(row.get("brisque")),
                niqe=_fmt(row.get("niqe")),
                time=_fmt(row.get("time_ms"), 1),
            )
        )
    return "\n".join(lines)


def write_csv(path, summary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "method",
        "images",
        "psnr",
        "ssim",
        "mse",
        "mae",
        "entropy",
        "sharpness",
        "noise",
        "colorfulness",
        "brisque",
        "niqe",
        "time_ms",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in summary:
            writer.writerow({key: row.get(key) for key in columns})
    return path


def load_images(input_path, limit=0, recursive=False, max_size=0):
    paths = collect_images(input_path, recursive=recursive)
    if limit and limit > 0:
        paths = paths[: int(limit)]

    images = []
    for path in paths:
        image = load_image(path)
        if max_size and max_size > 0:
            height, width = image.shape[:2]
            scale = float(max_size) / max(height, width)
            if scale < 1.0:
                image = cv2.resize(
                    image,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA,
                )
        images.append(image)
    return images


def run_benchmark(
    input_path,
    methods=None,
    seed=0,
    repeat=3,
    limit=0,
    recursive=False,
    max_size=0,
    degrade_params=None,
):
    images = load_images(
        input_path,
        limit=limit,
        recursive=recursive,
        max_size=max_size,
    )
    if not images:
        raise ValueError(f"Khong tim thay anh trong: {input_path}")
    rows = benchmark_images(
        images,
        methods=methods,
        seed=seed,
        repeat=repeat,
        degrade_params=degrade_params,
    )
    return summarize(rows)


def inpaint_methods():
    return {
        "telea_opencv": lambda image, mask: inpaint(image, mask, method="telea"),
        "ns_opencv": lambda image, mask: inpaint(image, mask, method="ns"),
        "fmm_manual": lambda image, mask: inpaint(image, mask, method="fmm_manual"),
        "exemplar": lambda image, mask: inpaint(image, mask, method="exemplar"),
        "diffusion": lambda image, mask: inpaint(image, mask, method="diffusion"),
    }


def synthetic_scratch_mask(shape, seed=0):
    height, width = shape[:2]
    rng = np.random.default_rng(seed)
    mask = np.zeros((height, width), dtype=np.uint8)
    for _ in range(4):
        start_y = int(rng.integers(5, max(6, height - 5)))
        start_x = int(rng.integers(5, max(6, width // 3)))
        length = int(rng.integers(max(8, width // 6), max(9, width // 2)))
        end_x = min(width - 5, start_x + length)
        end_y = int(np.clip(start_y + rng.integers(-14, 15), 4, height - 5))
        cv2.line(mask, (start_x, start_y), (end_x, end_y), 255, 2)
    return mask


def _mask_region(mask):
    points = np.argwhere(mask > 0)
    if points.size == 0:
        return np.s_[:, :]
    top = max(0, int(points[:, 0].min()) - 2)
    bottom = min(mask.shape[0], int(points[:, 0].max()) + 3)
    left = max(0, int(points[:, 1].min()) - 2)
    right = min(mask.shape[1], int(points[:, 1].max()) + 3)
    return np.s_[top:bottom, left:right]


def _masked_psnr(reference, result, mask):
    selected = mask > 0
    difference = result[selected].astype(np.float64) - reference[selected].astype(np.float64)
    mse = float(np.mean(difference * difference)) if selected.any() else 0.0
    if mse <= 0.0:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))


def benchmark_inpaint(images, methods=None, seed=0, repeat=1):
    registry = inpaint_methods()
    selected = list(methods) if methods is not None else list(registry)
    unknown = [name for name in selected if name not in registry]
    if unknown:
        raise ValueError(f"Phuong phap khong ho tro: {', '.join(unknown)}")

    rows = []
    for index, reference in enumerate(images):
        reference = np.asarray(reference)
        mask = synthetic_scratch_mask(reference.shape, seed=seed + index)
        region = _mask_region(mask)
        for name in selected:
            elapsed = []
            result = None
            for _ in range(max(1, int(repeat))):
                start = time.perf_counter()
                result = registry[name](reference.copy(), mask.copy())
                elapsed.append((time.perf_counter() - start) * 1000.0)
            full = evaluate(reference, result)
            local = evaluate(reference[region], result[region])
            rows.append(
                {
                    "method": name,
                    "image": index,
                    "psnr": full.get("psnr"),
                    "ssim": full.get("ssim"),
                    "masked_psnr": _masked_psnr(reference, result, mask),
                    "masked_ssim": local.get("ssim"),
                    "time_ms": float(np.median(elapsed)),
                }
            )
    return rows


def summarize_inpaint(rows):
    order = []
    grouped = {}
    for row in rows:
        if row["method"] not in grouped:
            order.append(row["method"])
            grouped[row["method"]] = []
        grouped[row["method"]].append(row)

    summary = []
    for method in order:
        group = grouped[method]
        item = {"method": method, "images": len(group)}
        for key in ("psnr", "ssim", "masked_psnr", "masked_ssim", "time_ms"):
            values = [row[key] for row in group if row.get(key) is not None]
            item[key] = float(np.mean(values)) if values else None
        summary.append(item)
    return summary


def format_inpaint_markdown(summary):
    lines = [
        "| Method | PSNR (dB) | SSIM | Mask PSNR (dB) | Mask SSIM | Time (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            "| {method} | {psnr} | {ssim} | {masked_psnr} | {masked_ssim} | {time} |".format(
                method=row["method"],
                psnr=_fmt(row.get("psnr")),
                ssim=_fmt(row.get("ssim"), 4),
                masked_psnr=_fmt(row.get("masked_psnr")),
                masked_ssim=_fmt(row.get("masked_ssim"), 4),
                time=_fmt(row.get("time_ms"), 1),
            )
        )
    return "\n".join(lines)


def run_inpaint_benchmark(
    input_path,
    methods=None,
    seed=0,
    repeat=1,
    limit=0,
    recursive=False,
    max_size=0,
):
    images = load_images(
        input_path,
        limit=limit,
        recursive=recursive,
        max_size=max_size,
    )
    if not images:
        raise ValueError(f"Khong tim thay anh trong: {input_path}")
    rows = benchmark_inpaint(
        images,
        methods=methods,
        seed=seed,
        repeat=repeat,
    )
    return summarize_inpaint(rows)


def write_inpaint_markdown(path, summary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "# So sanh phuong phap inpaint\n\n"
        "Mask xoc duoc tao ngau nhien bang `synthetic_scratch_mask`, "
        "giong nhau cho moi phuong phap tren cung mot anh. "
        "Mask PSNR tinh tren cac pixel thuoc mask; Mask SSIM tinh tren hinh "
        "chu nhat bao quanh vung xoc vi SSIM can cau truc 2D.\n\n"
        + format_inpaint_markdown(summary)
        + "\n"
    )
    path.write_text(content, encoding="utf-8")
    return path
