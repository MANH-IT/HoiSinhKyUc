from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from research.datasets.manifest import read_jsonl


def _panel(array, size):
    mode = "L" if np.asarray(array).ndim == 2 else "RGB"
    image = Image.fromarray(np.asarray(array), mode=mode)
    image.thumbnail((size, size))
    canvas = Image.new("RGB", (size, size), (24, 24, 24))
    if mode == "L":
        canvas.paste(image.convert("RGB"), ((size - image.width) // 2, (size - image.height) // 2))
    else:
        canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def _parameter_lines(row):
    lines = [
        f"sample: {row['sample_id']}",
        f"source: {row['source_id']}",
        f"profile: {row['profile']}  split: {row.get('split', '?')}",
        f"seed: {row['seed']}",
    ]
    for op in row.get("operations", []):
        lines.append(f"- {op['name']}: {op.get('params', {})}")
    return lines


def make_comparison_sheet(clean, degraded, mask, row, output_path, *, panel_size=256):
    panels = [
        ("Clean", clean),
        ("Degraded", degraded),
        ("Damage mask", mask if mask is not None else np.zeros(clean.shape[:2], dtype=np.uint8)),
    ]
    margin = 12
    header = 28
    footer = 20 + 16 * min(len(_parameter_lines(row)), 12)
    width = len(panels) * panel_size + (len(panels) + 1) * margin
    height = header + panel_size + footer
    sheet = Image.new("RGB", (width, height), (240, 240, 240))
    draw = ImageDraw.Draw(sheet)

    for index, (label, array) in enumerate(panels):
        x = margin + index * (panel_size + margin)
        sheet.paste(_panel(array, panel_size), (x, header))
        draw.text((x, 8), label, fill=(10, 10, 10))

    y = header + panel_size + 8
    for line in _parameter_lines(row)[:12]:
        draw.text((margin, y), line, fill=(20, 20, 20))
        y += 16

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, format="PNG")
    return output_path


def build_inspection_sheets(output_root, *, limit=8):
    root = Path(output_root)
    rows = read_jsonl(root / "metadata" / "samples.jsonl")
    paths = []

    for row in rows[: int(limit)]:
        clean_path = root / "generated" / row["clean_filename"]
        degraded_path = root / "generated" / row["degraded_filename"]
        with Image.open(clean_path) as image:
            clean = np.asarray(image.convert("RGB"))
        with Image.open(degraded_path) as image:
            degraded = np.asarray(image.convert("RGB"))
        mask = None
        if row.get("mask_filename"):
            mask_path = root / "generated" / row["mask_filename"]
            with Image.open(mask_path) as image:
                mask = np.asarray(image.convert("L"))
        output_path = root / "generated" / "inspection" / f"{row['sample_id']}.png"
        paths.append(
            make_comparison_sheet(clean, degraded, mask, row, output_path)
        )
    return paths
