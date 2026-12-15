"""Trang Streamlit: Phuc che 7 buoc khong AI (src.pipeline_manual.restore_manual)."""

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.colorize_manual import scribbles_from_rgba
from src.filters_manual import to_gray
from src.io_utils import to_bgr, to_rgb
from src.pipeline_manual import ManualConfig, restore_manual

try:
    from streamlit_drawable_canvas import st_canvas
except Exception as exc:  # thu vien chua cai hoac khong tuong thich
    st_canvas = None
    CANVAS_IMPORT_ERROR = exc

SAMPLE_IMAGE = PROJECT_ROOT / "data" / "samples" / "chan_dung_goc.png"
SAMPLE_STROKES = PROJECT_ROOT / "config" / "strokes_example.json"
CANVAS_MAX_WIDTH = 520
# Mau goi y lay tu config/strokes_example.json (da, toc, quan phuc, nen).
PRESET_COLORS = {"Da": "#C8A28A", "Tóc": "#2D2420", "Áo": "#8C876B", "Nền": "#9E9A92"}

STAGE_LABELS = {
    "gray": "1. Ảnh xám",
    "fft": "2. Khử lưới in FFT",
    "denoise": "3. Khử nhiễu song phương",
    "inpaint": "4. Vá vùng hỏng (FMM)",
    "enhance": "5. CLAHE + gamma",
    "strokes": "6a. Nét màu gợi ý",
    "colorize": "6b. Tô màu Levin",
    "result": "7. Kết quả (IBP + làm nét)",
}
# Nhan cho buoc bi tat: o van hien (anh = anh buoc truoc) de day so buoc lien tuc.
SKIPPED_LABELS = {
    "fft": "2. Khử lưới in FFT (bỏ qua)",
    "inpaint": "4. Vá vùng hỏng (bỏ qua)",
    "colorize": "6. Tô màu (bỏ qua: không có nét gợi ý)",
}

st.set_page_config(page_title="Phục chế 7 bước (không AI)", page_icon=None, layout="wide")
st.title("Phục chế 7 bước (không AI)")
st.caption(
    "Mọi bước dùng thuật toán tự cài đặt: FFT notch, lọc song phương, FMM Telea, "
    "CLAHE, tô màu Levin 2004, phóng to IBP."
)


def _read_strokes(raw_bytes):
    data = json.loads(raw_bytes.decode("utf-8"))
    return data["strokes"] if isinstance(data, dict) else data


@st.cache_data(show_spinner=False, max_entries=4)
def _run(image_bytes, strokes_json, fft_notch, auto_inpaint, upscale, scribbles=None):
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    config = ManualConfig(
        fft_notch=fft_notch,
        auto_inpaint=auto_inpaint,
        upscale=upscale,
        strokes=json.loads(strokes_json),
    )
    return restore_manual(image, config, scribbles=scribbles)


def _strokes_overlay(base, stages):
    """Ve net goi y len anh xam (sau CLAHE) de nguoi xem thay vi tri net."""
    canvas = to_bgr(base).copy()
    mask = stages["scribble_mask"]
    canvas[mask] = stages["scribbles"][mask]
    return canvas


def _clear_sample():
    st.session_state.manual_use_sample = False


def _set_stroke_color(hex_color):
    st.session_state.manual_stroke_color = hex_color


def _clear_drawing():
    # Doi key cua canvas de xoa net tren giao dien, bo net da ap dung.
    st.session_state.manual_canvas_version += 1
    st.session_state.pop("manual_drawn", None)


def _gray_png(image, width, height):
    """Anh xam (BT.601 tu cai) lam nen canvas, thu nho bang lay mau gan nhat."""
    gray = to_gray(image)
    rows = np.minimum((np.arange(height) + 0.5) * gray.shape[0] / height, gray.shape[0] - 1).astype(int)
    cols = np.minimum((np.arange(width) + 0.5) * gray.shape[1] / width, gray.shape[1] - 1).astype(int)
    ok, encoded = cv2.imencode(".png", gray[rows[:, None], cols[None, :]])
    return encoded.tobytes()


def _drawing_panel(image, image_key):
    """Canvas ve net mau len anh xam. Tra ve (scribble_bgr, scribble_mask) da ap dung hoac None."""
    st.subheader("Vẽ nét màu gợi ý")
    if st_canvas is None:
        st.warning(f"Chưa dùng được streamlit-drawable-canvas ({CANVAS_IMPORT_ERROR}); dùng nét mẫu/JSON.")
        return None
    st.caption(
        "Vẽ vài nét lên vùng da, tóc, áo, nền rồi bấm **Tô màu với nét đã vẽ**. "
        "Không vẽ thì dùng nét mẫu hoặc file JSON như trước."
    )
    preset_cols = st.columns(len(PRESET_COLORS) + 2)
    for col, (name, hex_color) in zip(preset_cols, PRESET_COLORS.items()):
        col.button(name, key=f"manual_preset_{name}", on_click=_set_stroke_color,
                   args=(hex_color,), width="stretch")
    with preset_cols[-2]:
        color = st.color_picker("Màu nét", key="manual_stroke_color", label_visibility="collapsed")
    with preset_cols[-1]:
        stroke_width = st.slider("Độ dày nét", 2, 30, 8, key="manual_stroke_width")

    height, width = image.shape[:2]
    canvas_w = min(CANVAS_MAX_WIDTH, width)
    canvas_h = max(1, round(height * canvas_w / width))
    canvas = st_canvas(
        stroke_width=stroke_width,
        stroke_color=color,
        background_image=_gray_png(image, canvas_w, canvas_h),
        height=canvas_h,
        width=canvas_w,
        drawing_mode="freedraw",
        return_image_data=True,
        key=f"manual_canvas_{image_key}_{st.session_state.manual_canvas_version}",
    )

    apply_col, clear_col, _ = st.columns([2, 1, 3])
    if apply_col.button("Tô màu với nét đã vẽ", type="primary"):
        rgba = canvas.image_data if canvas is not None else None
        drawn = scribbles_from_rgba(rgba, image.shape) if rgba is not None else None
        if drawn is None or not drawn[1].any():
            st.warning("Chưa có nét nào trên canvas.")
        else:
            st.session_state.manual_drawn = {"image_key": image_key, "scribbles": drawn}
    clear_col.button("Xóa nét", on_click=_clear_drawing)

    applied = st.session_state.get("manual_drawn")
    if applied and applied["image_key"] == image_key:
        return applied["scribbles"]
    return None


if "manual_use_sample" not in st.session_state:
    st.session_state.manual_use_sample = False
st.session_state.setdefault("manual_canvas_version", 0)
st.session_state.setdefault("manual_stroke_color", PRESET_COLORS["Da"])

col_img, col_strokes = st.columns(2)
with col_img:
    uploaded = st.file_uploader(
        "Tải lên ảnh chân dung",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
        key="manual_image",
        on_change=_clear_sample,
    )
with col_strokes:
    strokes_file = st.file_uploader(
        "File nét màu gợi ý (JSON, tùy chọn)",
        type=["json"],
        key="manual_strokes",
        on_change=_clear_sample,
    )

if st.button("Dùng ảnh mẫu + nét mẫu"):
    st.session_state.manual_use_sample = True

opt1, opt2, opt3 = st.columns(3)
with opt1:
    fft_notch = st.checkbox("Khử lưới in FFT", value=True)
with opt2:
    auto_inpaint = st.checkbox("Tự vá vết hỏng", value=False)
    st.caption("Mask tự động có thể báo nhầm (ví dụ viền tóc, nếp áo).")
with opt3:
    upscale_x2 = st.checkbox("Phóng to x2 IBP", value=True)

if st.session_state.manual_use_sample:
    image_bytes = SAMPLE_IMAGE.read_bytes()
    strokes = _read_strokes(SAMPLE_STROKES.read_bytes())
    st.info(f"Đang dùng ảnh mẫu `{SAMPLE_IMAGE.name}` và nét mẫu `{SAMPLE_STROKES.name}`.")
elif uploaded is not None:
    image_bytes = uploaded.getvalue()
    strokes = []
    if strokes_file is not None:
        try:
            strokes = _read_strokes(strokes_file.getvalue())
        except (ValueError, KeyError) as exc:
            st.error(f"File nét màu không hợp lệ: {exc}")
            st.stop()
else:
    st.info("Tải ảnh lên hoặc bấm **Dùng ảnh mẫu + nét mẫu** để bắt đầu.")
    st.stop()

image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
if image is None:
    st.error("Không đọc được ảnh. Hãy thử định dạng JPG hoặc PNG.")
    st.stop()
drawn = _drawing_panel(image, hashlib.sha1(image_bytes).hexdigest()[:12])
if drawn is not None:
    st.info(f"Tô màu bằng nét vẽ tay ({int(drawn[1].sum())} pixel có nét).")
elif not strokes:
    st.caption("Không có nét màu gợi ý: bỏ qua bước tô màu, kết quả là ảnh xám.")

with st.spinner("Đang phục chế (CPU, khoảng 5–20 giây)..."):
    result, stages, timing = _run(
        image_bytes, json.dumps(strokes), fft_notch, auto_inpaint, 2 if upscale_x2 else 1, drawn
    )

info = stages.get("info", {})
m1, m2, m3 = st.columns(3)
m1.metric("Số đỉnh phổ FFT", info.get("fft_peaks", 0) if fft_notch else "tắt")
m2.metric("Tổng thời gian", f"{sum(timing.values()) / 1000:.1f} s")
m3.metric("Kích thước kết quả", f"{result.shape[1]}×{result.shape[0]}")
if "defect_mask" in stages:
    st.caption(f"Tỉ lệ vùng được vá: {info.get('defect_ratio', 0.0):.2%}")

grid = []
previous = None
for key in ("gray", "fft", "denoise", "inpaint", "enhance"):
    if key in stages:
        previous = stages[key]
        grid.append((STAGE_LABELS[key], previous))
    else:
        grid.append((SKIPPED_LABELS[key], previous))
if "colorize" in stages:
    grid.append((STAGE_LABELS["strokes"], _strokes_overlay(stages["enhance"], stages)))
    grid.append((STAGE_LABELS["colorize"], stages["colorize"]))
else:
    grid.append((SKIPPED_LABELS["colorize"], stages["enhance"]))
grid.append((STAGE_LABELS["result"], result))

st.subheader("Ảnh từng bước")
columns = st.columns(4)
for index, (label, stage_image) in enumerate(grid):
    with columns[index % 4]:
        st.image(to_rgb(np.asarray(stage_image, dtype=np.uint8)), caption=label, width="stretch")

left, right = st.columns([1, 2])
with left:
    st.subheader("Thời gian từng bước")
    table = pd.DataFrame(
        {"Bước": list(timing), "Thời gian (ms)": [round(v, 1) for v in timing.values()]}
    )
    st.dataframe(table, hide_index=True, width="stretch")
with right:
    st.subheader("Kết quả")
    st.image(to_rgb(result), width="stretch")
    success, encoded = cv2.imencode(".png", result)
    if success:
        st.download_button(
            label="Tải kết quả PNG",
            data=encoded.tobytes(),
            file_name="phuc_che_7_buoc.png",
            mime="image/png",
        )

st.warning(
    "Ảnh phục chế cần được gia đình và người có trách nhiệm kiểm tra. "
    "Màu sắc từ nét gợi ý là giả định, không phải màu thật của ảnh gốc."
)
