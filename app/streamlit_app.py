import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import streamlit as st

from src.ai_models import ModelUnavailable
from src.color_rules import PRESETS, preset_rule
import base64

from src.inpainting import (
    detect_defects_detail,
    inpaint,
    mask_statistics,
    normalize_mask,
)
from src.io_utils import to_rgb
from src.pipeline import PipelineConfig, restore_array
from src.preview import comparison_html
from components.mask_editor import mask_editor

st.set_page_config(
    page_title="Hoi Sinh Ky Uc",
    page_icon=None,
    layout="wide",
)

st.title("Hồi Sinh Ký Ức")
st.caption(
    "Phục chế ảnh chân dung liệt sĩ / chiến sĩ bằng xử lý ảnh số. "
    "Kết quả AI cần được kiểm tra thủ công trước khi in ấn."
)

with st.sidebar:
    no_ai = st.checkbox(
        "Chế độ demo không dùng AI",
        value=False,
        help="Tắt GFPGAN/CodeFormer/Caffe/DeOldify/Real-ESRGAN và dùng backend tự cài đặt.",
    )
    st.header("Xử lý cơ bản")
    denoise_method = st.selectbox(
        "Khử nhiễu",
        options=["median", "bilateral", "nlm", "none"],
        index=0,
        format_func=lambda value: {
            "median": "Median (nhanh)",
            "bilateral": "Bilateral (giữ chi tiết)",
            "nlm": "Non-Local Means (mạnh, chậm)",
            "none": "Không khử nhiễu",
        }[value],
    )
    denoise_strength = st.slider(
        "Cường độ khử nhiễu",
        min_value=1,
        max_value=15,
        value=3,
    )
    dip_backend = st.selectbox(
        "Backend xử lý",
        ["opencv", "manual"],
        index=0,
        format_func=lambda value: {
            "opencv": "OpenCV (mặc định)",
            "manual": "Tự cài đặt (NumPy)",
        }[value],
        help="Manual dùng thuật toán trong src/dip.py thay cho OpenCV.",
    )
    conditional = st.checkbox(
        "Pipeline có điều kiện",
        value=False,
        help="Tự điều chỉnh gamma, CLAHE, sharpen, khử nhiễu và inpaint theo phân tích ảnh.",
    )
    clahe_clip = st.slider(
        "Cân bằng tương phản (CLAHE)",
        min_value=0.0,
        max_value=5.0,
        value=2.0,
        step=0.1,
    )
    gamma = st.slider(
        "Gamma",
        min_value=0.3,
        max_value=3.0,
        value=1.08,
        step=0.05,
        help="Tăng gamma để ảnh sáng hơn; giảm để tối hơn.",
    )
    upscale = st.select_slider(
        "Phóng to",
        options=[1, 2, 4],
        value=2,
    )
    sharpen = st.slider(
        "Làm nét",
        min_value=0.0,
        max_value=2.0,
        value=0.2,
        step=0.1,
    )

    with st.expander("Tinh chỉnh chất lượng"):
        sharpen_radius = st.slider(
            "Bán kính làm nét",
            min_value=0.5,
            max_value=5.0,
            value=1.5,
            step=0.1,
            help="Bán kính nhỏ giảm quầng sáng (halo) quanh viền.",
        )
        sharpen_threshold = st.slider(
            "Ngưỡng làm nét",
            min_value=0.0,
            max_value=20.0,
            value=4.0,
            step=0.5,
            help="Chỉ làm nét vùng có chi tiết, tránh khuếch đại nhiễu.",
        )
        white_balance = st.slider(
            "Cân bằng trắng",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            help="Giảm ám màu sau khi tô màu; tăng từ từ để giữ màu da.",
        )

    with st.expander("Vá vùng hỏng"):
        inpaint_radius = st.slider(
            "Bán kính inpaint",
            min_value=1,
            max_value=10,
            value=3,
        )
        inpaint_method = st.selectbox(
            "Phương pháp inpaint",
            ["telea", "ns", "fmm_manual", "exemplar", "diffusion"],
            index=0,
            format_func=lambda value: {
                "telea": "Telea (OpenCV)",
                "ns": "Navier-Stokes (OpenCV)",
                "fmm_manual": "FMM/Telea (tự cài)",
                "exemplar": "Exemplar/Criminisi (tự cài)",
                "diffusion": "Khuếch tán (tự cài)",
            }[value],
        )
        defect_sensitivity = st.slider(
            "Độ nhạy phát hiện",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
        )
        defect_contrast_k = st.slider(
            "Ngưỡng tương phản cục bộ (k)",
            min_value=1.0,
            max_value=4.0,
            value=2.5,
            step=0.1,
        )
        defect_min_area = st.slider(
            "Diện tích tối thiểu",
            min_value=1,
            max_value=128,
            value=5,
        )
        defect_dilate = st.slider(
            "Giãn nở mask",
            min_value=0,
            max_value=4,
            value=1,
        )
        brush_size = st.slider(
            "Nét vẽ mask",
            min_value=1,
            max_value=40,
            value=8,
        )

    st.divider()
    st.header("AI nâng cao")
    face_restore = st.checkbox(
        "Phục hồi khuôn mặt (GFPGAN)",
        value=True,
        disabled=no_ai,
    )
    face_restore_engine = st.selectbox(
        "Engine phục hồi",
        options=["gfpgan", "codeformer"],
        index=0,
        format_func=lambda value: {
            "gfpgan": "GFPGAN (mặc định)",
            "codeformer": "CodeFormer (nếu đã cài)",
        }[value],
        disabled=not face_restore,
    )
    fidelity = st.slider(
        "Giữ nét gốc",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        disabled=not face_restore,
    )
    colorize = st.checkbox("Tô màu bằng AI", value=True, disabled=no_ai)
    colorize_engine = st.selectbox(
        "Bộ tô màu",
        options=["caffe", "deoldify"],
        index=0,
        format_func=lambda value: {
            "caffe": "Caffe (nhẹ, khuyên dùng)",
            "deoldify": "DeOldify (nếu đã cài)",
        }[value],
        disabled=not colorize,
    )
    color_strength = st.slider(
        "Cường độ màu",
        min_value=0.0,
        max_value=1.0,
        value=0.95,
        step=0.05,
        disabled=not colorize,
    )
    color_saturation = st.slider(
        "Độ bão hòa",
        min_value=0.0,
        max_value=2.0,
        value=1.15,
        step=0.05,
        disabled=not colorize,
        help="Tăng để màu tươi hơn; giảm nếu màu da bị gắt.",
    )
    chroma_smooth = st.slider(
        "Làm mượt màu",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        disabled=not colorize,
        help="Giảm vệt màu loang sau khi tô màu, giữ nguyên chi tiết sáng.",
    )
    color_rules_file = st.file_uploader(
        "Quy tắc màu theo vùng (JSON, tùy chọn)",
        type=["json"],
        disabled=not colorize,
    )
    preset_options = ["(không)"] + list(PRESETS)
    preset_choice = st.selectbox(
        "Preset màu quân phục",
        options=preset_options,
        index=0,
        format_func=lambda key: (
            "(không)"
            if key == "(không)"
            else f"{PRESETS[key]['label']}"
        ),
        disabled=not colorize,
        help="Đổi tông màu áo lính theo binh chủng. Cần mask vùng áo để chính xác.",
    )
    preset_strength = st.slider(
        "Cường độ preset",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.05,
        disabled=(not colorize or preset_choice == "(không)"),
    )
    color_mask_file = st.file_uploader(
        "Mask vùng áo cho preset (tùy chọn)",
        type=["png", "bmp", "tif", "tiff"],
        disabled=(not colorize or preset_choice == "(không)"),
        help="Bỏ trống để áp dụng preset cho toàn ảnh.",
    )
    use_ai_upscale = st.checkbox(
        "Upscale bằng Real-ESRGAN",
        value=upscale > 1,
        disabled=upscale == 1 or no_ai,
    )
    if no_ai:
        dip_backend = "manual"
        face_restore = False
        colorize = False
        use_ai_upscale = False
        if inpaint_method in ("telea", "ns"):
            inpaint_method = "fmm_manual"
    st.caption(
        "Mặc định đã tăng độ sáng và độ tươi. Giảm độ bão hòa nếu màu da bị gắt. "
        "Lần đầu chạy AI trên CPU có thể chậm."
    )

uploaded = st.file_uploader(
    "Tải lên ảnh chân dung",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
)

if uploaded is None:
    st.info("Chọn một ảnh để bắt đầu.")
    st.stop()

data = np.frombuffer(uploaded.read(), dtype=np.uint8)
image = cv2.imdecode(data, cv2.IMREAD_COLOR)
if image is None:
    st.error("Không đọc được ảnh. Hãy thử định dạng JPG hoặc PNG.")
    st.stop()

mask_file = st.file_uploader(
    "Mask vùng hỏng (tùy chọn, ảnh trắng đen cùng kích thước)",
    type=["png", "bmp", "tif", "tiff"],
)
auto_inpaint = st.checkbox(
    "Tự phát hiện vùng hỏng (xước/rách)",
    value=False,
    help="Tự tạo mask từ vết xước/rách rồi vá. Bỏ chọn nếu đã có mask.",
)

def _encode_png_b64(image_bgr):
    success, encoded = cv2.imencode(".png", image_bgr)
    if not success:
        return None
    return "data:image/png;base64," + base64.b64encode(
        encoded.tobytes()
    ).decode("ascii")

def _decode_png_b64(data_url):
    if not data_url or "," not in data_url:
        return None
    import base64 as _base64
    payload = data_url.split(",", 1)[1]
    raw = _base64.b64decode(payload)
    array = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(array, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        return None
    return normalize_mask(decoded, image.shape)

base_mask = np.zeros(image.shape[:2], dtype=np.uint8)
details = None
if mask_file is not None:
    mask_data = np.frombuffer(mask_file.read(), dtype=np.uint8)
    uploaded_mask = cv2.imdecode(mask_data, cv2.IMREAD_GRAYSCALE)
    if uploaded_mask is None:
        st.error("Không đọc được mask.")
        st.stop()
    if uploaded_mask.shape[:2] != image.shape[:2]:
        st.error(
            "Mask phải cùng kích thước với ảnh gốc "
            f"({image.shape[1]}×{image.shape[0]})."
        )
        st.stop()
    base_mask = normalize_mask(uploaded_mask, image.shape)
elif auto_inpaint:
    details = detect_defects_detail(
        image,
        dark_threshold=35,
        light_threshold=235,
        dilate=defect_dilate,
        min_area=defect_min_area,
        sensitivity=defect_sensitivity,
        contrast_k=defect_contrast_k,
        adaptive=True,
        local_contrast=True,
        scratch_threshold=24,
    )
    base_mask = details["mask"]

st.subheader("Mask vùng hỏng")
st.caption(
    f"Pixel khuyết điểm: {mask_statistics(base_mask)['defect_pixels']} "
    f"({mask_statistics(base_mask)['defect_ratio'] * 100:.2f}% ảnh)."
)

if details is not None:
    components = details.get("components", [])
    if components:
        st.write(
            "Thành phần phát hiện: "
            + ", ".join(
                f"{item['kind']}({item['area']}px)" for item in components[:8]
            )
        )

face_warning = False
height, width = image.shape[:2]
center = base_mask[height // 3: 2 * height // 3, width // 3: 2 * width // 3]
if center.size and (center > 0).mean() > 0.01:
    face_warning = True
    st.warning(
        "Mask chạm vùng trung tâm ảnh (có thể là khuôn mặt). "
        "Hãy kiểm tra kỹ trước khi vá."
    )
    confirm_face = st.checkbox(
        "Tôi xác nhận cho phép vá trên vùng trung tâm",
        value=False,
    )
else:
    confirm_face = True

base_bgr = cv2.cvtColor(base_mask, cv2.COLOR_GRAY2BGR)
image_b64 = _encode_png_b64(image)
mask_b64 = _encode_png_b64(base_bgr)
canvas_result = mask_editor(
    image_b64,
    mask=mask_b64,
    brush_size=brush_size,
    key="mask_editor",
)

final_mask = base_mask
if canvas_result and isinstance(canvas_result, dict) and canvas_result.get("mask"):
    decoded = _decode_png_b64(canvas_result["mask"])
    if decoded is not None:
        final_mask = decoded

if face_warning and not confirm_face:
    st.error("Cần xác nhận trước khi vá vùng trung tâm.")
    st.stop()

st.image(
    to_rgb(cv2.addWeighted(image, 0.7, base_bgr, 0.3, 0)),
    caption="Overlay mask tự động",
    width="stretch",
)

preview = inpaint(image, final_mask, radius=inpaint_radius, method=inpaint_method)
st.image(
    to_rgb(preview),
    caption="Xem trước vá vùng hỏng",
    width="stretch",
)

inpaint_mask = final_mask

color_rules = None
if color_rules_file is not None:
    try:
        color_rules = json.loads(color_rules_file.read())
        if isinstance(color_rules, dict):
            color_rules = color_rules.get("rules", [])
    except json.JSONDecodeError:
        st.error("File quy tắc màu không phải JSON hợp lệ.")
        st.stop()

if preset_choice != "(không)":
    preset_mask = None
    if color_mask_file is not None:
        preset_mask_data = np.frombuffer(color_mask_file.read(), dtype=np.uint8)
        preset_mask = cv2.imdecode(preset_mask_data, cv2.IMREAD_GRAYSCALE)
        if preset_mask is None:
            st.error("Không đọc được mask vùng áo.")
            st.stop()
        if preset_mask.shape[:2] != image.shape[:2]:
            st.error(
                "Mask vùng áo phải cùng kích thước với ảnh gốc "
                f"({image.shape[1]}×{image.shape[0]})."
            )
            st.stop()
    color_rules = list(color_rules or [])
    color_rules.append(
        preset_rule(
            preset_choice,
            mask=preset_mask,
            strength=preset_strength,
        )
    )

config = PipelineConfig(
    denoise=denoise_method,
    denoise_strength=denoise_strength,
    dip_backend=dip_backend,
    no_ai=no_ai,
    conditional=conditional,
    clahe=clahe_clip,
    gamma=gamma,
    upscale=upscale,
    sharpen=sharpen,
    sharpen_radius=sharpen_radius,
    sharpen_threshold=sharpen_threshold,
    chroma_smooth=chroma_smooth,
    white_balance=white_balance,
    inpaint_method=inpaint_method,
    inpaint_radius=inpaint_radius,
    auto_inpaint=auto_inpaint,
    face_restore=face_restore,
    face_restore_engine=face_restore_engine,
    fidelity=fidelity,
    colorize=colorize,
    colorize_engine=colorize_engine,
    color_strength=color_strength,
    color_saturation=color_saturation,
    color_rules=color_rules,
    use_ai_upscale=use_ai_upscale,
)

try:
    with st.spinner("Đang xử lý ảnh..."):
        stages = restore_array(
            image,
            config,
            inpaint_mask=inpaint_mask,
            return_stages=True,
            conditional=conditional,
        )
        result = stages["finished"]
except ModelUnavailable as exc:
    st.error(str(exc))
    st.info(
        "Cài AI bằng `pip install -r requirements-ai.txt`, "
        "tải model bằng `python scripts/download_models.py --all`, "
        "hoặc bỏ chọn các bước AI để dùng pipeline CPU."
    )
    st.stop()
except Exception as exc:
    st.error(f"Lỗi xử lý: {exc}")
    st.stop()

height, width = result.shape[:2]
st.success(f"Đã xử lý xong: {width} × {height} px")

with st.expander("Kết quả trung gian"):
    stage_names = [
        ("input", "Ảnh gốc"),
        ("preprocessed", "Tiền xử lý"),
        ("inpainted", "Vá vùng hỏng"),
        ("face_restored", "Phục hồi khuôn mặt"),
        ("colorized", "Tô màu"),
        ("upscaled", "Phóng to"),
        ("finished", "Hoàn thiện"),
    ]
    cols = st.columns(2)
    for index, (key, label) in enumerate(stage_names):
        if key in stages:
            stage_image = stages[key]
            if stage_image.shape[:2] != image.shape[:2]:
                stage_image = cv2.resize(
                    stage_image,
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
            with cols[index % 2]:
                st.image(to_rgb(stage_image), caption=label, width="stretch")
    if "condition_info" in stages:
        info = stages["condition_info"]
        st.caption(
            "Phân tích ảnh: brightness={brightness:.1f}, contrast={contrast:.1f}, "
            "sharpness={sharpness:.1f}, noise={noise:.2f}, defect_ratio={defect_ratio:.4f}".format(
                **info
            )
        )

comparison_result = result
if result.shape[:2] != image.shape[:2]:
    comparison_result = cv2.resize(
        result,
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_AREA,
    )


tab_compare, tab_side_by_side = st.tabs(
    ["Thanh trượt trước / sau", "So sánh cạnh nhau"]
)

with tab_compare:
    html, component_height = comparison_html(image, comparison_result)
    st.iframe(html, height=component_height)

with tab_side_by_side:
    left, right = st.columns(2)
    with left:
        st.subheader("Ảnh gốc")
        st.image(to_rgb(image), width="stretch")
    with right:
        st.subheader("Sau xử lý")
        st.image(to_rgb(result), width="stretch")

success, encoded = cv2.imencode(".png", result)
if success:
    st.download_button(
        label="Tải kết quả PNG",
        data=encoded.tobytes(),
        file_name="hoi_sinh_ky_uc.png",
        mime="image/png",
    )

st.warning(
    "Ảnh phục chế cần được gia đình và người có trách nhiệm kiểm tra. "
    "Không thêm huy hiệu, quân hàm hoặc chi tiết không có trong ảnh gốc."
)
