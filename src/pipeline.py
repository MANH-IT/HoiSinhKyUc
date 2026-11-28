from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from config.settings import (
    COLORIZATION_CAFFEMODEL,
    COLORIZATION_PROTOTXT,
    COLORIZATION_PTS,
    CODEFORMER_MODEL,
    DEFAULT_CHROMA_SMOOTH,
    DEFAULT_COLOR_SATURATION,
    DEFAULT_COLOR_STRENGTH,
    DEFAULT_GAMMA,
    DEFAULT_SHARPEN,
    DEFAULT_SHARPEN_RADIUS,
    DEFAULT_SHARPEN_THRESHOLD,
    DEFAULT_WHITE_BALANCE,
    GFPGAN_MODEL,
    REALESRGAN_MODEL,
)
from src.ai_models import (
    CaffeColorizer,
    CodeFormerRestorer,
    DeOldifyColorizer,
    FaceRestorer,
    RealESRGANUpscaler,
)
from src.color_rules import apply_color_rules, load_rules
from src.inpainting import detect_defects, inpaint
from src.io_utils import load_image, save_image, to_bgr
from src.postprocess import finish
from src.preprocessing import preprocess, upscale_lanczos


@dataclass
class PipelineConfig:
    denoise: str = "median"
    denoise_strength: int = 3
    dip_backend: str = "opencv"
    conditional: bool = False
    clahe: float = 2.0
    gamma: float = DEFAULT_GAMMA
    inpaint_mask: str | None = None
    inpaint_radius: int = 3
    inpaint_method: str = "telea"
    inpaint_patch_size: int = 9
    inpaint_search_radius: int = 15
    inpaint_diffusion_iterations: int = 300
    auto_inpaint: bool = False
    auto_inpaint_dark_threshold: int = 35
    auto_inpaint_light_threshold: int = 235
    auto_inpaint_dilate: int = 2
    auto_inpaint_min_area: int = 5
    auto_inpaint_contrast_k: float = 2.5
    auto_inpaint_dust_extent: float = 0.4
    auto_inpaint_natural_area_ratio: float = 0.02
    auto_inpaint_max_area: int | None = None
    auto_inpaint_sensitivity: float = 1.0
    auto_inpaint_adaptive: bool = True
    auto_inpaint_local_contrast: bool = True
    auto_inpaint_scratch_threshold: int = 12
    auto_inpaint_scratch_kernel: int = 9
    upscale: int = 1
    sharpen: float = DEFAULT_SHARPEN
    sharpen_radius: float = DEFAULT_SHARPEN_RADIUS
    sharpen_threshold: float = DEFAULT_SHARPEN_THRESHOLD
    chroma_smooth: float = DEFAULT_CHROMA_SMOOTH
    white_balance: float = DEFAULT_WHITE_BALANCE
    face_restore: bool = False
    face_restore_engine: str = "gfpgan"
    fidelity: float = 0.7
    colorize: bool = False
    colorize_engine: str = "caffe"
    color_strength: float = DEFAULT_COLOR_STRENGTH
    color_saturation: float = DEFAULT_COLOR_SATURATION
    color_rules: list | None = None
    color_rules_file: str | None = None
    use_ai_upscale: bool = False
    gfpgan_model: str = str(GFPGAN_MODEL)
    codeformer_model: str = str(CODEFORMER_MODEL)
    realesrgan_model: str = str(REALESRGAN_MODEL)
    colorization_prototxt: str = str(COLORIZATION_PROTOTXT)
    colorization_caffemodel: str = str(COLORIZATION_CAFFEMODEL)
    colorization_pts: str = str(COLORIZATION_PTS)
    no_ai: bool = False

    def __post_init__(self):
        if not self.no_ai:
            return
        self.dip_backend = "manual"
        self.face_restore = False
        self.colorize = False
        self.use_ai_upscale = False
        if self.inpaint_method in ("telea", "ns"):
            self.inpaint_method = "fmm_manual"


def _inpaint_options(config):
    options = {
        "radius": config.inpaint_radius,
        "patch_size": config.inpaint_patch_size,
        "search_radius": config.inpaint_search_radius,
        "iterations": config.inpaint_diffusion_iterations,
    }
    if getattr(config, "dip_backend", "opencv") == "manual" and config.inpaint_method in ("telea", "ns"):
        options["method"] = "fmm_manual"
    else:
        options["method"] = config.inpaint_method
    return options


def _adjust_conditional_config(config, image):
    from src.quality import analyze

    metrics = analyze(image)
    defect_ratio = 0.0
    try:
        from src.inpainting import detect_defects

        defect_mask = detect_defects(
            image,
            dilate=0,
            implementation=getattr(config, "dip_backend", "opencv"),
        )
        defect_ratio = float(np.count_nonzero(defect_mask) / defect_mask.size)
    except Exception:
        defect_ratio = 0.0

    brightness = float(metrics.get("brightness", 128.0))
    contrast = float(metrics.get("contrast", 40.0))
    sharpness = float(metrics.get("sharpness", 100.0))
    noise = float(metrics.get("noise", 0.0))

    gamma = float(getattr(config, "gamma", 1.0))
    clahe = float(getattr(config, "clahe", 2.0))
    sharpen = float(getattr(config, "sharpen", 0.0))
    denoise = getattr(config, "denoise", "median")
    denoise_strength = int(getattr(config, "denoise_strength", 3))
    auto_inpaint = bool(getattr(config, "auto_inpaint", False))

    if brightness < 95.0:
        gamma = max(gamma, 1.12)
        clahe = max(clahe, 2.2)
    if contrast < 35.0:
        clahe = max(clahe, 2.5)
    if sharpness < 120.0:
        sharpen = max(sharpen, 0.35)
    if noise > 6.0:
        if denoise == "median":
            denoise_strength = max(denoise_strength, 5)
        elif denoise == "none":
            denoise = "median"
            denoise_strength = max(denoise_strength, 3)
    if defect_ratio > 0.015:
        auto_inpaint = True

    return replace(
        config,
        gamma=gamma,
        clahe=clahe,
        sharpen=sharpen,
        denoise=denoise,
        denoise_strength=denoise_strength,
        auto_inpaint=auto_inpaint,
    ), {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "noise": noise,
        "defect_ratio": defect_ratio,
    }


def restore_array(image, config, inpaint_mask=None, return_stages=False, conditional=None):
    if conditional is None:
        conditional = bool(getattr(config, "conditional", False))

    working_config = config
    condition_info = None
    if conditional:
        working_config, condition_info = _adjust_conditional_config(config, image)

    stages = {} if return_stages else None
    if return_stages:
        stages["input"] = np.asarray(image).copy()

    implementation = getattr(working_config, "dip_backend", "opencv")
    inpaint_options = _inpaint_options(working_config)

    result = preprocess(
        image,
        denoise_method=working_config.denoise,
        denoise_strength=working_config.denoise_strength,
        clahe_clip=working_config.clahe,
        gamma=working_config.gamma,
        implementation=implementation,
    )
    if return_stages:
        stages["preprocessed"] = result.copy()

    if inpaint_mask is not None:
        result = inpaint(result, inpaint_mask, **inpaint_options)
        if return_stages:
            stages["inpainted"] = result.copy()
    elif working_config.inpaint_mask:
        mask = load_image(working_config.inpaint_mask, grayscale=True)
        result = inpaint(result, mask, **inpaint_options)
        if return_stages:
            stages["inpainted"] = result.copy()
    elif getattr(working_config, "auto_inpaint", False):
        mask = detect_defects(
            result,
            dark_threshold=working_config.auto_inpaint_dark_threshold,
            light_threshold=working_config.auto_inpaint_light_threshold,
            dilate=working_config.auto_inpaint_dilate,
            min_area=working_config.auto_inpaint_min_area,
            max_area=working_config.auto_inpaint_max_area,
            sensitivity=working_config.auto_inpaint_sensitivity,
            adaptive=working_config.auto_inpaint_adaptive,
            local_contrast=working_config.auto_inpaint_local_contrast,
            scratch_threshold=working_config.auto_inpaint_scratch_threshold,
            scratch_kernel_size=working_config.auto_inpaint_scratch_kernel,
            contrast_k=working_config.auto_inpaint_contrast_k,
            dust_extent=working_config.auto_inpaint_dust_extent,
            natural_area_ratio=working_config.auto_inpaint_natural_area_ratio,
            implementation=implementation,
        )
        result = inpaint(result, mask, **inpaint_options)
        if return_stages:
            stages["inpainted"] = result.copy()
    elif return_stages:
        stages["inpainted"] = result.copy()

    if working_config.face_restore and not getattr(working_config, "no_ai", False):
        engine = (getattr(working_config, "face_restore_engine", "gfpgan") or "gfpgan").lower()
        if engine == "codeformer":
            result = CodeFormerRestorer(working_config.codeformer_model).restore(
                to_bgr(result),
                fidelity_weight=working_config.fidelity,
            )
        else:
            result = FaceRestorer(working_config.gfpgan_model).restore(
                to_bgr(result),
                fidelity_weight=working_config.fidelity,
            )
        if return_stages:
            stages["face_restored"] = result.copy()
    elif return_stages:
        stages["face_restored"] = result.copy()

    if working_config.colorize and not getattr(working_config, "no_ai", False):
        engine = (working_config.colorize_engine or "caffe").lower()
        if engine == "deoldify":
            result = DeOldifyColorizer().colorize(to_bgr(result))
        elif engine == "caffe":
            result = CaffeColorizer(
                working_config.colorization_prototxt,
                working_config.colorization_caffemodel,
                working_config.colorization_pts,
                color_strength=working_config.color_strength,
                saturation=working_config.color_saturation,
            ).colorize(to_bgr(result))
        else:
            raise ValueError(
                "Bo to mau khong hop le: "
                f"{working_config.colorize_engine}. Chon 'caffe' hoac 'deoldify'."
            )
        if return_stages:
            stages["colorized"] = result.copy()
    elif return_stages:
        stages["colorized"] = result.copy()

    rules = working_config.color_rules
    if working_config.color_rules_file:
        rules = load_rules(working_config.color_rules_file)
    if rules:
        result = apply_color_rules(to_bgr(result), rules)

    if working_config.upscale > 1:
        if working_config.use_ai_upscale and not getattr(working_config, "no_ai", False):
            result = RealESRGANUpscaler(working_config.realesrgan_model).upscale(
                to_bgr(result),
                outscale=working_config.upscale,
            )
        else:
            result = upscale_lanczos(result, scale=working_config.upscale)
        if return_stages:
            stages["upscaled"] = result.copy()
    elif return_stages:
        stages["upscaled"] = result.copy()

    finished = finish(
        result,
        sharpen=working_config.sharpen,
        sharpen_radius=working_config.sharpen_radius,
        sharpen_threshold=working_config.sharpen_threshold,
        chroma_smooth=working_config.chroma_smooth if working_config.colorize else 0.0,
        white_balance=working_config.white_balance,
    )
    if return_stages:
        stages["finished"] = finished.copy()
        if condition_info is not None:
            stages["condition_info"] = condition_info
        return stages
    return finished


def restore_image(
    input_path,
    output_path,
    config,
    dpi=0,
    write_metadata=False,
    metadata_status="draft",
    icc_profile=None,
    stages_dir=None,
):
    image = load_image(input_path)
    if stages_dir:
        from pathlib import Path

        stages = restore_array(image, config, return_stages=True)
        result = stages["finished"]
        stage_dir = Path(stages_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        for name, value in stages.items():
            if name == "condition_info":
                continue
            save_image(stage_dir / f"{name}.png", value)
    else:
        result = restore_array(image, config)

    if (dpi and dpi > 0) or icc_profile:
        from src.export import save_print

        save_print(
            output_path,
            result,
            dpi=dpi if dpi and dpi > 0 else 300,
            icc_profile=icc_profile,
        )
    else:
        save_image(output_path, result)

    if write_metadata:
        from src.metadata import build_record, write_sidecar
        from src.quality import analyze

        record = build_record(
            input_path,
            output_path,
            config,
            status=metadata_status,
            metrics={"before": analyze(image), "after": analyze(result)},
        )
        write_sidecar(output_path, record)
    return result
