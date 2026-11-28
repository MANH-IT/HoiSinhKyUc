from config.settings import (
    DEFAULT_CHROMA_SMOOTH,
    DEFAULT_COLOR_SATURATION,
    DEFAULT_COLOR_STRENGTH,
    DEFAULT_GAMMA,
    DEFAULT_SHARPEN,
    DEFAULT_SHARPEN_RADIUS,
    DEFAULT_SHARPEN_THRESHOLD,
    DEFAULT_WHITE_BALANCE,
)
from src.color_rules import PRESETS, load_rules, preset_rule
from src.pipeline import PipelineConfig


def add_processing_args(parser):
    parser.add_argument(
        "--denoise",
        choices=["none", "median", "nlm", "bilateral"],
        default="median",
        help="Bo loc khu nhieu (bilateral giu chi tiet tot hon)",
    )
    parser.add_argument(
        "--denoise-strength",
        type=int,
        default=3,
        help="Kich thuoc median hoac cuong do NLM/bilateral",
    )
    parser.add_argument(
        "--dip-backend",
        choices=["opencv", "manual"],
        default="opencv",
        help="Backend xu ly: opencv hoac manual (thuat toan tu cai dat)",
    )
    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="Che do demo: tat moi AI va ep dung backend manual",
    )
    parser.add_argument(
        "--conditional",
        action="store_true",
        help="Tu dieu chinh tham so theo phan tich anh",
    )
    parser.add_argument(
        "--clahe",
        type=float,
        default=2.0,
        help="Cuong do CLAHE, 0 de tat",
    )
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--inpaint-mask", default=None)
    parser.add_argument("--inpaint-radius", type=int, default=3)
    parser.add_argument(
        "--inpaint-method",
        choices=["telea", "ns", "fmm_manual", "exemplar", "diffusion"],
        default="telea",
    )
    parser.add_argument("--inpaint-patch-size", type=int, default=9)
    parser.add_argument("--inpaint-search-radius", type=int, default=15)
    parser.add_argument("--inpaint-diffusion-iterations", type=int, default=300)
    parser.add_argument("--upscale", type=int, choices=[1, 2, 4], default=1)
    parser.add_argument("--sharpen", type=float, default=DEFAULT_SHARPEN)
    parser.add_argument(
        "--sharpen-radius",
        type=float,
        default=DEFAULT_SHARPEN_RADIUS,
        help="Ban kinh unsharp mask; nho hon de giam halo",
    )
    parser.add_argument(
        "--sharpen-threshold",
        type=float,
        default=DEFAULT_SHARPEN_THRESHOLD,
        help="Nguong chi lam net vung co chi tiet, 0 de tat",
    )
    parser.add_argument(
        "--chroma-smooth",
        type=float,
        default=DEFAULT_CHROMA_SMOOTH,
        help="Lam muot kenh mau sau to mau, 0..1 (0 de tat)",
    )
    parser.add_argument(
        "--white-balance",
        type=float,
        default=DEFAULT_WHITE_BALANCE,
        help="Can bang trang nhe sau to mau, 0..1 (0 de tat)",
    )
    parser.add_argument("--face-restore", action="store_true")
    parser.add_argument(
        "--face-restore-engine",
        choices=["gfpgan", "codeformer"],
        default="gfpgan",
        help="Bo phuc hoi khuon mat: gfpgan hoac codeformer",
    )
    parser.add_argument("--fidelity", type=float, default=0.7)
    parser.add_argument("--colorize", action="store_true")
    parser.add_argument(
        "--colorize-engine",
        choices=["caffe", "deoldify"],
        default="caffe",
        help="Bo to mau: caffe (nhe) hoac deoldify (cao cap)",
    )
    parser.add_argument(
        "--color-strength",
        type=float,
        default=DEFAULT_COLOR_STRENGTH,
    )
    parser.add_argument(
        "--color-saturation",
        type=float,
        default=DEFAULT_COLOR_SATURATION,
    )
    parser.add_argument(
        "--color-rules",
        default=None,
        help="File JSON chua quy tac dieu chinh mau theo vung",
    )
    parser.add_argument(
        "--color-preset",
        choices=sorted(PRESETS),
        default=None,
        help="Preset mau quan phuc (hoi sinh mau ao linh theo lich su)",
    )
    parser.add_argument(
        "--color-preset-mask",
        default=None,
        help="File mask cho preset mau (bo trong de ap dung toan anh)",
    )
    parser.add_argument(
        "--color-preset-strength",
        type=float,
        default=None,
        help="Ghi de cuong do preset (0..1)",
    )
    parser.add_argument(
        "--auto-inpaint",
        action="store_true",
        help="Tu phat hien vet xam/rach va vá bang inpainting",
    )
    parser.add_argument(
        "--auto-inpaint-dark-threshold",
        type=int,
        default=35,
        help="Nguong phat hien vet toi (0-255)",
    )
    parser.add_argument(
        "--auto-inpaint-light-threshold",
        type=int,
        default=235,
        help="Nguong phat hien vet sang (0-255)",
    )
    parser.add_argument(
        "--auto-inpaint-dilate",
        type=int,
        default=2,
        help="Gian no mask tu dong",
    )
    parser.add_argument(
        "--auto-inpaint-min-area",
        type=int,
        default=5,
        help="Dien tich toi thieu cua vung khuyet diem",
    )
    parser.add_argument(
        "--auto-inpaint-max-area",
        type=int,
        default=0,
        help="Dien tich toi da (0 = tu dong)",
    )
    parser.add_argument(
        "--auto-inpaint-sensitivity",
        type=float,
        default=1.0,
        help="Do nhay phat hien (0.5-2.0)",
    )
    parser.add_argument(
        "--auto-inpaint-no-adaptive",
        action="store_true",
        help="Tat nguong thich nghi theo vung",
    )
    parser.add_argument(
        "--auto-inpaint-no-local-contrast",
        action="store_true",
        help="Tat loc tuong phan cuc bo",
    )
    parser.add_argument(
        "--auto-inpaint-scratch-threshold",
        type=int,
        default=24,
        help="Nguong black-hat cho vet xam",
    )
    parser.add_argument(
        "--auto-inpaint-contrast-k",
        type=float,
        default=2.5,
        help="He so do lech chuan cuc bo cho nguong thich nghi",
    )
    parser.add_argument("--use-ai-upscale", action="store_true")
    parser.add_argument("--gfpgan-model", default=None)
    parser.add_argument("--codeformer-model", default=None)
    parser.add_argument("--realesrgan-model", default=None)
    return parser


def config_from_args(args):
    config = PipelineConfig(
        denoise=args.denoise,
        denoise_strength=args.denoise_strength,
        dip_backend=args.dip_backend,
        no_ai=getattr(args, "no_ai", False),
        conditional=args.conditional,
        clahe=args.clahe,
        gamma=args.gamma,
        inpaint_mask=args.inpaint_mask,
        inpaint_radius=args.inpaint_radius,
        inpaint_method=args.inpaint_method,
        inpaint_patch_size=getattr(args, "inpaint_patch_size", 9),
        inpaint_search_radius=getattr(args, "inpaint_search_radius", 15),
        inpaint_diffusion_iterations=getattr(
            args, "inpaint_diffusion_iterations", 300
        ),
        upscale=args.upscale,
        sharpen=args.sharpen,
        sharpen_radius=args.sharpen_radius,
        sharpen_threshold=args.sharpen_threshold,
        chroma_smooth=args.chroma_smooth,
        white_balance=args.white_balance,
        face_restore=args.face_restore,
        face_restore_engine=args.face_restore_engine,
        fidelity=args.fidelity,
        colorize=args.colorize,
        colorize_engine=args.colorize_engine,
        color_strength=args.color_strength,
        color_saturation=args.color_saturation,
        color_rules_file=args.color_rules,
        auto_inpaint=args.auto_inpaint,
        auto_inpaint_dark_threshold=args.auto_inpaint_dark_threshold,
        auto_inpaint_light_threshold=args.auto_inpaint_light_threshold,
        auto_inpaint_dilate=args.auto_inpaint_dilate,
        auto_inpaint_min_area=args.auto_inpaint_min_area,
        auto_inpaint_max_area=(args.auto_inpaint_max_area if args.auto_inpaint_max_area > 0 else None),
        auto_inpaint_sensitivity=args.auto_inpaint_sensitivity,
        auto_inpaint_adaptive=not args.auto_inpaint_no_adaptive,
        auto_inpaint_local_contrast=not args.auto_inpaint_no_local_contrast,
        auto_inpaint_scratch_threshold=args.auto_inpaint_scratch_threshold,
        auto_inpaint_contrast_k=args.auto_inpaint_contrast_k,
        use_ai_upscale=args.use_ai_upscale,
    )
    if getattr(args, "gfpgan_model", None):
        config.gfpgan_model = args.gfpgan_model
    if getattr(args, "codeformer_model", None):
        config.codeformer_model = args.codeformer_model
    if getattr(args, "realesrgan_model", None):
        config.realesrgan_model = args.realesrgan_model

    preset = getattr(args, "color_preset", None)
    if preset:
        rules = list(config.color_rules or [])
        if config.color_rules_file:
            rules = load_rules(config.color_rules_file)
            config.color_rules_file = None
        rules.append(
            preset_rule(
                preset,
                mask=getattr(args, "color_preset_mask", None),
                strength=getattr(args, "color_preset_strength", None),
            )
        )
        config.color_rules = rules

    return config
