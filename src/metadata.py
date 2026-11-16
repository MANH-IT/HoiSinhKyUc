import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from src.pipeline import PipelineConfig


STATUS_DRAFT = "draft"
STATUS_REVIEWED = "reviewed"
STATUS_APPROVED = "approved"
VALID_STATUSES = (STATUS_DRAFT, STATUS_REVIEWED, STATUS_APPROVED)


def compute_hash(path, chunk_size=1024 * 1024):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay file: {path}")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sidecar_path(output_path):
    output_path = Path(output_path)
    return output_path.with_suffix(output_path.suffix + ".json")


def config_to_dict(config):
    if isinstance(config, PipelineConfig):
        return {
            "denoise": config.denoise,
            "denoise_strength": config.denoise_strength,
            "dip_backend": getattr(config, "dip_backend", "opencv"),
            "conditional": getattr(config, "conditional", False),
            "clahe": config.clahe,
            "gamma": config.gamma,
            "inpaint_mask": config.inpaint_mask,
            "inpaint_radius": config.inpaint_radius,
            "inpaint_method": config.inpaint_method,
            "upscale": config.upscale,
            "sharpen": config.sharpen,
            "sharpen_radius": config.sharpen_radius,
            "sharpen_threshold": config.sharpen_threshold,
            "chroma_smooth": config.chroma_smooth,
            "white_balance": config.white_balance,
            "face_restore": config.face_restore,
            "face_restore_engine": getattr(config, "face_restore_engine", "gfpgan"),
            "fidelity": config.fidelity,
            "colorize": config.colorize,
            "colorize_engine": config.colorize_engine,
            "color_strength": config.color_strength,
            "color_saturation": config.color_saturation,
            "color_rules": config.color_rules,
            "color_rules_file": config.color_rules_file,
            "use_ai_upscale": config.use_ai_upscale,
        }
    return dict(config)


def build_record(
    input_path,
    output_path,
    config,
    status=STATUS_DRAFT,
    notes="",
    reviewer=None,
    metrics=None,
):
    if status not in VALID_STATUSES:
        raise ValueError(f"Trang thai khong hop le: {status}")

    input_path = Path(input_path)
    output_path = Path(output_path)
    record = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(input_path),
            "sha256": compute_hash(input_path),
            "size_bytes": input_path.stat().st_size,
        },
        "output": {
            "path": str(output_path),
            "format": output_path.suffix.lower().lstrip(".") or "png",
        },
        "pipeline": config_to_dict(config),
        "review": {
            "status": status,
            "reviewer": reviewer,
            "notes": notes,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
    }
    if metrics is not None:
        record["metrics"] = metrics
    return record


def write_sidecar(output_path, record):
    path = sidecar_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def read_sidecar(output_path):
    path = sidecar_path(output_path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def update_status(output_path, status, reviewer=None, notes=None):
    if status not in VALID_STATUSES:
        raise ValueError(f"Trang thai khong hop le: {status}")

    record = read_sidecar(output_path)
    if record is None:
        raise FileNotFoundError(
            f"Khong tim thay sidecar metadata: {sidecar_path(output_path)}"
        )

    record.setdefault("review", {})
    record["review"]["status"] = status
    if reviewer is not None:
        record["review"]["reviewer"] = reviewer
    if notes is not None:
        record["review"]["notes"] = notes
    record["review"]["updated_at"] = datetime.now(timezone.utc).isoformat()
    write_sidecar(output_path, record)
    return record


def verify_source(record, input_path):
    if record is None:
        return False
    try:
        return compute_hash(input_path) == record["source"]["sha256"]
    except (FileNotFoundError, KeyError):
        return False


def list_pending(directory):
    directory = Path(directory)
    if not directory.exists():
        return []
    pending = []
    for sidecar in directory.rglob("*.json"):
        if not sidecar.name.endswith(".json"):
            continue
        # Only sidecars that sit next to an output image.
        image = sidecar.with_suffix("")
        if image.suffix.lower() not in {".png", ".tif", ".tiff", ".jpg", ".jpeg"}:
            continue
        try:
            record = json.loads(sidecar.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        status = record.get("review", {}).get("status")
        if status in (STATUS_DRAFT, STATUS_REVIEWED):
            pending.append((image, status))
    return pending
