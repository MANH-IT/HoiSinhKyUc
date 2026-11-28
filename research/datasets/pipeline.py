from pathlib import Path

import numpy as np
from PIL import Image

from research.datasets import degradation as deg
from research.datasets.config import (
    ENGINE_VERSION,
    OPERATION_ORDER,
    PROFILES,
    derive_seed,
    make_storage,
    validate_profile,
)
from research.datasets.ingest import load_image, sha256_file
from research.datasets.manifest import make_sample_metadata, read_jsonl, write_json, write_jsonl


def _uniform(rng, value_range):
    return float(rng.uniform(float(value_range[0]), float(value_range[1])))


def _integer(rng, value_range):
    return int(rng.integers(int(value_range[0]), int(value_range[1]) + 1))


def sample_operations(profile, seed, *, shuffle=True):
    profile = validate_profile(profile)
    rng = np.random.default_rng(int(seed))
    selected = []
    for name in OPERATION_ORDER:
        if rng.random() <= float(profile[name]["probability"]):
            selected.append(name)
    if shuffle:
        non_jpeg = [name for name in selected if name != "jpeg"]
        rng.shuffle(non_jpeg)
        ordered = non_jpeg + (["jpeg"] if "jpeg" in selected else [])
    else:
        ordered = [name for name in OPERATION_ORDER if name in selected]

    operations = []
    for index, name in enumerate(ordered):
        config = profile[name]
        params = {}
        if name == "noise":
            params["sigma"] = round(_uniform(rng, config["sigma_range"]), 6)
        elif name == "blur":
            sigma = _uniform(rng, config["sigma_range"])
            params["sigma"] = round(sigma, 6)
            params["radius"] = max(1, int(np.ceil(3.0 * sigma)))
        elif name == "resolution":
            params["scale"] = round(_uniform(rng, config["scale_range"]), 6)
            params["down_filter"] = "BILINEAR"
            params["up_filter"] = "BICUBIC"
        elif name == "scratches":
            params["count"] = _integer(rng, config["count_range"])
            params["width_range"] = list(config["width_range"])
            params["length_range"] = list(config["length_range"])
            params["intensity_range"] = list(config["intensity_range"])
        elif name == "missing":
            params["count"] = _integer(rng, config["count_range"])
            params["area_range"] = list(config["area_range"])
            params["irregularity_range"] = list(config["irregularity_range"])
            params["fill_level"] = round(
                _uniform(rng, config["fill_level_range"]), 6
            )
        elif name == "fading":
            params["brightness"] = round(
                _uniform(rng, config["brightness_range"]), 6
            )
            params["contrast"] = round(_uniform(rng, config["contrast_range"]), 6)
            params["gamma"] = round(_uniform(rng, config["gamma_range"]), 6)
        elif name == "jpeg":
            params["quality"] = _integer(rng, config["quality_range"])
            params["subsampling"] = int(
                rng.choice(np.asarray(config["subsampling_options"], dtype=np.int64))
            )
        operations.append(
            {
                "name": name,
                "params": params,
                "seed_index": index,
                "seed": derive_seed(int(seed), name, index),
            }
        )
    return operations


def compose_degradation(image, operations):
    current = np.asarray(image).copy()
    damage_mask = np.zeros(current.shape[:2], dtype=np.uint8)

    for operation in operations:
        name = operation["name"]
        params = operation["params"]
        seed = int(operation["seed"])

        if name == "noise":
            current = deg.add_gaussian_noise(
                current,
                sigma=params["sigma"],
                seed=seed,
            )
        elif name == "blur":
            current = deg.gaussian_blur_degradation(
                current,
                sigma=params["sigma"],
                radius=params.get("radius"),
            )
        elif name == "resolution":
            current = deg.resolution_degradation(
                current,
                scale=params["scale"],
                down_filter=params.get("down_filter", "BILINEAR"),
                up_filter=params.get("up_filter", "BICUBIC"),
            )
        elif name == "fading":
            current = deg.apply_fading(
                current,
                brightness=params["brightness"],
                contrast=params["contrast"],
                gamma=params["gamma"],
            )
        elif name == "scratches":
            current, scratch_mask, details = deg.add_scratches(
                current,
                count=params["count"],
                width_range=params["width_range"],
                length_range=params["length_range"],
                intensity_range=params["intensity_range"],
                seed=seed,
            )
            operation["details"] = details
            damage_mask = np.maximum(damage_mask, scratch_mask)
        elif name == "missing":
            missing_mask, details = deg.create_missing_mask(
                current,
                count=params["count"],
                area_range=params["area_range"],
                irregularity_range=params["irregularity_range"],
                seed=seed,
            )
            operation["details"] = details
            current = deg.apply_missing_mask(
                current,
                missing_mask,
                fill_level=params["fill_level"],
                noise_sigma=0.0,
                seed=seed,
            )
            damage_mask = np.maximum(damage_mask, missing_mask)
        elif name == "jpeg":
            current = deg.jpeg_compression(
                current,
                quality=params["quality"],
                subsampling=params["subsampling"],
            )
        else:
            raise ValueError(f"operation khong duoc ho tro: {name}")

    return current, damage_mask


def _safe_name(value):
    return str(value).replace("/", "__").replace("\\", "__").replace(" ", "_")


def _save_array(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if np.asarray(array).ndim == 2 else "RGB"
    Image.fromarray(np.asarray(array), mode=mode).save(path, format="PNG")
    return path


def generate_pair(
    source,
    output_root,
    *,
    profile_name,
    profile,
    seed,
    split,
    index=0,
):
    root = make_storage(output_root)
    profile = validate_profile(profile)
    loaded = load_image(source["source_path"])
    clean = loaded["array"]

    operations = sample_operations(profile, seed)
    degraded, mask = compose_degradation(clean, operations)

    safe_source = _safe_name(source["source_id"])
    sample_id = f"{safe_source}__{_safe_name(profile_name)}__{seed}"
    clean_name = f"clean/{sample_id}.png"
    degraded_name = f"degraded/{sample_id}.png"
    mask_name = f"masks/{sample_id}.png" if np.any(mask) else None

    clean_path = _save_array(root / "generated" / clean_name, clean)
    degraded_path = _save_array(root / "generated" / degraded_name, degraded)
    if mask_name is not None:
        _save_array(root / "generated" / mask_name, mask)

    metadata = make_sample_metadata(
        source,
        sample_id=sample_id,
        seed=int(seed),
        profile=profile_name,
        operations=operations,
        clean_filename=clean_name,
        degraded_filename=degraded_name,
        mask_filename=mask_name,
        width=loaded["width"],
        height=loaded["height"],
        mode=loaded["mode"],
    )
    metadata["split"] = split
    metadata["source_index"] = int(index)
    metadata["sha256_clean"] = sha256_file(clean_path)
    metadata["sha256_degraded"] = sha256_file(degraded_path)
    if mask_name is not None:
        metadata["sha256_mask"] = sha256_file(root / "generated" / mask_name)
    return metadata


def generate_dataset(
    source_manifest,
    output_root,
    splits,
    *,
    profile_name="moderate",
    seed=20261125,
    split="train",
    start=0,
    limit=8,
    append=False,
):
    if profile_name not in PROFILES:
        raise ValueError("profile khong ton tai")
    limit = int(limit)
    if limit < 1 or limit > 64:
        raise ValueError("limit phai nam trong [1, 64]")
    start = int(start)
    if start < 0:
        raise ValueError("start khong duoc am")

    root = make_storage(output_root)
    source_ids = splits.get(split, [])
    source_map = {
        str(source["source_id"]): source
        for source in source_manifest.get("sources", [])
    }
    selected = [
        source_map[source_id]
        for source_id in source_ids[start : start + limit]
        if source_id in source_map
    ]

    rows = []
    for index, source in enumerate(selected, start=start):
        sample_seed = derive_seed(int(seed), "sample", index)
        rows.append(
            generate_pair(
                source,
                root,
                profile_name=profile_name,
                profile=PROFILES[profile_name],
                seed=sample_seed,
                split=split,
                index=index,
            )
        )

    metadata_path = root / "metadata" / "samples.jsonl"
    existing = read_jsonl(metadata_path) if append and metadata_path.exists() else []
    known_ids = {row["sample_id"] for row in existing}
    all_rows = existing + [row for row in rows if row["sample_id"] not in known_ids]
    write_jsonl(metadata_path, all_rows)
    summary = {
        "engine_version": ENGINE_VERSION,
        "profile": profile_name,
        "seed": int(seed),
        "split": split,
        "start": start,
        "limit": limit,
        "generated": len(rows),
        "total_metadata_rows": len(all_rows),
    }
    write_json(root / "manifests" / "generated_manifest.json", summary)
    return rows, metadata_path
