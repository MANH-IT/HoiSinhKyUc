from pathlib import Path

import numpy as np

from research.datasets.config import propose_split_ratios
from research.datasets.manifest import read_json, write_json


def allocate_counts(count, ratios):
    count = int(count)
    total = sum(float(value) for value in ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError("tong ty le split phai bang 1")
    floors = {name: int(count * float(value)) for name, value in ratios.items()}
    remainder = count - sum(floors.values())
    order = sorted(
        ratios,
        key=lambda name: count * float(ratios[name]) - floors[name],
        reverse=True,
    )
    for name in order[:remainder]:
        floors[name] += 1
    return floors


def split_sources(sources, *, seed, ratios=None):
    ids = sorted(str(source["source_id"]) for source in sources)
    if len(ids) != len(set(ids)):
        raise ValueError("source_id bi trung")

    if ratios is None:
        proposal = propose_split_ratios(len(ids))
        ratios = proposal["ratios"]
        note = proposal["note"]
    else:
        note = "ty le do nguoi dung cau hinh"

    counts = allocate_counts(len(ids), ratios)
    rng = np.random.default_rng(int(seed))
    ordered = ids[:]
    rng.shuffle(ordered)

    splits = {}
    cursor = 0
    for name in ("train", "val", "test"):
        size = counts[name]
        splits[name] = ordered[cursor : cursor + size]
        cursor += size

    metadata = {
        "seed": int(seed),
        "ratios": ratios,
        "counts": counts,
        "note": note,
        "split_by": "source_id",
    }
    return splits, metadata


def write_splits(output_root, splits, metadata):
    root = Path(output_root)
    for name, ids in splits.items():
        write_json(root / "splits" / f"{name}.json", ids)
    write_json(root / "splits" / "split_manifest.json", metadata)
    return root / "splits" / "split_manifest.json"


def read_splits(output_root):
    root = Path(output_root)
    metadata = read_json(root / "splits" / "split_manifest.json")
    splits = {
        name: read_json(root / "splits" / f"{name}.json")
        for name in ("train", "val", "test")
    }
    return splits, metadata


def split_index(splits):
    index = {}
    for name, ids in splits.items():
        for source_id in ids:
            if source_id in index:
                raise ValueError(f"source_id nam trong nhieu split: {source_id}")
            index[source_id] = name
    return index
