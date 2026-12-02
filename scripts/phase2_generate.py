import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.datasets import build_source_manifest, generate_dataset, write_analysis
from research.datasets.split import split_sources, write_splits
from research.datasets.validation import validate_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Sinh cap clean/degraded tu ảnh nguon do nguoi dung cung cap."
    )
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-root", default="research_data")
    parser.add_argument("--profile", default="moderate")
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--split", default="train")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--dataset-source", default="user-provided")
    parser.add_argument("--license", default="unknown")
    parser.add_argument("--consent", default="unknown")
    parser.add_argument("--split-ratios", default=None)
    args = parser.parse_args()

    ratios = json.loads(args.split_ratios) if args.split_ratios else None
    manifest, report, _, _ = build_source_manifest(
        args.source_dir,
        args.output_root,
        dataset_source=args.dataset_source,
        license_name=args.license,
        consent=args.consent,
    )
    splits, split_metadata = split_sources(
        manifest["sources"],
        seed=args.seed,
        ratios=ratios,
    )
    write_splits(args.output_root, splits, split_metadata)
    rows, _ = generate_dataset(
        manifest,
        args.output_root,
        splits,
        profile_name=args.profile,
        seed=args.seed,
        split=args.split,
        start=args.start,
        limit=args.limit,
        append=args.append,
    )
    analysis = write_analysis(args.output_root)
    validation = validate_dataset(args.output_root)

    print(f"Anh nguon hop le: {report['valid']}/{report['found']}")
    print(f"Split: {split_metadata['counts']} ({split_metadata['note']})")
    print(f"Cap moi sinh: {len(rows)}")
    print(f"Tong cap trong metadata: {analysis['counts']['generated_pairs']}")
    print(f"Validation: {'OK' if validation['ok'] else 'FAIL'}")
    for error in validation["errors"][:10]:
        print(f"  ERROR: {error}")
    for warning in validation["warnings"][:10]:
        print(f"  WARN: {warning}")
    if not validation["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
