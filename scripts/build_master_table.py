"""Build the shared pair table and task-specific labels (checkpoint 2C)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from crisismmd.config import load_config
from crisismmd.data import MasterTableError, build_master_tables


def build_parser() -> argparse.ArgumentParser:
    cfg = load_config()
    parser = argparse.ArgumentParser(
        description="Build a deterministic tweet-image pair table and separate task label tables."
    )
    parser.add_argument("--input-dir", default=cfg["paths"]["annotations"])
    parser.add_argument("--output-dir", default=cfg["paths"]["processed"])
    parser.add_argument("--configs", nargs="+", default=cfg["dataset"]["configs"],
                        choices=("humanitarian", "informative"))
    parser.add_argument("--splits", nargs="+", default=cfg["dataset"]["splits"],
                        choices=("train", "dev", "test"))
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing existing table outputs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = build_master_tables(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            configs=args.configs,
            splits=args.splits,
            overwrite=args.overwrite,
        )
    except (MasterTableError, FileExistsError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print("Master-table build: complete")
    print(f"Unique pair rows: {manifest['unique_pair_rows']}")
    print(f"Source rows read: {manifest['source_rows_total']}")
    print(f"Cross-task overlap pairs: {manifest['cross_task_overlap_pairs']}")
    print(f"Identical duplicate rows removed: {sum(manifest['identical_duplicate_rows_removed'].values())}")
    print(f"Output directory: {args.output_dir}")
    for name, metadata in manifest["output_files"].items():
        print(f"  {name}: sha256={metadata['sha256']} ({metadata['size_bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
