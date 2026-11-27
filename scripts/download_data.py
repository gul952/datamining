"""Command-line interface for CrisisMMD acquisition (checkpoint 2B)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from crisismmd.config import load_config
from crisismmd.data import (
    DataAcquisitionError,
    download_crisismmd,
    write_synthetic_annotations,
)


def build_parser() -> argparse.ArgumentParser:
    cfg = load_config()
    parser = argparse.ArgumentParser(
        description="Download CrisisMMD annotations to JSONL and materialise images."
    )
    parser.add_argument("--synthetic", action="store_true",
                        help="Write synthetic offline fixtures; does not download CrisisMMD.")
    parser.add_argument("--configs", nargs="+", default=cfg["dataset"]["configs"],
                        choices=("humanitarian", "informative"))
    parser.add_argument("--splits", nargs="+", default=cfg["dataset"]["splits"],
                        choices=("train", "dev", "test"))
    parser.add_argument("--revision", default="main",
                        help="Hugging Face dataset branch, tag or commit (default: main).")
    parser.add_argument("--output-dir", default=cfg["paths"]["annotations"])
    parser.add_argument("--image-root", default=cfg["paths"]["images"])
    parser.add_argument("--no-materialize-images", action="store_true",
                        help="Export image metadata only; do not copy/save image bytes.")
    parser.add_argument("--max-rows-per-split", type=int, default=None,
                        help="Debug option; limits each requested split and is not a final run.")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-wait-seconds", type=float, default=2.0)
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing existing annotation outputs and image files.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.synthetic:
            manifest = write_synthetic_annotations(
                args.output_dir, configs=args.configs, splits=args.splits,
                overwrite=args.overwrite,
            )
        else:
            manifest = download_crisismmd(
                output_dir=args.output_dir,
                image_root=args.image_root,
                configs=args.configs,
                splits=args.splits,
                revision=args.revision,
                materialize_images=not args.no_materialize_images,
                overwrite=args.overwrite,
                max_rows_per_split=args.max_rows_per_split,
                retries=args.retries,
                retry_wait_seconds=args.retry_wait_seconds,
            )
    except (DataAcquisitionError, FileExistsError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Acquisition status: {manifest['status']}")
    print(f"Mode: {manifest.get('mode', 'real_dataset')}")
    for item in manifest["completed"]:
        print(
            f"  {item['config']}/{item['split']}: "
            f"{item['rows_written']} rows -> {item['annotation_file']}"
        )
    if manifest.get("revision_warning"):
        print(f"Revision warning: {manifest['revision_warning']}")
    if args.synthetic:
        print("WARNING: These are synthetic fixtures, not CrisisMMD data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
