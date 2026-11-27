"""Run the checkpoint 2D core CrisisMMD quality audit."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from crisismmd.audit import DatasetAuditError, run_core_audit
from crisismmd.config import load_config


def build_parser() -> argparse.ArgumentParser:
    cfg = load_config()
    parser = argparse.ArgumentParser(
        description="Audit every master pair for text/image quality, class/event balance and alignment."
    )
    parser.add_argument("--processed-dir", default=cfg["paths"]["processed"])
    parser.add_argument("--image-root", default=cfg["paths"]["images"])
    parser.add_argument("--output-dir", default=str(Path(cfg["paths"]["results"]) / "audit"))
    parser.add_argument("--tiny-threshold", type=int, default=32,
                        help="Flag decoded images whose shorter side is below this many pixels.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing existing audit outputs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = run_core_audit(
            processed_dir=args.processed_dir,
            image_root=args.image_root,
            output_dir=args.output_dir,
            tiny_threshold=args.tiny_threshold,
            overwrite=args.overwrite,
        )
    except (DatasetAuditError, FileExistsError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print("Core dataset audit: complete")
    print(f"Pair rows audited: {summary['pair_population_denominator']}")
    print(f"Rows filtered: {summary['rows_filtered']}")
    print(f"Audit outputs: {args.output_dir}")
    for name, metadata in summary["output_files"].items():
        print(f"  {name}: sha256={metadata['sha256']} ({metadata['size_bytes']} bytes)")
    temporal = summary["temporal_distribution"]
    print(f"Temporal distribution: {temporal['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
