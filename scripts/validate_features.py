#!/usr/bin/env python3
"""Run the Person 1 structural feature/label alignment checks."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from crisismmd.validation import FeatureValidationError, validate_feature_alignment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify feature pair-key order, task-label subsets, feature dimensions, "
            "finite values, L2 norms and image status sidecars."
        )
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--features-dir", type=Path, default=Path("features"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("features/validation")
    )
    parser.add_argument(
        "--norm-tolerance", type=float, default=2e-3,
        help="Absolute and relative tolerance for non-zero row L2 norms (default: 0.002).",
    )
    parser.add_argument(
        "--allow-issues", action="store_true",
        help="Write a failed report but return exit code 0 instead of raising.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = validate_feature_alignment(
            args.processed_dir,
            args.features_dir,
            output_dir=args.output_dir,
            norm_tolerance=args.norm_tolerance,
            fail_on_error=not args.allow_issues,
        )
    except FeatureValidationError as exc:
        report_path = args.output_dir / "feature_alignment_report.json"
        print(str(exc), file=sys.stderr)
        if report_path.is_file():
            print(f"Detailed report: {report_path}", file=sys.stderr)
        return 1

    print(json.dumps({
        "status": report["status"],
        "master_pair_rows": report["master_pair_rows"],
        "master_pair_rows_by_split": report["master_pair_rows_by_split"],
        "issue_count": report["issue_count"],
        "report": str(args.output_dir / "feature_alignment_report.json"),
    }, indent=2, sort_keys=True))
    return 0 if report["status"] == "complete" or args.allow_issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
