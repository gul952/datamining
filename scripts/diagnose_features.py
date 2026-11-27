#!/usr/bin/env python3
"""Run numerical and representation diagnostics on validated feature stores (5B)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from crisismmd.feature_diagnostics import FeatureDiagnosticsError, run_feature_diagnostics
from crisismmd.validation import FeatureValidationError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run read-only variance, duplicates, class geometry and bounded projection diagnostics."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--features-dir", type=Path, default=Path("features"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/feature_diagnostics"))
    parser.add_argument("--features", nargs="+", default=["text_mpnet", "text_tfidf", "image_clip", "image_resnet50"])
    parser.add_argument("--tasks", nargs="+", choices=["humanitarian", "informative"], default=["humanitarian", "informative"])
    parser.add_argument("--splits", nargs="+", choices=["train", "dev", "test"], default=["train", "dev", "test"])
    parser.add_argument("--projection-samples", type=int, default=400)
    parser.add_argument("--nearest-neighbour-queries", type=int, default=2000)
    parser.add_argument("--agreement-samples", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-tsne", action="store_true", help="Skip t-SNE for a faster first pass; PCA-style projection remains.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_feature_diagnostics(
            args.processed_dir,
            args.features_dir,
            output_dir=args.output_dir,
            feature_names=args.features,
            tasks=args.tasks,
            splits=args.splits,
            max_projection_samples=args.projection_samples,
            max_neighbour_queries=args.nearest_neighbour_queries,
            max_agreement_samples=args.agreement_samples,
            seed=args.seed,
            run_tsne=not args.skip_tsne,
        )
    except (FeatureDiagnosticsError, FeatureValidationError, ValueError, FileNotFoundError) as exc:
        print(f"Feature diagnostics failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "status": report["status"],
        "tasks": report["tasks"],
        "splits": report["splits"],
        "features": report["feature_names"],
        "report": str(args.output_dir / "feature_diagnostics.json"),
        "projection_coordinates": str(args.output_dir / "projection_coordinates.csv"),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
