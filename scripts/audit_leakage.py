"""CLI for checkpoint 2E duplicate, leakage and label-consistency audit."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from crisismmd.config import load_config
from crisismmd.leakage import LeakageAuditError, run_leakage_audit

def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Audit duplicate entities, official-split leakage and label consistency.")
    parser.add_argument("--processed-dir", default=cfg["paths"]["processed"])
    parser.add_argument("--image-root", default=cfg["paths"]["images"])
    parser.add_argument("--output-dir", default=str(Path(cfg["paths"]["results"]) / "leakage_audit"))
    parser.add_argument("--phash-threshold", type=int, default=4)
    parser.add_argument("--short-word-threshold", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run_leakage_audit(args.processed_dir, args.image_root, args.output_dir,
                                   args.phash_threshold, args.short_word_threshold, args.overwrite)
    except (LeakageAuditError, FileExistsError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print("Duplicate/leakage/label audit: complete")
    print(f"Master rows audited: {result['master_pair_rows_audited']}")
    print(f"Rows filtered: {result['rows_filtered']}")
    print(f"Cross-task pair overlap: {result['cross_task_pair_overlap_count']}")
    print(f"Issues: {sum(result['issue_counts'].values())}")
    print(f"Audit outputs: {args.output_dir}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
