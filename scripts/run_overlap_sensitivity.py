#!/usr/bin/env python3
"""Compare standard test metrics with a train-overlap-filtered sensitivity population (8B)."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from crisismmd.common_rows import resolve_excluded_pairs
from crisismmd.sensitivity import OverlapSensitivityError,run_overlap_sensitivity

def main(argv=None):
    p=argparse.ArgumentParser(description="Run train-overlap-filtered test sensitivity from the 2E audit.")
    p.add_argument("--processed-dir",type=Path,default=Path("data/processed"))
    p.add_argument("--features-dir",type=Path,default=Path("features"),help="where features/common_rows.json (D05) is looked up")
    p.add_argument("--common-rows",type=Path,default=None)
    p.add_argument("--results-dir",type=Path,default=Path("results"))
    p.add_argument("--leakage-issues",type=Path,default=Path("results/leakage_audit/leakage_issues.csv"))
    p.add_argument("--task",choices=["humanitarian","informative"],required=True)
    p.add_argument("--model-id",required=True)
    p.add_argument("--bootstrap",type=int,default=1000)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args(argv)
    try:
        classes=json.loads((args.results_dir/"probabilities"/"classes.json").read_text())["models"][args.model_id]
        out=run_overlap_sensitivity(
            args.results_dir/"probabilities"/f"{args.model_id}_test.npy",
            args.processed_dir/f"{args.task}_labels.csv",
            args.results_dir/"predictions"/f"{args.model_id}_test.csv",
            args.leakage_issues,classes,task=args.task,model_id=args.model_id,
            output_dir=args.results_dir,n_bootstrap=args.bootstrap,seed=args.seed,
            excluded_pair_ids=resolve_excluded_pairs(args.features_dir,args.common_rows),
        )
    except (OSError,KeyError,ValueError,OverlapSensitivityError) as exc:
        print(f"Overlap sensitivity failed: {exc}",file=sys.stderr);return 1
    s=out["summary"]
    print(json.dumps({"model_id":args.model_id,"original_test_rows":s["original_test_rows"],
        "overlap_test_rows_excluded":s["overlap_test_rows_excluded"],
        "filtered_test_rows":s["filtered_test_rows"],
        "baseline_macro_f1":s["baseline_test_metrics"]["macro_f1"],
        "filtered_macro_f1":s["train_overlap_filtered_test_metrics"]["macro_f1"],
        "summary_path":out["summary_path"]},indent=2,sort_keys=True))
    return 0

if __name__=="__main__":raise SystemExit(main())
