#!/usr/bin/env python3
"""Produce per-event metrics and privacy-safe error reports (7B)."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from crisismmd.common_rows import resolve_excluded_pairs
from crisismmd.error_analysis import ErrorAnalysisError,analyze_error_artifacts

def main(argv=None):
    p=argparse.ArgumentParser(description="Create per-event results, top confusions and misclassified-ID reports.")
    p.add_argument("--processed-dir",type=Path,default=Path("data/processed"))
    p.add_argument("--features-dir",type=Path,default=Path("features"),help="where features/common_rows.json (D05) is looked up")
    p.add_argument("--common-rows",type=Path,default=None)
    p.add_argument("--results-dir",type=Path,default=Path("results"))
    p.add_argument("--task",choices=["humanitarian","informative"],required=True)
    p.add_argument("--model-id",required=True)
    p.add_argument("--split",choices=["dev","test"],default="test")
    p.add_argument("--top-k",type=int,default=20)
    args=p.parse_args(argv)
    try:
        classes=json.loads((args.results_dir/"probabilities"/"classes.json").read_text())["models"][args.model_id]
        root=args.results_dir
        result=analyze_error_artifacts(
            root/"probabilities"/f"{args.model_id}_{args.split}.npy",
            args.processed_dir/f"{args.task}_labels.csv",
            args.processed_dir/"master_pairs.csv",
            root/"predictions"/f"{args.model_id}_{args.split}.csv",
            classes,split=args.split,model_id=args.model_id,output_dir=root,top_k=args.top_k,
            excluded_pair_ids=resolve_excluded_pairs(args.features_dir,args.common_rows),
        )
    except (OSError,KeyError,ValueError,ErrorAnalysisError) as exc:
        print(f"Error analysis failed: {exc}",file=sys.stderr);return 1
    print(json.dumps({k:v for k,v in result.items() if k!="results"},indent=2,sort_keys=True))
    print(json.dumps({"n_events":result["results"]["n_events"],
        "n_errors":result["results"]["n_errors"],
        "overall_accuracy":result["results"]["overall_accuracy"]},indent=2))
    return 0

if __name__=="__main__":raise SystemExit(main())
