#!/usr/bin/env python3
"""Evaluate dev/test probability artefacts with core metrics and seeded bootstrap CIs (7A)."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from crisismmd.common_rows import resolve_excluded_pairs
from crisismmd.evaluation import EvaluationError,evaluate_probability_artifact

def main(argv=None):
    p=argparse.ArgumentParser(description="Evaluate one model's probability artefact on dev or final test.")
    p.add_argument("--processed-dir",type=Path,default=Path("data/processed"))
    p.add_argument("--features-dir",type=Path,default=Path("features"),help="where features/common_rows.json (D05) is looked up")
    p.add_argument("--common-rows",type=Path,default=None)
    p.add_argument("--results-dir",type=Path,default=Path("results"))
    p.add_argument("--task",choices=["humanitarian","informative"],required=True)
    p.add_argument("--model-id",required=True)
    p.add_argument("--split",choices=["dev","test"],default="test")
    p.add_argument("--bootstrap",type=int,default=1000)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args(argv)
    classes_path=args.results_dir/"probabilities"/"classes.json"
    try:
        classes=json.loads(classes_path.read_text(encoding="utf-8"))["models"][args.model_id]
        root=args.results_dir
        output=evaluate_probability_artifact(
            root/"probabilities"/f"{args.model_id}_{args.split}.npy",
            args.processed_dir/f"{args.task}_labels.csv",
            root/"predictions"/f"{args.model_id}_{args.split}.csv",
            classes,split=args.split,model_id=args.model_id,output_dir=root,
            n_bootstrap=args.bootstrap,seed=args.seed,
            excluded_pair_ids=resolve_excluded_pairs(args.features_dir,args.common_rows),
        )
    except (OSError,KeyError,ValueError,EvaluationError) as exc:
        print(f"Evaluation failed: {exc}",file=sys.stderr);return 1
    metrics=output["metrics"]
    print(json.dumps({"model_id":args.model_id,"split":args.split,
        "n_samples":metrics["n_samples"],"macro_f1":metrics["macro_f1"],
        "macro_f1_ci_low":metrics["macro_f1_ci_low"],"macro_f1_ci_high":metrics["macro_f1_ci_high"],
        "accuracy":metrics["accuracy"],"weighted_f1":metrics["weighted_f1"],
        "report_path":output["report_path"],"per_class_path":output["per_class_path"],
        "confusion_matrix_path":output["confusion_matrix_path"]},indent=2,sort_keys=True))
    return 0

if __name__=="__main__":raise SystemExit(main())
