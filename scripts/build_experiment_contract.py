#!/usr/bin/env python3
"""Build a task/model experiment contract from processed labels and feature indices."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from crisismmd.common_rows import resolve_excluded_pairs
from crisismmd.experiment import ExperimentContractError,build_experiment_contract
from crisismmd.feature_store import load_feature_split

def main(argv=None):
    p=argparse.ArgumentParser(description="Create a reproducible, leakage-safe baseline experiment contract.")
    p.add_argument("--processed-dir",type=Path,default=Path("data/processed"))
    p.add_argument("--features-dir",type=Path,default=Path("features"))
    p.add_argument("--common-rows",type=Path,default=None,help="D05 exclusion file; defaults to <features-dir>/common_rows.json when present")
    p.add_argument("--task",choices=["humanitarian","informative"],required=True)
    p.add_argument("--feature",choices=["text_mpnet","text_tfidf","image_clip","image_resnet50"],required=True)
    p.add_argument("--classifier",choices=["logistic_regression","mlp"],required=True)
    p.add_argument("--scaling",choices=["none","standard"],default="none")
    p.add_argument("--output-dir",type=Path,default=Path("results/experiments"))
    args=p.parse_args(argv)
    try:
        label_frame=__import__("pandas").read_csv(
            args.processed_dir/f"{args.task}_labels.csv",
            dtype={"pair_key":str,"source_split":str,"label_name":str},
        )
        labels={split:label_frame.loc[label_frame["source_split"]==split].copy() for split in ("train","dev","test")}
        ids={}
        for split in ("train","dev","test"):
            _,ids[split],_=load_feature_split(args.features_dir/args.feature/split)
        contract=build_experiment_contract(args.task,args.feature,args.classifier,
            labels,ids,scaling_policy=args.scaling,output_dir=args.output_dir,
            excluded_pair_ids=resolve_excluded_pairs(args.features_dir,args.common_rows))
    except (ExperimentContractError,FileNotFoundError,ValueError) as exc:
        print(f"Could not build experiment contract: {exc}",file=sys.stderr); return 1
    print(json.dumps({"model_id":contract["model_id"],"class_order":contract["class_order"],
        "train_class_weights":contract["train_class_weights"],"split_counts":{
            split:item["labelled_row_count"] for split,item in contract["splits"].items()},
        "contract_path":contract["contract_path"],"tune_on":"dev","score_test_once":True},indent=2))
    return 0

if __name__=="__main__": raise SystemExit(main())
