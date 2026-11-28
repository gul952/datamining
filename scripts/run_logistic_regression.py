#!/usr/bin/env python3
"""Run the Logistic Regression baseline for one task/feature pair."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from crisismmd.config import load_config
from crisismmd.common_rows import resolve_excluded_pairs
from crisismmd.experiment import build_experiment_contract,transform_feature_splits
from crisismmd.feature_store import load_feature_split
from crisismmd.models import ModelTrainingError,train_logistic_regression_baseline

def main(argv=None):
    p=argparse.ArgumentParser(description="Tune Logistic Regression C on dev and refit on train+dev.")
    p.add_argument("--processed-dir",type=Path,default=Path("data/processed"))
    p.add_argument("--features-dir",type=Path,default=Path("features"))
    p.add_argument("--common-rows",type=Path,default=None,help="D05 exclusion file; defaults to <features-dir>/common_rows.json when present")
    p.add_argument("--task",choices=["humanitarian","informative"],required=True)
    p.add_argument("--feature",choices=["text_mpnet","text_tfidf","image_clip","image_resnet50"],required=True)
    p.add_argument("--scaling",choices=["none","standard"],default="none")
    p.add_argument("--output-dir",type=Path,default=Path("results/experiments"))
    args=p.parse_args(argv)
    try:
        label_frame=pd.read_csv(args.processed_dir/f"{args.task}_labels.csv",
            dtype={"pair_key":str,"source_split":str,"label_name":str})
        labels={s:label_frame.loc[label_frame.source_split==s].copy() for s in ("train","dev","test")}
        matrices={}; ids={}
        for split in ("train","dev","test"):
            matrices[split],ids[split],_=load_feature_split(args.features_dir/args.feature/split)
        contract=build_experiment_contract(args.task,args.feature,"logistic_regression",
            labels,ids,scaling_policy=args.scaling,output_dir=args.output_dir,
            excluded_pair_ids=resolve_excluded_pairs(args.features_dir,args.common_rows))
        selected={s:matrices[s][contract["splits"][s]["row_indices"]] for s in ("train","dev","test")}
        transformed,_,scaler_meta=transform_feature_splits(selected,scaling_policy=args.scaling)
        result=train_logistic_regression_baseline(
            transformed["train"],contract["splits"]["train"]["label_indices"],
            transformed["dev"],contract["splits"]["dev"]["label_indices"],transformed["test"],
            class_order=contract["class_order"],train_class_weights=contract["train_class_weights"],
            seed=contract["random_seeds"]["global"],model_path=contract["model_path"],
            timing_repeats=load_config()["timing"]["fit_repeats"],
            model_id=contract["model_id"],
            extra_metadata={"contract_path":contract.get("contract_path"),"scaling":scaler_meta})
    except (ModelTrainingError,ValueError,FileNotFoundError) as exc:
        print(f"Logistic Regression failed: {exc}",file=sys.stderr); return 1
    print(json.dumps({"model_id":contract["model_id"],"selected_C":result["selected_C"],
        "selected_dev_macro_f1":result["dev_macro_f1"],"test_probability_rows":len(result["test_predictions"]),
        "model_path":result["model_path"],"metadata_path":result["metadata_path"],
        "test_predictions_not_scored_here":True},indent=2,sort_keys=True))
    return 0

if __name__=="__main__": raise SystemExit(main())
