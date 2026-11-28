#!/usr/bin/env python3
"""Run a baseline and persist leakage-safe train OOF/dev/test probabilities."""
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
from crisismmd.models import (
    DEFAULT_LOGREG_C_GRID,DEFAULT_MLP_BATCH_SIZE,DEFAULT_MLP_HIDDEN_GRID,
    DEFAULT_MLP_LEARNING_RATE_GRID,DEFAULT_MLP_MAX_EPOCHS,DEFAULT_MLP_PATIENCE,
    DEFAULT_MLP_SEEDS,ModelTrainingError,train_logistic_regression_baseline,train_mlp_baseline,
)
from crisismmd.probabilities import ProbabilityArtifactError,generate_oof_probability_artifacts

def main(argv=None):
    p=argparse.ArgumentParser(description="Generate OOF train plus selected-model dev/test probabilities.")
    p.add_argument("--processed-dir",type=Path,default=Path("data/processed"))
    p.add_argument("--features-dir",type=Path,default=Path("features"))
    p.add_argument("--common-rows",type=Path,default=None,help="D05 exclusion file; defaults to <features-dir>/common_rows.json when present")
    p.add_argument("--task",choices=["humanitarian","informative"],required=True)
    p.add_argument("--feature",choices=["text_mpnet","text_tfidf","image_clip","image_resnet50"],required=True)
    p.add_argument("--classifier",choices=["logistic_regression","mlp"],required=True)
    p.add_argument("--scaling",choices=["none","standard"],default="none")
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output-dir",type=Path,default=Path("results"))
    args=p.parse_args(argv)
    try:
        label_frame=pd.read_csv(args.processed_dir/f"{args.task}_labels.csv",
            dtype={"pair_key":str,"source_split":str,"label_name":str})
        labels={s:label_frame.loc[label_frame.source_split==s].copy() for s in ("train","dev","test")}
        matrices={}; ids={}
        for split in ("train","dev","test"):
            matrices[split],ids[split],_=load_feature_split(args.features_dir/args.feature/split)
        contract=build_experiment_contract(args.task,args.feature,args.classifier,labels,ids,
            scaling_policy=args.scaling,output_dir=args.output_dir/"experiments",
            excluded_pair_ids=resolve_excluded_pairs(args.features_dir,args.common_rows))
        selected={s:matrices[s][contract["splits"][s]["row_indices"]] for s in ("train","dev","test")}
        transformed,_,scale_meta=transform_feature_splits(selected,scaling_policy=args.scaling)
        weights=contract["train_class_weights"]; class_order=contract["class_order"]
        model_id=contract["model_id"]
        # Models follow --output-dir like probabilities and experiments (default results/models).
        model_path=args.output_dir/"models"/f"{model_id}.joblib"
        model_path.parent.mkdir(parents=True,exist_ok=True)
        if args.classifier=="logistic_regression":
            baseline=train_logistic_regression_baseline(
                transformed["train"],contract["splits"]["train"]["label_indices"],
                transformed["dev"],contract["splits"]["dev"]["label_indices"],transformed["test"],
                class_order=class_order,train_class_weights=weights,
                C_grid=DEFAULT_LOGREG_C_GRID,seed=args.seed,model_path=model_path,model_id=model_id,
                timing_repeats=load_config()["timing"]["fit_repeats"],
                extra_metadata={"contract_path":contract.get("contract_path"),"scaling":scale_meta},
            )
            family_parameters={"logistic_regression_C":baseline["selected_C"]}
        else:
            baseline=train_mlp_baseline(
                transformed["train"],contract["splits"]["train"]["label_indices"],
                transformed["dev"],contract["splits"]["dev"]["label_indices"],transformed["test"],
                class_order=class_order,train_class_weights=weights,
                hidden_grid=DEFAULT_MLP_HIDDEN_GRID,learning_rate_grid=DEFAULT_MLP_LEARNING_RATE_GRID,
                seeds=DEFAULT_MLP_SEEDS,max_epochs=DEFAULT_MLP_MAX_EPOCHS,
                patience=DEFAULT_MLP_PATIENCE,batch_size=DEFAULT_MLP_BATCH_SIZE,
                model_path=model_path,model_id=model_id,timing_repeats=load_config()["timing"]["fit_repeats"],
                extra_metadata={"contract_path":contract.get("contract_path"),"scaling":scale_meta},
            )
            family_parameters={
                "mlp_hidden_units":baseline["selected_hidden_units"],
                "mlp_learning_rate":baseline["selected_learning_rate"],
            }
        labelled_keys={
            split:[ids[split][int(i)] for i in contract["splits"][split]["row_indices"]]
            for split in ("train","dev","test")
        }
        row_indices={
            split:contract["splits"][split]["row_indices"] for split in ("train","dev","test")
        }
        oof=generate_oof_probability_artifacts(
            args.classifier,model_id,selected["train"],contract["splits"]["train"]["label_indices"],
            selected["dev"],selected["test"],baseline["dev_probabilities"],baseline["test_probabilities"],
            labelled_keys,row_indices,class_order,output_dir=args.output_dir,
            y_dev=contract["splits"]["dev"]["label_indices"] if args.classifier=="mlp" else None,
            n_splits=args.folds,seed=args.seed,scaling_policy=args.scaling,
            **family_parameters,
            mlp_seeds=DEFAULT_MLP_SEEDS,mlp_max_epochs=DEFAULT_MLP_MAX_EPOCHS,
            mlp_patience=DEFAULT_MLP_PATIENCE,mlp_batch_size=DEFAULT_MLP_BATCH_SIZE,
        )
    except (ModelTrainingError,ProbabilityArtifactError,ValueError,FileNotFoundError) as exc:
        print(f"Probability generation failed: {exc}",file=sys.stderr); return 1
    print(json.dumps({"model_id":model_id,"class_order":class_order,
        "folds":args.folds,"train_oof_rows":len(oof["probabilities"]["train_oof"]),
        "dev_rows":len(oof["probabilities"]["dev"]),"test_rows":len(oof["probabilities"]["test"]),
        "probability_paths":oof["probability_paths"],"prediction_paths":oof["prediction_paths"],
        "metadata_path":oof["metadata_path"],"test_labels_not_used":True},indent=2,sort_keys=True))
    return 0

if __name__=="__main__": raise SystemExit(main())
