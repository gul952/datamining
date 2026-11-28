"""Shared leakage-safe task, split, class and probability contract (6A)."""
from __future__ import annotations
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from crisismmd.data import EXPECTED_LABEL_NAMES, OFFICIAL_SPLITS

GLOBAL_SEED=42
MLP_SEEDS=(42,43,44,45,46)
SUPPORTED_CLASSIFIERS=("logistic_regression","mlp")
SUPPORTED_FEATURES=("text_mpnet","text_tfidf","image_clip","image_resnet50")

class ExperimentContractError(ValueError):
    """Raised when a task/feature/model split contract is inconsistent."""

def _sha256_text(values:Sequence[str])->str:
    return hashlib.sha256(("\n".join(values)+"\n").encode("utf-8")).hexdigest()

def _atomic_json(path:Path,payload:dict[str,Any])->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(payload,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)

def compute_class_weights(y_train:Sequence[int],class_order:Sequence[str])->dict[str,float]:
    """Compute sklearn-style balanced weights from train labels only."""
    classes=tuple(class_order)
    if not classes or len(set(classes))!=len(classes):
        raise ExperimentContractError("class_order must contain unique class names.")
    labels=np.asarray(y_train)
    if labels.ndim!=1 or len(labels)==0:
        raise ExperimentContractError("Training labels must be a non-empty one-dimensional sequence.")
    if not np.issubdtype(labels.dtype,np.integer):
        raise ExperimentContractError("Training labels must be integer class indices.")
    counts=np.bincount(labels.astype(int),minlength=len(classes))
    if len(counts)!=len(classes) or np.any(labels<0) or np.any(labels>=len(classes)):
        raise ExperimentContractError("Training labels contain class indices outside class_order.")
    missing=[classes[i] for i,count in enumerate(counts) if count==0]
    if missing:
        raise ExperimentContractError(f"Training split is missing required classes: {missing}")
    n=len(labels); k=len(classes)
    return {classes[i]:float(n/(k*int(counts[i]))) for i in range(k)}

def _normalise_feature_ids(values:Sequence[Any],split:str)->list[str]:
    ids=[str(value) for value in values]
    if not ids or any(not value.strip() or value=="nan" for value in ids):
        raise ExperimentContractError(f"{split} feature pair IDs must be non-empty.")
    if len(set(ids))!=len(ids):
        raise ExperimentContractError(f"{split} feature pair IDs contain duplicates.")
    return ids

def _validate_label_frame(frame:pd.DataFrame,split:str,class_order:tuple[str,...])->dict[str,tuple[int,str]]:
    required={"pair_key","source_split","label_index","label_name"}
    if not isinstance(frame,pd.DataFrame): raise ExperimentContractError(f"{split} labels must be a pandas DataFrame.")
    missing=required-set(frame.columns)
    if missing: raise ExperimentContractError(f"{split} label table is missing columns: {sorted(missing)}")
    result={}
    for record in frame.to_dict(orient="records"):
        key=record["pair_key"]
        if pd.isna(key) or not str(key).strip(): raise ExperimentContractError(f"{split} labels contain a blank pair_key.")
        key=str(key)
        if key in result: raise ExperimentContractError(f"{split} labels contain duplicate pair_key {key!r}.")
        if str(record["source_split"])!=split: raise ExperimentContractError(f"Label {key!r} has source_split inconsistent with {split}.")
        name=record["label_name"]
        if pd.isna(name) or str(name) not in class_order: raise ExperimentContractError(f"Label {key!r} has an unknown class name {name!r}.")
        try: number=float(record["label_index"])
        except (TypeError,ValueError): raise ExperimentContractError(f"Label {key!r} has a non-numeric class index.")
        if not np.isfinite(number) or not number.is_integer(): raise ExperimentContractError(f"Label {key!r} has a non-integer class index.")
        index=int(number)
        if index<0 or index>=len(class_order) or class_order[index]!=str(name):
            raise ExperimentContractError(f"Label {key!r} has a class index/name mismatch: {index}/{name!r}.")
        result[key]=(index,str(name))
    if not result: raise ExperimentContractError(f"{split} label table is empty.")
    return result

def build_experiment_contract(
    task:str,
    feature_name:str,
    classifier:str,
    labels_by_split:Mapping[str,pd.DataFrame],
    feature_pair_ids_by_split:Mapping[str,Sequence[Any]],
    *,
    class_order:Sequence[str]|None=None,
    seed:int=GLOBAL_SEED,
    mlp_seeds:Sequence[int]=MLP_SEEDS,
    scaling_policy:str="none",
    output_dir:str|Path|None=None,
    excluded_pair_ids:Collection[str]|None=None,
)->dict[str,Any]:
    """Create deterministic row/class order and train-only weight contract.

    ``excluded_pair_ids`` implements the D05 common-row policy: those pairs are removed from every split of every
    configuration (and counted), so text, image and fused experiments use identical rows."""
    if task not in EXPECTED_LABEL_NAMES: raise ExperimentContractError(f"Unsupported task: {task!r}.")
    if feature_name not in SUPPORTED_FEATURES: raise ExperimentContractError(f"Unsupported feature name: {feature_name!r}.")
    if classifier not in SUPPORTED_CLASSIFIERS: raise ExperimentContractError(f"Unsupported classifier: {classifier!r}.")
    if isinstance(seed,bool) or not isinstance(seed,int): raise ExperimentContractError("seed must be an integer.")
    class_names=tuple(class_order or EXPECTED_LABEL_NAMES[task])
    if not class_names or len(set(class_names))!=len(class_names): raise ExperimentContractError("class_order must be non-empty and unique.")
    if set(class_names)!=set(EXPECTED_LABEL_NAMES[task]):
        raise ExperimentContractError(f"class_order must contain exactly the locked {task} class names.")
    if scaling_policy not in ("none","standard"):
        raise ExperimentContractError("scaling_policy must be 'none' or 'standard'.")
    selected_mlp_seeds=tuple(int(x) for x in mlp_seeds)
    if not selected_mlp_seeds or len(set(selected_mlp_seeds))!=len(selected_mlp_seeds):
        raise ExperimentContractError("mlp_seeds must be non-empty and unique.")
    if set(labels_by_split)!=set(OFFICIAL_SPLITS) or set(feature_pair_ids_by_split)!=set(OFFICIAL_SPLITS):
        raise ExperimentContractError(f"Exactly the official split mappings {OFFICIAL_SPLITS} are required.")
    ordered_ids={split:_normalise_feature_ids(feature_pair_ids_by_split[split],split) for split in OFFICIAL_SPLITS}
    # Feature stores intentionally contain the union of task-specific split
    # populations. A pair assigned to different official splits by the two task
    # configs can occur in multiple feature folders. The label-frame checks below
    # ensure it is used only in the split assigned to the requested task.
    excluded=frozenset(str(x) for x in excluded_pair_ids) if excluded_pair_ids is not None else frozenset()
    split_payload={}
    train_indices=[]
    task_label_split_by_key: dict[str, str] = {}
    for split in OFFICIAL_SPLITS:
        label_map=_validate_label_frame(labels_by_split[split],split,class_names)
        for pair_key in label_map:
            previous_split = task_label_split_by_key.get(pair_key)
            if previous_split is not None:
                raise ExperimentContractError(
                    f"Task label pair key {pair_key!r} appears in both "
                    f"{previous_split!r} and {split!r} label splits."
                )
            task_label_split_by_key[pair_key] = split
        feature_ids=ordered_ids[split]
        missing=sorted(set(label_map)-set(feature_ids))
        if missing: raise ExperimentContractError(f"{split} has labels for pair IDs absent from the feature index: {missing[:5]}")
        # Feature-index order is authoritative, independent of label CSV row order.
        selected=[(row,key,label_map[key]) for row,key in enumerate(feature_ids) if key in label_map and key not in excluded]
        d05_dropped=sum(1 for key in feature_ids if key in label_map and key in excluded)
        if not selected: raise ExperimentContractError(f"{split} has no labelled rows aligned to the feature index.")
        row_indices=[int(row) for row,_,_ in selected]
        pair_keys=[key for _,key,_ in selected]
        y=[int(value[0]) for _,_,value in selected]
        names=[str(value[1]) for _,_,value in selected]
        class_counts={name:int(sum(1 for value in y if value==index)) for index,name in enumerate(class_names)}
        split_payload[split]={
            "feature_row_count":len(feature_ids),
            "labelled_row_count":len(row_indices),
            "d05_excluded_labelled_rows":d05_dropped,
            "row_indices":row_indices,
            "label_indices":y,
            "label_names":names,
            "class_counts":class_counts,
            "feature_index_sha256":_sha256_text(feature_ids),
            "labelled_pair_order_sha256":_sha256_text(pair_keys),
        }
        if split=="train": train_indices=y
    weights=compute_class_weights(train_indices,class_names)
    model_id=f"{task}__{feature_name}__{classifier}"
    if not re.fullmatch(r"[a-z0-9_]+",model_id): raise ExperimentContractError("Generated model_id is not a safe path component.")
    probability_root=Path("results/probabilities")
    prediction_root=Path("results/predictions")
    contract={
        "schema_version":1,
        "model_id":model_id,
        "task":task,
        "feature_name":feature_name,
        "classifier":classifier,
        "class_order":list(class_names),
        "common_row_policy":"d05_drop_invalid_image_pairs" if excluded_pair_ids is not None else "none_applied",
        "class_weight_policy":"balanced_train_only",
        "train_class_weights":weights,
        "train_class_counts":split_payload["train"]["class_counts"],
        "random_seeds":{"global":seed,"mlp":list(selected_mlp_seeds)},
        "split_policy":{
            "official_splits":list(OFFICIAL_SPLITS),
            "tune_on":"dev",
            "final_evaluation_on":"test",
            "test_labels_used_for_model_selection":False,
            "feature_row_order_is_authoritative":True,
            "label_rows_are_reordered_to_feature_index":True,
        },
        "scaling":{
            "policy":scaling_policy,
            "fit_split":"train" if scaling_policy=="standard" else None,
            "standard_scaler_with_mean":False if scaling_policy=="standard" else None,
            "reason":"Preserve the existing L2-normalised dense/sparse feature representations by default."
                    if scaling_policy=="none" else "StandardScaler(with_mean=False) is fitted on train only and reused unchanged on dev/test.",
        },
        "splits":split_payload,
        "probability_paths":{
            name:str(probability_root/f"{model_id}_{name}.npy")
            for name in ("train_oof","dev","test")
        },
        "prediction_paths":{
            name:str(prediction_root/f"{model_id}_{name}.csv")
            for name in ("train_oof","dev","test")
        },
        "model_path":str(Path("results/models")/f"{model_id}.joblib"),
        "selection_metric":"macro_f1",
    }
    if output_dir is not None:
        path=Path(output_dir)/model_id/"experiment_contract.json"
        _atomic_json(path,contract)
        contract["contract_path"]=str(path)
    return contract

def transform_feature_splits(
    matrices_by_split:Mapping[str,Any],
    *,
    scaling_policy:str="none",
)->tuple[dict[str,Any],StandardScaler|None,dict[str,Any]]:
    """Apply no scaling or a train-fitted sparse-compatible StandardScaler."""
    if set(matrices_by_split)!=set(OFFICIAL_SPLITS):
        raise ExperimentContractError(f"Exactly matrices for {OFFICIAL_SPLITS} are required.")
    matrices=dict(matrices_by_split)
    for split,matrix in matrices.items():
        if not hasattr(matrix,"shape") or len(matrix.shape)!=2 or matrix.shape[0]<1 or matrix.shape[1]<1:
            raise ExperimentContractError(f"{split} matrix must be a non-empty 2-D feature matrix.")
    dimensions={int(matrix.shape[1]) for matrix in matrices.values()}
    if len(dimensions)!=1: raise ExperimentContractError("Train/dev/test feature dimensions must match.")
    if scaling_policy=="none":
        return matrices,None,{"policy":"none","fit_split":None,"source_matrices_modified":False}
    if scaling_policy!="standard": raise ExperimentContractError("scaling_policy must be 'none' or 'standard'.")
    scaler=StandardScaler(with_mean=False,copy=True)
    scaler.fit(matrices["train"])
    transformed={split:scaler.transform(matrix) for split,matrix in matrices.items()}
    return transformed,scaler,{
        "policy":"standard","fit_split":"train","with_mean":False,
        "train_rows":int(matrices["train"].shape[0]),
        "feature_count":int(matrices["train"].shape[1]),
        "source_matrices_modified":False,
    }
