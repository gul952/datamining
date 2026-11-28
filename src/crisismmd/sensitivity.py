"""Train-overlap-filtered test sensitivity analysis (8B)."""
from __future__ import annotations
import hashlib,json,os
from pathlib import Path
from typing import Any,Sequence
import numpy as np
import pandas as pd
from crisismmd.evaluation import EvaluationError,evaluate_classification

class OverlapSensitivityError(ValueError):
    """Raised when overlap audit or probability inputs are inconsistent."""

def _has_same_task_train_test_overlap(value: str) -> bool:
    """Accept legacy split lists or task-qualified assignments without cross-task conflation."""
    by_task: dict[str, set[str]] = {}
    legacy_splits: set[str] = set()
    for token in (part.strip() for part in str(value).split(";")):
        if not token:
            continue
        if ":" in token:
            task, split = token.split(":", 1)
            if task and split:
                by_task.setdefault(task, set()).add(split)
        else:
            legacy_splits.add(token)
    if {"train", "test"}.issubset(legacy_splits):
        return True
    return any({"train", "test"}.issubset(splits) for splits in by_task.values())


def _overlap_test_keys(issues:pd.DataFrame)->set[str]:
    required={"issue_type","splits","pair_keys"}
    if not required.issubset(issues.columns):
        raise OverlapSensitivityError(f"Leakage issue table is missing columns: {sorted(required-set(issues.columns))}.")
    selected=set()
    accepted={"split_leakage","perceptual_image_split_leakage"}
    for row in issues.itertuples(index=False):
        if str(row.issue_type) not in accepted: continue
        if not _has_same_task_train_test_overlap(str(row.splits)): continue
        selected.update(x for x in str(row.pair_keys).split(";") if x)
    return selected

def run_overlap_sensitivity(
    probability_path:str|Path,label_table:str|Path,prediction_path:str|Path,
    leakage_issues_path:str|Path,class_order:Sequence[str],*,task:str,model_id:str,
    output_dir:str|Path="results",n_bootstrap:int=1000,seed:int=42,excluded_pair_ids=None,
)->dict[str,Any]:
    labels=pd.read_csv(label_table,dtype={"pair_key":str,"source_split":str})
    labels=labels.loc[labels.source_split=="test"].copy()
    if excluded_pair_ids is not None: labels=labels.loc[~labels.pair_key.isin(set(excluded_pair_ids))].copy()  # D05
    predictions=pd.read_csv(prediction_path,dtype={"pair_key":str})
    if labels.pair_key.duplicated().any() or predictions.pair_key.duplicated().any():
        raise OverlapSensitivityError("Test labels and predictions must have unique pair keys.")
    if labels.pair_key.tolist()!=predictions.pair_key.tolist():
        raise OverlapSensitivityError("Test label and prediction pair-key order differs.")
    probs=np.load(probability_path,allow_pickle=False)
    if probs.shape!=(len(labels),len(class_order)):
        raise OverlapSensitivityError("Test probability shape does not match labelled test rows/class order.")
    issues=pd.read_csv(leakage_issues_path,dtype=str).fillna("")
    overlap_keys=_overlap_test_keys(issues)
    mask=~labels.pair_key.isin(overlap_keys).to_numpy()
    if not mask.any():
        raise OverlapSensitivityError("No test rows remain after removing train-overlap candidates; cannot compute sensitivity metrics.")
    y=labels.label_index.to_numpy()
    baseline=evaluate_classification(y,probs,class_order,n_bootstrap=n_bootstrap,seed=seed)
    filtered=evaluate_classification(y[mask],probs[mask],class_order,n_bootstrap=n_bootstrap,seed=seed)
    excluded=labels.loc[~mask,["pair_key"]].copy()
    excluded["reason"]="shares a train identity/near-duplicate group flagged by the 2E leakage audit"
    per_class=[]
    for index,name in enumerate(class_order):
        base_count=int(np.sum(y==index));kept=int(np.sum(y[mask]==index))
        per_class.append({"class_index":index,"class_name":name,"test_rows_original":base_count,
            "test_rows_after_filter":kept,"test_rows_excluded":base_count-kept})
    result={
        "schema_version":1,"task":task,"model_id":model_id,
        "sensitivity_population":"test rows not linked to any train row by 2E repeated tweet/text/exact-image/perceptual-image split-leakage issue",
        "original_test_rows":int(len(labels)),"overlap_test_rows_excluded":int((~mask).sum()),
        "filtered_test_rows":int(mask.sum()),"overlap_pair_key_sha256":hashlib.sha256(
            ("\n".join(sorted(set(labels.loc[~mask,"pair_key"])))+"\n").encode()).hexdigest(),
        "baseline_test_metrics":baseline,"train_overlap_filtered_test_metrics":filtered,
        "per_class_counts":per_class,"test_labels_used_for_model_selection":False,
    }
    root=Path(output_dir)/"sensitivity"/model_id;root.mkdir(parents=True,exist_ok=True)
    summary=root/"train_overlap_sensitivity.json"
    tmp=summary.with_name(summary.name+".tmp")
    tmp.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,summary)
    counts=root/"per_class_counts.csv";tmp=counts.with_name(counts.name+".tmp")
    pd.DataFrame(per_class).to_csv(tmp,index=False);os.replace(tmp,counts)
    excluded_path=root/"excluded_test_pair_keys.csv";tmp=excluded_path.with_name(excluded_path.name+".tmp")
    excluded.to_csv(tmp,index=False);os.replace(tmp,excluded_path)
    return {"summary":result,"summary_path":str(summary),"per_class_path":str(counts),
            "excluded_pair_keys_path":str(excluded_path)}
