"""Core classification metrics and seeded bootstrap confidence intervals (7A)."""
from __future__ import annotations
import hashlib,json,os
from pathlib import Path
from typing import Any,Mapping,Sequence
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,confusion_matrix,f1_score,precision_recall_fscore_support,
)

class EvaluationError(ValueError):
    """Raised when labels, probabilities or evaluation metadata are inconsistent."""

def _validate_inputs(y_true:Sequence[int],probabilities:Any,class_order:Sequence[str]):
    classes=tuple(class_order)
    if not classes or len(set(classes))!=len(classes) or any(not isinstance(x,str) or not x for x in classes):
        raise EvaluationError("class_order must contain unique, non-empty class names.")
    y=np.asarray(y_true)
    p=np.asarray(probabilities,dtype=np.float64)
    if y.ndim!=1 or len(y)<1 or not np.issubdtype(y.dtype,np.integer):
        raise EvaluationError("y_true must be a non-empty vector of integer class indices.")
    y=y.astype(np.int64,copy=False)
    if np.any(y<0) or np.any(y>=len(classes)):
        raise EvaluationError("y_true contains class indices outside class_order.")
    if p.shape!=(len(y),len(classes)):
        raise EvaluationError(f"probabilities must have shape {(len(y),len(classes))}.")
    if not np.isfinite(p).all() or np.any(p<0) or np.any(p>1):
        raise EvaluationError("probabilities must be finite and within [0,1].")
    if not np.allclose(p.sum(axis=1),1.0,atol=1e-6):
        raise EvaluationError("probability rows must sum to one.")
    return y,p,classes

def _macro_f1(y:np.ndarray,pred:np.ndarray,n_classes:int)->float:
    return float(f1_score(y,pred,labels=np.arange(n_classes),average="macro",zero_division=0))

def stratified_bootstrap_macro_f1(
    y_true:Sequence[int],y_pred:Sequence[int],*,n_classes:int,
    n_resamples:int=1000,seed:int=42,confidence_level:float=.95,
)->dict[str,Any]:
    """Percentile CI from within-class resampling, preserving observed class counts."""
    y=np.asarray(y_true);pred=np.asarray(y_pred)
    if y.ndim!=1 or pred.ndim!=1 or len(y)<1 or len(y)!=len(pred):
        raise EvaluationError("Bootstrap labels and predictions must be non-empty aligned vectors.")
    if not np.issubdtype(y.dtype,np.integer) or not np.issubdtype(pred.dtype,np.integer):
        raise EvaluationError("Bootstrap labels and predictions must be integer class indices.")
    if n_classes<2 or np.any(y<0) or np.any(y>=n_classes) or np.any(pred<0) or np.any(pred>=n_classes):
        raise EvaluationError("Bootstrap class indices are outside the declared classes.")
    if isinstance(n_resamples,bool) or not isinstance(n_resamples,int) or n_resamples<1:
        raise EvaluationError("n_resamples must be a positive integer.")
    if isinstance(seed,bool) or not isinstance(seed,int): raise EvaluationError("seed must be an integer.")
    if not np.isfinite(confidence_level) or not 0<confidence_level<1:
        raise EvaluationError("confidence_level must be between zero and one.")
    rng=np.random.default_rng(seed)
    # Resample each observed true class independently. Declared but absent classes
    # remain in the fixed macro-F1 label set and contribute zero F1.
    groups=[np.flatnonzero(y==c) for c in range(n_classes)]
    groups=[indices for indices in groups if len(indices)>0]
    scores=np.empty(n_resamples,dtype=np.float64)
    for i in range(n_resamples):
        sampled=np.concatenate([rng.choice(indices,size=len(indices),replace=True) for indices in groups])
        scores[i]=_macro_f1(y[sampled],pred[sampled],n_classes)
    alpha=(1.0-confidence_level)/2.0
    return {
        "method":"stratified_percentile_bootstrap",
        "n_resamples":int(n_resamples),"seed":int(seed),
        "confidence_level":float(confidence_level),
        "ci_low":float(np.quantile(scores,alpha)),
        "ci_high":float(np.quantile(scores,1-alpha)),
        "bootstrap_mean":float(np.mean(scores)),
        "bootstrap_std":float(np.std(scores,ddof=1)) if n_resamples>1 else 0.0,
        "bootstrap_scores":scores.tolist(),
    }

def evaluate_classification(
    y_true:Sequence[int],probabilities:Any,class_order:Sequence[str],*,
    n_bootstrap:int=1000,seed:int=42,confidence_level:float=.95,
)->dict[str,Any]:
    """Compute fixed-class metrics, confusion matrix and seeded macro-F1 CI."""
    y,p,classes=_validate_inputs(y_true,probabilities,class_order)
    pred=np.argmax(p,axis=1).astype(np.int64)
    labels=np.arange(len(classes))
    precision,recall,f1,support=precision_recall_fscore_support(
        y,pred,labels=labels,zero_division=0,
    )
    bootstrap=stratified_bootstrap_macro_f1(
        y,pred,n_classes=len(classes),n_resamples=n_bootstrap,
        seed=seed,confidence_level=confidence_level,
    )
    confusion=confusion_matrix(y,pred,labels=labels)
    per_class=[
        {"class_index":int(i),"class_name":name,"precision":float(precision[i]),
         "recall":float(recall[i]),"f1":float(f1[i]),"support":int(support[i])}
        for i,name in enumerate(classes)
    ]
    return {
        "n_samples":int(len(y)),"class_order":list(classes),
        "macro_f1":float(np.mean(f1)),
        "macro_f1_ci_low":bootstrap["ci_low"],
        "macro_f1_ci_high":bootstrap["ci_high"],
        "accuracy":float(accuracy_score(y,pred)),
        "weighted_f1":float(f1_score(y,pred,labels=labels,average="weighted",zero_division=0)),
        "per_class":per_class,
        "confusion_matrix":confusion.astype(int).tolist(),
        "bootstrap":bootstrap,
    }

def _atomic_json(path:Path,payload:dict[str,Any])->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)

def _atomic_csv(path:Path,frame:pd.DataFrame)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    frame.to_csv(tmp,index=False)
    os.replace(tmp,path)

def evaluate_probability_artifact(
    probability_path:str|Path,label_table:str|Path,prediction_path:str|Path,
    class_order:Sequence[str],*,split:str,model_id:str,output_dir:str|Path="results",
    n_bootstrap:int=1000,seed:int=42,confidence_level:float=.95,
    excluded_pair_ids=None,
)->dict[str,Any]:
    """Join probabilities to labels by pair_key, fail on any order/key mismatch, persist reports."""
    if split not in ("dev","test"): raise EvaluationError("Only dev and test probability artifacts can be evaluated here.")
    labels=pd.read_csv(label_table,dtype={"pair_key":str,"source_split":str,"label_name":str})
    labels=labels.loc[labels.source_split==split].copy()
    if excluded_pair_ids is not None: labels=labels.loc[~labels.pair_key.isin(set(excluded_pair_ids))].copy()  # D05
    predictions=pd.read_csv(prediction_path,dtype={"pair_key":str})
    if "pair_key" not in labels or "label_index" not in labels or "pair_key" not in predictions:
        raise EvaluationError("Label and prediction tables must contain pair_key and label_index.")
    if labels.pair_key.duplicated().any() or predictions.pair_key.duplicated().any():
        raise EvaluationError("Label and prediction pair_key values must be unique.")
    if labels.pair_key.tolist()!=predictions.pair_key.tolist():
        raise EvaluationError("Label and prediction pair_key order differs; refusing positional evaluation.")
    probabilities=np.load(probability_path,allow_pickle=False)
    result=evaluate_classification(
        labels.label_index.to_numpy(),probabilities,class_order,
        n_bootstrap=n_bootstrap,seed=seed,confidence_level=confidence_level,
    )
    root=Path(output_dir)/"evaluation"/model_id
    root.mkdir(parents=True,exist_ok=True)
    report_path=root/f"{split}_metrics.json"
    class_path=root/f"{split}_per_class.csv"
    confusion_path=root/f"{split}_confusion_matrix.csv"
    bootstrap_path=root/f"{split}_bootstrap_scores.csv"
    _atomic_json(report_path,{
        "schema_version":1,"model_id":model_id,"split":split,
        "pair_key_sha256":hashlib.sha256(("\n".join(labels.pair_key)+"\n").encode()).hexdigest(),
        "probability_sha256":hashlib.sha256(Path(probability_path).read_bytes()).hexdigest(),
        "label_source":str(label_table),"probability_source":str(probability_path),
        **result,
    })
    _atomic_csv(class_path,pd.DataFrame(result["per_class"]))
    matrix=pd.DataFrame(result["confusion_matrix"],index=class_order,columns=class_order)
    matrix.index.name="true_label";matrix.to_csv(confusion_path)
    _atomic_csv(bootstrap_path,pd.DataFrame({"macro_f1":result["bootstrap"]["bootstrap_scores"]}))
    return {"metrics":result,"report_path":str(report_path),"per_class_path":str(class_path),
            "confusion_matrix_path":str(confusion_path),"bootstrap_scores_path":str(bootstrap_path)}
