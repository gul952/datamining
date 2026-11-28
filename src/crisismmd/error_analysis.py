"""Per-event metrics and privacy-safe error analysis (7B)."""
from __future__ import annotations
import json,os
from pathlib import Path
from typing import Any,Sequence
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

class ErrorAnalysisError(ValueError):
    """Raised for misaligned or malformed error-analysis inputs."""

def analyze_event_errors(
    pair_keys:Sequence[str],event_names:Sequence[str],y_true:Sequence[int],
    probabilities:Any,class_order:Sequence[str],*,top_k:int=20,
)->dict[str,Any]:
    classes=tuple(class_order)
    keys=[str(x) for x in pair_keys];events=[str(x) for x in event_names]
    y=np.asarray(y_true);p=np.asarray(probabilities,dtype=np.float64)
    if not keys or len(set(keys))!=len(keys) or any(not x.strip() for x in keys):
        raise ErrorAnalysisError("pair_keys must be unique, non-empty and nonblank.")
    if len(events)!=len(keys) or any(not x.strip() for x in events):
        raise ErrorAnalysisError("event_names must be nonblank and aligned to pair_keys.")
    if y.ndim!=1 or len(y)!=len(keys) or not np.issubdtype(y.dtype,np.integer):
        raise ErrorAnalysisError("y_true must be integer labels aligned to pair_keys.")
    if not classes or len(set(classes))!=len(classes) or np.any(y<0) or np.any(y>=len(classes)):
        raise ErrorAnalysisError("class_order or y_true indices are invalid.")
    if p.shape!=(len(keys),len(classes)) or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1):
        raise ErrorAnalysisError("probabilities have invalid shape or values.")
    if not np.allclose(p.sum(axis=1),1.0,atol=1e-6):
        raise ErrorAnalysisError("probability rows must sum to one.")
    if isinstance(top_k,bool) or not isinstance(top_k,int) or top_k<1:
        raise ErrorAnalysisError("top_k must be a positive integer.")
    pred=np.argmax(p,axis=1)
    confidence=p[np.arange(len(p)),pred]
    event_rows=[]
    for event in sorted(set(events)):
        ix=np.asarray([i for i,name in enumerate(events) if name==event],dtype=int)
        score=float(f1_score(y[ix],pred[ix],labels=np.arange(len(classes)),
                              average="macro",zero_division=0))
        event_rows.append({"event_name":event,"n_samples":int(len(ix)),
            "macro_f1":score,"correct":int(np.sum(y[ix]==pred[ix])),
            "errors":int(np.sum(y[ix]!=pred[ix]))})
    confusion={}
    for i in range(len(y)):
        if y[i]==pred[i]: continue
        key=(int(y[i]),int(pred[i]))
        confusion[key]=confusion.get(key,0)+1
    top_confusions=[
        {"true_index":a,"true_label":classes[a],"predicted_index":b,
         "predicted_label":classes[b],"count":count}
        for (a,b),count in sorted(confusion.items(),key=lambda item:(-item[1],item[0][0],item[0][1]))[:top_k]
    ]
    misclassified=[
        {"pair_key":keys[i],"event_name":events[i],"true_index":int(y[i]),
         "true_label":classes[int(y[i])],"predicted_index":int(pred[i]),
         "predicted_label":classes[int(pred[i])],"confidence":float(confidence[i])}
        for i in range(len(y)) if y[i]!=pred[i]
    ]
    return {"n_samples":len(keys),"n_events":len(event_rows),
        "n_errors":len(misclassified),"overall_accuracy":float(np.mean(y==pred)),
        "per_event":event_rows,"top_confusions":top_confusions,
        "misclassified":misclassified}

def _atomic_csv(path:Path,frame:pd.DataFrame)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp");frame.to_csv(tmp,index=False);os.replace(tmp,path)

def _atomic_json(path:Path,payload:dict[str,Any])->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)

def analyze_error_artifacts(
    probability_path:str|Path,label_table:str|Path,master_table:str|Path,
    prediction_path:str|Path,class_order:Sequence[str],*,split:str,model_id:str,
    output_dir:str|Path="results",top_k:int=20,excluded_pair_ids=None,
)->dict[str,str|dict[str,Any]]:
    if split not in ("dev","test"): raise ErrorAnalysisError("Only dev/test splits are supported.")
    labels=pd.read_csv(label_table,dtype={"pair_key":str,"source_split":str})
    labels=labels.loc[labels.source_split==split].copy()
    if excluded_pair_ids is not None: labels=labels.loc[~labels.pair_key.isin(set(excluded_pair_ids))].copy()  # D05
    master=pd.read_csv(master_table,dtype={"pair_key":str,"event_name":str})
    predictions=pd.read_csv(prediction_path,dtype={"pair_key":str})
    for frame,name in ((labels,"labels"),(master,"master"),(predictions,"predictions")):
        if "pair_key" not in frame or frame.pair_key.duplicated().any():
            raise ErrorAnalysisError(f"{name} table must have unique pair_key values.")
    if not {"label_index"}.issubset(labels.columns) or "event_name" not in master:
        raise ErrorAnalysisError("Label table needs label_index and master table needs event_name.")
    if labels.pair_key.tolist()!=predictions.pair_key.tolist():
        raise ErrorAnalysisError("Label and prediction pair_key order differs.")
    event_lookup=master.set_index("pair_key").event_name
    if not set(labels.pair_key).issubset(event_lookup.index):
        raise ErrorAnalysisError("Some labelled pairs are missing from the master event table.")
    events=event_lookup.loc[labels.pair_key].astype(str).tolist()
    probs=np.load(probability_path,allow_pickle=False)
    result=analyze_event_errors(labels.pair_key.tolist(),events,
        labels.label_index.to_numpy(),probs,class_order,top_k=top_k)
    root=Path(output_dir)/"error_analysis"/model_id
    paths={
        "per_event_path":root/f"{split}_per_event.csv",
        "top_confusions_path":root/f"{split}_top_confusions.csv",
        "misclassified_path":root/f"{split}_misclassified.csv",
        "summary_path":root/f"{split}_error_analysis.json",
    }
    _atomic_csv(paths["per_event_path"],pd.DataFrame(result["per_event"]))
    _atomic_csv(paths["top_confusions_path"],pd.DataFrame(result["top_confusions"],
        columns=["true_index","true_label","predicted_index","predicted_label","count"]))
    _atomic_csv(paths["misclassified_path"],pd.DataFrame(result["misclassified"],
        columns=["pair_key","event_name","true_index","true_label","predicted_index","predicted_label","confidence"]))
    _atomic_json(paths["summary_path"],{"schema_version":1,"model_id":model_id,"split":split,**result})
    return {"results":result,**{k:str(v) for k,v in paths.items()}}
