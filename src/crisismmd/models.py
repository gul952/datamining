"""Unimodal Logistic Regression training and dev-only C selection (6B)."""
from __future__ import annotations
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence
import joblib
import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from crisismmd.experiment import ExperimentContractError

DEFAULT_LOGREG_C_GRID=(0.01,0.1,1.0,10.0,100.0)
DEFAULT_LOGREG_MAX_ITER=2000

class ModelTrainingError(ValueError):
    """Raised when model inputs or experiment metadata are inconsistent."""

def _matrix_ok(matrix:Any,name:str)->None:
    if not hasattr(matrix,"shape") or len(matrix.shape)!=2 or matrix.shape[0]<1 or matrix.shape[1]<1:
        raise ModelTrainingError(f"{name} must be a non-empty 2-D matrix.")
    values=matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if not np.isfinite(values).all(): raise ModelTrainingError(f"{name} contains NaN or infinite values.")

def _labels_ok(labels:Sequence[int],n_rows:int,n_classes:int,name:str)->np.ndarray:
    y=np.asarray(labels)
    if y.ndim!=1 or len(y)!=n_rows: raise ModelTrainingError(f"{name} labels must align to matrix rows.")
    if not np.issubdtype(y.dtype,np.integer): raise ModelTrainingError(f"{name} labels must be integer class indices.")
    if np.any(y<0) or np.any(y>=n_classes): raise ModelTrainingError(f"{name} labels contain class indices outside class_order.")
    return y.astype(np.int64,copy=False)

def _vstack(first:Any,second:Any):
    if sparse.issparse(first) or sparse.issparse(second):
        return sparse.vstack((sparse.csr_matrix(first),sparse.csr_matrix(second)),format="csr")
    return np.vstack((np.asarray(first),np.asarray(second)))

def _weights_by_index(class_order:Sequence[str],weights:Mapping[str,float])->dict[int,float]:
    if set(weights)!=set(class_order): raise ModelTrainingError("Class weights must cover exactly the locked class order.")
    result={}
    for index,name in enumerate(class_order):
        value=float(weights[name])
        if not np.isfinite(value) or value<=0: raise ModelTrainingError(f"Invalid class weight for {name!r}.")
        result[index]=value
    return result

def _aligned_probabilities(model:LogisticRegression,matrix:Any,class_order:Sequence[str])->np.ndarray:
    raw=model.predict_proba(matrix)
    aligned=np.zeros((matrix.shape[0],len(class_order)),dtype=np.float64)
    for source_column,class_index in enumerate(model.classes_):
        index=int(class_index)
        if index<0 or index>=len(class_order): raise ModelTrainingError("Estimator class index is outside the locked class order.")
        aligned[:,index]=raw[:,source_column]
    if set(map(int,model.classes_))!=set(range(len(class_order))):
        raise ModelTrainingError("Fitted Logistic Regression does not expose every class in class_order.")
    if not np.isfinite(aligned).all() or not np.allclose(aligned.sum(axis=1),1.0,atol=1e-6):
        raise ModelTrainingError("Predicted class probabilities are non-finite or do not sum to one.")
    return aligned

def _fit_one(X:Any,y:np.ndarray,*,C:float,class_weight:dict[int,float],max_iter:int,seed:int):
    model=LogisticRegression(C=float(C),class_weight=class_weight,solver="lbfgs",
        max_iter=int(max_iter),random_state=int(seed))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",ConvergenceWarning)
        start=time.perf_counter()
        model.fit(X,y)
        fit_seconds=time.perf_counter()-start
    converged=not any(issubclass(item.category,ConvergenceWarning) for item in caught)
    return model,fit_seconds,converged

def train_logistic_regression_baseline(
    X_train:Any,y_train:Sequence[int],X_dev:Any,y_dev:Sequence[int],X_test:Any,*,
    class_order:Sequence[str],train_class_weights:Mapping[str,float],
    C_grid:Sequence[float]=DEFAULT_LOGREG_C_GRID,max_iter:int=DEFAULT_LOGREG_MAX_ITER,
    seed:int=42,model_path:str|Path|None=None,model_id:str="logistic_regression",
    extra_metadata:Mapping[str,Any]|None=None,
)->dict[str,Any]:
    """Tune C on dev, then refit train+dev for test inference; test labels are not accepted."""
    classes=tuple(class_order)
    if not classes or len(set(classes))!=len(classes): raise ModelTrainingError("class_order must be unique and non-empty.")
    for name,matrix in (("X_train",X_train),("X_dev",X_dev),("X_test",X_test)): _matrix_ok(matrix,name)
    if len({int(X_train.shape[1]),int(X_dev.shape[1]),int(X_test.shape[1])})!=1:
        raise ModelTrainingError("Train/dev/test feature dimensions must match.")
    ytr=_labels_ok(y_train,X_train.shape[0],len(classes),"train")
    ydev=_labels_ok(y_dev,X_dev.shape[0],len(classes),"dev")
    missing=set(range(len(classes)))-set(map(int,np.unique(ytr)))
    if missing: raise ModelTrainingError(f"Training labels are missing classes: {[classes[i] for i in sorted(missing)]}.")
    if len(C_grid)==0: raise ModelTrainingError("C_grid must contain at least one value.")
    c_values=[]
    for value in C_grid:
        c=float(value)
        if not np.isfinite(c) or c<=0: raise ModelTrainingError("Every C candidate must be a finite positive number.")
        if c not in c_values: c_values.append(c)
    c_values=sorted(c_values)
    if isinstance(max_iter,bool) or not isinstance(max_iter,int) or max_iter<1:
        raise ModelTrainingError("max_iter must be a positive integer.")
    if isinstance(seed,bool) or not isinstance(seed,int): raise ModelTrainingError("seed must be an integer.")
    weight_map=_weights_by_index(classes,train_class_weights)
    candidate_records=[]; selection_models={}
    for c in c_values:
        model,fit_seconds,converged=_fit_one(X_train,ytr,C=c,class_weight=weight_map,max_iter=max_iter,seed=seed)
        start=time.perf_counter()
        dev_predictions=model.predict(X_dev)
        dev_probabilities=_aligned_probabilities(model,X_dev,classes)
        predict_seconds=time.perf_counter()-start
        score=float(f1_score(ydev,dev_predictions,labels=np.arange(len(classes)),average="macro",zero_division=0))
        candidate_records.append({"C":c,"dev_macro_f1":score,"fit_time_s":float(fit_seconds),
            "dev_predict_time_s":float(predict_seconds),"converged":bool(converged),
            "n_iter":int(np.max(model.n_iter_))})
        selection_models[c]=(model,dev_probabilities,np.asarray(dev_predictions,dtype=np.int64))
    # Deterministic tie-break: best dev macro-F1, then smaller C.
    best=sorted(candidate_records,key=lambda row:(-row["dev_macro_f1"],row["C"]))[0]
    best_C=float(best["C"])
    selection_model,dev_probabilities,dev_predictions=selection_models[best_C]
    # Refit train+dev with the unchanged weights derived from train only.
    X_train_dev=_vstack(X_train,X_dev)
    y_train_dev=np.concatenate((ytr,ydev))
    final_model,final_fit_seconds,final_converged=_fit_one(
        X_train_dev,y_train_dev,C=best_C,class_weight=weight_map,max_iter=max_iter,seed=seed)
    start=time.perf_counter()
    test_probabilities=_aligned_probabilities(final_model,X_test,classes)
    test_predictions=np.argmax(test_probabilities,axis=1).astype(np.int64)
    test_predict_seconds=time.perf_counter()-start
    metadata={
        "schema_version":1,"model_id":str(model_id),"model_family":"logistic_regression",
        "class_order":list(classes),"class_weight_by_name":{k:float(v) for k,v in train_class_weights.items()},
        "class_weight_by_index":{str(k):float(v) for k,v in weight_map.items()},
        "class_weight_fit_population":"train_only","selection_metric":"macro_f1","selection_split":"dev",
        "C_grid":c_values,"candidate_results":candidate_records,"selected_C":best_C,
        "selected_dev_macro_f1":float(best["dev_macro_f1"]),"final_refit_population":"train_plus_dev",
        "test_labels_used_for_fit_or_selection":False,"solver":"lbfgs","max_iter":int(max_iter),
        "seed":int(seed),"train_rows":int(X_train.shape[0]),"dev_rows":int(X_dev.shape[0]),
        "final_fit_rows":int(X_train_dev.shape[0]),"test_rows":int(X_test.shape[0]),
        "feature_dimensions":int(X_train.shape[1]),"final_fit_time_s":float(final_fit_seconds),
        "test_predict_time_s":float(test_predict_seconds),"final_converged":bool(final_converged),
        "final_n_iter":int(np.max(final_model.n_iter_)),
        "dev_probabilities_from":"train_only_selected_estimator",
        "test_probabilities_from":"final_train_plus_dev_estimator",
    }
    if extra_metadata: metadata["experiment_contract"]=dict(extra_metadata)
    model_file=None; metadata_file=None
    if model_path is not None:
        model_file=Path(model_path); model_file.parent.mkdir(parents=True,exist_ok=True)
        tmp=model_file.with_name(model_file.name+".tmp")
        joblib.dump(final_model,tmp); os.replace(tmp,model_file)
        metadata_file=model_file.with_suffix(".metadata.json")
        tmp_meta=metadata_file.with_name(metadata_file.name+".tmp")
        tmp_meta.write_text(json.dumps(metadata,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
        os.replace(tmp_meta,metadata_file)
    return {"model":final_model,"selection_model":selection_model,"selected_C":best_C,
        "dev_macro_f1":float(best["dev_macro_f1"]),"candidate_results":candidate_records,
        "dev_probabilities":dev_probabilities,"dev_predictions":dev_predictions,
        "test_probabilities":test_probabilities,"test_predictions":test_predictions,
        "metadata":metadata,"model_path":str(model_file) if model_file else None,
        "metadata_path":str(metadata_file) if metadata_file else None}
