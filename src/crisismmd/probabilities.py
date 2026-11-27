"""Leakage-safe train OOF, dev and test probability artefacts (6D)."""
from __future__ import annotations
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any,Mapping,Sequence
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from crisismmd.data import OFFICIAL_SPLITS
from crisismmd.experiment import compute_class_weights
from crisismmd.models import (
    ModelTrainingError,_fit_one,_aligned_probabilities,
    _fit_mlp_with_dev_early_stopping,_aligned_mlp_probabilities,
)

class ProbabilityArtifactError(ValueError):
    """Raised when OOF or probability artefacts are inconsistent."""

def _sha256_bytes(payload:bytes)->str:
    return hashlib.sha256(payload).hexdigest()

def _sha256_text(values:Sequence[str])->str:
    return _sha256_bytes(("\n".join(values)+"\n").encode("utf-8"))

def _validate_matrix(matrix:Any,name:str)->None:
    if not hasattr(matrix,"shape") or len(matrix.shape)!=2 or matrix.shape[0]<1 or matrix.shape[1]<1:
        raise ProbabilityArtifactError(f"{name} must be a non-empty 2-D feature matrix.")
    values=matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if not np.isfinite(values).all(): raise ProbabilityArtifactError(f"{name} contains NaN or infinite values.")

def _validate_probabilities(values:Any,n_rows:int,n_classes:int,name:str)->np.ndarray:
    probs=np.asarray(values,dtype=np.float64)
    if probs.shape!=(n_rows,n_classes): raise ProbabilityArtifactError(f"{name} must have shape {(n_rows,n_classes)}.")
    if not np.isfinite(probs).all(): raise ProbabilityArtifactError(f"{name} contains NaN or infinite values.")
    if np.any(probs<0) or np.any(probs>1): raise ProbabilityArtifactError(f"{name} contains values outside [0,1].")
    if not np.allclose(probs.sum(axis=1),1.0,atol=1e-6):
        raise ProbabilityArtifactError(f"{name} probability rows must sum to one.")
    return probs

def _atomic_npy(path:Path,values:np.ndarray)->str:
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    with temporary.open("wb") as handle:
        np.save(handle,np.asarray(values,dtype=np.float32),allow_pickle=False)
    os.replace(temporary,path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    return digest

def _atomic_csv(path:Path,frame:pd.DataFrame)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    frame.to_csv(temporary,index=False)
    os.replace(temporary,path)

def _atomic_json(path:Path,payload:dict[str,Any])->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(payload,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(temporary,path)

def _row_prediction_frame(
    pair_keys:Sequence[str],feature_rows:Sequence[int],probabilities:np.ndarray,
    class_order:Sequence[str],fold_ids:Sequence[int]|None,
)->pd.DataFrame:
    indices=np.argmax(probabilities,axis=1)
    frame=pd.DataFrame({
        "pair_key":list(pair_keys),
        "row":np.arange(len(pair_keys),dtype=int),
        "feature_row_index":np.asarray(feature_rows,dtype=int),
        "predicted_index":indices.astype(int),
        "predicted_label":[class_order[int(i)] for i in indices],
        "confidence":probabilities[np.arange(len(indices)),indices],
    })
    if fold_ids is not None: frame["oof_fold"]=np.asarray(fold_ids,dtype=int)
    return frame

def _fold_weights(y:np.ndarray,class_order:Sequence[str])->tuple[dict[str,float],dict[int,float]]:
    counts=np.bincount(y,minlength=len(class_order))
    if len(counts)!=len(class_order) or np.any(counts==0):
        raise ProbabilityArtifactError("Every training fold must contain every class.")
    n=len(y); k=len(class_order)
    by_name={name:float(n/(k*int(counts[i]))) for i,name in enumerate(class_order)}
    by_index={i:by_name[name] for i,name in enumerate(class_order)}
    return by_name,by_index

def generate_oof_probability_artifacts(
    model_family:str,
    model_id:str,
    X_train:Any,
    y_train:Sequence[int],
    X_dev:Any,
    X_test:Any,
    dev_probabilities:Any,
    test_probabilities:Any,
    pair_keys_by_split:Mapping[str,Sequence[str]],
    feature_row_indices_by_split:Mapping[str,Sequence[int]],
    class_order:Sequence[str],
    *,
    output_dir:str|Path="results",
    y_dev:Sequence[int]|None=None,
    n_splits:int=5,
    seed:int=42,
    scaling_policy:str="none",
    logistic_regression_C:float=1.0,
    logistic_regression_max_iter:int=2000,
    mlp_hidden_units:int=256,
    mlp_learning_rate:float=0.001,
    mlp_seeds:Sequence[int]=(42,43,44,45,46),
    mlp_max_epochs:int=100,
    mlp_patience:int=10,
    mlp_batch_size:int=128,
)->dict[str,Any]:
    """Generate OOF train probabilities plus selected-model dev/test probabilities.

    No test labels are accepted. For MLP OOF folds, the fixed external dev split
    supplies epoch early stopping; each OOF validation fold is never used for fitting,
    class-weight calculation or early stopping.
    """
    if model_family not in ("logistic_regression","mlp"):
        raise ProbabilityArtifactError("model_family must be 'logistic_regression' or 'mlp'.")
    if not isinstance(model_id,str) or not re.fullmatch(r"[a-z0-9_]+",model_id):
        raise ProbabilityArtifactError("model_id must be a safe lowercase path component.")
    classes=tuple(class_order)
    if not classes or len(set(classes))!=len(classes): raise ProbabilityArtifactError("class_order must be unique and non-empty.")
    if set(pair_keys_by_split)!=set(OFFICIAL_SPLITS) or set(feature_row_indices_by_split)!=set(OFFICIAL_SPLITS):
        raise ProbabilityArtifactError(f"pair-key and feature-row mappings must contain exactly {OFFICIAL_SPLITS}.")
    if isinstance(n_splits,bool) or not isinstance(n_splits,int) or n_splits<2:
        raise ProbabilityArtifactError("n_splits must be an integer of at least two.")
    if isinstance(seed,bool) or not isinstance(seed,int): raise ProbabilityArtifactError("seed must be an integer.")
    if scaling_policy not in ("none","standard"): raise ProbabilityArtifactError("scaling_policy must be 'none' or 'standard'.")
    _validate_matrix(X_train,"X_train"); _validate_matrix(X_dev,"X_dev"); _validate_matrix(X_test,"X_test")
    if len({int(X_train.shape[1]),int(X_dev.shape[1]),int(X_test.shape[1])})!=1:
        raise ProbabilityArtifactError("Train/dev/test feature dimensions must match.")
    ytr=np.asarray(y_train)
    if ytr.ndim!=1 or len(ytr)!=X_train.shape[0] or not np.issubdtype(ytr.dtype,np.integer):
        raise ProbabilityArtifactError("y_train must be integer labels aligned to X_train.")
    ytr=ytr.astype(np.int64,copy=False)
    if np.any(ytr<0) or np.any(ytr>=len(classes)): raise ProbabilityArtifactError("y_train contains an index outside class_order.")
    counts=np.bincount(ytr,minlength=len(classes))
    if len(counts)!=len(classes) or np.any(counts<n_splits):
        raise ProbabilityArtifactError(f"Each class needs at least {n_splits} training rows for stratified OOF; counts={counts.tolist()}.")
    train_keys=[str(x) for x in pair_keys_by_split["train"]]
    if len(train_keys)!=len(ytr) or len(set(train_keys))!=len(train_keys) or any(not x.strip() for x in train_keys):
        raise ProbabilityArtifactError("Train pair keys must be unique, nonblank and row-aligned.")
    all_keys={}
    for split in OFFICIAL_SPLITS:
        keys=[str(x) for x in pair_keys_by_split[split]]
        rows=list(feature_row_indices_by_split[split])
        n_rows={"train":X_train.shape[0],"dev":X_dev.shape[0],"test":X_test.shape[0]}[split]
        if len(keys)!=n_rows or len(set(keys))!=len(keys) or any(not x.strip() for x in keys):
            raise ProbabilityArtifactError(f"{split} pair keys must be unique, nonblank and row-aligned.")
        if len(rows)!=n_rows or any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or int(v)<0 for v in rows):
            raise ProbabilityArtifactError(f"{split} feature row indices must be non-negative integers aligned to rows.")
        all_keys[split]=keys
    if len(set(all_keys["train"])&set(all_keys["dev"])) or len(set(all_keys["train"])&set(all_keys["test"])) or len(set(all_keys["dev"])&set(all_keys["test"])):
        raise ProbabilityArtifactError("Pair keys overlap across official splits.")
    dev_probs=_validate_probabilities(dev_probabilities,X_dev.shape[0],len(classes),"dev_probabilities")
    test_probs=_validate_probabilities(test_probabilities,X_test.shape[0],len(classes),"test_probabilities")
    dev_y=None
    if model_family=="mlp":
        if y_dev is None: raise ProbabilityArtifactError("y_dev is required for MLP fold-specific dev early stopping.")
        dev_y=np.asarray(y_dev)
        if dev_y.ndim!=1 or len(dev_y)!=X_dev.shape[0] or not np.issubdtype(dev_y.dtype,np.integer):
            raise ProbabilityArtifactError("y_dev must be integer labels aligned to X_dev.")
        if np.any(dev_y<0) or np.any(dev_y>=len(classes)): raise ProbabilityArtifactError("y_dev contains a class index outside class_order.")
        dev_y=dev_y.astype(np.int64,copy=False)
        if isinstance(mlp_hidden_units,bool) or not isinstance(mlp_hidden_units,int) or mlp_hidden_units<1:
            raise ProbabilityArtifactError("mlp_hidden_units must be positive.")
        if not np.isfinite(mlp_learning_rate) or mlp_learning_rate<=0: raise ProbabilityArtifactError("mlp_learning_rate must be positive and finite.")
        if not mlp_seeds or len(set(mlp_seeds))!=len(mlp_seeds): raise ProbabilityArtifactError("mlp_seeds must be non-empty and unique.")
    elif not np.isfinite(logistic_regression_C) or logistic_regression_C<=0:
        raise ProbabilityArtifactError("logistic_regression_C must be positive and finite.")
    feature_dimensions=int(X_train.shape[1])
    splitter=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=seed)
    oof=np.full((len(ytr),len(classes)),np.nan,dtype=np.float64)
    fold_ids=np.full(len(ytr),-1,dtype=np.int64)
    fold_records=[]
    total_fit_seconds=0.0
    for fold,(fit_indices,validation_indices) in enumerate(splitter.split(np.zeros(len(ytr)),ytr)):
        if len(set(fit_indices)&set(validation_indices)) or len(fit_indices)+len(validation_indices)!=len(ytr):
            raise ProbabilityArtifactError(f"Fold {fold} train/validation indices are not a disjoint partition.")
        if np.any(fold_ids[validation_indices]!=-1):
            raise ProbabilityArtifactError("An OOF training row was assigned to more than one validation fold.")
        X_fit=X_train[fit_indices]
        X_valid=X_train[validation_indices]
        X_external_dev=X_dev
        scaler_metadata={"policy":"none","fit_split":None}
        scaler_hash=None
        if scaling_policy=="standard":
            scaler=StandardScaler(with_mean=False,copy=True)
            X_fit=scaler.fit_transform(X_fit)
            X_valid=scaler.transform(X_valid)
            X_external_dev=scaler.transform(X_dev)
            scaler_metadata={"policy":"standard","fit_split":"fold_train_only","fit_rows":int(len(fit_indices))}
            scaler_hash=_sha256_bytes(np.asarray(scaler.scale_,dtype=np.float64).tobytes())
        y_fit=ytr[fit_indices]
        fold_class_weights,weights_by_index=_fold_weights(y_fit,classes)
        started=time.perf_counter()
        if model_family=="logistic_regression":
            weight_map={int(k):float(v) for k,v in weights_by_index.items()}
            estimator,fit_time,converged=_fit_one(
                X_fit,y_fit,C=float(logistic_regression_C),class_weight=weight_map,
                max_iter=int(logistic_regression_max_iter),seed=seed+fold,
            )
            fold_probs=_aligned_probabilities(estimator,X_valid,classes)
            fold_fit_seconds=float(fit_time)
            fold_details={"converged":bool(converged),"n_iter":int(np.max(estimator.n_iter_))}
        else:
            fold_seed_probs=[]
            fold_seed_details=[]
            sample_weights=np.asarray([weights_by_index[int(label)] for label in y_fit],dtype=np.float64)
            for seed_value in mlp_seeds:
                fitted=_fit_mlp_with_dev_early_stopping(
                    X_fit,y_fit,X_external_dev,dev_y,class_order=classes,
                    sample_weights=sample_weights,hidden_units=mlp_hidden_units,
                    learning_rate=mlp_learning_rate,seed=int(seed_value),
                    max_epochs=mlp_max_epochs,patience=mlp_patience,batch_size=mlp_batch_size,
                )
                fold_seed_probs.append(_aligned_mlp_probabilities(fitted["model"],X_valid,classes))
                fold_seed_details.append({
                    "seed":int(seed_value),"best_epoch":int(fitted["best_epoch"]),
                    "best_dev_macro_f1":float(fitted["best_dev_macro_f1"]),
                    "epochs_run":int(fitted["epochs_run"]),
                })
            fold_probs=np.mean(np.stack(fold_seed_probs,axis=0),axis=0)
            fold_fit_seconds=float(time.perf_counter()-started)
            fold_details={"seed_results":fold_seed_details}
        total_fit_seconds+=fold_fit_seconds
        if not np.isfinite(fold_probs).all() or not np.allclose(fold_probs.sum(axis=1),1.0,atol=1e-6):
            raise ProbabilityArtifactError(f"Fold {fold} generated invalid probabilities.")
        oof[validation_indices]=fold_probs
        fold_ids[validation_indices]=fold
        fold_ids_set=set(map(str,np.asarray(train_keys,dtype=object)[fit_indices]))
        validation_set=set(map(str,np.asarray(train_keys,dtype=object)[validation_indices]))
        fold_records.append({
            "fold":int(fold),"fit_row_count":int(len(fit_indices)),
            "validation_row_count":int(len(validation_indices)),
            "fit_pair_keys_sha256":_sha256_text(sorted(fold_ids_set)),
            "validation_pair_keys_sha256":_sha256_text(sorted(validation_set)),
            "fit_and_validation_pair_keys_disjoint":bool(not fold_ids_set.intersection(validation_set)),
            "fit_class_counts":{name:int(np.count_nonzero(y_fit==i)) for i,name in enumerate(classes)},
            "fold_class_weights":fold_class_weights,
            "fit_time_s":float(fold_fit_seconds),
            "scaler":scaler_metadata,
            "scaler_scale_sha256":scaler_hash,
            **fold_details,
        })
    if np.any(fold_ids<0) or not np.isfinite(oof).all():
        raise ProbabilityArtifactError("OOF probabilities did not cover every train row exactly once.")
    oof=_validate_probabilities(oof,len(ytr),len(classes),"train_oof")
    probabilities_root=Path(output_dir)/"probabilities"
    predictions_root=Path(output_dir)/"predictions"
    arrays={"train_oof":oof,"dev":dev_probs,"test":test_probs}
    digests={}
    paths={}
    for split,values in arrays.items():
        path=probabilities_root/f"{model_id}_{split}.npy"
        digests[split]=_atomic_npy(path,values)
        paths[split]=str(path)
    predictions={}
    for split,values in arrays.items():
        source_split="train" if split=="train_oof" else split
        path=predictions_root/f"{model_id}_{split}.csv"
        predictions[split]=str(path)
        _atomic_csv(path,_row_prediction_frame(
            all_keys[source_split],feature_row_indices_by_split[source_split],values,classes,
            fold_ids if split=="train_oof" else None,
        ))
    classes_path=probabilities_root/"classes.json"
    if classes_path.exists():
        try: classes_data=json.loads(classes_path.read_text(encoding="utf-8"))
        except (OSError,json.JSONDecodeError) as exc: raise ProbabilityArtifactError("Existing classes.json is invalid.") from exc
        if not isinstance(classes_data,dict): raise ProbabilityArtifactError("Existing classes.json must be an object.")
    else: classes_data={"schema_version":1,"models":{}}
    if classes_data.get("models",{}).get(model_id) not in (None,list(classes)):
        raise ProbabilityArtifactError(f"classes.json already has a different class order for {model_id}.")
    classes_data.setdefault("models",{})[model_id]=list(classes)
    _atomic_json(classes_path,classes_data)
    metadata={
        "schema_version":1,"model_id":model_id,"model_family":model_family,
        "class_order":list(classes),"n_splits":int(n_splits),"seed":int(seed),
        "scaling_policy":scaling_policy,"feature_dimensions":feature_dimensions,
        "row_order_source":"feature_store_pair_key_order_filtered_to_task_label_rows",
        "rows":{"train_oof":len(ytr),"dev":len(dev_probs),"test":len(test_probs)},
        "pair_key_sha256":{split:_sha256_text(all_keys[split]) for split in OFFICIAL_SPLITS},
        "feature_row_indices_sha256":{
            split:_sha256_bytes(np.asarray(feature_row_indices_by_split[split],dtype=np.int64).tobytes())
            for split in OFFICIAL_SPLITS
        },
        "fold_assignment":fold_ids.astype(int).tolist(),
        "folds":fold_records,"oof_training_rows_covered_once":True,
        "total_oof_fit_time_s":float(total_fit_seconds),
        "model_parameters":{
            "C":float(logistic_regression_C) if model_family=="logistic_regression" else None,
            "max_iter":int(logistic_regression_max_iter) if model_family=="logistic_regression" else None,
            "hidden_units":int(mlp_hidden_units) if model_family=="mlp" else None,
            "learning_rate":float(mlp_learning_rate) if model_family=="mlp" else None,
            "mlp_seeds":[int(x) for x in mlp_seeds] if model_family=="mlp" else None,
            "mlp_max_epochs":int(mlp_max_epochs) if model_family=="mlp" else None,
            "mlp_patience":int(mlp_patience) if model_family=="mlp" else None,
            "mlp_batch_size":int(mlp_batch_size) if model_family=="mlp" else None,
        },
        "probability_files":paths,"prediction_files":predictions,
        "probability_sha256":digests,"classes_file":str(classes_path),
        "test_labels_accepted":False,"test_labels_used":False,
    }
    metadata_path=probabilities_root/f"{model_id}_metadata.json"
    _atomic_json(metadata_path,metadata)
    return {"model_id":model_id,"probabilities":arrays,"fold_ids":fold_ids,
            "folds":fold_records,"metadata":metadata,"metadata_path":str(metadata_path),
            "probability_paths":paths,"prediction_paths":predictions,"classes_path":str(classes_path)}
