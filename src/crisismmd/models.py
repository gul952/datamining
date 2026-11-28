"""Unimodal Logistic Regression training and dev-only C selection (6B)."""
from __future__ import annotations
import copy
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
from sklearn.neural_network import MLPClassifier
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
    extra_metadata:Mapping[str,Any]|None=None,timing_repeats:int=1,
)->dict[str,Any]:
    """Tune C on dev, then refit train+dev for test inference; test labels are not accepted.

    ``timing_repeats`` (D10/D41): final fit and test prediction are timed this many times and the median is
    reported; repeat fits are discarded, so models and probabilities do not depend on it."""
    if isinstance(timing_repeats,bool) or int(timing_repeats)<1: raise ModelTrainingError("timing_repeats must be >= 1.")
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
    fit_runs=[float(final_fit_seconds)]
    for _ in range(int(timing_repeats)-1):
        fit_runs.append(float(_fit_one(X_train_dev,y_train_dev,C=best_C,class_weight=weight_map,max_iter=max_iter,seed=seed)[1]))
    start=time.perf_counter()
    test_probabilities=_aligned_probabilities(final_model,X_test,classes)
    test_predictions=np.argmax(test_probabilities,axis=1).astype(np.int64)
    predict_runs=[float(time.perf_counter()-start)]
    for _ in range(int(timing_repeats)-1):
        start=time.perf_counter(); _aligned_probabilities(final_model,X_test,classes); predict_runs.append(float(time.perf_counter()-start))
    final_fit_seconds=float(np.median(fit_runs)); test_predict_seconds=float(np.median(predict_runs))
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
        "test_predict_time_s":float(test_predict_seconds),"timing_repeats":int(timing_repeats),
        "timing_statistic":"median","final_fit_time_s_runs":fit_runs,"test_predict_time_s_runs":predict_runs,"final_converged":bool(final_converged),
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



DEFAULT_MLP_HIDDEN_GRID=(128,256,512)
DEFAULT_MLP_LEARNING_RATE_GRID=(0.001,0.0003)
DEFAULT_MLP_SEEDS=(42,43,44,45,46)
DEFAULT_MLP_MAX_EPOCHS=100
DEFAULT_MLP_PATIENCE=10
DEFAULT_MLP_BATCH_SIZE=128

def _aligned_mlp_probabilities(model:MLPClassifier,matrix:Any,class_order:Sequence[str])->np.ndarray:
    raw=model.predict_proba(matrix)
    aligned=np.zeros((matrix.shape[0],len(class_order)),dtype=np.float64)
    for source_column,class_index in enumerate(model.classes_):
        index=int(class_index)
        if index<0 or index>=len(class_order): raise ModelTrainingError("MLP class index is outside the locked class order.")
        aligned[:,index]=raw[:,source_column]
    if set(map(int,model.classes_))!=set(range(len(class_order))):
        raise ModelTrainingError("Fitted MLP does not expose every class in class_order.")
    if not np.isfinite(aligned).all() or not np.allclose(aligned.sum(axis=1),1.0,atol=1e-6):
        raise ModelTrainingError("MLP probabilities are non-finite or do not sum to one.")
    return aligned

def _validate_mlp_settings(
    hidden_grid:Sequence[int],learning_rate_grid:Sequence[float],
    seeds:Sequence[int],max_epochs:int,patience:int,batch_size:int,
)->tuple[list[int],list[float],list[int]]:
    hidden=[]
    for value in hidden_grid:
        if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or int(value)<1:
            raise ModelTrainingError("Every hidden layer width must be a positive integer.")
        if int(value) not in hidden: hidden.append(int(value))
    rates=[]
    for value in learning_rate_grid:
        rate=float(value)
        if not np.isfinite(rate) or rate<=0: raise ModelTrainingError("Every learning rate must be finite and positive.")
        if rate not in rates: rates.append(rate)
    selected_seeds=[]
    for value in seeds:
        if isinstance(value,bool) or not isinstance(value,(int,np.integer)): raise ModelTrainingError("MLP seeds must be integers.")
        if int(value) not in selected_seeds: selected_seeds.append(int(value))
    if not hidden or not rates or not selected_seeds: raise ModelTrainingError("MLP grids and seeds must be non-empty.")
    for name,value in (("max_epochs",max_epochs),("patience",patience),("batch_size",batch_size)):
        if isinstance(value,bool) or not isinstance(value,int) or value<1:
            raise ModelTrainingError(f"{name} must be a positive integer.")
    if patience>max_epochs: raise ModelTrainingError("patience cannot exceed max_epochs.")
    return sorted(hidden),sorted(rates,reverse=True),selected_seeds

def _fit_mlp_with_dev_early_stopping(
    X_train:Any,y_train:np.ndarray,X_dev:Any,y_dev:np.ndarray,*,
    class_order:Sequence[str],sample_weights:np.ndarray,hidden_units:int,
    learning_rate:float,seed:int,max_epochs:int,patience:int,batch_size:int,
    min_delta:float=1e-4,
)->dict[str,Any]:
    """Train one MLP seed with one partial_fit epoch at a time and dev-F1 patience."""
    model=MLPClassifier(
        hidden_layer_sizes=(int(hidden_units),),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=min(int(batch_size),int(X_train.shape[0])),
        learning_rate="constant",
        learning_rate_init=float(learning_rate),
        max_iter=1,
        shuffle=True,
        random_state=int(seed),
        early_stopping=False,
        warm_start=False,
    )
    best_model=None
    best_score=-np.inf
    best_epoch=0
    stale_epochs=0
    history=[]
    started=time.perf_counter()
    for epoch in range(1,int(max_epochs)+1):
        if epoch==1:
            model.partial_fit(X_train,y_train,classes=np.arange(len(class_order)),sample_weight=sample_weights)
        else:
            model.partial_fit(X_train,y_train,sample_weight=sample_weights)
        probabilities=_aligned_mlp_probabilities(model,X_dev,class_order)
        predictions=np.argmax(probabilities,axis=1)
        score=float(f1_score(y_dev,predictions,labels=np.arange(len(class_order)),average="macro",zero_division=0))
        loss=float(model.loss_)
        history.append({"epoch":int(epoch),"dev_macro_f1":score,"training_loss":loss})
        if score>best_score+min_delta:
            best_score=score
            best_epoch=epoch
            best_model=copy.deepcopy(model)
            stale_epochs=0
        else:
            stale_epochs+=1
        if stale_epochs>=patience:
            break
    elapsed=time.perf_counter()-started
    if best_model is None: raise ModelTrainingError("MLP training failed to produce a finite dev checkpoint.")
    best_probabilities=_aligned_mlp_probabilities(best_model,X_dev,class_order)
    return {
        "model":best_model,
        "seed":int(seed),
        "best_epoch":int(best_epoch),
        "best_dev_macro_f1":float(best_score),
        "epochs_run":int(len(history)),
        "stopped_early":bool(len(history)<max_epochs),
        "training_time_s":float(elapsed),
        "best_training_loss":float(history[best_epoch-1]["training_loss"]),
        "history":history,
        "dev_probabilities":best_probabilities,
    }

def _fit_mlp_fixed_epochs(
    X_train:Any,y_train:np.ndarray,*,class_order:Sequence[str],sample_weights:np.ndarray,
    hidden_units:int,learning_rate:float,seed:int,epochs:int,batch_size:int,
)->tuple[MLPClassifier,float]:
    """Refit one final model on train+dev for the dev-selected epoch count."""
    model=MLPClassifier(
        hidden_layer_sizes=(int(hidden_units),),activation="relu",solver="adam",
        alpha=1e-4,batch_size=min(int(batch_size),int(X_train.shape[0])),
        learning_rate="constant",learning_rate_init=float(learning_rate),
        max_iter=1,shuffle=True,random_state=int(seed),early_stopping=False,
    )
    started=time.perf_counter()
    for epoch in range(int(epochs)):
        if epoch==0:
            model.partial_fit(X_train,y_train,classes=np.arange(len(class_order)),sample_weight=sample_weights)
        else:
            model.partial_fit(X_train,y_train,sample_weight=sample_weights)
    return model,float(time.perf_counter()-started)

def train_mlp_baseline(
    X_train:Any,y_train:Sequence[int],X_dev:Any,y_dev:Sequence[int],X_test:Any,*,
    class_order:Sequence[str],train_class_weights:Mapping[str,float],
    hidden_grid:Sequence[int]=DEFAULT_MLP_HIDDEN_GRID,
    learning_rate_grid:Sequence[float]=DEFAULT_MLP_LEARNING_RATE_GRID,
    seeds:Sequence[int]=DEFAULT_MLP_SEEDS,
    max_epochs:int=DEFAULT_MLP_MAX_EPOCHS,patience:int=DEFAULT_MLP_PATIENCE,
    batch_size:int=DEFAULT_MLP_BATCH_SIZE,seed_selection_min_delta:float=1e-4,
    model_path:str|Path|None=None,model_id:str="mlp",timing_repeats:int=1,
    extra_metadata:Mapping[str,Any]|None=None,
)->dict[str,Any]:
    """Tune MLP architecture/rate using mean dev macro-F1 over five seeds, then refit on train+dev.

    The implementation uses sklearn MLPClassifier.partial_fit so one weighted epoch
    can be followed by a dev check. The sklearn backend has no dropout parameter.
    """
    classes=tuple(class_order)
    if not classes or len(set(classes))!=len(classes): raise ModelTrainingError("class_order must be unique and non-empty.")
    for name,matrix in (("X_train",X_train),("X_dev",X_dev),("X_test",X_test)): _matrix_ok(matrix,name)
    if len({int(X_train.shape[1]),int(X_dev.shape[1]),int(X_test.shape[1])})!=1:
        raise ModelTrainingError("Train/dev/test feature dimensions must match.")
    ytr=_labels_ok(y_train,X_train.shape[0],len(classes),"train")
    ydev=_labels_ok(y_dev,X_dev.shape[0],len(classes),"dev")
    missing=set(range(len(classes)))-set(map(int,np.unique(ytr)))
    if missing: raise ModelTrainingError(f"Training labels are missing classes: {[classes[i] for i in sorted(missing)]}.")
    hidden_values,rate_values,seed_values=_validate_mlp_settings(
        hidden_grid,learning_rate_grid,seeds,max_epochs,patience,batch_size
    )
    if not np.isfinite(seed_selection_min_delta) or seed_selection_min_delta<0:
        raise ModelTrainingError("seed_selection_min_delta must be finite and non-negative.")
    weights_by_index=_weights_by_index(classes,train_class_weights)
    sample_weights=np.asarray([weights_by_index[int(y)] for y in ytr],dtype=np.float64)
    candidate_records=[]
    best=None
    selected_fits=None
    best_rank=None
    for hidden in hidden_values:
        for rate in rate_values:
            seed_fits=[]
            for seed_value in seed_values:
                fit=_fit_mlp_with_dev_early_stopping(
                    X_train,ytr,X_dev,ydev,class_order=classes,
                    sample_weights=sample_weights,hidden_units=hidden,
                    learning_rate=rate,seed=seed_value,max_epochs=max_epochs,
                    patience=patience,batch_size=batch_size,
                    min_delta=seed_selection_min_delta,
                )
                seed_fits.append(fit)
            scores=[fit["best_dev_macro_f1"] for fit in seed_fits]
            candidate={
                "hidden_units":int(hidden),
                "learning_rate":float(rate),
                "dropout":None,
                "dropout_status":"not_supported_by_sklearn_mlpclassifier",
                "mean_dev_macro_f1":float(np.mean(scores)),
                "std_dev_macro_f1":float(np.std(scores,ddof=0)),
                "seed_results":[{
                    "seed":fit["seed"],"best_epoch":fit["best_epoch"],
                    "best_dev_macro_f1":fit["best_dev_macro_f1"],
                    "epochs_run":fit["epochs_run"],"stopped_early":fit["stopped_early"],
                    "training_time_s":fit["training_time_s"],
                    "best_training_loss":fit["best_training_loss"],
                } for fit in seed_fits],
            }
            candidate_records.append(candidate)
            rank=(-candidate["mean_dev_macro_f1"],candidate["hidden_units"],-candidate["learning_rate"])
            if best_rank is None or rank<best_rank:
                best=candidate
                best_rank=rank
                selected_fits=seed_fits
            # Non-winning candidate seed models are released immediately to bound memory.
    if best is None or selected_fits is None:
        raise ModelTrainingError("MLP hyperparameter search produced no candidate model.")
    selected_hidden=int(best["hidden_units"])
    selected_rate=float(best["learning_rate"])
    del fit
    dev_probabilities=np.mean(
        np.stack([fit["dev_probabilities"] for fit in selected_fits],axis=0),axis=0
    )
    if not np.isfinite(dev_probabilities).all() or not np.allclose(dev_probabilities.sum(axis=1),1.0,atol=1e-6):
        raise ModelTrainingError("Ensemble dev probabilities are invalid.")
    X_train_dev=_vstack(X_train,X_dev)
    y_train_dev=np.concatenate((ytr,ydev))
    final_sample_weights=np.asarray([weights_by_index[int(y)] for y in y_train_dev],dtype=np.float64)
    final_epochs_by_seed={fit["seed"]:fit["best_epoch"] for fit in selected_fits}
    selected_models=[fit["model"] for fit in selected_fits]
    del selected_fits
    if isinstance(timing_repeats,bool) or int(timing_repeats)<1: raise ModelTrainingError("timing_repeats must be >= 1.")
    final_models=[]
    final_fit_seconds={}
    final_test_predict_seconds={}
    fit_runs_by_seed={}
    predict_runs_by_seed={}
    test_probabilities_by_seed=[]
    for seed_value in seed_values:
        def _final_fit(seed_value=seed_value):
            return _fit_mlp_fixed_epochs(
                X_train_dev,y_train_dev,class_order=classes,sample_weights=final_sample_weights,
                hidden_units=selected_hidden,learning_rate=selected_rate,seed=seed_value,
                epochs=final_epochs_by_seed[seed_value],batch_size=batch_size,
            )
        fitted,elapsed=_final_fit()
        fit_runs=[float(elapsed)]
        for _ in range(int(timing_repeats)-1): fit_runs.append(float(_final_fit()[1]))   # timing only, discarded
        final_models.append(fitted)
        predict_started=time.perf_counter()
        test_probabilities_by_seed.append(_aligned_mlp_probabilities(fitted,X_test,classes))
        predict_runs=[float(time.perf_counter()-predict_started)]
        for _ in range(int(timing_repeats)-1):
            predict_started=time.perf_counter(); _aligned_mlp_probabilities(fitted,X_test,classes)
            predict_runs.append(float(time.perf_counter()-predict_started))
        final_fit_seconds[str(seed_value)]=float(np.median(fit_runs))
        final_test_predict_seconds[str(seed_value)]=float(np.median(predict_runs))
        fit_runs_by_seed[str(seed_value)]=fit_runs; predict_runs_by_seed[str(seed_value)]=predict_runs
    test_probabilities=np.mean(np.stack(test_probabilities_by_seed,axis=0),axis=0)
    test_predictions=np.argmax(test_probabilities,axis=1).astype(np.int64)
    metadata={
        "schema_version":1,"model_id":str(model_id),"model_family":"mlp",
        "backend":"sklearn.neural_network.MLPClassifier",
        "class_order":list(classes),
        "class_weight_by_name":{k:float(v) for k,v in train_class_weights.items()},
        "class_weight_fit_population":"train_only",
        "loss":"log_loss_cross_entropy","sample_weighted":True,
        "hidden_grid":hidden_values,"learning_rate_grid":rate_values,
        "dropout":None,"dropout_applied":False,
        "dropout_note":"MLPClassifier backend does not implement dropout; this is not applied or simulated.",
        "selected_hidden_units":selected_hidden,"selected_learning_rate":selected_rate,
        "selected_seed_mean_dev_macro_f1":float(best["mean_dev_macro_f1"]),
        "selected_seed_std_dev_macro_f1":float(best["std_dev_macro_f1"]),
        "selected_candidate_seed_results":best["seed_results"],
        "candidate_results":candidate_records,
        "seeds":seed_values,"max_epochs":int(max_epochs),"patience":int(patience),
        "batch_size":int(batch_size),"alpha":1e-4,"activation":"relu","solver":"adam",
        "selection_metric":"macro_f1","selection_split":"dev",
        "final_refit_population":"train_plus_dev",
        "test_labels_used_for_fit_or_selection":False,
        "train_rows":int(X_train.shape[0]),"dev_rows":int(X_dev.shape[0]),
        "final_fit_rows":int(X_train_dev.shape[0]),"test_rows":int(X_test.shape[0]),
        "feature_dimensions":int(X_train.shape[1]),
        "final_fit_epochs_by_seed":{str(k):int(v) for k,v in final_epochs_by_seed.items()},
        "final_fit_time_s_by_seed":final_fit_seconds,
        "timing_repeats":int(timing_repeats),"timing_statistic":"median_per_seed; table value is the sum over the seed ensemble",
        "final_fit_time_s_runs_by_seed":fit_runs_by_seed,"final_test_predict_time_s_runs_by_seed":predict_runs_by_seed,
        "final_test_predict_time_s_by_seed":final_test_predict_seconds,
        "final_test_predict_time_s":float(sum(final_test_predict_seconds.values())),
        "dev_probabilities_from":"mean of five selected train-only checkpoints",
        "test_probabilities_from":"mean of five final train_plus_dev refit models",
    }
    if extra_metadata: metadata["experiment_contract"]=dict(extra_metadata)
    model_files=[]
    metadata_file=None
    if model_path is not None:
        base=Path(model_path); base.parent.mkdir(parents=True,exist_ok=True)
        for seed_value,model in zip(seed_values,final_models):
            target=base.with_name(f"{base.stem}_seed{seed_value}{base.suffix or '.joblib'}")
            temporary=target.with_name(target.name+".tmp")
            import joblib
            joblib.dump(model,temporary); os.replace(temporary,target)
            model_files.append(str(target))
        metadata_file=base.with_suffix(".metadata.json")
        temporary=metadata_file.with_name(metadata_file.name+".tmp")
        temporary.write_text(json.dumps(metadata,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
        os.replace(temporary,metadata_file)
    return {
        "models":final_models,"selection_models":selected_models,
        "selected_hidden_units":selected_hidden,"selected_learning_rate":selected_rate,
        "dev_macro_f1_mean":float(best["mean_dev_macro_f1"]),
        "dev_macro_f1_std":float(best["std_dev_macro_f1"]),
        "candidate_results":candidate_records,
        "dev_probabilities":dev_probabilities,
        "test_probabilities":test_probabilities,
        "test_predictions":test_predictions,
        "metadata":metadata,"model_paths":model_files,
        "metadata_path":str(metadata_file) if metadata_file else None,
    }
