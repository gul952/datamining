from __future__ import annotations
import json,sys
from pathlib import Path
import joblib
import numpy as np
import pytest
from scipy import sparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from crisismmd.models import ModelTrainingError,train_logistic_regression_baseline

def _synthetic(seed=12):
    rng=np.random.default_rng(seed)
    centres=np.array([[2.,0.,0.,0.],[0.,2.,0.,0.],[0.,0.,2.,0.]])
    def make(counts,noise=.25):
        X=[]; y=[]
        for cls,n in enumerate(counts):
            X.append(centres[cls]+rng.normal(0,noise,size=(n,4))); y.extend([cls]*n)
        values=np.vstack(X).astype(np.float64)
        values/=np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-12)
        return values,np.asarray(y,dtype=np.int64)
    return make((45,25,15)),make((15,12,9)),make((14,11,8))

def _weights(y):
    return {name:len(y)/(3*np.sum(y==i)) for i,name in enumerate(("a","b","c"))}

def _train(Xtr,ytr,Xdev,ydev,Xtest,path=None):
    return train_logistic_regression_baseline(Xtr,ytr,Xdev,ydev,Xtest,
        class_order=("a","b","c"),train_class_weights=_weights(ytr),
        C_grid=(.01,.1,1.,10.),max_iter=1000,model_path=path,model_id="synthetic_lr")

@pytest.mark.parametrize("sparse_input",[False,True])
def test_dense_and_sparse_logistic_regression_tune_and_align_probabilities(sparse_input):
    (tr,dev,test)=_synthetic(); Xtr,ytr=tr; Xdev,ydev=dev; Xtest,_=test
    if sparse_input: Xtr,Xdev,Xtest=map(sparse.csr_matrix,(Xtr,Xdev,Xtest))
    result=_train(Xtr,ytr,Xdev,ydev,Xtest)
    assert result["selected_C"] in (.01,.1,1.,10.)
    assert result["metadata"]["selection_split"]=="dev"
    assert result["metadata"]["class_weight_fit_population"]=="train_only"
    assert result["metadata"]["final_refit_population"]=="train_plus_dev"
    assert result["metadata"]["test_labels_used_for_fit_or_selection"] is False
    assert result["dev_probabilities"].shape==(len(ydev),3)
    assert result["test_probabilities"].shape==(len(test[1]),3)
    np.testing.assert_allclose(result["dev_probabilities"].sum(axis=1),1.,atol=1e-6)
    np.testing.assert_allclose(result["test_probabilities"].sum(axis=1),1.,atol=1e-6)

def test_c_selection_and_probabilities_are_deterministic():
    tr,dev,test=_synthetic()
    a=_train(tr[0],tr[1],dev[0],dev[1],test[0]); b=_train(tr[0],tr[1],dev[0],dev[1],test[0])
    assert a["selected_C"]==b["selected_C"]
    for first,second in zip(a["candidate_results"],b["candidate_results"]):
        assert first["C"]==second["C"]
        assert first["dev_macro_f1"]==second["dev_macro_f1"]
        assert first["converged"]==second["converged"]
        assert first["n_iter"]==second["n_iter"]
    np.testing.assert_allclose(a["dev_probabilities"],b["dev_probabilities"],atol=1e-10)
    np.testing.assert_allclose(a["test_probabilities"],b["test_probabilities"],atol=1e-10)

def test_final_model_and_metadata_are_serialized(tmp_path):
    tr,dev,test=_synthetic(); path=tmp_path/"model.joblib"
    result=_train(tr[0],tr[1],dev[0],dev[1],test[0],path)
    meta=tmp_path/"model.metadata.json"
    assert path.is_file() and meta.is_file()
    loaded=joblib.load(path)
    np.testing.assert_allclose(loaded.predict_proba(test[0]),result["test_probabilities"],atol=1e-10)
    assert json.loads(meta.read_text())["class_order"]==["a","b","c"]

def test_missing_classes_and_bad_c_grid_are_rejected():
    tr,dev,test=_synthetic(); weights={"a":1.,"b":1.,"c":1.}
    mask=tr[1]!=2
    with pytest.raises(ModelTrainingError,match="missing classes"):
        train_logistic_regression_baseline(tr[0][mask],tr[1][mask],dev[0],dev[1],test[0],
            class_order=("a","b","c"),train_class_weights=weights)
    with pytest.raises(ModelTrainingError,match="positive"):
        train_logistic_regression_baseline(tr[0],tr[1],dev[0],dev[1],test[0],
            class_order=("a","b","c"),train_class_weights=weights,C_grid=(0.,1.))

def test_train_dev_test_shape_and_label_alignment_are_enforced():
    tr,dev,test=_synthetic(); weights={"a":1.,"b":1.,"c":1.}
    with pytest.raises(ModelTrainingError,match="align"):
        train_logistic_regression_baseline(tr[0],tr[1][:-1],dev[0],dev[1],test[0],
            class_order=("a","b","c"),train_class_weights=weights)
    with pytest.raises(ModelTrainingError,match="dimensions"):
        train_logistic_regression_baseline(tr[0],tr[1],dev[0][:,:-1],dev[1],test[0],
            class_order=("a","b","c"),train_class_weights=weights)
