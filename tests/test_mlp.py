from __future__ import annotations
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pytest
from scipy import sparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from crisismmd.models import ModelTrainingError,train_mlp_baseline

def _data(seed=21):
    rng=np.random.default_rng(seed)
    centres=np.array([[-1.8,0.,0.,0.,0.,0.],[0.,1.8,0.,0.,0.,0.],[0.,0.,1.8,0.,0.,0.]])
    def make(counts):
        X=[]; y=[]
        for cls,n in enumerate(counts):
            X.append(centres[cls]+rng.normal(0,.3,size=(n,6)))
            y.extend([cls]*n)
        values=np.vstack(X).astype(np.float32)
        values/=np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-12)
        return values,np.asarray(y,dtype=np.int64)
    return make((30,20,12)),make((12,10,8)),make((11,9,7))

def _weights(y):
    return {name:len(y)/(3*np.sum(y==i)) for i,name in enumerate(("a","b","c"))}

def _fit(tr,dev,test,*,path=None,sparse_input=False):
    Xtr,ytr=tr; Xdev,ydev=dev; Xtest,_=test
    if sparse_input: Xtr,Xdev,Xtest=map(sparse.csr_matrix,(Xtr,Xdev,Xtest))
    return train_mlp_baseline(
        Xtr,ytr,Xdev,ydev,Xtest,class_order=("a","b","c"),
        train_class_weights=_weights(ytr),hidden_grid=(12,20),
        learning_rate_grid=(.01,.003),seeds=(42,43),max_epochs=12,
        patience=3,batch_size=16,model_path=path,model_id="synthetic_mlp",
    )

@pytest.mark.parametrize("sparse_input",[False,True])
def test_dense_and_sparse_mlp_outputs_have_locked_class_order(sparse_input):
    tr,dev,test=_data()
    result=_fit(tr,dev,test,sparse_input=sparse_input)
    assert result["selected_hidden_units"] in (12,20)
    assert result["selected_learning_rate"] in (.01,.003)
    assert result["dev_probabilities"].shape==(len(dev[1]),3)
    assert result["test_probabilities"].shape==(len(test[1]),3)
    np.testing.assert_allclose(result["dev_probabilities"].sum(axis=1),1.0,atol=1e-6)
    np.testing.assert_allclose(result["test_probabilities"].sum(axis=1),1.0,atol=1e-6)
    assert len(result["models"])==2 and len(result["selection_models"])==2
    assert result["metadata"]["class_weight_fit_population"]=="train_only"
    assert result["metadata"]["final_refit_population"]=="train_plus_dev"
    assert result["metadata"]["test_labels_used_for_fit_or_selection"] is False
    assert result["metadata"]["dropout_applied"] is False

def test_mlp_seed_grid_and_early_stopping_metadata_are_recorded():
    tr,dev,test=_data()
    result=_fit(tr,dev,test)
    for candidate in result["candidate_results"]:
        assert len(candidate["seed_results"])==2
        for seed in candidate["seed_results"]:
            assert 1<=seed["best_epoch"]<=seed["epochs_run"]<=12
            assert seed["stopped_early"]==(seed["epochs_run"]<12)
    for seed,epochs in result["metadata"]["final_fit_epochs_by_seed"].items():
        assert epochs>=1

def test_mlp_is_reproducible_for_fixed_grid_and_seeds():
    tr,dev,test=_data()
    a=_fit(tr,dev,test); b=_fit(tr,dev,test)
    assert a["selected_hidden_units"]==b["selected_hidden_units"]
    assert a["selected_learning_rate"]==b["selected_learning_rate"]
    for first,second in zip(a["candidate_results"],b["candidate_results"]):
        assert first["mean_dev_macro_f1"]==second["mean_dev_macro_f1"]
        assert first["std_dev_macro_f1"]==second["std_dev_macro_f1"]
        assert [x["best_epoch"] for x in first["seed_results"]]==[x["best_epoch"] for x in second["seed_results"]]
    np.testing.assert_allclose(a["dev_probabilities"],b["dev_probabilities"],atol=1e-7)
    np.testing.assert_allclose(a["test_probabilities"],b["test_probabilities"],atol=1e-7)

def test_final_seed_models_and_metadata_are_serialized(tmp_path):
    tr,dev,test=_data()
    result=_fit(tr,dev,test,path=tmp_path/"model.joblib")
    assert len(result["model_paths"])==2
    for path,model in zip(result["model_paths"],result["models"]):
        loaded=joblib.load(path)
        np.testing.assert_allclose(loaded.predict_proba(test[0]),model.predict_proba(test[0]),atol=1e-7)
    meta=tmp_path/"model.metadata.json"
    assert meta.is_file()
    saved=json.loads(meta.read_text(encoding="utf-8"))
    assert saved["seeds"]==[42,43]
    assert saved["dropout_applied"] is False

def test_mlp_rejects_bad_alignment_missing_classes_and_settings():
    tr,dev,test=_data()
    weights=_weights(tr[1])
    with pytest.raises(ModelTrainingError,match="align"):
        train_mlp_baseline(tr[0],tr[1][:-1],dev[0],dev[1],test[0],
            class_order=("a","b","c"),train_class_weights=weights,
            hidden_grid=(8,),learning_rate_grid=(.01,),seeds=(42,),max_epochs=3,patience=1)
    keep=tr[1]!=2
    with pytest.raises(ModelTrainingError,match="missing classes"):
        train_mlp_baseline(tr[0][keep],tr[1][keep],dev[0],dev[1],test[0],
            class_order=("a","b","c"),train_class_weights={"a":1.,"b":1.,"c":1.},
            hidden_grid=(8,),learning_rate_grid=(.01,),seeds=(42,),max_epochs=3,patience=1)
    with pytest.raises(ModelTrainingError,match="patience"):
        train_mlp_baseline(tr[0],tr[1],dev[0],dev[1],test[0],
            class_order=("a","b","c"),train_class_weights=weights,
            hidden_grid=(8,),learning_rate_grid=(.01,),seeds=(42,),max_epochs=3,patience=4)


def test_default_mlp_seed_set_is_the_locked_five_seed_ensemble():
    from crisismmd.models import DEFAULT_MLP_SEEDS
    tr,dev,test_data=_data()
    result=train_mlp_baseline(
        tr[0],tr[1],dev[0],dev[1],test_data[0],
        class_order=("a","b","c"),train_class_weights=_weights(tr[1]),
        hidden_grid=(8,),learning_rate_grid=(.01,),
        max_epochs=2,patience=1,batch_size=16,
    )
    assert DEFAULT_MLP_SEEDS==(42,43,44,45,46)
    assert result["metadata"]["seeds"]==[42,43,44,45,46]
    assert len(result["models"])==5
    assert result["test_probabilities"].shape==(len(test_data[1]),3)


def test_mlp_config_matches_supported_backend_and_default_search():
    import yaml
    repo_root=Path(__file__).resolve().parents[1]
    config=yaml.safe_load((repo_root/"configs"/"config.yaml").read_text(encoding="utf-8"))
    settings=config["models"]["mlp"]
    assert settings["backend"]=="sklearn"
    assert settings["hidden_grid"]==[128,256,512]
    assert settings["learning_rate_grid"]==[0.001,0.0003]
    assert settings["seeds"]==[42,43,44,45,46]
    assert settings["dropout"] is None
    assert "dropout_grid" not in settings
    assert settings["max_epochs"]==100
    assert settings["early_stop_patience"]==10
