from __future__ import annotations
import inspect
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from crisismmd.probabilities import ProbabilityArtifactError,generate_oof_probability_artifacts

def _data(seed=81):
    rng=np.random.default_rng(seed)
    centres=np.array([[-1.8,0.,0.,0.,0.,0.,0.,0.],
                      [0.,1.8,0.,0.,0.,0.,0.,0.],
                      [0.,0.,1.8,0.,0.,0.,0.,0.]])
    def make(counts):
        X=[]; y=[]
        for cls,n in enumerate(counts):
            X.append(centres[cls]+rng.normal(0,.35,size=(n,8))); y.extend([cls]*n)
        values=np.vstack(X).astype(np.float32)
        values/=np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-12)
        return values,np.asarray(y,dtype=np.int64)
    return make((15,15,15)),make((6,6,6)),make((5,5,5))

def _probabilities(n):
    values=np.tile(np.array([[.65,.25,.10]],dtype=np.float64),(n,1))
    return values

def _inputs(tmp_path,*,scaling="none"):
    train,dev,test=_data()
    ids={
        "train":[f"train-{i}" for i in range(len(train[1]))],
        "dev":[f"dev-{i}" for i in range(len(dev[1]))],
        "test":[f"test-{i}" for i in range(len(test[1]))],
    }
    rows={split:list(range(len(ids[split]))) for split in ids}
    return train,dev,test,ids,rows

def test_logistic_oof_covers_each_train_row_once_and_writes_all_artifacts(tmp_path):
    tr,dev,test,ids,rows=_inputs(tmp_path)
    result=generate_oof_probability_artifacts(
        "logistic_regression","informative__text_mpnet__logistic_regression",
        tr[0],tr[1],dev[0],test[0],_probabilities(len(dev[1])),_probabilities(len(test[1])),
        ids,rows,("informative","not_informative","other"),
        n_splits=5,seed=42,logistic_regression_C=1.0,output_dir=tmp_path,
    )
    assert result["probabilities"]["train_oof"].shape==(45,3)
    assert result["fold_ids"].shape==(45,)
    assert set(result["fold_ids"])=={0,1,2,3,4}
    np.testing.assert_allclose(result["probabilities"]["train_oof"].sum(axis=1),1.0,atol=1e-6)
    for split in ("train_oof","dev","test"):
        assert Path(result["probability_paths"][split]).is_file()
        assert Path(result["prediction_paths"][split]).is_file()
        saved=np.load(result["probability_paths"][split],allow_pickle=False)
        np.testing.assert_allclose(saved.sum(axis=1),1.0,atol=1e-6)
    predictions=pd.read_csv(result["prediction_paths"]["train_oof"])
    assert len(predictions)==45 and predictions["oof_fold"].nunique()==5
    metadata=json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))
    assert metadata["oof_training_rows_covered_once"] is True
    assert metadata["test_labels_accepted"] is False
    assert all(fold["fit_and_validation_pair_keys_disjoint"] for fold in metadata["folds"])
    assert json.loads(Path(result["classes_path"]).read_text())["models"]["informative__text_mpnet__logistic_regression"]==[
        "informative","not_informative","other"
    ]

def test_fold_class_weights_and_scalers_are_fit_only_on_each_fold_train(tmp_path):
    tr,dev,test,ids,rows=_inputs(tmp_path)
    result=generate_oof_probability_artifacts(
        "logistic_regression","informative__text_tfidf__logistic_regression",
        sparse.csr_matrix(tr[0]),tr[1],sparse.csr_matrix(dev[0]),sparse.csr_matrix(test[0]),
        _probabilities(len(dev[1])),_probabilities(len(test[1])),ids,rows,
        ("informative","not_informative","other"),n_splits=3,scaling_policy="standard",
        output_dir=tmp_path,
    )
    for fold in result["folds"]:
        assert fold["scaler"]["fit_split"]=="fold_train_only"
        assert fold["scaler"]["fit_rows"]==30
        assert fold["fit_and_validation_pair_keys_disjoint"] is True

def test_mlp_oof_uses_dev_only_for_fold_early_stopping_and_averages_seeds(tmp_path):
    tr,dev,test,ids,rows=_inputs(tmp_path)
    result=generate_oof_probability_artifacts(
        "mlp","informative__text_mpnet__mlp",
        tr[0],tr[1],dev[0],test[0],_probabilities(len(dev[1])),_probabilities(len(test[1])),
        ids,rows,("informative","not_informative","other"),
        y_dev=dev[1],n_splits=3,mlp_hidden_units=8,mlp_learning_rate=.01,
        mlp_seeds=(42,43),mlp_max_epochs=6,mlp_patience=2,mlp_batch_size=12,
        output_dir=tmp_path,
    )
    assert result["probabilities"]["train_oof"].shape==(45,3)
    assert np.isfinite(result["probabilities"]["train_oof"]).all()
    assert all(len(fold["seed_results"])==2 for fold in result["folds"])
    assert all(item["best_epoch"]<=item["epochs_run"]<=6
               for fold in result["folds"] for item in fold["seed_results"])

def test_oof_rejects_insufficient_class_support_bad_probabilities_and_split_overlap(tmp_path):
    tr,dev,test,ids,rows=_inputs(tmp_path)
    too_few=np.asarray([0,0,0,0,0,1,1,1,1,1,2,2,2,2,2])
    with pytest.raises(ProbabilityArtifactError,match="at least"):
        generate_oof_probability_artifacts(
            "logistic_regression","bad",tr[0][:15],too_few,dev[0],test[0],
            _probabilities(len(dev[1])),_probabilities(len(test[1])),
            {"train":ids["train"][:15],"dev":ids["dev"],"test":ids["test"]},
            {"train":rows["train"][:15],"dev":rows["dev"],"test":rows["test"]},
            ("a","b","c"),n_splits=6,output_dir=tmp_path,
        )
    bad=_probabilities(len(dev[1])); bad[0]=[.4,.4,.4]
    with pytest.raises(ProbabilityArtifactError,match="sum to one"):
        generate_oof_probability_artifacts(
            "logistic_regression","bad",tr[0],tr[1],dev[0],test[0],bad,
            _probabilities(len(test[1])),ids,rows,("a","b","c"),output_dir=tmp_path,
        )
    overlapped={k:list(v) for k,v in ids.items()}; overlapped["dev"][0]=overlapped["train"][0]
    with pytest.raises(ProbabilityArtifactError,match="overlap"):
        generate_oof_probability_artifacts(
            "logistic_regression","bad",tr[0],tr[1],dev[0],test[0],
            _probabilities(len(dev[1])),_probabilities(len(test[1])),
            overlapped,rows,("a","b","c"),output_dir=tmp_path,
        )

def test_probability_generator_does_not_accept_test_labels():
    parameters=inspect.signature(generate_oof_probability_artifacts).parameters
    assert "y_test" not in parameters
    assert "test_labels" not in parameters
