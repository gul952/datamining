from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from crisismmd.data import EXPECTED_LABEL_NAMES
from crisismmd.experiment import (
    ExperimentContractError,build_experiment_contract,compute_class_weights,
    transform_feature_splits,
)

def _labels(split,ids,indices):
    names=EXPECTED_LABEL_NAMES["informative"]
    return pd.DataFrame([{"pair_key":key,"source_split":split,
        "label_index":int(index),"label_name":names[int(index)]}
        for key,index in zip(ids,indices)])

def _inputs():
    ids={"train":[f"tr-{i}" for i in range(8)],
         "dev":[f"dv-{i}" for i in range(4)],
         "test":[f"te-{i}" for i in range(4)]}
    labels={"train":_labels("train",ids["train"],[0,0,0,0,0,1,1,1]),
            "dev":_labels("dev",ids["dev"],[0,0,1,1]),
            "test":_labels("test",ids["test"],[0,1,1,1])}
    return ids,labels

def test_balanced_weights_follow_train_counts_only():
    weights=compute_class_weights([0,0,0,0,0,1,1,1],["informative","not_informative"])
    assert weights=={"informative":0.8,"not_informative":4/3}

def test_contract_uses_feature_index_order_and_locks_probability_paths(tmp_path):
    ids,labels=_inputs()
    # Shuffle the train label CSV: returned target order must still follow feature IDs.
    labels["train"]=labels["train"].sample(frac=1,random_state=7).reset_index(drop=True)
    contract=build_experiment_contract("informative","text_mpnet","logistic_regression",
        labels,ids,output_dir=tmp_path)
    train=contract["splits"]["train"]
    assert train["row_indices"]==list(range(8))
    assert train["label_indices"]==[0,0,0,0,0,1,1,1]
    assert contract["class_order"]==list(EXPECTED_LABEL_NAMES["informative"])
    assert contract["train_class_weights"]=={"informative":0.8,"not_informative":4/3}
    assert contract["split_policy"]["tune_on"]=="dev"
    assert contract["split_policy"]["final_evaluation_on"]=="test"
    assert contract["split_policy"]["test_labels_used_for_model_selection"] is False
    assert contract["probability_paths"]["train_oof"]=="results/probabilities/informative__text_mpnet__logistic_regression_train_oof.npy"
    saved=tmp_path/contract["model_id"]/"experiment_contract.json"
    assert saved.is_file()
    assert json.loads(saved.read_text(encoding="utf-8"))["model_id"]==contract["model_id"]

def test_changes_to_dev_or_test_labels_do_not_change_train_weights():
    ids,labels=_inputs()
    first=build_experiment_contract("informative","text_mpnet","mlp",labels,ids)
    changed={key:value.copy() for key,value in labels.items()}
    changed["dev"]["label_index"]=1-changed["dev"]["label_index"]
    changed["dev"]["label_name"]=changed["dev"]["label_index"].map({0:"informative",1:"not_informative"})
    changed["test"]["label_index"]=1-changed["test"]["label_index"]
    changed["test"]["label_name"]=changed["test"]["label_index"].map({0:"informative",1:"not_informative"})
    second=build_experiment_contract("informative","text_mpnet","mlp",changed,ids)
    assert first["train_class_weights"]==second["train_class_weights"]
    assert first["train_class_counts"]==second["train_class_counts"]
    assert first["random_seeds"]["mlp"]==[42,43,44,45,46]

def test_task_union_feature_splits_may_share_pair_but_labels_stay_task_specific():
    ids,labels=_inputs()
    shared=ids["train"][0]
    # This pair is train in the other task but dev in informative. Its feature
    # vector exists in both union split stores, but the informative label belongs
    # only to dev and must never enter the informative training contract.
    ids["dev"][0]=shared
    labels["train"]=labels["train"].loc[labels["train"]["pair_key"]!=shared].reset_index(drop=True)
    labels["dev"].loc[0,"pair_key"]=shared
    contract=build_experiment_contract("informative","text_mpnet","mlp",labels,ids)
    train_keys=[ids["train"][i] for i in contract["splits"]["train"]["row_indices"]]
    dev_keys=[ids["dev"][i] for i in contract["splits"]["dev"]["row_indices"]]
    assert shared not in train_keys
    assert shared in dev_keys
    assert set(train_keys).isdisjoint(dev_keys)

def test_contract_rejects_task_label_pair_repeated_across_split_tables():
    ids,labels=_inputs()
    shared=ids["train"][0]
    ids["dev"][0]=shared
    duplicate=labels["train"].iloc[[0]].copy()
    duplicate.loc[:,"source_split"]="dev"
    labels["dev"]=pd.concat([labels["dev"],duplicate],ignore_index=True)
    with pytest.raises(ExperimentContractError,match="appears in both"):
        build_experiment_contract("informative","text_mpnet","mlp",labels,ids)


def test_contract_rejects_orphan_labels():
    ids,labels=_inputs()
    labels["test"].loc[0,"pair_key"]="missing-key"
    with pytest.raises(ExperimentContractError,match="absent from the feature index"):
        build_experiment_contract("informative","text_mpnet","mlp",labels,ids)

def test_contract_rejects_invalid_class_index_name_mapping():
    ids,labels=_inputs()
    labels["train"].loc[0,"label_index"]=1
    with pytest.raises(ExperimentContractError,match="index/name mismatch"):
        build_experiment_contract("informative","text_mpnet","mlp",labels,ids)

def test_contract_rejects_missing_training_class_for_fixed_output_order():
    ids,labels=_inputs()
    labels["train"]=labels["train"].loc[labels["train"]["label_index"]==0].copy()
    with pytest.raises(ExperimentContractError,match="missing required classes"):
        build_experiment_contract("informative","text_mpnet","mlp",labels,ids)

def test_standard_scaler_is_fitted_only_on_train_and_supports_sparse():
    train=np.array([[1.,0.],[3.,2.],[5.,4.]],dtype=np.float32)
    dev=np.array([[101.,100.]],dtype=np.float32)
    test=np.array([[201.,200.]],dtype=np.float32)
    before=dev.copy()
    transformed,scaler,meta=transform_feature_splits(
        {"train":sparse.csr_matrix(train),"dev":sparse.csr_matrix(dev),"test":sparse.csr_matrix(test)},
        scaling_policy="standard",
    )
    np.testing.assert_allclose(scaler.mean_,train.mean(axis=0))
    np.testing.assert_array_equal(dev,before)
    assert sparse.issparse(transformed["dev"])
    assert meta["fit_split"]=="train" and meta["source_matrices_modified"] is False

def test_no_scaling_keeps_values_and_sources_unchanged():
    matrices={"train":np.array([[1.,2.]]),"dev":np.array([[3.,4.]]),"test":np.array([[5.,6.]])}
    before={key:value.copy() for key,value in matrices.items()}
    transformed,scaler,meta=transform_feature_splits(matrices,scaling_policy="none")
    assert scaler is None and meta["policy"]=="none"
    for split in matrices: np.testing.assert_array_equal(transformed[split],before[split])
