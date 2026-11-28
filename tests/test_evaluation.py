from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from crisismmd.evaluation import EvaluationError,evaluate_classification,evaluate_probability_artifact,stratified_bootstrap_macro_f1

def test_metrics_match_hand_computed_three_class_example():
    y=np.array([0,0,1,1,2,2])
    pred=np.array([0,1,1,1,0,2])
    p=np.eye(3)[pred]*.9+.1/3
    result=evaluate_classification(y,p,("a","b","c"),n_bootstrap=100,seed=9)
    assert result["accuracy"]==pytest.approx(4/6)
    # Class F1: 1/2, 4/5, 2/3; macro average.
    assert result["macro_f1"]==pytest.approx((1/2+4/5+2/3)/3)
    assert result["weighted_f1"]==pytest.approx((2*(1/2)+2*(4/5)+2*(2/3))/6)
    assert result["confusion_matrix"]==[[1,1,0],[0,2,0],[1,0,1]]
    assert [x["support"] for x in result["per_class"]]==[2,2,2]

def test_absent_predicted_class_is_kept_with_zero_metrics():
    y=np.array([0,0,1,1])
    p=np.array([[.9,.1,0],[.8,.2,0],[.8,.2,0],[.7,.3,0]])
    result=evaluate_classification(y,p,("a","b","c"),n_bootstrap=50)
    assert len(result["per_class"])==3
    assert result["per_class"][2]["support"]==0
    assert result["per_class"][2]["f1"]==0
    assert len(result["confusion_matrix"])==3

def test_bootstrap_is_deterministic_and_class_stratified():
    y=np.array([0]*8+[1]*4+[2]*2)
    pred=np.array([0,0,0,1,0,1,0,0,1,1,1,0,2,1])
    a=stratified_bootstrap_macro_f1(y,pred,n_classes=3,n_resamples=200,seed=123)
    b=stratified_bootstrap_macro_f1(y,pred,n_classes=3,n_resamples=200,seed=123)
    assert a==b
    assert a["ci_low"]<=a["ci_high"]
    assert a["n_resamples"]==200

def test_evaluation_artifact_aligns_by_pair_key_and_persists_reports(tmp_path):
    labels=tmp_path/"labels.csv";preds=tmp_path/"preds.csv";probs=tmp_path/"p.npy"
    pd.DataFrame({"pair_key":["x","y","z","w"],"source_split":["test"]*4,
                  "label_index":[0,0,1,1]}).to_csv(labels,index=False)
    pd.DataFrame({"pair_key":["x","y","z","w"]}).to_csv(preds,index=False)
    np.save(probs,np.array([[.9,.1],[.8,.2],[.1,.9],[.2,.8]]))
    result=evaluate_probability_artifact(probs,labels,preds,("a","b"),split="test",
                                         model_id="task__feature__lr",output_dir=tmp_path,n_bootstrap=40)
    assert result["metrics"]["macro_f1"]==1
    for key in ("report_path","per_class_path","confusion_matrix_path","bootstrap_scores_path"):
        assert Path(result[key]).is_file()

def test_evaluation_rejects_pair_key_order_mismatch_and_bad_probability_rows(tmp_path):
    labels=tmp_path/"labels.csv";preds=tmp_path/"preds.csv";probs=tmp_path/"p.npy"
    pd.DataFrame({"pair_key":["x","y"],"source_split":["test"]*2,"label_index":[0,1]}).to_csv(labels,index=False)
    pd.DataFrame({"pair_key":["y","x"]}).to_csv(preds,index=False)
    np.save(probs,np.array([[.9,.1],[.1,.9]]))
    with pytest.raises(EvaluationError,match="order"):
        evaluate_probability_artifact(probs,labels,preds,("a","b"),split="test",model_id="m",output_dir=tmp_path)
    with pytest.raises(EvaluationError,match="sum to one"):
        evaluate_classification([0,1],[[.7,.7],[.2,.8]],("a","b"),n_bootstrap=10)

def test_bootstrap_handles_absent_true_classes_and_rejects_invalid_arguments():
    result=stratified_bootstrap_macro_f1([0,0],[0,0],n_classes=2,n_resamples=20)
    assert 0.0<=result["ci_low"]<=result["ci_high"]<=1.0
    with pytest.raises(EvaluationError,match="positive"):
        stratified_bootstrap_macro_f1([0,1],[0,1],n_classes=2,n_resamples=0)
