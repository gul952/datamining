from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from crisismmd.sensitivity import OverlapSensitivityError,run_overlap_sensitivity,_overlap_test_keys

def test_overlap_key_extraction_requires_train_and_test_in_same_audit_group():
    issues=pd.DataFrame([
        {"issue_type":"split_leakage","splits":"train;test","pair_keys":"tr1;te1"},
        {"issue_type":"split_leakage","splits":"dev;test","pair_keys":"dv1;te2"},
        {"issue_type":"perceptual_image_split_leakage","splits":"train;test","pair_keys":"tr2;te3"},
        {"issue_type":"very_short_text","splits":"test","pair_keys":"te4"},
    ])
    assert _overlap_test_keys(issues)=={"tr1","te1","tr2","te3"}

def test_overlap_key_extraction_does_not_confuse_different_task_splits():
    issues=pd.DataFrame([
        {"issue_type":"split_leakage","splits":"humanitarian:train;humanitarian:test;informative:dev","pair_keys":"tr1;te1;dv1"},
        {"issue_type":"split_leakage","splits":"humanitarian:train;informative:test","pair_keys":"same-pair"},
        {"issue_type":"perceptual_image_split_leakage","splits":"informative:train;informative:test","pair_keys":"tr2;te2"},
        {"issue_type":"split_leakage","splits":"humanitarian:dev;informative:test","pair_keys":"dv3;te3"},
    ])
    assert _overlap_test_keys(issues)=={"tr1","te1","dv1","tr2","te2"}


def test_sensitivity_reports_full_and_filtered_test_populations(tmp_path):
    labels=tmp_path/"labels.csv";preds=tmp_path/"preds.csv";probs=tmp_path/"probs.npy";issues=tmp_path/"issues.csv"
    pd.DataFrame({"pair_key":["a","b","c","d","e","f"],"source_split":["test"]*6,
                  "label_index":[0,0,0,1,1,1]}).to_csv(labels,index=False)
    pd.DataFrame({"pair_key":["a","b","c","d","e","f"]}).to_csv(preds,index=False)
    np.save(probs,np.array([[.9,.1],[.8,.2],[.4,.6],[.1,.9],[.3,.7],[.7,.3]]))
    pd.DataFrame([
        {"issue_type":"split_leakage","splits":"train;test","pair_keys":"train-a;a"},
        {"issue_type":"perceptual_image_split_leakage","splits":"test;train","pair_keys":"e;train-e"},
    ]).to_csv(issues,index=False)
    result=run_overlap_sensitivity(probs,labels,preds,issues,("a","b"),task="informative",
        model_id="informative__text_mpnet__logistic_regression",output_dir=tmp_path,n_bootstrap=30)
    assert result["summary"]["original_test_rows"]==6
    assert result["summary"]["overlap_test_rows_excluded"]==2
    assert result["summary"]["filtered_test_rows"]==4
    assert result["summary"]["per_class_counts"][0]["test_rows_excluded"]==1
    assert Path(result["summary_path"]).is_file()

def test_sensitivity_refuses_key_mismatch_and_empty_filtered_population(tmp_path):
    labels=tmp_path/"labels.csv";preds=tmp_path/"preds.csv";probs=tmp_path/"probs.npy";issues=tmp_path/"issues.csv"
    pd.DataFrame({"pair_key":["a","b"],"source_split":["test"]*2,"label_index":[0,1]}).to_csv(labels,index=False)
    pd.DataFrame({"pair_key":["b","a"]}).to_csv(preds,index=False)
    np.save(probs,np.array([[.9,.1],[.1,.9]]))
    pd.DataFrame(columns=["issue_type","splits","pair_keys"]).to_csv(issues,index=False)
    with pytest.raises(OverlapSensitivityError,match="order"):
        run_overlap_sensitivity(probs,labels,preds,issues,("a","b"),task="x",model_id="m",output_dir=tmp_path)
    pd.DataFrame([{"issue_type":"split_leakage","splits":"train;test","pair_keys":"a;b"}]).to_csv(issues,index=False)
    pd.DataFrame({"pair_key":["a","b"]}).to_csv(preds,index=False)
    with pytest.raises(OverlapSensitivityError,match="No test rows remain"):
        run_overlap_sensitivity(probs,labels,preds,issues,("a","b"),task="x",model_id="m",output_dir=tmp_path)
