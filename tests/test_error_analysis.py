from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from crisismmd.error_analysis import ErrorAnalysisError,analyze_event_errors,analyze_error_artifacts

def test_per_event_metrics_cover_small_groups_and_absent_classes():
    keys=["a","b","c","d","e"]
    events=["flood","flood","quake","quake","storm"]
    y=np.array([0,1,1,1,0])
    pred=np.array([0,0,1,1,0])
    result=analyze_event_errors(keys,events,y,np.eye(3)[pred],("a","b","c"))
    assert result["n_events"]==3 and result["n_samples"]==5
    assert [x["event_name"] for x in result["per_event"]]==["flood","quake","storm"]
    assert next(x for x in result["per_event"] if x["event_name"]=="storm")["n_samples"]==1
    assert next(x for x in result["per_event"] if x["event_name"]=="storm")["macro_f1"]==pytest.approx(1/3)
    assert result["n_errors"]==1
    assert result["top_confusions"][0]["true_label"]=="b"

def test_misclassified_report_contains_only_safe_ids_and_model_outputs():
    result=analyze_event_errors(["pair-1","pair-2"],["event","event"],[0,1],
        [[.1,.9],[.8,.2]],("class-a","class-b"))
    assert result["misclassified"]==[
        {"pair_key":"pair-1","event_name":"event","true_index":0,"true_label":"class-a",
         "predicted_index":1,"predicted_label":"class-b","confidence":.9},
        {"pair_key":"pair-2","event_name":"event","true_index":1,"true_label":"class-b",
         "predicted_index":0,"predicted_label":"class-a","confidence":.8},
    ]

def test_artifact_error_analysis_joins_event_by_pair_key_and_writes_reports(tmp_path):
    labels=tmp_path/"labels.csv";master=tmp_path/"master.csv"
    preds=tmp_path/"pred.csv";probs=tmp_path/"probs.npy"
    pd.DataFrame({"pair_key":["x","y"],"source_split":["test"]*2,"label_index":[0,1]}).to_csv(labels,index=False)
    pd.DataFrame({"pair_key":["y","x"],"event_name":["quake","flood"]}).to_csv(master,index=False)
    pd.DataFrame({"pair_key":["x","y"]}).to_csv(preds,index=False)
    np.save(probs,np.array([[.8,.2],[.1,.9]]))
    result=analyze_error_artifacts(probs,labels,master,preds,("a","b"),split="test",
                                   model_id="m",output_dir=tmp_path)
    assert result["results"]["per_event"][0]["event_name"]=="flood"
    for key in ("per_event_path","top_confusions_path","misclassified_path","summary_path"):
        assert Path(result[key]).is_file()
    report=pd.read_csv(result["misclassified_path"])
    assert "tweet_text" not in report.columns and "image_path" not in report.columns

def test_error_analysis_rejects_key_order_mismatch_invalid_probabilities_and_duplicates():
    with pytest.raises(ErrorAnalysisError,match="unique"):
        analyze_event_errors(["x","x"],["a","a"],[0,1],[[1,0],[0,1]],("a","b"))
    with pytest.raises(ErrorAnalysisError,match="sum to one"):
        analyze_event_errors(["x"],["a"],[0],[[.7,.7]],("a","b"))
