from __future__ import annotations
import json,sys,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from crisismmd.handoff import HandoffContractError,build_handoff_manifest,verify_person2_contract
from crisismmd.feature_store import write_feature_split

def _fixture(tmp_path):
    processed=tmp_path/"processed";features=tmp_path/"features";results=tmp_path/"results"
    processed.mkdir();(results/"probabilities").mkdir(parents=True);(results/"predictions").mkdir()
    (results/"models").mkdir();(results/"tables").mkdir()
    labels=pd.DataFrame({"pair_key":["tr0","tr1","dv0","dv1","te0","te1"],
        "source_split":["train","train","dev","dev","test","test"],
        "label_index":[0,1,0,1,0,1],"label_name":["informative","not_informative"]*3})
    labels.to_csv(processed/"informative_labels.csv",index=False)
    for split,ids in (("train",["tr0","tr1"]),("dev",["dv0","dv1"]),("test",["te0","te1"])):
        write_feature_split(features/"text_mpnet"/split,np.eye(2,dtype=np.float32),ids,
            feature_name="text_mpnet",split=split,extractor_metadata={"model_name":"fixture"})
        suffix="train_oof" if split=="train" else split
        pd.DataFrame({"pair_key":ids}).to_csv(results/"predictions"/f"informative__text_mpnet__logistic_regression_{suffix}.csv",index=False)
        np.save(results/"probabilities"/f"informative__text_mpnet__logistic_regression_{suffix}.npy",
                np.array([[.9,.1],[.1,.9]]))
    model_id="informative__text_mpnet__logistic_regression"
    (results/"probabilities"/"classes.json").write_text(json.dumps({"models":{model_id:["informative","not_informative"]}}))
    (results/"models"/f"{model_id}.metadata.json").write_text(json.dumps({
        "class_order":["informative","not_informative"],"selection_split":"dev",
        "test_labels_used_for_fit_or_selection":False}))
    return processed,features,results

def test_person2_contract_reports_shapes_hashes_and_locked_class_order(tmp_path):
    processed,features,results=_fixture(tmp_path)
    report=verify_person2_contract(processed,features,results,task="informative",
        feature="text_mpnet",classifier="logistic_regression")
    assert report["status"]=="verified"
    assert report["class_order"]==["informative","not_informative"]
    assert report["splits"]["train"]["probability_shape"]==[2,2]
    assert len(report["splits"]["test"]["feature_matrix_sha256"])==64

def test_person2_contract_refuses_missing_or_misaligned_artifacts(tmp_path):
    processed,features,results=_fixture(tmp_path)
    pred=results/"predictions"/"informative__text_mpnet__logistic_regression_test.csv"
    pd.DataFrame({"pair_key":["te1","te0"]}).to_csv(pred,index=False)
    with pytest.raises(HandoffContractError):
        verify_person2_contract(processed,features,results,task="informative",
            feature="text_mpnet",classifier="logistic_regression")


def test_handoff_manifest_hashes_tracked_files_and_marks_missing_features_pending(tmp_path):
    (tmp_path/"README.md").write_text("handoff fixture",encoding="utf-8")
    subprocess.run(["git","init"],cwd=tmp_path,check=True,capture_output=True)
    subprocess.run(["git","config","user.name","Test"],cwd=tmp_path,check=True)
    subprocess.run(["git","config","user.email","test@example.com"],cwd=tmp_path,check=True)
    subprocess.run(["git","add","README.md"],cwd=tmp_path,check=True)
    subprocess.run(["git","commit","-m","fixture"],cwd=tmp_path,check=True,capture_output=True)
    manifest=build_handoff_manifest(tmp_path)
    assert manifest["tracked_file_count"]==1
    assert manifest["self_entry_excluded"] is True
    assert manifest["tracked_files"][0]["path"]=="README.md"
    assert len(manifest["tracked_files"][0]["sha256"])==64
    assert len(manifest["feature_stores"])==12
    assert all(item["status"]=="not_present_real_colab_output_pending"
               for item in manifest["feature_stores"])
