from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from crisismmd.ablation import AblationCoverageError,verify_ablation_coverage
from crisismmd.feature_store import write_feature_split

def _fixture(tmp_path):
    processed=tmp_path/"processed";features=tmp_path/"features";results=tmp_path/"results"
    processed.mkdir();(results/"probabilities").mkdir(parents=True);(results/"predictions").mkdir()
    (results/"models").mkdir();(results/"tables").mkdir()
    labels=pd.DataFrame({"pair_key":["tr0","tr1","dv0","dv1","te0","te1"],
        "source_split":["train","train","dev","dev","test","test"],
        "label_index":[0,1,0,1,0,1],"label_name":["informative","not_informative"]*3})
    labels.to_csv(processed/"informative_labels.csv",index=False)
    (processed/"humanitarian_labels.csv").write_text("pair_key,source_split,label_index,label_name\n")
    for split,ids in (("train",["tr0","tr1"]),("dev",["dv0","dv1"]),("test",["te0","te1"])):
        write_feature_split(features/"text_mpnet"/split,np.eye(2,dtype=np.float32),ids,
            feature_name="text_mpnet",split=split,extractor_metadata={"model_name":"fixture"})
    models={}
    for classifier in ("logistic_regression","mlp"):
        model_id=f"informative__text_mpnet__{classifier}"
        models[model_id]=["informative","not_informative"]
        (results/"models"/f"{model_id}.metadata.json").write_text(json.dumps({
            "class_order":models[model_id],"selection_split":"dev",
            "test_labels_used_for_fit_or_selection":False}))
        for split in ("train","dev","test"):
            suffix="train_oof" if split=="train" else split
            ids={"train":["tr0","tr1"],"dev":["dv0","dv1"],"test":["te0","te1"]}[split]
            pd.DataFrame({"pair_key":ids}).to_csv(results/"predictions"/f"{model_id}_{suffix}.csv",index=False)
            np.save(results/"probabilities"/f"{model_id}_{suffix}.npy",np.array([[.9,.1],[.1,.9]]))
    (results/"probabilities"/"classes.json").write_text(json.dumps({"models":models}))
    return processed,features,results

def test_informative_task_and_extractor_ablation_outputs_verify_shared_index_and_class_order(tmp_path):
    processed,features,results=_fixture(tmp_path)
    report=verify_ablation_coverage(processed,features,results,tasks=("informative",),
        features=("text_mpnet",),classifiers=("logistic_regression","mlp"))
    assert report["status"]=="complete" and report["verified_experiments"]==2

def test_coverage_fails_on_class_order_or_pair_key_alignment_mismatch(tmp_path):
    processed,features,results=_fixture(tmp_path)
    model_id="informative__text_mpnet__mlp"
    (results/"probabilities"/"classes.json").write_text(json.dumps({"models":{
        "informative__text_mpnet__logistic_regression":["informative","not_informative"],
        model_id:["not_informative","informative"]}}))
    with pytest.raises(AblationCoverageError,match="failed"):
        verify_ablation_coverage(processed,features,results,tasks=("informative",),
            features=("text_mpnet",),classifiers=("mlp",))
