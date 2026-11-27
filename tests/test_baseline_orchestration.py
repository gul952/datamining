from __future__ import annotations
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import crisismmd.orchestration as orchestration
from crisismmd.orchestration import BaselineSuiteError,run_baseline_suite

def _roots(tmp_path,features=("text_mpnet","text_tfidf","image_clip","image_resnet50"),tasks=("humanitarian","informative")):
    processed=tmp_path/"processed"; root=tmp_path/"features"
    processed.mkdir()
    (processed/"master_pairs.csv").write_text("pair_key,source_split\np,train\n",encoding="utf-8")
    for task in tasks:
        (processed/f"{task}_labels.csv").write_text("pair_key,source_split,label_index,label_name\np,train,0,stub\n",encoding="utf-8")
    for feature in features:
        for split in ("train","dev","test"):
            folder=root/feature/split;folder.mkdir(parents=True)
            (folder/"manifest.json").write_text(json.dumps({"feature":feature,"split":split}),encoding="utf-8")
    return processed,root

def _fake_preflight(*args,**kwargs):
    return {"status":"complete","issue_count":0,"rows_filtered":0}

def test_suite_runs_all_sixteen_combinations_in_deterministic_order(tmp_path,monkeypatch):
    processed,features=_roots(tmp_path)
    monkeypatch.setattr(orchestration,"validate_feature_alignment",_fake_preflight)
    calls=[]
    def runner(command,**kwargs):
        task=command[command.index("--task")+1]
        feature=command[command.index("--feature")+1]
        classifier=command[command.index("--classifier")+1]
        calls.append((task,feature,classifier))
        payload={"model_id":f"{task}__{feature}__{classifier}",
                 "train_oof_rows":10,"dev_rows":3,"test_rows":4,
                 "metadata_path":"results/probabilities/meta.json",
                 "probability_paths":{"train_oof":"a.npy","dev":"b.npy","test":"c.npy"},
                 "prediction_paths":{"train_oof":"a.csv","dev":"b.csv","test":"c.csv"}}
        return SimpleNamespace(returncode=0,stdout=json.dumps(payload),stderr="")
    manifest=run_baseline_suite(processed,features,output_dir=tmp_path/"results",command_runner=runner)
    assert manifest["status"]=="complete"
    assert manifest["requested_experiments"]==16
    assert manifest["completed_experiments"]==16
    assert len(calls)==16
    assert calls[0]==("humanitarian","text_mpnet","logistic_regression")
    assert calls[-1]==("informative","image_resnet50","mlp")
    summary=tmp_path/"results"/"tables"/"baseline_suite_summary.csv"
    assert summary.is_file()
    assert len(summary.read_text(encoding="utf-8").splitlines())==17
    saved=json.loads((tmp_path/"results"/"baseline_suite_manifest.json").read_text(encoding="utf-8"))
    assert saved["test_labels_used_for_model_selection"] is False

def test_suite_records_failures_and_continues_by_default(tmp_path,monkeypatch):
    processed,features=_roots(tmp_path)
    monkeypatch.setattr(orchestration,"validate_feature_alignment",_fake_preflight)
    calls=[]
    def runner(command,**kwargs):
        task=command[command.index("--task")+1]
        feature=command[command.index("--feature")+1]
        classifier=command[command.index("--classifier")+1]
        calls.append((task,feature,classifier))
        if len(calls)==2:
            return SimpleNamespace(returncode=1,stdout="",stderr="deliberate test failure")
        payload={"model_id":"ok","train_oof_rows":1,"dev_rows":1,"test_rows":1}
        return SimpleNamespace(returncode=0,stdout=json.dumps(payload),stderr="")
    manifest=run_baseline_suite(processed,features,output_dir=tmp_path/"results",
                                tasks=("humanitarian",),features=("text_mpnet",),
                                classifiers=("logistic_regression","mlp"),command_runner=runner)
    assert manifest["status"]=="completed_with_errors"
    assert manifest["attempted_experiments"]==2
    assert manifest["failed_experiments"]==1
    assert manifest["experiment_results"][1]["error"]=="deliberate test failure"

def test_suite_stops_when_continue_on_error_is_false(tmp_path,monkeypatch):
    processed,features=_roots(tmp_path)
    monkeypatch.setattr(orchestration,"validate_feature_alignment",_fake_preflight)
    calls=[]
    def runner(command,**kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1,stdout="",stderr="failure")
    manifest=run_baseline_suite(processed,features,output_dir=tmp_path/"results",
        tasks=("humanitarian",),features=("text_mpnet","text_tfidf"),
        classifiers=("logistic_regression","mlp"),continue_on_error=False,command_runner=runner)
    assert len(calls)==1 and manifest["attempted_experiments"]==1

def test_suite_does_not_start_models_when_preflight_fails(tmp_path,monkeypatch):
    processed,features=_roots(tmp_path)
    monkeypatch.setattr(orchestration,"validate_feature_alignment",
        lambda *args,**kwargs: {"status":"failed","issue_count":1,"rows_filtered":0})
    def runner(*args,**kwargs):
        raise AssertionError("baseline command must not run after failed preflight")
    with pytest.raises(BaselineSuiteError,match="preflight"):
        run_baseline_suite(processed,features,output_dir=tmp_path/"results",command_runner=runner)
