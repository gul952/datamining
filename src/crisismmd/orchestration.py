"""Deterministic suite orchestration for the 16 unimodal baseline combinations (6E)."""
from __future__ import annotations
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any,Callable,Mapping,Sequence

from crisismmd.data import OFFICIAL_SPLITS
from crisismmd.experiment import SUPPORTED_CLASSIFIERS,SUPPORTED_FEATURES
from crisismmd.validation import FeatureValidationError,validate_feature_alignment

DEFAULT_TASKS=("humanitarian","informative")
SUMMARY_COLUMNS=(
    "model_id","task","feature","classifier","status","selected_C",
    "selected_hidden_units","selected_learning_rate","mean_dev_macro_f1",
    "std_dev_macro_f1","train_oof_rows","dev_rows","test_rows",
    "metadata_path","probability_paths_json","prediction_paths_json",
    "elapsed_seconds","error",
)

class BaselineSuiteError(ValueError):
    """Raised when suite setup or preflight cannot be completed."""

def _sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""): digest.update(block)
    return digest.hexdigest()

def _atomic_json(path:Path,payload:dict[str,Any])->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(payload,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(temporary,path)

def _atomic_csv(path:Path,rows:list[dict[str,Any]])->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    with temporary.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary,path)

def _collect_input_hashes(
    processed_root:Path,features_root:Path,tasks:Sequence[str],features:Sequence[str],
)->dict[str,str]:
    paths=[processed_root/"master_pairs.csv"]
    paths.extend(processed_root/f"{task}_labels.csv" for task in tasks)
    for feature in features:
        paths.extend(features_root/feature/split/"manifest.json" for split in OFFICIAL_SPLITS)
    missing=[str(path) for path in paths if not path.is_file()]
    if missing: raise BaselineSuiteError(f"Required data/feature manifest files are missing: {missing[:10]}")
    return {str(path):_sha256(path) for path in paths}

def _default_runner(command:list[str],**kwargs):
    return subprocess.run(command,**kwargs)

def run_baseline_suite(
    processed_dir:str|Path="data/processed",
    features_dir:str|Path="features",
    *,
    output_dir:str|Path="results",
    tasks:Sequence[str]=DEFAULT_TASKS,
    features:Sequence[str]=SUPPORTED_FEATURES,
    classifiers:Sequence[str]=SUPPORTED_CLASSIFIERS,
    folds:int=5,
    seed:int=42,
    scaling_policy:str="none",
    continue_on_error:bool=True,
    command_runner:Callable[...,Any]|None=None,
)->dict[str,Any]:
    """Run selected task/feature/classifier experiments sequentially with strict preflight."""
    tasks=tuple(tasks); features=tuple(features); classifiers=tuple(classifiers)
    if not tasks or len(set(tasks))!=len(tasks) or set(tasks)-set(DEFAULT_TASKS):
        raise BaselineSuiteError(f"tasks must be a unique non-empty subset of {DEFAULT_TASKS}.")
    if not features or len(set(features))!=len(features) or set(features)-set(SUPPORTED_FEATURES):
        raise BaselineSuiteError(f"features must be a unique non-empty subset of {SUPPORTED_FEATURES}.")
    if not classifiers or len(set(classifiers))!=len(classifiers) or set(classifiers)-set(SUPPORTED_CLASSIFIERS):
        raise BaselineSuiteError(f"classifiers must be a unique non-empty subset of {SUPPORTED_CLASSIFIERS}.")
    if isinstance(folds,bool) or not isinstance(folds,int) or folds<2:
        raise BaselineSuiteError("folds must be an integer of at least two.")
    if isinstance(seed,bool) or not isinstance(seed,int): raise BaselineSuiteError("seed must be an integer.")
    if scaling_policy not in ("none","standard"): raise BaselineSuiteError("scaling_policy must be 'none' or 'standard'.")
    processed_root,features_root,output_root=Path(processed_dir),Path(features_dir),Path(output_dir)
    try:
        preflight=validate_feature_alignment(
            processed_root,features_root,expected_features=features,
            expected_splits=OFFICIAL_SPLITS,output_dir=output_root/"preflight_validation",
            fail_on_error=True,
        )
    except (FeatureValidationError,ValueError,FileNotFoundError) as exc:
        raise BaselineSuiteError(f"5A feature preflight failed; no experiments were started: {exc}") from exc
    if preflight.get("status")!="complete" or int(preflight.get("issue_count",-1))!=0 or int(preflight.get("rows_filtered",-1))!=0:
        raise BaselineSuiteError("5A feature preflight must complete with zero issues and zero filtered rows.")
    input_hashes=_collect_input_hashes(processed_root,features_root,tasks,features)
    script=Path(__file__).resolve().parents[2]/"scripts"/"run_oof_probabilities.py"
    if not script.is_file(): raise BaselineSuiteError(f"Probability workflow CLI is missing: {script}")
    execute=command_runner or _default_runner
    results=[]
    total=len(tasks)*len(features)*len(classifiers)
    ordinal=0
    for task in tasks:
        for feature in features:
            for classifier in classifiers:
                ordinal+=1
                model_id=f"{task}__{feature}__{classifier}"
                command=[
                    sys.executable,str(script),
                    "--processed-dir",str(processed_root),
                    "--features-dir",str(features_root),
                    "--task",task,"--feature",feature,"--classifier",classifier,
                    "--scaling",scaling_policy,"--folds",str(folds),
                    "--seed",str(seed),"--output-dir",str(output_root),
                ]
                record={
                    "model_id":model_id,"task":task,"feature":feature,"classifier":classifier,
                    "status":"running","selected_C":None,"selected_hidden_units":None,
                    "selected_learning_rate":None,"mean_dev_macro_f1":None,"std_dev_macro_f1":None,
                    "train_oof_rows":None,"dev_rows":None,"test_rows":None,
                    "metadata_path":None,"probability_paths_json":None,"prediction_paths_json":None,
                    "elapsed_seconds":None,"error":None,
                }
                import time
                started=time.perf_counter()
                try:
                    completed=execute(command,capture_output=True,text=True,check=False)
                    record["elapsed_seconds"]=float(time.perf_counter()-started)
                    if int(completed.returncode)!=0:
                        record["status"]="failed"
                        stderr=str(getattr(completed,"stderr","") or "")
                        stdout=str(getattr(completed,"stdout","") or "")
                        record["error"]=(stderr or stdout or f"process returned {completed.returncode}")[-3000:]
                    else:
                        try: output=json.loads(str(completed.stdout))
                        except json.JSONDecodeError as exc:
                            raise BaselineSuiteError(f"{model_id} returned success but invalid JSON summary: {exc}") from exc
                        record["status"]="complete"
                        record["selected_C"]=output.get("selected_C")
                        record["selected_hidden_units"]=output.get("selected_hidden_units")
                        record["selected_learning_rate"]=output.get("selected_learning_rate")
                        record["mean_dev_macro_f1"]=output.get("mean_dev_macro_f1",output.get("selected_dev_macro_f1"))
                        record["std_dev_macro_f1"]=output.get("std_dev_macro_f1")
                        record["train_oof_rows"]=output.get("train_oof_rows")
                        record["dev_rows"]=output.get("dev_rows")
                        record["test_rows"]=output.get("test_rows")
                        record["metadata_path"]=output.get("metadata_path")
                        record["probability_paths_json"]=json.dumps(output.get("probability_paths",{}),sort_keys=True)
                        record["prediction_paths_json"]=json.dumps(output.get("prediction_paths",{}),sort_keys=True)
                except Exception as exc:
                    record["elapsed_seconds"]=float(time.perf_counter()-started)
                    record["status"]="failed"
                    record["error"]=str(exc)[:3000]
                results.append(record)
                _atomic_csv(output_root/"tables"/"baseline_suite_summary.csv",results)
                if record["status"]=="failed" and not continue_on_error:
                    break
            if results and results[-1]["status"]=="failed" and not continue_on_error: break
        if results and results[-1]["status"]=="failed" and not continue_on_error: break
    complete=sum(row["status"]=="complete" for row in results)
    failed=sum(row["status"]=="failed" for row in results)
    suite_status="complete" if failed==0 and complete==total else "completed_with_errors"
    manifest={
        "schema_version":1,"status":suite_status,
        "requested_experiments":int(total),"attempted_experiments":len(results),
        "completed_experiments":int(complete),"failed_experiments":int(failed),
        "tasks":list(tasks),"features":list(features),"classifiers":list(classifiers),
        "official_splits":list(OFFICIAL_SPLITS),"oof_folds":int(folds),
        "seed":int(seed),"scaling_policy":scaling_policy,
        "continue_on_error":bool(continue_on_error),
        "preflight":{"status":preflight.get("status"),"issue_count":preflight.get("issue_count"),
                     "rows_filtered":preflight.get("rows_filtered"),
                     "report_path":str(output_root/"preflight_validation")},
        "input_sha256":input_hashes,
        "summary_csv":str(output_root/"tables"/"baseline_suite_summary.csv"),
        "experiment_results":results,
        "test_labels_used_for_model_selection":False,
    }
    _atomic_json(output_root/"baseline_suite_manifest.json",manifest)
    return manifest
