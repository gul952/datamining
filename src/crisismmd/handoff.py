"""Person 2 handoff contract verification and evidence manifest helpers (10A/10C)."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from crisismmd.common_rows import resolve_excluded_pairs
from crisismmd.ablation import AblationCoverageError,verify_ablation_coverage
from crisismmd.data import EXPECTED_LABEL_NAMES,OFFICIAL_SPLITS
from crisismmd.feature_store import load_feature_split

class HandoffContractError(ValueError):
    """Raised when Person 2 cannot safely consume the supplied artifacts."""

def verify_person2_contract(
    processed_dir:str|Path="data/processed",features_dir:str|Path="features",
    results_dir:str|Path="results",*,task:str,feature:str,classifier:str,
)->dict[str,Any]:
    if task not in EXPECTED_LABEL_NAMES: raise HandoffContractError(f"Unsupported task: {task}")
    try:
        coverage=verify_ablation_coverage(processed_dir,features_dir,results_dir,
            tasks=(task,),features=(feature,),classifiers=(classifier,))
    except (AblationCoverageError,ValueError,OSError) as exc:
        raise HandoffContractError(str(exc)) from exc
    processed,feature_root,result_root=Path(processed_dir),Path(features_dir),Path(results_dir)
    labels=pd.read_csv(processed/f"{task}_labels.csv",dtype={"pair_key":str,"source_split":str})
    classes=list(EXPECTED_LABEL_NAMES[task])
    excluded=resolve_excluded_pairs(feature_root) or set()  # D05
    splits={}
    for split in OFFICIAL_SPLITS:
        matrix,ids,manifest=load_feature_split(feature_root/feature/split)
        selected=labels.loc[labels.source_split==split]
        selected_ids=[key for key in ids if key in set(selected.pair_key) and key not in excluded]
        suffix="train_oof" if split=="train" else split
        prediction_path=result_root/"predictions"/f"{task}__{feature}__{classifier}_{suffix}.csv"
        prediction=pd.read_csv(prediction_path,dtype={"pair_key":str})
        probability_path=result_root/"probabilities"/f"{task}__{feature}__{classifier}_{suffix}.npy"
        probabilities=np.load(probability_path,allow_pickle=False)
        if prediction.pair_key.tolist()!=selected_ids:
            raise HandoffContractError(f"{split}: prediction pair keys do not match labelled feature-store order.")
        if probabilities.shape!=(len(selected_ids),len(classes)):
            raise HandoffContractError(f"{split}: probability shape does not match labels/classes.")
        splits[split]={
            "feature_matrix_shape":list(matrix.shape),
            "feature_row_index_sha256":manifest["row_index_sha256"],
            "feature_matrix_sha256":manifest["matrix_sha256"],
            "labelled_rows":len(selected_ids),
            "labelled_pair_key_sha256":hashlib.sha256(("\n".join(selected_ids)+"\n").encode()).hexdigest(),
            "probability_shape":list(probabilities.shape),
            "probability_dtype":str(probabilities.dtype),
            "probability_path":str(probability_path),
            "prediction_path":str(prediction_path),
        }
    return {"status":"verified","task":task,"feature":feature,"classifier":classifier,
        "model_id":f"{task}__{feature}__{classifier}","class_order":classes,
        "probability_column_order":classes,"feature_dimension":splits["train"]["feature_matrix_shape"][1],
        "splits":splits,"coverage_status":coverage["status"],
        "test_labels_used_for_model_selection":False}

def build_handoff_manifest(repo_root:str|Path=".")->dict[str,Any]:
    root=Path(repo_root).resolve()
    tracked=[]
    import subprocess
    result=subprocess.run(["git","ls-files","-z"],cwd=root,capture_output=True,check=False)
    if result.returncode!=0: raise HandoffContractError("git ls-files failed; run from a Git checkout.")
    paths=[Path(x.decode("utf-8")) for x in result.stdout.split(b"\0") if x]
    for relative in paths:
        if relative.as_posix()=="handoff_manifest.json":
            continue  # avoid a self-referential content hash
        path=root/relative
        if not path.is_file(): continue
        digest=hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda:handle.read(1024*1024),b""): digest.update(block)
        tracked.append({"path":relative.as_posix(),"size_bytes":path.stat().st_size,
                        "sha256":digest.hexdigest()})
    feature_dims={"text_mpnet":768,"image_clip":512,"image_resnet50":2048,"text_tfidf":None}
    stores=[]
    for feature,expected_dim in feature_dims.items():
        for split in OFFICIAL_SPLITS:
            manifest_path=root/"features"/feature/split/"manifest.json"
            if not manifest_path.is_file():
                stores.append({"feature":feature,"split":split,"status":"not_present_real_colab_output_pending",
                               "expected_dimension":expected_dim})
                continue
            manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
            shape=manifest.get("shape",[])
            stores.append({"feature":feature,"split":split,"status":manifest.get("status","manifest_present"),
                "shape":shape,"observed_dimension":shape[1] if len(shape)==2 else None,
                "expected_dimension":expected_dim,"row_count":manifest.get("row_count"),
                "row_index_sha256":manifest.get("row_index_sha256"),
                "matrix_sha256":manifest.get("matrix_sha256")})
    return {"schema_version":1,"branch":"main",
        "purpose":"Person 2 handoff inventory; regenerate after real Colab features/results are committed.",
        "tracked_file_count":len(tracked),"tracked_files":tracked,
        "self_entry_excluded":True,
        "feature_stores":stores,
        "expected_class_orders":{k:list(v) for k,v in EXPECTED_LABEL_NAMES.items()},
        "official_splits":list(OFFICIAL_SPLITS),
        "real_data_status":"pending_user_colab_run",
        "note":"Missing feature stores are intentionally marked pending; expected dimensions are not observed dimensions."}
