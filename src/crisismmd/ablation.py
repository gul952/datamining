"""Verify complete informative/humanitarian unimodal ablation outputs (8A)."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from typing import Any,Sequence
import numpy as np
import pandas as pd
from crisismmd.common_rows import resolve_excluded_pairs
from crisismmd.data import EXPECTED_LABEL_NAMES,OFFICIAL_SPLITS
from crisismmd.experiment import SUPPORTED_CLASSIFIERS,SUPPORTED_FEATURES
from crisismmd.feature_store import load_feature_split

class AblationCoverageError(ValueError):
    """Raised when task/feature/classifier outputs do not satisfy the shared contract."""

def verify_ablation_coverage(
    processed_dir:str|Path="data/processed",features_dir:str|Path="features",
    results_dir:str|Path="results",*,tasks:Sequence[str]=("humanitarian","informative"),
    features:Sequence[str]=SUPPORTED_FEATURES,classifiers:Sequence[str]=SUPPORTED_CLASSIFIERS,
)->dict[str,Any]:
    processed,feature_root,result_root=Path(processed_dir),Path(features_dir),Path(results_dir)
    excluded=resolve_excluded_pairs(feature_root) or set()  # D05
    tasks=tuple(tasks);features=tuple(features);classifiers=tuple(classifiers)
    if not tasks or set(tasks)-set(EXPECTED_LABEL_NAMES): raise AblationCoverageError("Unsupported or empty task selection.")
    if not features or set(features)-set(SUPPORTED_FEATURES): raise AblationCoverageError("Unsupported or empty feature selection.")
    if not classifiers or set(classifiers)-set(SUPPORTED_CLASSIFIERS): raise AblationCoverageError("Unsupported or empty classifier selection.")
    class_map_path=result_root/"probabilities"/"classes.json"
    if not class_map_path.is_file(): raise AblationCoverageError(f"Missing class map: {class_map_path}")
    class_map=json.loads(class_map_path.read_text(encoding="utf-8")).get("models",{})
    checks=[];errors=[]
    for task in tasks:
        labels_path=processed/f"{task}_labels.csv"
        if not labels_path.is_file(): raise AblationCoverageError(f"Missing task labels: {labels_path}")
        labels=pd.read_csv(labels_path,dtype={"pair_key":str,"source_split":str,"label_name":str})
        for feature in features:
            ordered_ids={}
            dimensions=set()
            for split in OFFICIAL_SPLITS:
                matrix,ids,manifest=load_feature_split(feature_root/feature/split)
                ordered_ids[split]=ids;dimensions.add(int(matrix.shape[1]))
                if len(ids)!=matrix.shape[0]: errors.append(f"{feature}/{split}: row count/index mismatch")
            if len(dimensions)!=1: errors.append(f"{feature}: feature dimension differs across splits")
            expected_classes=list(EXPECTED_LABEL_NAMES[task])
            for classifier in classifiers:
                model_id=f"{task}__{feature}__{classifier}"
                try:
                    if class_map.get(model_id)!=expected_classes:
                        raise AblationCoverageError("class map differs from the official task class order")
                    metadata_path=result_root/"models"/f"{model_id}.metadata.json"
                    metadata=json.loads(metadata_path.read_text(encoding="utf-8"))
                    if metadata.get("class_order")!=expected_classes:
                        raise AblationCoverageError("model metadata class order mismatch")
                    if metadata.get("selection_split")!="dev" or metadata.get("test_labels_used_for_fit_or_selection") is not False:
                        raise AblationCoverageError("model metadata violates dev-only selection/test isolation")
                    for split in OFFICIAL_SPLITS:
                        split_labels=labels.loc[labels.source_split==split]
                        expected=[key for key in ordered_ids[split] if key in set(split_labels.pair_key) and key not in excluded]
                        prob_path=result_root/"probabilities"/f"{model_id}_{'train_oof' if split=='train' else split}.npy"
                        pred_path=result_root/"predictions"/f"{model_id}_{'train_oof' if split=='train' else split}.csv"
                        probabilities=np.load(prob_path,allow_pickle=False)
                        predictions=pd.read_csv(pred_path,dtype={"pair_key":str})
                        if predictions.pair_key.tolist()!=expected:
                            raise AblationCoverageError(f"{split} prediction pair order differs from labelled feature-store order")
                        if probabilities.shape!=(len(expected),len(expected_classes)):
                            raise AblationCoverageError(f"{split} probability shape mismatch")
                        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1),1,atol=1e-6):
                            raise AblationCoverageError(f"{split} probabilities are invalid")
                    checks.append({"model_id":model_id,"task":task,"feature":feature,
                        "classifier":classifier,"class_order":expected_classes,
                        "feature_dim":next(iter(dimensions)),"status":"pass"})
                except (OSError,KeyError,ValueError,AblationCoverageError) as exc:
                    errors.append(f"{model_id}: {exc}")
    report={"schema_version":1,"status":"complete" if not errors else "failed",
        "expected_experiments":len(tasks)*len(features)*len(classifiers),
        "verified_experiments":len(checks),"checks":checks,"errors":errors,
        "test_labels_used_for_model_selection":False}
    report_path=result_root/"tables"/"ablation_coverage.json"
    report_path.parent.mkdir(parents=True,exist_ok=True)
    tmp=report_path.with_name(report_path.name+".tmp")
    tmp.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    tmp.replace(report_path)
    if errors: raise AblationCoverageError(f"{len(errors)} ablation contract checks failed; see {report_path}: {errors[:5]}")
    return report
