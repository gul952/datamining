"""Build evidence-backed baseline comparison tables and timing summaries (7C)."""
from __future__ import annotations
import csv,json,os
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

class ComparisonTableError(ValueError):
    """Raised when comparison inputs are incomplete or internally inconsistent."""

BASELINE_COLUMNS=(
    "config","task","modality","extractor","classifier","feature_dim",
    "macro_f1","macro_f1_ci_low","macro_f1_ci_high","accuracy","weighted_f1",
    "fit_time_s","predict_time_s","extraction_time_s",
    "extraction_time_per_sample_ms","cpu_extraction_ms_per_sample",
    "n_train","n_dev","n_test","hyperparameters","seed",
    "device","batch_size","timing_status","model_id",
)

def _read_json(path:Path,*,required:bool=False)->dict[str,Any]:
    if not path.is_file():
        if required: raise ComparisonTableError(f"Required input is missing: {path}")
        return {}
    try:
        value=json.loads(path.read_text(encoding="utf-8"))
    except (OSError,json.JSONDecodeError) as exc:
        raise ComparisonTableError(f"Cannot read JSON input: {path}") from exc
    if not isinstance(value,dict): raise ComparisonTableError(f"Expected JSON object in {path}.")
    return value

def _sum_runtime(summary:dict[str,Any],feature:str)->float|None:
    splits=summary.get("features",{})
    times=[]
    for split in ("train","dev","test"):
        entry=splits.get(split,{}).get(feature,{})
        runtime=entry.get("runtime",{}) if isinstance(entry,dict) else {}
        value=runtime.get("total_time_s")
        if isinstance(value,(int,float)) and np.isfinite(value) and value>=0:
            times.append(float(value))
        else:
            return None
    return float(sum(times))

def _cpu_ms(cpu:dict[str,Any],feature:str)->float|None:
    key={"text_mpnet":"mpnet","image_clip":"clip","image_resnet50":"resnet50"}.get(feature)
    if not key: return None
    item=cpu.get(key,{})
    value=item.get("time_per_input_ms") if isinstance(item,dict) else None
    return float(value) if isinstance(value,(int,float)) and np.isfinite(value) and value>=0 else None

def _extractor_label(feature:str,manifest:dict[str,Any])->tuple[str,str]:
    meta=manifest.get("extractor_metadata",{})
    if feature=="text_mpnet": return "text","SentenceTransformer all-mpnet-base-v2"
    if feature=="text_tfidf": return "text","TF-IDF word 1-2 gram"
    if feature=="image_clip": return "image","OpenCLIP ViT-B-32 OpenAI"
    if feature=="image_resnet50": return "image","Torchvision ResNet-50 ImageNet V2"
    return "unknown",str(meta.get("model_name",feature))

def _atomic_csv(path:Path,rows:list[dict[str,Any]])->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=BASELINE_COLUMNS)
        writer.writeheader();writer.writerows(rows)
    os.replace(tmp,path)

def build_baseline_comparison(
    results_dir:str|Path="results",features_dir:str|Path="features",*,
    require_all:bool=True,make_plots:bool=True,
)->dict[str,Any]:
    results=Path(results_dir);features=Path(features_dir)
    suite_path=results/"baseline_suite_manifest.json"
    suite=_read_json(suite_path,required=True)
    if suite.get("status")!="complete" or int(suite.get("failed_experiments",1))!=0:
        raise ComparisonTableError("Baseline suite must be complete with zero failed experiments before comparison.")
    records=suite.get("experiment_results",[])
    if not records: raise ComparisonTableError("Baseline suite manifest has no experiment results.")
    feature_summary=_read_json(features/"feature_extraction_summary.json")
    cpu_timing=_read_json(features/"cpu_timing.json")
    rows=[];missing=[]
    for record in records:
        model_id=record.get("model_id")
        task,feature,classifier=(record.get("task"),record.get("feature"),record.get("classifier"))
        if not all(isinstance(x,str) and x for x in (model_id,task,feature,classifier)):
            raise ComparisonTableError("Suite manifest contains an incomplete experiment identity.")
        model_meta_path=results/"models"/f"{model_id}.metadata.json"
        evaluation_path=results/"evaluation"/model_id/"test_metrics.json"
        meta=_read_json(model_meta_path)
        evaluation=_read_json(evaluation_path)
        manifest=_read_json(features/feature/"train"/"manifest.json")
        if not meta or not evaluation or not manifest:
            missing.extend(str(p) for p,v in ((model_meta_path,meta),(evaluation_path,evaluation),
                (features/feature/"train"/"manifest.json",manifest)) if not v)
            if require_all: continue
        modality,extractor=_extractor_label(feature,manifest)
        shape=manifest.get("shape",[])
        feature_dim=int(shape[1]) if len(shape)==2 else None
        fit_time=None;predict_time=None
        if classifier=="logistic_regression":
            fit_time=meta.get("final_fit_time_s")
            predict_time=meta.get("test_predict_time_s")
            hyper={"C":meta.get("selected_C"),"seed":meta.get("seed")}
        elif classifier=="mlp":
            fit_values=meta.get("final_fit_time_s_by_seed",{})
            pred_values=meta.get("final_test_predict_time_s_by_seed",{})
            if isinstance(fit_values,dict) and fit_values: fit_time=float(sum(fit_values.values()))
            if isinstance(pred_values,dict) and pred_values: predict_time=float(sum(pred_values.values()))
            hyper={"hidden_units":meta.get("selected_hidden_units"),
                   "learning_rate":meta.get("selected_learning_rate"),
                   "seeds":meta.get("seeds")}
        else:
            hyper={}
        extraction_time=_sum_runtime(feature_summary,feature)
        train_rows=meta.get("train_rows")
        total_input_rows=sum(int(suite.get("preflight",{}).get("split_rows",{}).get(x,0)) for x in ())
        # Per-sample denominator comes from the feature extraction summary's split row counts.
        split_rows=feature_summary.get("split_rows",{})
        all_rows=sum(int(split_rows.get(s,0)) for s in ("train","dev","test") if isinstance(split_rows.get(s,0),int))
        extraction_per_sample=(extraction_time*1000/all_rows if extraction_time is not None and all_rows>0 else None)
        cpu_ms=_cpu_ms(cpu_timing,feature)
        row={
            "config":task,"task":task,"modality":modality,"extractor":extractor,
            "classifier":classifier,"feature_dim":feature_dim,
            "macro_f1":evaluation.get("macro_f1"),
            "macro_f1_ci_low":evaluation.get("macro_f1_ci_low"),
            "macro_f1_ci_high":evaluation.get("macro_f1_ci_high"),
            "accuracy":evaluation.get("accuracy"),"weighted_f1":evaluation.get("weighted_f1"),
            "fit_time_s":fit_time,"predict_time_s":predict_time,
            "extraction_time_s":extraction_time,
            "extraction_time_per_sample_ms":extraction_per_sample,
            "cpu_extraction_ms_per_sample":cpu_ms,
            "n_train":meta.get("train_rows"),"n_dev":meta.get("dev_rows"),"n_test":meta.get("test_rows"),
            "hyperparameters":json.dumps(hyper,sort_keys=True),"seed":meta.get("seed",42),
            "device":feature_summary.get("device"),
            "batch_size":feature_summary.get("batch_size"),
            "timing_status":"measured" if all(v is not None for v in (fit_time,predict_time,extraction_time)) else "partially_unavailable",
            "model_id":model_id,
        }
        rows.append(row)
    if missing and require_all:
        raise ComparisonTableError("Missing model/evaluation/feature metadata; run all experiments and 7A test evaluation first: "+", ".join(missing[:8]))
    if not rows: raise ComparisonTableError("No complete model rows were available to compare.")
    rows.sort(key=lambda r:(r["task"],r["modality"],r["extractor"],r["classifier"]))
    output=results/"tables"/"baseline_table.csv"
    _atomic_csv(output,rows)
    summary={
        "schema_version":1,"status":"complete" if not missing else "partial",
        "row_count":len(rows),"missing_inputs":missing,
        "baseline_table":str(output),"suite_manifest":str(suite_path),
        "feature_summary":str(features/"feature_extraction_summary.json"),
        "cpu_timing":str(features/"cpu_timing.json"),
        "test_metrics_source":"results/evaluation/{model_id}/test_metrics.json",
        "notes":[
            "Unavailable timings are null, never imputed or fabricated.",
            "Extraction time is the sum of train/dev/test split extraction runtimes only when all three are recorded; cached/reused runs may leave it unavailable.",
            "CPU encoder timing is the measured 200-row sample when recorded; TF-IDF and any disabled/unavailable measurements remain null.",
            "MLP fit and prediction times are sums over the five final ensemble members.",
            "Test metrics are final holdout results and must not be used for model selection.",
        ],
    }
    summary_path=results/"tables"/"baseline_table_manifest.json"
    tmp=summary_path.with_name(summary_path.name+".tmp")
    tmp.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8");os.replace(tmp,summary_path)
    plots=[]
    if make_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            frame=pd.DataFrame(rows)
            for task,subset in frame.groupby("task"):
                valid=subset.dropna(subset=["macro_f1"])
                if valid.empty: continue
                labels=[f"{r.feature_dim}d {r.classifier}\n{r.extractor}" for r in valid.itertuples()]
                fig,ax=plt.subplots(figsize=(max(8,len(valid)*1.4),5))
                yerr=np.vstack([
                    np.maximum(0,valid["macro_f1"].to_numpy()-valid["macro_f1_ci_low"].to_numpy()),
                    np.maximum(0,valid["macro_f1_ci_high"].to_numpy()-valid["macro_f1"].to_numpy()),
                ])
                ax.bar(np.arange(len(valid)),valid["macro_f1"].to_numpy(),yerr=yerr,capsize=4)
                ax.set_xticks(np.arange(len(valid)),labels,rotation=25,ha="right")
                ax.set_ylim(0,1);ax.set_ylabel("Test macro-F1 (95% stratified bootstrap CI)")
                ax.set_title(f"{task.title()} unimodal baseline comparison")
                fig.tight_layout()
                path=results/"figures"/f"{task}_baseline_macro_f1.png"
                path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=160);plt.close(fig)
                plots.append(str(path))
            summary["plots"]=plots
            tmp=summary_path.with_name(summary_path.name+".tmp")
            tmp.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8");os.replace(tmp,summary_path)
        except ImportError:
            summary["plot_status"]="matplotlib_not_installed"
    return {"summary":summary,"summary_path":str(summary_path),"baseline_table":str(output),"plots":plots}
