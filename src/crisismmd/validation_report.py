"""Build tabular and visual evidence from 5A/5B feature-validation outputs."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

class ValidationReportError(ValueError):
    """Raised when 5A/5B evidence is missing or inconsistent."""

COLUMNS = (
    "task","split","feature","structural_status","feature_rows","feature_dimensions","dtype",
    "zero_vector_rows","nonzero_vector_rows","min_nonzero_l2_norm","max_nonzero_l2_norm",
    "labelled_rows","class_count","variance_min","variance_median","variance_mean","variance_max",
    "zero_variance_dimensions","near_zero_variance_dimensions","duplicate_groups",
    "duplicate_rows_beyond_first","zero_vector_duplicate_rows_beyond_first",
    "nonzero_duplicate_rows_beyond_first","nearest_neighbour_status",
    "same_class_nearest_neighbour_fraction","centroid_status",
    "mean_interclass_centroid_distance","mean_intraclass_to_centroid_distance",
    "inter_to_intra_distance_ratio","pca_status","pca_sample_size","tsne_status","tsne_sample_size",
)

def _sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def _json(path: Path) -> dict[str,Any]:
    if not path.is_file(): raise ValidationReportError(f"Required evidence file is missing: {path}")
    try: value=json.loads(path.read_text(encoding="utf-8"))
    except (OSError,UnicodeDecodeError,json.JSONDecodeError) as exc:
        raise ValidationReportError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(value,dict): raise ValidationReportError(f"Expected JSON object in {path}")
    return value

def _num(value):
    if value is None: return None
    x=float(value)
    return x if np.isfinite(x) else None

def _atomic_json(path:Path,payload:dict[str,Any]):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)

def _atomic_csv(path:Path,rows:list[dict[str,Any]],columns:tuple[str,...]):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    pd.DataFrame(rows,columns=list(columns)).to_csv(tmp,index=False)
    os.replace(tmp,path)

def _variance_plot(table:pd.DataFrame,path:Path):
    tasks=sorted(table.task.unique())
    fig,axes=plt.subplots(max(1,len(tasks)),1,figsize=(13,max(4,4*len(tasks))),squeeze=False)
    for ax,task in zip(axes[:,0],tasks):
        part=table.loc[table.task==task].sort_values(["feature","split"]).copy()
        part["label"]=part.feature.astype(str)+" / "+part.split.astype(str)
        ax.bar(part.label,part.variance_median.astype(float))
        ax.set_title(f"{task}: median feature-dimension variance")
        ax.set_ylabel("Median variance")
        ax.tick_params(axis="x",labelrotation=35)
    fig.tight_layout()
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150,bbox_inches="tight")
    plt.close(fig)

def _projection_plots(frame:pd.DataFrame,figures:Path,tasks:list[str],features:list[str])->list[str]:
    outputs=[]
    if frame.empty: return outputs
    for task in tasks:
        for feature in features:
            fig,axes=plt.subplots(2,3,figsize=(15,9))
            for col,split in enumerate(("train","dev","test")):
                for row,method in enumerate(("pca","tsne")):
                    ax=axes[row,col]
                    part=frame.loc[(frame.task==task)&(frame.feature==feature)&
                                   (frame.split==split)&(frame.method==method)]
                    ax.set_title(f"{split} — {method.upper()}")
                    if part.empty:
                        ax.text(.5,.5,"not available",ha="center",va="center",transform=ax.transAxes)
                        ax.set_xticks([]); ax.set_yticks([])
                        continue
                    y=part.label.fillna("unlabelled").astype(str)
                    classes=sorted(y.unique())
                    codes=pd.Categorical(y,categories=classes).codes
                    for code,label in enumerate(classes):
                        mask=codes==code
                        ax.scatter(part.loc[mask,"component_1"],part.loc[mask,"component_2"],
                                   s=14,alpha=.75,label=label)
                    if col==2: ax.legend(fontsize=6,loc="best")
                    ax.set_xlabel("Component 1"); ax.set_ylabel("Component 2")
            fig.suptitle(f"{task} — {feature}: bounded projections")
            fig.tight_layout()
            path=figures/f"feature_projection_{task}_{feature}.png"
            path.parent.mkdir(parents=True,exist_ok=True)
            fig.savefig(path,dpi=150,bbox_inches="tight"); plt.close(fig)
            outputs.append(str(path))
    return outputs

def build_feature_validation_report(
    alignment_dir:str|Path,
    diagnostics_dir:str|Path,
    *,
    tables_dir:str|Path="results/tables",
    figures_dir:str|Path="results/figures",
    report_path:str|Path="results/feature_validation_report.md",
)->dict[str,Any]:
    """Validate 5A/5B evidence contracts and write summary tables/figures/report."""
    ar,dr=Path(alignment_dir),Path(diagnostics_dir)
    tables,figures,report_file=Path(tables_dir),Path(figures_dir),Path(report_path)
    ap=ar/"feature_alignment_report.json"
    ast=ar/"feature_alignment_by_split.csv"
    al=ar/"label_validation.csv"
    dp=dr/"feature_diagnostics.json"
    pp=dr/"projection_coordinates.csv"
    align,diag=_json(ap),_json(dp)
    if align.get("status")!="complete" or int(align.get("issue_count",-1))!=0:
        raise ValidationReportError("5A structural report is not complete with zero issues.")
    if int(align.get("rows_filtered",-1))!=0:
        raise ValidationReportError("5A report indicates filtered rows.")
    if diag.get("status")!="complete": raise ValidationReportError("5B diagnostics report is not complete.")
    if diag.get("settings",{}).get("source_features_modified") is not False:
        raise ValidationReportError("5B report does not confirm source features were left unchanged.")
    for path in (ast,al,pp):
        if not path.is_file(): raise ValidationReportError(f"Required evidence file is missing: {path}")
    try:
        structural=pd.read_csv(ast); labels=pd.read_csv(al); projections=pd.read_csv(pp)
    except Exception as exc: raise ValidationReportError(f"Could not parse evidence CSV: {exc}") from exc
    needed={"split","feature","shape","dtype","zero_rows","nonzero_rows","min_nonzero_l2_norm","max_nonzero_l2_norm"}
    if needed-set(structural.columns): raise ValidationReportError(f"5A table missing columns: {sorted(needed-set(structural.columns))}")
    projection_needed={"task","split","feature","method","source_row_index","label","component_1","component_2"}
    if not projections.empty and projection_needed-set(projections.columns):
        raise ValidationReportError(f"5B projection CSV missing columns: {sorted(projection_needed-set(projections.columns))}")
    tasks=list(diag.get("tasks",[])); splits=list(diag.get("splits",[])); features=list(diag.get("feature_names",[]))
    if not tasks or not splits or not features: raise ValidationReportError("5B report must declare tasks, splits and features.")
    lookup={(str(r["split"]),str(r["feature"])):r for _,r in structural.iterrows()}
    rows=[]; agreements=[]
    for task in tasks:
        task_data=diag.get("diagnostics",{}).get(task)
        if not isinstance(task_data,dict): raise ValidationReportError(f"Missing task diagnostics: {task}")
        for split in splits:
            data=task_data.get(split)
            if not isinstance(data,dict): raise ValidationReportError(f"Missing diagnostics for {task}/{split}")
            for feature in features:
                key=(str(split),str(feature))
                if key not in lookup: raise ValidationReportError(f"5A table lacks {split}/{feature}")
                item=data.get("features",{}).get(feature)
                if not isinstance(item,dict): raise ValidationReportError(f"5B report lacks {task}/{split}/{feature}")
                sr=lookup[key]
                shape=json.loads(sr["shape"]) if isinstance(sr["shape"],str) else sr["shape"]
                var=item.get("variance",{}); dup=item.get("duplicates",{})
                nn=item.get("nearest_neighbour_label_purity",{}); cent=item.get("centroid_separation",{})
                proj=item.get("projections",{}); pca=proj.get("pca",{}); tsne=proj.get("tsne",{})
                rows.append({
                    "task":task,"split":split,"feature":feature,"structural_status":align["status"],
                    "feature_rows":int(shape[0]),"feature_dimensions":int(shape[1]),"dtype":str(sr["dtype"]),
                    "zero_vector_rows":int(sr["zero_rows"]),"nonzero_vector_rows":int(sr["nonzero_rows"]),
                    "min_nonzero_l2_norm":_num(sr["min_nonzero_l2_norm"]),
                    "max_nonzero_l2_norm":_num(sr["max_nonzero_l2_norm"]),
                    "labelled_rows":int(data.get("labelled_rows",0)),"class_count":int(data.get("class_count",0)),
                    "variance_min":_num(var.get("min")),"variance_median":_num(var.get("median")),
                    "variance_mean":_num(var.get("mean")),"variance_max":_num(var.get("max")),
                    "zero_variance_dimensions":int(var.get("zero_variance_dimensions",0)),
                    "near_zero_variance_dimensions":int(var.get("near_zero_variance_dimensions",0)),
                    "duplicate_groups":int(dup.get("duplicate_groups",0)),
                    "duplicate_rows_beyond_first":int(dup.get("duplicate_rows_beyond_first",0)),
                    "zero_vector_duplicate_rows_beyond_first":int(dup.get("zero_vector_duplicate_rows_beyond_first",0)),
                    "nonzero_duplicate_rows_beyond_first":int(dup.get("nonzero_duplicate_rows_beyond_first",0)),
                    "nearest_neighbour_status":nn.get("status","missing"),
                    "same_class_nearest_neighbour_fraction":_num(nn.get("same_class_nearest_neighbour_fraction")),
                    "centroid_status":cent.get("status","missing"),
                    "mean_interclass_centroid_distance":_num(cent.get("mean_interclass_centroid_distance")),
                    "mean_intraclass_to_centroid_distance":_num(cent.get("mean_intraclass_to_centroid_distance")),
                    "inter_to_intra_distance_ratio":_num(cent.get("inter_to_intra_distance_ratio")),
                    "pca_status":pca.get("status","missing"),"pca_sample_size":int(pca.get("sample_size",0)),
                    "tsne_status":tsne.get("status","not_requested"),"tsne_sample_size":int(tsne.get("sample_size",0)),
                })
            for item in data.get("cross_modal_similarity_agreement",[]):
                agreements.append({"task":task,"split":split,**item})
    table_path=tables/"feature_validation.csv"; agreement_path=tables/"cross_modal_agreement.csv"
    _atomic_csv(table_path,rows,COLUMNS)
    agreement_columns=("task","split","feature_a","feature_b","status","aligned_nonzero_rows",
                       "pair_count","pairwise_similarity_spearman","method","reason")
    _atomic_csv(agreement_path,agreements,agreement_columns)
    variance_path=figures/"feature_validation_variance.png"
    table=pd.DataFrame(rows)
    variance_figure=None
    if not table.empty and table["variance_median"].notna().any():
        _variance_plot(table,variance_path); variance_figure=str(variance_path)
    projection_figures=_projection_plots(projections,figures,tasks,features)
    input_files=(ap,ast,al,dp,pp)
    summary={
        "schema_version":1,"status":"complete","structural_status":align["status"],
        "structural_issue_count":int(align["issue_count"]),"rows_filtered":int(align["rows_filtered"]),
        "tasks":tasks,"splits":splits,"features":features,"summary_rows":len(rows),
        "cross_modal_rows":len(agreements),
        "artifacts":{"feature_validation_csv":str(table_path),"cross_modal_agreement_csv":str(agreement_path),
                     "variance_figure":variance_figure,"projection_figures":projection_figures,
                     "projection_coordinates_csv":str(pp),"report_markdown":str(report_file)},
        "input_sha256":{p.name:_sha256(p) for p in input_files},
        "known_limitations":[
            "Nearest-neighbour purity, centroid distances and cross-modal similarity correlations are descriptive, not predictive model scores.",
            "PCA/TruncatedSVD and t-SNE are bounded visual samples and do not establish global cluster separability.",
            "Undefined or skipped metrics remain marked as skipped; they are not converted into zero scores.",
            "The builder cannot infer data provenance. Confirm that inputs came from the real Colab workflow before presenting them as CrisisMMD evidence.",
        ],
    }
    report_file.parent.mkdir(parents=True,exist_ok=True)
    lines=[
        "# Feature validation evidence report","",
        f"- Overall status: **{summary['status']}**",
        f"- 5A structural gate: **{summary['structural_status']}** ({summary['structural_issue_count']} issues)",
        f"- Rows filtered: **{summary['rows_filtered']}**",
        f"- Task/split/feature summary rows: **{len(rows)}**",
        f"- Cross-modal comparisons: **{len(agreements)}**","",
        "## Coverage","",f"- Tasks: {', '.join(tasks)}",f"- Splits: {', '.join(splits)}",
        f"- Features: {', '.join(features)}","","## Generated artefacts","",
        f"- Summary table: {table_path}",f"- Cross-modal table: {agreement_path}",
        f"- Variance figure: {variance_figure or 'not generated'}",
        f"- Projection figures: {len(projection_figures)}",f"- Projection coordinates: {pp}","","## Limitations","",
    ]
    lines.extend("- "+x for x in summary["known_limitations"])
    lines.extend(["","## Input SHA-256",""])
    lines.extend(f"- {p.name}: {_sha256(p)}" for p in input_files)
    tmp=report_file.with_name(report_file.name+".tmp")
    tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    os.replace(tmp,report_file)
    _atomic_json(tables/"feature_validation_manifest.json",summary)
    return summary
