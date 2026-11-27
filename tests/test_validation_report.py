from __future__ import annotations
import json
import sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from crisismmd.validation_report import ValidationReportError,build_feature_validation_report

def make_inputs(root:Path,status="complete"):
    a=root/"alignment"; d=root/"diagnostics"; a.mkdir(); d.mkdir()
    (a/"feature_alignment_report.json").write_text(json.dumps({
        "status":status,"issue_count":0 if status=="complete" else 1,"rows_filtered":0}),encoding="utf-8")
    features=("text_mpnet","image_clip")
    pd.DataFrame([{"split":"train","feature":f,"shape":"[12, 6]","dtype":"float32",
        "zero_rows":0,"nonzero_rows":12,"min_nonzero_l2_norm":.9999,"max_nonzero_l2_norm":1.0001}
        for f in features]).to_csv(a/"feature_alignment_by_split.csv",index=False)
    pd.DataFrame([{"task":"humanitarian","split":"train","master_pair_rows":12,"label_rows":12,
        "unlabelled_pair_rows":0,"label_class_counts":"{}"}]).to_csv(a/"label_validation.csv",index=False)
    fd={}
    for f in features:
        fd[f]={"variance":{"min":0.0,"median":.01,"mean":.02,"max":.1,
                  "zero_variance_dimensions":1,"near_zero_variance_dimensions":1},
          "duplicates":{"duplicate_groups":0,"duplicate_rows_beyond_first":0,
             "zero_vector_duplicate_rows_beyond_first":0,"nonzero_duplicate_rows_beyond_first":0},
          "nearest_neighbour_label_purity":{"status":"complete","same_class_nearest_neighbour_fraction":.9},
          "centroid_separation":{"status":"complete","mean_interclass_centroid_distance":.8,
             "mean_intraclass_to_centroid_distance":.1,"inter_to_intra_distance_ratio":8.0},
          "projections":{"pca":{"status":"complete","sample_size":12},"tsne":{"status":"skipped","sample_size":0}}}
    dr={"status":"complete","tasks":["humanitarian"],"splits":["train"],"feature_names":list(features),
       "settings":{"source_features_modified":False},
       "diagnostics":{"humanitarian":{"train":{"labelled_rows":12,"class_count":2,"features":fd,
        "cross_modal_similarity_agreement":[{"feature_a":"image_clip","feature_b":"text_mpnet",
          "status":"complete","aligned_nonzero_rows":12,"pair_count":66,
          "pairwise_similarity_spearman":.7,"method":"fixture"}]}}}}
    (d/"feature_diagnostics.json").write_text(json.dumps(dr),encoding="utf-8")
    pd.DataFrame([{"task":"humanitarian","split":"train","feature":"text_mpnet","method":"pca",
        "sample_index":i,"source_row_index":i,"label":"class_a" if i<6 else "class_b",
        "component_1":float(i),"component_2":float(i%3)} for i in range(12)
    ]).to_csv(d/"projection_coordinates.csv",index=False)
    return a,d

def test_builder_outputs_table_figures_manifest_and_markdown(tmp_path):
    a,d=make_inputs(tmp_path)
    report=build_feature_validation_report(a,d,tables_dir=tmp_path/"tables",
        figures_dir=tmp_path/"figures",report_path=tmp_path/"report.md")
    assert report["status"]=="complete" and report["summary_rows"]==2
    assert report["cross_modal_rows"]==1
    assert (tmp_path/"tables"/"feature_validation.csv").is_file()
    assert (tmp_path/"tables"/"cross_modal_agreement.csv").is_file()
    assert (tmp_path/"tables"/"feature_validation_manifest.json").is_file()
    assert (tmp_path/"figures"/"feature_validation_variance.png").is_file()
    assert len(report["artifacts"]["projection_figures"])==2
    content=(tmp_path/"report.md").read_text(encoding="utf-8")
    assert "cannot infer data provenance" in content
    table=pd.read_csv(tmp_path/"tables"/"feature_validation.csv")
    assert list(table.feature)==["text_mpnet","image_clip"]

def test_builder_rejects_failed_structural_gate(tmp_path):
    a,d=make_inputs(tmp_path,status="failed")
    with pytest.raises(ValidationReportError,match="not complete"):
        build_feature_validation_report(a,d,tables_dir=tmp_path/"tables",
           figures_dir=tmp_path/"figures",report_path=tmp_path/"report.md")

def test_builder_requires_non_mutation_declaration(tmp_path):
    a,d=make_inputs(tmp_path)
    p=d/"feature_diagnostics.json"; value=json.loads(p.read_text(encoding="utf-8"))
    value["settings"]["source_features_modified"]=True; p.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValidationReportError,match="unchanged"):
        build_feature_validation_report(a,d,tables_dir=tmp_path/"tables",
           figures_dir=tmp_path/"figures",report_path=tmp_path/"report.md")
