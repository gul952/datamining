from __future__ import annotations
import json,sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from crisismmd.comparison import ComparisonTableError,build_baseline_comparison

def _fixture(tmp_path):
    results=tmp_path/"results";features=tmp_path/"features"
    model_id="humanitarian__text_mpnet__logistic_regression"
    (results/"models").mkdir(parents=True);(results/"evaluation"/model_id).mkdir(parents=True)
    (results/"tables").mkdir(parents=True)
    (features/"text_mpnet"/"train").mkdir(parents=True)
    (features/"text_mpnet"/"train"/"manifest.json").write_text(json.dumps({
        "shape":[100,768],"extractor_metadata":{"model_name":"all-mpnet-base-v2"}}))
    (results/"models"/f"{model_id}.metadata.json").write_text(json.dumps({
        "model_family":"logistic_regression","selected_C":1.0,"seed":42,
        "final_fit_time_s":2.5,"test_predict_time_s":.2,
        "train_rows":80,"dev_rows":10,"test_rows":10}))
    (results/"evaluation"/model_id/"test_metrics.json").write_text(json.dumps({
        "macro_f1":.7,"macro_f1_ci_low":.6,"macro_f1_ci_high":.8,
        "accuracy":.75,"weighted_f1":.74}))
    (results/"baseline_suite_manifest.json").write_text(json.dumps({
        "status":"complete","failed_experiments":0,
        "experiment_results":[{"model_id":model_id,"task":"humanitarian",
          "feature":"text_mpnet","classifier":"logistic_regression"}]}))
    (features/"feature_extraction_summary.json").write_text(json.dumps({
        "device":"cuda","batch_size":32,"split_rows":{"train":80,"dev":10,"test":10},
        "features":{s:{"text_mpnet":{"runtime":{"total_time_s":float(i+1)}}}
                    for i,s in enumerate(("train","dev","test"))}}))
    (features/"cpu_timing.json").write_text(json.dumps({
        "mpnet":{"time_per_input_ms":12.5}}))
    return results,features,model_id

def test_comparison_table_combines_metrics_dimensions_and_measured_timings(tmp_path):
    results,features,model_id=_fixture(tmp_path)
    output=build_baseline_comparison(results,features,make_plots=False)
    frame=pd.read_csv(output["baseline_table"])
    row=frame.iloc[0]
    assert row.model_id==model_id and row.feature_dim==768
    assert row.macro_f1==pytest.approx(.7)
    assert row.fit_time_s==pytest.approx(2.5)
    assert row.predict_time_s==pytest.approx(.2)
    assert row.extraction_time_s==pytest.approx(6.0)
    assert row.extraction_time_per_sample_ms==pytest.approx(60.0)
    assert row.cpu_extraction_ms_per_sample==pytest.approx(12.5)
    assert output["summary"]["status"]=="complete"

def test_comparison_refuses_incomplete_suite_or_missing_required_evidence(tmp_path):
    results,features,_=_fixture(tmp_path)
    suite=json.loads((results/"baseline_suite_manifest.json").read_text())
    suite["status"]="completed_with_errors"
    (results/"baseline_suite_manifest.json").write_text(json.dumps(suite))
    with pytest.raises(ComparisonTableError,match="zero failed"):
        build_baseline_comparison(results,features,make_plots=False)

def test_unavailable_extraction_times_remain_null_not_fabricated(tmp_path):
    results,features,_=_fixture(tmp_path)
    summary=json.loads((features/"feature_extraction_summary.json").read_text())
    summary["features"]["dev"]["text_mpnet"]={"status":"reused"}
    (features/"feature_extraction_summary.json").write_text(json.dumps(summary))
    output=build_baseline_comparison(results,features,make_plots=False)
    row=pd.read_csv(output["baseline_table"]).iloc[0]
    assert pd.isna(row.extraction_time_s)
    assert pd.isna(row.extraction_time_per_sample_ms)
    assert row.timing_status=="partially_unavailable"
