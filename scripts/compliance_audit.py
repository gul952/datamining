#!/usr/bin/env python3
"""Requirement-by-requirement compliance and release-readiness audit (11A)."""
from __future__ import annotations
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REQUIREMENTS={
 "problem_formulation":("docs/01_problem_formulation.md","Primary humanitarian objective, secondary informative task and project question are documented."),
 "dataset_approval_and_source":("docs/02_data_contract.md","CrisisMMD source, instructor approval record and dataset scope are documented."),
 "dataset_audit":("src/crisismmd/audit.py","Core quality audit, split/class/event denominators and non-destructive reports are implemented."),
 "duplicate_leakage_audit":("src/crisismmd/leakage.py","Repeated tweet/text/image and cross-split leakage diagnostics are implemented; rows are not silently removed."),
 "text_preprocessing":("src/crisismmd/text_clean.py","Separate neural and TF-IDF cleaning contracts are implemented."),
 "text_features":("src/crisismmd/text_features.py","MPNet and train-only TF-IDF extraction/persistence are implemented."),
 "image_preprocessing_and_features":("src/crisismmd/image_features.py","Image safety/preprocessing, CLIP and ResNet-50 representations are implemented."),
 "feature_storage_and_alignment":("src/crisismmd/feature_store.py","Hash-verified dense/sparse feature stores preserve pair-key order."),
 "feature_validation":("src/crisismmd/validation.py","Feature dimensions, numerical quality, sidecars and label alignment are validated."),
 "unimodal_models":("src/crisismmd/models.py","LR and weighted five-seed MLP baselines select on dev only."),
 "oof_probabilities":("src/crisismmd/probabilities.py","Train OOF probabilities and dev/test inference artifacts are implemented."),
 "evaluation_metrics":("src/crisismmd/evaluation.py","Macro-F1, accuracy, weighted-F1, per-class metrics, confusion and bootstrap CI are implemented."),
 "error_analysis":("src/crisismmd/error_analysis.py","Per-event metrics and safe-ID error reports are implemented."),
 "timing_and_comparison":("src/crisismmd/comparison.py","Evidence-backed timing/comparison table and plots are implemented."),
 "ablation_coverage":("src/crisismmd/ablation.py","Both tasks/four features/two classifiers have a pair/class/probability contract verifier."),
 "dedup_sensitivity":("src/crisismmd/sensitivity.py","Train-overlap-filtered test sensitivity is implemented as supplementary analysis."),
 "reproducibility":("scripts/reproducibility_audit.py","Fresh-checkout file/CLI/clean-tree audit is implemented."),
 "person2_handoff":("PERSON2_START_HERE.md","Feature/probability/class-order and stacking contract is documented."),
 "defence_preparation":("DEFENSE_QA.md","At least 30 evidence-linked viva questions/answers are documented."),
}
REAL_DATA_PENDING=[
 "4E real Hugging Face download, provenance, 2D/2E audit findings",
 "4F real pretrained MPNet/CLIP/ResNet inference and pushed feature stores",
 "5A-5C real feature validation reports and observed feature dimensions/row counts",
 "6E real 16-model baseline run and saved model/probability artifacts",
 "7A-7C real test metrics, bootstrap intervals, per-event findings and measured timings",
 "8A-8B real ablation coverage and train-overlap sensitivity results",
 "final handoff manifest regeneration with observed feature shapes and SHA-256 hashes",
]
def _run(args:list[str])->subprocess.CompletedProcess:
    return subprocess.run(args,cwd=ROOT,capture_output=True,text=True,check=False)
def main(argv=None)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results"/"tables"/"compliance_audit.json")
    args=parser.parse_args(argv)
    checks=[]
    for name,(relative,description) in REQUIREMENTS.items():
        checks.append({"requirement":name,"path":relative,"status":"pass" if (ROOT/relative).is_file() else "missing","description":description})
    readme=(ROOT/"README.md").read_text(encoding="utf-8") if (ROOT/"README.md").is_file() else ""
    checks.append({"requirement":"dataset_noncommercial_licence","path":"README.md",
        "status":"pass" if "CC BY-NC-SA 4.0" in readme and "NonCommercial" in readme else "missing",
        "description":"Attribution, share-alike and non-commercial restrictions are visible."})
    qa=(ROOT/"DEFENSE_QA.md").read_text(encoding="utf-8") if (ROOT/"DEFENSE_QA.md").is_file() else ""
    checks.append({"requirement":"minimum_30_defence_questions","path":"DEFENSE_QA.md",
        "status":"pass" if sum(line.startswith("### ") for line in qa.splitlines())>=30 else "missing",
        "description":"At least 30 viva questions are present."})
    git=_run(["git","ls-files","-z"])
    tracked=[x.decode("utf-8") for x in git.stdout.split(b"\0") if x] if git.returncode==0 else []
    forbidden=[]
    oversized=[]
    for name in tracked:
        path=ROOT/name
        suffix=path.suffix.lower()
        if suffix in {".jpg",".jpeg",".pt",".pth",".bin",".safetensors",".ckpt"} or name.lower().endswith(".env") or "token" in path.name.lower():
            forbidden.append(name)
        if suffix==".png" and not name.startswith("results/figures/"):
            forbidden.append(name)
        if path.is_file() and path.stat().st_size>90*1024*1024:
            oversized.append({"path":name,"size_bytes":path.stat().st_size})
    checks.append({"requirement":"no_raw_images_weights_secrets_or_oversized_files",
        "path":".gitignore / tracked file inventory",
        "status":"pass" if not forbidden and not oversized else "failed",
        "forbidden_tracked_paths":forbidden,"oversized_files":oversized,
        "description":"No raw image/weight/secret files or >90 MiB tracked files."})
    blockers=[item for item in checks if item["status"]!="pass"]
    output={
        "schema_version":1,"status":"code_compliant_real_data_pending" if not blockers else "failed",
        "code_level_checks_passed":len(checks)-len(blockers),"code_level_checks_total":len(checks),
        "checks":checks,"real_data_pending":REAL_DATA_PENDING,
        "release_tag_created":False,
        "release_note":"Do not create phase1-handover until the real Colab data/feature/model/evaluation gates have been completed and the handoff manifest regenerated.",
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"status":output["status"],"checks_passed":output["code_level_checks_passed"],
        "checks_total":output["code_level_checks_total"],"blockers":[x["requirement"] for x in blockers],
        "real_data_pending_count":len(REAL_DATA_PENDING),"report":str(args.output)},indent=2))
    return 0 if not blockers else 1
if __name__=="__main__":raise SystemExit(main())
