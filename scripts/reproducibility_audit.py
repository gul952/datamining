#!/usr/bin/env python3
"""Fresh-checkout repository contract and CLI smoke audit (9C)."""
from __future__ import annotations
import argparse,json,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REQUIRED_FILES=(
    "README.md","HANDOFF_PLAN.md","PROGRESS.md","DECISIONS.md","HANDOFF.md",
    "requirements-core.txt","configs/config.yaml",
    "notebooks/04_colab_download_audit.ipynb",
    "notebooks/04_colab_feature_extraction.ipynb",
    "src/crisismmd/data.py","src/crisismmd/validation.py",
    "src/crisismmd/probabilities.py","src/crisismmd/orchestration.py",
    "src/crisismmd/evaluation.py","src/crisismmd/error_analysis.py",
    "src/crisismmd/comparison.py","src/crisismmd/ablation.py",
    "src/crisismmd/sensitivity.py",
    "scripts/download_data.py","scripts/build_master_table.py",
    "scripts/audit_dataset.py","scripts/audit_leakage.py",
    "scripts/validate_features.py","scripts/run_baseline_suite.py",
    "scripts/evaluate_probabilities.py","scripts/analyze_errors.py",
    "scripts/build_baseline_table.py","scripts/verify_ablation_coverage.py",
    "scripts/run_overlap_sensitivity.py","scripts/verify_person2_contract.py",
    "scripts/build_handoff_manifest.py","scripts/compliance_audit.py",
    "COMPLIANCE_CHECK.md","DEFENSE_QA.md","PERSON2_START_HERE.md",
    "handoff_manifest.json","docs/10_handoff_contract.md",
)
CLI_SCRIPTS=(
    "download_data.py","build_master_table.py","audit_dataset.py","audit_leakage.py",
    "validate_features.py","run_baseline_suite.py","evaluate_probabilities.py",
    "analyze_errors.py","build_baseline_table.py","verify_ablation_coverage.py",
    "run_overlap_sensitivity.py","verify_person2_contract.py","build_handoff_manifest.py","compliance_audit.py",
)

def _run(command:list[str])->subprocess.CompletedProcess:
    return subprocess.run(command,cwd=ROOT,capture_output=True,text=True,check=False)

def main(argv=None)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-tests",action="store_true")
    parser.add_argument("--require-clean",action="store_true")
    args=parser.parse_args(argv)
    missing=[name for name in REQUIRED_FILES if not (ROOT/name).is_file()]
    if missing:
        print(json.dumps({"status":"failed","missing_files":missing},indent=2),file=sys.stderr);return 1
    compiled=_run([sys.executable,"-m","compileall","-q","src","scripts","tests"])
    if compiled.returncode:
        print(compiled.stdout+compiled.stderr,file=sys.stderr);return compiled.returncode
    cli_results={}
    for name in CLI_SCRIPTS:
        result=_run([sys.executable,str(ROOT/"scripts"/name),"--help"])
        cli_results[name]={"returncode":result.returncode}
        if result.returncode:
            cli_results[name]["stderr"]=(result.stderr or result.stdout)[-2000:]
    failed_cli=[name for name,value in cli_results.items() if value["returncode"]]
    tests=None
    if not args.skip_tests:
        result=_run([sys.executable,"-m","pytest","-q","tests"])
        tests={"returncode":result.returncode,"summary":(result.stdout or result.stderr)[-2000:]}
    git_status=_run(["git","status","--porcelain"])
    clean=git_status.returncode==0 and not git_status.stdout.strip()
    report={"status":"complete" if not failed_cli and (tests is None or tests["returncode"]==0)
             and (clean or not args.require_clean) else "failed",
        "required_file_count":len(REQUIRED_FILES),"cli_help_checks":cli_results,
        "tests":tests,"working_tree_clean":clean,
        "git_status":git_status.stdout.strip() if git_status.returncode==0 else "git unavailable",
    }
    print(json.dumps(report,indent=2,sort_keys=True))
    return 0 if report["status"]=="complete" else 1

if __name__=="__main__":raise SystemExit(main())
