#!/usr/bin/env python3
"""Run the complete unimodal baseline suite and write a run manifest."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from crisismmd.experiment import SUPPORTED_CLASSIFIERS,SUPPORTED_FEATURES
from crisismmd.orchestration import BaselineSuiteError,DEFAULT_TASKS,run_baseline_suite

def main(argv=None):
    p=argparse.ArgumentParser(description="Run all selected task/feature/classifier baselines with strict feature preflight.")
    p.add_argument("--processed-dir",type=Path,default=Path("data/processed"))
    p.add_argument("--features-dir",type=Path,default=Path("features"))
    p.add_argument("--output-dir",type=Path,default=Path("results"))
    p.add_argument("--tasks",nargs="+",choices=DEFAULT_TASKS,default=list(DEFAULT_TASKS))
    p.add_argument("--features",nargs="+",choices=SUPPORTED_FEATURES,default=list(SUPPORTED_FEATURES))
    p.add_argument("--classifiers",nargs="+",choices=SUPPORTED_CLASSIFIERS,default=list(SUPPORTED_CLASSIFIERS))
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--scaling",choices=["none","standard"],default="none")
    p.add_argument("--stop-on-error",action="store_true",help="Stop after first failed experiment; default is to continue and record failures.")
    args=p.parse_args(argv)
    try:
        manifest=run_baseline_suite(args.processed_dir,args.features_dir,output_dir=args.output_dir,
            tasks=args.tasks,features=args.features,classifiers=args.classifiers,
            folds=args.folds,seed=args.seed,scaling_policy=args.scaling,
            continue_on_error=not args.stop_on_error)
    except (BaselineSuiteError,ValueError,FileNotFoundError) as exc:
        print(f"Baseline suite could not start: {exc}",file=sys.stderr);return 1
    print(json.dumps({"status":manifest["status"],
        "requested_experiments":manifest["requested_experiments"],
        "attempted_experiments":manifest["attempted_experiments"],
        "completed_experiments":manifest["completed_experiments"],
        "failed_experiments":manifest["failed_experiments"],
        "summary_csv":manifest["summary_csv"],
        "manifest":"baseline_suite_manifest.json"},indent=2,sort_keys=True))
    return 0 if manifest["failed_experiments"]==0 else 1

if __name__=="__main__":raise SystemExit(main())
