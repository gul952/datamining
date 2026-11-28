#!/usr/bin/env python3
"""Verify all selected task/feature/classifier outputs against the shared data contract."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from crisismmd.ablation import AblationCoverageError,verify_ablation_coverage
from crisismmd.experiment import SUPPORTED_CLASSIFIERS,SUPPORTED_FEATURES

def main(argv=None):
    p=argparse.ArgumentParser(description="Verify baseline coverage, class order and pair-key alignment.")
    p.add_argument("--processed-dir",type=Path,default=Path("data/processed"))
    p.add_argument("--features-dir",type=Path,default=Path("features"))
    p.add_argument("--results-dir",type=Path,default=Path("results"))
    p.add_argument("--tasks",nargs="+",default=["humanitarian","informative"])
    p.add_argument("--features",nargs="+",choices=SUPPORTED_FEATURES,default=list(SUPPORTED_FEATURES))
    p.add_argument("--classifiers",nargs="+",choices=SUPPORTED_CLASSIFIERS,default=list(SUPPORTED_CLASSIFIERS))
    args=p.parse_args(argv)
    try:
        report=verify_ablation_coverage(args.processed_dir,args.features_dir,args.results_dir,
            tasks=args.tasks,features=args.features,classifiers=args.classifiers)
    except (AblationCoverageError,ValueError,OSError) as exc:
        print(f"Ablation verification failed: {exc}",file=sys.stderr);return 1
    print(json.dumps({"status":report["status"],"expected_experiments":report["expected_experiments"],
        "verified_experiments":report["verified_experiments"]},indent=2))
    return 0

if __name__=="__main__":raise SystemExit(main())
