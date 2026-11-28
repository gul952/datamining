#!/usr/bin/env python3
"""Verify one Person 2 experiment handoff contract and emit row/class/hash metadata."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from crisismmd.handoff import HandoffContractError,verify_person2_contract

def main(argv=None):
    p=argparse.ArgumentParser(description="Verify feature/probability/class order alignment for Person 2.")
    p.add_argument("--processed-dir",type=Path,default=Path("data/processed"))
    p.add_argument("--features-dir",type=Path,default=Path("features"))
    p.add_argument("--results-dir",type=Path,default=Path("results"))
    p.add_argument("--task",choices=["humanitarian","informative"],required=True)
    p.add_argument("--feature",choices=["text_mpnet","text_tfidf","image_clip","image_resnet50"],required=True)
    p.add_argument("--classifier",choices=["logistic_regression","mlp"],required=True)
    args=p.parse_args(argv)
    try:
        report=verify_person2_contract(args.processed_dir,args.features_dir,args.results_dir,
            task=args.task,feature=args.feature,classifier=args.classifier)
    except (HandoffContractError,ValueError,OSError) as exc:
        print(f"Person 2 contract verification failed: {exc}",file=sys.stderr);return 1
    print(json.dumps(report,indent=2,sort_keys=True));return 0

if __name__=="__main__":raise SystemExit(main())
