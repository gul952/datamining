#!/usr/bin/env python3
"""Build the final Person 1 unimodal comparison table and figures (7C)."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from crisismmd.comparison import ComparisonTableError,build_baseline_comparison

def main(argv=None):
    p=argparse.ArgumentParser(description="Build baseline_table.csv after the suite and final test evaluations are complete.")
    p.add_argument("--results-dir",type=Path,default=Path("results"))
    p.add_argument("--features-dir",type=Path,default=Path("features"))
    p.add_argument("--allow-partial",action="store_true")
    p.add_argument("--no-plots",action="store_true")
    args=p.parse_args(argv)
    try:
        result=build_baseline_comparison(args.results_dir,args.features_dir,
            require_all=not args.allow_partial,make_plots=not args.no_plots)
    except (ComparisonTableError,ValueError,OSError) as exc:
        print(f"Comparison table could not be built: {exc}",file=sys.stderr);return 1
    print(json.dumps({"baseline_table":result["baseline_table"],
        "summary_path":result["summary_path"],"plots":result["plots"],
        "status":result["summary"]["status"],"rows":result["summary"]["row_count"]},
        indent=2,sort_keys=True))
    return 0 if result["summary"]["status"]=="complete" else 1

if __name__=="__main__":raise SystemExit(main())
