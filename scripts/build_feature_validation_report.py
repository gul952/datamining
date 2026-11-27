#!/usr/bin/env python3
"""Build consolidated 5A/5B feature-validation tables, figures and Markdown."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from crisismmd.validation_report import ValidationReportError,build_feature_validation_report

def main(argv=None):
    parser=argparse.ArgumentParser(description="Build the feature validation evidence report.")
    parser.add_argument("--alignment-dir",type=Path,default=Path("features/validation"))
    parser.add_argument("--diagnostics-dir",type=Path,default=Path("results/feature_diagnostics"))
    parser.add_argument("--tables-dir",type=Path,default=Path("results/tables"))
    parser.add_argument("--figures-dir",type=Path,default=Path("results/figures"))
    parser.add_argument("--report",type=Path,default=Path("results/feature_validation_report.md"))
    args=parser.parse_args(argv)
    try:
        result=build_feature_validation_report(args.alignment_dir,args.diagnostics_dir,
            tables_dir=args.tables_dir,figures_dir=args.figures_dir,report_path=args.report)
    except (ValidationReportError,OSError,ValueError) as exc:
        print(f"Could not build validation evidence: {exc}",file=sys.stderr); return 1
    print(json.dumps({"status":result["status"],"summary_rows":result["summary_rows"],
        "cross_modal_rows":result["cross_modal_rows"],
        "summary_table":result["artifacts"]["feature_validation_csv"],
        "report":result["artifacts"]["report_markdown"],
        "projection_figures":len(result["artifacts"]["projection_figures"])},indent=2,sort_keys=True))
    return 0

if __name__=="__main__": raise SystemExit(main())
