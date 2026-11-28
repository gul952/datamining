#!/usr/bin/env python3
"""Generate a SHA-256 inventory and feature-store shape manifest for handoff."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from crisismmd.handoff import HandoffContractError,build_handoff_manifest

def main(argv=None):
    p=argparse.ArgumentParser(description="Inventory tracked files and report observed/pending feature-store shapes.")
    p.add_argument("--repo-root",type=Path,default=ROOT)
    p.add_argument("--output",type=Path,default=ROOT/"handoff_manifest.json")
    args=p.parse_args(argv)
    try:
        manifest=build_handoff_manifest(args.repo_root)
        args.output.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    except (HandoffContractError,OSError,ValueError) as exc:
        print(f"Handoff manifest generation failed: {exc}",file=sys.stderr);return 1
    print(json.dumps({"output":str(args.output),"tracked_file_count":manifest["tracked_file_count"],
        "feature_stores_present":sum(x["status"]!="not_present_real_colab_output_pending" for x in manifest["feature_stores"])},indent=2))
    return 0

if __name__=="__main__":raise SystemExit(main())
