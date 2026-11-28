#!/usr/bin/env python3
"""Write features/common_rows.json: the D05 list of pairs whose image is missing/unreadable (dropped everywhere)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.common_rows import COMMON_ROWS_FILENAME, CommonRowsError, DEFAULT_MAX_EXCLUDED_FRACTION, write_common_rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features-dir", type=Path, default=Path("features"))
    p.add_argument("--output", type=Path, default=None, help="default: <features-dir>/common_rows.json")
    p.add_argument("--max-excluded-fraction", type=float, default=DEFAULT_MAX_EXCLUDED_FRACTION)
    a = p.parse_args(argv)
    try:
        payload = write_common_rows(a.output or a.features_dir / COMMON_ROWS_FILENAME, a.features_dir,
                                    max_excluded_fraction=a.max_excluded_fraction)
    except (CommonRowsError, FileNotFoundError, ValueError) as exc:
        print(f"Common-row selection failed: {exc}", file=sys.stderr); return 1
    print(json.dumps({s: {k: v for k, v in i.items() if k != "excluded_pair_keys"} for s, i in payload["splits"].items()},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
