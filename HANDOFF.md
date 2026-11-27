# HANDOFF (for Person 2's Claude)

Status: **Chunk 0 done. Phase 1 features and baselines not yet produced.** Feature and label contract: HANDOFF_PLAN.md section 6.
This file will be rewritten in Chunk 10 with exact files, shapes, rules and known issues.

## What exists now
- Repo layout per HANDOFF_PLAN.md section 5; `configs/config.yaml` holds seeds, paths, model names and grids.
- `src/crisismmd/config.py` (load config, absolute paths) and `utils.py` (seed, SHA-256, JSON IO) are implemented; other modules are placeholders until their chunk.
- `DECISIONS.md` has D01-D22.
- `requirements-core.txt` runs everything except neural feature extraction (Colab only).

## How to run
- `pip install -r requirements-core.txt` then `python3 -m pytest -q tests` (4 tests pass).

## Known issues / constraints
- Sandbox: 1 CPU, ~3 GB RAM, no GPU, `huggingface.co` unreachable (D22). Real features need the Colab run.
- CrisisMMD approval from the instructor is a user action (HANDOFF_PLAN.md section 12).
