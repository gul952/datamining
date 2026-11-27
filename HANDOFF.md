# HANDOFF (for Person 2's Claude)

Status: **Phase 1 is in progress.** Chunks 0 and 1 and checkpoint 2A are complete. Checkpoint 2B code is pushed and CI verification is pending. Remaining work is tracked in small checkpoints in `HANDOFF_PLAN.md` section 8 and `PROGRESS.md`.
The final feature and label contract is in `HANDOFF_PLAN.md` section 6. Do not assume the features or baseline artefacts have been produced yet.

## What exists now

- Repository scaffold and configuration; inspect the current tree before relying on any placeholder.
- `src/crisismmd/config.py` and `utils.py` are implemented; other modules may still be placeholders until their checkpoints are completed.
- `docs/01_problem_formulation.md` is complete for the current stage, including a read-aloud problem card.
- `DECISIONS.md` records D01-D24.
- `requirements-core.txt` is intended for lightweight sandbox tests; neural feature extraction dependencies/model weights are Colab-only.
- `HANDOFF_PLAN.md` section 8 is the fine-grained checkpoint plan. The intended workflow is one checkpoint per user prompt, with tests, review, progress update, push, and remote verification before moving on.

## Current working branch and next checkpoint

- Planning-only branch: `planning/fine-grained-workplan`.
- Active implementation branch: `phase1/person1-work` (created from the planning branch); all next checkpoints belong here.
- Instructor approval for CrisisMMD: **user confirmed obtained on 2026-11-27**.
- GitHub App connection: repository push permission was verified on 2026-11-27.
- Completed checkpoint: **2A — repository reconnaissance and data-contract lock**. See `docs/02_data_contract.md`.\n- Current checkpoint: **2B — robust dataset acquisition**. Code, CLI, tests, docs and CI workflow are committed; wait for the GitHub Actions result before marking it DONE or beginning 2C.
- Current CI run: [Phase 1 lightweight tests](https://github.com/gul952/datamining/actions/runs/46055202393). Real Hub acquisition has not been executed from this sandbox.
- Do not begin 2B until 2A is complete and pushed.

## How to run (existing baseline smoke tests)

- `pip install -r requirements-core.txt`
- `python3 -m pytest -q tests`

Re-run these after inspecting the current code; the historical record reports 4 tests passing at Chunk 0, but every continuation must report the current test result, not assume it remains true.

## Constraints and real-data gate

- Sandbox: 1 CPU, ~3 GB RAM, no GPU, and `huggingface.co` is unreachable (D22).
- Synthetic fixtures are for testing code paths only; never report their counts or metrics as CrisisMMD findings.
- Real dataset acquisition, image extraction, neural embeddings, final audit counts, and benchmark metrics need the Colab workflow and must remain pending until the user runs it and the outputs are verified.
- Do not commit raw images, model weights, secrets, or oversized feature files.
- The GitHub App connection can be used for direct repository edits. Colab-side pushes require a token stored only in Colab Secrets; never print, paste, or commit it.
- Keep exact branch names, commit SHAs, test commands/results, and known limitations in each checkpoint's progress/handoff notes.
