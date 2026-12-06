# AGENTS.md

Rules for anyone changing this repo, human or agent. Coding agents (Claude Code, Grok Build, Codex, Cursor) read this file.

## What this is

`explainableai` is a small Python library. `XAIWrapper` fits one or more scikit-learn style models, picks the best, and explains it: metrics, permutation importance, SHAP, LIME, plots, an optional LLM summary (Gemini) and a PDF report. Most code is in `explainableai/core.py`.

## Set up and run tests

```bash
python -m pip install -e . -r requirements.txt pytest
python -m pytest -q
```

- Tests must pass with **no network and no `GOOGLE_API_KEY`**. The LLM summary is optional; code must work without it.
- If process pools are blocked (sandboxes, some CI runners) and you see `[Errno 1] Operation not permitted`, set `JOBLIB_MULTIPROCESSING=0`.
- Use `MPLBACKEND=Agg`. The library writes plots to the working directory, so tests run in a temp dir (see the autouse fixture in `tests/test_xai_wrapper.py`).
- A full run takes about a minute. To run one test: `python -m pytest -q tests/test_xai_wrapper.py::test_fit_selects_a_model`.

## How to fix a bug

1. Reproduce it first. Write a test that fails for the reason in the issue.
2. Make the smallest change that makes that test pass. Fix the cause, not the symptom.
3. Run the whole suite. Nothing that passed before may fail now.
4. Do not weaken, skip or delete an existing test to make it pass.

## Rules for library code

- **Never swallow errors.** Do not wrap a function body in `try/except Exception` that only logs. If something fails, raise a clear error. Optional extras (the LLM summary) may log a warning and return `None`.
- **Never block on input.** No `input()` calls in library code. Choices are function arguments with sensible defaults.
- **Keep the public API.** `XAIWrapper.fit`, `analyze`, `predict`, `explain_prediction`, `generate_report` and `perform_eda` keep working with their current call style. Add keyword arguments rather than changing positional ones. If the README shows a call, that call must work.
- **Support the Python versions in `setup.py`.** Don't use syntax or library features newer than the oldest supported version.
- Follow the style of the file you're editing. No new dependencies without a reason in the PR.

## Don't touch

- `evals/` (the eval harness and its hidden tests).
- `.github/workflows/` unless the issue is about CI.
- Version numbers and release files.

## Pull requests

- Title says what changed. Body has `Fixes #<issue>`, what was wrong, how you fixed it, and how you tested it.
- One issue per PR.
