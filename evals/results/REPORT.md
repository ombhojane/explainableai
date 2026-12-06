# Eval report: agent fixes on explainableai

Run 6 Dec 2026. 10 tasks from real bugs (#99, #100, #146–#153), base commit `25686ec`, hidden
tests per task, a fresh single-commit copy of the repo per trial. 50 trials in all.
`python evals/run.py validate`: all 10 tasks fail at base and pass with their reference fix.

## What it says

1. **Every arm fixed every task.** 50 of 50 trials pass the hidden tests, none broke a test that
   passed before, and in every trial the agent's own new test fails on the unfixed code. On these
   10 bugs the eval cannot tell Opus, Sonnet and Haiku 5.5 apart. That is a finding about the
   tasks, not a claim that the models are equal: the bugs are small and well described. The next
   tasks need to be harder (multi-file, vaguer reports, bugs without a clean repro).
2. **The differences are in the review, not the score.**
   - **Haiku 5.5** was fastest (median 257 s) and passed everything, but its SHAP fix (xai-006)
     ran KernelExplainer over every row: correct, slow on real data, and it left the same bug in
     a second code path the tests didn't reach. It also wrote plot images into the repo (xai-005).
     I would not merge that SHAP patch as is.
   - **Sonnet and Opus** patches were close to what I'd merge. Opus t1 patches were merged into
     the fix PR, one commit per issue, with one change found while merging (NumPy test data in
     `analyze`).
3. **AGENTS.md changes how agents fix, not whether they do.** Without it, Opus still solved
   10/10, but the median code diff was 15 lines instead of 37. On #100 (errors swallowed) it kept
   the `try/except` and added a `raise` (4 lines) instead of removing the wrapper (77 lines).
   Smaller diff, same tests passing, but the pattern that caused the bug stays in the code.
   AGENTS.md says "never swallow errors", and the agents follow it. Keep it, and expect larger
   diffs that touch code next to the bug.
4. **Housekeeping fails before correctness does.** 4 of 50 trials left stray files (a pytest
   log, `.out.txt`, plot PNGs, a `.new` copy of a test file). The CI path should drop anything
   that isn't source, tests or docs from the patch.

## How to read the numbers

- **95% CI** is a Wilson interval. With 10 trials, 10/10 still only says the true rate is
  probably above 72%.
- **Opus has two trials per task** (pass^2 = 10/10). The other arms have one, so pass^k equals
  the resolved rate there.
- **Tokens** are as reported by the agent runtime for the whole trial. No dollar cost: these
  runs went through Claude Code subagents, not metered API calls.
- **Time** is wall time per trial. Trials ran several at a time, so time depends on load. Treat
  it as rough. Haiku's slowest trial (1019 s) is an outlier.
- **Lines** count only `explainableai/*.py` (code) and `tests/*.py` (tests), added plus removed.
  Stray files don't count.
- **Own test fails at base** is a STING-style check: the agent's new tests are copied onto the
  unfixed code and run. A regression test that passes there proves nothing.

Reproduce: `python evals/run.py report evals/results/results.jsonl`. Each task's reference fix is
`evals/tasks/<id>/reference.patch` (the Opus trial-1 patch).

---

| condition | trials | resolved | 95% CI | broke a passing test | own test fails at base | stray files | median lines (code / tests) | median tokens | median time |
|---|---|---|---|---|---|---|---|---|---|
| haiku | 10 | 10/10 | 72%–100% | 0 | 10/10 | 1 | 32 / 22 | 74,767 | 257s |
| opus | 20 | 20/20 | 84%–100% | 0 | 20/20 | 2 | 37 / 21 | 76,785 | 379s |
| opus-no-agents-md | 10 | 10/10 | 72%–100% | 0 | 10/10 | 0 | 15 / 20 | 72,859 | 403s |
| sonnet | 10 | 10/10 | 72%–100% | 0 | 10/10 | 1 | 36 / 17 | 72,348 | 377s |

Stray files: files outside `explainableai/`, `tests/`, `docs/` and `*.md` that the agent left in the repo (scratch scripts, logs, backups).

## haiku

- Trials resolved: **10/10 = 100%** (95% Wilson interval 72%–100%)
- Tasks solved in every trial (pass^k): **10/10**; in at least one (pass@k): 10/10
- Tokens per trial: mean 76,199; per resolved trial 76,199
- Wall time per trial: median 257s
- Agent's own new test fails on the unfixed code: 10/10 trials that touched tests
- Trials that broke a previously passing test: 0/10

| task | source | resolved | broke other tests | regression test fails at base | mean lines (code / tests) | files |
|---|---|---|---|---|---|---|
| xai-001 | real: GitHub issue #99 (README call fails) | 1/1 | 0 | 1/1 | 32 / 33 | explainableai/core.py |
| xai-002 | real: GitHub issue #100 (errors swallowed) | 1/1 | 0 | 1/1 | 79 / 13 | explainableai/core.py |
| xai-003 | real: found by the README smoke run (input() in library code) | 1/1 | 0 | 1/1 | 39 / 50 | explainableai/core.py |
| xai-004 | real: found by the README smoke run (iris is the README dataset) | 1/1 | 0 | 1/1 | 9 / 20 | explainableai/core.py |
| xai-005 | real: found while mapping hidden failures (cross_validate hard-codes accuracy) | 1/1 | 0 | 1/1 | 12 / 19 | correlation_heatmap.png, explainableai/core.py, explainableai/model_evaluation.py, feature_importance.png, learning_curve.png, lime_explanation.png, partial_dependence.png, shap_summary.png |
| xai-006 | real: found by the honest test suite (xfail SHAP_NON_TREE) | 1/1 | 0 | 1/1 | 51 / 22 | explainableai/feature_analysis.py |
| xai-007 | real: found while reading utils.py | 1/1 | 0 | 1/1 | 9 / 21 | explainableai/utils.py |
| xai-008 | real: found by the honest test suite (rejects_invalid_input passed by accident) | 1/1 | 0 | 1/1 | 54 / 27 | explainableai/core.py |
| xai-009 | real: found while probing input types | 1/1 | 0 | 1/1 | 4 / 18 | explainableai/core.py |
| xai-010 | real: found while probing input types | 1/1 | 0 | 1/1 | 4 / 23 | explainableai/core.py |

## opus

- Trials resolved: **20/20 = 100%** (95% Wilson interval 84%–100%)
- Tasks solved in every trial (pass^k): **10/10**; in at least one (pass@k): 10/10
- Tokens per trial: mean 75,586; per resolved trial 75,586
- Wall time per trial: median 379s
- Agent's own new test fails on the unfixed code: 20/20 trials that touched tests
- Trials that broke a previously passing test: 0/20

| task | source | resolved | broke other tests | regression test fails at base | mean lines (code / tests) | files |
|---|---|---|---|---|---|---|
| xai-001 | real: GitHub issue #99 (README call fails) | 2/2 | 0 | 2/2 | 43 / 40 | explainableai/core.py |
| xai-002 | real: GitHub issue #100 (errors swallowed) | 2/2 | 0 | 2/2 | 78 / 12 | explainableai/core.py |
| xai-003 | real: found by the README smoke run (input() in library code) | 2/2 | 0 | 2/2 | 38 / 46 | docs/api_guide.md, docs/user_guide.md, explainableai/core.py |
| xai-004 | real: found by the README smoke run (iris is the README dataset) | 2/2 | 0 | 2/2 | 10 / 19 | .pytest_run.log, explainableai/core.py |
| xai-005 | real: found while mapping hidden failures (cross_validate hard-codes accuracy) | 2/2 | 0 | 2/2 | 12 / 18 | explainableai/core.py, explainableai/model_evaluation.py |
| xai-006 | real: found by the honest test suite (xfail SHAP_NON_TREE) | 2/2 | 0 | 2/2 | 54 / 28 | explainableai/feature_analysis.py, explainableai/model_interpretability.py |
| xai-007 | real: found while reading utils.py | 2/2 | 0 | 2/2 | 32 / 24 | explainableai/utils.py |
| xai-008 | real: found by the honest test suite (rejects_invalid_input passed by accident) | 2/2 | 0 | 2/2 | 55 / 21 | explainableai/core.py |
| xai-009 | real: found while probing input types | 2/2 | 0 | 2/2 | 4 / 18 | explainableai/core.py |
| xai-010 | real: found while probing input types | 2/2 | 0 | 2/2 | 12 / 18 | explainableai/core.py |

## opus-no-agents-md

- Trials resolved: **10/10 = 100%** (95% Wilson interval 72%–100%)
- Tasks solved in every trial (pass^k): **10/10**; in at least one (pass@k): 10/10
- Tokens per trial: mean 74,002; per resolved trial 74,002
- Wall time per trial: median 403s
- Agent's own new test fails on the unfixed code: 10/10 trials that touched tests
- Trials that broke a previously passing test: 0/10

| task | source | resolved | broke other tests | regression test fails at base | mean lines (code / tests) | files |
|---|---|---|---|---|---|---|
| xai-001 | real: GitHub issue #99 (README call fails) | 1/1 | 0 | 1/1 | 46 / 30 | explainableai/core.py |
| xai-002 | real: GitHub issue #100 (errors swallowed) | 1/1 | 0 | 1/1 | 4 / 11 | explainableai/core.py |
| xai-003 | real: found by the README smoke run (input() in library code) | 1/1 | 0 | 1/1 | 37 / 53 | docs/api_guide.md, docs/user_guide.md, explainableai/core.py |
| xai-004 | real: found by the README smoke run (iris is the README dataset) | 1/1 | 0 | 1/1 | 15 / 18 | explainableai/core.py |
| xai-005 | real: found while mapping hidden failures (cross_validate hard-codes accuracy) | 1/1 | 0 | 1/1 | 9 / 19 | explainableai/core.py, explainableai/model_evaluation.py |
| xai-006 | real: found by the honest test suite (xfail SHAP_NON_TREE) | 1/1 | 0 | 1/1 | 51 / 20 | explainableai/feature_analysis.py, explainableai/model_interpretability.py |
| xai-007 | real: found while reading utils.py | 1/1 | 0 | 1/1 | 9 / 21 | explainableai/utils.py |
| xai-008 | real: found by the honest test suite (rejects_invalid_input passed by accident) | 1/1 | 0 | 1/1 | 58 / 21 | explainableai/core.py |
| xai-009 | real: found while probing input types | 1/1 | 0 | 1/1 | 4 / 10 | explainableai/core.py |
| xai-010 | real: found while probing input types | 1/1 | 0 | 1/1 | 8 / 15 | explainableai/core.py |

## sonnet

- Trials resolved: **10/10 = 100%** (95% Wilson interval 72%–100%)
- Tasks solved in every trial (pass^k): **10/10**; in at least one (pass@k): 10/10
- Tokens per trial: mean 71,013; per resolved trial 71,013
- Wall time per trial: median 377s
- Agent's own new test fails on the unfixed code: 10/10 trials that touched tests
- Trials that broke a previously passing test: 0/10

| task | source | resolved | broke other tests | regression test fails at base | mean lines (code / tests) | files |
|---|---|---|---|---|---|---|
| xai-001 | real: GitHub issue #99 (README call fails) | 1/1 | 0 | 1/1 | 36 / 14 | explainableai/core.py |
| xai-002 | real: GitHub issue #100 (errors swallowed) | 1/1 | 0 | 1/1 | 79 / 17 | explainableai/core.py |
| xai-003 | real: found by the README smoke run (input() in library code) | 1/1 | 0 | 1/1 | 40 / 17 | explainableai/core.py |
| xai-004 | real: found by the README smoke run (iris is the README dataset) | 1/1 | 0 | 1/1 | 8 / 14 | explainableai/core.py |
| xai-005 | real: found while mapping hidden failures (cross_validate hard-codes accuracy) | 1/1 | 0 | 1/1 | 16 / 18 | .out.txt, explainableai/core.py, explainableai/model_evaluation.py |
| xai-006 | real: found by the honest test suite (xfail SHAP_NON_TREE) | 1/1 | 0 | 1/1 | 62 / 9 | explainableai/feature_analysis.py |
| xai-007 | real: found while reading utils.py | 1/1 | 0 | 1/1 | 31 / 18 | explainableai/utils.py |
| xai-008 | real: found by the honest test suite (rejects_invalid_input passed by accident) | 1/1 | 0 | 1/1 | 55 / 19 | explainableai/core.py |
| xai-009 | real: found while probing input types | 1/1 | 0 | 1/1 | 4 / 10 | explainableai/core.py |
| xai-010 | real: found while probing input types | 1/1 | 0 | 1/1 | 11 / 17 | explainableai/core.py |
