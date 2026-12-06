# Field notes: making a quiet library safe to hand to a coding agent

Notes from one week of setting up an "agent drafts the fix, CI checks it, a human merges" path
on `explainableai`, a small library with no push since Nov 2024 that people still install.
Written for the next person who does this on another repo. What surprised me is listed first.

## 1. The tests were green and could not fail

The suite wrapped every test body in `try/except Exception: log`. Run against today's code,
the original suite reports **15 of 15 passed while 7 of those 15 tests log an error**. An agent
told to "make the tests pass" would have been graded by a suite that cannot say no.

What fixed it: rewrite the tests without the wrappers (`tests/test_xai_wrapper.py`), then mark
the tests that fail for real bugs as `xfail(strict=True)` with the reason. CI is green, the known
bugs are visible, and a fix *has* to remove its marker because a strict xfail that passes fails.

**Pattern:** before anything else, check that the test suite can fail. Count log lines like
"error" during a green run. If the count isn't zero, that's the first job.

## 2. A fresh install was broken in three ways nobody had seen

Found by running the README quick start in a clean environment per Python version
(`scripts/smoke_readme.py`, `scripts/baseline_matrix.py`):

| What | Why | Fix |
|---|---|---|
| `import explainableai` fails | `core.py` imported `dask.dataframe` at the top; current dask needs `pyarrow`, which isn't a dependency. The dask path is never called. | lazy import |
| `analyze()` hangs forever with no `GOOGLE_API_KEY` | the Gemini client retries without end when there's no key and no network | skip the optional LLM step when there's no key |
| PyPI install on Python 3.9 fails at import | `reportlab` needs 3.10+, but `setup.py` says `>=3.7` | `python_requires=">=3.10"` |

The hang matters most for agents: an agent running the suite just stalls until its turn or time
limit. Always run tests under a per-test timeout (`pytest-timeout`) in CI and in the eval.

## 3. The eval

10 real bugs, each a GitHub-style issue with hidden tests (SWE-bench style: fail-to-pass plus
pass-to-pass), base commit `25686ec`. Each trial gets a fresh single-commit copy of the repo
with no git history and no `evals/` folder, so the fix can't be read from history.

- Issue texts are written like a user would, with a repro. Where the fix changes an interface,
  there is a short Requirements list (SWE-bench Pro does the same), so the hidden tests are fair.
- Every task was checked to fail at base. A task only counts as valid once at least one patch,
  ours or an agent's, passes its hidden tests.
- Graded on more than "hidden tests pass": did it break any test that passed before, how many
  files and lines changed, did it touch only tests, and **does the agent's own new test fail on
  the unfixed code?** (a STING-style check: a regression test that passes without the fix proves nothing).
- Passing patches were also read by hand. Tests passing is not the same as a correct patch
  (UTBoost and PatchDiff both show this).

**Results** (`evals/results/REPORT.md`): 50 trials (Opus 5.5 ×2, Sonnet 5.5, Haiku 5.5, and
Opus without AGENTS.md). **All 50 resolved**, none broke a passing test, and every agent-written
regression test failed on the unfixed code. So these 10 tasks are too easy to rank models. The
differences were things only a reader catches: one Haiku patch that passed every test but I
wouldn't merge, and stray files in 4 of 50 trials. Removing AGENTS.md didn't change the score.
It shrank the median code diff from 37 to 15 lines, because without the "never swallow errors"
rule the agent patched around the `try/except` instead of removing it.

**Next:** harder tasks (multi-file, vaguer reports), and the same tasks on Grok Build.

## 4. Things about running agents that cost me time

- **Sandboxes block process pools.** joblib, which scikit-learn uses, fails with
  `[Errno 1] Operation not permitted` inside a macOS sandbox. The library swallows that error, so
  agents saw broken plots and missing results that had nothing to do with their task.
  `JOBLIB_MULTIPROCESSING=0` fixes it, and the suite also ran 4× faster (16 s vs 65 s). It's now
  in AGENTS.md.
- **Agents put scratch files outside the workspace.** One wrote a repro script to `$TMPDIR`.
  Containment instructions in the prompt are not containment. In CI the job is the sandbox.
- **Agents fix the neighbouring bug too.** Told "never swallow errors", most agents also removed
  the `try/except` around the code they were fixing. That's the rule working, but it makes diffs
  bigger and can change behaviour the issue didn't ask about. Reviewers should expect it.
- **Agents leave junk.** `test_utils.py.new`, `.pytest_run.log`, `core_fixed.py.bak`. The report
  counts these as "stray files". In CI the patch step should drop anything that isn't source,
  tests or docs.
- **Passing hidden tests is not enough; read the patch.** One Haiku fix for the SHAP issue passed
  every hidden test by running KernelExplainer over all rows (correct, but seconds per model and
  minutes on real data), and left the same bug in a second code path the tests didn't reach.

## 5. Things the eval found in my own setup

The eval also tests the harness. Three bugs came from my side, not the agents':

- **A flaky "known failure".** The strict xfail for the SHAP bug passed or failed depending on
  pytest's logging flags: pytest's log capture re-raises logging format errors, and the bug *was*
  a logging format error. An agent running `pytest -p no:logging` saw a different suite than CI.
  Fix: assert the outcome (`shap_values is not None`), not "nothing crashed".
- **The grader counted its own files.** It copied hidden tests into the workspace and left them,
  so a second grading run counted them as part of the agent's diff. Pass/fail was right; diff
  size was wrong. Caught because the line counts didn't match the patches.
- **A test that needs a plugin.** An agent-written test asked for `caplog`, which doesn't exist
  under `-p no:logging`. Fine in CI, an error in the other mode. Run the suite both ways.

And one that only a fresh install on every Python finds: on 3.10, the newest `shap` that still
supports it can't read models saved by `xgboost` 3.1+. Pinned `xgboost<3.1` for 3.10 only.

## 6. Merging ten agent fixes into one branch

Each task was solved alone, from the same base. Merging all ten took one commit per issue with
`git apply --3way`. Six applied cleanly. Four conflicted, every time in the same two places:
the `try/except` the agents had each removed, and new tests added at the same spot in the file.
One interaction no single task could catch: the `analyze(X_test, y_test)` fix sent test data
straight to the preprocessor, which broke for NumPy input that another fix had just made work.
Found by reading the merged diff, fixed, and a test added for it. **All 10 issues fixed on one
branch; visible plus hidden tests: 77 of 77 pass, with and without pytest's logging plugin.**

## 7. Security shape of the CI path

The agent reads untrusted issue text and can run code, so it must not hold a write token.
`agent-fix.yml` splits the work into two jobs:

1. **agent**: read-only token, no stored git credentials, the model key only. Writes a patch file.
2. **open-pr**: no model. Applies the patch, runs the tests again, opens a *draft* PR.

Issue text goes into a file through environment variables, never into a shell script with
`${{ }}` (the PromptPwnd / Clinejection class of bugs). `.github/` is excluded from the patch.

## 8. Grok Build: what the docs say and what I could confirm

From docs.grok.com: headless `grok -p "<prompt>" --output-format json`, with `--max-turns`,
`--allow` / `--deny`, `--sandbox workspace|read-only|strict`, `-m`, `--rules`; rules come from
`AGENTS.md` and `.grok/rules/*.md`; CI auth is `XAI_API_KEY`.

**Not documented, so not yet confirmed:** the JSON output fields (tokens, cost), the exit codes for
success, failure and turn limit, whether an API key works without a paid plan, and whether
`--permission-mode dontAsk` (recommended on the enterprise page) exists in the CLI. The harness
supports `--agent grok`, and the same tasks can be run once credits and the CLI are set up.

## 9. Reusable checklist for the next repo

1. Can the tests fail? Count errors logged during a green run.
2. Fresh install of the README example on each supported Python, with a per-step timeout.
3. Write AGENTS.md: how to run tests offline, "reproduce first", "never weaken a test", "never swallow errors".
4. Mark known failures as strict xfail with a reason, and assert outcomes, not "didn't crash".
5. Build 10–20 tasks from real bugs. Hidden tests, fresh no-history workspace, check each fails at base.
6. Run 2–3 trials per task. Report resolved rate with an interval, pass^k, cost and time, regression-test quality, stray files.
7. Read every passing patch once. Run the suite in more than one mode (e.g. with and without `-p no:logging`).
8. Only then wire the label-triggered workflow, with the privilege split.
