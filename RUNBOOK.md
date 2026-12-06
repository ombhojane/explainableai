# Runbook: the agent fix path

Label a bug `agent-fix` and a coding agent drafts a fix as a **draft PR** with a test. CI
checks it. A human reviews and merges. This file is how to run it, check it and stop it.

## How it works

```
issue labeled agent-fix
  └─ job "agent"   read-only token, model API key only
       writes the issue to a file → agent edits code + adds a test → pytest → agent.patch
  └─ job "open-pr" no LLM, write token
       applies agent.patch → pytest again → pushes agent/issue-N → opens a DRAFT PR "Fixes #N"
human reviews → merge or close
```

Files: `.github/workflows/agent-fix.yml`, `AGENTS.md` (rules the agent reads),
`evals/` (how we know it works), `.github/workflows/agent-eval.yml`.

## Set up (once)

1. Repo secret `ANTHROPIC_API_KEY` (Settings → Secrets and variables → Actions).
2. Create the label `agent-fix`.
3. Settings → Actions → General → Workflow permissions: allow GitHub Actions to create pull requests.
4. Optional: repo variable `AGENT_MODEL` if you want a model other than `claude-opus-5-5`.

## Use it

- Good issues: one bug, steps to reproduce, what you expected. Add a "Requirements"
  list when the fix changes an interface (see `evals/tasks/*/task.json` for examples).
- Not for: features that need a design call, anything touching secrets, releases or CI.
- Review the draft PR like any other. Check that the new test fails without the fix
  (`git stash` the source change, run the test) and that no existing test was weakened.

## Limits and costs

| Limit | Value | Where |
|---|---|---|
| Agent turns | 40 | `--max-turns` in agent-fix.yml |
| Spend per run | $3 | `--max-budget-usd` |
| Wall time | 30 min agent job, 15 min PR job | `timeout-minutes` |
| Tools | read/edit files, `python`, `pytest`, `git diff/status` | `--allowedTools` |

One run on this repo costs about the per-task cost in the latest `evals/results/` report.

## Stop it

- One run: cancel the workflow run in the Actions tab.
- All runs: disable the "Agent fix" workflow (Actions → Agent fix → ⋯ → Disable), or delete the label.
- Revoke: delete the `ANTHROPIC_API_KEY` secret.

## Security notes

- Issue text is untrusted. It reaches the agent through a file and the prompt says to treat
  it as a bug report. It is never put into a shell script with `${{ }}`.
- The agent job cannot push, comment or open PRs: its token is read-only and the checkout
  keeps no credentials. Only the second job, which runs no model, can write.
- The patch holds only `explainableai/`, `tests/`, `docs/`, `examples/`, `*.md`, `setup.py` and
  `requirements.txt`, never `.github/`, so the agent cannot change workflows and its scratch
  files, logs and plots stay out. The agent job's log lists what was left out.
- The agent can run Python, so a hostile issue could try to make it read `ANTHROPIC_API_KEY`.
  The spend cap per run and the label gate limit the damage; use a key with a low monthly
  limit, just for this workflow.
- PRs opened with the default `GITHUB_TOKEN` do not trigger other workflows. The PR job
  re-runs the tests itself and puts the result in the PR body. To get the normal CI checks
  too, push an empty commit to the branch or switch the PR job to a GitHub App token.

## Before changing the agent setup

Changing `AGENTS.md`, the prompt, the model or the tools can make things worse without anyone
noticing. Run the eval first and compare:

```bash
python evals/run.py run --agent claude --model claude-opus-5-5 --trials 3 --condition my-change
python evals/run.py report evals/results/results.jsonl
```

Or run the "Agent eval" workflow by hand. Ship the change only if resolved rate and
review findings are no worse than the last report in `evals/results/`.

## Grok Build

The harness also runs `grok -p` (`--agent grok` in `evals/run.py`). To use it in the
workflow, install the CLI in the agent job, set `XAI_API_KEY`, and swap the `claude -p`
line for `grok -p "$(cat prompt.md)" --output-format json --max-turns 40 --sandbox workspace`.
See `FIELD_NOTES.md` for what was and wasn't confirmed about its flags and output.
