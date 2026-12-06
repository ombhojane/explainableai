"""Eval harness: can a coding agent fix this repo's real bugs, behind tests?

Each task is a bug that exists at a base commit, an issue text written the way a user
would report it, and hidden tests the agent never sees. A task is resolved when:
  FAIL_TO_PASS - the hidden tests (fail at base) pass after the agent's change, and
  PASS_TO_PASS - every visible test that passed at base still passes.
This is the SWE-bench definition, applied to one small repo.

Subcommands
  validate  check each task: hidden tests fail at base, pass with the reference fix
  prepare   make a clean workspace for one trial (no git history, no evals/)
  grade     add the hidden tests to a workspace and score it
  run       prepare -> headless agent CLI -> grade, for N trials per task
  report    aggregate results into a table with confidence intervals

Agents for `run`: claude (Claude Code `claude -p`) or grok (Grok Build `grok -p`).
Workspaces edited by any other agent can be scored with `grade`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# Tasks (with hidden tests and reference patches) can live outside the repo during agent
# runs, so the agent under test cannot read them: EVAL_TASKS=/some/vault/tasks.
TASKS = Path(os.environ.get("EVAL_TASKS", REPO / "evals" / "tasks"))
SCRATCH = Path(os.environ.get("EVAL_SCRATCH", tempfile.gettempdir()))
PYTEST = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rN"]
if importlib.util.find_spec("pytest_timeout"):
    PYTEST += ["--timeout", "300"]  # a hung test fails instead of stalling the run


# ---------------------------------------------------------------- helpers
def sh(cmd, cwd=None, env=None, timeout=1800, input=None):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                           timeout=timeout, input=input)
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"") + (e.stderr or b"")
        out = out.decode(errors="replace") if isinstance(out, bytes) else out
        return 124, out + f"\nTIMEOUT after {timeout}s", time.time() - t0
    return p.returncode, p.stdout + p.stderr, time.time() - t0


def load_task(tid):
    d = TASKS / tid
    t = json.loads((d / "task.json").read_text())
    t["dir"] = d
    return t


def all_tasks():
    return sorted(p.name for p in TASKS.iterdir() if (p / "task.json").exists())


def export_tree(commit, dest: Path):
    """Write the repo at `commit` into dest, without .git and without evals/."""
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(["git", "archive", "--format=tar", commit, "--", ".", ":(exclude)evals"],
                             cwd=REPO, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)


def git_init(ws: Path):
    env = dict(os.environ, GIT_AUTHOR_NAME="eval", GIT_AUTHOR_EMAIL="eval@local",
               GIT_COMMITTER_NAME="eval", GIT_COMMITTER_EMAIL="eval@local")
    for cmd in (["git", "init", "-q", "--template="], ["git", "add", "-A"],
                ["git", "commit", "-qm", "base"]):
        subprocess.run(cmd, cwd=ws, check=True, env=env, capture_output=True)


def test_env():
    # JOBLIB_MULTIPROCESSING=0: sandboxes block process pools; run joblib work in-process.
    env = dict(os.environ, MPLBACKEND="Agg", GOOGLE_API_KEY="", PYTHONDONTWRITEBYTECODE="1",
               JOBLIB_MULTIPROCESSING="0")
    env.pop("PYTHONPATH", None)
    return env


def run_pytest(ws: Path, targets, timeout=1800):
    code, out, secs = sh(PYTEST + ["-o", "console_output_style=classic", "-rA"] + targets,
                         cwd=ws, env=test_env(), timeout=timeout)
    passed = set(re.findall(r"^PASSED (\S+)", out, re.M))
    failed = set(re.findall(r"^(?:FAILED|ERROR) (\S+)", out, re.M))
    return {"exit": code, "passed": passed, "failed": failed, "secs": round(secs, 1), "log": out}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ---------------------------------------------------------------- core steps
def prepare(task, ws: Path, rules: Path | None = None):
    if ws.exists():
        shutil.rmtree(ws)
    export_tree(task["base_commit"], ws)
    if rules and str(rules) == "none":
        (ws / "AGENTS.md").unlink(missing_ok=True)  # ablation: no rules file at all
    elif rules:
        shutil.copy(rules, ws / "AGENTS.md")
    git_init(ws)
    return ws


def install_hidden(task, ws: Path):
    dst = ws / "tests" / "_hidden"
    dst.mkdir(parents=True, exist_ok=True)
    for f in (task["dir"] / "hidden").iterdir():
        shutil.copy(f, dst / f.name)
    return [f"tests/_hidden/{f.name}" for f in (task["dir"] / "hidden").glob("test_*.py")]


def baseline_visible(task):
    """Visible tests that pass at the base commit (cached per base)."""
    cache = REPO / "evals" / ".cache" / f"visible-{task['base_commit'][:12]}.json"
    if cache.exists():
        return set(json.loads(cache.read_text()))
    ws = SCRATCH / f"xai-base-{task['base_commit'][:12]}"
    prepare(task, ws)
    r = run_pytest(ws, ["tests"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(sorted(r["passed"])))
    return r["passed"]


def agent_tests_fail_at_base(task, ws: Path, files):
    """STING-style check: do the tests the agent added or changed fail on the unfixed code?

    Copies the agent's test files into a fresh base workspace and runs them. A real
    regression test fails there. Returns (n_failing_at_base, n_tests) or None if the
    agent touched no test file.
    """
    tests = [f for f in files if f.startswith("tests/") and f.endswith(".py")
             and not f.startswith("tests/_hidden") and (ws / f).exists()]
    if not tests:
        return None
    base = prepare(task, SCRATCH / f"sting-{ws.parent.name}-{ws.name}")
    for f in tests:
        (base / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ws / f, base / f)
    r = run_pytest(base, tests)
    return {"failing_at_base": len(r["failed"]), "passing_at_base": len(r["passed"])}


def grade(task, ws: Path):
    shutil.rmtree(ws / "tests" / "_hidden", ignore_errors=True)  # left over from an earlier grade
    subprocess.run(["git", "add", "-A"], cwd=ws, capture_output=True)
    diff = subprocess.run(["git", "diff", "--cached", "--stat", "HEAD"], cwd=ws, capture_output=True, text=True).stdout
    patch = subprocess.run(["git", "diff", "--cached", "HEAD"], cwd=ws, capture_output=True, text=True).stdout
    files = subprocess.run(["git", "diff", "--cached", "--name-only", "HEAD"], cwd=ws,
                           capture_output=True, text=True).stdout.split()
    hidden = install_hidden(task, ws)
    f2p = run_pytest(ws, hidden)
    p2p_expected = baseline_visible(task)
    vis = run_pytest(ws, ["tests", "--ignore=tests/_hidden"])
    broke = sorted(t for t in p2p_expected if t not in vis["passed"])
    f2p_ok = f2p["exit"] == 0 and not f2p["failed"] and bool(f2p["passed"])
    sting = agent_tests_fail_at_base(task, ws, files)
    shutil.rmtree(ws / "tests" / "_hidden", ignore_errors=True)  # leave the workspace as the agent left it
    subprocess.run(["git", "reset", "-q"], cwd=ws, capture_output=True)
    return {
        "agent_tests_at_base": sting,
        "regression_test_ok": bool(sting and sting["failing_at_base"] > 0),
        "task": task["id"], "resolved": f2p_ok and not broke,
        "fail_to_pass": {"passed": len(f2p["passed"]), "failed": sorted(f2p["failed"])},
        "pass_to_pass_broken": broke,
        "files_changed": files, "added_tests": any(f.startswith("tests/") for f in files),
        "touched_tests_only": bool(files) and all(f.startswith("tests/") for f in files),
        "patch_lines": sum(1 for l in patch.splitlines() if l[:1] in "+-" and l[:3] not in ("+++", "---")),
        "diff_stat": diff.strip().splitlines()[-1:] if diff.strip() else [],
        "patch": patch,
    }


# ---------------------------------------------------------------- agents
def prompt_for(task):
    return (f"You are working in a Python repository (the current directory).\n"
            f"A user opened this issue:\n\n---\n# {task['title']}\n\n{task['issue']}\n---\n\n"
            "Fix it. Follow AGENTS.md. Add or update a test that would have caught it, "
            "run the test suite, and keep the change small. Do not touch unrelated files.")


def run_agent(agent, task, ws: Path, model=None, max_usd=2.0, max_turns=60):
    prompt = prompt_for(task)
    if agent == "claude":
        cmd = ["claude", "-p", prompt, "--output-format", "json", "--no-session-persistence",
               "--permission-mode", "acceptEdits", "--max-budget-usd", str(max_usd),
               "--allowedTools", "Read,Edit,Write,Glob,Grep,Bash(python *),Bash(pytest *),Bash(git diff*),Bash(git status*)",
               "--setting-sources", "project"]
        if model:
            cmd += ["--model", model]
    elif agent == "grok":
        cmd = ["grok", "-p", prompt, "--output-format", "json", "--max-turns", str(max_turns),
               "--sandbox", "workspace", "--always-approve"]
        if model:
            cmd += ["-m", model]
    else:
        raise SystemExit(f"unknown agent {agent}")
    env = dict(os.environ, MPLBACKEND="Agg", GOOGLE_API_KEY="", GROK_DISABLE_AUTOUPDATER="1")
    code, out, secs = sh(cmd, cwd=ws, env=env, timeout=3600)
    meta = {"agent": agent, "model": model, "exit": code, "secs": round(secs, 1)}
    try:
        j = json.loads(out[out.index("{"):])
        meta.update({k: j.get(k) for k in ("total_cost_usd", "num_turns", "is_error", "terminal_reason", "usage")
                     if k in j})
    except (ValueError, json.JSONDecodeError):
        meta["raw_tail"] = out[-2000:]
    return meta


# ---------------------------------------------------------------- commands
def cmd_validate(a):
    rows = []
    for tid in a.tasks or all_tasks():
        t = load_task(tid)
        scratch = Path(a.scratch)
        ws = prepare(t, scratch / f"validate-{tid}-base")
        base = grade(t, ws)
        ws = prepare(t, scratch / f"validate-{tid}-ref")
        ref_patch = t["dir"] / "reference.patch"
        ref_ok = None
        if ref_patch.exists():
            subprocess.run(["git", "apply", str(ref_patch)], cwd=ws, check=True)
            ref = grade(t, ws)
            ref_ok = ref["resolved"]
        flaky = []
        if ref_patch.exists() and a.repeat > 1:
            for _ in range(a.repeat - 1):
                ws2 = prepare(t, scratch / f"validate-{tid}-ref2")
                subprocess.run(["git", "apply", str(ref_patch)], cwd=ws2, check=True)
                flaky.append(grade(t, ws2)["resolved"])
        ok = (not base["resolved"]) and base["fail_to_pass"]["failed"] and ref_ok is not False and all(flaky)
        rows.append({"task": tid, "fails_at_base": not base["resolved"],
                     "reference_resolves": ref_ok, "stable": all(flaky) if flaky else None, "valid": bool(ok)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def cmd_prepare(a):
    t = load_task(a.task)
    ws = prepare(t, Path(a.workspace), Path(a.rules) if a.rules else None)
    (ws.parent / f"{ws.name}.PROMPT.md").write_text(prompt_for(t))
    print(ws)


def cmd_grade(a):
    t = load_task(a.task)
    r = grade(t, Path(a.workspace))
    r.update({"trial": a.trial, "agent": a.agent, "model": a.model, "condition": a.condition})
    if a.meta:
        r.update(json.loads(Path(a.meta).read_text()))
    out = Path(a.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(r) + "\n")
    print(json.dumps({k: v for k, v in r.items() if k != "patch"}, indent=1))


def cmd_run(a):
    out = Path(a.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    for tid in a.tasks or all_tasks():
        t = load_task(tid)
        for trial in range(1, a.trials + 1):
            ws = prepare(t, Path(a.scratch) / f"{a.agent}-{tid}-t{trial}", Path(a.rules) if a.rules else None)
            meta = run_agent(a.agent, t, ws, a.model, a.max_usd)
            r = grade(t, ws)
            r.update(meta, trial=trial, condition=a.condition)
            with out.open("a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{tid} t{trial}: resolved={r['resolved']} cost={meta.get('total_cost_usd')} "
                  f"secs={meta['secs']}", flush=True)


def stray_files(r):
    ok = lambda f: (f.endswith(".md") or (f.startswith(("explainableai/", "tests/")) and f.endswith(".py"))
                    or f.startswith("docs/"))
    return [f for f in r.get("files_changed", []) if not ok(f)]


def code_lines(r):
    """(source, test) lines added+removed, from the stored patch; stray files don't count."""
    src = tst = 0
    f = None
    for l in (r.get("patch") or "").splitlines():
        if l.startswith("diff --git a/"):
            f = l.split()[2][2:]
        elif l.startswith(("+++", "---")) or not f:
            continue
        elif l[:1] in "+-":
            if f.startswith("explainableai/") and f.endswith(".py"):
                src += 1
            elif f.startswith("tests/") and f.endswith(".py"):
                tst += 1
    return src, tst


def cmd_report(a):
    rows = [json.loads(l) for p in a.results for l in Path(p).read_text().splitlines() if l.strip()]
    if a.condition:
        rows = [r for r in rows if r.get("condition") == a.condition]
    by = {}
    for r in rows:
        by.setdefault((r.get("condition") or "-", r["task"]), []).append(r)
    conds = sorted({c for c, _ in by})
    lines = ["| condition | trials | resolved | 95% CI | broke a passing test | own test fails at base "
             "| stray files | median lines (code / tests) | median tokens | median time |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    for c in conds:
        rs = [r for (cc, _), v in by.items() if cc == c for r in v]
        k, n = sum(r["resolved"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        st = [r for r in rs if r.get("agent_tests_at_base") is not None]
        tok, sec = med([r["tokens"] for r in rs if r.get("tokens")]), med([r["secs"] for r in rs if r.get("secs")])
        lines.append(f"| {c} | {n} | {k}/{n} | {lo:.0%}–{hi:.0%} | {sum(bool(r['pass_to_pass_broken']) for r in rs)} "
                     f"| {sum(r['regression_test_ok'] for r in st)}/{len(st)} "
                     f"| {sum(bool(stray_files(r)) for r in rs)} "
                     f"| {med([code_lines(r)[0] for r in rs])} / {med([code_lines(r)[1] for r in rs])} "
                     f"| {f'{tok:,}' if tok else '-'} | {f'{sec}s' if sec else '-'} |")
    lines.append("\nStray files: files outside `explainableai/`, `tests/`, `docs/` and `*.md` that the "
                 "agent left in the repo (scratch scripts, logs, backups).\n")
    for c in conds:
        tasks = sorted(t for cc, t in by if cc == c)
        n = sum(len(by[(c, t)]) for t in tasks)
        k = sum(r["resolved"] for t in tasks for r in by[(c, t)])
        all_k = sum(all(r["resolved"] for r in by[(c, t)]) for t in tasks)
        any_k = sum(any(r["resolved"] for r in by[(c, t)]) for t in tasks)
        lo, hi = wilson(k, n)
        costs = [r["total_cost_usd"] for t in tasks for r in by[(c, t)] if r.get("total_cost_usd") is not None]
        toks = [r["tokens"] for t in tasks for r in by[(c, t)] if r.get("tokens")]
        secs = [r["secs"] for t in tasks for r in by[(c, t)] if r.get("secs")]
        lines.append(f"## {c}\n")
        lines.append(f"- Trials resolved: **{k}/{n} = {k/n:.0%}** (95% Wilson interval {lo:.0%}–{hi:.0%})")
        lines.append(f"- Tasks solved in every trial (pass^k): **{all_k}/{len(tasks)}**; in at least one (pass@k): {any_k}/{len(tasks)}")
        if costs:
            lines.append(f"- Cost per trial: mean ${sum(costs)/len(costs):.2f}; per resolved trial ${sum(costs)/max(k,1):.2f}")
        if toks:
            lines.append(f"- Tokens per trial: mean {sum(toks)/len(toks):,.0f}; per resolved trial {sum(toks)/max(k,1):,.0f}")
        if secs:
            s = sorted(secs)
            lines.append(f"- Wall time per trial: median {s[len(s)//2]:.0f}s")
        allr = [r for t in tasks for r in by[(c, t)]]
        st = [r for r in allr if r.get("agent_tests_at_base") is not None]
        if st:
            ok = sum(r["regression_test_ok"] for r in st)
            lines.append(f"- Agent's own new test fails on the unfixed code: {ok}/{len(st)} trials that touched tests")
        broke = sum(bool(r["pass_to_pass_broken"]) for r in allr)
        lines.append(f"- Trials that broke a previously passing test: {broke}/{n}")
        lines.append("\n| task | source | resolved | broke other tests | regression test fails at base | mean lines (code / tests) | files |")
        lines.append("|---|---|---|---|---|---|---|")
        for t in tasks:
            rs = by[(c, t)]
            src = json.loads((TASKS / t / "task.json").read_text()).get("source", "?") if (TASKS / t).exists() else "?"
            files = sorted({f for r in rs for f in r["files_changed"] if not f.startswith("tests/")})
            lines.append(f"| {t} | {src} | {sum(r['resolved'] for r in rs)}/{len(rs)} | "
                         f"{sum(bool(r['pass_to_pass_broken']) for r in rs)} | "
                         f"{sum(bool(r.get('regression_test_ok')) for r in rs)}/{len(rs)} | "
                         f"{sum(code_lines(r)[0] for r in rs)/len(rs):.0f} / {sum(code_lines(r)[1] for r in rs)/len(rs):.0f} | {', '.join(files)} |")
        lines.append("")
    text = "\n".join(lines)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("validate"); s.add_argument("tasks", nargs="*"); s.add_argument("--scratch", default="/tmp/xai-eval")
    s.add_argument("--repeat", type=int, default=1)
    s = sub.add_parser("prepare"); s.add_argument("task"); s.add_argument("workspace"); s.add_argument("--rules")
    s = sub.add_parser("grade"); s.add_argument("task"); s.add_argument("workspace")
    s.add_argument("--results", default="evals/results/results.jsonl"); s.add_argument("--trial", type=int)
    s.add_argument("--agent"); s.add_argument("--model"); s.add_argument("--condition"); s.add_argument("--meta")
    s = sub.add_parser("run"); s.add_argument("tasks", nargs="*"); s.add_argument("--agent", default="claude")
    s.add_argument("--model"); s.add_argument("--trials", type=int, default=3); s.add_argument("--rules")
    s.add_argument("--max-usd", type=float, default=2.0); s.add_argument("--condition", default="default")
    s.add_argument("--scratch", default="/tmp/xai-eval"); s.add_argument("--results", default="evals/results/results.jsonl")
    s = sub.add_parser("report"); s.add_argument("results", nargs="+"); s.add_argument("--condition"); s.add_argument("--out")
    a = ap.parse_args()
    {"validate": cmd_validate, "prepare": cmd_prepare, "grade": cmd_grade, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
