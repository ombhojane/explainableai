"""Install explainableai fresh on each Python and record what works.

Two sources per Python:
  pypi  - what `pip install explainableai` gives a new user today
  head  - this checkout, plus its own test suite

For the test suite we also count "hidden failures": tests that wrap their body in
try/except and only log the error, so pytest reports them as passed. We find them by
running with live logging and counting the error lines those tests emit.

Usage: python scripts/baseline_matrix.py --pythons 3.9 3.10 3.11 3.12 3.13 --out baseline/
Needs uv on PATH.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sh(cmd, cwd=None, env=None, timeout=1800):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"") + (e.stderr or b"")
        out = out.decode(errors="replace") if isinstance(out, bytes) else out
        return 124, out + f"\nTIMEOUT after {timeout}s", round(time.time() - t0, 1)
    return p.returncode, p.stdout + p.stderr, round(time.time() - t0, 1)


def run_one(py, source, out_dir, env):
    venv = out_dir / f".venv-{source}-{py}"
    tag = f"{source}-py{py}"
    rec = {"python": py, "source": source}
    code, log, secs = sh(["uv", "venv", "-q", "--python", py, str(venv)], env=env)
    if code:
        rec.update(install_ok=False, install_error=log[-800:])
        return rec
    pyexe = str(venv / "bin" / "python")
    target = ["explainableai"] if source == "pypi" else ["-e", str(REPO), "-r", str(REPO / "requirements.txt"), "pytest"]
    code, log, secs = sh(["uv", "pip", "install", "-q", "--python", pyexe, *target], env=env)
    (out_dir / f"{tag}.install.log").write_text(log)
    rec.update(install_ok=code == 0, install_secs=secs)
    if code:
        rec["install_error"] = log[-1500:]
        return rec

    smoke_json = out_dir / f"{tag}.smoke.json"
    run_env = dict(env, MPLBACKEND="Agg", GOOGLE_API_KEY="")
    code, log, secs = sh([pyexe, str(REPO / "scripts" / "smoke_readme.py"), "--out", str(smoke_json)],
                         cwd=str(out_dir), env=run_env, timeout=900)
    (out_dir / f"{tag}.smoke.log").write_text(log)
    if smoke_json.exists():
        s = json.loads(smoke_json.read_text())
        rec["smoke"] = {"passed": s["passed"], "total": s["total"],
                        "steps": [(x["step"], x["ok"], x.get("error")) for x in s["steps"]],
                        "versions": s.get("versions")}
    else:
        rec["smoke"] = {"crashed": log[-1500:]}

    if source == "head":
        code, log, secs = sh([pyexe, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                              "-o", "log_cli=true", "--log-cli-level=ERROR",
                              "-o", "faulthandler_timeout=300", "tests"],
                             cwd=str(REPO), env=run_env, timeout=1800)
        (out_dir / f"{tag}.pytest.log").write_text(log)
        m = re.search(r"(\d+) passed", log)
        f = re.search(r"(\d+) failed", log)
        e = re.search(r"(\d+) error", log)
        hidden = re.findall(r"An error occurred while testing[^\n]*", log)
        rec["pytest"] = {"exit": code, "passed": int(m.group(1)) if m else 0,
                         "failed": int(f.group(1)) if f else 0, "errors": int(e.group(1)) if e else 0,
                         "hidden_failures": len(hidden), "hidden_examples": sorted(set(h[:160] for h in hidden))[:12],
                         "secs": secs}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pythons", nargs="+", default=["3.9", "3.10", "3.11", "3.12", "3.13"])
    ap.add_argument("--sources", nargs="+", default=["pypi", "head"])
    ap.add_argument("--out", default="baseline")
    args = ap.parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    results = []
    for py in args.pythons:
        for src in args.sources:
            print(f"== {src} on {py}", flush=True)
            r = run_one(py, src, out_dir, env)
            results.append(r)
            print(json.dumps(r, default=str)[:600], flush=True)
            (out_dir / "matrix.json").write_text(json.dumps(results, indent=2, default=str))
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
