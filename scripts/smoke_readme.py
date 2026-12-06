"""Run the README quick start the way a new user would, one step at a time.

Each step is recorded as ok / fail with the error, so one broken step does not hide
the ones after it. Runs without a GOOGLE_API_KEY and without a terminal, like CI.

Usage: python scripts/smoke_readme.py [--out result.json]
"""
import argparse
import io
import json
import os
import signal
import sys
import tempfile
import time
import traceback
import warnings

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

steps = []
STEP_TIMEOUT = int(os.environ.get("SMOKE_STEP_TIMEOUT", "300"))


class StepTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise StepTimeout(f"step took longer than {STEP_TIMEOUT}s (hung?)")


def step(name):
    def wrap(fn):
        t0 = time.time()
        rec = {"step": name}
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(STEP_TIMEOUT)
        try:
            detail = fn()
            rec.update(ok=True, detail=detail)
        except BaseException as e:  # noqa: BLE001 - we want SystemExit/EOFError too
            rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:400],
                       where=traceback.format_exc().strip().splitlines()[-3:])
        finally:
            signal.alarm(0)
        rec["secs"] = round(time.time() - t0, 2)
        steps.append(rec)
        return rec["ok"]
    return wrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()

    os.chdir(tempfile.mkdtemp(prefix="xai-smoke-"))  # the library writes PNGs to cwd
    ctx = {}

    @step("import")
    def _():
        import explainableai
        from explainableai import XAIWrapper  # noqa: F401
        ctx["mod"] = explainableai
        return getattr(explainableai, "__version__", None)

    @step("construct XAIWrapper()")
    def _():
        from explainableai import XAIWrapper
        ctx["xai"] = XAIWrapper()

    @step("fit (README)")
    def _():
        from sklearn.datasets import load_iris
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        X, y = load_iris(return_X_y=True, as_frame=True)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        ctx.update(X_test=X_test, y_test=y_test)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        ret = ctx["xai"].fit(model, X_train, y_train)
        if ret is None:
            raise AssertionError("fit() returned None (it swallows its own exceptions)")
        if ctx["xai"].model is None:
            raise AssertionError("fit() finished but no model was selected")

    @step("analyze(X_test, y_test) (README)")
    def _():
        res = ctx["xai"].analyze(ctx["X_test"], ctx["y_test"])
        ctx["results"] = res
        return sorted(res)

    @step("results['llm_explanation'] present; None without a key")
    def _():
        res = ctx.get("results")
        if res is None:
            raise AssertionError("no results from the previous step")
        if "llm_explanation" not in res:
            raise AssertionError("no llm_explanation key")
        exp = res["llm_explanation"]
        if os.environ.get("GOOGLE_API_KEY"):
            if not isinstance(exp, str) or not exp.strip():
                raise AssertionError(f"llm_explanation is {exp!r:.80}")
        elif exp is not None and not isinstance(exp, str):
            raise AssertionError(f"llm_explanation is {exp!r:.80}")

    @step("generate_report (README, no terminal)")
    def _():
        sys.stdin = io.StringIO("")  # CI and scripts have no one to answer prompts
        ctx["xai"].generate_report("iris_analysis.pdf")
        if not os.path.exists("iris_analysis.pdf") or os.path.getsize("iris_analysis.pdf") == 0:
            raise AssertionError("no PDF written")

    @step("predict(X_test)")
    def _():
        out = ctx["xai"].predict(ctx["X_test"])
        if out is None:
            raise AssertionError("predict() returned None (it swallows its own exceptions)")

    ok = sum(s["ok"] for s in steps)
    summary = {"python": sys.version.split()[0], "passed": ok, "total": len(steps), "steps": steps}
    try:
        from importlib.metadata import version
        summary["versions"] = {p: version(p) for p in
                               ["explainableai", "numpy", "pandas", "scikit-learn", "shap",
                                "lime", "google-generativeai", "dask", "xgboost"]
                               if _has(p)}
    except Exception:
        pass
    text = json.dumps(summary, indent=2, default=str)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    print(text)


def _has(pkg):
    from importlib.metadata import PackageNotFoundError, version
    try:
        version(pkg)
        return True
    except PackageNotFoundError:
        return False


if __name__ == "__main__":
    main()
