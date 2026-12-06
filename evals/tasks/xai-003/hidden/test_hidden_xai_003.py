import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris, make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

from explainableai.core import XAIWrapper


@pytest.fixture(autouse=True)
def _tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def binary(n=200, f=6, seed=0):
    X, y = make_classification(n_samples=n, n_features=f, n_informative=4, random_state=seed)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(f)]), pd.Series(y, name="target")


def rf(seed=0):
    return RandomForestClassifier(n_estimators=20, random_state=seed)


import builtins
import os


@pytest.fixture
def analyzed(monkeypatch):
    def no_input(*a, **k):
        raise AssertionError("generate_report must not call input()")
    monkeypatch.setattr(builtins, "input", no_input)
    X, y = binary()
    xai = XAIWrapper()
    xai.fit(rf(), X, y)
    xai.analyze()
    return xai


def test_report_all_sections_without_prompt(analyzed, tmp_path):
    out = tmp_path / "all.pdf"
    analyzed.generate_report(str(out))
    assert out.exists() and os.path.getsize(out) > 0


def test_report_selected_sections(analyzed, tmp_path):
    out = tmp_path / "some.pdf"
    analyzed.generate_report(filename=str(out), sections=["model_performance", "feature_importance"])
    assert out.exists() and os.path.getsize(out) > 0


def test_report_unknown_section(analyzed, tmp_path):
    with pytest.raises(ValueError):
        analyzed.generate_report(filename=str(tmp_path / "x.pdf"), sections=["not_a_section"])
