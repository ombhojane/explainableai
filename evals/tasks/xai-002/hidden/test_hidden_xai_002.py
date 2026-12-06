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


def test_fit_raises_on_mismatched_lengths():
    X, y = binary()
    with pytest.raises(ValueError):
        XAIWrapper().fit(rf(), X, y.iloc[:10])


def test_fit_returns_self_on_success():
    X, y = binary()
    xai = XAIWrapper()
    assert xai.fit(rf(), X, y) is xai


def test_analyze_before_fit_says_call_fit():
    with pytest.raises(ValueError, match=r"(?i)fit"):
        XAIWrapper().analyze()
