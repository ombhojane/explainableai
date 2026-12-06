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


from sklearn.metrics import accuracy_score


def _fitted():
    X, y = binary(300)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1)
    xai = XAIWrapper()
    xai.fit(rf(), Xtr, ytr)
    return xai, Xte, yte


def test_analyze_accepts_test_data_like_readme():
    xai, Xte, yte = _fitted()
    results = xai.analyze(Xte, yte)
    assert "model_performance" in results


def test_model_performance_is_on_given_data():
    xai, Xte, yte = _fitted()
    results = xai.analyze(Xte, yte)
    expected = accuracy_score(yte, xai.predict(Xte)[0])
    assert results["model_performance"]["accuracy"] == pytest.approx(expected)
    assert results["model_performance"]["accuracy"] < 1.0  # training accuracy of a forest is 1.0


def test_analyze_without_data_still_works():
    xai, _, _ = _fitted()
    results = xai.analyze()
    assert results["model_performance"]["accuracy"] == pytest.approx(1.0)


def test_batch_size_keyword_still_works():
    xai, _, _ = _fitted()
    results = xai.analyze(batch_size=70)
    assert "accuracy" in results["model_performance"]
