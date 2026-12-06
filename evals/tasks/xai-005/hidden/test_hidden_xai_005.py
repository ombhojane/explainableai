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


import math
from sklearn.model_selection import cross_val_score


def _reg():
    X, y = make_regression(n_samples=200, n_features=5, noise=5.0, random_state=0)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(5)]), pd.Series(y)


def test_regression_cv_scores_are_r2():
    X, y = _reg()
    xai = XAIWrapper()
    xai.fit(RandomForestRegressor(n_estimators=20, random_state=0), X, y)
    mean, std = xai.analyze()["cv_scores"]
    assert math.isfinite(mean) and math.isfinite(std)
    expected = cross_val_score(xai.model, xai.X, xai.y, cv=5, scoring="r2")
    assert mean == pytest.approx(expected.mean(), rel=1e-6)


def test_classifier_cv_scores_still_accuracy():
    X, y = binary()
    xai = XAIWrapper()
    xai.fit(rf(), X, y)
    mean, _ = xai.analyze()["cv_scores"]
    expected = cross_val_score(xai.model, xai.X, xai.y, cv=5, scoring="accuracy")
    assert mean == pytest.approx(expected.mean(), rel=1e-6)
