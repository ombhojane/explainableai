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


def test_multiclass_cv_scores_are_real_numbers():
    X, y = load_iris(return_X_y=True, as_frame=True)
    xai = XAIWrapper()
    xai.fit({"rf": rf(), "et": ExtraTreesClassifier(n_estimators=20, random_state=0)}, X, y)
    scores = {k: v["cv_score"] for k, v in xai.model_comparison_results.items()}
    assert all(math.isfinite(s) and 0.0 <= s <= 1.0 for s in scores.values()), scores
    best = max(scores, key=scores.get)
    assert xai.model is xai.models[best]


def test_binary_cv_scores_still_real():
    X, y = binary()
    xai = XAIWrapper()
    xai.fit({"rf": rf()}, X, y)
    assert math.isfinite(xai.model_comparison_results["rf"]["cv_score"])
