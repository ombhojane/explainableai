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


def test_fit_numpy_default_names():
    X, y = binary()
    xai = XAIWrapper()
    assert xai.fit(rf(), X.values, y.values) is xai
    assert xai.feature_names == [f"feature_{i}" for i in range(X.shape[1])]


def test_fit_numpy_given_names():
    X, y = binary()
    names = [f"col{i}" for i in range(X.shape[1])]
    xai = XAIWrapper()
    xai.fit(rf(), X.values, y.values, feature_names=names)
    assert xai.feature_names == names


def test_predict_numpy_after_numpy_fit():
    X, y = binary()
    xai = XAIWrapper()
    xai.fit(rf(), X.values, y.values)
    pred, proba = xai.predict(X.values[:4])
    assert len(pred) == 4
