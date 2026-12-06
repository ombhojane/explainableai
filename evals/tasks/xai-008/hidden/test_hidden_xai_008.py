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


@pytest.fixture
def fitted():
    X, y = binary()
    xai = XAIWrapper()
    xai.fit(rf(), X, y)
    return xai, X


def test_predict_before_fit():
    X, _ = binary()
    with pytest.raises(ValueError, match=r"(?i)fit"):
        XAIWrapper().predict(X)


def test_predict_missing_column_named(fitted):
    xai, X = fitted
    with pytest.raises(ValueError, match="f0"):
        xai.predict(X.drop(columns=["f0"]))


@pytest.mark.parametrize("bad", [{}, {"nope": 1}])
def test_explain_prediction_invalid_is_value_error(fitted, bad):
    xai, _ = fitted
    with pytest.raises(ValueError):
        xai.explain_prediction(bad)


def test_valid_predict_still_works(fitted):
    xai, X = fitted
    pred, proba = xai.predict(X.iloc[:5])
    assert len(pred) == 5 and proba.shape == (5, 2)
