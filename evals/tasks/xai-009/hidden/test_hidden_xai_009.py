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


@pytest.mark.parametrize("dtype", ["int32", "float32", "int16"])
def test_narrow_numeric_dtypes_are_kept(dtype):
    X, y = binary()
    X = (X * 10).astype(dtype)
    xai = XAIWrapper()
    assert xai.fit(rf(), X, y) is xai
    assert xai.X.shape[1] == X.shape[1]
    assert set(X.columns) <= set(xai.feature_names)


def test_bool_column_is_kept():
    X, y = binary()
    X["flag"] = X["f0"] > 0
    xai = XAIWrapper()
    xai.fit(rf(), X, y)
    assert any("flag" in name for name in xai.feature_names)
    pred, _ = xai.predict(X.iloc[:3])
    assert len(pred) == 3
