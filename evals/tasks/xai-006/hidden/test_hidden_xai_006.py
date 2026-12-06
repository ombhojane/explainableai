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


@pytest.mark.parametrize("model", [
    LogisticRegression(max_iter=1000),
    MLPClassifier(hidden_layer_sizes=(10,), max_iter=500, random_state=0),
    RandomForestClassifier(n_estimators=20, random_state=0),
], ids=["logreg", "mlp", "rf"])
def test_analyze_non_tree_models(model):
    X, y = binary(150)
    xai = XAIWrapper()
    xai.fit({"m": model}, X, y)
    results = xai.analyze()
    sv = results["shap_values"]
    assert sv is not None
    values = getattr(sv, "values", sv)
    if isinstance(values, list):
        values = values[-1]
    assert np.asarray(values).shape[0] == len(X)
