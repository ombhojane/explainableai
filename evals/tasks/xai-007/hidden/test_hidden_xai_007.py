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
from explainableai.utils import calculate_metrics


def test_multiclass_gets_classification_metrics():
    X, y = load_iris(return_X_y=True)
    m = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    out = calculate_metrics(m, X, y)
    assert set(out) == {"accuracy", "f1_score"}
    assert out["accuracy"] == pytest.approx(accuracy_score(y, m.predict(X)))


def test_regression_with_two_target_values_gets_regression_metrics():
    X, y = make_regression(n_samples=100, n_features=4, random_state=0)
    m = RandomForestRegressor(n_estimators=20, random_state=0).fit(X, y)
    X2, y2 = X[:10], np.where(y[:10] > 0, 1.0, 0.0)
    out = calculate_metrics(m, X2, y2)
    assert set(out) == {"mse", "r2"}
