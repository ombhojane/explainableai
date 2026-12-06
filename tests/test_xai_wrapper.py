"""Tests for XAIWrapper.

These used to wrap every body in try/except and only log the error, so an assertion
that failed was reported as a pass. They now fail when the code is wrong.
"""
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from explainableai.core import XAIWrapper
from explainableai.exceptions import ExplainableAIError
from explainableai.feature_analysis import calculate_shap_values

N_FEATURES = 8

@pytest.fixture(autouse=True)
def _run_in_tmp(tmp_path, monkeypatch):
    # The library writes its plots to the working directory.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")


@pytest.fixture
def sample_data():
    X, y = make_classification(n_samples=300, n_features=N_FEATURES, n_informative=5,
                               n_classes=2, random_state=42)
    X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(N_FEATURES)])
    y = pd.Series(y, name="target")
    return X, y


@pytest.fixture
def sample_models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=10, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "XGBoost": XGBClassifier(n_estimators=10, random_state=42),
        "Neural Network": MLPClassifier(hidden_layer_sizes=(10,), max_iter=500, random_state=42),
    }


@pytest.fixture
def fitted(sample_data, sample_models):
    X, y = sample_data
    xai = XAIWrapper()
    xai.fit({"Random Forest": sample_models["Random Forest"]}, X, y)
    return xai


def test_initialization():
    xai = XAIWrapper()
    assert xai.model is None
    assert xai.X is None
    assert xai.y is None


def test_fit_selects_a_model(sample_data, sample_models):
    X, y = sample_data
    xai = XAIWrapper()
    ret = xai.fit(sample_models, X, y)
    assert ret is xai
    assert xai.model is not None
    assert hasattr(xai.model, "predict_proba")


def test_fit_raises_on_mismatched_lengths(sample_data, sample_models):
    X, y = sample_data
    xai = XAIWrapper()
    with pytest.raises(ValueError):
        xai.fit(sample_models["Random Forest"], X, y[:10])
    assert xai.model is None


def test_analyze_before_fit_raises():
    with pytest.raises(ValueError, match=r"fit\(\)"):
        XAIWrapper().analyze()


@pytest.mark.parametrize("model_name", [
    "Random Forest",
    "Logistic Regression",
    "XGBoost",
    "Neural Network",
])
def test_analyze_with_different_models(sample_data, sample_models, model_name):
    X, y = sample_data
    xai = XAIWrapper()
    xai.fit({model_name: sample_models[model_name]}, X, y)
    results = xai.analyze()
    for key in ["model_performance", "feature_importance", "shap_values", "cv_scores",
                "llm_explanation", "model_comparison"]:
        assert key in results, key
    assert results["shap_values"] is not None
    assert len(results["shap_values"]) == len(X)


def test_shap_error_is_raised_not_hidden_by_logging(caplog):
    class Broken:
        def predict(self, X):
            raise RuntimeError("boom")

    X = np.zeros((5, 2))
    with caplog.at_level("ERROR"):
        with pytest.raises(ExplainableAIError, match="boom"):
            calculate_shap_values(Broken(), X, ["a", "b"])


def test_explain_prediction(fitted, sample_data):
    X, _ = sample_data
    fitted.analyze()
    prediction, probabilities, explanation = fitted.explain_prediction(X.iloc[0].to_dict())
    assert isinstance(prediction, (int, np.integer))
    assert isinstance(probabilities, np.ndarray)
    assert explanation is None or isinstance(explanation, str)


@pytest.fixture
def no_input(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("library code called input()")
    monkeypatch.setattr("builtins.input", fail)


def test_generate_report(fitted, tmp_path, no_input):
    fitted.analyze()
    report_path = tmp_path / "test_report.pdf"
    fitted.generate_report(filename=str(report_path))
    assert report_path.exists()
    assert os.path.getsize(report_path) > 0


@pytest.mark.parametrize("dtype", ["float32", "int32", "int16", "uint8", "float64", "int64"])
def test_fit_keeps_numeric_columns_of_any_width(sample_data, sample_models, dtype):
    X, y = sample_data
    X = ((X - X.min()) * 10).round().astype(dtype)  # non-negative so uint8 fits
    xai = XAIWrapper()
    xai.fit({"Random Forest": sample_models["Random Forest"]}, X, y)
    assert xai.feature_names == list(X.columns)
    assert xai.X.shape[1] == X.shape[1]


def test_fit_keeps_bool_columns(sample_data, sample_models):
    X, y = sample_data
    X = X.copy()
    X["flag"] = X["feature_0"] > 0
    xai = XAIWrapper()
    xai.fit({"Random Forest": sample_models["Random Forest"]}, X, y)
    assert "flag" in xai.feature_names
    assert xai.X.shape[1] == X.shape[1]


def test_generate_report_without_api_key(sample_data, tmp_path, no_input, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    X, y = sample_data
    xai = XAIWrapper()
    xai.fit({"Random Forest": RandomForestClassifier(n_estimators=10, random_state=42)}, X, y)
    results = xai.analyze()
    assert results["llm_explanation"] is None
    report_path = tmp_path / "no_key.pdf"
    xai.generate_report(filename=str(report_path), sections=["llm_explanation"])
    assert report_path.exists()
    assert os.path.getsize(report_path) > 0


def test_generate_report_selected_sections(fitted, tmp_path, no_input, monkeypatch):
    fitted.analyze()
    called = []
    for name in ["model_comparison", "model_performance", "feature_importance",
                 "visualization", "llm_explanation"]:
        monkeypatch.setattr(fitted, f"_generate_{name}",
                            lambda report, name=name: called.append(name))
    report_path = tmp_path / "subset.pdf"
    fitted.generate_report(filename=str(report_path),
                           sections=["feature_importance", "model_comparison"])
    assert sorted(called) == ["feature_importance", "model_comparison"]
    assert report_path.exists()


def test_generate_report_rejects_unknown_section(fitted, tmp_path, no_input):
    fitted.analyze()
    report_path = tmp_path / "bad.pdf"
    with pytest.raises(ValueError, match="no_such_section"):
        fitted.generate_report(filename=str(report_path), sections=["no_such_section"])
    assert not report_path.exists()


def test_perform_eda(sample_data):
    X, y = sample_data
    XAIWrapper.perform_eda(pd.concat([X, y], axis=1))


def test_feature_importance(fitted, sample_data):
    X, _ = sample_data
    results = fitted.analyze()
    assert len(results["feature_importance"]) == X.shape[1]
    assert all(isinstance(v, (float, np.floating)) for v in results["feature_importance"].values())


def test_cross_validation(fitted):
    results = fitted.analyze()
    assert len(results["cv_scores"]) == 2
    assert all(isinstance(s, (float, np.floating)) for s in results["cv_scores"])


def test_cross_validation_regressor_uses_r2():
    X, y = make_regression(n_samples=200, n_features=5, random_state=0)
    X, y = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(5)]), pd.Series(y)
    model = RandomForestRegressor(n_estimators=10, random_state=0)
    xai = XAIWrapper()
    xai.fit(model, X, y)
    mean_score, std_score = xai.analyze()["cv_scores"]
    expected = cross_val_score(model, X, y, cv=5, scoring="r2")
    assert not np.isnan(mean_score) and not np.isnan(std_score)
    assert mean_score == pytest.approx(expected.mean())
    assert std_score == pytest.approx(expected.std())


def test_model_comparison(sample_data, sample_models):
    X, y = sample_data
    xai = XAIWrapper()
    xai.fit(sample_models, X, y)
    results = xai.analyze()
    assert results["shap_values"] is not None
    assert len(results["model_comparison"]) == len(sample_models)
    for scores in results["model_comparison"].values():
        assert isinstance(scores["cv_score"], (float, np.floating))
        assert isinstance(scores["test_score"], (float, np.floating))


def test_fit_multiclass_gives_real_cv_scores_and_picks_best():
    X, y = make_classification(n_samples=300, n_features=N_FEATURES, n_informative=5,
                               n_classes=3, random_state=42)
    X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(N_FEATURES)])
    y = pd.Series(y, name="target")
    models = {
        # A constant-ish model first, so "first model wins" would pick the wrong one.
        "Weak Forest": RandomForestClassifier(n_estimators=1, max_depth=1, random_state=0),
        "Random Forest": RandomForestClassifier(n_estimators=50, random_state=42),
    }
    xai = XAIWrapper()
    xai.fit(models, X, y)
    scores = {name: r["cv_score"] for name, r in xai.model_comparison_results.items()}
    assert all(np.isfinite(s) for s in scores.values()), scores
    best = max(scores, key=scores.get)
    assert best == "Random Forest", scores
    assert xai.model is models[best]


@pytest.fixture
def train_test(sample_data):
    X, y = sample_data
    return X.iloc[:200], X.iloc[200:], y.iloc[:200], y.iloc[200:]


@pytest.fixture
def fitted_on_train(train_test):
    X_train, _, y_train, _ = train_test
    xai = XAIWrapper()
    xai.fit(RandomForestClassifier(n_estimators=10, random_state=42), X_train, y_train)
    return xai


def _accuracy(xai, X, y):
    return float(np.mean(xai.model.predict(xai.preprocessor.transform(X)) == np.asarray(y)))


def test_analyze_on_test_data_readme_call(fitted_on_train, train_test):
    # README: results = xai.analyze(X_test, y_test)
    X_train, X_test, y_train, y_test = train_test
    results = fitted_on_train.analyze(X_test, y_test)
    perf = results["model_performance"]
    assert perf["accuracy"] == pytest.approx(_accuracy(fitted_on_train, X_test, y_test))
    assert perf["accuracy"] != pytest.approx(_accuracy(fitted_on_train, X_train, y_train))
    assert perf["confusion_matrix"].sum() == len(y_test)


def test_analyze_without_data_uses_training_data(fitted_on_train, train_test):
    X_train, _, y_train, _ = train_test
    results = fitted_on_train.analyze()
    perf = results["model_performance"]
    assert perf["accuracy"] == pytest.approx(_accuracy(fitted_on_train, X_train, y_train))
    assert perf["confusion_matrix"].sum() == len(y_train)


def test_analyze_on_test_data_with_batch_size(fitted_on_train, train_test):
    _, X_test, _, y_test = train_test
    results = fitted_on_train.analyze(X_test, y_test, batch_size=50, instance_index=1)
    assert results["model_performance"]["confusion_matrix"].sum() == len(y_test)


def test_analyze_requires_both_x_and_y(fitted_on_train, train_test):
    _, X_test, _, _ = train_test
    with pytest.raises(ValueError):
        fitted_on_train.analyze(X_test)


@pytest.mark.parametrize("invalid_input", [
    {},
    {"invalid_feature": 1},
    {f"feature_{i}": "invalid" for i in range(N_FEATURES)},
])
def test_explain_prediction_rejects_invalid_input(fitted, invalid_input):
    with pytest.raises(ValueError):
        fitted.explain_prediction(invalid_input)


def test_fit_and_predict_with_numpy_arrays():
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    xai = XAIWrapper()
    ret = xai.fit(RandomForestClassifier(n_estimators=10, random_state=0), X, y)
    assert ret is xai
    assert xai.feature_names == [f"feature_{i}" for i in range(6)]
    prediction, probabilities = xai.predict(X[:5])
    assert prediction.shape == (5,)
    assert probabilities.shape == (5, 2)


def test_analyze_numpy_test_data_after_numpy_fit():
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    xai = XAIWrapper()
    xai.fit(RandomForestClassifier(n_estimators=10, random_state=0), X[:150], y[:150])
    results = xai.analyze(X[150:], y[150:])
    assert results["model_performance"]["confusion_matrix"].sum() == 50


def test_fit_with_numpy_array_uses_given_feature_names():
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    names = list("abcdef")
    xai = XAIWrapper()
    xai.fit(RandomForestClassifier(n_estimators=10, random_state=0), X, y, feature_names=names)
    assert xai.feature_names == names
    prediction, _ = xai.predict(X[:3])
    assert prediction.shape == (3,)


def test_predict_unfitted_raises():
    X = pd.DataFrame(np.zeros((2, N_FEATURES)), columns=[f"feature_{i}" for i in range(N_FEATURES)])
    with pytest.raises(ValueError, match=r"fit\(\)"):
        XAIWrapper().predict(X)


def test_predict_missing_columns_raises(fitted, sample_data):
    X, _ = sample_data
    with pytest.raises(ValueError, match="feature_0"):
        fitted.predict(X.drop(columns=["feature_0"]))


def test_predict_valid_input_returns_predictions_and_probabilities(fitted, sample_data):
    X, _ = sample_data
    predictions, probabilities = fitted.predict(X.head(5))
    assert len(predictions) == 5
    assert probabilities.shape == (5, 2)
