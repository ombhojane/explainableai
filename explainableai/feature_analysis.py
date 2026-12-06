# feature_analysis.py
import shap
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import logging
from .exceptions import ExplainableAIError

try:
    from shap.utils._exceptions import InvalidModelError
except ImportError:  # older shap versions
    InvalidModelError = Exception

logger=logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Background rows for model-agnostic explainers. Keeps non-tree models fast.
SHAP_BACKGROUND_SIZE = 100

def compute_shap_values(model, X):
    """Return SHAP values (one row per sample in X) for any fitted model.

    Tree models use TreeExplainer. Other models use a model-agnostic explainer
    on predict_proba (or predict) with a small background sample.
    """
    try:
        explainer = shap.TreeExplainer(model)
    except InvalidModelError:
        predict = model.predict_proba if hasattr(model, "predict_proba") else model.predict
        background = shap.sample(X, min(SHAP_BACKGROUND_SIZE, len(X)), random_state=0)
        return shap.Explainer(predict, background)(X).values
    return explainer.shap_values(X)

def calculate_shap_values(model, X, feature_names):
    try:
        # Convert X to a DataFrame if it's not already
        logger.debug("Convert X to Dataframe...")
        X = pd.DataFrame(X, columns=feature_names)
        
        shap_values = compute_shap_values(model, X)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # For binary classification, we take the positive class

        shap.summary_plot(shap_values, X, plot_type="bar", show=False)
        plt.tight_layout()
        plt.show()
        plt.close()
        logger.info("Dataframe Created...")
        return shap_values
    except Exception as e:
        logger.error(f"Error calculating SHAP values for {type(model).__name__} "
                     f"(X shape: {np.shape(X)}, features: {feature_names}): {e}")
        raise ExplainableAIError(f"Error calculating SHAP values: {e}") from e