"""Model B: URL and source-HTML structure with real XGBoost."""

from src.models.xgboost_research import XGB_CANDIDATES, build_xgb_pipeline, fit_xgb, tune_xgb

FEATURE_PREFIXES = ("url_", "html_")
MODEL_NAME = "B_URL_HTML_XGBoost"

__all__ = ["FEATURE_PREFIXES", "MODEL_NAME", "XGB_CANDIDATES", "build_xgb_pipeline", "fit_xgb", "tune_xgb"]
