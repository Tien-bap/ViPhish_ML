"""Model A: URL lexical, structural and statistical features with real XGBoost."""

from src.models.xgboost_research import XGB_CANDIDATES, build_xgb_pipeline, fit_xgb, tune_xgb

FEATURE_PREFIXES = ("url_",)
MODEL_NAME = "A_URL_XGBoost"

__all__ = ["FEATURE_PREFIXES", "MODEL_NAME", "XGB_CANDIDATES", "build_xgb_pipeline", "fit_xgb", "tune_xgb"]
