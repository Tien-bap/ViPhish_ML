from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from src.retrain_baselines import train_models

ROOT = Path(__file__).resolve().parents[1]


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_curated_feature_dataset_schema_and_provenance():
    dataset_path = ROOT / "datasets/features/numeric_v2.csv"
    metadata = _json(ROOT / "datasets/metadata/numeric_v2.json")
    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    frame = pd.read_csv(dataset_path, float_precision="round_trip")

    assert digest == metadata["file_sha256"]
    assert len(frame) == metadata["sample_count"] == 311
    assert metadata["class_counts"] == {"SAFE": 200, "PHISHING": 111}
    assert metadata["feature_count"] == len(metadata["feature_columns"]) == 67
    assert frame["sample_id"].is_unique
    assert not {"visible_text", "dom_truncated"} & set(frame.columns)
    assert frame["label"].value_counts().to_dict() == {"SAFE": 200, "PHISHING": 111}
    assert frame["split"].value_counts().to_dict() == {"train": 243, "holdout": 68}
    assert not (
        set(frame.loc[frame["split"] == "train", "leakage_group_id"])
        & set(frame.loc[frame["split"] == "holdout", "leakage_group_id"])
    )
    assert frame[metadata["feature_columns"]].select_dtypes(exclude="number").empty


def test_cv_comparison_preserves_all_35_baseline_experiments():
    comparison = pd.read_csv(ROOT / "artifacts/baseline/cv_model_comparison.csv")
    config = _json(ROOT / "configs/baseline_release.json")
    assert len(comparison) == 35
    assert comparison["model"].nunique() == 5
    assert comparison["feature_group"].nunique() == 7
    assert not comparison.duplicated(["model", "feature_group"]).any()

    eligible_groups = set(config["selection"]["candidate_groups"])
    for model in config["models"]:
        candidates = comparison[
            comparison["model"].eq(model["algorithm"])
            & comparison["feature_group"].isin(eligible_groups)
        ].sort_values(
            ["oof_macro_f1", "oof_recall_phishing", "oof_pr_auc_average_precision"],
            ascending=False,
        )
        selected = candidates.iloc[0]
        assert model["feature_group"] == selected["feature_group"]
        assert abs(model["cv_selection"]["oof_macro_f1"] - selected["oof_macro_f1"]) < 1e-12


def test_all_released_baseline_models_load_with_their_feature_schema():
    dataset_metadata = _json(ROOT / "datasets/metadata/numeric_v2.json")
    frame = pd.read_csv(ROOT / "datasets/features/numeric_v2.csv", float_precision="round_trip")
    config = _json(ROOT / "configs/baseline_release.json")

    for definition in config["models"]:
        model_dir = ROOT / "artifacts/baseline" / definition["id"]
        model_metadata = _json(model_dir / "metadata.json")
        model_path = model_dir / "model.joblib"
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        model = joblib.load(model_path)

        assert digest == model_metadata["artifact"]["sha256"]
        assert model_path.stat().st_size == model_metadata["artifact"]["bytes"]
        assert model_metadata["training"]["feature_dataset_sha256"] == dataset_metadata["file_sha256"]
        assert model_metadata["selection"]["test_set_used_for_selection"] is False
        assert model.named_steps["classifier"].classes_.tolist() == [0, 1]
        transformed = model.named_steps["preprocess"].transform(
            frame[dataset_metadata["feature_columns"]].iloc[[0]]
        )
        assert transformed.shape[1] == model_metadata["model"]["feature_count"]
        assert transformed.shape[1] == len(model_metadata["model"]["feature_columns"])
        assert model_metadata["evaluation"]["test_sample_count"] == 68


def test_retraining_saves_a_loadable_bundle_without_evaluating_holdout(tmp_path):
    trained = train_models(
        output_dir=tmp_path,
        model_ids=["dummy_url_only"],
        evaluate_holdout=False,
    )

    assert [item["id"] for item in trained] == ["dummy_url_only"]
    metadata = _json(tmp_path / "dummy_url_only/metadata.json")
    model = joblib.load(tmp_path / "dummy_url_only/model.joblib")
    assert metadata["training"]["train_samples"] == 243
    assert "evaluation" not in metadata
    assert model.named_steps["classifier"].classes_.tolist() == [0, 1]
