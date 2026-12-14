"""Rebuild the five CV-selected baseline bundles from the released safe features.

This module performs model training only. It does not implement URL/HTML inference.
The selected feature groups and parameters are fixed by the existing grouped CV
results in configs/baseline_release.json; the holdout partition is never used for
preprocessing or model selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.dataset.loader import LABEL_TO_BINARY, sha256_file
from src.evaluation.metrics import calculate_metrics
from src.features.extract import FEATURE_GROUPS
from src.training.pipelines import _fit_model, _scores, build_pipeline

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets/features/numeric_v2.csv"
DEFAULT_METADATA = ROOT / "datasets/metadata/numeric_v2.json"
DEFAULT_CONFIG = ROOT / "configs/baseline_release.json"
DEFAULT_OUTPUT = ROOT / "models/retrained_baseline"


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def load_release_features(dataset_path: Path, metadata_path: Path, config: dict):
    metadata = _read_json(metadata_path)
    expected_hash = metadata.get("file_sha256")
    actual_hash = sha256_file(dataset_path)
    if not expected_hash or actual_hash != expected_hash:
        raise ValueError("Feature dataset SHA-256 does not match its metadata")
    if metadata.get("dataset_sha256") != config.get("dataset_sha256"):
        raise ValueError("Feature dataset provenance does not match the release config")
    if metadata.get("feature_schema_version") != config.get("dataset_schema_version"):
        raise ValueError("Unsupported feature schema version")

    # The released CSV uses 17 significant digits; round-trip mode preserves the
    # exact float values from feature extraction during a clean rebuild.
    frame = pd.read_csv(dataset_path, float_precision="round_trip")
    if len(frame) != metadata.get("sample_count"):
        raise ValueError("Feature dataset sample count does not match its metadata")
    if frame["sample_id"].duplicated().any():
        raise ValueError("Feature dataset contains duplicate sample IDs")
    if set(frame["label"].dropna().unique()) != set(LABEL_TO_BINARY):
        raise ValueError("Feature dataset label values do not match the supported mapping")
    if frame[["sample_id", "label", "split", "leakage_group_id"]].isna().any().any():
        raise ValueError("Required dataset provenance fields contain missing values")
    if set(frame["split"].unique()) != {"train", "holdout"}:
        raise ValueError("Expected the fixed train and holdout partitions")

    feature_columns = metadata.get("feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("Feature metadata must declare the ordered feature columns")
    if frame.columns.tolist() != [*METADATA_COLUMNS_ORDER, *feature_columns]:
        raise ValueError("Dataset columns or feature ordering differ from the published schema")
    if frame[feature_columns].select_dtypes(exclude=[np.number]).shape[1]:
        raise ValueError("Every released model feature must be numeric")

    train_mask = frame["split"].eq("train").to_numpy()
    holdout_mask = frame["split"].eq("holdout").to_numpy()
    if set(frame.loc[train_mask, "leakage_group_id"]) & set(frame.loc[holdout_mask, "leakage_group_id"]):
        raise ValueError("Leakage groups overlap between train and holdout")
    if int(train_mask.sum()) != config["split"]["train_samples"]:
        raise ValueError("Train sample count differs from the recorded split")
    if int(holdout_mask.sum()) != config["split"]["holdout_samples"]:
        raise ValueError("Holdout sample count differs from the recorded split")

    features = frame.loc[:, feature_columns].copy()
    labels = frame["label"].map(LABEL_TO_BINARY).to_numpy(dtype=np.int64)
    return metadata, frame, features, labels, train_mask, holdout_mask


METADATA_COLUMNS_ORDER = ["sample_id", "label", "split", "leakage_group_id"]


def train_models(
    dataset_path: Path = DEFAULT_DATASET,
    metadata_path: Path = DEFAULT_METADATA,
    config_path: Path = DEFAULT_CONFIG,
    output_dir: Path = DEFAULT_OUTPUT,
    model_ids: list[str] | None = None,
    evaluate_holdout: bool = False,
) -> list[dict]:
    config = _read_json(config_path)
    dataset_metadata, frame, features, labels, train_mask, holdout_mask = load_release_features(
        dataset_path, metadata_path, config
    )
    configured = config.get("models", [])
    requested = set(model_ids) if model_ids else {model["id"] for model in configured}
    known = {model["id"] for model in configured}
    if not requested or requested - known:
        raise ValueError(f"Unknown or empty model selection: {sorted(requested - known)}")

    output_dir = Path(output_dir)
    results = []
    for definition in configured:
        model_id = definition["id"]
        if model_id not in requested:
            continue
        algorithm = definition["algorithm"]
        feature_group = definition["feature_group"]
        if feature_group not in FEATURE_GROUPS:
            raise ValueError(f"Unknown feature group in config: {feature_group}")
        if algorithm not in {"Dummy", "LogisticRegression", "RandomForest", "LinearSVM", "GradientBoosting"}:
            raise ValueError(f"Unknown baseline algorithm in config: {algorithm}")

        model = build_pipeline(algorithm, feature_group, features)
        _fit_model(model, features.loc[train_mask], labels[train_mask])
        names = model.named_steps["preprocess"].get_feature_names_out().tolist()
        family_prefixes = tuple(f"{name}_" for name in FEATURE_GROUPS[feature_group])
        input_columns = [column for column in features.columns if column.startswith(family_prefixes)]
        if feature_group == "URL_ONLY":
            input_columns = [column for column in input_columns if column.startswith("url_")]
        if feature_group == "URL_HTML":
            input_columns = [column for column in input_columns if column.startswith(("url_", "html_"))]
        expected_count = len(input_columns)
        if len(names) != expected_count:
            raise ValueError(f"Transformed feature count mismatch for {model_id}: {len(names)} != {expected_count}")

        model_dir = output_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "model.joblib"
        joblib.dump(model, model_path, compress=3)

        holdout_metrics = None
        if evaluate_holdout:
            predicted, score = _scores(model, features.loc[holdout_mask])
            holdout_metrics = calculate_metrics(labels[holdout_mask], predicted, score)
            holdout_metrics["test_sample_count"] = int(holdout_mask.sum())

        metadata = {
            "id": model_id,
            "status": "trained_from_released_feature_dataset",
            "artifact": {
                "path": "model.joblib",
                "bytes": model_path.stat().st_size,
                "sha256": sha256_file(model_path),
            },
            "model": {
                "algorithm": f"scikit-learn {algorithm}",
                "feature_group": feature_group,
                "feature_columns": input_columns,
                "feature_count": expected_count,
                "transformed_feature_count": len(names),
                "preprocessing": "Median imputation and StandardScaler(with_mean=False), fitted on train partition inside the serialized Pipeline.",
                "preprocessing_feature_names": names,
                "estimator_parameters": model.named_steps["classifier"].get_params(deep=False),
                "sample_weighting": (
                    "balanced class sample weights computed from train labels"
                    if algorithm == "GradientBoosting" else None
                ),
            },
            "labels": {str(number): label for label, number in config["label_mapping"].items()},
            "training": {
                "dataset_sha256": config["dataset_sha256"],
                "feature_dataset_sha256": dataset_metadata["file_sha256"],
                "feature_schema_version": dataset_metadata["feature_schema_version"],
                "samples": int(len(frame)),
                "train_samples": int(train_mask.sum()),
                "holdout_samples": int(holdout_mask.sum()),
                "train_groups": int(frame.loc[train_mask, "leakage_group_id"].nunique()),
                "holdout_groups": int(frame.loc[holdout_mask, "leakage_group_id"].nunique()),
                "group_overlap": 0,
                "random_seed": config["random_seed"],
                "split_version": config["split"]["version"],
                "grouped_cv_folds": config["split"]["grouped_cv_folds"],
                "fit_scope": "train partition only; holdout is not used for fitting or selection",
            },
            "selection": {
                "criterion": config["selection"]["criterion"],
                "candidate_groups": config["selection"]["candidate_groups"],
                "test_set_used_for_selection": False,
                "cv_oof": definition["cv_selection"],
                "cv_source": config["selection"]["source"],
            },
            "dependencies": {
                "Python": platform.python_version(),
                "joblib": joblib.__version__,
                "scikit-learn": sklearn.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
        }
        if holdout_metrics is not None:
            metadata["evaluation"] = holdout_metrics
        metadata_path_out = model_dir / "metadata.json"
        metadata_path_out.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        results.append(metadata)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--models", help="Comma-separated IDs; default rebuilds all five baselines")
    parser.add_argument(
        "--evaluate-holdout",
        action="store_true",
        help="Measure the fixed holdout once; never use these scores to select or tune models.",
    )
    args = parser.parse_args(argv)
    models = [item.strip() for item in args.models.split(",") if item.strip()] if args.models else None
    results = train_models(
        dataset_path=args.dataset,
        metadata_path=args.metadata,
        config_path=args.config,
        output_dir=args.output,
        model_ids=models,
        evaluate_holdout=args.evaluate_holdout,
    )
    print(json.dumps({"trained_models": [row["id"] for row in results], "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
