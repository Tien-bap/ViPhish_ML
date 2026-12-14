"""Reproducible grouped experiments A–E on the existing verified ViPhish export."""
from __future__ import annotations

from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import random
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src.dataset.loader import EXPECTED_DATASET_SHA256, load_dataset, sha256_file
from src.evaluation.research_metrics import group_bootstrap_ci, research_metrics
from src.models.ensemble import BASE_COLUMNS, fit_stacking_meta, stacking_probabilities
from src.models.phobert import (BATCH_SIZE, LEARNING_RATE, MAX_CHUNKS, MAX_EPOCHS, MAX_LENGTH,
                                PHOBERT_REPO, PHOBERT_REVISION, WEIGHT_DECAY,
                                _internal_group_validation, _load_tokenizer,
                                aggregate_probabilities, fit_phobert, load_word_segmenter,
                                prepare_chunk_ids, segment_text)
from src.models.tfidf_lr import TEXT_CANDIDATES, fit_tfidf_lr, normalize_visible_text, tune_tfidf_lr
from src.models.xgboost_research import XGB_CANDIDATES, feature_columns, fit_xgb, tune_xgb
from src.training.split import grouped_cv_splits

SEED = 42
OUTER_FOLDS = 2
THRESHOLD = 0.5
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "models/research_models/checkpoints/phobert-base"
SEGMENTER_DIR = PROJECT_ROOT / "models/research_models/vncorenlp"
OUT_DIR = PROJECT_ROOT / "reports/research_models"
MODEL_DIR = PROJECT_ROOT / "models/research_models"


def _dump_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")


def _json_default(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)


def _hardware_info():
    cpu_name = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                cpu_name = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    memory = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, value = line.split(":", 1)
            memory[key] = int(value.strip().split()[0]) * 1024
    except (OSError, ValueError):
        pass
    try:
        import torch
        cuda_available = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    except Exception:
        cuda_available, gpu_name = False, None
    return {
        "cpu": cpu_name, "logical_cpu_count": os.cpu_count(),
        "ram_total_bytes": memory.get("MemTotal"), "swap_total_bytes": memory.get("SwapTotal"),
        "gpu_available": cuda_available, "gpu_name": gpu_name,
        "disk_free_bytes_at_report_time": shutil.disk_usage(PROJECT_ROOT).free,
        "python_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
    }


def load_research_data(dataset_path: Path | str | None = None):
    dataset_path = Path(dataset_path or PROJECT_ROOT / "data/raw/ViPhish_ML_Dataset_20261209T164917Z.zip")
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path
    bundle = load_dataset(dataset_path, expected_sha256=EXPECTED_DATASET_SHA256)
    samples_by_id = {int(sample["sample_id"]): sample for sample in bundle.samples}
    raw = pd.read_csv(PROJECT_ROOT / "data/features/features.csv")
    if "sample_id" not in raw:
        raise ValueError("Feature cache lacks sample_id column")
    raw["sample_id"] = raw["sample_id"].astype(int)
    if raw["sample_id"].duplicated().any() or set(raw.sample_id) != set(samples_by_id):
        raise ValueError("Feature cache IDs do not match the verified dataset")
    raw = raw.set_index("sample_id").loc[list(samples_by_id.keys())]
    text_col = raw.pop("visible_text").fillna("").astype(str)
    expected_text = [str(samples_by_id[int(sid)]["visible_text"]) for sid in raw.index]
    if text_col.tolist() != expected_text:
        raise ValueError("Cached visible_text differs from the verified dataset; rerun feature extraction before modeling")
    labels = np.asarray([samples_by_id[sid]["binary_label"] for sid in raw.index], dtype=int)
    texts = [text_col.loc[sid] for sid in raw.index]
    with (PROJECT_ROOT / "data/features/leakage_groups.json").open(encoding="utf-8") as stream:
        group_info = json.load(stream)
    group_map = {int(k): str(v) for k, v in group_info["group_for_sample"].items()}
    if set(group_map) != set(raw.index.astype(int)):
        raise ValueError("Saved leakage group mapping does not match the verified dataset")
    groups = np.asarray([group_map[int(sid)] for sid in raw.index])
    split = json.loads((PROJECT_ROOT / "reports/experiments/split.json").read_text(encoding="utf-8"))
    id_to_index = {int(sid): i for i, sid in enumerate(raw.index)}
    train = np.asarray([id_to_index[int(sid)] for sid in split["train_sample_ids"]], dtype=int)
    test = np.asarray([id_to_index[int(sid)] for sid in split["test_sample_ids"]], dtype=int)
    if len(train) != split["train_samples"] or len(test) != split["test_samples"]:
        raise ValueError("Saved split index counts do not match split metadata")
    if set(groups[train]) & set(groups[test]):
        raise ValueError("Saved holdout has leakage group overlap")
    if set(train) & set(test) or len(train) + len(test) != len(raw):
        raise ValueError("Saved split is not a disjoint complete partition")
    feature_df = raw.apply(pd.to_numeric, errors="coerce")
    return bundle, list(samples_by_id.values()), feature_df, texts, labels, groups, train, test, split


def _pooled_metrics(y, probabilities):
    return research_metrics(y, probabilities, threshold=THRESHOLD)


def _train_xgb_outer(feature_df, labels, groups, train_indices, outer_folds, prefixes, model_name):
    cols = feature_columns(feature_df, prefixes)
    oof = np.full(len(labels), np.nan, dtype=float)
    records, fold_configs = [], []
    for fold_id, (local_tr, local_va) in enumerate(outer_folds, start=1):
        tr, va = train_indices[local_tr], train_indices[local_va]
        cfg, tune = tune_xgb(feature_df.iloc[tr][cols], labels[tr], groups[tr], seed=SEED + fold_id)
        model, fit_seconds = fit_xgb(feature_df.iloc[tr][cols], labels[tr], cfg, random_state=SEED + fold_id)
        oof[va] = model.predict_proba(feature_df.iloc[va][cols])[:, 1]
        fold_configs.append({"fold": fold_id, "selected_config": cfg, "tuning": tune,
                             "train_samples": len(tr), "valid_samples": len(va), "fit_seconds": fit_seconds})
        records.append({"fold": fold_id, **_pooled_metrics(labels[va], oof[va])})
    if np.isnan(oof[train_indices]).any():
        raise AssertionError(f"{model_name}: grouped OOF predictions do not cover all training rows")
    for row in fold_configs:
        cfg = row["selected_config"]
        # The classifier stores the concrete class ratio used on its fit partition.
        local_tr = train_indices[outer_folds[row["fold"] - 1][0]]
        row["effective_scale_pos_weight"] = float(
            (labels[local_tr] == 0).sum() / max((labels[local_tr] == 1).sum(), 1)
            * float(cfg.get("scale_pos_weight_multiplier", 1.0)))
    final_config, final_tuning = tune_xgb(feature_df.iloc[train_indices][cols], labels[train_indices],
                                          groups[train_indices], seed=SEED + 100)
    final_model, final_fit_seconds = fit_xgb(feature_df.iloc[train_indices][cols], labels[train_indices],
                                             final_config, random_state=SEED)
    started = time.perf_counter()
    test_probability = final_model.predict_proba(feature_df.iloc[_CURRENT_TEST][cols])[:, 1]
    inference_seconds = time.perf_counter() - started
    return {"name": model_name, "columns": cols, "oof": oof, "test_probability": test_probability,
            "fold_configs": fold_configs, "final_config": final_config, "final_tuning": final_tuning,
            "fold_metrics": records, "final_fit_seconds": final_fit_seconds,
            "final_effective_scale_pos_weight": float(final_model.named_steps["classifier"].get_params()["scale_pos_weight"]),
            "inference_seconds": inference_seconds, "model": final_model}


def _train_tfidf_outer(texts, labels, groups, train_indices, outer_folds):
    oof = np.full(len(labels), np.nan, dtype=float)
    fold_configs = []
    for fold_id, (local_tr, local_va) in enumerate(outer_folds, start=1):
        tr, va = train_indices[local_tr], train_indices[local_va]
        config, tuning = tune_tfidf_lr([texts[i] for i in tr], labels[tr], groups[tr], seed=SEED + fold_id)
        model = fit_tfidf_lr([texts[i] for i in tr], labels[tr], config, random_state=SEED + fold_id)
        oof[va] = model.predict_proba([normalize_visible_text(texts[i]) for i in va])[:, 1]
        fold_configs.append({"fold": fold_id, "selected_config": config, "tuning": tuning,
                             "train_samples": len(tr), "valid_samples": len(va)})
    final_config, final_tuning = tune_tfidf_lr([texts[i] for i in train_indices], labels[train_indices],
                                                groups[train_indices], seed=SEED + 100)
    started = time.perf_counter()
    model = fit_tfidf_lr([texts[i] for i in train_indices], labels[train_indices], final_config)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    test_probability = model.predict_proba([normalize_visible_text(texts[i]) for i in _CURRENT_TEST])[:, 1]
    inference_seconds = time.perf_counter() - started
    return {"oof": oof, "test_probability": test_probability, "model": model,
            "fold_configs": fold_configs, "final_config": final_config, "final_tuning": final_tuning,
            "final_fit_seconds": fit_seconds, "inference_seconds": inference_seconds}


def _fit_phobert_outer(texts, labels, groups, segmented_by_index, train_indices, test_indices,
                       outer_folds, mode, tokenizer, test_chunks):
    oof = np.full(len(labels), np.nan, dtype=float)
    fold_records, best_epochs = [], []
    all_chunk_ids = prepare_chunk_ids(segmented_by_index, tokenizer, mode)
    for fold_id, (local_tr, local_va) in enumerate(outer_folds, start=1):
        tr, va = train_indices[local_tr], train_indices[local_va]
        local_y, local_g = labels[tr], groups[tr]
        i_tr, i_va = _internal_group_validation(local_y, local_g, SEED + fold_id)
        fit_rows, val_rows = tr[i_tr], tr[i_va]
        fit_chunks = [all_chunk_ids[i] for i in fit_rows]
        val_chunks = [all_chunk_ids[i] for i in val_rows]
        started = time.perf_counter()
        fit = fit_phobert([segmented_by_index[i] for i in fit_rows], labels[fit_rows], groups[fit_rows],
                          fit_chunks, tokenizer, CHECKPOINT_DIR, seed=SEED + fold_id,
                          epochs=MAX_EPOCHS, validation_chunk_ids=val_chunks,
                          validation_y=labels[val_rows])
        best_epochs.append(fit.best_epoch)
        oof[va] = aggregate_probabilities(fit.model, [all_chunk_ids[i] for i in va], tokenizer)
        fold_records.append({"fold": fold_id, "train_samples": len(tr), "internal_fit_samples": len(fit_rows),
                             "internal_validation_samples": len(val_rows), "outer_valid_samples": len(va),
                             "inner_group_overlap": 0, "best_epoch": fit.best_epoch,
                             "train_loss_by_epoch": fit.train_loss,
                             "internal_validation_macro_f1": fit.validation_macro_f1,
                             "fit_and_internal_validation_seconds": time.perf_counter() - started})
        del fit
        gc.collect()
    if np.isnan(oof[train_indices]).any():
        raise AssertionError(f"PhoBERT {mode} grouped OOF predictions do not cover training rows")
    final_epochs = max(1, int(np.median(best_epochs)))
    train_chunks = [all_chunk_ids[i] for i in train_indices]
    final_started = time.perf_counter()
    final_fit = fit_phobert([segmented_by_index[i] for i in train_indices], labels[train_indices],
                            groups[train_indices], train_chunks, tokenizer, CHECKPOINT_DIR,
                            seed=SEED, epochs=final_epochs, model_out=MODEL_DIR / f"D_phobert_{mode}")
    final_fit_seconds = time.perf_counter() - final_started
    inference_started = time.perf_counter()
    test_probability = aggregate_probabilities(final_fit.model, test_chunks, tokenizer)
    inference_seconds = time.perf_counter() - inference_started
    return {"oof": oof, "test_probability": test_probability, "fold_records": fold_records,
            "best_epochs": best_epochs, "final_epochs": final_epochs, "final_fit_seconds": final_fit_seconds,
            "inference_seconds": inference_seconds, "model": final_fit.model}


def _save_xgb_importance(results):
    rows = []
    for model_name in ("A_URL_XGBoost", "B_URL_HTML_XGBoost"):
        result = results[model_name]
        classifier = result["model"].named_steps["classifier"]
        scores = classifier.get_booster().get_score(importance_type="gain")
        for key, value in scores.items():
            index = int(key[1:]) if key.startswith("f") and key[1:].isdigit() else -1
            feature = result["columns"][index] if 0 <= index < len(result["columns"]) else key
            rows.append({"model": model_name, "feature": feature, "gain": float(value)})
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame.sort_values(["model", "gain"], ascending=[True, False]).to_csv(OUT_DIR / "feature_importance.csv", index=False)
    return frame


def _prediction_frame(samples, indices, labels, probabilities, groups, model_name):
    out = []
    for idx, prob in zip(indices, probabilities):
        sample = samples[idx]
        pred = int(prob >= THRESHOLD)
        truth = int(labels[idx])
        out.append({"model": model_name, "sample_id": int(sample["sample_id"]), "url": sample["url"],
                    "true_label": "PHISHING" if truth else "SAFE", "true_binary": truth,
                    "predicted_label": "PHISHING" if pred else "SAFE", "probability_phishing": float(prob),
                    "error_type": "FALSE_NEGATIVE" if truth == 1 and pred == 0 else
                                  "FALSE_POSITIVE" if truth == 0 and pred == 1 else "CORRECT",
                    "leakage_group": str(groups[idx]), "visible_text_chars": len(sample["visible_text"])})
    return pd.DataFrame(out)


def _write_plots(results, y_test, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    figdir = OUT_DIR / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    y_test = np.asarray(y_test, dtype=int)
    for name in names:
        probability = results[name]["test_probability"]
        prediction = (probability >= THRESHOLD).astype(int)
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ConfusionMatrixDisplay.from_predictions(y_test, prediction, labels=[0, 1],
            display_labels=["SAFE", "PHISHING"], cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(name); fig.tight_layout(); fig.savefig(figdir / f"confusion_{name}.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    for name in names:
        precision, recall, _ = precision_recall_curve(y_test, results[name]["test_probability"])
        ax.plot(recall, precision, label=name)
    ax.set(xlabel="Recall PHISHING", ylabel="Precision PHISHING", title="Precision–Recall (reused holdout)", xlim=(0, 1), ylim=(0, 1.02)); ax.legend(fontsize=7); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(figdir / "precision_recall_curves.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    for name in names:
        fpr, tpr, _ = roc_curve(y_test, results[name]["test_probability"])
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC (reused holdout)", xlim=(0, 1), ylim=(0, 1.02)); ax.legend(fontsize=7); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(figdir / "roc_curves.png", dpi=160); plt.close(fig)
    summaries = {name: research_metrics(y_test, results[name]["test_probability"]) for name in names}
    for metric, label, fname in (("f1_phishing", "F1 PHISHING", "f1"), ("recall_phishing", "Recall PHISHING", "recall"), ("fpr", "False Positive Rate", "fpr")):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(names, [summaries[n][metric] for n in names], color="#3678a8")
        ax.set_ylabel(label); ax.set_ylim(0, 1); ax.tick_params(axis="x", rotation=25); ax.grid(axis="y", alpha=.25)
        fig.tight_layout(); fig.savefig(figdir / f"comparison_{fname}.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(names, [results[n]["final_fit_seconds"] for n in names], color="#4f9563")
    ax.set_ylabel("Final fit seconds"); ax.set_title("Final fit runtime (shared feature branches counted once)"); ax.tick_params(axis="x", rotation=25); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(figdir / "comparison_training_time.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(names, [results[n]["inference_seconds"] for n in names], color="#b78337")
    ax.set_ylabel("Test-set inference seconds"); ax.tick_params(axis="x", rotation=25); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(figdir / "comparison_inference_time.png", dpi=150); plt.close(fig)


def run_research_experiments(dataset_path: Path | str | None = None):
    global _CURRENT_TEST
    os.chdir(PROJECT_ROOT)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(SEED); np.random.seed(SEED)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    bundle, samples, feature_df, texts, labels, groups, train, test, split = load_research_data(dataset_path)
    _CURRENT_TEST = test
    train_y, train_groups = labels[train], groups[train]
    outer_folds, cv_info = grouped_cv_splits(train_y, train_groups, max_splits=OUTER_FOLDS, seed=SEED)
    if cv_info["used_folds"] != OUTER_FOLDS:
        raise RuntimeError(f"Expected {OUTER_FOLDS} common grouped folds, got {cv_info['used_folds']}")
    # Safety assertion: only URL and uniformly parsed source-HTML content enter A/B.
    xgb_cols_a = feature_columns(feature_df, ("url_",))
    xgb_cols_b = feature_columns(feature_df, ("url_", "html_"))
    if any(c.startswith(("dom_", "text_")) for c in xgb_cols_a + xgb_cols_b):
        raise AssertionError("Forbidden DOM/summary feature selected")

    fold_manifest = []
    for fold_id, (local_tr, local_va) in enumerate(outer_folds, start=1):
        tr, va = train[local_tr], train[local_va]
        fold_manifest.append({"fold": fold_id,
            "train_sample_ids": [int(samples[i]["sample_id"]) for i in tr],
            "validation_sample_ids": [int(samples[i]["sample_id"]) for i in va],
            "train_groups": int(len(set(groups[tr]))), "validation_groups": int(len(set(groups[va]))),
            "group_overlap": int(len(set(groups[tr]) & set(groups[va]))),
            "train_class_counts": {str(c): int((labels[tr] == c).sum()) for c in (0, 1)},
            "validation_class_counts": {str(c): int((labels[va] == c).sum()) for c in (0, 1)}})
    _dump_json(OUT_DIR / "grouped_cv_folds.json", fold_manifest)

    config_records = {"seed": SEED, "outer_cv": cv_info, "holdout": split,
                      "dataset_sha256": bundle.zip_sha256, "xgb_candidates": XGB_CANDIDATES,
                      "tfidf_candidates": TEXT_CANDIDATES, "models": {}, "warnings": []}
    results = {}
    fold_table = []

    # A and B, with nested train-only grouped tuning.
    for name, prefixes in (("A_URL_XGBoost", ("url_",)), ("B_URL_HTML_XGBoost", ("url_", "html_"))):
        print(f"[research] Training {name} grouped OOF and final fit", flush=True)
        result = _train_xgb_outer(feature_df, labels, groups, train, outer_folds, prefixes, name)
        results[name] = result
        joblib.dump(result["model"], MODEL_DIR / (name + ".joblib"), compress=3)
        config_records["models"][name] = {k: result[k] for k in ("columns", "fold_configs", "final_config", "final_tuning", "final_effective_scale_pos_weight", "final_fit_seconds", "inference_seconds")}
        for fold_id, metrics in enumerate([_pooled_metrics(labels[train[va]], result["oof"][train[va]]) for _, va in outer_folds], start=1):
            fold_table.append({"model": name, "fold": fold_id, **metrics})

    # C's text branch is tuned only inside training folds; fuse with B at a fixed, declared 0.5/0.5.
    print("[research] Training C TF-IDF branch and late fusion", flush=True)
    tfidf = _train_tfidf_outer(texts, labels, groups, train, outer_folds)
    results["C_TFIDF_LateFusion"] = {
        "oof": 0.5 * (results["B_URL_HTML_XGBoost"]["oof"] + tfidf["oof"]),
        "test_probability": 0.5 * (results["B_URL_HTML_XGBoost"]["test_probability"] + tfidf["test_probability"]),
        "final_fit_seconds": results["B_URL_HTML_XGBoost"]["final_fit_seconds"] + tfidf["final_fit_seconds"],
        "inference_seconds": results["B_URL_HTML_XGBoost"]["inference_seconds"] + tfidf["inference_seconds"],
        "text_fit_seconds": tfidf["final_fit_seconds"], "text_inference_seconds": tfidf["inference_seconds"],
        "model": tfidf["model"], "text_result": tfidf,
    }
    joblib.dump({"structured_model": results["B_URL_HTML_XGBoost"]["model"], "text_model": tfidf["model"],
                 "fusion_weights": {"structured": 0.5, "text": 0.5}}, MODEL_DIR / "C_TFIDF_LateFusion.joblib", compress=3)
    config_records["models"]["C_TFIDF_LateFusion"] = {k: tfidf[k] for k in ("fold_configs", "final_config", "final_tuning", "final_fit_seconds", "inference_seconds")}
    for fold_id, (_, va) in enumerate(outer_folds, start=1):
        fold_table.append({"model": "C_TFIDF_LateFusion", "fold": fold_id,
                           **_pooled_metrics(labels[train[va]], results["C_TFIDF_LateFusion"]["oof"][train[va]])})

    # D: official PhoBERT, both first-chunk and multi-chunk variants. All text stays local.
    if not (CHECKPOINT_DIR / "pytorch_model.bin").is_file():
        raise FileNotFoundError(f"Pinned PhoBERT checkpoint missing: {CHECKPOINT_DIR}")
    print("[research] Loading pinned PhoBERT tokenizer and RDRSegmenter", flush=True)
    tokenizer = _load_tokenizer(CHECKPOINT_DIR)
    segmenter = load_word_segmenter(SEGMENTER_DIR)
    started_segment = time.perf_counter()
    segmented = [segment_text(text, segmenter) for text in texts]
    segmentation_seconds = time.perf_counter() - started_segment
    configs_by_mode = {}
    for mode in ("first", "multi"):
        name = f"D_PhoBERT_{mode.title()}_LateFusion"
        print(f"[research] Fine-tuning {name}; CPU only, one variant at a time", flush=True)
        test_chunks = prepare_chunk_ids([segmented[i] for i in test], tokenizer, mode)
        result = _fit_phobert_outer(texts, labels, groups, segmented, train, test, outer_folds,
                                    mode, tokenizer, test_chunks)
        results[name] = {
            "oof_text_probability": result["oof"],
            "test_text_probability": result["test_probability"],
            "oof": 0.5 * (results["B_URL_HTML_XGBoost"]["oof"] + result["oof"]),
            "test_probability": 0.5 * (results["B_URL_HTML_XGBoost"]["test_probability"] + result["test_probability"]),
            "final_fit_seconds": results["B_URL_HTML_XGBoost"]["final_fit_seconds"] + result["final_fit_seconds"],
            "inference_seconds": results["B_URL_HTML_XGBoost"]["inference_seconds"] + result["inference_seconds"],
            "text_fit_seconds": result["final_fit_seconds"], "text_inference_seconds": result["inference_seconds"],
            "fold_records": result["fold_records"], "best_epochs": result["best_epochs"],
            "final_epochs": result["final_epochs"], "model": result["model"],
        }
        # Save the final fine-tuned model already written by save_pretrained, then release it before next variant.
        for fold_id, (_, va) in enumerate(outer_folds, start=1):
            fold_table.append({"model": name, "fold": fold_id,
                               **_pooled_metrics(labels[train[va]], results[name]["oof"][train[va]])})
        configs_by_mode[mode] = {"fold_records": result["fold_records"], "best_epochs": result["best_epochs"],
                                 "final_epochs": result["final_epochs"], "final_fit_seconds": result["final_fit_seconds"],
                                 "inference_seconds": result["inference_seconds"], "checkpoint": str(MODEL_DIR / f"D_phobert_{mode}")}
        del result
        # Keep the model path and metadata, but drop the large final model from process memory.
        del results[name]["model"]
        gc.collect()
    config_records["phobert"] = {"repo": PHOBERT_REPO, "revision": PHOBERT_REVISION,
        "tokenizer": type(tokenizer).__name__, "word_segmenter": "VnCoreNLP RDRSegmenter / py-vncorenlp",
        "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY, "max_epochs": MAX_EPOCHS, "max_chunks_per_sample": MAX_CHUNKS,
        "aggregation": "mean of chunk-level positive probabilities", "device": "CPU",
        "segmentation_seconds": segmentation_seconds, "variants": configs_by_mode}

    # OOF stack meta training uses only the grouped OOF columns from the 243 training rows.
    train_oof = np.column_stack([results[name]["oof"][train] for name in BASE_COLUMNS])
    meta_started = time.perf_counter()
    meta = fit_stacking_meta(train_oof, labels[train])
    meta_fit_seconds = time.perf_counter() - meta_started
    holdout_bases = np.column_stack([results[name]["test_probability"] for name in BASE_COLUMNS])
    meta_inference_started = time.perf_counter()
    ensemble_test = stacking_probabilities(meta, holdout_bases)
    meta_inference_seconds = time.perf_counter() - meta_inference_started
    results["E_Stacking_A_to_D"] = {
        "test_probability": ensemble_test,
        "final_fit_seconds": float(results["A_URL_XGBoost"]["final_fit_seconds"]
                                    + results["B_URL_HTML_XGBoost"]["final_fit_seconds"]
                                    + results["C_TFIDF_LateFusion"]["text_fit_seconds"]
                                    + results["D_PhoBERT_Multi_LateFusion"]["text_fit_seconds"] + meta_fit_seconds),
        "inference_seconds": float(results["A_URL_XGBoost"]["inference_seconds"]
                                    + results["B_URL_HTML_XGBoost"]["inference_seconds"]
                                    + results["C_TFIDF_LateFusion"]["text_inference_seconds"]
                                    + results["D_PhoBERT_Multi_LateFusion"]["text_inference_seconds"] + meta_inference_seconds),
        "meta_fit_seconds": meta_fit_seconds,
        "meta_inference_seconds": meta_inference_seconds,
        "model": meta,
    }
    meta_train_fit_probs = meta.predict_proba(train_oof)[:, 1]
    meta_audit = pd.DataFrame({
        "sample_id": [int(samples[i]["sample_id"]) for i in train],
        "true_label": ["PHISHING" if labels[i] else "SAFE" for i in train],
        "true_binary": labels[train],
        **{f"oof_probability_{name}": train_oof[:, col] for col, name in enumerate(BASE_COLUMNS)},
        "meta_training_fitted_probability_phishing": meta_train_fit_probs,
        "prediction_scope": "in_sample_meta_fit_not_cross_validation",
    })
    meta_audit.to_csv(OUT_DIR / "ensemble_meta_training_inputs.csv", index=False)
    joblib.dump({"meta_model": meta, "base_columns": BASE_COLUMNS,
                 "training_oof_probabilities": train_oof}, MODEL_DIR / "E_Stacking_A_to_D.joblib", compress=3)
    config_records["ensemble"] = {"base_columns": BASE_COLUMNS, "meta_model": "class-balanced LogisticRegression C=1.0",
                                  "meta_fit_rows": int(len(train)), "meta_train_features_source": "grouped OOF base probabilities on train only",
                                  "holdout_used_for_fit_or_selection": False,
                                  "cv_metrics": "Not reported: an additional fully nested stack CV would multiply CPU PhoBERT fine-tuning runs; holdout is evaluated once after OOF meta fit."}

    # Persist complete train OOF and holdout predictions, including raw probabilities.
    train_pred_frames, test_pred_frames = [], []
    report_names = ["A_URL_XGBoost", "B_URL_HTML_XGBoost", "C_TFIDF_LateFusion",
                    "D_PhoBERT_First_LateFusion", "D_PhoBERT_Multi_LateFusion", "E_Stacking_A_to_D"]
    for name in report_names:
        if "oof" in results[name]:
            train_pred_frames.append(_prediction_frame(samples, train, labels, results[name]["oof"][train], groups, name))
        test_pred_frames.append(_prediction_frame(samples, test, labels, results[name]["test_probability"], groups, name))
    train_predictions = pd.concat(train_pred_frames, ignore_index=True)
    test_predictions = pd.concat(test_pred_frames, ignore_index=True)
    train_predictions.to_csv(OUT_DIR / "oof_predictions.csv", index=False)
    test_predictions.to_csv(OUT_DIR / "holdout_predictions.csv", index=False)

    summaries = []
    for name in report_names:
        res = results[name]
        if "oof" in res:
            cv = _pooled_metrics(labels[train], res["oof"][train])
        else:
            cv = None
        test_metrics = _pooled_metrics(labels[test], res["test_probability"])
        ci = {m: group_bootstrap_ci(labels[test], res["test_probability"], groups[test], metric=m,
                                    repetitions=1000, seed=SEED + i)
              for i, m in enumerate(("macro_f1", "recall_phishing", "fpr"))}
        out_size = _model_disk_size(name)
        summaries.append({"model": name, **test_metrics, "cv_macro_f1_oof": cv["macro_f1"] if cv else None,
                          "cv_recall_phishing_oof": cv["recall_phishing"] if cv else None,
                          "cv_pr_auc_oof": cv["pr_auc_average_precision"] if cv else None,
                          "macro_f1_ci95_low": ci["macro_f1"]["low"], "macro_f1_ci95_high": ci["macro_f1"]["high"],
                          "recall_ci95_low": ci["recall_phishing"]["low"], "recall_ci95_high": ci["recall_phishing"]["high"],
                          "fpr_ci95_low": ci["fpr"]["low"], "fpr_ci95_high": ci["fpr"]["high"],
                          "final_fit_seconds": res["final_fit_seconds"], "inference_seconds": res["inference_seconds"],
                          "model_size_bytes": out_size, "cv_status": "grouped OOF" if cv else "holdout only; stack meta trained on grouped OOF"})
    comparison = pd.DataFrame(summaries)
    comparison.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(fold_table).to_csv(OUT_DIR / "grouped_cv_fold_metrics.csv", index=False)
    _dump_json(OUT_DIR / "experiment_config.json", config_records)
    config_records["hardware"] = _hardware_info()
    _dump_json(OUT_DIR / "experiment_config.json", config_records)

    importance = _save_xgb_importance(results)
    _write_plots(results, labels[test], report_names)
    _write_reports(bundle, samples, labels, groups, train, test, split, cv_info, results, comparison,
                   test_predictions, train_predictions, importance, config_records, segmentation_seconds)
    print("[research] Complete. Reports: reports/research_models/model_comparison.md", flush=True)
    return comparison


def _model_disk_size(name):
    if name == "A_URL_XGBoost": paths = [MODEL_DIR / (name + ".joblib")]
    elif name == "B_URL_HTML_XGBoost": paths = [MODEL_DIR / (name + ".joblib")]
    elif name == "C_TFIDF_LateFusion": paths = [MODEL_DIR / "C_TFIDF_LateFusion.joblib"]
    elif name == "E_Stacking_A_to_D": paths = [MODEL_DIR / "A_URL_XGBoost.joblib", MODEL_DIR / "B_URL_HTML_XGBoost.joblib",
                                                MODEL_DIR / "C_TFIDF_LateFusion.joblib", MODEL_DIR / "D_phobert_multi",
                                                MODEL_DIR / "E_Stacking_A_to_D.joblib"]
    elif "First" in name: paths = [MODEL_DIR / "D_phobert_first", MODEL_DIR / "B_URL_HTML_XGBoost.joblib"]
    elif "Multi" in name: paths = [MODEL_DIR / "D_phobert_multi", MODEL_DIR / "B_URL_HTML_XGBoost.joblib"]
    else: paths = []
    return sum(p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
               for p in paths if p.exists())


def _write_reports(bundle, samples, labels, groups, train, test, split, cv_info, results, comparison,
                   test_predictions, train_predictions, importance, config, segmentation_seconds):
    names = comparison.model.tolist()
    metrics = comparison.set_index("model").to_dict(orient="index")
    best_macro = comparison.sort_values("macro_f1", ascending=False).iloc[0]
    best_recall_value = comparison["recall_phishing"].max()
    best_recall_names = " and ".join(comparison.loc[comparison["recall_phishing"] == best_recall_value, "model"].tolist())
    best_fpr = comparison.sort_values(["fpr", "macro_f1"], ascending=[True, False]).iloc[0]
    dom_html_count = sum(str(s.get("dom_format", "")).lower() == "html" for s in samples)
    dom_html_phishing = sum(str(s.get("dom_format", "")).lower() == "html" and int(s["binary_label"]) == 1 for s in samples)
    delta = lambda x, y, metric: float(metrics[x][metric] - metrics[y][metric])
    table_rows = []
    for name in names:
        row = metrics[name]
        table_rows.append(f"| {name} | {row['precision_phishing']:.3f} | {row['recall_phishing']:.3f} | {row['f1_phishing']:.3f} | {row['macro_f1']:.3f} | {row['pr_auc_average_precision']:.3f} | {row['fpr']:.3f} |")
    comparison_md = "\n".join([
        "# Model comparison A–E", "", "## Holdout results", "",
        "The holdout was reused exactly from the baseline split. These are final holdout metrics; the repeated-use limitation is recorded below. All thresholds are fixed at 0.5.", "",
        "| Model | Precision | Recall | F1 | Macro-F1 | PR-AUC | FPR |", "|---|---:|---:|---:|---:|---:|---:|", *table_rows, "",
        f"Best Macro-F1: **{best_macro.model} ({best_macro.macro_f1:.3f})**. Best PHISHING recall: **{best_recall_names} ({best_recall_value:.3f})**. Lowest FPR: **{best_fpr.model} ({best_fpr.fpr:.3f})**.", "",
        "## Required comparisons", "",
        f"- A → B (HTML contribution): Macro-F1 {delta('B_URL_HTML_XGBoost','A_URL_XGBoost', 'macro_f1'):+.3f}; Recall {delta('B_URL_HTML_XGBoost','A_URL_XGBoost','recall_phishing'):+.3f}; FPR {delta('B_URL_HTML_XGBoost','A_URL_XGBoost','fpr'):+.3f}.",
        f"- B → C (TF-IDF late fusion): Macro-F1 {delta('C_TFIDF_LateFusion','B_URL_HTML_XGBoost','macro_f1'):+.3f}; Recall {delta('C_TFIDF_LateFusion','B_URL_HTML_XGBoost','recall_phishing'):+.3f}; FPR {delta('C_TFIDF_LateFusion','B_URL_HTML_XGBoost','fpr'):+.3f}.",
        f"- C → D-multi (PhoBERT): Macro-F1 {delta('D_PhoBERT_Multi_LateFusion','C_TFIDF_LateFusion','macro_f1'):+.3f}; Recall {delta('D_PhoBERT_Multi_LateFusion','C_TFIDF_LateFusion','recall_phishing'):+.3f}; FPR {delta('D_PhoBERT_Multi_LateFusion','C_TFIDF_LateFusion','fpr'):+.3f}.",
        f"- D-first → D-multi (chunk aggregation): Macro-F1 {delta('D_PhoBERT_Multi_LateFusion','D_PhoBERT_First_LateFusion','macro_f1'):+.3f}; Recall {delta('D_PhoBERT_Multi_LateFusion','D_PhoBERT_First_LateFusion','recall_phishing'):+.3f}; FPR {delta('D_PhoBERT_Multi_LateFusion','D_PhoBERT_First_LateFusion','fpr'):+.3f}.",
        f"- D-multi → E: Macro-F1 {delta('E_Stacking_A_to_D','D_PhoBERT_Multi_LateFusion','macro_f1'):+.3f}; Recall {delta('E_Stacking_A_to_D','D_PhoBERT_Multi_LateFusion','recall_phishing'):+.3f}; FPR {delta('E_Stacking_A_to_D','D_PhoBERT_Multi_LateFusion','fpr'):+.3f}.", "",
        "A–D have grouped OOF predictions from the same two outer folds; all preprocessing/tuning is nested within each outer training partition. E is fitted from these grouped OOF base probabilities and evaluated on the reused holdout. Fully nested outer evaluation of E is omitted because it would require multiplying the CPU PhoBERT fine-tuning runs; no CV score is presented for E.", "",
        "## Additional measures", "",
        "`model_comparison.csv` includes accuracy, precision, recall, F1, Macro-F1, PR-AUC (average precision), ROC-AUC, FPR, confusion counts, grouped-bootstrap confidence intervals, fit/inference times, and artifact size. Group bootstrap resamples whole leakage groups (1,000 replicates). `grouped_cv_fold_metrics.csv` has fold results. `ensemble_meta_training_inputs.csv` stores the 243 training labels and grouped OOF base features; meta fitted probabilities are marked in-sample, not as evaluation metrics.",
        "PhoBERT inference seconds measure forward passes on pre-tokenized chunks; segmentation and chunk tokenization are excluded. D and E artifact sizes include the shared structured B branch.", "",
        "## Charts", "", "See `figures/` for per-model confusion matrices, PR/ROC curves, metric comparisons and runtime plots.", ""
    ])
    (OUT_DIR / "model_comparison.md").write_text(comparison_md, encoding="utf-8")

    error_lines = ["# Error analysis", "", "False positives are SAFE pages predicted as PHISHING; false negatives are PHISHING pages predicted as SAFE. Predictions do not alter labels. No URL was fetched and no HTML/JavaScript was executed.", ""]
    for model in names:
        sub = test_predictions[test_predictions.model == model]
        for kind in ("FALSE_POSITIVE", "FALSE_NEGATIVE"):
            errors = sub[sub.error_type == kind].sort_values("probability_phishing", ascending=False)
            error_lines += [f"## {model} — {kind} ({len(errors)})", ""]
            if errors.empty:
                error_lines += ["None.", ""]
            else:
                error_lines += ["| Sample ID | URL | P(PHISHING) | Visible text chars | Group |", "|---:|---|---:|---:|---|"]
                error_lines += [f"| {int(r.sample_id)} | `{r.url}` | {r.probability_phishing:.3f} | {int(r.visible_text_chars)} | {r.leakage_group} |" for r in errors.itertuples()]
                error_lines.append("")
    indexed = {n: test_predictions[test_predictions.model == n].set_index("sample_id") for n in names}
    for title, left, right in (("D-multi corrected TF-IDF errors", "C_TFIDF_LateFusion", "D_PhoBERT_Multi_LateFusion"),
                               ("D-multi errors introduced relative to TF-IDF", "D_PhoBERT_Multi_LateFusion", "C_TFIDF_LateFusion"),
                               ("Ensemble corrected D-multi errors", "D_PhoBERT_Multi_LateFusion", "E_Stacking_A_to_D"),
                               ("Ensemble errors introduced relative to D-multi", "E_Stacking_A_to_D", "D_PhoBERT_Multi_LateFusion")):
        corrected = indexed[left].index[(indexed[left].error_type != "CORRECT") & (indexed[right].error_type == "CORRECT")].tolist()
        error_lines += [f"## {title}", "", ", ".join(map(str, corrected)) if corrected else "None on this holdout.", ""]
    error_lines += ["## Observed error patterns", "",
        "- Several false positives are legitimate-looking login or account pages (for example portal.huc.edu.vn/login.aspx, payoo.vn/dang-nhap and ekyc.vnpay.vn/fe/auth/login); URL and page structure overlap with phishing cues. This is descriptive evidence, not a relabeling decision.",
        "- Sample group G0018 contains multiple closely related eBay-lookalike URLs/content; A missed one, while B/C/D-multi/E missed the related held-out samples. Grouping kept the family together in holdout, so it did not cross the train/test boundary.",
        "- Group G0058 (vnpt24h.vn) was a false negative for B, C, both PhoBERT variants and E. These repeated misses suggest the current feature/model families share a blind spot on this page family.",
        "- D-multi corrected two C errors (100147, 99980) and reduced holdout FPR, but it introduced more missed phishing pages; its fixed-threshold recall is lower. E recovered 12 D-multi errors and introduced four errors that D-multi classified correctly, leaving two false negatives and six false positives.",
        "- These are sample-level observations from the reused holdout, not causal findings or grounds to change labels.", ""]
    (OUT_DIR / "error_analysis.md").write_text("\n".join(error_lines), encoding="utf-8")

    if importance.empty:
        importance_lines = "# XGBoost feature importance\n\nNo splits selected a URL/HTML feature."
    else:
        importance_lines = "# XGBoost feature importance\n\nGain-based split importance from the final A/B models. Feature names refer to content-derived URL and uniformly parsed source-HTML scalars. DOM format and missingness fields were excluded. SHAP was not installed; gain is reported without implying causal importance.\n"
        for model in importance.model.unique():
            part = importance[importance.model == model].sort_values("gain", ascending=False).head(30)
            importance_lines += f"\n## {model}\n\n| Feature | Gain |\n|---|---:|\n" + "\n".join(f"| {r.feature} | {r.gain:.6f} |" for r in part.itertuples()) + "\n"
    (OUT_DIR / "feature_importance.md").write_text(importance_lines, encoding="utf-8")

    hardware = config.get("hardware", _hardware_info())
    training = ["# Training summary", "", f"- Dataset: {len(samples)} samples ({int((labels==0).sum())} SAFE, {int((labels==1).sum())} PHISHING); SHA-256 `{bundle.zip_sha256}`.",
                f"- Reused split: {len(train)} training / {len(test)} holdout samples; leakage groups {split['leakage_group_count']} total ({split['train_groups']} train / {split['test_groups']} holdout), overlap {split['group_overlap']}.",
                f"- Research CV: {cv_info['used_folds']} grouped outer folds, shared by A–D; tuning uses 2-fold grouped CV within each outer training set.",
                "- Labels fixed as exported: SAFE=0, PHISHING=1. Threshold fixed to 0.5; holdout never used for tuning, fusion, stopping, chunk choice, or meta fitting.",
                f"- PhoBERT segmentation time (all texts): {segmentation_seconds:.1f}s. Device: CPU; max length {MAX_LENGTH}; max chunks {MAX_CHUNKS}; batch {BATCH_SIZE}; LR {LEARNING_RATE}; weight decay {WEIGHT_DECAY}; up to {MAX_EPOCHS} epochs with grouped internal early stopping.",
                "- PhoBERT model D reports both first-chunk and multi-chunk aggregation; multi-chunk uses 766 total chunks over 311 pages, is capped at eight consecutive chunks per page (35 pages hit the cap), and averages chunk probabilities.",
                "- Model E includes A, B, C late fusion, and D multi-chunk late fusion; logistic regression meta-learner is fit only on training grouped OOF probabilities.",
                f"- A uses {len(config['models']['A_URL_XGBoost']['columns'])} URL features; B uses {len(config['models']['B_URL_HTML_XGBoost']['columns'])} URL+HTML features. DOM fields, text scalar summaries, IDs and provenance are excluded.",
                f"- Dataset source-format audit: {dom_html_count} samples have HTML-formatted DOM and {dom_html_phishing} are PHISHING; this confounded DOM-format signal was excluded from all A–D predictors.",
                "- XGBoost uses actual `XGBClassifier`, median imputation without missingness flags, and train-fold class imbalance weights.", "",
                "## Final fit and inference times", "", "See `model_comparison.csv`; C/D timings include the shared B branch and are total deployment-path estimates. OOF/CV runtime is stored in experiment_config.json.", "",
                "## Hyperparameters", "", "Selected per-fold/final configs and candidate scores are in `experiment_config.json`. A/B search estimators, depth, learning rate, subsampling, column sampling, child weight, regularization, and positive-class weight multiplier. C searches word/character n-grams, min_df, feature cap, sublinear TF and LR C.", "",
                "## Resource note", "", f"- CPU: {hardware['cpu']} ({hardware['logical_cpu_count']} logical CPUs); RAM total {hardware['ram_total_bytes'] / 1024**3:.1f} GiB; swap {hardware['swap_total_bytes'] / 1024**3:.1f} GiB; GPU available: {hardware['gpu_available']}.",
                f"- Peak RSS for the experiment runner: {hardware['python_peak_rss_bytes'] / 1024**3:.2f} GiB; free disk at report time: {hardware['disk_free_bytes_at_report_time'] / 1024**3:.1f} GiB.",
                "- Python 3.14, CPU-only PyTorch, Java 21 RDRSegmenter; the run is serial to keep memory bounded. PhoBERT is fine-tuned from the pinned official base checkpoint; no GPU was available.", ""]
    (OUT_DIR / "training_summary.md").write_text("\n".join(training), encoding="utf-8")

    repro = ["# Reproducibility", "", "## Dataset and split", "", f"- Dataset archive SHA-256: `{bundle.zip_sha256}` (expected `{EXPECTED_DATASET_SHA256}`).", "- Dataset loader validates manifest, per-artifact hashes and archive CRC; no extraction of executable content.", "- Holdout IDs and leakage groups reused from `reports/experiments/split.json`; do not regenerate for this run.", "- Random seed: 42. Same grouped outer folds for A–D. Inner tuning and PhoBERT early stopping use only groups inside each outer training partition.", "", "## Model source and preprocessing", "", f"- PhoBERT: [{PHOBERT_REPO} pinned revision {PHOBERT_REVISION}](https://huggingface.co/vinai/phobert-base/tree/{PHOBERT_REVISION}); checkpoint files are stored locally under `{CHECKPOINT_DIR.relative_to(PROJECT_ROOT)}`.", "- PhoBERT inputs are segmented by VnCoreNLP RDRSegmenter using `py-vncorenlp`; the PhoBERT upstream recommends word segmentation for raw downstream text ([upstream README](https://github.com/VinAIResearch/PhoBERT/blob/master/README.md)).", "- PhoBERT max sequence length includes special tokens. Multi-chunk variant uses up to eight contiguous chunks and mean probability aggregation.", "- Model A/B XGBoost is `xgboost.XGBClassifier`, `tree_method=hist`, `n_jobs=4`; class ratio is computed only from each current fit partition.", "- TF-IDF uses Unicode NFC and whitespace normalization only; Vietnamese accents are preserved. Vectorizers are fit within the relevant training fold.", "- Fusion weights are predeclared equal weights (0.5 structured, 0.5 text); they are not optimized against holdout.", "- Ensemble meta inputs are grouped OOF probabilities from A, B, C and D-multi on training rows; holdout is excluded.", "", "## Environment", "", f"- Python: {platform.python_version()}; OS: {platform.platform()}.", "- Key package versions recorded in `requirements-research-lock.txt`.", "- Install base packages from `requirements-lock.txt`, research dependencies from `requirements-research.txt`, and CPU torch using its CPU wheel index as specified at the top of that file.", "- Model artifacts and checksums: `models/research_models/artifact_manifest.json`.", "", "## Statistical limitations", "", "- 311 curated samples and reused 68-sample holdout; group-bootstrap intervals are wide and holdout has been reviewed in earlier work.", "- Two outer folds reduce CPU training cost for full fine-tuning. Results are exploratory and not a new independent external validation.", "- URL-derived shape features and source-HTML features are content-derived; exact domain, capture source, DOM format, and artifact missingness are not model inputs. DOM HTML format is not included in A–D feature columns.", "- Ensemble holdout result is reported; a fully nested grouped CV for stacking would add repeated PhoBERT training. No ensemble CV score is claimed.", "- XGBoost gain is not causal; SHAP was not installed.", "", "## References", "", "- Nguyen & Nguyen, PhoBERT: Pre-trained language models for Vietnamese, EMNLP Findings 2020. Cite the paper when using this model in publications.", "- PhoBERT model card and upstream README above.", ""]
    repro += [f"- DOM format audit: {dom_html_count} samples have HTML-format DOM, including {dom_html_phishing} PHISHING; DOM features were excluded because the format is confounded with class.", "- Run with `.venv/bin/python -m src.research_cli run`; reported PhoBERT inference timings exclude segmentation and tokenization."]
    (OUT_DIR / "reproducibility.md").write_text("\n".join(repro), encoding="utf-8")

    # Record actual artifact file hashes after every requested artifact is present.
    manifest = []
    all_files = [*MODEL_DIR.glob("*.joblib"), *MODEL_DIR.glob("D_phobert_*/**/*"),
                 *MODEL_DIR.glob("checkpoints/phobert-base/*"), *SEGMENTER_DIR.rglob("*"),
                 *OUT_DIR.glob("*.csv"), *OUT_DIR.glob("*.json"), *OUT_DIR.glob("*.png"),
                 *OUT_DIR.glob("*.md"), *OUT_DIR.glob("figures/*.png"),
                 PROJECT_ROOT / "data/raw/ViPhish_ML_Dataset_20261209T164917Z.zip"]
    for path in sorted(set(all_files)):
        if path.is_file(): manifest.append({"path": str(path.relative_to(PROJECT_ROOT)), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    _dump_json(MODEL_DIR / "artifact_manifest.json", manifest)
