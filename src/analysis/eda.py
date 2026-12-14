from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu


def _bh_adjust(p_values):
    p = np.nan_to_num(np.asarray(p_values, dtype=float), nan=1.0, posinf=1.0, neginf=1.0)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty_like(ranked)
    result[order] = np.minimum(ranked, 1.0)
    return result


def run_eda(samples, features: pd.DataFrame, out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    figures, tables = out_dir / "figures", out_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    labels = pd.DataFrame({"sample_id": [s["sample_id"] for s in samples],
                           "label": [s["label"] for s in samples],
                           "binary_label": [s["binary_label"] for s in samples],
                           "dom_format": [s["dom_format"].upper() for s in samples],
                           "domain_group": [s["domain_group"] for s in samples]}).set_index("sample_id")
    data = features.join(labels)
    count = data["label"].value_counts().rename_axis("label").reset_index(name="samples")
    count.to_csv(tables / "class_distribution.csv", index=False)
    dom_format_counts = pd.crosstab(labels["dom_format"], labels["label"]).reindex(
        index=["JSON", "HTML"], columns=["PHISHING", "SAFE"], fill_value=0)
    dom_format_counts.to_csv(tables / "dom_format_by_label.csv")
    domain = data.groupby(["domain_group", "label"]).size().unstack(fill_value=0)
    domain["total"] = domain.sum(axis=1)
    domain.sort_values("total", ascending=False).to_csv(tables / "domain_distribution.csv")
    domain_with_labels = domain.drop(columns="total", errors="ignore")
    domain_with_labels["total"] = domain_with_labels.sum(axis=1)
    domain_with_labels["label_purity"] = domain_with_labels[["PHISHING", "SAFE"]].max(axis=1) / domain_with_labels["total"]
    domain_with_labels.sort_values("total", ascending=False).to_csv(tables / "domain_label_concentration.csv")

    numeric_columns = list(features.columns)
    summary = data.groupby("label")[numeric_columns].agg(["count", "mean", "median", "std"])
    summary.to_csv(tables / "feature_summary_by_label.csv")
    tests = []
    for col in numeric_columns:
        ph = features.loc[labels["binary_label"] == 1, col].dropna().values
        safe = features.loc[labels["binary_label"] == 0, col].dropna().values
        if len(ph) and len(safe):
            u, p = mannwhitneyu(ph, safe, alternative="two-sided")
            tests.append({"feature": col, "phishing_n": len(ph), "safe_n": len(safe),
                          "phishing_median": float(np.median(ph)), "safe_median": float(np.median(safe)),
                          "mann_whitney_u": float(u), "p_value_exploratory": float(p)})
    if tests:
        adj = _bh_adjust([x["p_value_exploratory"] for x in tests])
        for row, q in zip(tests, adj):
            row["p_value_bh_adjusted_exploratory"] = float(q)
    test_df = pd.DataFrame(tests).sort_values("p_value_bh_adjusted_exploratory")
    test_df.to_csv(tables / "feature_group_comparison.csv", index=False)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=count, x="label", y="samples", hue="label", legend=False, ax=ax, palette="Set2")
    ax.set_title("Số lượng mẫu theo nhãn"); ax.set_xlabel("Nhãn"); ax.set_ylabel("Số mẫu")
    fig.tight_layout(); fig.savefig(figures / "class_distribution.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    dom_format_counts.plot.bar(stacked=True, ax=ax, color=["#d95f02", "#1b9e77"])
    ax.set_title("DOM artifact format theo nhãn"); ax.set_xlabel("DOM format"); ax.set_ylabel("Số mẫu")
    fig.tight_layout(); fig.savefig(figures / "dom_format_by_label.png", dpi=160); plt.close(fig)

    for col, title in (("url_length", "Độ dài URL"), ("html_length", "Độ dài HTML"),
                       ("html_form_count", "Số form trong HTML"),
                       ("html_password_input_count", "Số ô mật khẩu"),
                       ("html_script_count", "Số script"),
                       ("html_external_link_count", "Số liên kết ngoài"),
                       ("text_char_count", "Độ dài visible text")):
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(data=data, x=col, hue="label", bins=25, element="step", stat="density",
                     common_norm=False, ax=ax)
        ax.set_title(title); fig.tight_layout()
        fig.savefig(figures / f"hist_{col}.png", dpi=160); plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=data, x="label", y=col, hue="label", legend=False, ax=ax)
        ax.set_title(title); fig.tight_layout()
        fig.savefig(figures / f"box_{col}.png", dpi=160); plt.close(fig)

    top_domains = data["domain_group"].value_counts().head(15).sort_values()
    fig, ax = plt.subplots(figsize=(8, max(4, len(top_domains) * .28)))
    top_domains.plot.barh(ax=ax); ax.set_xlabel("Số mẫu"); ax.set_ylabel("Domain group")
    ax.set_title("15 nhóm domain có nhiều mẫu nhất"); fig.tight_layout()
    fig.savefig(figures / "top_domain_groups.png", dpi=160); plt.close(fig)

    corr_cols = [c for c in numeric_columns if features[c].nunique(dropna=True) > 1]
    correlation = features[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(max(12, len(corr_cols) * .3), max(10, len(corr_cols) * .28)))
    sns.heatmap(correlation, cmap="vlag", center=0, ax=ax, xticklabels=True, yticklabels=True)
    ax.set_title("Tương quan Spearman giữa đặc trưng số")
    fig.tight_layout(); fig.savefig(figures / "feature_correlation_heatmap.png", dpi=160); plt.close(fig)

    lang = pd.DataFrame({"label": labels["label"],
                         "Vietnamese indicator": features["text_has_vietnamese_indicator"],
                         "Latin indicator": features["text_has_latin"]}).groupby("label").mean()
    lang.to_csv(tables / "language_indicators_by_label.csv")
    report = {
        "sample_count": len(samples), "class_distribution": {k: int(v) for k, v in labels["label"].value_counts().items()},
        "dom_format_by_label": {index: {column: int(value) for column, value in row.items()}
                                for index, row in dom_format_counts.iterrows()},
        "unique_domain_groups": int(labels["domain_group"].nunique()),
        "single_sample_domain_groups": int((data["domain_group"].value_counts() == 1).sum()),
        "domain_group_label_purity_sample_weighted": float((domain_with_labels["label_purity"] * domain_with_labels["total"]).sum() / len(samples)),
        "samples_on_single_label_domain_groups": int(domain_with_labels.loc[domain_with_labels["label_purity"] == 1, "total"].sum()),
        "cross_label_domain_groups": int((domain_with_labels["label_purity"] < 1).sum()),
        "language_indicator_means": lang.to_dict(), "feature_count": len(numeric_columns),
        "top_exploratory_differences": test_df.head(15).to_dict(orient="records"),
        "note": "Mann-Whitney p-values are exploratory, adjusted by Benjamini-Hochberg; they are not evidence of predictive performance or causality.",
    }
    (out_dir / "eda_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
