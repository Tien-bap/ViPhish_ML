# Model artifacts

The artifacts below are approved for this private repository. The frozen
dataset archive, raw HTML/DOM/screenshots/visible text, and per-sample prediction
reports are excluded. Model and dataset checksums are listed in
[`manifest.json`](manifest.json) and [`SHA256SUMS`](SHA256SUMS).

## Five independent baseline models

Each bundle contains a fitted scikit-learn Pipeline and `metadata.json`.
Imputation and scaling are serialized with the estimator. Every final model
was fit on the same 243-row training partition. Feature groups were selected
from grouped CV on training data; the fixed 68-row holdout was not used for
selection or preprocessing.

| Model | Feature group | Features | Path |
|---|---|---:|---|
| Dummy prior | URL_ONLY | 18 | `baseline/dummy_url_only/` |
| Logistic Regression | URL_HTML | 42 | `baseline/url_html_logistic_regression/` |
| Random Forest | URL_ONLY | 18 | `baseline/url_only_random_forest/` |
| Linear SVM | URL_HTML | 42 | `baseline/url_html_linear_svm/` |
| Gradient Boosting | URL_ONLY | 18 | `baseline/url_only_gradient_boosting/` |

[`baseline/metadata.json`](baseline/metadata.json) summarizes all five bundles.
[`baseline/cv_model_comparison.csv`](baseline/cv_model_comparison.csv) preserves
the aggregate metrics for the original 35 estimator/group combinations. DOM
groups remain marked exploratory because DOM source format is confounded with
the label. The per-model metadata records the CV selection score, complete
feature ordering, estimator parameters, split version, environment versions,
holdout metrics, size and SHA-256.

Load each trained pipeline without running prediction:

```python
import joblib

model_paths = {
    "dummy": "artifacts/baseline/dummy_url_only/model.joblib",
    "logistic_regression": "artifacts/baseline/url_html_logistic_regression/model.joblib",
    "random_forest": "artifacts/baseline/url_only_random_forest/model.joblib",
    "linear_svm": "artifacts/baseline/url_html_linear_svm/model.joblib",
    "gradient_boosting": "artifacts/baseline/url_only_gradient_boosting/model.joblib",
}
models = {name: joblib.load(path) for name, path in model_paths.items()}
```

The 42 URL_HTML columns come from the URL and HTML prefixes in
`datasets/features/numeric_v2.csv`; the URL_ONLY models use its 18 URL columns.
This release does not include a raw-input or website inference wrapper.

## Curated feature dataset

The 311-row, 67-feature numeric dataset is in
[`../datasets/features/numeric_v2.csv`](../datasets/features/numeric_v2.csv),
with schema, label mapping, split and provenance in
[`../datasets/metadata/numeric_v2.json`](../datasets/metadata/numeric_v2.json).
Its SHA-256 is
`104e8dab83485d6ff7f3695e840f86e3b037c8e1e485cd236981da6d8ff5cf8b`.
CSV float values were written at 17 significant digits; use pandas
`read_csv(..., float_precision="round_trip")` for exact restoration.

The table preserves sample IDs, labels, an opaque leakage-group token and the
fixed train/holdout assignment. It includes URL, HTML, DOM and scalar text
features, but no raw page content. Raw `visible_text` was withheld after a
safety scan found contact-like strings. `dom_truncated` was withheld because
its missingness exposes source format and is confounded with the label. The
TEXT_ONLY TF-IDF and DOM-containing historical groups therefore cannot be
reconstructed from the released table. Their original aggregate CV rows remain
in the comparison file, clearly marked as exploratory or incomplete.

## Verify and download

Users need read access to the private repository. Git LFS is needed for the two
PhoBERT checkpoints.

```bash
git lfs install
git clone --branch develop https://github.com/Tien-bap/ViPhish_ML.git
cd ViPhish_ML
git lfs pull
sha256sum -c artifacts/SHA256SUMS
```

The baseline model and feature files are small enough for ordinary Git. Only
the two roughly 540 MB PhoBERT weights use Git LFS.

## Rebuild the five selected baselines

Use the curated dataset and the already-selected feature group for each model:

```bash
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m src.retrain_baselines --output models/retrained_baseline
```

This command trains the five fixed pipelines and writes separate joblib and
metadata files under the ignored `models/` directory. It does not rerun the 35
CV experiments or use the holdout for fitting or selection. The optional
`--evaluate-holdout` flag calculates metrics on the fixed holdout; do not use
those metrics to tune or select models. The command is training support, not
an inference CLI/API.

To rerun the original full baseline experiment from the separately authorized
Frozen Dataset ZIP, see the `src.cli train` instructions in the repository
README. That run performs all 35 CV comparisons and is not required to load or
rebuild the five release bundles.

## Other published model artifacts

```text
artifacts/research/
  A_URL_XGBoost/{model.joblib,metadata.json}
  B_URL_HTML_XGBoost/{model.joblib,metadata.json}
  D_PhoBERT_First/{config.json,model.safetensors,metadata.json}
  D_PhoBERT_Multi/{config.json,model.safetensors,metadata.json}
artifacts/shared/phobert-tokenizer/  tokenizer, BPE codes, vocabulary, config
artifacts/licenses/PhoBERT-MIT-LICENSE.txt
artifacts/catalog.json               published and withheld model inventory
artifacts/manifest.json               sizes, SHA-256 and provenance
```

The published A and B joblib pipelines include fitted preprocessing. PhoBERT
files are text branches; the D metrics in the catalog are for late fusion with
model B at 0.5/0.5. Pretrained PhoBERT base weights are not included. VnCoreNLP
RDRSegmenter 1.2 is an external GPL-3.0-or-later dependency and is not bundled.

## Withheld artifacts

- `C_TFIDF_LateFusion`: its fitted vocabulary contains numeric/contact-like
  features and remains local pending data-owner review.
- `E_Stacking_A_to_D`: the source file includes 243×4 OOF training values and
  depends on withheld C.
- The initial ALL_FEATURES baseline: DOM format is confounded with PHISHING;
  its duplicate saved files have identical checksums.

The repository remains private. The feature dataset is derived content and
does not substitute for authorization to access the original dataset.
