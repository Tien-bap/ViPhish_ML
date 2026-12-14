# Curated feature dataset

`features/numeric_v2.csv` is the approved, derived feature table for the five
published baselines. It contains 311 rows, the original sample ID and label,
the fixed grouped train/holdout assignment, opaque leakage-group tokens, and 67
numeric scalar features. `metadata/numeric_v2.json` records the ordered schema,
label mapping, source dataset checksum, split provenance, and file checksum.

The table contains no URL, HTML, DOM, screenshot, or visible page text. Two
source-cache columns are intentionally absent:

- `visible_text` contained URL, email, and phone-like strings, so raw text was
  withheld.
- `dom_truncated` directly marked a source-format distinction confounded with
  the PHISHING label, so it was withheld.

The URL, HTML, DOM, and scalar text feature families remain identifiable by
their column prefixes. The released rows support URL_ONLY, HTML_ONLY, and
URL_HTML baseline training. TEXT_ONLY TF-IDF and DOM-containing comparisons
cannot be reconstructed from this safe subset; the original aggregate CV table
is retained at `../artifacts/baseline/cv_model_comparison.csv`. DOM-containing
results are exploratory because of source-format confounding.

Read the data and schema without loading any raw source content:

```python
import json
import pandas as pd

features = pd.read_csv("datasets/features/numeric_v2.csv", float_precision="round_trip")
with open("datasets/metadata/numeric_v2.json", encoding="utf-8") as stream:
    metadata = json.load(stream)

url_html_columns = [
    column for column in metadata["feature_columns"]
    if column.startswith(("url_", "html_"))
]
assert features[url_html_columns].shape == (311, 42)
```

The `split` and `leakage_group_id` columns are provenance fields, not model
features. The same group token never appears in both partitions. Feature
extraction is stateless per sample; imputation and scaling are fitted inside
each training Pipeline on the train partition only.

The dataset and model bundles are intended for the private repository and the
authorized research workflow. The frozen dataset ZIP and raw sample content
are not included.
