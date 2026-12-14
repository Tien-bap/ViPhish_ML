from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.features.extract import html_structural_signature


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _similar_pairs(samples, field: str, threshold: float, minimum_length: int):
    if field == "html":
        texts = [html_structural_signature(str(s[field]), max_tokens=12000)
                 if len(str(s[field])) >= minimum_length else "" for s in samples]
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)[\w:-]+", ngram_range=(1, 2),
                                     max_features=30000, dtype=np.float32, sublinear_tf=True)
    else:
        texts = [str(s[field]) if len(str(s[field])) >= minimum_length else "" for s in samples]
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1,
                                     max_features=30000, dtype=np.float32, sublinear_tf=True)
    if sum(bool(t) for t in texts) < 2:
        return []
    matrix = vectorizer.fit_transform(texts)
    sim = (matrix @ matrix.T).tocoo()
    pairs = []
    ids = [s["sample_id"] for s in samples]
    for i, j, value in zip(sim.row, sim.col, sim.data):
        if i < j and value >= threshold:
            pairs.append({"sample_id_a": ids[i], "sample_id_b": ids[j],
                          "reason": f"near_{field}", "similarity": round(float(value), 6)})
    return pairs


def detect_duplicates_and_groups(samples: list[dict], text_threshold: float = 0.985,
                                 html_threshold: float = 0.985) -> dict:
    """Join domain, exact artifact and very high similarity families for leakage grouping."""
    ids = [s["sample_id"] for s in samples]
    uf = UnionFind(ids)
    pairs: dict[tuple[int, int], dict] = {}
    domains = defaultdict(list)
    hashes = defaultdict(list)
    urls = defaultdict(list)
    for s in samples:
        domains[s["domain_group"]].append(s["sample_id"])
        urls[s["url"].strip().lower().rstrip("/")].append(s["sample_id"])
        for key in ("source_html", "rendered_dom", "visible_text"):
            hashes[s["artifact_hashes"][key]].append(s["sample_id"])
    for bucket in domains.values():
        for other in bucket[1:]:
            uf.union(bucket[0], other)
    for reason, buckets in (("same_url", urls), ("exact_artifact_hash", hashes)):
        for bucket in buckets.values():
            for i in range(len(bucket)):
                for j in range(i + 1, len(bucket)):
                    a, b = sorted((bucket[i], bucket[j]))
                    item = pairs.setdefault((a, b), {"sample_id_a": a, "sample_id_b": b, "reasons": []})
                    item["reasons"].append(reason)
                    uf.union(a, b)
    for field, threshold, min_len in (("visible_text", text_threshold, 100), ("html", html_threshold, 300)):
        for match in _similar_pairs(samples, field, threshold, min_len):
            a, b = sorted((match["sample_id_a"], match["sample_id_b"]))
            item = pairs.setdefault((a, b), {"sample_id_a": a, "sample_id_b": b, "reasons": []})
            item["reasons"].append(match["reason"])
            item[f"{field}_similarity"] = match["similarity"]
            uf.union(a, b)
    buckets = defaultdict(list)
    for sample_id in ids:
        buckets[uf.find(sample_id)].append(sample_id)
    group_for = {}
    groups = []
    for number, members in enumerate(sorted((sorted(v) for v in buckets.values()), key=lambda xs: xs[0]), start=1):
        name = f"G{number:04d}"
        groups.append({"group_id": name, "sample_ids": members, "size": len(members)})
        for sample_id in members:
            group_for[sample_id] = name
    labels = {s["sample_id"]: s["label"] for s in samples}
    collisions = []
    for group in groups:
        labs = sorted({labels[x] for x in group["sample_ids"]})
        if len(labs) > 1:
            collisions.append({**group, "labels": labs, "warning": "same leakage group contains both labels"})
    pair_rows = sorted(pairs.values(), key=lambda x: (x["sample_id_a"], x["sample_id_b"]))
    return {
        "group_for_sample": group_for, "groups": groups, "pairs": pair_rows,
        "same_domain_buckets": sum(len(v) > 1 for v in domains.values()),
        "pair_count": len(pair_rows), "cross_label_collisions": collisions,
        "text_similarity_threshold": text_threshold, "html_similarity_threshold": html_threshold,
        "groups_created_by_domain_and_content": len(groups),
        "largest_groups": sorted(groups, key=lambda x: (-x["size"], x["group_id"]))[:20],
    }
