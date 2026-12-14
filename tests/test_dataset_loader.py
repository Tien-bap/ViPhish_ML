import hashlib
import json
import zipfile

import pytest

from src.dataset.loader import DatasetValidationError, load_dataset, validate_dom_json


def _make_zip(path, break_artifact_hash=False):
    samples = []
    entries = {}
    label_rows = [(101, "PHISHING", "https://login-example.test/"),
                  (202, "SAFE", "https://shop-example.test/")]
    for sample_id, label, url in label_rows:
        artifacts = {
            "source_html": b"<html><body>fixture page</body></html>",
            "rendered_dom": json.dumps({"title": "Fixture", "meta": [], "forms": [], "inputs": [],
                                         "links": [], "buttons": [], "iframes": [], "visible_text": "Fixture text",
                                         "structure": [{"tag": "html", "attributes": {}, "children": 1},
                                                       {"tag": "body", "attributes": {}, "children": 0}],
                                         "truncated": False}).encode(),
            "visible_text": f"Fixture page {sample_id}".encode(),
            "screenshot": b"\x89PNG\r\n\x1a\nfixture",
        }
        artifact_paths, hashes, sources = {}, {}, {}
        for key, payload in artifacts.items():
            digest = hashlib.sha256(payload).hexdigest()
            hash_value = "0" * 64 if break_artifact_hash and key == "source_html" and sample_id == 101 else digest
            ext = {"source_html": "html", "rendered_dom": "json", "visible_text": "txt", "screenshot": "png"}[key]
            member = f"data/artifacts/{hash_value[:2]}/{hash_value}/{key}.{ext}"
            entries[member] = payload
            artifact_paths[key], hashes[key] = member, hash_value
            sources[key] = {"sha256": digest, "source": "fixture"}
        metadata = {"sample_id": sample_id, "url": url, "label": label,
                    "binary_label": 1 if label == "PHISHING" else 0,
                    "stage_c": label, "stage_d": "INCLUDE", "artifact_paths": artifact_paths,
                    "artifact_sources": sources}
        directory = f"data/samples/{sample_id}"
        entries[f"{directory}/metadata.json"] = json.dumps(metadata).encode()
        samples.append({"sample_id": sample_id, "url": url, "label": label, "directory": directory,
                        "artifacts": artifact_paths, "sha256": hashes})
    unique = len(set(hashlib.sha256(v).hexdigest() for k, v in entries.items() if "/metadata.json" not in k))
    manifest = {"total_samples": 2, "labels": {"PHISHING": 1, "SAFE": 1}, "samples": samples,
                "artifact_storage": {"mode": "content_addressed_by_sha256", "artifact_references": 8,
                                     "unique_artifact_payloads": unique}}
    summary = {"artifact_completeness": {"ERROR": 0, "INCOMPLETE": 2, "VALID": 2}}
    entries["data/manifest.json"] = json.dumps(manifest).encode()
    entries["data/dataset_summary.json"] = json.dumps(summary).encode()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)


def test_loader_validates_content_addressed_fixture(tmp_path):
    archive = tmp_path / "fixture.zip"
    _make_zip(archive)
    result = load_dataset(archive, expected_sha256=None)
    assert len(result.samples) == 2
    assert result.validation["artifact_payloads_hash_verified"] == 5
    assert result.validation["labels"] == {"PHISHING": 1, "SAFE": 1}


def test_loader_rejects_artifact_hash_mismatch(tmp_path):
    archive = tmp_path / "broken.zip"
    _make_zip(archive, break_artifact_hash=True)
    with pytest.raises(DatasetValidationError, match="content-addressed path mismatch|SHA-256 mismatch"):
        load_dataset(archive, expected_sha256=None)


def test_loader_reads_existing_extracted_directory(tmp_path):
    archive = tmp_path / "fixture.zip"
    root = tmp_path / "expanded"
    _make_zip(archive)
    root.mkdir()
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(root)
    result = load_dataset(root, expected_sha256=None)
    assert result.validation["source_type"] == "directory"
    assert result.zip_sha256 is None
    assert len(result.samples) == 2


def test_dom_json_schema_is_checked():
    fixture = {"title": "x", "meta": [], "forms": [], "inputs": [], "links": [],
               "buttons": [], "iframes": [], "visible_text": "x", "structure": [], "truncated": False}
    assert validate_dom_json(fixture, 5)["structure_nodes"] == 0
    fixture["structure"] = [{"tag": "html", "attributes": {}, "children": "bad"}]
    with pytest.raises(DatasetValidationError, match="malformed DOM structure"):
        validate_dom_json(fixture, 5)
