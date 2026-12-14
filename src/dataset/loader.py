"""Safe, read-only loader for ViPhish's content-addressed ML ZIP."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import ipaddress
import json
from pathlib import Path, PurePosixPath
import re
import stat
import urllib.parse
import zipfile

EXPECTED_DATASET_SHA256 = "d313bcd3fbad6934486da04ab1e54987b38e0a7a772baa29337cff166faba32f"
LABEL_TO_BINARY = {"SAFE": 0, "PHISHING": 1}
ARTIFACT_KEYS = ("source_html", "rendered_dom", "visible_text", "screenshot")
MAX_ZIP_UNCOMPRESSED_BYTES = 8 * 1024**3
MAX_MEMBER_BYTES = 256 * 1024**2
MAX_COMPRESSION_RATIO = 1000
_HOST_MULTI_SUFFIXES = frozenset({
    "com.vn", "net.vn", "org.vn", "edu.vn", "gov.vn", "ac.vn", "biz.vn", "info.vn",
    "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "org.au", "edu.au",
    "co.nz", "org.nz", "ac.nz", "com.sg", "com.my", "com.ph", "com.hk", "com.tw",
    "co.jp", "co.kr", "com.cn", "net.cn", "org.cn", "com.br", "com.mx", "com.tr",
    # Common hosted-site suffixes: each customer/project subdomain is its own family.
    "github.io", "gitlab.io", "vercel.app", "netlify.app", "workers.dev", "pages.dev",
    "blogspot.com", "weebly.com", "wixsite.com", "web.app", "firebaseapp.com",
    "herokuapp.com", "onrender.com", "glitch.me", "surge.sh", "notion.site",
})


class DatasetValidationError(ValueError):
    """Raised when archive structure, content, label or hash validation fails."""


@dataclass(frozen=True)
class DatasetBundle:
    zip_path: Path
    zip_sha256: str | None
    zip_bytes: int
    manifest: dict
    summary: dict
    samples: list[dict]
    validation: dict


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _archive_path(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise DatasetValidationError(f"Invalid archive path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise DatasetValidationError(f"Unsafe archive path: {value!r}")
    return path.as_posix()


def hostname_from_url(url: str) -> str:
    try:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname
        if parsed.scheme.lower() not in ("http", "https") or not host:
            return ""
        return host.rstrip(".").encode("idna").decode("ascii").lower()
    except (UnicodeError, ValueError):
        return ""


def registrable_domain(hostname: str) -> str:
    """Deterministic offline domain grouping with explicit common compound suffixes.

    This is used for leakage groups only, never for DNS/WHOIS or network access.
    Exact hostnames are retained as the fallback for IPs and single-label hosts.
    """
    if not hostname:
        return ""
    try:
        return ipaddress.ip_address(hostname).compressed.lower()
    except ValueError:
        pass
    labels = hostname.lower().rstrip(".").split(".")
    if len(labels) < 2:
        return hostname.lower()
    suffix2 = ".".join(labels[-2:])
    suffix_len = 2 if suffix2 in _HOST_MULTI_SUFFIXES else 1
    if len(labels) <= suffix_len:
        return hostname.lower()
    return ".".join(labels[-(suffix_len + 1):])


def validate_dom_json(dom: object, sample_id: int) -> dict:
    """Validate the observed ViPhish browser extraction schema without guessing."""
    required_lists = ("meta", "forms", "inputs", "links", "buttons", "iframes", "structure")
    if not isinstance(dom, dict):
        raise DatasetValidationError(f"Sample {sample_id}: JSON DOM root must be an object")
    for key in required_lists:
        if not isinstance(dom.get(key), list):
            raise DatasetValidationError(f"Sample {sample_id}: DOM field {key!r} must be a list")
    if not isinstance(dom.get("title"), str) or not isinstance(dom.get("truncated"), bool):
        raise DatasetValidationError(f"Sample {sample_id}: unexpected DOM title/truncated schema")
    if not isinstance(dom.get("visible_text"), (str, type(None))):
        raise DatasetValidationError(f"Sample {sample_id}: unexpected DOM visible_text schema")
    for key in ("meta", "forms", "inputs", "links", "buttons", "iframes"):
        if not all(isinstance(row, dict) and isinstance(row.get("tag"), str) for row in dom[key]):
            raise DatasetValidationError(f"Sample {sample_id}: malformed DOM list {key!r}")
    for row in dom["structure"]:
        if not (isinstance(row, dict) and isinstance(row.get("tag"), str)
                and isinstance(row.get("attributes"), dict)
                and isinstance(row.get("children"), int) and row["children"] >= 0):
            raise DatasetValidationError(f"Sample {sample_id}: malformed DOM structure node")
    return {"format": "json", "keys": sorted(dom), "structure_nodes": len(dom["structure"]),
            "truncated": dom["truncated"]}


def _read_member(archive: zipfile.ZipFile, member: str, info_by_name: dict) -> bytes:
    member = _archive_path(member)
    info = info_by_name.get(member)
    if info is None:
        raise DatasetValidationError(f"Referenced artifact is missing from ZIP: {member}")
    if info.file_size <= 0 or info.file_size > MAX_MEMBER_BYTES:
        raise DatasetValidationError(f"Artifact size is outside supported bounds: {member}")
    payload = archive.read(member)
    if len(payload) != info.file_size:
        raise DatasetValidationError(f"ZIP member size mismatch: {member}")
    return payload


def _validate_screenshot(payload: bytes, sample_id: int) -> str:
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if payload.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if payload.startswith(b"RIFF") and payload[8:12] == b"WEBP":
        return "webp"
    raise DatasetValidationError(f"Sample {sample_id}: unsupported screenshot signature")


def _decode_utf8(payload: bytes, member: str, sample_id: int) -> str:
    try:
        return payload.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(f"Sample {sample_id}: invalid UTF-8 in {member}") from exc


def _json_member(archive: zipfile.ZipFile, member: str, info_by_name: dict) -> dict:
    payload = _read_member(archive, member, info_by_name)
    try:
        value = json.loads(_decode_utf8(payload, member, 0))
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"Invalid JSON: {member}") from exc
    if not isinstance(value, dict):
        raise DatasetValidationError(f"Expected JSON object at {member}")
    return value


class _DirectoryArchive:
    """Read-only archive adapter for an already extracted dataset directory."""
    def __init__(self, root: Path):
        self.root = root.resolve(strict=True)
        self._infos = []
        for path in self.root.rglob("*"):
            if path.is_symlink():
                raise DatasetValidationError(f"Dataset directory contains a symlink: {path}")
            if path.is_file():
                rel = _archive_path(path.relative_to(self.root).as_posix())
                info = zipfile.ZipInfo(rel)
                info.file_size = path.stat().st_size
                info.compress_size = info.file_size
                info.external_attr = stat.S_IFREG << 16
                self._infos.append(info)
        self._by_name = {info.filename: info for info in self._infos}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def infolist(self):
        return list(self._infos)

    def testzip(self):
        return None

    def read(self, member):
        member = _archive_path(member)
        if member not in self._by_name:
            raise KeyError(member)
        path = (self.root / member).resolve(strict=True)
        if self.root not in path.parents or path.is_symlink() or not path.is_file():
            raise DatasetValidationError(f"Unsafe dataset directory member: {member}")
        return path.read_bytes()


def load_dataset(zip_path: str | Path, expected_sha256: str | None = EXPECTED_DATASET_SHA256) -> DatasetBundle:
    """Read and fully validate a ZIP or existing directory; never extracts or runs content."""
    zip_path = Path(zip_path).resolve(strict=True)
    is_directory = zip_path.is_dir()
    if not is_directory and not zip_path.is_file():
        raise DatasetValidationError(f"Not a file or directory: {zip_path}")
    if is_directory:
        zip_digest = None
        source_bytes = sum(p.stat().st_size for p in zip_path.rglob("*") if p.is_file() and not p.is_symlink())
        archive = _DirectoryArchive(zip_path)
    else:
        zip_digest = sha256_file(zip_path)
        if expected_sha256 and zip_digest.lower() != expected_sha256.lower():
            raise DatasetValidationError(
                f"Dataset ZIP SHA-256 mismatch: expected {expected_sha256}, got {zip_digest}")
        source_bytes = zip_path.stat().st_size
        if source_bytes <= 0:
            raise DatasetValidationError("ZIP file is empty")
        try:
            archive = zipfile.ZipFile(zip_path, "r")
        except (OSError, zipfile.BadZipFile) as exc:
            raise DatasetValidationError(f"Cannot read ZIP: {exc}") from exc
    with archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise DatasetValidationError("ZIP contains duplicate entry names")
        info_by_name = {}
        total_uncompressed = 0
        for info in infos:
            if info.is_dir():
                continue
            name = _archive_path(info.filename)
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise DatasetValidationError(f"ZIP symlink entries are not allowed: {name}")
            if info.file_size > MAX_MEMBER_BYTES:
                raise DatasetValidationError(f"ZIP member exceeds size limit: {name}")
            if info.compress_size and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO:
                raise DatasetValidationError(f"ZIP member compression ratio is too high: {name}")
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise DatasetValidationError("ZIP expands beyond the configured size limit")
            info_by_name[name] = info
        for required in ("data/manifest.json", "data/dataset_summary.json"):
            if required not in info_by_name:
                raise DatasetValidationError(f"Missing required manifest: {required}")
        corrupt = archive.testzip()
        if corrupt:
            raise DatasetValidationError(f"ZIP CRC error in {corrupt}")

        manifest = _json_member(archive, "data/manifest.json", info_by_name)
        summary = _json_member(archive, "data/dataset_summary.json", info_by_name)
        if not isinstance(manifest.get("samples"), list):
            raise DatasetValidationError("Manifest samples must be a list")
        if manifest.get("artifact_storage", {}).get("mode") != "content_addressed_by_sha256":
            raise DatasetValidationError("Unsupported artifact storage mode")
        if summary.get("artifact_completeness", {}).get("ERROR", 0) != 0:
            raise DatasetValidationError("Exporter summary reports artifact errors")
        if summary.get("artifact_completeness", {}).get("INCOMPLETE", 0) != 2:
            raise DatasetValidationError("Expected exporter to retain two quarantined samples")

        referenced_names = {"data/manifest.json", "data/dataset_summary.json"}
        seen_ids = set()
        samples = []
        payload_cache: dict[str, bytes] = {}
        payload_hashes: dict[str, str] = {}
        shared_hash_references = Counter()
        label_counts = Counter()
        domains = Counter()
        dom_formats = Counter()
        dom_schemas = Counter()
        sample_artifact_hashes = Counter()
        uncompressed_artifact_bytes = 0

        for outer in manifest["samples"]:
            if not isinstance(outer, dict):
                raise DatasetValidationError("Manifest sample rows must be objects")
            try:
                sample_id = int(outer["sample_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise DatasetValidationError("Invalid sample ID") from exc
            if sample_id <= 0 or sample_id in seen_ids:
                raise DatasetValidationError(f"Duplicate/invalid sample ID: {sample_id}")
            seen_ids.add(sample_id)
            label = str(outer.get("label") or "").upper()
            if label not in LABEL_TO_BINARY:
                raise DatasetValidationError(f"Sample {sample_id}: unsupported label {label!r}")
            url = outer.get("url")
            host = hostname_from_url(url) if isinstance(url, str) else ""
            if not host:
                raise DatasetValidationError(f"Sample {sample_id}: URL is not a valid HTTP(S) URL")
            domain = registrable_domain(host)
            sample_dir = _archive_path(outer.get("directory"))
            metadata_member = _archive_path(f"{sample_dir}/metadata.json")
            referenced_names.add(metadata_member)
            metadata = _json_member(archive, metadata_member, info_by_name)
            if int(metadata.get("sample_id", -1)) != sample_id:
                raise DatasetValidationError(f"Sample {sample_id}: metadata sample ID mismatch")
            if metadata.get("url") != url or metadata.get("label") != label:
                raise DatasetValidationError(f"Sample {sample_id}: URL/label metadata mismatch")
            if metadata.get("binary_label") != LABEL_TO_BINARY[label]:
                raise DatasetValidationError(f"Sample {sample_id}: binary label mapping mismatch")
            if metadata.get("stage_d") != "INCLUDE" or metadata.get("stage_c") != label:
                raise DatasetValidationError(f"Sample {sample_id}: Stage C/D metadata mismatch")
            artifact_paths = outer.get("artifacts")
            artifact_hashes = outer.get("sha256")
            if not isinstance(artifact_paths, dict) or set(artifact_paths) != set(ARTIFACT_KEYS):
                raise DatasetValidationError(f"Sample {sample_id}: artifact path keys mismatch")
            if not isinstance(artifact_hashes, dict) or set(artifact_hashes) != set(ARTIFACT_KEYS):
                raise DatasetValidationError(f"Sample {sample_id}: artifact hash keys mismatch")
            if metadata.get("artifact_paths") != artifact_paths:
                raise DatasetValidationError(f"Sample {sample_id}: metadata artifact_paths mismatch")
            metadata_sources = metadata.get("artifact_sources")
            if not isinstance(metadata_sources, dict) or set(metadata_sources) != set(ARTIFACT_KEYS):
                raise DatasetValidationError(f"Sample {sample_id}: artifact_sources schema mismatch")

            artifacts = {}
            for key in ARTIFACT_KEYS:
                member = _archive_path(artifact_paths[key])
                referenced_names.add(member)
                expected_hash = artifact_hashes[key]
                expected_member = f"data/artifacts/{expected_hash[:2]}/{expected_hash}/"
                if not member.startswith(expected_member):
                    raise DatasetValidationError(f"Sample {sample_id}: content-addressed path mismatch for {key}")
                if member not in payload_cache:
                    payload_cache[member] = _read_member(archive, member, info_by_name)
                    payload_hashes[member] = sha256_bytes(payload_cache[member])
                payload = payload_cache[member]
                digest = payload_hashes[member]
                if digest != expected_hash:
                    raise DatasetValidationError(f"Sample {sample_id}: SHA-256 mismatch for {key}")
                expected_source_hash = metadata_sources[key].get("sha256")
                if expected_source_hash and expected_source_hash != digest:
                    raise DatasetValidationError(f"Sample {sample_id}: source SHA-256 mismatch for {key}")
                shared_hash_references[digest] += 1
                sample_artifact_hashes[key] = digest
                uncompressed_artifact_bytes += len(payload)
                artifacts[key] = payload

            html = _decode_utf8(artifacts["source_html"], artifact_paths["source_html"], sample_id)
            visible_text = _decode_utf8(artifacts["visible_text"], artifact_paths["visible_text"], sample_id)
            if not visible_text.strip():
                raise DatasetValidationError(f"Sample {sample_id}: visible text is empty")
            dom_member = artifact_paths["rendered_dom"]
            if dom_member.lower().endswith(".json"):
                try:
                    dom = json.loads(_decode_utf8(artifacts["rendered_dom"], dom_member, sample_id))
                except json.JSONDecodeError as exc:
                    raise DatasetValidationError(f"Sample {sample_id}: malformed DOM JSON") from exc
                schema = validate_dom_json(dom, sample_id)
                dom_formats["json"] += 1
                dom_schemas[tuple(schema["keys"])] += 1
            else:
                dom = _decode_utf8(artifacts["rendered_dom"], dom_member, sample_id)
                if not re.search(r"<\s*[a-zA-Z][^>]*>", dom):
                    raise DatasetValidationError(f"Sample {sample_id}: DOM HTML has no markup")
                dom_formats["html"] += 1
            screenshot_format = _validate_screenshot(artifacts["screenshot"], sample_id)
            label_counts[label] += 1
            domains[domain] += 1
            samples.append({
                "sample_id": sample_id, "url": url, "hostname": host, "domain_group": domain,
                "label": label, "binary_label": LABEL_TO_BINARY[label],
                "html": html, "dom": dom, "dom_format": "json" if isinstance(dom, dict) else "html",
                "visible_text": visible_text, "artifact_hashes": dict(artifact_hashes),
                "artifact_paths": dict(artifact_paths), "artifact_sources": metadata_sources,
                "screenshot_format": screenshot_format, "screenshot_bytes": len(artifacts["screenshot"]),
                "metadata": metadata,
            })

        if len(samples) != manifest.get("total_samples"):
            raise DatasetValidationError("Manifest total_samples does not match sample rows")
        expected_labels = manifest.get("labels", {})
        if dict(label_counts) != expected_labels:
            raise DatasetValidationError(f"Manifest label counts mismatch: {dict(label_counts)}")
        if set(label_counts) != {"PHISHING", "SAFE"}:
            raise DatasetValidationError("Dataset must contain PHISHING and SAFE samples")
        extra = set(info_by_name) - referenced_names
        if extra:
            raise DatasetValidationError(f"Unreferenced ZIP entries found: {sorted(extra)[:10]}")

        artifact_storage = manifest["artifact_storage"]
        refs = sum(shared_hash_references.values())
        if refs != artifact_storage.get("artifact_references"):
            raise DatasetValidationError("Artifact reference count mismatch")
        if len(payload_cache) != artifact_storage.get("unique_artifact_payloads"):
            raise DatasetValidationError("Unique artifact payload count mismatch")
        validation = {
            "zip_path": str(zip_path), "source_type": "directory" if is_directory else "zip",
            "zip_sha256": zip_digest, "zip_bytes": source_bytes,
            "zip_entries": len(info_by_name), "zip_crc": "ok", "duplicate_entry_names": 0,
            "samples": len(samples), "labels": dict(label_counts), "unique_domains": len(domains),
            "artifact_references": refs, "unique_artifact_payloads": len(payload_cache),
            "reused_artifact_references": refs - len(payload_cache),
            "artifact_payloads_hash_verified": len(payload_cache),
            "unique_payload_hashes": len(set(payload_hashes.values())),
            "uncompressed_artifact_bytes_by_reference": uncompressed_artifact_bytes,
            "dom_formats": dict(dom_formats), "dom_json_key_schemas": {str(k): v for k, v in dom_schemas.items()},
            "screenshot_formats": dict(Counter(s["screenshot_format"] for s in samples)),
            "domain_count_top10": domains.most_common(10),
            "exporter_summary": summary,
        }
        return DatasetBundle(zip_path, zip_digest, source_bytes, manifest, summary, samples, validation)
