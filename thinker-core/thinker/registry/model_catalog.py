"""Persistent model facts shared by Python and Go consumers.

Registration is explicit; ensure() is a caller-owned initialization fallback.
Inference never invokes discovery. Existing snapshots remain usable offline.
"""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.parse

from .model_metadata import MetadataError, API_ROOTS, MODEL_ID, fetch, refresh, validate

VERSION = "thinker.model-catalog.v1"
DEFAULT_PATH = Path.home() / ".cache/thinker/models/catalog.json"


def model_key(provider, model):
    if not isinstance(provider, str) or not MODEL_ID.fullmatch(provider) or not isinstance(model, str) or not MODEL_ID.fullmatch(model):
        raise MetadataError("Invalid provider/model identity")
    return f"{provider}/{model}"


def validate_snapshot(data):
    if not isinstance(data, dict) or set(data) != {"schema_version", "models"} or data["schema_version"] != VERSION or not isinstance(data["models"], dict):
        raise MetadataError("Invalid Thinker model catalog schema")
    for key, record in data["models"].items():
        if not isinstance(record, dict) or key != model_key(record.get("provider"), record.get("model")):
            raise MetadataError("Model catalog identity mismatch")
        validate(record, record["provider"], record["model"])
    return data


def read_snapshot(path):
    try:
        raw = Path(path).read_bytes()
        if len(raw) > 16 * 1024 * 1024:
            raise MetadataError("Model catalog exceeds size limit")
        data = validate_snapshot(json.loads(raw))
    except (OSError, ValueError, TypeError) as exc:
        raise MetadataError(f"Cannot load Thinker model catalog: {exc}") from None
    return data, hashlib.sha256(raw).hexdigest()


def atomic_write(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def catalog_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def publish(path, data):
    validate_snapshot(data)
    raw = (json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()
    revision = hashlib.sha256(raw).hexdigest()
    history = Path(path).parent / "snapshots" / (revision + ".json")
    # Never modify an existing immutable revision.
    if history.exists():
        if history.read_bytes() != raw:
            raise MetadataError("Snapshot revision collision")
    else:
        atomic_write(history, raw)
    atomic_write(path, raw)
    return revision


def lookup(path, provider, model):
    snapshot, revision = read_snapshot(path)
    key = model_key(provider, model)
    if key not in snapshot["models"]:
        raise MetadataError(f"Model is not registered: {key}; run thinker model register")
    return deepcopy(snapshot["models"][key]), revision


def input_budget(record, output, safety=512):
    validate(record, record["provider"], record["model"])
    if type(output) is not int or type(safety) is not int or not 0 < output <= record["max_output_tokens"] or safety < 0:
        raise MetadataError("Invalid output or safety budget")
    remaining = min(record["context_window_tokens"] - output,
                    record.get("max_input_tokens") or record["context_window_tokens"]) - safety
    if remaining <= 0:
        raise MetadataError("No input capacity remains")
    return remaining


def validate_request(record, output, *, safety=512, effort="", api_format=""):
    input_budget(record, output, safety)
    if effort and record.get("reasoning_efforts") and effort not in record["reasoning_efforts"]:
        raise MetadataError("Reasoning effort is not supported by model metadata")
    if record.get("tool_api_formats") and api_format not in record["tool_api_formats"]:
        raise MetadataError("Tool API format is not supported by model metadata")


def ensure_model(provider, model, *, catalog_path=DEFAULT_PATH, api_key=None, mode="auto", fetcher=fetch, explicit=None):
    """Return an existing record, or register once under an interprocess lock.

    auto uses even an old valid snapshot; refresh is explicit; offline never
    performs discovery. A failed refresh leaves the published catalog intact.
    """
    if mode not in ("auto", "refresh", "offline"):
        raise MetadataError("Invalid model metadata mode")
    key = model_key(provider, model)
    path = Path(catalog_path)
    # Read-only consumers need neither a writable catalog nor a lock.
    if explicit is None and mode != "refresh" and path.exists():
        snapshot, _ = read_snapshot(path)
        if key in snapshot["models"]:
            return deepcopy(snapshot["models"][key])
    if mode == "offline":
        raise MetadataError(f"Model is not registered in the offline catalog: {key}")
    with catalog_lock(path):
        snapshot = read_snapshot(path)[0] if path.exists() else {"schema_version": VERSION, "models": {}}
        if explicit is None and mode == "auto" and key in snapshot["models"]:
            return deepcopy(snapshot["models"][key])
        record = validate(deepcopy(explicit), provider, model) if explicit is not None else refresh(provider, model, api_key=api_key, fetcher=fetcher)
        snapshot["models"][key] = record
        publish(path, snapshot)
        return deepcopy(record)


def refresh_registered(path, *, credentials=None, fetcher=fetch):
    credentials = credentials or {}
    with catalog_lock(path):
        snapshot, _ = read_snapshot(path)
        for key, record in snapshot["models"].items():
            if record.get("metadata_status") == "explicit":
                continue  # An explicit deployment override is not a vendor fact.
            snapshot["models"][key] = refresh(record["provider"], record["model"], api_key=credentials.get(record["provider"]), fetcher=fetcher)
        return publish(path, snapshot)


def inspect_model(path, provider, model):
    record, revision = lookup(path, provider, model)
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(record["fetched_at"].replace("Z", "+00:00"))).total_seconds()
    return {"metadata": record, "catalog_revision": revision, "age_seconds": max(0, age), "refresh_recommended": age > 86400}


def discover(provider, api_key, *, fetcher=fetch):
    """List accessible candidates without inventing metadata or activating routes."""
    if provider not in API_ROOTS or not api_key:
        raise MetadataError("Discovery requires a supported provider and its API credential")
    headers = {"Authorization": "Bearer " + api_key} if provider == "openai" else {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    result, seen = [], set()
    url = API_ROOTS[provider] + "?limit=100" if provider == "anthropic" else API_ROOTS[provider]
    for _ in range(100):
        try:
            page = json.loads(fetcher(url, headers))
            for item in page["data"]:
                name = item["id"]
                model_key(provider, name)
                if name not in seen:
                    result.append(name)
                    seen.add(name)
            if not page.get("has_more"):
                return sorted(result)
            cursor = page["last_id"] if provider == "anthropic" else page["data"][-1]["id"]
            next_url = API_ROOTS[provider] + "?limit=100&" + urllib.parse.urlencode({"after_id" if provider == "anthropic" else "after": cursor})
            if next_url == url:
                raise MetadataError("Model discovery pagination did not advance")
            url = next_url
        except (KeyError, TypeError, ValueError) as exc:
            raise MetadataError("Invalid provider model list") from exc
    raise MetadataError("Model discovery exceeded page limit")
