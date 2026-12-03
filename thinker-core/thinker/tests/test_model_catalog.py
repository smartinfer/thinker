import concurrent.futures
from copy import deepcopy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import pytest

from thinker.registry.model_catalog import (
    VERSION, discover, ensure_model, inspect_model, lookup, publish,
    read_snapshot, refresh_registered, validate_snapshot, input_budget, validate_request,
)
from thinker.registry.model_metadata import MetadataError, explicit_metadata
from thinker.registry.schema import RegistryCall

FIXTURE = Path(__file__).resolve().parents[3] / "spec" / "fixtures" / "model-catalog.json"
DOC = b"Model ID: `example`\n## Model details\n- 200000 context window\n- 64000 max output tokens\n"


def test_shared_snapshot_contract():
    data, revision = read_snapshot(FIXTURE)
    assert revision == hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    record, same = lookup(FIXTURE, "openai", "gpt-6.1-sol")
    assert same == revision
    assert record["max_input_tokens"] == 922000
    assert input_budget(record, 4096) == 921488
    validate_request(record, 4096, effort="medium", api_format="responses_v1")
    with pytest.raises(MetadataError):
        validate_request(record, 4096, effort="ultra", api_format="responses_v1")
    with pytest.raises(MetadataError):
        input_budget(record, 128001)
    record["sources"][0]["url"] = "changed"
    assert lookup(FIXTURE, "openai", "gpt-6.1-sol")[0]["sources"][0]["url"] != "changed"
    for mutate in (
        lambda d: d.update(schema_version="future"),
        lambda d: d["models"]["openai/gpt-6.1-sol"].update(model="wrong"),
        lambda d: d["models"]["openai/gpt-6.1-sol"].update(context_window_tokens=0),
        lambda d: d["models"]["openai/gpt-6.1-sol"].update(max_input_tokens="922000"),
    ):
        bad = deepcopy(data)
        mutate(bad)
        with pytest.raises(MetadataError):
            validate_snapshot(bad)


def test_register_once_concurrently_then_offline(tmp_path):
    path = tmp_path / "catalog.json"
    calls = []
    def fetcher(url, headers):
        calls.append(url)
        return DOC
    def ensure(_):
        return ensure_model("openai", "example", catalog_path=path, fetcher=fetcher)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(ensure, range(16)))
    assert len(calls) == 1
    assert all(r == results[0] for r in results)
    assert ensure_model("openai", "example", catalog_path=path, mode="offline") == results[0]
    assert len(list((tmp_path / "snapshots").glob("*.json"))) == 1
    with pytest.raises(MetadataError, match="offline"):
        ensure_model("openai", "missing", catalog_path=path, mode="offline")


def test_stale_snapshot_stays_pinned_and_failed_refresh_is_atomic(tmp_path):
    path = tmp_path / "catalog.json"
    data, _ = read_snapshot(FIXTURE)
    data["models"]["openai/gpt-6.1-sol"]["fetched_at"] = "2020-01-01T00:00:00Z"
    publish(path, data)
    before = path.read_bytes()
    def unavailable(url, headers):
        raise MetadataError("unavailable")
    ensure_model("openai", "gpt-6.1-sol", catalog_path=path, fetcher=unavailable)
    assert inspect_model(path, "openai", "gpt-6.1-sol")["refresh_recommended"]
    with pytest.raises(MetadataError, match="unavailable"):
        refresh_registered(path, fetcher=unavailable)
    assert path.read_bytes() == before
    # A successful refresh creates a new revision; the old one remains unchanged.
    doc = DOC.replace(b"example", b"gpt-6.1-sol")
    refresh_registered(path, fetcher=lambda *_: doc)
    assert path.read_bytes() != before
    assert (tmp_path / "snapshots" / (hashlib.sha256(before).hexdigest() + ".json")).read_bytes() == before


def test_discovery_paginates_without_registering():
    pages = [dict(data=[{"id": "claude-a"}], has_more=True, last_id="claude-a"),
             dict(data=[{"id": "claude-b"}], has_more=False)]
    urls = []
    def fetcher(url, headers):
        urls.append(url)
        return json.dumps(pages.pop(0)).encode()
    assert discover("anthropic", "test", fetcher=fetcher) == ["claude-a", "claude-b"]
    assert "after_id=claude-a" in urls[1]


def test_explicit_private_model_and_decimal_registry_identity(tmp_path):
    record = explicit_metadata("private", "model-6.1", 32000, 4096)
    path = tmp_path / "catalog.json"
    ensure_model("private", "model-6.1", catalog_path=path, explicit=record)
    revision = read_snapshot(path)[1]
    assert refresh_registered(path) == revision
    call = RegistryCall(call_id="openai:gpt-6.1-sol.chat", provider="openai", model_id="gpt-6.1-sol", kind="chat", modality="text", limits={"max_input_tokens": 922000, "max_output_tokens": 128000}, price={"input_per_1k": 0, "output_per_1k": 0}, adapter="openai", payload_style="responses_v1")
    assert call.model_id == "gpt-6.1-sol"
    from thinker.registry.store import RegistryStore
    store = RegistryStore()
    store.put_call(call)
    store.load_model_catalog(FIXTURE)
    route, metadata, revision = store.resolve_route_with_metadata(call.call_id)
    assert route == call and revision == read_snapshot(FIXTURE)[1]
    metadata["sources"].clear()
    assert store.resolve_route_with_metadata(call.call_id)[1]["sources"]


def test_cli_registration_export_and_offline(tmp_path):
    path, export = tmp_path / "models.json", tmp_path / "export.json"
    def cli(*args):
        return subprocess.run([sys.executable, "-B", "-m", "thinker.cli", *args], capture_output=True, text=True)
    result = cli("model", "register", "--provider", "private", "--model", "example", "--catalog", str(path), "--context-window-tokens", "32000", "--max-output-tokens", "4096")
    assert result.returncode == 0, result.stderr
    revision = json.loads(result.stdout)["catalog_revision"]
    result = cli("catalog", "export", "--catalog", str(path), "--output", str(export))
    assert result.returncode == 0, result.stderr
    assert read_snapshot(export)[1] == revision
    result = cli("model", "ensure", "--provider", "private", "--model", "example", "--catalog", str(export), "--offline")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["metadata"]["inference_status"] == "untested"
    before = export.read_bytes()
    result = cli("model", "ensure", "--provider", "private", "--model", "missing", "--catalog", str(export), "--offline")
    assert result.returncode != 0 and "offline" in result.stderr
    assert export.read_bytes() == before
