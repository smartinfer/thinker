"""The shipped catalog's GPT-5.1 Chat Completions route sends the token
limit as max_completion_tokens (GPT-5.x rejects max_tokens), using the
existing route capability token_limit_field; other chat routes keep
max_tokens."""

from pathlib import Path

from thinker.registry.loader import load_catalog
from thinker.tests.test_modelcalls import packet
from thinker.thinkerql import parse_request
from thinker.thinkerql.wire import prepare

CATALOG = Path(__file__).resolve().parents[3] / "spec" / "registry.yaml"


def _body(call_id):
    catalog, _ = load_catalog(str(CATALOG))
    route = next(c for c in catalog.calls if c.call_id == call_id)
    request = packet(instructions={"max_output_tokens": 1024})
    return prepare(parse_request(request), route)[2]


def test_gpt51_chat_route_uses_max_completion_tokens():
    body = _body("openai:gpt-5-1.chat")
    assert body["max_completion_tokens"] == 1024
    assert "max_tokens" not in body


def test_other_chat_routes_keep_max_tokens():
    body = _body("openai:gpt-4o-mini.chat")
    assert body["max_tokens"] == 1024
    assert "max_completion_tokens" not in body
