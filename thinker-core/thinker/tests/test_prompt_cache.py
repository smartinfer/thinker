"""Prompt caching: one switch (a packet's ``cache`` or THINKER_PROMPT_CACHE=on) makes registered routes reuse the
provider's processed prompt prefix: Anthropic gets cache_control markers, OpenAI a stable prompt_cache_key, Gemini
nothing (implicit). Routes without the prompt_caching cap are never changed. Costs count cached tokens per provider
and never understate an unlisted cache price. Offline: request bodies are built, nothing is sent."""

import pytest
from thinker.registry.schema import RegistryCall
from thinker.tests.test_modelcalls import packet, route

from thinker.pricebook import PriceBook
from thinker.thinkerql import parse_request
from thinker.thinkerql.wire import UnsupportedRequest, prepare

CAPS = ["tools", "json_schema", "streaming", "prompt_caching"]


def cached_route(protocol, **changes):
    return route(protocol, caps=CAPS, **changes)


def two_part(breakpoint=True, **changes):
    p = packet(**changes)
    p["messages"] = [{"role": "user", "parts": [
        {"type": "text", "text": "REUSABLE CONTEXT " * 50, **({"cache_breakpoint": True} if breakpoint else {})},
        {"type": "text", "text": "this round's question"}]}]
    return parse_request(p)


def body(p, r):
    return prepare(p, r)[2]


def test_off_by_default_and_the_request_is_unchanged(monkeypatch):
    monkeypatch.delenv("THINKER_PROMPT_CACHE", raising=False)
    b = body(two_part(), cached_route("anthropic"))
    assert "cache_control" not in str(b) and "prompt_cache_key" not in b


def test_anthropic_marks_the_breakpoint_the_caller_chose():
    b = body(two_part(cache={"prompt": True}), cached_route("anthropic"))
    blocks = b["messages"][0]["content"]
    assert blocks[0]["cache_control"] == {"type": "ephemeral"} and "cache_control" not in blocks[1]


def test_anthropic_without_a_breakpoint_caches_the_whole_prompt_and_honours_a_1h_ttl():
    b = body(two_part(breakpoint=False, cache={"prompt": True, "ttl": "1h"}), cached_route("anthropic"))
    blocks = b["messages"][0]["content"]
    assert "cache_control" not in blocks[0] and blocks[-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_anthropic_refuses_more_than_four_breakpoints():
    p = packet(cache={"prompt": True})
    p["messages"] = [{"role": "user", "parts": [{"type": "text", "text": f"p{i}", "cache_breakpoint": True}
                                                for i in range(5)]}]
    with pytest.raises(UnsupportedRequest, match="at most 4"):
        prepare(parse_request(p), cached_route("anthropic"))


@pytest.mark.parametrize("protocol", ["chat", "responses"])
def test_openai_gets_a_stable_key_from_the_reusable_prefix(protocol):
    r = cached_route(protocol, provider="openai", call_id="openai:fixture.chat")
    a = body(two_part(cache={"prompt": True}), r)
    b = two_part(cache={"prompt": True})
    b["messages"][0]["parts"][1]["text"] = "a different question"
    assert a["prompt_cache_key"].startswith("thinker-") and a["prompt_cache_key"] == body(b, r)["prompt_cache_key"]
    assert body(two_part(cache={"prompt": True, "key": "monel-W04"}), r)["prompt_cache_key"] == "monel-W04"


def test_gemini_caches_implicitly_and_nothing_is_sent():
    b = body(two_part(cache={"prompt": True}), cached_route("gemini"))
    assert "cache_control" not in str(b) and "prompt_cache_key" not in b


def test_a_route_without_the_cap_is_never_changed(monkeypatch):
    monkeypatch.setenv("THINKER_PROMPT_CACHE", "on")
    plain = route("anthropic", caps=["tools"])
    assert "cache_control" not in str(body(two_part(), plain))


def test_the_global_switch_turns_it_on_and_a_packet_can_turn_it_off(monkeypatch):
    monkeypatch.setenv("THINKER_PROMPT_CACHE", "on")
    assert "cache_control" in str(body(two_part(), cached_route("anthropic")))
    assert "cache_control" not in str(body(two_part(cache={"prompt": False}), cached_route("anthropic")))


def _priced(provider, **price):
    return RegistryCall.model_validate({
        "call_id": f"{provider}:x.chat", "provider": provider, "model_id": "x", "kind": "chat", "modality": "text",
        "caps": CAPS, "limits": {"max_input_tokens": 10000, "max_output_tokens": 1000},
        "price": {"input_per_1k": 1.0, "output_per_1k": 2.0, **price}, "adapter": provider,
        "payload_style": "messages_v1" if provider == "anthropic" else "chat_completions_v1"})


def test_costs_count_cached_tokens_the_way_each_provider_reports_them():
    pb = PriceBook()
    # OpenAI: input includes the 800 cached tokens
    openai = _priced("openai", cached_input_per_1k=0.1)
    assert pb.usage_cost(openai, {"input_tokens": 1000, "output_tokens": 100, "cached_input_tokens": 800}) == \
        pytest.approx((200 * 1.0 + 800 * 0.1 + 100 * 2.0) / 1000)
    # Anthropic: input excludes cached reads and writes
    claude = _priced("anthropic", cached_input_per_1k=0.1, cache_write_per_1k=1.25)
    assert pb.usage_cost(claude, {"input_tokens": 200, "output_tokens": 100, "cached_input_tokens": 800,
                                  "cache_creation_input_tokens": 50}) == \
        pytest.approx((200 * 1.0 + 800 * 0.1 + 50 * 1.25 + 100 * 2.0) / 1000)


def test_an_unlisted_cache_price_is_never_a_discount():
    pb = PriceBook()
    claude = _priced("anthropic")
    assert pb.usage_cost(claude, {"input_tokens": 200, "output_tokens": 0, "cached_input_tokens": 800,
                                  "cache_creation_input_tokens": 50}) == pytest.approx((200 + 800 + 100) / 1000)
    assert pb.usage_cost(claude, {"input_tokens": None, "output_tokens": 1}) is None


def test_the_catalog_registers_prompt_caching_where_it_streams():
    from pathlib import Path

    from thinker.registry.loader import load_catalog
    catalog, _ = load_catalog(str(Path(__file__).resolve().parents[3] / "spec" / "registry.yaml"))
    for c in catalog.calls:
        if "streaming" in c.caps:
            assert "prompt_caching" in c.caps, c.call_id
    sol = next(c for c in catalog.calls if c.call_id == "openai:gpt-6-1-sol.chat")
    assert sol.price.cached_input_per_1k == pytest.approx(0.0001)


def test_streamed_calls_get_the_same_caching():
    from thinker.thinkerql.streaming import prepare_stream
    _, _, b = prepare_stream(two_part(cache={"prompt": True}), cached_route("anthropic"))
    assert b["stream"] is True and b["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
