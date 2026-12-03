"""Route reasoning blocks: the model's effort levels, default and provider API, mapped by model_call's wire.
Offline; Go agreement is checked by tools/check_go_parity.py."""
import pytest
from pydantic import ValidationError

from thinker.registry.schema import Reasoning, reasoning_spec_problem
from thinker.thinkerql import parse_request
from thinker.thinkerql.wire import UnsupportedRequest, prepare
from thinker.tests.test_modelcalls import packet, route


@pytest.mark.parametrize("spec, problem", [
    ({"efforts": ["low", "turbo"], "api": "openai_effort"}, "unknown reasoning efforts"),
    ({"efforts": ["low", "low"], "api": "openai_effort"}, "duplicate"),
    ({"efforts": ["low"], "default": "high", "api": "openai_effort"}, "default"),
    ({"efforts": ["low"]}, "api must be"),
    ({"efforts": [], "api": "openai_responses"}, "unknown reasoning api"),
    ({"efforts": ["none", "low"], "api": "gemini_budget", "budgets": {"low": 0}}, "budget"),
])
def test_an_inconsistent_block_is_refused(spec, problem):
    assert problem in reasoning_spec_problem(spec)
    with pytest.raises(ValidationError):
        Reasoning.model_validate(spec)


def test_a_block_rejects_unknown_fields_and_accepts_a_non_reasoning_model():
    with pytest.raises(ValidationError):
        Reasoning.model_validate({"efforts": [], "levels": ["low"]})
    assert Reasoning.model_validate({"efforts": []}).default is None


def _body(protocol, reasoning=None, **request):
    r = route(protocol, **({"reasoning": reasoning} if reasoning is not None else {}))
    return prepare(parse_request(packet(**request)), r)[2]


def test_opus_style_effort_levels_reach_the_messages_api():
    spec = {"efforts": ["none", "low", "medium", "high", "xhigh", "max"], "api": "anthropic_effort"}
    body = _body("anthropic", spec, routing={"reasoning": {"effort": "max"}})
    assert body["thinking"] == {"type": "adaptive"} and body["output_config"] == {"effort": "max"}
    assert "thinking" not in _body("anthropic", spec)                     # no default declared: nothing sent
    body = _body("anthropic", {**spec, "default": "medium"})
    assert body["output_config"] == {"effort": "medium"}                  # the declared default


def test_a_level_the_model_does_not_offer_is_refused_before_any_request():
    with pytest.raises(UnsupportedRequest, match="offered: low, high"):
        _body("gemini", {"efforts": ["low", "high"], "api": "gemini_level"}, routing={"reasoning": {"effort": "medium"}})
    with pytest.raises(UnsupportedRequest, match="offered: none"):
        _body("chat", {"efforts": []}, routing={"reasoning": {"effort": "low"}})


def test_native_objects_still_pass_through_and_native_options_win_over_a_default():
    spec = {"efforts": ["low", "high"], "default": "high", "api": "anthropic_effort"}
    body = _body("anthropic", spec, routing={"reasoning": {"type": "enabled", "budget_tokens": 5000}})
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 5000} and "output_config" not in body
    body = _body("anthropic", spec, provider_options={"thinking": {"type": "disabled"}})
    assert body["thinking"] == {"type": "disabled"} and "output_config" not in body


def test_routes_without_a_block_keep_todays_mapping():
    assert _body("chat", routing={"reasoning": {"effort": "high"}})["reasoning_effort"] == "high"
    with pytest.raises(UnsupportedRequest, match="only effort none is portable"):
        _body("anthropic", routing={"reasoning": {"effort": "high"}})
    assert "reasoning_effort" not in _body("chat")
