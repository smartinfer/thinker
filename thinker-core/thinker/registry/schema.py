"""
Registry data models for Thinker Core.

This module defines the Pydantic models for the registry system, including
RegistryCall, Limits, Price, Catalog, and AliasRule. These models provide
strict validation and type safety for the registry-driven LLM routing system.

Author: Anjan Goswami
"""

from typing import Literal, Optional, List, Dict
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Modality = Literal["text","multimodal","vision","audio","video","embed","image_output"]
Kind     = Literal["chat","embed","docai","image_generation"]

class Limits(BaseModel):
    max_input_tokens: int = Field(ge=0)
    max_output_tokens: int = Field(ge=0)
    qps: Optional[int] = Field(default=None, ge=1)
    tokens_per_sec: Optional[int] = Field(default=None, ge=1)

class Price(BaseModel):
    input_per_1k: float = Field(ge=0.0)
    output_per_1k: float = Field(ge=0.0)
    # prompt caching: reading a cached prefix, and writing one (Anthropic bills writes above the input rate).
    # Unset means unknown: costs are then never understated (reads at the input rate, writes at 2x it).
    cached_input_per_1k: Optional[float] = Field(default=None, ge=0.0)
    cache_write_per_1k: Optional[float] = Field(default=None, ge=0.0)

class ImageLimits(BaseModel):
    supported_sizes: List[str] = []
    supported_aspect_ratios: List[str] = []
    max_n: int = Field(default=1, ge=1)
    seed_supported: bool = False
    quality_supported: bool = False
    supported_qualities: List[str] = []
    reference_images_supported: bool = False

class ImagePrice(BaseModel):
    known: bool = False
    per_image: Optional[float] = Field(default=None, ge=0.0)
    per_image_by_size: Dict[str, float] = {}
    per_image_by_quality: Dict[str, float] = {}
    per_image_by_size_quality: Dict[str, float] = {}
    prompt_input_per_1m: float = Field(default=0.0, ge=0.0)
    image_output_per_1m: Optional[float] = Field(default=None, ge=0.0)
    currency: str = "USD"

#: Every effort word a call may send ({"effort": word}); a route lists the ones its model accepts.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
#: How each provider API carries a reasoning effort, and the wire protocols it applies to:
#:   openai_effort    Chat Completions `reasoning_effort` / Responses `reasoning.effort`
#:   chat_template    OpenAI-compatible servers: `chat_template_kwargs.enable_thinking` (none = off, else on)
#:   anthropic_effort Messages `thinking {type: adaptive}` + `output_config.effort` (none = thinking disabled)
#:   anthropic_budget Messages `thinking {type: enabled, budget_tokens: budgets[effort]}` (none = disabled)
#:   gemini_level     generateContent `thinkingConfig.thinkingLevel` (none = thinkingBudget 0)
#:   gemini_budget    generateContent `thinkingConfig.thinkingBudget: budgets[effort]` (none = 0)
REASONING_APIS = {
    "openai_effort": ("chat", "responses"),
    "chat_template": ("chat",),
    "anthropic_effort": ("anthropic",),
    "anthropic_budget": ("anthropic",),
    "gemini_level": ("gemini",),
    "gemini_budget": ("gemini",),
}


def reasoning_spec_problem(spec) -> Optional[str]:
    """None when a route's reasoning block is consistent, else the problem. Shared by the registry model and the
    wire (thinker-go's reasoningSpecProblem is the same check), so a bad block is refused the same way everywhere."""
    efforts, default, api, budgets = (spec.get("efforts") or [], spec.get("default"), spec.get("api"),
                                      spec.get("budgets") or {})
    bad = [e for e in efforts if e not in REASONING_EFFORTS]
    if bad:
        return f"unknown reasoning efforts {bad}"
    if len(set(efforts)) != len(efforts):
        return "duplicate reasoning efforts"
    if default and default not in efforts:
        return f"reasoning default {default!r} is not one of the route's efforts"
    if efforts and api not in REASONING_APIS:
        return f"reasoning api must be one of {', '.join(REASONING_APIS)}"
    if api is not None and api not in REASONING_APIS:
        return f"unknown reasoning api {api!r}"
    if api in ("anthropic_budget", "gemini_budget"):
        missing = [e for e in efforts if e != "none" and not (isinstance(budgets.get(e), int) and budgets[e] > 0)]
        if missing:
            return f"reasoning api {api} needs a positive token budget for {missing}"
    return None


class Reasoning(BaseModel):
    """A route's reasoning control: the effort levels its model accepts ([] = not a reasoning model, or no control
    exposed), the default sent when a call names none (None = send nothing, the provider's own behaviour), and the
    provider API that carries it. A call may always send a native provider object instead."""
    model_config = ConfigDict(extra="forbid")
    efforts: List[str] = []
    default: Optional[str] = None
    api: Optional[str] = None
    budgets: Dict[str, int] = {}

    @model_validator(mode="after")
    def _consistent(self):
        problem = reasoning_spec_problem(self.model_dump())
        if problem:
            raise ValueError(problem)
        return self


class RegistryCall(BaseModel):
    call_id: str                                  # "provider:model.kind", e.g., "openai:gpt-4o-mini.chat"
    provider: str                                  # "openai"
    model_id: str                                  # "gpt-4o-mini"
    kind: Kind                                     # chat|embed|docai
    modality: Modality
    caps: List[str] = []                           # e.g., ["json_mode","tools","images_in"]
    limits: Limits
    price: Price
    adapter: str                                   # "openai" | "local" | ...
    payload_style: str                             # "chat_completions_v1" | ...
    endpoint: Optional[str] = None
    aliases: List[str] = []                        # ["openai:multimodal-cheap"]
    reasoning_effort: Optional[str] = None         # route-level default effort: none|low|medium|high (requires "reasoning_effort" cap)
    reasoning: Optional[Reasoning] = None          # the model's reasoning levels, default and provider API (see Reasoning)
    max_output_tokens: Optional[int] = None        # route-level per-call output-token floor (reasoning models need headroom)
    # Explicit completion-limit parameter name. None keeps each protocol's
    # field; "max_completion_tokens" is verified for OpenAI Chat Completions
    # models (e.g. gpt-5.x) that reject the legacy "max_tokens". Never both.
    token_limit_field: Optional[str] = None

    image_limits: Optional[ImageLimits] = None
    image_price: Optional[ImagePrice] = None

    @field_validator("call_id")
    @classmethod
    def _format(cls, v):
        # Very light sanity check: provider:model.kind
        provider, sep, rest = v.partition(":")
        model, dot, kind = rest.rpartition(".")
        if not sep or not provider or not dot or not model or ":" in rest or not kind:
            raise ValueError("call_id must be provider:model.kind")
        return v

class Catalog(BaseModel):
    version: str = "1"
    calls: List[RegistryCall] = []
    meta: Dict[str, str] = {}


# Optional: AliasRule if you want rule-based aliases:

class AliasRule(BaseModel):
    name: str                        # "any:multimodal-cheap"
    match: Dict[str, List[str]] = {} # {"modality":["multimodal","vision"], "caps_all":["images_in"]}
    order_by: List[str] = []         # ["price.input_per_1k", "-limits.max_input_tokens"]
