"""
Pricebook for Thinker Core.

This module provides cost calculation functionality based on model pricing
and token usage.

Author: Anjan Goswami
"""

from .registry.schema import RegistryCall

class PriceBook:
    """Pricebook for calculating costs based on model pricing."""
    
    def cost(self, call: RegistryCall, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost using the authoritative price on the registry call."""
        input_cost = (input_tokens / 1000) * call.price.input_per_1k
        output_cost = (output_tokens / 1000) * call.price.output_per_1k
        
        return input_cost + output_cost

    def usage_cost(self, call: RegistryCall, usage: dict) -> float | None:
        """Cost of one call from its ThinkerQL usage, including prompt caching. None when token counts are unknown.

        Providers count cached tokens differently: OpenAI and Gemini include cached reads in input_tokens; Anthropic
        reports input_tokens without the cached reads (cached_input_tokens) and writes (cache_creation_input_tokens).
        An unlisted cache price is never a discount: reads cost the input rate, writes twice the input rate.
        """
        usage = usage or {}
        inp, out = usage.get("input_tokens"), usage.get("output_tokens")
        if type(inp) is not int or type(out) is not int:
            return None
        read = usage.get("cached_input_tokens") if type(usage.get("cached_input_tokens")) is int else 0
        write = usage.get("cache_creation_input_tokens") if type(usage.get("cache_creation_input_tokens")) is int else 0
        p = call.price
        read_rate = p.cached_input_per_1k if p.cached_input_per_1k is not None else p.input_per_1k
        write_rate = p.cache_write_per_1k if p.cache_write_per_1k is not None else 2 * p.input_per_1k
        uncached = inp if call.provider == "anthropic" else max(inp - read, 0)
        return (uncached * p.input_per_1k + read * read_rate + write * write_rate + out * p.output_per_1k) / 1000

