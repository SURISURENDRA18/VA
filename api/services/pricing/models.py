"""
Base pricing models for different service types.
"""

from decimal import Decimal
from enum import Enum
from typing import Any, Dict


class CostType(Enum):
    LLM_TOKENS = "llm_tokens"
    TTS_CHARACTERS = "tts_characters"
    STT_SECONDS = "stt_seconds"


class PricingModel:
    """Base class for pricing models"""

    def calculate_cost(self, usage: Any) -> Decimal:
        """Calculate cost based on usage"""
        raise NotImplementedError


class TokenPricingModel(PricingModel):
    """Pricing model for token-based services (LLM)"""

    def __init__(
        self,
        prompt_token_price: Decimal,
        completion_token_price: Decimal,
        cache_read_discount: Decimal = Decimal("0.5"),  # 50% discount for cache reads
        cache_creation_multiplier: Decimal = Decimal(
            "1.25"
        ),  # 25% premium for cache creation
    ):
        self.prompt_token_price = prompt_token_price
        self.completion_token_price = completion_token_price
        self.cache_read_discount = cache_read_discount
        self.cache_creation_multiplier = cache_creation_multiplier

    def calculate_cost(self, usage: Dict[str, int]) -> Decimal:
        """Calculate cost for LLM token usage"""
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        cache_read_tokens = usage.get("cache_read_input_tokens") or 0
        cache_creation_tokens = usage.get("cache_creation_input_tokens") or 0

        # Base cost
        prompt_cost = Decimal(prompt_tokens) * self.prompt_token_price
        completion_cost = Decimal(completion_tokens) * self.completion_token_price

        # Cache adjustments
        cache_read_savings = (
            Decimal(cache_read_tokens)
            * self.prompt_token_price
            * self.cache_read_discount
        )
        cache_creation_premium = (
            Decimal(cache_creation_tokens)
            * self.prompt_token_price
            * (self.cache_creation_multiplier - 1)
        )

        total_cost = (
            prompt_cost + completion_cost - cache_read_savings + cache_creation_premium
        )
        return max(total_cost, Decimal("0"))  # Ensure non-negative


class CharacterPricingModel(PricingModel):
    """Pricing model for character-based services (TTS)"""

    def __init__(self, character_price: Decimal):
        self.character_price = character_price

    def calculate_cost(self, character_count: int) -> Decimal:
        """Calculate cost for TTS character usage"""
        return Decimal(character_count) * self.character_price


class TimePricingModel(PricingModel):
    """Pricing model for time-based services (STT)"""

    def __init__(self, second_price: Decimal):
        self.second_price = second_price

    def calculate_cost(self, seconds: float) -> Decimal:
        """Calculate cost for STT time usage"""
        return Decimal(str(seconds)) * self.second_price


MODALITY_TOKEN_FIELDS = (
    "input_text_tokens",
    "input_audio_tokens",
    "output_text_tokens",
    "output_audio_tokens",
)


def has_modality_token_counts(usage: Dict[str, Any]) -> bool:
    return any(int(usage.get(field) or 0) > 0 for field in MODALITY_TOKEN_FIELDS)


class RealtimeTokenPricingModel(TokenPricingModel):
    """Token pricing for speech-to-speech models with per-modality rates.

    ``prompt_token_price``/``completion_token_price`` are the text rates and are
    used for any tokens whose modality is not reported (e.g. thinking tokens or
    other input modalities). Cached text/audio input tokens are treated as a
    subset of their modality's input tokens and get ``cache_read_discount``.
    """

    def __init__(
        self,
        *,
        text_input_price: Decimal,
        audio_input_price: Decimal,
        text_output_price: Decimal,
        audio_output_price: Decimal,
        cache_read_discount: Decimal = Decimal("0.5"),
    ):
        super().__init__(
            prompt_token_price=text_input_price,
            completion_token_price=text_output_price,
            cache_read_discount=cache_read_discount,
        )
        self.audio_input_price = audio_input_price
        self.audio_output_price = audio_output_price

    def calculate_cost(self, usage: Dict[str, int]) -> Decimal:
        if not has_modality_token_counts(usage):
            return super().calculate_cost(usage)
        return sum(self.cost_lines(usage).values(), Decimal("0"))

    def cost_lines(self, usage: Dict[str, int]) -> Dict[str, Decimal]:
        """Return USD cost per modality bucket."""

        def _count(key: str) -> int:
            return max(int(usage.get(key) or 0), 0)

        input_text = _count("input_text_tokens")
        input_audio = _count("input_audio_tokens")
        output_text = _count("output_text_tokens")
        output_audio = _count("output_audio_tokens")
        cached_text = min(_count("input_cached_text_tokens"), input_text)
        cached_audio = min(_count("input_cached_audio_tokens"), input_audio)
        input_other = max(_count("prompt_tokens") - input_text - input_audio, 0)
        output_other = max(_count("completion_tokens") - output_text - output_audio, 0)

        discount = self.cache_read_discount
        return {
            "input_text": Decimal(input_text) * self.prompt_token_price
            - Decimal(cached_text) * self.prompt_token_price * discount,
            "input_audio": Decimal(input_audio) * self.audio_input_price
            - Decimal(cached_audio) * self.audio_input_price * discount,
            "input_other": Decimal(input_other) * self.prompt_token_price,
            "output_text": Decimal(output_text + output_other)
            * self.completion_token_price,
            "output_audio": Decimal(output_audio) * self.audio_output_price,
        }
