from __future__ import annotations

import json
import threading
from pathlib import Path

PRICING = json.loads(Path(__file__).with_name("pricing.json").read_text())
CREDIT_LIMIT, CALL_LIMIT = PRICING["credits_per_prompt"], PRICING["calls_per_prompt"]
LONG_CONTEXT = PRICING["long_context_above_input_tokens"]
MOST_CREDITS = CREDIT_LIMIT * 0.99
TOKENS_PER_IMAGE, CHARS_PER_TOKEN = 1500, 3.0


def call_credits(model: str, input_tokens: int, output_tokens: int) -> float:
    weights = PRICING["models"][model]
    long = input_tokens > LONG_CONTEXT
    return (input_tokens * weights["long_input_credits_per_token" if long else "input_credits_per_token"]
            + output_tokens * weights["long_output_credits_per_token" if long else "output_credits_per_token"])


def exact_case(model: str, text_chars: int, images: int, output_tokens: int) -> float:
    return call_credits(model, int(text_chars / CHARS_PER_TOKEN) + images * TOKENS_PER_IMAGE, output_tokens)


class Budget:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls, self.credits = 0, 0.0
        self._held_calls, self._held_credits = 0, 0.0

    def reserve(self, estimate: float) -> bool:
        with self._lock:
            if self.calls + self._held_calls + 1 > CALL_LIMIT or self.credits + self._held_credits + estimate > MOST_CREDITS:
                return False
            self._held_calls += 1
            self._held_credits += estimate
            return True

    def settle(self, estimate: float, model: str, usage: object | None) -> None:
        charged = estimate if usage is None else call_credits(model, getattr(usage, "input_tokens", 0), getattr(usage, "output_tokens", 0))
        with self._lock:
            self._held_calls -= 1
            self._held_credits -= estimate
            self.calls += 1
            self.credits += charged
