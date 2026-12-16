"""QWEN-EXO policy for thinking-time shaping (see sglang/srt/sampling/think_shaping.py).

Which tokens count as "let me reconsider" and how the configured knobs become
the per-request ``custom_params`` payload the scheduler reads.
"""

from __future__ import annotations

import math
from typing import Any

from sglang.srt.sampling.sampling_params import QWEN_EXO_REASONING_BUDGET_KEY
from sglang.srt.sampling.think_shaping import ThinkShapingConfig

# Words that open another round of self-verification. Only words the tokenizer
# keeps as a single token are used, so no other word shares the biased token.
# Lowercase "wait" is left alone: in coding work it is an ordinary verb
# ("wait for the process").
SUPPRESS_WORDS = (
    "Wait",
    "Hmm",
    "hmm",
    "Hmmm",
    "Alternatively",
    "alternatively",
    "等等",
    "等一下",
)

MAX_EFFORT_MIN_TOKENS = 8192
MAX_EFFORT_FLOOR_KEY = "_qwen_exo_min_reasoning_tokens"


def validate_max_effort_runtime(
    runtime: Any, *, thinking_enabled: bool, harmony: bool = False,
    max_reasoning_tokens: int | None = None,
) -> None:
    if (
        runtime is None or harmony or not thinking_enabled
        or getattr(runtime, "reasoning_end_token_id", None) is None
    ):
        raise ValueError("max effort requires an enabled THINK parser")
    if max_reasoning_tokens is not None:
        raise ValueError(
            "max effort requires natural THINK termination; omit "
            "qwen_exo.max_reasoning_tokens or set it to null. "
            "Use max_output_tokens to limit total output."
        )


def validate_max_effort_output_tokens(
    available_output_tokens: int, *, min_tokens: int = MAX_EFFORT_MIN_TOKENS,
) -> None:
    required = min_tokens + 2
    if available_output_tokens < required:
        raise ValueError(
            f"max effort requires at least {required} "
            "available output tokens for THINK, </think> and an answer"
        )


def prepare_max_effort_sampling(
    params: dict[str, Any], *, custom_logit_processor: Any = None,
) -> dict[str, Any]:
    """Validate shared MAX constraints without replacing ordinary sampling."""
    if params.get("stop") or params.get("stop_regex"):
        raise ValueError(
            "max effort cannot guarantee minimum THINK with stop strings or regexes"
        )
    validate_max_effort_output_tokens(params["max_new_tokens"])
    if custom_logit_processor:
        raise ValueError("max effort is incompatible with custom_logit_processor")
    if any(not math.isfinite(value) for value in (params.get("logit_bias") or {}).values()):
        raise ValueError("max effort requires finite logit_bias values")
    custom = dict(params.get("custom_params") or {})
    if QWEN_EXO_REASONING_BUDGET_KEY in custom or (
        custom.get("thinking_budget") is not None and custom["thinking_budget"] != -1
    ):
        raise ValueError("max effort is incompatible with a custom reasoning token cap")
    # ReasonerGrammarBackend defers answer/tool grammars until </think>.
    # Disable its independent server default hard cap for this request only.
    custom["thinking_budget"] = -1
    # Boundary projection verifies emitted text against accepted control IDs.
    params["skip_special_tokens"] = False
    params["custom_params"] = custom
    return params


EFFORT_SUPPRESS_AFTER = {
    "min": 512, "minimal": 512, "low": 1024, "medium": 4096,
    "high": 8192, "xhigh": 0,
}


def suppress_token_ids(tokenizer: Any) -> tuple[int, ...]:
    """Single-token ids of SUPPRESS_WORDS, with and without a leading space."""
    ids: set[int] = set()
    for word in SUPPRESS_WORDS:
        for variant in (word, " " + word):
            encoded = tokenizer.encode(variant, add_special_tokens=False)
            if len(encoded) == 1:
                ids.add(int(encoded[0]))
    return tuple(sorted(ids))


def think_shaping_params(
    *,
    config: Any,
    end_token_id: int,
    suppress_ids: tuple[int, ...],
    max_reasoning_tokens: int,
    requested_effort: str | None = None,
) -> dict[str, Any] | None:
    """The scheduler payload for one request, or ``None`` without shaping."""
    if requested_effort == "none":
        return None
    if requested_effort == "max":
        return ThinkShapingConfig(
            end_token_id=int(end_token_id), min_tokens=MAX_EFFORT_MIN_TOKENS
        ).to_params()
    manual_effort = requested_effort in EFFORT_SUPPRESS_AFTER
    suppress_after = (
        EFFORT_SUPPRESS_AFTER[requested_effort]
        if manual_effort else config.think_suppress_after_tokens
    )
    suppress_strength = 5.0 if manual_effort else config.think_suppress_strength
    suppress_on = suppress_after > 0 and suppress_strength > 0
    # Manual effort only suppresses reconsideration tokens, never soft landing.
    # Legacy landing still requires a finite hard cap.
    landing_on = (
        not manual_effort
        and max_reasoning_tokens > 0
        and config.think_landing_bias > 0
        and config.think_landing_start_ratio < 1
    )
    if not (suppress_on or landing_on):
        return None
    return ThinkShapingConfig(
        end_token_id=int(end_token_id),
        suppress_after=suppress_after if suppress_on else 0,
        suppress_token_ids=suppress_ids if suppress_on else (),
        suppress_strength=float(suppress_strength),
        landing_start=int(max_reasoning_tokens * config.think_landing_start_ratio) if landing_on else 0,
        landing_end=int(max_reasoning_tokens) if landing_on else 0,
        landing_bias=float(config.think_landing_bias) if landing_on else 0.0,
    ).to_params()


__all__ = [
    "MAX_EFFORT_MIN_TOKENS", "SUPPRESS_WORDS", "suppress_token_ids", "think_shaping_params",
    "validate_max_effort_runtime", "prepare_max_effort_sampling",
    "validate_max_effort_output_tokens", "MAX_EFFORT_FLOOR_KEY",
]
