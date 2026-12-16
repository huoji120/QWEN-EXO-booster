"""Per-request logit shaping while a request is still thinking.

Controls carried in ``custom_params[QWEN_EXO_THINK_SHAPING_KEY]``:

* **end bias** - a finite negative THINK-end bias decays linearly to zero
  over generated tokens. It never masks END or EOS and never forces an end.
  Decode and speculative verification use target positions, not lagging CPU
  output counts or flattened tree indices.

* **suppression** - after ``suppress_after`` thinking tokens, the
  "let me reconsider" tokens (Wait / Hmm / 等等 ...) get a negative bias, which
  trims long self-verification loops;
* **soft landing** - from ``landing_start`` thinking tokens the ``</think>``
  token gets a bias ramping linearly up to ``landing_bias`` at
  ``landing_end`` (the reasoning budget), so the model closes its thinking at
  a natural point before the hard budget cut.

Shaping works inside one scheduler request (no extra round trip), for normal
decode and speculative verify. The legacy suppression/landing schedule uses
committed output counts, which can lag under overlap scheduling. The finite
end-bias schedule instead uses device-side target positions and the cumulative
generated-token offset. Only committed END tokens close the request's shaping
state; rejected speculative branches cannot close it or advance its count.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

import msgspec
import torch

QWEN_EXO_THINK_SHAPING_KEY = "qwen_exo_think_shaping"


class ThinkShapingConfig(msgspec.Struct, frozen=True):
    end_token_id: int
    suppress_after: int = 0
    suppress_token_ids: tuple[int, ...] = ()
    suppress_strength: float = 0.0
    landing_start: int = 0
    landing_end: int = 0
    landing_bias: float = 0.0
    end_bias: float = 0.0
    end_bias_decay_tokens: int = 0
    generated_think_tokens_offset: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.end_bias) or self.end_bias > 0:
            raise ValueError("THINK end_bias must be finite and nonpositive")
        if self.end_bias_decay_tokens < 0 or (self.end_bias and not self.end_bias_decay_tokens):
            raise ValueError("THINK end bias requires positive decay tokens")
        if self.generated_think_tokens_offset < 0:
            raise ValueError("THINK generated token offset must be nonnegative")

    def to_params(self) -> dict[str, Any]:
        """custom_params payload. Values must be scalars to survive the
        msgpack IPC (``CustomParamValue``), so token ids travel as "1,2,3"."""
        params = msgspec.to_builtins(self)
        params["suppress_token_ids"] = ",".join(str(i) for i in self.suppress_token_ids)
        return params

    @classmethod
    def from_params(cls, params: Any) -> Optional["ThinkShapingConfig"]:
        if not params:
            return None
        params = dict(params)
        ids = params.get("suppress_token_ids") or ""
        params["suppress_token_ids"] = tuple(int(i) for i in str(ids).split(",") if i)
        return msgspec.convert(params, cls)

    def row_bias(self, thinking_tokens: int) -> dict[int, float]:
        """Token -> bias for a request that has thought ``thinking_tokens``."""
        bias: dict[int, float] = {}
        if (
            self.suppress_after > 0
            and self.suppress_strength > 0
            and thinking_tokens >= self.suppress_after
        ):
            for token_id in self.suppress_token_ids:
                bias[token_id] = -self.suppress_strength
        if (
            self.landing_bias > 0
            and self.landing_end > self.landing_start
            and thinking_tokens >= self.landing_start
        ):
            progress = (thinking_tokens - self.landing_start) / (
                self.landing_end - self.landing_start
            )
            bias[self.end_token_id] = self.landing_bias * min(1.0, progress)
        if self.end_bias:
            generated = thinking_tokens + self.generated_think_tokens_offset
            bias[self.end_token_id] = bias.get(self.end_token_id, 0.0) + self.end_bias * max(
                0.0, 1.0 - generated / self.end_bias_decay_tokens
            )
        return bias


class ThinkShapingState:
    """Per-request incremental scan: has ``</think>`` appeared yet?"""

    __slots__ = ("config", "scanned", "closed")

    def __init__(self, config: ThinkShapingConfig):
        self.config = config
        self.scanned = 0
        self.closed = False

    def thinking_tokens(self, output_ids: list[int]) -> Optional[int]:
        """Thinking tokens so far, or ``None`` once the thinking has ended."""
        if not self.closed:
            end = self.config.end_token_id
            for token in output_ids[self.scanned :]:
                if token == end:
                    self.closed = True
                    break
            self.scanned = len(output_ids)
        return None if self.closed else len(output_ids)


class ThinkShapingBias(msgspec.Struct):
    """Bias for one forward: ``bias[row, j]`` is added to ``token_ids[j]``."""

    token_ids: torch.Tensor
    bias: torch.Tensor
    # Keep one-shot pinned staging alive until its asynchronous copy completes.
    _staging: Any = None
    # Cached sparse END coefficients and [inverse decay, generated-position offset].
    end_bias: Optional[torch.Tensor] = None
    end_schedule: Optional[torch.Tensor] = None
    seq_lens: Optional[torch.Tensor] = None

    def apply(self, logits: torch.Tensor) -> None:
        """``logits``: [batch, vocab]."""
        columns = logits[:, self.token_ids]
        columns += self.bias.to(columns.dtype)
        if self.end_bias is not None:
            weights = self._end_weights(self.seq_lens)
            columns += (self.end_bias * weights[:, None]).to(columns.dtype)
        logits[:, self.token_ids] = columns

    def _end_weights(self, positions: torch.Tensor) -> torch.Tensor:
        generated = positions + self.end_schedule[:, 1].reshape(
            (-1,) + (1,) * (positions.ndim - 1)
        )
        inverse_decay = self.end_schedule[:, 0].reshape(
            (-1,) + (1,) * (positions.ndim - 1)
        )
        return (1.0 - generated * inverse_decay).clamp_(0.0, 1.0)

    def apply_repeated(
        self, logits: torch.Tensor, repeats: int, *, positions: Optional[torch.Tensor] = None
    ) -> None:
        """``logits``: [batch * repeats, vocab], rows grouped per request
        (EAGLE / n-gram verify)."""
        self.apply_per_position(logits.view(self.bias.shape[0], int(repeats), -1), positions)

    def apply_per_position(
        self, logits_3d: torch.Tensor, positions: Optional[torch.Tensor] = None
    ) -> None:
        """``logits_3d``: [batch, positions, vocab] (speculative verify)."""
        columns = logits_3d[:, :, self.token_ids]
        columns += self.bias[:, None, :].to(columns.dtype)
        if self.end_bias is not None:
            # Verify roots consume the last bonus token at seq_lens. Each logit
            # predicts the following token. Tree siblings share an input position.
            if positions is None:
                positions = self.seq_lens[:, None] + torch.arange(
                    logits_3d.shape[1], device=logits_3d.device
                )
            weights = self._end_weights(positions.reshape(*logits_3d.shape[:2]) + 1)
            columns += (self.end_bias[:, None, :] * weights[:, :, None]).to(columns.dtype)
        logits_3d[:, :, self.token_ids] = columns


def _state_for(req: Any) -> Optional[ThinkShapingState]:
    state = req.qwen_exo_think_shaping
    if state is None:
        custom = req.sampling_params.custom_params
        config = ThinkShapingConfig.from_params(
            custom.get(QWEN_EXO_THINK_SHAPING_KEY) if custom else None
        )
        if config is None:
            return None
        state = ThinkShapingState(config)
        req.qwen_exo_think_shaping = state
    return state


class _ThinkShapingStaging:
    def __init__(self, rows: int, columns: int, *, pinned: bool):
        self.host = torch.empty((rows, columns), dtype=torch.float32, pin_memory=pinned)
        self.values = self.host.numpy()
        self.copied = torch.cuda.Event() if pinned else None
        self.pending = False

    def wait(self) -> None:
        # Protect DMA's pinned source, not only the lifetime of its Tensor object.
        if self.pending:
            self.copied.synchronize()
            self.pending = False


class ThinkShapingWorkspace:
    """Scheduler-owned layouts and two bounded pinned CPU staging slots.

    Device bias snapshots remain independent: a delayed sampler or an overlap
    forward can retain one after the next forward has prepared its bias.
    """

    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)
        self._signature = None
        self._token_ids = None
        self._tokens = ()
        self._row_layouts = ()
        self._staging = []
        self._slot = 0
        self._row_capacity = 0

    def _layout_tensor(self, values, dtype) -> torch.Tensor:
        # Layouts change only with the batch/configuration. Pinned uploads avoid
        # a host/device barrier; PyTorch retains their storage during the copy.
        host = torch.tensor(values, dtype=dtype, pin_memory=self.device.type == "cuda")
        return host.to(self.device, non_blocking=True)

    def _layout(self, signature) -> None:
        if signature == self._signature:
            return
        tokens = set()
        for config, end_offset in signature:
            if config is None:
                continue
            if end_offset is not None:
                tokens.add(config.end_token_id)
            if config.suppress_after > 0 and config.suppress_strength > 0:
                tokens.update(config.suppress_token_ids)
            if config.landing_bias > 0 and config.landing_end > config.landing_start:
                tokens.add(config.end_token_id)
        token_ids = tuple(sorted(tokens))
        columns = {token: index for index, token in enumerate(token_ids)}
        self._row_layouts = tuple(
            (
                tuple(columns[token] for token in set(config.suppress_token_ids) if token in columns),
                columns.get(config.end_token_id),
            ) if config is not None else ((), None)
            for config, _ in signature
        )
        self._end_bias = None
        self._end_schedule = None
        if any(offset is not None for _, offset in signature):
            coefficients = [[0.0] * len(token_ids) for _ in signature]
            schedule = [[0.0, 0.0] for _ in signature]
            for row, (config, offset) in enumerate(signature):
                if offset is not None:
                    coefficients[row][columns[config.end_token_id]] = config.end_bias
                    schedule[row] = [1.0 / config.end_bias_decay_tokens, offset]
            self._end_bias = self._layout_tensor(coefficients, torch.float32)
            self._end_schedule = self._layout_tensor(schedule, torch.float32)
            self._zero_bias = torch.zeros_like(self._end_bias)
        if self._token_ids is None or token_ids != self._tokens:
            for staging in self._staging:
                staging.wait()
            self._staging = []
            self._tokens = token_ids
            self._token_ids = self._layout_tensor(token_ids, torch.int64)
        self._signature = signature

    def build(
        self, reqs: Iterable[Any], *, seq_lens: Optional[torch.Tensor] = None
    ) -> Optional[ThinkShapingBias]:
        rows = []
        any_bias = False
        any_end_bias = False
        for req in reqs:
            state = _state_for(req)
            config = None if state is None else state.config
            thinking = None if state is None else state.thinking_tokens(req.output_ids)
            suppress = (
                thinking is not None and config.suppress_after > 0
                and config.suppress_strength > 0 and thinking >= config.suppress_after
                and bool(config.suppress_token_ids)
            )
            landing = (
                thinking is not None and config.landing_bias > 0
                and config.landing_end > config.landing_start
                and thinking >= config.landing_start
            )
            any_bias = any_bias or suppress or landing
            end_offset = None
            if (
                thinking is not None and config.end_bias
                and thinking + config.generated_think_tokens_offset < config.end_bias_decay_tokens
            ):
                end_offset = config.generated_think_tokens_offset - len(req.origin_input_ids)
                any_end_bias = True
            rows.append((config, thinking, suppress, landing, end_offset))
        if not any_bias and not any_end_bias:
            return None
        if any_end_bias and seq_lens is None:
            raise ValueError("THINK end bias requires target sequence lengths")
        self._layout(tuple((row[0], row[4]) for row in rows))
        if not any_bias:
            return ThinkShapingBias(
                self._token_ids, self._zero_bias, end_bias=self._end_bias,
                end_schedule=self._end_schedule, seq_lens=seq_lens,
            )
        count = len(rows)
        if not self._staging or count > self._row_capacity:
            for staging in self._staging:
                staging.wait()
            self._row_capacity = max(self._row_capacity, 1 << (count - 1).bit_length())
            self._staging = [
                _ThinkShapingStaging(
                    self._row_capacity, len(self._tokens), pinned=self.device.type == "cuda"
                ) for _ in range(2)
            ]
            self._slot = 0
        staging = self._staging[self._slot]
        self._slot = (self._slot + 1) % len(self._staging)
        staging.wait()
        values = staging.values[:count]
        values.fill(0)
        for index, ((config, thinking, suppress, landing, _), (suppress_columns, end_column)) in enumerate(
            zip(rows, self._row_layouts)
        ):
            if suppress:
                for column in suppress_columns:
                    values[index, column] = -config.suppress_strength
            if landing:
                progress = (thinking - config.landing_start) / (config.landing_end - config.landing_start)
                # Landing overrides suppression if both target the end token.
                values[index, end_column] = config.landing_bias * min(1.0, progress)
        host = staging.host[:count]
        if self.device.type == "cpu":
            bias = host.clone()
        else:
            bias = host.to(self.device, non_blocking=staging.copied is not None)
        if staging.copied is not None:
            staging.copied.record(torch.cuda.current_stream(self.device))
            staging.pending = True
        return ThinkShapingBias(
            self._token_ids, bias, staging, self._end_bias, self._end_schedule, seq_lens
        )


def build_think_shaping(
    reqs: Iterable[Any], *, device: torch.device | str,
    workspace: Optional[ThinkShapingWorkspace] = None,
    seq_lens: Optional[torch.Tensor] = None,
) -> Optional[ThinkShapingBias]:
    """Build an independent forward snapshot, optionally reusing its staging."""
    if workspace is None:
        workspace = ThinkShapingWorkspace(device)
    return workspace.build(reqs, seq_lens=seq_lens)


__all__ = [
    "QWEN_EXO_THINK_SHAPING_KEY",
    "ThinkShapingBias",
    "ThinkShapingConfig",
    "ThinkShapingState",
    "ThinkShapingWorkspace",
    "build_think_shaping",
]
