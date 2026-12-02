"""Opt-in, target-coordinate vocabulary reduction for the Qwen4 MTP head."""

import hashlib
import json
import math
import re
import weakref
from pathlib import Path

import torch

from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    should_apply_lm_head_quant_method,
)
from sglang.srt.layers.quantization.sm120_dense import (
    GROUP_SIZE,
    apply_sm120_int8_linear,
    dequantize_sm120_int8,
    is_sm120_int8_linear,
)

_MAX_MAP_BYTES = 8 * 1024 * 1024
_SCHEMA = "qwen4-draft-vocab-v1"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _json_object(raw, label):
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid {label} JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _local_file(path, filename):
    path = Path(path)
    return path / filename if path.is_dir() else path


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_tokens(tokens, vocab_size):
    if not isinstance(tokens, list) or not 0 < len(tokens) < vocab_size:
        raise ValueError("token_ids must be a nonempty proper subset of the vocabulary")
    previous = -1
    for token in tokens:
        if type(token) is not int or not previous < token < vocab_size:
            raise ValueError("token_ids must be sorted unique integers in vocabulary range")
        previous = token


def load_draft_vocab_map(path, *, model_path, tokenizer_path) -> torch.Tensor:
    """Load a bounded JSON map bound to local, raw model/tokenizer file hashes.

    This never downloads assets or deserializes executable torch pickle data.
    """
    with Path(path).open("rb") as source:
        raw = source.read(_MAX_MAP_BYTES + 1)
    if len(raw) > _MAX_MAP_BYTES:
        raise ValueError("Draft vocabulary map exceeds 8 MiB")
    mapping = _json_object(raw, "draft vocabulary map")
    if mapping.get("schema") != _SCHEMA:
        raise ValueError(f"Draft vocabulary map schema must be {_SCHEMA}")
    if not isinstance(mapping.get("provenance"), dict):
        raise ValueError("Draft vocabulary map provenance must be an object")

    model_raw = _local_file(model_path, "config.json").read_bytes()
    tokenizer_raw = _local_file(tokenizer_path, "tokenizer.json").read_bytes()
    for name, contents in (
        ("model_config_sha256", model_raw),
        ("tokenizer_sha256", tokenizer_raw),
    ):
        digest = mapping.get(name)
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
            raise ValueError(f"{name} must be a SHA256 hex digest")
        if hashlib.sha256(contents).hexdigest() != digest.lower():
            raise ValueError(f"Draft vocabulary map {name} identity mismatch")

    model = _json_object(model_raw, "model config")
    text = model.get("text_config", model)
    if not isinstance(text, dict) or text.get("model_type") != "qwen4_exp_text":
        raise ValueError("Draft vocabulary map requires qwen4_exp_text model config")
    vocab_size = _positive_int(text.get("vocab_size"), "model vocab_size")
    hidden_size = _positive_int(text.get("hidden_size"), "model hidden_size")
    for name, expected in (("vocab_size", vocab_size), ("hidden_size", hidden_size)):
        if _positive_int(mapping.get(name), name) != expected:
            raise ValueError(f"Draft vocabulary map {name} mismatch")
    tokens = mapping.get("token_ids")
    _validate_tokens(tokens, vocab_size)

    required = set()

    def require_token(token):
        if type(token) is not int or not 0 <= token < vocab_size:
            raise ValueError("Required special token must be an integer in vocabulary range")
        required.add(token)

    tokenizer = _json_object(tokenizer_raw, "tokenizer")
    added = tokenizer.get("added_tokens", [])
    if not isinstance(added, list):
        raise ValueError("Tokenizer added_tokens must be a list")
    for entry in added:
        if not isinstance(entry, dict):
            raise ValueError("Tokenizer added_tokens entries must be objects")
        special = entry.get("special")
        if type(special) is not bool:
            raise ValueError("Tokenizer special flag must be boolean")
        if special:
            require_token(entry.get("id"))
    for config in (model, text) if text is not model else (model,):
        for name in ("bos_token_id", "eos_token_id"):
            value = config.get(name)
            if value is not None:
                for token in value if isinstance(value, list) else [value]:
                    require_token(token)
    missing = required.difference(tokens)
    if missing:
        raise ValueError(f"Draft vocabulary map is missing required special tokens: {sorted(missing)}")
    return torch.tensor(tokens, dtype=torch.int64, device="cpu")


def _tensor_version(tensor):
    # Serving weights may be created under inference_mode and have no counter.
    try:
        return tensor._version
    except RuntimeError:
        if tensor.is_inference():
            return None
        raise


class DraftVocabLogitsProcessor(LogitsProcessor):
    """Compute selected rows while retaining full target token coordinates.

    BF16 is the default; int8_rows preserves the SM121 head's G128 q/scales.
    Only independent row snapshots and IDs are registered as buffers. The
    shared target head is held by weak references, never as a child/parameter.
    Mutating/replacing the source invalidates this snapshot instead of silently
    using stale rows. Inference tensors support identity/storage checks only.
    """

    def __init__(self, config, lm_head, token_ids, *, logit_scale=None, int8_rows=False):
        super().__init__(config, logit_scale=logit_scale)
        if type(int8_rows) is not bool:
            raise ValueError("Draft vocabulary int8_rows must be boolean")
        self.int8_rows = int8_rows
        self.sm120_group_size = GROUP_SIZE
        if (
            self.do_tensor_parallel_all_gather
            or self.do_tensor_parallel_all_gather_dp_attn
            or self.use_attn_tp_group
            or self.use_fp32_lm_head
            or self.rl_on_policy_target is not None
            or self.final_logit_softcapping is not None
        ):
            raise ValueError("Draft vocabulary head requires plain single-rank BF16 logits without softcap")
        self._validate_scale()
        self.hidden_size = _positive_int(config.hidden_size, "hidden_size")
        _positive_int(self.vocab_size, "vocab_size")
        self._validate_head(lm_head)
        if self.int8_rows and torch.cuda.get_device_capability(lm_head.weight.device) != (12, 1):
            raise ValueError("Draft vocabulary INT8 rows require SM121")
        if (
            not isinstance(token_ids, torch.Tensor)
            or token_ids.dtype != torch.int64
            or token_ids.device.type != "cpu"
            or token_ids.ndim != 1
        ):
            raise ValueError("Draft vocabulary token_ids must be a one-dimensional CPU int64 tensor")
        _validate_tokens(token_ids.tolist(), self.vocab_size)
        weight = lm_head.weight
        self._source_head = weakref.ref(lm_head)
        self._source_weight = weakref.ref(weight)
        self._source_version = _tensor_version(weight)
        self._source_data_ptr = weight.data_ptr()
        self._source_stride = weight.stride()
        self._source_device = weight.device
        scale = lm_head.sm120_weight_scale if is_sm120_int8_linear(lm_head) else None
        self._source_scale = weakref.ref(scale) if scale is not None else None
        self._source_scale_version = _tensor_version(scale) if scale is not None else None
        self._source_scale_ptr = scale.data_ptr() if scale is not None else None
        self._source_scale_stride = scale.stride() if scale is not None else None
        # Independent, nonpersistent snapshots cannot be restored from an old
        # state_dict whose rows refer to a different target checkpoint.
        ids = token_ids.to(device=weight.device, copy=True)
        self.register_buffer("token_ids", ids, persistent=False)
        selected_scale = None
        if self.int8_rows:
            # Snapshot the original quantized bytes and rounded BF16 scales;
            # never requantize or retain a dequantized selected matrix.
            selected = weight.detach().index_select(0, ids)
            selected_scale = scale.detach().index_select(0, ids)
        elif scale is None:
            selected = weight.detach().index_select(0, ids)
        else:
            # Keep only independent BF16 selected rows. Chunk conversion so a
            # large vocabulary never materializes a second full FP32 head.
            selected = torch.empty((ids.numel(), self.hidden_size),
                                   dtype=torch.bfloat16, device=weight.device)
            for start in range(0, ids.numel(), 4096):
                subset = ids[start:start + 4096]
                selected[start:start + subset.numel()].copy_(dequantize_sm120_int8(
                    weight.detach().index_select(0, subset), scale.detach().index_select(0, subset)))
        self.register_buffer("selected_weight", selected, persistent=False)
        self.register_buffer("sm120_weight_scale", selected_scale, persistent=False)

    @property
    def weight(self):
        # Resolve the current registered buffer after Module.to/_apply rather
        # than caching an alias or allocating a per-call layer wrapper.
        return self.selected_weight

    def _validate_scale(self):
        scale = self.logit_scale
        if scale is not None and (
            isinstance(scale, bool)
            or not isinstance(scale, (float, int))
            or not math.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("Draft vocabulary logit_scale must be finite and positive")

    def _validate_head(self, lm_head):
        weight = getattr(lm_head, "weight", None)
        fast_int8 = is_sm120_int8_linear(lm_head)
        if (
            not isinstance(weight, torch.Tensor)
            or weight.dtype != (torch.int8 if fast_int8 else torch.bfloat16)
            or weight.layout != torch.strided
            or weight.device.type not in ("cpu", "cuda")
            or tuple(weight.shape) != (self.vocab_size, self.hidden_size)
            or not weight.is_contiguous()
        ):
            raise ValueError("Draft vocabulary head requires full-width contiguous BF16 or validated SM120 INT8 weights")
        if self.int8_rows and (
            not fast_int8
            or not weight.is_cuda
            or lm_head.sm120_weight_scale.layout != torch.strided
            or not lm_head.sm120_weight_scale.is_contiguous()
        ):
            raise ValueError("Draft vocabulary INT8 rows require a validated CUDA G128 INT8 head")
        if (
            (not fast_int8 and should_apply_lm_head_quant_method(lm_head, getattr(lm_head, "quant_method", None)))
            or hasattr(lm_head, "set_lora")
            or hasattr(lm_head, "apply_lora")
            or getattr(lm_head, "bias", None) is not None
        ):
            raise ValueError("Draft vocabulary head does not support this quantization, LoRA, or bias")

    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None):
        self._validate_head(lm_head)
        self._validate_scale()
        weight = lm_head.weight
        scale = getattr(lm_head, "sm120_weight_scale", None)
        if self._source_scale is not None:
            if (scale is not self._source_scale() or _tensor_version(scale) != self._source_scale_version
                    or scale.data_ptr() != self._source_scale_ptr or scale.stride() != self._source_scale_stride):
                raise RuntimeError("Draft vocabulary source scales changed; rebuild the selected rows")
        elif scale is not None:
            raise RuntimeError("Draft vocabulary source quantization changed; rebuild the selected rows")
        if (
            lm_head is not self._source_head()
            or weight is not self._source_weight()
            or _tensor_version(weight) != self._source_version
            or weight.data_ptr() != self._source_data_ptr
            or weight.stride() != self._source_stride
            or weight.device != self._source_device
        ):
            raise RuntimeError("Draft vocabulary source head changed; rebuild the selected rows")
        if embedding_bias is not None:
            raise ValueError("Draft vocabulary head does not support embedding_bias")
        if (
            hidden_states.dtype != torch.bfloat16
            or hidden_states.device != weight.device
            or hidden_states.ndim != 2
            or hidden_states.shape[-1] != self.hidden_size
            or self.selected_weight.dtype != (torch.int8 if self.int8_rows else torch.bfloat16)
            or self.selected_weight.device != weight.device
            or self.token_ids.dtype != torch.int64
            or self.token_ids.device != weight.device
        ):
            raise ValueError("Draft vocabulary head requires colocated BF16 activations and row buffers")
        if self.int8_rows:
            if (
                not is_sm120_int8_linear(self)
                or self.selected_weight.shape != (self.token_ids.numel(), self.hidden_size)
                or not self.selected_weight.is_contiguous()
                or not self.sm120_weight_scale.is_contiguous()
            ):
                raise ValueError("Draft vocabulary INT8 row buffers changed format; rebuild the selected rows")
            # The shared implementation returns BF16 and bounds unpack fallback
            # by output-row chunks; the parent then converts/scales float logits.
            selected_logits = apply_sm120_int8_linear(self, hidden_states)
        else:
            selected_logits = torch.matmul(hidden_states, self.selected_weight.T)
        logits = selected_logits.new_full((hidden_states.shape[0], self.vocab_size), -torch.inf)
        logits.index_copy_(1, self.token_ids, selected_logits)
        return logits
