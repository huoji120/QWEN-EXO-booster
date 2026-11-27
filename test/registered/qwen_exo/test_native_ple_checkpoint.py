"""CPU codec checks and opt-in CUDA parity for the frozen checkpoint reference."""
import json
import struct

import pytest
import torch
from torch.nn import functional as F

from qwen_exo_booster.native_ple_checkpoint import (
    FrozenCheckpointExperts,
    IndexedCheckpoint,
    frozen_linear,
    validate_cuda_linear_parity,
)


_SAFETENSOR_DTYPES = {
    torch.uint8: "U8", torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2", torch.bfloat16: "BF16",
    torch.float16: "F16", torch.float32: "F32", torch.float64: "F64",
}


def _checkpoint(root, tensors, **reader_options):
    header, body, offset = {}, [], 0
    for name, tensor in tensors.items():
        tensor = tensor.detach().contiguous()
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        header[name] = {"dtype": _SAFETENSOR_DTYPES[tensor.dtype],
                        "shape": list(tensor.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        body.append(raw)
        offset += len(raw)
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    (root / "weights.safetensors").write_bytes(struct.pack("<Q", len(data)) + data + b"".join(body))
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "weights.safetensors" for name in tensors}
    }), encoding="utf-8")
    return IndexedCheckpoint(root, **reader_options)


def _nvfp4(prefix="linear", *, scale=2.0, global_scale=0.25):
    # Every E2M1 code appears exactly once; opposite nibbles differ, including +/-0.
    return {
        prefix + ".weight": torch.tensor([[0x10, 0x32, 0x54, 0x76,
                                           0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8),
        prefix + ".weight_scale": torch.tensor([[scale]], dtype=torch.float8_e4m3fn),
        prefix + ".weight_scale_2": torch.tensor(global_scale, dtype=torch.float32),
        # Nonunit activation calibration must NOT multiply decoded W4A16 weights.
        prefix + ".input_scale": torch.tensor(17.0, dtype=torch.float32),
    }


def test_nvfp4_signed_zero_nibble_order_and_both_scale_factors(tmp_path):
    with _checkpoint(tmp_path, _nvfp4()) as checkpoint:
        actual = checkpoint.decode_linear("linear", "cpu", torch.float32)
    expected = torch.tensor([[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0,
                              -0.0, -0.25, -0.5, -0.75, -1.0, -1.5, -2.0, -3.0]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not actual[0, 0].signbit() and actual[0, 8].signbit()


def test_nvfp4_distinct_column_blocks_and_rows(tmp_path):
    tensors = _nvfp4()
    tensors["linear.weight"] = tensors["linear.weight"].repeat(2, 2)
    tensors["linear.weight_scale"] = torch.tensor([[1.0, 2.0], [4.0, 8.0]], dtype=torch.float8_e4m3fn)
    tensors["linear.weight_scale_2"] = torch.tensor(0.5)
    with _checkpoint(tmp_path, tensors) as checkpoint:
        actual = checkpoint.decode_linear("linear", "cpu", torch.float64)
    codes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                          -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float64)
    expected = torch.stack((torch.cat((codes * 0.5, codes)),
                            torch.cat((codes * 2, codes * 4))))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_fp8_ragged_128_blocks_apply_inverse_named_dequant_scale(tmp_path, dtype):
    values = torch.ones(129, 131, dtype=torch.float32)
    values[0, 0], values[128, 130] = -2.0, -4.0
    tensors = {"fp8.weight": values.to(dtype),
               "fp8.weight_scale_inv": torch.tensor([[0.5, 2.0], [4.0, 8.0]], dtype=torch.bfloat16)}
    with _checkpoint(tmp_path, tensors) as checkpoint:
        actual = checkpoint.decode_linear("fp8", "cpu", torch.float32)
    expected = torch.empty_like(values)
    expected[:128, :128] = values[:128, :128] * 0.5
    expected[:128, 128:] = values[:128, 128:] * 2.0
    expected[128:, :128] = values[128:, :128] * 4.0
    expected[128:, 128:] = values[128:, 128:] * 8.0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_plain_weight_row_reads_are_independent_and_survive_close(tmp_path, dtype):
    source = torch.arange(15, dtype=torch.float32).reshape(5, 3).to(dtype)
    checkpoint = _checkpoint(tmp_path, {"plain.weight": source})
    selected = checkpoint.read("plain.weight", rows=slice(1, 4))
    selected[0, 0] = -100
    torch.testing.assert_close(checkpoint.read("plain.weight"), source)
    empty = checkpoint.read("plain.weight", rows=slice(4, 2))
    assert empty.shape == (0, 3)
    torch.testing.assert_close(checkpoint.decode_linear("plain", "cpu", torch.float64), source.double())
    checkpoint.close()
    assert selected[0, 0] == -100
    with pytest.raises(RuntimeError, match="closed"):
        checkpoint.read("plain.weight")


@pytest.mark.parametrize("scale_key,value", [
    ("weight_scale", 0.0), ("weight_scale", -1.0),
    ("weight_scale", float("nan")), ("weight_scale_2", 0.0),
    ("weight_scale_2", float("inf")), ("input_scale", -2.0),
])
def test_invalid_quantization_scales_fail_closed(tmp_path, scale_key, value):
    tensors = _nvfp4()
    tensors["linear." + scale_key].fill_(value)
    with _checkpoint(tmp_path, tensors) as checkpoint:
        with pytest.raises(ValueError, match="finite and strictly positive"):
            checkpoint.decode_linear("linear", "cpu", torch.float32)


def test_scale_geometry_and_missing_scale_rejected(tmp_path):
    tensors = _nvfp4()
    tensors["linear.weight_scale"] = torch.ones(1, 2, dtype=torch.float8_e4m3fn)
    with _checkpoint(tmp_path, tensors) as checkpoint:
        with pytest.raises(ValueError, match="per 16 columns"):
            checkpoint.decode_linear("linear", "cpu", torch.float32)
    del tensors["linear.weight_scale_2"]
    with _checkpoint(tmp_path, tensors) as checkpoint:
        with pytest.raises(KeyError):
            checkpoint.decode_linear("linear", "cpu", torch.float32)


def test_frozen_linear_backward_redecodes_without_saving_dense_weights(tmp_path):
    with _checkpoint(tmp_path, _nvfp4()) as checkpoint:
        weight = checkpoint.decode_linear("linear", "cpu", torch.float64)
        inputs = torch.linspace(-1, 1, 32, dtype=torch.float64).reshape(2, 16).requires_grad_()
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            output = frozen_linear(inputs, checkpoint, "linear")
        assert saved == []
        torch.testing.assert_close(output, F.linear(inputs, weight), rtol=0, atol=0)
        upstream = torch.tensor([[0.25], [-0.5]], dtype=torch.float64)
        output.backward(upstream)
        torch.testing.assert_close(inputs.grad, upstream @ weight, rtol=0, atol=0)
        assert not weight.requires_grad
        no_grad_output = frozen_linear(inputs.detach(), checkpoint, "linear")
        assert not no_grad_output.requires_grad


def test_experts_keep_all_ten_routes_repeats_and_router_gradients(tmp_path):
    tensors, weights = {}, {}
    for expert in range(3):
        parts = {
            "gate_proj": torch.tensor([[0.2, -0.1], [0.3, 0.4], [-0.2, 0.5]], dtype=torch.float64) + expert * 0.05,
            "up_proj": torch.tensor([[0.5, 0.1], [-0.4, 0.2], [0.3, -0.2]], dtype=torch.float64) - expert * 0.03,
            "down_proj": torch.tensor([[0.2, -0.1, 0.4], [0.3, 0.5, -0.2]], dtype=torch.float64) + expert * 0.02,
        }
        weights[expert] = parts
        tensors.update({f"experts.{expert}.{part}.weight": weight for part, weight in parts.items()})
    with _checkpoint(tmp_path, tensors) as checkpoint:
        experts = FrozenCheckpointExperts(checkpoint, "experts", 3, 2, 3)
        inputs = torch.tensor([[0.4, -0.8], [-0.2, 0.6]], dtype=torch.float64, requires_grad=True)
        routes = torch.tensor([[0, 1, 0, 2, 2, 1, 0, 1, 2, 0], [2, 2, 1, 0, 0, 1, 2, 0, 1, 2]])
        routing = torch.linspace(0.01, 0.2, 20, dtype=torch.float64).reshape(2, 10).requires_grad_()
        actual = experts(inputs, routes, routing)
        ref_inputs = inputs.detach().clone().requires_grad_()
        ref_routing = routing.detach().clone().requires_grad_()
        rows = []
        for token in range(2):
            row = torch.zeros(2, dtype=torch.float64)
            for slot in range(10):
                part = weights[routes[token, slot].item()]
                x = ref_inputs[token]
                value = F.linear(F.silu(F.linear(x, part["gate_proj"])) * F.linear(x, part["up_proj"]), part["down_proj"])
                row = row + value * ref_routing[token, slot]
            rows.append(row)
        expected = torch.stack(rows)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        upstream = torch.tensor([[1.0, -0.4], [0.2, 0.7]], dtype=torch.float64)
        actual.backward(upstream)
        expected.backward(upstream)
        torch.testing.assert_close(inputs.grad, ref_inputs.grad, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(routing.grad, ref_routing.grad, rtol=1e-12, atol=1e-12)
        assert list(experts.parameters()) == []
        empty = inputs.detach()[:0].requires_grad_()
        empty_routes = routes[:0]
        empty_weights = routing.detach()[:0].requires_grad_()
        experts(empty, empty_routes, empty_weights).sum().backward()
        assert empty.grad.shape == (0, 2) and empty_weights.grad.shape == (0, 10)


@pytest.mark.parametrize("corruption", ["truncated", "trailing", "overlap", "missing", "escaping", "duplicate"])
def test_corrupt_or_escaping_checkpoint_rejected(tmp_path, corruption):
    checkpoint = _checkpoint(tmp_path, {"a.weight": torch.ones(2, 2), "b.weight": torch.zeros(2, 2)})
    checkpoint.close()
    shard = tmp_path / "weights.safetensors"
    raw = shard.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + size])
    index = tmp_path / "model.safetensors.index.json"
    if corruption == "truncated":
        shard.write_bytes(raw[:-1])
    elif corruption == "trailing":
        shard.write_bytes(raw + b"\0")
    elif corruption == "overlap":
        header["b.weight"]["data_offsets"] = header["a.weight"]["data_offsets"]
        encoded = json.dumps(header).encode()
        shard.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw[8 + size:])
    elif corruption == "missing":
        index.write_text(json.dumps({"weight_map": {"absent.weight": "weights.safetensors"}}), encoding="utf-8")
    elif corruption == "escaping":
        index.write_text(json.dumps({"weight_map": {"a.weight": "../escape.safetensors"}}), encoding="utf-8")
    else:
        index.write_text('{"weight_map":{"a.weight":"weights.safetensors","a.weight":"weights.safetensors"}}', encoding="utf-8")
    with pytest.raises(ValueError):
        IndexedCheckpoint(tmp_path)


def test_changed_shard_cannot_be_read_from_stale_metadata(tmp_path):
    with _checkpoint(tmp_path, {"a.weight": torch.ones(2, 2)}) as checkpoint:
        shard = tmp_path / "weights.safetensors"
        with shard.open("ab") as source:
            source.write(b"\0")
        with pytest.raises(ValueError, match="changed after validation"):
            checkpoint.read("a.weight")


def test_cached_contract_still_rejects_modified_shard(tmp_path):
    with _checkpoint(tmp_path, _nvfp4()) as checkpoint:
        assert checkpoint.validate_linear("linear") == (1, 16)
        shard = tmp_path / "weights.safetensors"
        with shard.open("ab") as source:
            source.write(b"\0")
        with pytest.raises(ValueError, match="changed after validation"):
            checkpoint.validate_linear("linear")


@pytest.mark.parametrize("scale_key,value", [
    ("weight_scale", 0.0), ("weight_scale", float("nan")),
    ("weight_scale_2", float("inf")), ("input_scale", -2.0),
])
def test_startup_contract_rejects_invalid_scales(tmp_path, scale_key, value):
    tensors = _nvfp4()
    tensors["linear." + scale_key].fill_(value)
    with _checkpoint(tmp_path, tensors) as checkpoint:
        with pytest.raises(ValueError, match="finite and strictly positive"):
            checkpoint.validate_linear("linear")


@pytest.fixture
def packed_cache_cuda(monkeypatch):
    """Exercise cache ownership on CPU; this is not CUDA lifetime/parity proof."""
    state = {"capturing": False, "uploads": [], "waits": [], "events": []}

    class Stream:
        def wait_event(self, event):
            state["waits"].append((self, event))

    class Event:
        def __init__(self):
            self.stream = None
            state["events"].append(self)

        def record(self, stream):
            self.stream = stream

    class Upload:
        def __init__(self, value):
            self.value = value
            self.streams = []

        def to(self, *, device):
            self.device = device
            state["uploads"].append(self)
            return self

        def contiguous(self):
            assert self.value.is_contiguous()
            return self

        def record_stream(self, stream):
            self.streams.append(stream)

    state["stream"] = Stream()
    state["new_stream"] = Stream
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state["capturing"])
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: state["stream"])
    monkeypatch.setattr(torch.cuda, "Event", Event)

    def attach(checkpoint):
        # Validate using real CPU tensors before replacing only the upload boundary.
        for prefix in ("linear0", "linear1", "linear2"):
            checkpoint.validate_linear(prefix)
        read = checkpoint.read
        monkeypatch.setattr(checkpoint, "read", lambda name: Upload(read(name)))

    state["attach"] = attach
    return state


@pytest.mark.parametrize("cache_bytes", [0, 12, 13, 26])
def test_packed_cache_cpu_byte_bounds_and_clear(tmp_path, packed_cache_cuda, cache_bytes):
    tensors = {}
    for i in range(3):
        tensors.update(_nvfp4(f"linear{i}"))
    checkpoint = _checkpoint(tmp_path, tensors, packed_cache_bytes=cache_bytes)
    state = packed_cache_cuda
    try:
        state["attach"](checkpoint)
        for i in range(3):
            uploaded = checkpoint._cuda_tensors(f"linear{i}", torch.device("cuda:0"))
            # 8 packed bytes + 1 FP8 scale byte + 4 FP32 global-scale bytes.
            assert [value.value.numel() * value.value.element_size() for value in uploaded] == [8, 1, 4]
            for suffix, value in zip(("weight", "weight_scale", "weight_scale_2"), uploaded):
                expected = tensors[f"linear{i}.{suffix}"]
                assert value.value.dtype == expected.dtype
                assert torch.equal(value.value.reshape(-1).view(torch.uint8),
                                   expected.reshape(-1).view(torch.uint8))
                assert value.streams == [state["stream"]]
            count = min(i + 1, cache_bytes // 13)
            assert checkpoint.device_cache_info()["bytes"] == count * 13
            assert checkpoint.device_cache_info()["entries"] == count
        assert len(state["uploads"]) == 9
        checkpoint.clear_device_cache()
        assert checkpoint.device_cache_info() == {
            "bytes": 0, "limit_bytes": cache_bytes, "entries": 0, "device": "None"}
    finally:
        checkpoint.close()


def test_packed_cache_cpu_lru_hit_stream_handoff_and_device_change(tmp_path, packed_cache_cuda):
    tensors = {}
    for i in range(3):
        tensors.update(_nvfp4(f"linear{i}"))
    with _checkpoint(tmp_path, tensors, packed_cache_bytes=26) as checkpoint:
        state = packed_cache_cuda
        state["attach"](checkpoint)
        device = torch.device("cuda:0")
        first_stream = state["stream"]
        first = checkpoint._cuda_tensors("linear0", device)
        checkpoint._cuda_tensors("linear1", device)
        ready = state["events"][0]
        assert ready.stream is first_stream
        state["stream"] = state["new_stream"]()
        assert checkpoint._cuda_tensors("linear0", device) is first
        assert len(state["uploads"]) == 6
        assert state["waits"] == [(state["stream"], ready)]
        assert all(value.streams == [first_stream, state["stream"]] for value in first)
        checkpoint._cuda_tensors("linear2", device)
        assert list(checkpoint._packed_cache) == ["linear0", "linear2"]
        checkpoint._cuda_tensors("linear0", torch.device("cuda:1"))
        assert list(checkpoint._packed_cache) == ["linear0"]
        assert len(state["uploads"]) == 12
        assert checkpoint.device_cache_info()["bytes"] == 13
    assert checkpoint.device_cache_info()["entries"] == 0


def test_packed_cache_cpu_capture_rejection_and_mutation_detection(tmp_path, packed_cache_cuda):
    tensors = {}
    for i in range(3):
        tensors.update(_nvfp4(f"linear{i}"))
    with _checkpoint(tmp_path, tensors, packed_cache_bytes=26) as checkpoint:
        state = packed_cache_cuda
        state["attach"](checkpoint)
        checkpoint._cuda_tensors("linear0", torch.device("cuda:0"))
        before = checkpoint.device_cache_info()
        state["capturing"] = True
        with pytest.raises(RuntimeError, match="does not support CUDA graph capture"):
            checkpoint._cuda_tensors("linear1", torch.device("cuda:1"))
        assert checkpoint.device_cache_info() == before
        assert len(state["uploads"]) == 3
        state["capturing"] = False
        with (tmp_path / "weights.safetensors").open("ab") as source:
            source.write(b"\0")
        with pytest.raises(ValueError, match="changed after validation"):
            checkpoint.decode_linear("linear0", "cuda:0", torch.float32)
        assert len(state["uploads"]) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA codec validation")
@pytest.mark.parametrize("codec", ["nvfp4", "fp8_e4m3", "fp8_e5m2", "bf16"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_codec_forward_and_activation_backward(tmp_path, codec, dtype):
    if codec == "nvfp4":
        tensors = _nvfp4(global_scale=0.13)
        tensors["linear.weight"] = tensors["linear.weight"].repeat(129, 4)
        scales = torch.tensor([[0.5, 1.25, 2.75, 16.0]], dtype=torch.float8_e4m3fn)
        tensors["linear.weight_scale"] = scales.repeat(129, 1)
    else:
        # Noncontiguous source plus ragged final row/column blocks.
        values = torch.linspace(-3, 3, 129 * 131).reshape(131, 129).T
        weight_dtype = {"fp8_e4m3": torch.float8_e4m3fn,
                        "fp8_e5m2": torch.float8_e5m2,
                        "bf16": torch.bfloat16}[codec]
        tensors = {"linear.weight": values.to(weight_dtype)}
        if codec != "bf16":
            tensors["linear.weight_scale_inv"] = torch.tensor([[0.5, 2.0], [4.0, 8.0]]).T
    with _checkpoint(tmp_path, tensors) as checkpoint:
        result = validate_cuda_linear_parity(checkpoint, "linear", dtype=dtype)
        assert result["decode_max_abs_error"] == 0
        assert result["forward_max_abs_error"] == 0
        assert result["dx_max_abs_error"] == 0
        if codec == "bf16":
            assert checkpoint.device_cache_info()["bytes"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA codec validation")
def test_cuda_tensor_decoder_retains_signed_zero_and_scale_order(tmp_path, monkeypatch):
    import qwen_exo_booster.native_ple_checkpoint as codec
    monkeypatch.setattr(codec, "_NVFP4_CUDA_KERNEL", False)
    with _checkpoint(tmp_path, _nvfp4(global_scale=0.13)) as checkpoint:
        validate_cuda_linear_parity(checkpoint, "linear", dtype=torch.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA cache validation")
@pytest.mark.parametrize("cache_bytes", [0, 12, 26])
def test_cuda_eviction_and_cross_stream_backward_redecode(tmp_path, cache_bytes):
    tensors = {}
    for i in range(3):
        tensors.update(_nvfp4(f"linear{i}", global_scale=0.25 * (i + 1)))
    checkpoint = _checkpoint(tmp_path, tensors, packed_cache_bytes=cache_bytes)
    try:
        inputs = torch.arange(16, device="cuda", dtype=torch.float32).reshape(1, 16).requires_grad_()
        reference = checkpoint.decode_linear("linear0", "cpu", torch.float32).cuda()
        first = torch.cuda.Stream()
        first.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(first):
            output = frozen_linear(inputs, checkpoint, "linear0")
        torch.cuda.current_stream().wait_stream(first)
        # Consume a cache hit on another stream, then force its eviction.
        torch.testing.assert_close(checkpoint.decode_linear("linear0", "cuda", torch.float32), reference)
        for prefix in ("linear1", "linear2"):
            validate_cuda_linear_parity(checkpoint, prefix, dtype=torch.float32)
            assert checkpoint.device_cache_info()["bytes"] <= cache_bytes
        output.sum().backward()
        torch.testing.assert_close(output, F.linear(inputs.detach(), reference), rtol=0, atol=0)
        torch.testing.assert_close(inputs.grad, reference, rtol=0, atol=0)
        assert checkpoint.device_cache_info()["bytes"] <= cache_bytes
        checkpoint.clear_device_cache()
        assert checkpoint.device_cache_info()["bytes"] == 0
        torch.testing.assert_close(checkpoint.decode_linear("linear0", "cuda", torch.float32), reference)
    finally:
        checkpoint.close()
    assert checkpoint.device_cache_info()["bytes"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        checkpoint.decode_linear("linear0", "cuda", torch.float32)


def _routed_fixture(root, num_experts=3):
    tensors = {}
    for expert in range(num_experts):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"experts.{expert}.{projection}"
            values = _nvfp4(prefix, scale=1.0, global_scale=0.01 * (expert + 1))
            values[prefix + ".weight"] = values[prefix + ".weight"].repeat(16, 1)
            values[prefix + ".weight_scale"] = values[prefix + ".weight_scale"].repeat(16, 1)
            tensors.update(values)
    return _checkpoint(root, tensors)


@pytest.mark.parametrize("num_experts", [3, 512])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_routed_lora_zero_increment_sparse_gradients_and_adam(tmp_path, checkpointed, num_experts):
    from torch.utils.checkpoint import checkpoint as recompute

    with _routed_fixture(tmp_path, num_experts) as source:
        experts = FrozenCheckpointExperts(source, "experts", num_experts, 16, 16)
        x = torch.linspace(-0.5, 0.5, 32).reshape(2, 16).requires_grad_()
        routes = torch.tensor([[0, 2, 0, 2, 0, 2, 0, 2, 0, 2]] * 2)
        weights = torch.linspace(0.01, 0.2, 20).reshape(2, 10).requires_grad_()
        baseline = experts(x, routes, weights)
        baseline.sum().backward()
        baseline_x_grad, baseline_weight_grad = x.grad.clone(), weights.grad.clone()
        x.grad = weights.grad = None
        experts.attach_lora(4, 8.0, device="cpu")
        assert len(list(experts.parameters())) == num_experts * 3 * 2
        assert len({p.data_ptr() for p in experts.parameters()}) == num_experts * 3 * 2
        with pytest.raises(ValueError, match="already_attached"):
            experts.attach_lora(4, 8.0, device="cpu")
        before = {name: p.detach().clone() for name, p in experts.named_parameters()}
        optimizer = torch.optim.Adam(experts.parameters(), lr=1e-3)
        result = (recompute(experts, x, routes, weights, use_reentrant=False)
                  if checkpointed else experts(x, routes, weights))
        torch.testing.assert_close(result, baseline, rtol=0, atol=0)
        result.sum().backward()
        torch.testing.assert_close(x.grad, baseline_x_grad, rtol=0, atol=0)
        torch.testing.assert_close(weights.grad, baseline_weight_grad, rtol=0, atol=0)
        assert experts.active_lora_experts == {0, 2}
        for expert, projections in enumerate(experts.lora_experts):
            for adapter in projections.values():
                assert adapter.scale == 2.0
                if expert not in (0, 2):
                    assert adapter.lora_A.grad is None and adapter.lora_B.grad is None
                else:
                    assert adapter.lora_A.grad is not None and not adapter.lora_A.grad.any()
                    assert adapter.lora_B.grad is not None and adapter.lora_B.grad.any()
                    assert torch.isfinite(adapter.lora_B.grad).all()
        optimizer.step()
        for name, p in experts.named_parameters():
            if int(name.split(".")[1]) not in (0, 2):
                assert torch.equal(p, before[name]) and p not in optimizer.state
            else:
                assert optimizer.state[p]["step"].item() == 1
        experts.zero_grad(set_to_none=True)
        experts.active_lora_experts.clear()
        with torch.no_grad():
            experts(x, routes, weights)
        assert experts.active_lora_experts == set()
        experts(x, torch.ones(2, 1, dtype=torch.long), weights[:, :1]).sum().backward()
        optimizer.step()
        assert experts.active_lora_experts == {1}
        assert all(state["step"].item() == 1 for state in optimizer.state.values())


def test_routed_lora_nonzero_matches_explicit_projection_reference(tmp_path):
    with _routed_fixture(tmp_path) as source:
        experts = FrozenCheckpointExperts(source, "experts", 3, 16, 16)
        experts.attach_lora(4, 8.0, device="cpu")
        with torch.no_grad():
            for projections in experts.lora_experts:
                for adapter in projections.values():
                    adapter.lora_B.copy_(torch.arange(64).reshape(16, 4).sin() * 0.01)
        x = torch.linspace(-0.5, 0.5, 32).reshape(2, 16).requires_grad_()
        routes = torch.tensor([[2, 0, 2], [0, 2, 0]])
        weights = torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]], requires_grad=True)
        actual = experts(x, routes, weights)
        ref_x = x.detach().clone().requires_grad_()
        ref_weights = weights.detach().clone().requires_grad_()
        ref_parameters = {name: p.detach().clone().requires_grad_() for name, p in experts.named_parameters()}

        def project(value, expert, part):
            base = F.linear(value, source.decode_linear(f"experts.{expert}.{part}", "cpu", torch.float32))
            a = ref_parameters[f"lora_experts.{expert}.{part}.lora_A"]
            b = ref_parameters[f"lora_experts.{expert}.{part}.lora_B"]
            return base + F.linear(F.linear(value, a), b) * 2

        expected = ref_x * 0 + ref_weights.sum() * 0
        for expert in (0, 2):
            tokens, slots = torch.where(routes == expert)
            selected = ref_x.index_select(0, tokens)
            intermediate = F.silu(project(selected, expert, "gate_proj")) * project(selected, expert, "up_proj")
            value = project(intermediate, expert, "down_proj") * ref_weights[tokens, slots, None]
            expected.index_add_(0, tokens, value)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(x.grad, ref_x.grad)
        torch.testing.assert_close(weights.grad, ref_weights.grad)
        for name, p in experts.named_parameters():
            if p.grad is None:
                assert ref_parameters[name].grad is None
            else:
                torch.testing.assert_close(p.grad, ref_parameters[name].grad)


def test_routed_lora_config_keeps_legacy_metadata_and_canonical_order():
    from qwen_exo_booster.native_mid_lora import MidLoraConfig, _targets

    for rank, modules in ((8, ("down_proj",)), (32, ("down_proj",)),
                          (32, ("gate_proj", "up_proj", "down_proj"))):
        config = MidLoraConfig(rank=rank, target_modules=modules)
        config.validate(48)
        assert "routed_rank" not in config.to_dict() and "routed_alpha" not in config.to_dict()
        assert ("target_modules" in config.to_dict()) == (len(modules) > 1)
    config = MidLoraConfig(first_layer=16, last_layer=17, rank=32, alpha=16,
                           target_modules=("gate_proj", "up_proj", "down_proj"), routed_rank=4)
    config.validate(48)
    assert config.to_dict()["routed_rank"] == 4 and config.to_dict()["routed_alpha"] == 8.0
    targets = _targets(config)
    assert len(targets) == 2 * 3 + 2 * 512 * 3
    assert targets[:6] == [f"model.layers.{i}.mlp.shared_expert.{p}" for i in (16, 17)
                            for p in config.target_modules]
    assert targets[6:] == [f"model.layers.{i}.mlp.experts.{e}.{p}" for i in (16, 17)
                           for e in range(512) for p in config.target_modules]
    from dataclasses import replace
    for changes in ({"routed_rank": 1}, {"routed_rank": True}, {"routed_alpha": float("nan")},
                    {"routed_alpha": 4}, {"target_modules": ("down_proj",)}):
        with pytest.raises(ValueError, match="routed"):
            replace(config, **changes).validate(48)


@pytest.mark.parametrize("checkpointed", [False, True])
def test_routed_lora_native_suffix_schema_activity_roundtrip(tmp_path, checkpointed):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from qwen_exo_booster.native_mid_lora import (
        MidLoraConfig, _targets, build_persistent_mid_lora, collect_prefix,
    )
    from qwen_exo_booster.native_ple_training_backend import _tiny_native_ple_fixture

    with _tiny_native_ple_fixture() as (_, model, ids, history, _):
        model.eval()
        model.requires_grad_(False)
        model.gradient_checkpointing_disable()
        config = MidLoraConfig(first_layer=1, last_layer=1, rank=32, alpha=16,
                               target_modules=("gate_proj", "up_proj", "down_proj"),
                               routed_rank=4, gradient_checkpointing=checkpointed)
        state = collect_prefix(model, ids, first_layer=1, ple_history=history)
        with torch.no_grad():
            baseline = model.forward_hidden(ids, ple_history=history, ple_mode="off")
        suffix = build_persistent_mid_lora(model, config)
        try:
            tensors = suffix._adapter_tensors()
            assert suffix.target_names == _targets(config, model.config.num_experts)
            assert list(tensors) == [target + part for target in suffix.target_names
                                     for part in (".lora_A", ".lora_B")]
            assert [id(p) for p in suffix.adapter_parameters()] == [id(p) for p in tensors.values()]
            assert {id(p) for p in model.parameters() if p.requires_grad} == {id(p) for p in tensors.values()}
            with torch.no_grad():
                torch.testing.assert_close(suffix.forward_hidden(state), baseline, rtol=0, atol=0)
            suffix.zero_grad(set_to_none=True)
            assert suffix.active_parameter_names() == set(tensors) - suffix.optional_parameter_names()
            suffix.loss(state, ids, chunk_size=3).backward()
            active = suffix.active_parameter_names()
            assert active - (set(tensors) - suffix.optional_parameter_names())
            for name, p in tensors.items():
                assert (p.grad is not None) == (name in active)
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
            assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            metadata = suffix._adapter_metadata()
            assert metadata["schema"] == "native-mid-lora-shared-routed-v5-fp32-block8"
            with torch.no_grad():
                for name, p in tensors.items():
                    if name.endswith("lora_B"):
                        p.fill_(0.001)
            path = tmp_path / "adapter.safetensors"
            suffix.save_adapter(path)
            saved = {name: p.detach().clone() for name, p in tensors.items()}
            with torch.no_grad():
                for p in tensors.values():
                    p.zero_()
            suffix.load_adapter(path)
            assert all(torch.equal(p, saved[name]) for name, p in tensors.items())
            with safe_open(path, framework="pt", device="cpu") as source:
                saved_metadata = json.loads(source.metadata()["native_mid_lora"])
            for bad_kind in ("schema", "config", "targets", "missing", "shape", "nonfinite"):
                bad_metadata = json.loads(json.dumps(saved_metadata))
                bad_tensors = {name: p.clone() for name, p in saved.items()}
                key = next(name for name in saved if ".experts." in name)
                if bad_kind == "schema":
                    bad_metadata["schema"] = "native-mid-lora-shared-mlp-v4-fp32-block8"
                elif bad_kind == "config":
                    bad_metadata["config"]["routed_alpha"] = 4
                elif bad_kind == "targets":
                    bad_metadata["targets"].reverse()
                elif bad_kind == "missing":
                    del bad_tensors[key]
                elif bad_kind == "shape":
                    bad_tensors[key] = bad_tensors[key][:1].contiguous()
                else:
                    bad_tensors[key].fill_(float("nan"))
                bad_path = tmp_path / f"bad-{bad_kind}.safetensors"
                save_file(bad_tensors, bad_path, metadata={"native_mid_lora": json.dumps(bad_metadata)})
                with pytest.raises(ValueError, match="adapter"):
                    suffix.load_adapter(bad_path)
                assert all(torch.equal(p, saved[name]) for name, p in tensors.items())
            suffix.zero_grad()
            assert all(p.grad is None for p in tensors.values())
            assert suffix.active_parameter_names() == set(tensors) - suffix.optional_parameter_names()
        finally:
            suffix.close()


def test_routed_lora_cpu_verification_entrypoint():
    from qwen_exo_booster.native_mid_lora import verify_tiny_mid_lora_backward

    report = verify_tiny_mid_lora_backward(
        target_modules=("gate_proj", "up_proj", "down_proj"), rank=32, alpha=16,
        routed_rank=4, routed_alpha=8.0)
    assert report["adapter_schema"] == "native-mid-lora-shared-routed-v5-fp32-block8"
    assert report["route_evidence_gradients_verified"]
    assert report["active_adapter_parameters"] > 6
    assert report["original_gradients"] == 0
    assert report["original_weights_unchanged"] and report["adapter_roundtrip_exact"]
