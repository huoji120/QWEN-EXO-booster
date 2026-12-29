# SPDX-License-Identifier: Apache-2.0
"""CPU gates. Set GB10_TEST_LIBRARY_DIR to include the real UCP loopback test."""
import ctypes as C
import os
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from qwen_exo_booster.gb10_head_binding import configure_target_head_tp
from qwen_exo_booster.gb10_verify_link import (
    HEADER,
    REPLY_BYTES,
    REQUEST_BYTES,
    identity,
    load_transport,
    rendezvous,
)
from qwen_exo_booster.gb10_verify_owner import AUDIT, HEAD, GraphHead, selected_variant
from qwen_exo_booster.sm121_dense_profile import SM121_DENSE_PROFILE_MARKER
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture
def directory(tmp_path):
    if sys.platform != "linux":
        pytest.skip("The graph peer requires Linux Unix sockets and UCX")
    tmp_path.chmod(0o700)
    return tmp_path


def test_default_and_conflicting_backends(monkeypatch):
    for key in list(os.environ):
        if key.startswith("QWEN_EXO_GB10_"):
            monkeypatch.delenv(key)
    processor = SimpleNamespace()
    configure_target_head_tp(processor, {})
    assert not vars(processor)
    monkeypatch.setenv("QWEN_EXO_GB10_GRAPH_HEAD_DIR", "/unused")
    monkeypatch.setenv("QWEN_EXO_GB10_HEAD_TP_PORT", "30000")
    with pytest.raises(ValueError, match="either"):
        configure_target_head_tp(processor, {})


def test_only_fixed_target_verification_can_bind(directory, monkeypatch):
    from sglang.srt.model_executor.cuda_graph_config import Backend

    monkeypatch.setenv("QWEN_EXO_GB10_GRAPH_HEAD_DIR", str(directory))
    args = SimpleNamespace(
        qwen_exo_sm121_dense_int8=True, model_path=str(directory), speculative_num_steps=3,
        speculative_num_draft_tokens=4, speculative_eagle_topk=1, speculative_adaptive=False,
        enable_torch_compile=False, cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(backend=Backend.FULL),
            prefill=SimpleNamespace(backend=Backend.DISABLED),
        ),
    )
    processor = SimpleNamespace(
        vocab_size=248320, config=SimpleNamespace(hidden_size=2560), use_attn_tp_group=False,
        use_fp32_lm_head=False, do_tensor_parallel_all_gather=False,
        do_tensor_parallel_all_gather_dp_attn=False, logit_scale=None,
        final_logit_softcapping=None, rl_on_policy_target=None, return_full_logits=False,
    )
    config = {"qwen_exo_sm121_dense_int8": SM121_DENSE_PROFILE_MARKER}
    with patch("sglang.srt.runtime_context.get_server_args", return_value=args), patch(
        "sglang.srt.runtime_context.get_parallel", return_value=SimpleNamespace(attn_tp_size=1, attn_dp_size=1)
    ):
        for key, value in (("speculative_num_steps", 2), ("speculative_adaptive", True),
                           ("speculative_num_draft_tokens", 3), ("enable_torch_compile", True)):
            with patch.object(args, key, value), pytest.raises(ValueError, match="3/1/4"):
                configure_target_head_tp(processor, config)
        with patch.object(args.cuda_graph_config.decode, "backend", Backend.DISABLED), \
                pytest.raises(ValueError, match="full decode"):
            configure_target_head_tp(processor, config)
        configure_target_head_tp(processor, config)
    owner = processor._gb10_graph_head
    assert owner.session is None
    with pytest.raises(RuntimeError, match="Unverified"):
        owner.replay_variant()
    with pytest.raises(RuntimeError, match="reference"):
        with owner.recording(HEAD):
            pass
    assert owner.variant is None


def test_no_silent_expert_fallback(directory):
    assert selected_variant(directory) is None
    for value, expected in (("head", HEAD), ("local", None), ("audit", AUDIT)):
        (directory / "mode").write_text(value + "\n")
        assert selected_variant(directory) == expected
    (directory / "mode").write_text("experts")
    with pytest.raises(ValueError, match="mode"):
        selected_variant(directory)
    directory.chmod(0o755)
    with pytest.raises(ValueError, match="private"):
        GraphHead(directory, directory)


def test_shared_int8_weight_keeps_draft_and_uncaptured_target_local(directory):
    from sglang.srt.layers.logits_processor import LogitsProcessor

    owner = GraphHead(directory, directory)
    target = SimpleNamespace(_gb10_graph_head=owner)
    draft = SimpleNamespace()
    head = SimpleNamespace(
        weight=torch.ones(2, 128, dtype=torch.int8), sm120_group_size=128,
        sm120_weight_scale=torch.tensor([[0.5], [0.25]], dtype=torch.bfloat16),
    )
    hidden = torch.ones(4, 128, dtype=torch.bfloat16)
    expected = torch.tensor([[64, 32]], dtype=torch.bfloat16).expand(4, 2)
    project = LogitsProcessor._compute_lm_head
    assert torch.equal(project(target, hidden, head), expected)
    with pytest.raises(ValueError, match="aligned BF16"):
        with owner.recording(HEAD):
            assert torch.equal(project(draft, hidden, head), expected)
            # A mismatched head in a split capture must not silently run locally.
            project(target, hidden, head)
    assert torch.equal(project(target, hidden, head), expected)


def test_audit_mismatch_is_sticky(directory):
    owner = GraphHead(directory, directory)
    owner.session = SimpleNamespace(
        lib=SimpleNamespace(gb10_head_error=lambda _: 0, gb10_head_calls=lambda _: 23),
        handle=1,
    )
    owner.checked = True
    owner.counts = torch.tensor([7, 0])
    (directory / "mode").write_text("audit")
    assert owner.replay_variant() == AUDIT
    assert owner.counts.tolist() == [0, 0]
    owner.counts.add_(torch.tensor([3, 1]))
    (directory / "mode").write_text("head")
    with pytest.raises(RuntimeError, match="audit failed"):
        owner.replay_variant()
    with pytest.raises(RuntimeError, match="Unverified"):
        owner.replay_variant()


def test_peer_rejects_changed_weight_scale_profile_or_rank(directory):
    config = directory / "config.json"
    config.write_bytes(b"{}")
    q = torch.zeros(4, 2560, dtype=torch.int8)
    scale = torch.ones(4, 20, dtype=torch.bfloat16)
    token = identity(directory, q, scale)
    changed = [identity(directory, q + 1, scale), identity(directory, q, scale * 2)]
    config.write_bytes(b'{"version":2}')
    changed.append(identity(directory, q, scale))
    for rank, binding in [(1, value) for value in changed] + [(0, token)]:
        a, b = socket.socketpair()
        with a, b, ThreadPoolExecutor(1) as pool:
            other = pool.submit(rendezvous, b, rank, binding)
            with pytest.raises(ConnectionError, match="mismatch"):
                rendezvous(a, 0, token)
            with pytest.raises(ConnectionError, match="mismatch"):
                other.result(timeout=5)


@pytest.mark.skipif(not os.environ.get("GB10_TEST_LIBRARY_DIR"), reason="needs built libucp transport")
def test_native_exchange_rejects_stale_reply_and_clears_output(monkeypatch):
    # Real owner callback and UCP worker; no GPU is needed for wire integrity.
    monkeypatch.setenv("UCX_TLS", "tcp,self")
    monkeypatch.setenv("UCX_NET_DEVICES", "lo")
    lib = load_transport(Path(os.environ["GB10_TEST_LIBRARY_DIR"]))
    ptr = C.c_void_p
    lib.gb10_ucx_open.argtypes = C.c_int, C.c_int
    lib.gb10_ucx_open.restype = ptr
    lib.gb10_ucx_close.argtypes = (ptr,)
    lib.gb10_ucx_close.restype = None
    lib.gb10_ucx_receive_request.argtypes = ptr, ptr, C.c_size_t
    lib.gb10_ucx_transfer.argtypes = ptr, ptr, C.c_size_t, C.c_int
    tx = C.create_string_buffer(REQUEST_BYTES)
    rx = C.create_string_buffer(REPLY_BYTES)
    data = C.create_string_buffer(REQUEST_BYTES)
    response = C.create_string_buffer(REPLY_BYTES)
    left, right = socket.socketpair()
    with left, right, ThreadPoolExecutor(1) as pool:
        opening = pool.submit(lib.gb10_ucx_open, right.fileno(), 1)
        owner = lib.gb10_head_open(left.fileno(), 0, tx, len(tx), rx, len(rx))
        peer = opening.result(timeout=35)
        assert owner and peer
        try:
            for n in (1, 2):
                tx[HEADER] = n
                callback = pool.submit(lib.gb10_head_exchange, owner)
                assert lib.gb10_ucx_receive_request(peer, data, len(data)) == REQUEST_BYTES
                assert data[HEADER] == bytes([n])
                if n == 1:
                    response[:HEADER] = data[:HEADER]
                    response[HEADER] = 23
                # Second reply deliberately carries the previous sequence.
                assert lib.gb10_ucx_transfer(peer, response, len(response), 1) == 0
                callback.result(timeout=35)
                if n == 1:
                    assert rx[0] == b"\x01" and rx[HEADER] == b"\x17"
                else:
                    assert lib.gb10_head_error(owner) != 0
                    assert rx.raw == bytes(REPLY_BYTES)
            assert lib.gb10_head_calls(owner) == 1
        finally:
            lib.gb10_head_close(owner)
            lib.gb10_ucx_close(peer)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
