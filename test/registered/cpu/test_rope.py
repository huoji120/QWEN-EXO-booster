import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from utils import precision

from sglang.srt.layers.rotary_embedding import (
    MRotaryEmbedding,
    RotaryEmbedding,
)
from sglang.srt.layers.rotary_embedding.rope_variant import (
    DeepseekScalingRotaryEmbedding,
    apply_rotary_pos_emb_native,
)
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_pos_emb_native_eager
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-b-test-cpu")
register_cpu_ci(est_time=10, suite="base-b-test-cpu-arm64")

torch.manual_seed(1234)


class TestROPE(CustomTestCase):
    def test_qwen_yarn_500k_positions_and_interleaved_tail(self):
        self._check_qwen_yarn_500k_positions(cuda=False)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA YaRN positional gate")
    def test_qwen_yarn_500k_cuda_positions_and_graph_replay(self):
        for head_size, q_heads, k_heads in ((256, 2, 1), (64, 3, 2), (256, 3, 2)):
            with self.subTest(head_size=head_size, q_heads=q_heads, k_heads=k_heads):
                self._check_qwen_yarn_500k_positions(
                    cuda=True, head_size=head_size, q_heads=q_heads, k_heads=k_heads,
                )

    def _check_qwen_yarn_500k_positions(self, *, cuda, head_size=256, q_heads=2, k_heads=1):
        from sglang.srt.layers.rotary_embedding import factory
        from sglang.srt.layers.rotary_embedding.mrope import YaRNScalingMRotaryEmbedding

        samples = torch.tensor([0, 1, 262143, 262144, 499999, 500000, 500351, 524287])
        # Compute the published YaRN equations independently of the implementation
        # helpers, retaining FP32 phase arithmetic used by serving.
        low = math.floor(64 * math.log(262144 / (32 * 2 * math.pi)) / (2 * math.log(10000000)))
        high = math.ceil(64 * math.log(262144 / (2 * math.pi)) / (2 * math.log(10000000)))
        pair = torch.arange(32, dtype=torch.float32)
        wavelength = torch.pow(torch.tensor(10000000.0), pair / 32)
        ramp = ((pair - low) / (high - low)).clamp(0, 1)
        inverse = (1 / (2 * wavelength)) * ramp + (1 / wavelength) * (1 - ramp)
        magnitude = 1 + 0.1 * math.log(2)
        positions = (samples, torch.stack((samples, samples.roll(1), samples.roll(2))))
        dtype = torch.bfloat16 if cuda else torch.float32
        query = torch.linspace(-1, 1, samples.numel() * q_heads * head_size).reshape(
            -1, q_heads * head_size,
        ).to(dtype)
        key = query[:, :k_heads * head_size].clone()

        args = SimpleNamespace(rl_on_policy_target=None)
        # Do not retain the 128 MiB table or replace another test's cached RoPE.
        with patch.dict(factory._ROPE_DICT, clear=True), \
                patch("sglang.srt.layers.rotary_embedding.base.get_server_args", return_value=args), \
                patch("sglang.srt.layers.rotary_embedding.mrope.get_server_args", return_value=args):
            rope = factory.get_rope(
                head_size=head_size, rotary_dim=head_size, max_position=524288,
                base=10000000, partial_rotary_factor=64 / head_size, dtype=dtype,
                rope_scaling={"rope_type": "yarn", "factor": 2.0,
                    "original_max_position_embeddings": 262144,
                    "rope_theta": 10000000, "partial_rotary_factor": 64 / head_size,
                    "mrope_section": [11, 11, 10], "mrope_interleaved": True},
            )
            self.assertIsInstance(rope, YaRNScalingMRotaryEmbedding)

            def reference(position, value):
                if position.ndim == 1:
                    phase = position[:, None].float() * inverse
                else:
                    axes = torch.tensor([
                        1 if i % 3 == 1 and i < 33 else
                        2 if i % 3 == 2 and i < 30 else 0
                        for i in range(32)
                    ])
                    phase = position[axes].T.float() * inverse
                cosine, sine = phase.cos() * magnitude, phase.sin() * magnitude
                value = value.float().reshape(samples.numel(), -1, head_size)
                first, second = value[..., :32], value[..., 32:64]
                rotated = torch.cat((
                    first * cosine[:, None] - second * sine[:, None],
                    second * cosine[:, None] + first * sine[:, None],
                ), dim=-1)
                return torch.cat((rotated, value[..., 64:]), dim=-1).reshape(samples.numel(), -1)

            def check(position, actual_q, actual_k):
                # The CUDA MRoPE kernel rounds its sin/cos table and output to
                # BF16. Compare with the independent FP32 result within two
                # BF16 ULPs at unit scale, not a long-context quality criterion.
                tolerance = 0.016 if cuda else 2e-6
                for actual, source in ((actual_q, query), (actual_k, key)):
                    actual = actual.cpu()
                    self.assertTrue(torch.isfinite(actual).all().item())
                    torch.testing.assert_close(actual.float(), reference(position, source),
                                               rtol=0 if cuda else 2e-6, atol=tolerance)
                    torch.testing.assert_close(actual.reshape(-1, head_size)[:, 64:],
                                               source.reshape(-1, head_size)[:, 64:], rtol=0, atol=0)

            if cuda:
                rope = rope.cuda()
            for position in positions:
                with self.subTest(multimodal=position.ndim == 2):
                    if not cuda:
                        check(position, *rope.forward_native(position, query, key))
                        continue
                    device_position = position.cuda()
                    device_q, device_k = query.cuda(), key.cuda()
                    check(position, *rope.forward_cuda(device_position, device_q, device_k))
                    if position.ndim != 2:
                        continue
                    # Warm the actual fused kernel before capture; its Q/K are
                    # in-place, so each replay must restore the original inputs.
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        device_q.copy_(query)
                        device_k.copy_(key)
                        rope.forward_cuda(device_position, device_q, device_k)
                    torch.cuda.current_stream().wait_stream(stream)
                    device_q.copy_(query)
                    device_k.copy_(key)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        captured_q, captured_k = rope.forward_cuda(device_position, device_q, device_k)
                    for fresh_position in (position.roll(1, dims=1), position):
                        device_position.copy_(fresh_position)
                        device_q.copy_(query)
                        device_k.copy_(key)
                        graph.replay()
                        check(fresh_position, captured_q, captured_k)

    def test_mrope(self):
        torch.manual_seed(100)
        head_size = 128
        seq_len = 512
        num_heads = 16
        num_kv_heads = 1
        rotary_dim = 128
        max_pos = 262144
        base = 5000000
        is_neox_style = True
        dtype = torch.bfloat16
        mrope_section = [24, 20, 20]
        mrope_interleaved = True
        positions_mrope = torch.randint(0, max_pos, (3, seq_len))
        positions_text = torch.randint(0, max_pos, (seq_len,))
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

        test_config = [
            # (dtype, is_neox_stype, mrope_interleaved, positions, mrope_section)
            (torch.bfloat16, False, True, positions_mrope, mrope_section),
            (torch.bfloat16, False, False, positions_mrope, mrope_section),
            (torch.bfloat16, False, False, positions_text, None),
            (torch.bfloat16, True, True, positions_mrope, mrope_section),
            (torch.bfloat16, True, False, positions_mrope, mrope_section),
            (torch.bfloat16, True, False, positions_text, None),
        ]
        for (
            dtype,
            is_neox_style,
            mrope_interleaved,
            positions,
            mrope_section,
        ) in test_config:
            rope = MRotaryEmbedding(
                head_size,
                rotary_dim,
                max_pos,
                base,
                is_neox_style,
                dtype,
                mrope_section,
                mrope_interleaved,
            )
            enable_autocast = True

            with torch.no_grad(), torch.amp.autocast("cpu", enabled=enable_autocast):
                q = torch.randn(seq_len, num_heads * head_size, dtype=dtype)
                q_clone = q.clone()
                k = torch.randn(seq_len, num_kv_heads * head_size, dtype=dtype)
                k_clone = k.clone()

                # ref kernel
                q_ref, k_ref = rope.forward_native(
                    query=q,
                    key=k,
                    positions=positions,
                )
                # fused rope kernel
                q_sgl, k_sgl = torch.ops.sgl_kernel.multimodal_rotary_embedding_cpu(
                    positions,
                    q_clone,
                    k_clone,
                    rope.head_size,
                    rope.cos_sin_cache,
                    rope.mrope_section,
                    rope.mrope_interleaved,
                    is_neox_style,
                )
                atol = rtol = precision[q_ref.dtype]
                torch.testing.assert_close(q_ref, q_sgl, atol=atol, rtol=rtol)
                torch.testing.assert_close(k_ref, k_sgl, atol=atol, rtol=rtol)

    def test_deepseek_v2_rope(self):
        num_head = 16
        seq_len = 1024
        q_head_dim = 192
        qk_nope_head_dim = 128
        qk_rope_head_dim = 64
        max_pos = 256
        k_dim = 576
        rotary_dim = 64
        is_neox_style = False
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

        # Create cos_sin_cache
        freqs = torch.rand(max_pos, qk_rope_head_dim // 2)
        cos = freqs.cos() * 0.7
        sin = freqs.sin() * 0.7
        cos_sin_cache = torch.cat((cos, sin), dim=-1).to(torch.bfloat16)
        positions = torch.randint(0, max_pos, (seq_len,))

        rope = DeepseekScalingRotaryEmbedding(
            qk_rope_head_dim,
            rotary_dim,
            max_pos,
            16,  # not used since cos_sin_cache is provided
            is_neox_style,
            1.0,
            torch.bfloat16,
            device="cpu",
        )
        rope.register_buffer("cos_sin_cache", cos_sin_cache)

        for dtype in [torch.bfloat16]:
            enable_autocast = True

            with torch.no_grad(), torch.amp.autocast("cpu", enabled=enable_autocast):
                q = torch.randn(seq_len, num_head, q_head_dim, dtype=dtype)
                q_clone = q.clone()
                k = torch.randn(seq_len, 1, k_dim, dtype=dtype)
                k_clone = k.clone()
                _, q_pe = q.split([qk_nope_head_dim, qk_rope_head_dim], dim=-1)
                _, q_pe_clone = q_clone.split(
                    [qk_nope_head_dim, qk_rope_head_dim], dim=-1
                )
                k_pe = k[:, :, k_dim - qk_rope_head_dim :]
                k_pe_clone = k_clone[:, :, k_dim - qk_rope_head_dim :]

                # ref kernel
                q_pe, k_pe = rope.forward_native(
                    query=q_pe,
                    key=k_pe,
                    positions=positions,
                )

                # fused rope kernel
                q_pe_clone, k_pe_clone = torch.ops.sgl_kernel.rotary_embedding_cpu(
                    positions,
                    q_pe_clone,
                    k_pe_clone,
                    rope.head_size,
                    cos_sin_cache,
                    False,
                )

                atol = rtol = precision[q_pe.dtype]
                torch.testing.assert_close(q_pe, q_pe_clone, atol=atol, rtol=rtol)
                torch.testing.assert_close(k_pe, k_pe_clone, atol=atol, rtol=rtol)
                torch.testing.assert_close(k_pe, k_pe_clone)

    def test_origin_rope(self):
        def single_test(
            head_size: int,
            rotary_dim: int,
            max_position_embeddings: int,
            base: int,
            dims: int,
            is_neox_style: bool,
            dtype: torch.dtype,
            device: str,
            batch_size: int,
            seq_len: int,
            num_q_heads: int,
            num_kv_heads: int,
        ):
            set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
            torch.manual_seed(1234)
            rope_ref = RotaryEmbedding(
                head_size,
                rotary_dim,
                max_position_embeddings,
                base,
                is_neox_style,
                dtype,
            ).to(device)
            pos_ids = torch.arange(seq_len, device=device).repeat(batch_size)
            query = torch.randn(
                batch_size * seq_len,
                num_q_heads * head_size,
                dtype=dtype,
                device=device,
            )
            key = torch.randn(
                batch_size * seq_len,
                num_kv_heads * head_size,
                dtype=dtype,
                device=device,
            )
            if dims == 4:
                query = query.view(batch_size, seq_len, num_q_heads, head_size)
                key = key.view(batch_size, seq_len, num_kv_heads, head_size)
            query_ref, key_ref = query.clone(), key.clone()
            query_cpu, key_cpu = query.clone(), key.clone()

            query_ref_out, key_ref_out = rope_ref.forward_native(
                pos_ids, query_ref, key_ref
            )
            query_cpu_out, key_cpu_out = torch.ops.sgl_kernel.rotary_embedding_cpu(
                pos_ids,
                query_cpu,
                key_cpu,
                rope_ref.head_size,
                rope_ref.cos_sin_cache.to(query.dtype),
                rope_ref.is_neox_style,
            )
            torch.testing.assert_close(
                query_ref_out, query_cpu_out, atol=1e-2, rtol=1e-2
            )
            torch.testing.assert_close(key_ref_out, key_cpu_out, atol=1e-2, rtol=1e-2)

        test_config = [
            (64, 64, 32, 8000, True, torch.bfloat16, "cpu", 32, 32, 1, 1),
            (256, 128, 4096, 10000, True, torch.bfloat16, "cpu", 2, 512, 32, 8),
            (512, 128, 311, 10000, True, torch.bfloat16, "cpu", 3, 39, 4, 2),
            (128, 128, 2048, 10000, False, torch.bfloat16, "cpu", 2, 512, 32, 8),
            (128, 128, 2048, 10000, False, torch.bfloat16, "cpu", 2, 512, 16, 4),
            (512, 128, 311, 10000, False, torch.bfloat16, "cpu", 3, 39, 4, 2),
        ]

        for (
            head_size,
            rotary_dim,
            max_position_embeddings,
            base,
            is_neox_style,
            dtype,
            device,
            batch_size,
            seq_len,
            num_q_heads,
            num_kv_heads,
        ) in test_config:
            for dim in [2, 4]:
                single_test(
                    head_size,
                    rotary_dim,
                    max_position_embeddings,
                    base,
                    dim,
                    is_neox_style,
                    dtype,
                    device,
                    batch_size,
                    seq_len,
                    num_q_heads,
                    num_kv_heads,
                )

    def test_apply_rotary_pos_emb(self):
        num_tokens = 1024
        num_heads = 8
        head_size = 72
        qkv = torch.randn(num_tokens, num_heads * head_size * 3).to(torch.bfloat16)
        query, key, _ = qkv.split(
            [num_heads * head_size, num_heads * head_size, num_heads * head_size],
            dim=-1,
        )
        query = query.view(num_tokens, num_heads, head_size)
        key = key.view(num_tokens, num_heads, head_size)
        for sincos_dtype in [torch.float32, torch.bfloat16]:
            cos = torch.rand(num_tokens, head_size).to(sincos_dtype)
            sin = torch.rand(num_tokens, head_size).to(sincos_dtype)
            q_out_ref, k_out_ref = apply_rotary_pos_emb_native(query, key, cos, sin)
            q_out_eager, k_out_eager = apply_rotary_pos_emb_native_eager(
                query, key, cos, sin
            )
            q_out_sgl, k_out_sgl = torch.ops.sgl_kernel.apply_rotary_pos_emb_cpu(
                query, key, cos, sin
            )
            torch.testing.assert_close(q_out_ref, q_out_eager)
            torch.testing.assert_close(k_out_ref, k_out_eager)
            torch.testing.assert_close(q_out_ref, q_out_sgl, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(k_out_ref, k_out_sgl, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()
