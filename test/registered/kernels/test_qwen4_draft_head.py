"""GPU acceptance for draft-owned BF16 vocabulary rows; never enables serving."""
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers import logits_processor as logits_module
from sglang.srt.layers.qwen4_draft_head import DraftVocabLogitsProcessor
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestQwen4DraftHeadCUDA(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA acceptance requires an idle GPU")
        cls.stream = torch.cuda.Stream()

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        args = SimpleNamespace(enable_dp_lm_head=False, enable_fp32_lm_head=False,
                               enable_mis=False, rl_on_policy_target=None)
        parallel = SimpleNamespace(tp_size=1, attn_tp_size=1, attn_dp_size=1)
        # Only process topology is supplied by the fixture; matmul, scatter,
        # Graph execution and the selected-head implementation are real.
        stack.enter_context(patch.object(logits_module, "get_server_args", return_value=args))
        stack.enter_context(patch.object(logits_module, "get_parallel", return_value=parallel))
        stack.enter_context(patch.object(logits_module.triton_symm_mem_ag, "MultimemAllGatherer"))
        stack.enter_context(patch.object(logits_module.triton_symm_mem_ag, "recommended_max_tokens", return_value=128))
        torch.manual_seed(271027)
        self.head = torch.nn.Linear(256, 4096, bias=False, device="cuda", dtype=torch.bfloat16)
        self.head.requires_grad_(False)
        self.ids = torch.cat((torch.arange(0, 4096, 3), torch.tensor([4095]))).unique().long()
        self.processor = DraftVocabLogitsProcessor(
            SimpleNamespace(vocab_size=4096, hidden_size=256), self.head, self.ids
        )

    def check_output(self, x, actual):
        full = torch.nn.functional.linear(x, self.head.weight)
        ids = self.ids.cuda()
        torch.testing.assert_close(actual[:, ids], full[:, ids], rtol=0.02, atol=0.02)
        outside = torch.ones(4096, device="cuda", dtype=torch.bool)
        outside[ids] = False
        self.assertTrue(torch.isneginf(actual[:, outside]).all())
        self.assertTrue(torch.isfinite(full[:, outside]).all())
        self.assertFalse(torch.isnan(actual).any())
        probabilities = actual.float().softmax(-1)
        self.assertEqual(torch.count_nonzero(probabilities[:, outside]).item(), 0)

    @torch.no_grad()
    def test_full_target_support_and_private_selected_weights(self):
        original = self.head.weight.clone()
        for rows in (1, 2, 4, 8):
            x = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
            before = x.clone()
            actual = self.processor._compute_lm_head(x, self.head)
            self.check_output(x, actual)
            torch.testing.assert_close(x, before, rtol=0, atol=0)
        torch.testing.assert_close(self.head.weight, original, rtol=0, atol=0)
        self.assertNotEqual(self.processor.selected_weight.data_ptr(), self.head.weight.data_ptr())

    @torch.no_grad()
    def test_graph_replay_updates_full_width_output_without_stale_rows(self):
        for rows in (1, 4, 8):
            x = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
            operation = lambda: self.processor._compute_lm_head(x, self.head)
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(3): operation()
            torch.cuda.current_stream().wait_stream(self.stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                output = operation()
            for scale in (1.0, 0.01, 5.0):
                x.normal_().mul_(scale)
                expected = operation().clone()
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                self.check_output(x, output)

    @torch.no_grad()
    def test_sm120_int8_source_keeps_target_and_private_bf16_rows(self):
        from sglang.srt.layers.quantization.sm120_dense import quantize_sm120_int8, dequantize_sm120_int8
        weight, scales = quantize_sm120_int8(self.head.weight)
        self.head.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.head.register_buffer("sm120_weight_scale", scales)
        self.head.sm120_group_size = 128
        original_weight, original_scales = weight.clone(), scales.clone()
        processor = DraftVocabLogitsProcessor(SimpleNamespace(vocab_size=4096, hidden_size=256), self.head, self.ids)
        ids = self.ids.cuda()
        expected_rows = dequantize_sm120_int8(weight, scales).index_select(0, ids)
        torch.testing.assert_close(processor.selected_weight, expected_rows, rtol=0, atol=0)
        x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
        operation = lambda: processor._compute_lm_head(x, self.head)
        for _ in range(3): operation()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): output = operation()
        x.neg_()
        expected = operation().clone()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(self.head.weight, original_weight, rtol=0, atol=0)
        torch.testing.assert_close(scales, original_scales, rtol=0, atol=0)
        self.head.sm120_weight_scale = scales.clone()
        with self.assertRaises(RuntimeError): operation()

    @torch.no_grad()
    def test_sm121_int8_rows_preserve_snapshot_graph_and_source_guard(self):
        if torch.cuda.get_device_capability() != (12, 1):
            self.skipTest("SM121 INT8 draft rows")
        from sglang.srt.layers.quantization.sm120_dense import quantize_sm120_int8
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", previous_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False

        head = torch.nn.Linear(2560, 4096, bias=False, device="cuda", dtype=torch.bfloat16)
        q, scales = quantize_sm120_int8(head.weight)
        head.weight = torch.nn.Parameter(q, requires_grad=False)
        head.register_buffer("sm120_weight_scale", scales)
        head.sm120_group_size = 128
        processor = DraftVocabLogitsProcessor(
            SimpleNamespace(vocab_size=4096, hidden_size=2560), head, self.ids, int8_rows=True
        )
        ids = self.ids.cuda()
        torch.testing.assert_close(processor.selected_weight, q.index_select(0, ids), rtol=0, atol=0)
        torch.testing.assert_close(processor.sm120_weight_scale, scales.index_select(0, ids), rtol=0, atol=0)
        self.assertNotEqual(processor.selected_weight.data_ptr(), q.data_ptr())
        self.assertNotEqual(processor.sm120_weight_scale.data_ptr(), scales.data_ptr())
        dense = (q.float() * scales.float().repeat_interleave(128, dim=1)).bfloat16()
        outside = torch.ones(4096, dtype=torch.bool, device="cuda")
        outside[ids] = False
        x = torch.randn(4, 2560, device="cuda", dtype=torch.bfloat16)
        for _ in range(3):
            processor._compute_lm_head(x, head)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = processor._compute_lm_head(x, head)
        for scale in (0.25, 1.0, 4.0):
            x.normal_().mul_(scale)
            eager = processor._compute_lm_head(x, head).clone()
            graph.replay()
            torch.testing.assert_close(output, eager, rtol=0, atol=0)
            expected = torch.nn.functional.linear(x.float(), dense.float()).bfloat16()
            torch.testing.assert_close(output[:, ids], expected[:, ids], rtol=0.016, atol=0.016)
            self.assertTrue(torch.isneginf(output[:, outside]).all())
        head.sm120_weight_scale = scales.clone()
        with self.assertRaisesRegex(RuntimeError, "source scales changed"):
            processor._compute_lm_head(x, head)

    def test_target_only_rejection_can_emit_outside_draft_map(self):
        from sglang.kernels.ops.speculative.chain_target_only import chain_speculative_sampling_target_only
        # Draft proposes ID0. Target has all probability on ID4094, which is
        # absent from this draft's every-third-row map. Forced rejection must
        # still emit the full target's ID, not a compressed row index.
        self.assertNotIn(4094, self.ids.tolist())
        probs = torch.zeros((1, 2, 4096), device="cuda", dtype=torch.float32)
        probs[..., 4094] = 1
        predicts = torch.full((2,), -1, device="cuda", dtype=torch.int32)
        accepted = torch.full((1, 2), -1, device="cuda", dtype=torch.int32)
        count = torch.empty((1,), device="cuda", dtype=torch.int32)
        candidates = torch.zeros((1, 2), device="cuda", dtype=torch.int64)
        indices = torch.tensor([[0, 1]], device="cuda", dtype=torch.int64)
        links = torch.tensor([[1, -1]], device="cuda", dtype=torch.int64)
        coins = torch.ones((1, 2), device="cuda", dtype=torch.float32)
        final_coin = torch.tensor([0.5], device="cuda", dtype=torch.float32)
        chain_speculative_sampling_target_only(
            predicts, accepted, count, candidates, indices, links, coins,
            final_coin, probs, 1.0, 1.0,
        )
        self.assertEqual(count.item(), 0)
        self.assertEqual(predicts[0].item(), 4094)

    def test_classic_rejection_keeps_target_mass_outside_draft_map(self):
        from sglang.kernels.ops.speculative.reject_sampling import chain_speculative_sampling_triton

        # The active service uses p/q rejection, not the target-only verifier.
        # A full-coordinate q with zero mass outside its shortlist must still
        # allow the residual distribution to emit an unlisted target token.
        self.assertNotIn(4094, self.ids.tolist())
        target = torch.zeros((1, 2, 4096), device="cuda", dtype=torch.float32)
        target[..., 4094] = 1
        draft = torch.zeros_like(target)
        draft[..., 0] = 1
        predicts = torch.full((2,), -1, device="cuda", dtype=torch.int32)
        accepted = torch.full((1, 2), -1, device="cuda", dtype=torch.int32)
        count = torch.empty((1,), device="cuda", dtype=torch.int32)
        candidates = torch.zeros((1, 2), device="cuda", dtype=torch.int64)
        indices = torch.tensor([[0, 1]], device="cuda", dtype=torch.int64)
        links = torch.tensor([[1, -1]], device="cuda", dtype=torch.int64)
        chain_speculative_sampling_triton(
            predicts=predicts, accept_index=accepted, accept_token_num=count,
            candidates=candidates, retrive_index=indices,
            retrive_next_token=links, retrive_next_sibling=torch.full_like(links, -1),
            uniform_samples=torch.ones((1, 2), device="cuda", dtype=torch.float32),
            uniform_samples_for_final_sampling=torch.tensor([0.5], device="cuda"),
            target_probs=target, draft_probs=draft,
            threshold_single=1.0, threshold_acc=1.0, deterministic=True,
        )
        self.assertEqual(count.item(), 0)
        self.assertEqual(predicts[0].item(), 4094)


if __name__ == "__main__":
    unittest.main()
