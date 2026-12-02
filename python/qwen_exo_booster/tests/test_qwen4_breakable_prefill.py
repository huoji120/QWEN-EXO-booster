"""Candidate-only state regression: python this_file.py [--cuda].

CPU mode loads only the edited definitions, not a live serving package.
--cuda additionally exercises genuine segmented graph capture/replay. This is
not full-model logits/KV/GDN acceptance and does not establish a speedup.
"""
import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Optional, Tuple

import msgspec
import torch

CUDA = "--cuda" in sys.argv
if CUDA:
    sys.argv.remove("--cuda")
ROOT = Path(__file__).resolve().parents[2]


class Mode:
    def is_idle(self): return False
    def is_decode(self): return False
    def is_target_verify(self): return False


Mode.EXTEND = Mode()
Mode.MIXED = Mode()
EXTEND = Mode.EXTEND


def definitions(relative, names, namespace):
    tree = ast.parse((ROOT / relative).read_text())
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in selected} != set(names):
        raise AssertionError("missing candidate definition")
    exec(compile(ast.Module(body=selected, type_ignores=[]), relative, "exec"), namespace)


class Pool:
    def __init__(self, device):
        self.state = torch.zeros((8, 2), dtype=torch.long, device=device)
        self.ple_window_cache = None
    def get_mamba_indices(self, indices): return indices
    def get_ngram_context(self, indices): return self.state.index_select(0, indices)
    def set_ngram_context(self, indices, context): self.state.index_copy_(0, indices, context)


def batch(ids, slot, prefix=0):
    n = len(ids)
    return NS(input_ids=ids, forward_mode=EXTEND, _original_forward_mode=None,
              batch_size=1, num_token_non_padded_cpu=n, extend_seq_lens_cpu=[n],
              extend_seq_lens=torch.tensor([n], device=ids.device),
              extend_prefix_lens_cpu=[prefix], req_pool_indices=torch.tensor([slot], device=ids.device),
              tbo_parent_token_range=None, spec_algorithm=None, spec_info=None,
              mm_inputs=[None],
              out_cache_loc=None, mamba_track_indices=None, mamba_track_mask=None)


def namespace(pool, live, decorator):
    ns = dict(torch=torch, msgspec=msgspec, Optional=Optional, Tuple=Tuple,
              ForwardMode=Mode, ForwardBatch=NS,
              envs=NS(SGLANG_ENABLE_QWEN4_PLE_FUSION=NS(get=lambda: False)),
              get_req_to_token_pool=lambda: pool,
              get_tc_piecewise_forward_context=lambda: live,
              eager_on_graph=decorator)
    definitions("sglang/srt/models/qwen4_exp.py", {
        "_get_ple_forward_mode", "_get_processed_token_count", "_PLEBatch",
        "_BreakablePLEBatch", "_prepare_ple_batch", "_commit_ple_batch", "_ple_track_targets",
        "_breakable_prepare_ple_batch", "_breakable_commit_ple_batch", "_breakable_qsa_indexer",
        "_breakable_ple_prefetch", "_breakable_ple_forward",
    }, ns)
    return ns


class TestCandidateState(unittest.TestCase):
    def test_eagle_target_preserves_tracking_through_load_batch(self):
        import dataclasses
        import enum
        import typing
        class Batch(NS):
            def __getattr__(self, name): return None
        class Breakable: pass
        ns = dict(vars(typing), torch=torch, dataclass=dataclasses.dataclass,
                  field=dataclasses.field, Enum=enum.Enum, __name__=__name__,
                  _has_foreach_copy=hasattr(torch, "_foreach_copy_"), ForwardBatch=Batch)
        definitions("sglang/srt/model_executor/cuda_graph_buffer_registry.py", {
            "_grouped_foreach_copy_", "PaddingPolicy", "FillContext", "GraphSlot",
            "CudaGraphBufferRegistry", "build_prefill_registry",
        }, ns)
        source = ast.parse((ROOT / "sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py").read_text())
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "PrefillCudaGraphRunner")
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in {
            "_is_mamba_track_enabled", "load_batch",
        }]
        ns.update(ForwardMode=NS(EXTEND=EXTEND, MIXED=object()), BreakableCudaGraphBackend=Breakable)
        exec(compile(ast.Module(body=methods, type_ignores=[]), "prefill_cuda_graph_runner.py", "exec"), ns)
        runner = NS(_qwen4_breakable=True,
                    model_runner=NS(server_args=NS(enable_mamba_extra_buffer=lambda: True,
                                                   disable_radix_cache=False),
                                    spec_algorithm=NS(is_none=lambda: False)))
        self.assertTrue(ns["_is_mamba_track_enabled"](runner))
        runner._qwen4_breakable = False
        self.assertFalse(ns["_is_mamba_track_enabled"](runner))
        runner._qwen4_breakable = True
        registry = ns["build_prefill_registry"](device=torch.device("cpu"), max_bs=2,
            max_num_token=4, cache_loc_dtype=torch.int64,
            enable_mamba_track=ns["_is_mamba_track_enabled"](runner), share_pool=False)
        for field in ("mamba_track_indices", "mamba_track_mask", "mamba_track_seqlens"):
            self.assertTrue(registry.has_slot(field))
        runner.buffer_registry = registry
        runner.capture_num_tokens = [4]
        runner._pad_to_bucket = lambda n, buckets: n
        runner._next_token_logits_buffer = lambda rows: None
        runner._prefill_logits_buffer_rows = lambda batch: 1
        runner.backend = Breakable()
        runner._is_full_backend = False
        runner.has_mha_companion_layers = False
        runner._prefill_static_buffers = None
        runner.static_draft_hidden_states = None
        runner.capture_return_pooled_hidden_states = False
        runner._prepare_forward_metadata_for_replay = lambda *args: None
        live = Batch(**vars(batch(torch.tensor([1, 2, 3, 4]), 1, prefix=4)))
        live.seq_lens = live.orig_seq_lens = torch.tensor([8])
        live.seq_lens_cpu = torch.tensor([8])
        live.extend_prefix_lens = torch.tensor([4])
        live.extend_start_loc = torch.tensor([0])
        live.positions = torch.arange(4, 8)
        live.out_cache_loc = torch.arange(64, 68)
        live.global_forward_mode = EXTEND
        live.mamba_track_indices = torch.tensor([5])
        live.mamba_track_mask = torch.tensor([True])
        live.mamba_track_seqlens = torch.tensor([8], dtype=torch.int32)
        bound = ns["load_batch"](runner, live)
        for field in ("mamba_track_indices", "mamba_track_mask", "mamba_track_seqlens"):
            self.assertTrue(torch.equal(getattr(bound, field), getattr(live, field)))
            self.assertNotEqual(getattr(bound, field).data_ptr(), getattr(live, field).data_ptr())
        live.mamba_track_indices.fill_(6)
        live.mamba_track_mask.fill_(False)
        live.mamba_track_seqlens.fill_(9)
        rebound = ns["load_batch"](runner, live)
        self.assertEqual(rebound.mamba_track_indices.tolist(), [6])
        self.assertEqual(rebound.mamba_track_mask.tolist(), [False])
        self.assertEqual(rebound.mamba_track_seqlens.tolist(), [9])
        live.mamba_track_indices = live.mamba_track_mask = live.mamba_track_seqlens = None
        absent = ns["load_batch"](runner, live)
        self.assertIsNone(absent.mamba_track_indices)
        self.assertIsNone(absent.mamba_track_mask)
        self.assertIsNone(absent.mamba_track_seqlens)

    def test_startup_1024_positions_match_dense_causal_cardinality(self):
        ns = {"torch": torch}
        definitions("sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py",
                    {"_initialize_qwen4_prefill_capture_positions"}, ns)
        definitions("sglang/srt/layers/attention/qsa/kernel.py",
                    {"torch_expand_qsa_block_indices"}, ns)
        definitions("sglang/srt/layers/attention/qsa/dense_prefill.py",
                    {"causal_prefix_token_count", "exhaustive_prefill_eligible"}, ns)
        positions = torch.zeros(1024, dtype=torch.long)
        mrope = torch.zeros((3, 1024), dtype=torch.long)
        lengths = torch.full((1024,), 1024, dtype=torch.long)
        columns = torch.arange(512).unsqueeze(0).expand(1024, -1)
        def selection_count():
            complete = (positions + 1).div(4, rounding_mode="floor")
            blocks = torch.where(columns < complete.unsqueeze(1), columns, -1)
            selection = ns["torch_expand_qsa_block_indices"](
                blocks, positions, lengths, compress_ratio=4, token_topk=2048)
            return int((selection >= 0).sum())
        expected = ns["causal_prefix_token_count"](((1024, 1024),))
        self.assertEqual(expected, 524800)
        self.assertEqual(selection_count(), 1024)
        self.assertTrue(ns["exhaustive_prefill_eligible"](((1024, 1024),), 1024, 2048))
        ns["_initialize_qwen4_prefill_capture_positions"](positions, mrope)
        self.assertTrue(torch.equal(positions, torch.arange(1024)))
        self.assertTrue(torch.equal(mrope, positions.expand(3, -1)))
        self.assertEqual(selection_count(), expected)

    def test_prefill_guard_waits_for_resolved_arguments(self):
        source = ast.parse((ROOT / "sglang/srt/server_args.py").read_text())
        cls = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "ServerArgs")
        methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in {
            "_handle_offload_compatibility", "_validate_qwen4_experimental_prefill",
        }]
        class Config:
            def __init__(self, backend):
                self.prefill = NS(backend=backend)
                self.decode = NS(backend="full")
        ns = dict(CudaGraphConfig=Config, Backend=NS(BREAKABLE="breakable", DISABLED="disabled", FULL="full"),
                  envs=NS(SGLANG_QWEN4_PLE_NVME_PATH=NS(get=lambda: "")))
        exec(compile(ast.Module(body=methods, type_ignores=[]), "server_args.py", "exec"), ns)
        args = NS(qwen4_experimental_breakable_prefill=True, device=None,
                  tp_size=1, pp_size=1, dp_size=1, ep_size=1, moe_dp_size=1,
                  cuda_graph_config=None, debug_cuda_graph=False,
                  ple_offload_embedding=False, qwen4_ple_disk_path="",
                  qwen_exo_moe_cpu_offload=False)
        # The real early offload call must accept not-yet-resolved defaults.
        ns["_handle_offload_compatibility"](args)
        args.device = "cuda"
        args.cuda_graph_config = Config("breakable")
        validate = ns["_validate_qwen4_experimental_prefill"]
        validate(args)
        for key, value in (("device", "cpu"), ("tp_size", 2), ("pp_size", 2),
                           ("dp_size", 2), ("ep_size", 2), ("moe_dp_size", 2),
                           ("cuda_graph_config", Config("full")), ("debug_cuda_graph", True)):
            invalid = NS(**vars(args)); setattr(invalid, key, value)
            with self.assertRaises(ValueError, msg=key):
                validate(invalid)

    def test_exact_bucket_fallbacks(self):
        ns = {"ForwardMode": NS(EXTEND=EXTEND)}
        definitions("sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py", {"_qwen4_breakable_batch_supported"}, ns)
        eligible = ns["_qwen4_breakable_batch_supported"]
        b = batch(torch.tensor([1, 2]), 1, prefix=128)
        self.assertTrue(eligible(b, [2, 4]))
        self.assertFalse(eligible(b, [4]))
        for observe in (None, [], [False]):
            b.qwen_exo_observe = observe
            self.assertTrue(eligible(b, [2, 4]))
        for name, value in (("batch_size", 2), ("spec_info", object()),
                            ("qwen_exo_observe", [True]),
                            ("qwen_exo_latent_transplants", [{"mode": "active"}]),
                            ("qwen_exo_attention_diagnostics", [{}]),
                            ("qwen_exo_engram_extend", object()), ("mm_inputs", [object()])):
            c = NS(**vars(b)); setattr(c, name, value)
            if name == "qwen_exo_attention_diagnostics":
                value[0]["mode"] = "capture"
            self.assertFalse(eligible(c, [2]), name)

    def test_live_history_chunk_prefix_slot_reuse(self):
        pool = Pool("cpu"); live = NS(forward_batch=None)
        ns = namespace(pool, live, lambda enabled: lambda fn: fn)
        holder = ns["_BreakablePLEBatch"]()
        prepare, commit = ns["_breakable_prepare_ple_batch"], ns["_breakable_commit_ple_batch"]
        for slot, ids, prefix, previous in ((1, [3, 4], 0, [0, 0]), (1, [5, 6], 2, [3, 4]),
                                           (2, [8, 9], 32, [20, 21]), (1, [1, 2], 0, [0, 0])):
            pool.state[slot] = torch.tensor(previous)
            live.forward_batch = batch(torch.tensor(ids), slot, prefix)
            prepare(live.forward_batch.input_ids, ngram_size=3, ngram_eos_token_id=0, holder=holder)
            self.assertEqual(holder.batch.ngram_context.tolist(), [previous + ids])
            self.assertEqual(pool.state[slot].tolist(), previous)
            commit(holder)
            self.assertEqual(pool.state[slot].tolist(), ids)
        self.assertEqual(pool.state[2].tolist(), [8, 9])

    def test_topk_bridge_uses_live_batch(self):
        pool = Pool("cpu"); live = NS(forward_batch=NS(value=7))
        ns = namespace(pool, live, lambda enabled: lambda fn: fn)
        layer = NS(_qsa_prefill_topk_bridges=[],
                   _compute_qsa_topk_indices_eager=lambda hs, pos, fb: torch.full((2, 3), fb.value, dtype=torch.int32))
        hs = torch.zeros((2, 4)); pos = torch.arange(2)
        ns["_breakable_qsa_indexer"](layer, hs, pos, None)
        bridge = layer._qsa_prefill_topk_bridges[0]; address = bridge.data_ptr()
        live.forward_batch = NS(value=11)
        ns["_breakable_qsa_indexer"](layer, hs, pos, bridge)
        self.assertEqual(bridge.data_ptr(), address)
        self.assertTrue(torch.equal(bridge, torch.full_like(bridge, 11)))

    def test_topk_bridge_retains_capture_storage_across_buckets(self):
        pool = Pool("cpu"); live = NS(forward_batch=NS(value=7))
        ns = namespace(pool, live, lambda enabled: lambda fn: fn)
        layer = NS(_qsa_prefill_topk_bridges=[],
                   _compute_qsa_topk_indices_eager=lambda hs, pos, fb: torch.full(
                       (len(hs), 3), fb.value, dtype=torch.int32))
        indexer = ns["_breakable_qsa_indexer"]
        indexer(layer, torch.zeros((1024, 4)), torch.arange(1024), None)
        captured = layer._qsa_prefill_topk_bridges[0]
        address = captured.data_ptr()
        # A later capture may create another bridge; the recorded eager break
        # must still write its own captured output, not the new list head.
        indexer(layer, torch.zeros((2, 4)), torch.arange(2), None)
        other = layer._qsa_prefill_topk_bridges[0]
        for value in (11, 29):
            live.forward_batch = NS(value=value)
            indexer(layer, torch.zeros((1024, 4)), torch.arange(1024), captured)
            self.assertEqual(captured.data_ptr(), address)
            self.assertTrue(torch.equal(captured, torch.full_like(captured, value)))
            self.assertTrue(torch.equal(other, torch.full_like(other, 7)))



    def test_replay_restores_bucket_hc_and_forward_after_tail_failure(self):
        from contextlib import nullcontext
        source = ast.parse((ROOT / "sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py").read_text())
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "PrefillCudaGraphRunner")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_execute_body_capture")
        ns = dict(ForwardBatch=NS, ShapeKey=lambda size: size,
                  logger=NS(info=lambda *args: None))
        exec(compile(ast.Module(body=[method], type_ignores=[]), "prefill_cuda_graph_runner.py", "exec"), ns)
        original = lambda *args, **kwargs: self.fail("eager body unexpectedly ran")
        layer = NS(forward=original, last_hc_hidden_states=None)
        outputs = {2: torch.zeros((2, 4)), 1024: torch.ones((1024, 4))}
        hc = {2: torch.full((2, 4), 2), 1024: torch.full((1024, 4), 1024)}
        seen = []
        def replay(key, fb, **kwargs):
            seen.append((key, fb))
            return outputs[key]
        def tail(ids, positions, fb, **kwargs):
            result = layer.forward(ids, positions, fb)
            self.assertIs(layer.last_hc_hidden_states, hc[len(ids)])
            if kwargs.get("fail"):
                raise RuntimeError("tail failure")
            return result
        runner = NS(_is_full_backend=False, _input_embeds_arg_idx=None,
                    _qwen4_breakable=True, _qwen4_replay_logged=False,
                    _qwen4_hc_outputs=hc, layer_model=layer,
                    buffer_registry=NS(has_slot=lambda name: False),
                    backend=NS(replay=replay), model_runner=NS(model=NS(forward=tail)),
                    _prefill_forward_context=lambda *args, **kwargs: nullcontext())
        for count, fail in ((1024, False), (2, False), (1024, True), (2, False)):
            runner._static_num_tokens = count
            fb = NS(input_ids=torch.arange(count), positions=torch.arange(count), batch_size=1)
            if fail:
                with self.assertRaisesRegex(RuntimeError, "tail failure"):
                    ns["_execute_body_capture"](runner, fb, fb, count, count, fail=True)
            else:
                result = ns["_execute_body_capture"](runner, fb, fb, count, count)
                self.assertIs(result, outputs[count])
            self.assertIs(layer.forward, original)
            self.assertEqual(seen[-1][0], count)
            self.assertIs(seen[-1][1], fb)

    def test_disk_guard_requires_optin_and_real_eager_stream(self):
        from contextlib import nullcontext
        state = NS(broad=True, breakable=True, enabled=True, active=set())
        fake_torch = NS(device=lambda d: NS(type="cuda"),
                        cuda=NS(device=lambda d: nullcontext(), current_stream=lambda d: "current"))
        ns = dict(torch=fake_torch, get_is_capture_mode=lambda: state.broad,
                  is_in_breakable_cuda_graph=lambda: state.breakable,
                  get_server_args=lambda: NS(qwen4_experimental_breakable_prefill=state.enabled),
                  _is_stream_capturing=lambda stream: stream in state.active)
        definitions("sglang/srt/models/qwen4_ple_nvme.py", {"_check_disk_gather_capture"}, ns)
        guard = ns["_check_disk_gather_capture"]
        guard("cuda", "copy")
        for active in ({"current"}, {"copy"}):
            state.active = active
            with self.assertRaises(ValueError): guard("cuda", "copy")
        state.active = set(); state.enabled = False
        with self.assertRaises(ValueError): guard("cuda")
        state.enabled = True; state.breakable = False
        with self.assertRaises(ValueError): guard("cuda")
        state.broad = False
        guard("cuda")

    @unittest.skipUnless(CUDA, "explicit --cuda required")
    def test_real_segmented_history_replay(self):
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
            BreakableCUDAGraph, BreakableCUDAGraphCapture, eager_on_graph,
        )
        if not torch.cuda.is_available():
            self.fail("--cuda requested without CUDA")
        pool = Pool("cuda"); live = NS(forward_batch=None)
        ns = namespace(pool, live, eager_on_graph)
        ids = torch.tensor([3, 4], device="cuda")
        output = torch.zeros(2, device="cuda", dtype=torch.long)
        live.forward_batch = batch(ids, 1)
        holder = ns["_BreakablePLEBatch"]()
        graph = BreakableCUDAGraph(); stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        with BreakableCUDAGraphCapture(graph, stream=stream):
            staged = ids + 0
            ns["_breakable_prepare_ple_batch"](staged, ngram_size=3, ngram_eos_token_id=0, holder=holder)
            output.copy_(staged * 2)
            ns["_breakable_commit_ple_batch"](holder)
            output.add_(1)
        for slot, tokens, prefix in ((1, [5, 6], 2), (2, [8, 9], 30), (1, [1, 2], 0)):
            pool.state[slot].zero_()
            ids.copy_(torch.tensor(tokens, device="cuda"))
            live.forward_batch = batch(ids, slot, prefix)
            graph.replay(); torch.cuda.synchronize()
            self.assertEqual(pool.state[slot].tolist(), tokens)
            self.assertEqual(output.tolist(), [x * 2 + 1 for x in tokens])


if __name__ == "__main__":
    unittest.main()
