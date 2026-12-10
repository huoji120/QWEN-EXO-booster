"""CPU regression for the production sampler's token-sync group and gates.

Load the actual constructor and sync method via AST to avoid GPU-only imports.
This exercises dispatch, not distributed backend initialization or GPU execution.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, PropertyMock, patch

import torch
from torch import nn


def load_sampler(namespace):
    source = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/srt/layers/sampler.py"
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    sampler = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Sampler"
    )
    sampler.body = [
        node
        for node in sampler.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"__init__", "_sync_token_ids_across_tp"}
    ]
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            sampler,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace["Sampler"]


class TestSamplerTokenSync(unittest.TestCase):
    def make_sampler(self, tp_size, attn_size, dp_attention, force_sync):
        tp_group = Mock(device_group=object())
        attn_group = Mock(device_group=object())
        tp_world_size = PropertyMock(return_value=tp_size)
        attn_world_size = PropertyMock(return_value=attn_size)
        type(tp_group).world_size = tp_world_size
        type(attn_group).world_size = attn_world_size
        namespace = {
            "torch": torch,
            "nn": nn,
            "dist": torch.distributed,
            "get_tp_group": Mock(return_value=tp_group),
            "is_dp_attention_enabled": Mock(return_value=dp_attention),
            "get_parallel": Mock(
                return_value=SimpleNamespace(attn_tp_group=attn_group)
            ),
            "get_server_args": Mock(
                return_value=SimpleNamespace(
                    rl_on_policy_target=None,
                    enable_deterministic_inference=False,
                    sampling_backend="pytorch",
                )
            ),
            "OutputLogprobProcessor": Mock(),
            "SYNC_TOKEN_IDS_ACROSS_TP": force_sync,
        }
        sampler = load_sampler(namespace)()
        namespace["get_tp_group"].assert_called_once_with()
        if dp_attention:
            namespace["get_parallel"].assert_called_once_with()
            tp_world_size.assert_not_called()
            attn_world_size.assert_called_once_with()
            selected_group, size = attn_group, attn_size
        else:
            namespace["get_parallel"].assert_not_called()
            tp_world_size.assert_called_once_with()
            attn_world_size.assert_not_called()
            selected_group, size = tp_group, tp_size
        self.assertIs(sampler.tp_sync_group, selected_group.device_group)
        self.assertEqual(sampler.tp_sync_group_size, size)
        return sampler, selected_group, tp_world_size, attn_world_size

    def test_selected_group_size_and_sync_gates(self):
        # Global TP and attention TP can differ; only the selected group matters.
        topologies = [
            (1, 1, False),
            (2, 1, False),
            (4, 1, False),
            (4, 1, True),
            (4, 2, True),
            (8, 4, True),
        ]
        for tp_size, attn_size, dp_attention in topologies:
            for force_sync in (False, True):
                for grammars in (None, [], [None], [object()]):
                    with self.subTest(
                        tp_size=tp_size,
                        attn_size=attn_size,
                        dp_attention=dp_attention,
                        force_sync=force_sync,
                        grammars=grammars,
                    ), patch.object(
                        torch.distributed, "all_reduce"
                    ) as all_reduce, patch.object(
                        torch.distributed,
                        "get_world_size",
                        side_effect=AssertionError("Use cached coordinator size"),
                    ):
                        sampler, group, tp_size_getter, attn_size_getter = (
                            self.make_sampler(
                                tp_size, attn_size, dp_attention, force_sync
                            )
                        )
                        tokens = torch.tensor([7, 3, 11], dtype=torch.int64)
                        before = tokens.clone()
                        result = sampler._sync_token_ids_across_tp(
                            tokens, SimpleNamespace(grammars=grammars)
                        )
                        selected_size = attn_size if dp_attention else tp_size
                        if selected_size > 1 and (force_sync or grammars):
                            all_reduce.assert_called_once()
                            args, kwargs = all_reduce.call_args
                            self.assertEqual(len(args), 1)
                            self.assertIs(args[0], tokens)
                            self.assertEqual(set(kwargs), {"op", "group"})
                            self.assertIs(kwargs["op"], torch.distributed.ReduceOp.MIN)
                            self.assertIs(kwargs["group"], group.device_group)
                        else:
                            all_reduce.assert_not_called()
                        self.assertIsNone(result)
                        self.assertTrue(torch.equal(tokens, before))
                        self.assertEqual(
                            tp_size_getter.call_count, int(not dp_attention)
                        )
                        self.assertEqual(
                            attn_size_getter.call_count, int(dp_attention)
                        )

    def test_repeated_sync_uses_initial_cached_size(self):
        for size in (1, 2):
            for dp_attention in (False, True):
                with self.subTest(size=size, dp_attention=dp_attention), patch.object(
                    torch.distributed, "all_reduce"
                ) as all_reduce, patch.object(
                    torch.distributed,
                    "get_world_size",
                    side_effect=AssertionError("No per-token size query"),
                ):
                    sampler, group, tp_size_getter, attn_size_getter = (
                        self.make_sampler(size, size, dp_attention, True)
                    )
                    tp_size_getter.side_effect = AssertionError("Size already cached")
                    attn_size_getter.side_effect = AssertionError("Size already cached")
                    tokens = torch.tensor([9], dtype=torch.int32)
                    for _ in range(3):
                        sampler._sync_token_ids_across_tp(
                            tokens, SimpleNamespace(grammars=[object()])
                        )
                    self.assertEqual(all_reduce.call_count, 3 if size > 1 else 0)
                    for args, kwargs in all_reduce.call_args_list:
                        self.assertIs(args[0], tokens)
                        self.assertIs(kwargs["op"], torch.distributed.ReduceOp.MIN)
                        self.assertIs(kwargs["group"], group.device_group)


if __name__ == "__main__":
    unittest.main()
