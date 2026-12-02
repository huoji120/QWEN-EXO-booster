"""Opt-in exact comparisons against materialized einsum + accepted add_rows_."""
import os

import pytest
import torch

from qwen_exo_booster.native_qsa_row_reduce import (
    add_outer_rows_, add_outer_rows_pair_, add_rows_, build_row_plan,
)


_cuda_window = pytest.mark.skipif(
    os.environ.get("QWEN_EXO_BOUNDED_QSA_CUDA_TEST") != "1",
    reason="CUDA oracle requires an explicitly authorized GPU window",
)


def _materialized_add(destination, scalars, vectors, plan):
    product = torch.einsum("bcs,bcd->bcsd", scalars, vectors)
    return add_rows_(destination, product.flatten(1, 2).contiguous(), plan)


def _assert_bits_equal(actual, expected):
    assert torch.equal(actual.contiguous().view(torch.int32),
                       expected.contiguous().view(torch.int32))


@_cuda_window
@pytest.mark.parametrize("queries,dim", [(1, 1), (7, 127), (7, 128), (7, 129), (128, 256)])
@pytest.mark.parametrize("layout", ["head_slice", "transpose", "broadcast"])
def test_outer_rows_exact_materialized_oracle(queries, dim, layout):
    assert torch.cuda.is_available()
    generator = torch.Generator(device="cuda").manual_seed(7141)
    batch, selected, length = 2, 4, 9
    # Repeated destination rows across queries, at most one occurrence/query.
    # The batches intentionally have different destinations and invalid bins.
    indices = ((torch.arange(selected, device="cuda")[None, None, :]
                + torch.arange(batch, device="cuda")[:, None, None] * 2)
               .expand(batch, queries, selected).clone())
    valid = torch.ones_like(indices, dtype=torch.bool)
    valid[0, ::2, -1] = False
    valid[1, :, 1] = False
    indices[~valid] = length + 71
    plan = build_row_plan(indices, valid, length)
    scalars = torch.randn(batch, queries, selected, device="cuda", generator=generator)
    scalars[~valid] = float("nan")  # Invalid products must never reach a destination.
    vectors = torch.randn(batch, queries, dim, device="cuda", generator=generator)
    if layout == "head_slice":
        scalar_storage = torch.empty(batch, 3, queries + 2, selected * 2, device="cuda")
        vector_storage = torch.empty(batch, 3, queries + 2, dim * 2, device="cuda")
        scalar_view = scalar_storage[:, 1, 1:queries + 1, 1::2]
        vector_view = vector_storage[:, 1, 1:queries + 1, 1::2]
        scalar_view.copy_(scalars)
        vector_view.copy_(vectors)
        scalars, vectors = scalar_view, vector_view
    elif layout == "transpose":
        scalars = scalars.permute(2, 0, 1).contiguous().permute(1, 2, 0)
        vectors = vectors.permute(2, 0, 1).contiguous().permute(1, 2, 0)
    else:
        # Read-only zero strides are valid; destination zero strides are not.
        vectors = vectors[:1, :1, :1].expand(batch, queries, dim)
    initial = torch.randn(batch, 3, length + 2, dim * 2, device="cuda", generator=generator)
    expected_storage, actual_storage = initial.clone(), initial.clone()
    expected = expected_storage[:, 1, 1:length + 1, 1::2]
    actual = actual_storage[:, 1, 1:length + 1, 1::2]
    for _ in range(3):
        _materialized_add(expected, scalars, vectors, plan)
        returned = add_outer_rows_(actual, scalars, vectors, plan)
        assert returned is actual
        # Compare backing storage too: empty rows, other heads and padding stay intact.
        _assert_bits_equal(actual_storage, expected_storage)


@_cuda_window
@pytest.mark.parametrize("case", ["separate_product", "ordered_sum", "invalid_only"])
def test_outer_rows_rounding_and_empty_bins(case):
    assert torch.cuda.is_available()
    indices = torch.zeros(2, 3, 1, device="cuda", dtype=torch.int64)
    valid = torch.ones_like(indices, dtype=torch.bool)
    scalars = torch.ones(2, 3, 1, device="cuda")
    vectors = torch.zeros(2, 3, 1, device="cuda")
    initial = torch.zeros(2, 2, 1, device="cuda")
    if case == "separate_product":
        # fma(1+2^-23, 1-2^-23, -1) != rounded_product + (-1).
        scalars[:, 1] = 1 + 2 ** -23
        vectors[:, 0] = -1
        vectors[:, 1] = 1 - 2 ** -23
    elif case == "ordered_sum":
        vectors[:, 0] = 2 ** 24
        vectors[:, 1] = 1
        vectors[:, 2] = -(2 ** 24)
        initial[:, 0] = 1  # Adding old inside the loop changes the result too.
    else:
        valid.zero_()
        indices.fill_(-17)
        scalars.fill_(float("nan"))
        initial.fill_(-0.)
    plan = build_row_plan(indices, valid, 2)
    expected, actual = initial.clone(), initial.clone()
    _materialized_add(expected, scalars, vectors, plan)
    add_outer_rows_(actual, scalars, vectors, plan)
    _assert_bits_equal(actual, expected)
    _assert_bits_equal(expected, initial)


@_cuda_window
def test_outer_rows_rejects_unsafe_buffers():
    assert torch.cuda.is_available()
    indices = torch.zeros(2, 3, 1, device="cuda", dtype=torch.int64)
    plan = build_row_plan(indices, torch.ones_like(indices, dtype=torch.bool), 3)
    destination = torch.zeros(2, 3, 4, device="cuda")
    scalars = torch.ones(2, 3, 1, device="cuda")
    vectors = torch.ones_like(destination)
    for bad_destination, bad_scalars, bad_vectors in (
        (destination, scalars, destination),
        (destination, destination[:, :, :1], vectors),
        (destination[:1].expand_as(destination), scalars, vectors),
        (destination[:, :1].expand_as(destination), scalars, vectors),
        (destination, scalars.double(), vectors),
        (destination, scalars[:, :2], vectors),
        (destination, scalars, vectors.detach().requires_grad_()),
    ):
        with pytest.raises(ValueError):
            add_outer_rows_(bad_destination, bad_scalars, bad_vectors, plan)


@_cuda_window
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qsa_backward_fused_matches_materialized_reducer(monkeypatch, dtype):
    from qwen_exo_booster import native_qsa_row_reduce as reducer
    from qwen_exo_booster.native_long_context_qsa import _ChunkedSDPAAttention

    assert torch.cuda.is_available()
    if dtype == torch.bfloat16:
        assert torch.cuda.is_bf16_supported()
    generator = torch.Generator(device="cuda").manual_seed(1181)
    q, k, v = [torch.randn(2, heads, 17, 8, device="cuda", dtype=dtype,
                           generator=generator, requires_grad=True) for heads in (4, 2, 2)]
    index_q = torch.randn(2, 17, 3, 4, device="cuda", generator=generator)
    block_keys = torch.randn(2, 4, 4, device="cuda", generator=generator)
    weight = torch.randn(q.shape, device="cuda", dtype=dtype, generator=generator)

    def run():
        result = _ChunkedSDPAAttention.apply(
            q, k, v, index_q, block_keys, 4, 2, 5, 8 ** -.5,
            {"deterministic_row_reduce": True})
        return torch.autograd.grad((result * weight).sum(), (q, k, v))

    with monkeypatch.context() as baseline:
        baseline.setattr(reducer, "add_outer_rows_", _materialized_add)
        expected = run()
    original_einsum = torch.einsum

    def forbid_outer_product(equation, *operands, **kwargs):
        assert equation != "bcs,bcd->bcsd", "fused path materialized the outer product"
        return original_einsum(equation, *operands, **kwargs)

    with monkeypatch.context() as fused:
        fused.setattr(torch, "einsum", forbid_outer_product)
        actual = run()
    for got, want in zip(actual, expected):
        # Native BF16 conversion/head reduction is also inside this comparison.
        assert torch.equal(got, want)


@pytest.fixture
def deterministic_pair():
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


@_cuda_window
@pytest.mark.parametrize("queries,dim", [(1, 1), (7, 127), (7, 128), (7, 129), (128, 256)])
@pytest.mark.parametrize("pattern", ["cold", "hot", "duplicates", "invalid"])
@pytest.mark.parametrize("layout", ["head_slice", "transpose", "broadcast"])
def test_outer_rows_pair_exact_two_calls(deterministic_pair, queries, dim, pattern, layout):
    assert torch.cuda.is_available()
    generator = torch.Generator(device="cuda").manual_seed(9165)
    batch, selected, length = 2, 4, max(19, queries * 4 + 1)
    slots = torch.arange(selected, device="cuda")[None, None, :]
    positions = torch.arange(queries, device="cuda")[None, :, None]
    if pattern == "hot":
        ids = slots.expand(batch, queries, selected).clone()
    elif pattern == "duplicates":
        ids = ((slots + positions % 3) % length).expand(batch, -1, -1).clone()
    else:
        ids = (slots + positions * selected).expand(batch, -1, -1).clone()
    ids[1] = (ids[1] + 3) % length
    valid = torch.ones_like(ids, dtype=torch.bool)
    if pattern == "invalid":
        valid[0].zero_()
        valid[1, ::2, -2:] = False
        ids[~valid] = -17
    plan = build_row_plan(ids, valid, length)
    operands = []
    for output in range(2):
        scalars = torch.randn(batch, queries, selected, device="cuda", generator=generator)
        vectors = torch.randn(batch, queries, dim, device="cuda", generator=generator)
        scalars[~valid] = float("nan")
        if layout == "head_slice":
            ss = torch.empty(batch, 3, queries + 2, selected * (output + 2), device="cuda")
            vs = torch.empty(batch, 3, queries + 2, dim * (output + 2), device="cuda")
            scalar_view = ss[:, output, 1:queries + 1, ::(output + 2)]
            vector_view = vs[:, output, 1:queries + 1, ::(output + 2)]
            scalar_view.copy_(scalars)
            vector_view.copy_(vectors)
            scalars, vectors = scalar_view, vector_view
        elif layout == "transpose":
            scalars = scalars.permute(2, 0, 1).contiguous().permute(1, 2, 0)
            vectors = vectors.permute(2, 0, 1).contiguous().permute(1, 2, 0)
        else:
            vectors = vectors[:1, :1, :1].expand(batch, queries, dim)
        operands.append((scalars, vectors))
    initial = [torch.randn(batch, 3, length + 2, dim * (i + 2), device="cuda",
                           generator=generator) for i in range(2)]
    actual_storage = [x.clone() for x in initial]
    single_storage = [x.clone() for x in initial]
    materialized_storage = [x.clone() for x in initial]

    def views(storages):
        return [x[:, i, 1:length + 1, ::(i + 2)] for i, x in enumerate(storages)]

    actual, single, materialized = map(views, (actual_storage, single_storage, materialized_storage))
    for _ in range(3):
        for i in range(2):
            add_outer_rows_(single[i], *operands[i], plan)
            _materialized_add(materialized[i], *operands[i], plan)
        returned = add_outer_rows_pair_(actual[0], *operands[0], actual[1], *operands[1], plan)
        assert returned[0] is actual[0] and returned[1] is actual[1]
        for i in range(2):
            _assert_bits_equal(actual_storage[i], single_storage[i])
            _assert_bits_equal(actual_storage[i], materialized_storage[i])


@_cuda_window
def test_outer_rows_pair_rounding_graph_and_readonly_alias(deterministic_pair):
    assert torch.cuda.is_available()
    ids = torch.zeros(2, 3, 1, device="cuda", dtype=torch.int64)
    plan = build_row_plan(ids, torch.ones_like(ids, dtype=torch.bool), 2)
    scalars = torch.ones(2, 3, 1, device="cuda")
    scalars[:, 1] = 1 + 2 ** -23
    vectors0 = torch.zeros(2, 3, 1, device="cuda")
    vectors0[:, 0] = -1
    vectors0[:, 1] = 1 - 2 ** -23
    vectors1 = torch.zeros_like(vectors0)
    vectors1[:, 0] = 2 ** 24
    vectors1[:, 1] = 1
    vectors1[:, 2] = -(2 ** 24)
    initial = [torch.full((2, 2, 1), -0., device="cuda") for _ in range(2)]
    initial[1][:, 0] = 1
    actual = [x.clone() for x in initial]
    expected = [x.clone() for x in initial]
    for i, vectors in enumerate((vectors0, vectors1)):
        add_outer_rows_(expected[i], scalars, vectors, plan)
    # Scalar storage is deliberately shared across the two read-only inputs.
    def pair():
        add_outer_rows_pair_(actual[0], scalars, vectors0, actual[1], scalars, vectors1, plan)
    pair()  # Compile before graph capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pair()
    for _ in range(3):
        for dest, start in zip(actual, initial):
            dest.copy_(start)
        graph.replay()
        for got, want in zip(actual, expected):
            _assert_bits_equal(got, want)
    assert actual[0][0, 0, 0].item() == 0
    assert actual[1][0, 0, 0].item() == 3  # Rounded middle product is >1 here.


@_cuda_window
def test_outer_rows_pair_rejects_cross_alias_and_unsafe_buffers(deterministic_pair):
    assert torch.cuda.is_available()
    ids = torch.zeros(2, 3, 1, device="cuda", dtype=torch.int64)
    plan = build_row_plan(ids, torch.ones_like(ids, dtype=torch.bool), 3)
    dest0, dest1 = [torch.zeros(2, 3, 4, device="cuda") for _ in range(2)]
    scalars0, scalars1 = [torch.ones(2, 3, 1, device="cuda") for _ in range(2)]
    vectors0, vectors1 = [torch.ones(2, 3, 4, device="cuda") for _ in range(2)]
    good = (dest0, scalars0, vectors0, dest1, scalars1, vectors1)
    for index, replacement in (
        (3, dest0), (1, dest1[:, :, :1]), (2, dest1), (4, dest0[:, :, :1]),
        (5, dest0), (3, dest1[:, :1].expand_as(dest1)),
        (3, dest1[:1].expand_as(dest1)), (4, scalars1.double()),
        (5, vectors1.detach().requires_grad_()), (4, scalars1[:, :2]),
    ):
        args = list(good)
        args[index] = replacement
        with pytest.raises(ValueError):
            add_outer_rows_pair_(*args, plan)
    with pytest.raises(ValueError):
        add_outer_rows_pair_(dest0, scalars0, vectors0,
                             dest1[:, :, :3], scalars1, vectors1[:, :, :3], plan)
