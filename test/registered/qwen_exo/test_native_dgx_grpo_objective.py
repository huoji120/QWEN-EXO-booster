"""CPU dense-reference contracts for the native frozen-head GRPO objective."""
from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional as F

from qwen_exo_booster.native_dgx_grpo_objective import (
    chunked_grpo_loss,
    grpo_token_terms,
    selected_logprobs,
)


def _dense_scores(hidden, weight, labels):
    # Independent implementation: do not import the production head or helpers.
    if hidden.dtype == torch.bfloat16:
        logits = F.linear(hidden.float(), weight.float()).to(torch.bfloat16).float()
    else:
        logits = F.linear(hidden, weight)
    mask = labels[:, 1:] != -100
    selected = logits[:, :-1][mask]
    targets = labels[:, 1:][mask]
    return selected.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)


def _dense_terms(new, old, ref, advantage, epsilon, beta):
    ratio = torch.exp(new - old)
    surrogate = torch.minimum(ratio * advantage, torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantage)
    delta = ref - new
    kl = torch.exp(delta) - delta - 1
    return -surrogate + beta * kl, kl


def _fixture(dtype=torch.float64):
    rng = torch.Generator().manual_seed(274)
    hidden = (torch.randn(2, 6, 4, generator=rng, dtype=torch.float64) * .35).to(dtype)
    weight = (torch.randn(11, 4, generator=rng, dtype=torch.float64) * .45).to(dtype)
    labels = torch.tensor([[-100, -100, 3, 2, -100, 8], [-100, 1, 9, -100, 4, 2]])
    new = _dense_scores(hidden, weight, labels).detach()
    ratios = new.new_tensor([.6, .9, 1, 1.1, 1.6, .7, 1.4])
    old = new - ratios.log()
    ref = new + new.new_tensor([.2, -.3, .1, -.1, .4, -.2, .15])
    return hidden, weight, labels, old, ref


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("chunk_size", [1, 3, 128])
@pytest.mark.parametrize("advantage", [1.25, -1.25, "mixed"])
def test_chunked_loss_and_nonunit_backward_match_independent_dense(dtype, chunk_size, advantage):
    hidden, weight, labels, old, ref = _fixture(dtype)
    if advantage == "mixed":
        advantage = old.new_tensor([1.25, -.75, 0, 2, -2, -.4, .8])
    actual_hidden = hidden.clone().requires_grad_()
    expected_hidden = hidden.clone().requires_grad_()
    expected_new = _dense_scores(expected_hidden, weight, labels)
    expected = _dense_terms(expected_new, old, ref, advantage, .2, .13)[0].sum() / 91
    actual = chunked_grpo_loss(actual_hidden, weight, labels, old, ref, advantage,
                               normalizer=91, clip_epsilon=.2, beta=.13, chunk_size=chunk_size)
    expected.backward(expected.new_tensor(-2.75))
    actual.backward(actual.new_tensor(-2.75))
    tolerance = {torch.float64: 1e-12, torch.float32: 2e-7, torch.bfloat16: 2e-5}[dtype]
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(actual_hidden.grad, expected_hidden.grad, rtol=tolerance, atol=tolerance)
    mask = torch.zeros_like(labels, dtype=torch.bool)
    mask[:, :-1] = labels[:, 1:] != -100
    assert torch.count_nonzero(actual_hidden.grad[~mask]) == 0
    assert weight.grad is None
    assert not old.requires_grad and not ref.requires_grad
    assert actual.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)


@pytest.mark.parametrize("advantage", [1.4, -1.4, 0.0])
@pytest.mark.parametrize("epsilon", [.2, 0.0])
@pytest.mark.parametrize("beta", [.0, .17])
def test_token_terms_sign_clipping_kl_and_gradient(advantage, epsilon, beta):
    ratios = torch.tensor([.5, .8, 1., 1.2, 1.7], dtype=torch.float64)
    old = torch.full_like(ratios, -3.)
    new = (old + ratios.log()).requires_grad_()
    ref = new.detach() + torch.tensor([.2, -.5, 0, .3, -.4], dtype=new.dtype)
    expected_new = new.detach().clone().requires_grad_()
    actual, kl, indicator = grpo_token_terms(new, old, ref, advantage, clip_epsilon=epsilon, beta=beta)
    expected, expected_kl = _dense_terms(expected_new, old, ref, advantage, epsilon, beta)
    upstream = new.new_tensor([2., -.5, .75, -3., 1.])
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(kl, expected_kl, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(new.grad, expected_new.grad, rtol=1e-12, atol=1e-12)
    measured_ratio = (new.detach() - old).exp()
    assert torch.equal(indicator, (measured_ratio < 1 - epsilon) | (measured_ratio > 1 + epsilon))
    assert indicator.dtype == torch.bool


def test_clipping_removes_only_sign_appropriate_policy_gradient():
    old = torch.full((4,), -3., dtype=torch.float64)
    new = (old + torch.tensor([1.5, .5, 1.5, .5], dtype=old.dtype).log()).requires_grad_()
    advantage = old.new_tensor([1, 1, -1, -1])
    loss, _, _ = grpo_token_terms(new, old, new.detach(), advantage, beta=0)
    loss.sum().backward()
    torch.testing.assert_close(new.grad, old.new_tensor([0, -.5, 1.5, 0]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_selected_logprobs_match_dense_row_major_masked_scores(dtype):
    hidden, weight, labels, _, _ = _fixture(dtype)
    hidden.requires_grad_()
    expected = _dense_scores(hidden, weight, labels).detach()
    actual = selected_logprobs(hidden, weight, labels, chunk_size=2)
    torch.testing.assert_close(actual, expected)
    assert actual.shape == (7,)
    assert not actual.requires_grad
    assert actual.grad_fn is None


def test_chunked_backward_saves_no_sequence_vocabulary_tensor():
    hidden, weight, labels, old, ref = _fixture()
    hidden.requires_grad_()
    saved = []

    def pack(tensor):
        saved.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        loss = chunked_grpo_loss(hidden, weight, labels, old, ref, 1., normalizer=7, chunk_size=2)
    assert (7, 11) not in saved
    assert (2, 6, 11) not in saved
    assert (2, 11) not in saved
    loss.backward()
    assert hidden.grad is not None


def test_float64_gradient_matches_independent_directional_difference():
    hidden, weight, labels, old, ref = _fixture()
    hidden.requires_grad_()
    advantage = old.new_tensor([1., -1., .2, -.2, 0., .7, -.7])
    loss = chunked_grpo_loss(hidden, weight, labels, old, ref, advantage, normalizer=17, beta=.11, chunk_size=3)
    loss.backward()
    direction = torch.linspace(-.4, .6, hidden.numel(), dtype=hidden.dtype).reshape_as(hidden)
    epsilon = 1e-5
    plus = _dense_terms(_dense_scores(hidden.detach() + epsilon * direction, weight, labels), old, ref, advantage, .2, .11)[0].sum() / 17
    minus = _dense_terms(_dense_scores(hidden.detach() - epsilon * direction, weight, labels), old, ref, advantage, .2, .11)[0].sum() / 17
    torch.testing.assert_close((hidden.grad * direction).sum(), (plus - minus) / (2 * epsilon), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("field", ["hidden", "weight", "old", "ref", "advantage"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_inputs_fail_closed(field, bad):
    hidden, weight, labels, old, ref = _fixture()
    values = dict(hidden=hidden, weight=weight, old=old, ref=ref, advantage=torch.tensor(1.))
    values[field].reshape(-1)[0] = bad
    with pytest.raises(ValueError, match="finite"):
        chunked_grpo_loss(values["hidden"], values["weight"], labels, values["old"], values["ref"], values["advantage"], normalizer=7)


@pytest.mark.parametrize("new,old,ref", [(-1., -1000., -1.), (-1000., -1000., -1.)])
def test_overflowing_ratios_fail_instead_of_silent_clamping(new, old, ref):
    with pytest.raises(ValueError, match="ratio must be finite"):
        grpo_token_terms(torch.tensor([new]), torch.tensor([old]), torch.tensor([ref]), 1.)


@pytest.mark.parametrize("normalizer", [0, -1, True, 1.5, math.inf])
def test_invalid_normalizer_rejected(normalizer):
    hidden, weight, labels, old, ref = _fixture()
    with pytest.raises(ValueError, match="normalizer"):
        chunked_grpo_loss(hidden, weight, labels, old, ref, 1., normalizer=normalizer)


@pytest.mark.parametrize("chunk_size", [0, -1, True, 1.5])
def test_invalid_chunk_size_rejected(chunk_size):
    hidden, weight, labels, _, _ = _fixture()
    with pytest.raises(ValueError, match="chunk_size"):
        selected_logprobs(hidden, weight, labels, chunk_size=chunk_size)


@pytest.mark.parametrize("setting,value", [("clip_epsilon", -1), ("clip_epsilon", 1), ("clip_epsilon", math.nan), ("beta", -1), ("beta", math.inf), ("beta", True)])
def test_invalid_objective_settings_rejected(setting, value):
    values = torch.tensor([-2.])
    with pytest.raises(ValueError, match=setting):
        grpo_token_terms(values, values, values, 1., **{setting: value})


@pytest.mark.parametrize("field", ["weight", "old", "ref", "advantage"])
def test_policy_observations_and_head_cannot_train(field):
    hidden, weight, labels, old, ref = _fixture()
    values = dict(weight=weight, old=old, ref=ref, advantage=torch.tensor(1.))
    values[field].requires_grad_()
    with pytest.raises(ValueError, match="frozen|fixed"):
        chunked_grpo_loss(hidden, values["weight"], labels, values["old"], values["ref"], values["advantage"], normalizer=7)


@pytest.mark.parametrize("change", ["empty", "dtype", "shape", "out_of_range", "negative"])
def test_invalid_labels_rejected(change):
    hidden, weight, labels, old, ref = _fixture()
    if change == "empty":
        labels.fill_(-100)
    elif change == "dtype":
        labels = labels.float()
    elif change == "shape":
        labels = labels[:, :-1]
    elif change == "out_of_range":
        labels[0, 2] = weight.shape[0]
    else:
        labels[0, 2] = -1
    with pytest.raises(ValueError, match="labels|no action tokens"):
        chunked_grpo_loss(hidden, weight, labels, old, ref, 1., normalizer=7)


@pytest.mark.parametrize("change", ["old_length", "ref_rank", "positive", "advantage_shape", "advantage_boolean"])
def test_invalid_observations_rejected(change):
    hidden, weight, labels, old, ref = _fixture()
    advantage = 1.
    if change == "old_length":
        old = old[:-1]
    elif change == "ref_rank":
        ref = ref[:, None]
    elif change == "positive":
        old[0] = .1
    elif change == "advantage_shape":
        advantage = old.new_ones(1)
    else:
        advantage = True
    with pytest.raises(ValueError):
        chunked_grpo_loss(hidden, weight, labels, old, ref, advantage, normalizer=7)


def test_nonfinite_upstream_gradient_rejected():
    hidden, weight, labels, old, ref = _fixture()
    hidden.requires_grad_()
    loss = chunked_grpo_loss(hidden, weight, labels, old, ref, 1., normalizer=7)
    with pytest.raises(ValueError, match="upstream gradient must be finite"):
        loss.backward(torch.tensor(math.nan))


@pytest.mark.parametrize("length", [36, 37, 41])
@pytest.mark.parametrize("advantage", [1.25, -1.25])
def test_cp4_boundary_and_zero_action_gradients_match_global_dense(length, advantage):
    from qwen_exo_booster.native_context_collectives import ContextLayout
    from qwen_exo_booster.native_dgx_grpo_objective import context_grpo_loss, context_selected_logprobs
    generator = torch.Generator().manual_seed(99)
    hidden = torch.randn(1, length, 4, dtype=torch.float64, generator=generator) * .1
    weight = torch.randn(13, 4, dtype=torch.float64, generator=generator) * .2
    labels = torch.full((1, length), -100, dtype=torch.int64)
    boundary = ContextLayout.from_total(length, 1, 4).offset
    labels[0, boundary] = 3
    labels[0, -1] = 7
    old = _dense_scores(hidden, weight, labels).detach() - .03
    ref = old + .01
    full = hidden.clone().requires_grad_()
    expected = _dense_terms(_dense_scores(full, weight, labels), old, ref, advantage, .2, .02)[0].sum() / 18
    expected.backward()
    gradients, scores, losses = [], [], []
    for rank in range(4):
        layout = ContextLayout.from_total(length, rank, 4)
        local = hidden[:, layout.offset:layout.offset + layout.local_length].clone().requires_grad_()
        positions, values = context_selected_logprobs(local, weight, labels, layout, chunk_size=1)
        scores.extend(zip(positions.tolist(), values.tolist()))
        loss = context_grpo_loss(local, weight, labels, layout, old, ref, advantage,
                                 normalizer=18, chunk_size=1)
        loss.backward()
        assert local.grad is not None
        if positions.numel() == 0:
            assert loss.item() == 0 and torch.count_nonzero(local.grad) == 0
        gradients.append(local.grad)
        losses.append(loss.detach())
    assert [index for index, _ in scores] == [0, 1]
    torch.testing.assert_close(torch.stack(losses).sum(), expected)
    torch.testing.assert_close(torch.cat(gradients, dim=1), full.grad, rtol=1e-12, atol=1e-12)
    assert torch.count_nonzero(gradients[0][:, -1]) > 0
    assert torch.count_nonzero(gradients[1]) == 0
