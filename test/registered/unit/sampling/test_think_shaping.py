"""Thinking-time logit shaping: wait-token suppression and </think> soft landing."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.sampling.think_shaping import (
    QWEN_EXO_THINK_SHAPING_KEY,
    ThinkShapingConfig,
    build_think_shaping,
    ThinkShapingWorkspace,
)
from sglang.srt.speculative.dflash_utils import apply_dflash_verify_logits_adjustments

END = 9
WAIT = 3
CONFIG = ThinkShapingConfig(
    end_token_id=END,
    suppress_after=4,
    suppress_token_ids=(WAIT,),
    suppress_strength=5.0,
    landing_start=6,
    landing_end=10,
    landing_bias=8.0,
)


def _req(output_ids, config=CONFIG):
    custom = {QWEN_EXO_THINK_SHAPING_KEY: config.to_params()} if config else None
    return SimpleNamespace(
        output_ids=list(output_ids),
        sampling_params=SimpleNamespace(custom_params=custom),
        qwen_exo_think_shaping=None,
    )


class _VerifyInfo(SimpleNamespace):
    def __len__(self):
        return 1


def test_suppression_starts_after_the_threshold_and_landing_ramps_to_the_budget():
    """Derived schedule: nothing before ``suppress_after``; wait tokens at
    -strength after it; </think> bias linear from landing_start to the budget,
    capped at landing_bias beyond it."""
    assert CONFIG.row_bias(3) == {}
    assert CONFIG.row_bias(4) == {WAIT: -5.0}
    assert CONFIG.row_bias(8) == {WAIT: -5.0, END: 4.0}
    assert CONFIG.row_bias(20)[END] == 8.0


def test_bias_stops_once_thinking_ends_and_skips_requests_without_shaping():
    """After </think> the answer must be untouched (no suppressed words, no
    second </think> push), including when </think> arrives between scans."""
    thinking = _req([1] * 8)
    plain = _req([1] * 8, config=None)
    shaping = build_think_shaping([thinking, plain], device="cpu")
    assert shaping.token_ids.tolist() == [WAIT, END]
    assert shaping.bias.tolist() == [[-5.0, 4.0], [0.0, 0.0]]

    thinking.output_ids += [END, 1, 1]
    assert build_think_shaping([thinking, plain], device="cpu") is None
    thinking.output_ids += [1] * 20
    assert build_think_shaping([thinking], device="cpu") is None
    assert build_think_shaping([_req([1] * 2)], device="cpu") is None


def test_bias_is_applied_on_decode_and_on_every_speculative_verify_position():
    """The DFLASH verify broadcast path must add the bias at each draft
    position exactly once (the dense fallback goes through apply_logits_bias)."""
    shaping = build_think_shaping([_req([1] * 8)], device="cpu")
    logits = torch.zeros(1, 12)
    shaping.apply(logits)
    assert logits[0, WAIT] == -5.0 and logits[0, END] == 4.0 and logits.sum() == -1.0

    draft = 3
    verify = torch.zeros(draft, 12)
    info = _VerifyInfo(
        has_custom_logit_processor=False,
        acc_linear_penalties=None,
        penalizer_orchestrator=None,
        vocab_mask=None,
        logit_bias=None,
        think_shaping=shaping,
    )
    apply_dflash_verify_logits_adjustments(
        next_token_logits=verify, sampling_info=info, draft_token_num=draft
    )
    assert verify[:, WAIT].tolist() == [-5.0] * draft
    assert verify[:, END].tolist() == [4.0] * draft
    assert verify.sum() == -1.0 * draft


def test_shaping_params_survive_the_scheduler_ipc_round_trip():
    """custom_params values must be scalars (``CustomParamValue``); a token-id
    list nested in the shaping dict failed msgpack validation on the way to
    the scheduler."""
    import msgspec

    from sglang.srt.sampling.sampling_params import SamplingParams

    params = SamplingParams(
        max_new_tokens=8,
        custom_params={QWEN_EXO_THINK_SHAPING_KEY: CONFIG.to_params()},
    )
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(params), type=SamplingParams)
    restored = ThinkShapingConfig.from_params(
        decoded.custom_params[QWEN_EXO_THINK_SHAPING_KEY]
    )
    assert restored == CONFIG


def test_bias_reaches_eagle_verify_rows_grouped_per_request():
    """Prod runs EAGLE: its verify logits are [bs * draft, vocab] and never
    went through apply_logits_bias, so the shaping had no effect there."""
    shaping = build_think_shaping([_req([1] * 8), _req([1] * 8, config=None)], device="cpu")
    draft = 3
    logits = torch.zeros(2 * draft, 12)
    shaping.apply_repeated(logits, draft)
    assert logits[:draft, WAIT].tolist() == [-5.0] * draft
    assert logits[:draft, END].tolist() == [4.0] * draft
    assert logits[draft:].abs().sum() == 0


def test_only_single_token_suppress_words_are_biased():
    """A multi-token word must not be biased through its first piece (which
    other words share)."""
    from qwen_exo_booster.think_shaping_policy import suppress_token_ids

    vocab = {"Wait": [1], " Wait": [2], "Hmm": [3], " Hmm": [4, 5], "等等": [6]}
    tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens=False: vocab.get(text, [7, 8])
    )
    assert suppress_token_ids(tokenizer) == (1, 2, 3, 6)


def test_workspace_snapshots_survive_reuse_reordering_and_think_completion():
    workspace = ThinkShapingWorkspace("cpu")
    overlap_config = ThinkShapingConfig(
        end_token_id=WAIT, suppress_after=4, suppress_token_ids=(WAIT, WAIT, 5),
        suppress_strength=5.0, landing_start=6, landing_end=10, landing_bias=8.0,
    )
    first = _req([1] * 4)
    overlapping = _req([1] * 6, overlap_config)
    plain = _req([1] * 8, None)
    snapshots = []
    for requests, configs in (
        ([first, overlapping], [CONFIG, overlap_config]),
        ([overlapping, first, plain], [overlap_config, CONFIG, None]),
        ([first], [CONFIG]),
        ([overlapping, plain, first, plain], [overlap_config, None, CONFIG, None]),
    ):
        for tokens in (6, 8, 12):
            first.output_ids = [1] * tokens
            overlapping.output_ids = [1] * tokens
            shaping = workspace.build(requests)
            expected = torch.zeros(len(requests), 3, 12)
            for row, config in enumerate(configs):
                if config is not None:
                    for token, value in config.row_bias(tokens).items():
                        expected[row, :, token] = value
            snapshots.append((shaping, expected))
    first.output_ids.append(END)
    overlapping.output_ids.append(WAIT)
    assert workspace.build([first, overlapping, plain]) is None
    # Delayed consumers must still see the old forward's values and token layout.
    for shaping, expected in snapshots:
        logits = torch.zeros_like(expected)
        shaping.apply_repeated(logits.view(-1, logits.shape[-1]), 3)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)


def test_workspace_repeated_bias_matches_each_logits_dtype_without_touching_other_columns():
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        workspace = ThinkShapingWorkspace("cpu")
        thinking, plain = _req([1] * 8), _req([1] * 8, None)
        shaping = workspace.build([thinking, plain])
        logits = torch.arange(2 * 4 * 12, dtype=dtype).reshape(8, 12)
        expected = logits.clone()
        for token, value in CONFIG.row_bias(8).items():
            expected[:4, token] += torch.tensor(value, dtype=dtype)
        shaping.apply_repeated(logits, 4)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)


def test_manual_effort_overrides_are_request_local_and_never_enable_landing():
    from qwen_exo_booster.think_shaping_policy import think_shaping_params

    config = SimpleNamespace(
        think_suppress_after_tokens=7, think_suppress_strength=2.0,
        think_landing_bias=8.0, think_landing_start_ratio=0.5,
    )
    original = vars(config).copy()

    def policy(effort, cap=10000):
        return think_shaping_params(
            config=config, end_token_id=END, suppress_ids=(WAIT,),
            max_reasoning_tokens=cap, requested_effort=effort,
        )

    for effort, threshold in (("minimal", 512), ("min", 512), ("low", 1024),
                              ("medium", 4096), ("high", 8192)):
        shaped = ThinkShapingConfig.from_params(policy(effort, cap=0))
        assert shaped.row_bias(threshold - 1) == {}
        assert shaped.row_bias(threshold) == {WAIT: -5.0}
        assert shaped.landing_bias == 0
        capped = ThinkShapingConfig.from_params(policy(effort, cap=16))
        assert capped.suppress_after == threshold and capped.landing_bias == 0
    for effort in ("xhigh", "none"):
        assert policy(effort) is None
    maximum = ThinkShapingConfig.from_params(policy("max", cap=0))
    req = _req([1] * 8190, maximum)
    req.origin_input_ids = [END, 2, 3]
    req.sampling_params.stop_token_ids = {4}
    req.eos_token_ids = {5}
    req.tokenizer = SimpleNamespace(eos_token_id=6, additional_stop_token_ids={7})
    # CPU output_ids trails the target. Tree siblings must unlock together.
    shaping = build_think_shaping(
        [req, _req([], None)], device="cpu", seq_lens=torch.tensor([8194, 8])
    )
    logits = torch.zeros(2, 12)
    shaping.apply(logits)
    blocked = [4, 5, 6, 7, END]
    assert torch.isneginf(logits[0, blocked]).all()
    assert logits[0, WAIT] == 0 and logits[1].eq(0).all()
    tree = torch.zeros(8, 12)
    shaping.apply_repeated(
        tree, 4, positions=torch.tensor([8193, 8194, 8194, 8195, 8, 9, 10, 11])
    )
    assert torch.isneginf(tree[0, blocked]).all()
    assert tree[1:].eq(0).all()
    chain = torch.zeros(2, 3, 12)
    shaping.apply_per_position(chain)
    assert chain.eq(0).all()
    legacy = ThinkShapingConfig.from_params(policy(None))
    assert legacy.suppress_after == 7 and legacy.suppress_strength == 2.0
    assert legacy.landing_bias == 8.0
    assert vars(config) == original

    # Mixed request rows share no suppression or cap state.
    minimal = ThinkShapingConfig.from_params(policy("minimal", cap=0))
    batch = build_think_shaping([_req([1] * 512, minimal), _req([1] * 512, None)], device="cpu")
    assert batch.bias.tolist() == [[-5.0], [0.0]]


FLOOR_CONFIG = ThinkShapingConfig(end_token_id=END, min_tokens=8192)
BLOCKED = [4, 5, 6, 7, 8, END]
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires an authorized GPU test window"
))]


def _floor_req(output_count=8190, prompt_length=17):
    req = _req([1] * output_count, FLOOR_CONFIG)
    # Historical end markers are not generated reasoning for this request.
    req.origin_input_ids = [END] * prompt_length
    req.sampling_params.stop_token_ids = {4}
    req.eos_token_ids = {5, 8}
    req.tokenizer = SimpleNamespace(eos_token_id=6, additional_stop_token_ids={7})
    return req


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_max_exact_decode_threshold_and_mixed_effort_distribution(device, dtype):
    requests = [_floor_req(prompt_length=n) for n in (17, 23, 31)]
    requests += [_req([1] * 8191, None), _req([1] * 8)]
    lengths = torch.tensor([17 + 8191, 23 + 8192, 31 + 8193, 500, 600], device=device)
    shaping = build_think_shaping(requests, device=device, seq_lens=lengths)
    logits = torch.linspace(-3, 4, 5 * 12, device=device, dtype=dtype).reshape(5, 12)
    expected = logits.clone()
    expected[0, BLOCKED] = -torch.inf
    for token, bias in CONFIG.row_bias(8).items():
        expected[4, token] += bias
    shaping.apply(logits)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    torch.testing.assert_close(logits.softmax(-1), expected.softmax(-1), rtol=0, atol=0)
    # Reasserting a hard mask must not double-add another row's soft biases.
    shaping.apply_floor(logits)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_eagle_floor_uses_branch_depth_and_never_counts_rejected_proposals(device):
    req = _floor_req()
    plain = _req([], None)
    workspace = ThinkShapingWorkspace(device)
    seq_lens = torch.tensor([17 + 8190, 500], device=device)
    shaping = workspace.build([req, plain], seq_lens=seq_lens)
    # Root, three siblings, two grandchildren. Flattened indices are NOT depth.
    depth = torch.tensor([0, 1, 1, 1, 2, 2], device=device)
    positions = seq_lens[:, None] + depth
    raw = torch.linspace(-2, 5, 2 * 6 * 12, device=device).reshape(2, 6, 12)
    expected = raw.clone()
    expected[0, 0, BLOCKED] = -torch.inf  # 8191 generated tokens
    actual = raw.clone()
    shaping.apply_repeated(actual.view(-1, 12), 6, positions=positions.flatten())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual.softmax(-1), expected.softmax(-1), rtol=0, atol=0)
    # Verifying hypothetical END tokens never mutates committed THINK state.
    assert not req.qwen_exo_think_shaping.closed
    again = workspace.build([req, plain], seq_lens=seq_lens)
    retry = raw.clone()
    again.apply_repeated(retry.view(-1, 12), 6, positions=positions.flatten())
    torch.testing.assert_close(retry, expected, rtol=0, atol=0)
    req.output_ids += [1, 1, END]
    assert workspace.build([req, plain], seq_lens=seq_lens + 3) is None
    # A delayed forward retains its original floor despite completion/reuse.
    delayed = raw.clone()
    shaping.apply_repeated(delayed.view(-1, 12), 6, positions=positions.flatten())
    torch.testing.assert_close(delayed, expected, rtol=0, atol=0)


def _sampling_info(shaping, batch_size=2, **overrides):
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    defaults = dict(
        temperatures=torch.ones(batch_size, 1), top_ps=torch.ones(batch_size),
        top_ks=torch.full((batch_size,), -1, dtype=torch.int32),
        min_ps=torch.zeros(batch_size), is_all_greedy=True, is_any_greedy=True,
        need_top_p_sampling=False, need_top_k_sampling=False, need_min_p_sampling=False,
        vocab_size=12, device="cpu", penalizer_orchestrator=None, think_shaping=shaping,
    )
    defaults.update(overrides)
    return SamplingBatchInfo(**defaults)


@pytest.mark.parametrize("dense", [False, True])
def test_dflash_floor_crossing_preserves_penalties_and_rejects_early_end(dense):
    from sglang.srt.speculative.dflash_utils import compute_dflash_correct_drafts_and_bonus
    req = _floor_req()
    shaping = build_think_shaping(
        [req, _req([], None)], device="cpu", seq_lens=torch.tensor([17 + 8190, 400])
    )
    bias = torch.zeros(2, 12)
    bias[:, END] = 20
    info = _sampling_info(shaping, logit_bias=bias)
    if dense:
        info.vocab_mask = torch.ones(2, 12, dtype=torch.bool)
        info.apply_mask_func = lambda logits, vocab_mask: logits.masked_fill_(~vocab_mask, -torch.inf)
    logits = torch.zeros(2, 3, 12)
    logits[:, :, 1] = 1
    expected = logits + bias[:, None, :]
    expected[0, 0, BLOCKED] = -torch.inf
    apply_dflash_verify_logits_adjustments(
        next_token_logits=logits.view(-1, 12), sampling_info=info, draft_token_num=3
    )
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    torch.testing.assert_close(logits.softmax(-1), expected.softmax(-1), rtol=0, atol=0)
    accepted, bonus = compute_dflash_correct_drafts_and_bonus(
        candidates=torch.tensor([[1, END, END], [1, END, END]]),
        target_predict=logits.argmax(-1),
    )
    assert accepted.tolist() == [0, 2] and bonus.tolist() == [1, END]
    assert not req.qwen_exo_think_shaping.closed


@pytest.mark.parametrize("sanitize", [False, True])
@pytest.mark.parametrize("custom_processor", [False, True])
def test_sampler_reasserts_floor_after_custom_processor_and_sanitizer(sanitize, custom_processor, monkeypatch):
    from sglang.srt.environ import envs
    from sglang.srt.layers import sampler
    monkeypatch.setenv("SGLANG_SANITIZE_NAN_LOGITS", str(int(sanitize)))
    assert envs.SGLANG_SANITIZE_NAN_LOGITS.get() is sanitize
    shaping = build_think_shaping(
        [_floor_req(), _req([1] * 8)], device="cpu", seq_lens=torch.tensor([17 + 8191, 500])
    )
    info = _sampling_info(shaping)
    info.has_custom_logit_processor = custom_processor
    logits = torch.zeros(2, 12)
    shaping.apply(logits)
    # A client processor can replace EOS columns after ModelRunner's initial mask.
    def custom(logits, sampling_info):
        logits[0, BLOCKED] = 100
    monkeypatch.setattr(sampler, "apply_custom_logit_processor", custom)
    expected = torch.zeros_like(logits)
    expected[0, BLOCKED] = -torch.inf
    for token, bias in CONFIG.row_bias(8).items():
        expected[1, token] += bias
    result = sampler.Sampler._preprocess_logits(None, logits, info)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert result.softmax(-1)[0, BLOCKED].eq(0).all()


@pytest.mark.parametrize("threshold", [0.0, 0.5])
def test_dflash_relaxed_acceptance_never_accepts_masked_end(threshold):
    from sglang.srt.speculative.dflash_utils import dflash_think_acceptance_mask
    logits = torch.zeros(3, 12)
    logits[0, END] = -torch.inf
    mask, relative = dflash_think_acceptance_mask(
        candidates=torch.tensor([[1, END, END]]), target_logits=logits,
        think_mask=torch.ones(1, 2, dtype=torch.bool), probability_threshold=threshold,
    )
    assert mask.tolist() == [[False, True]]
    assert relative.tolist() == [[0.0, 1.0]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an authorized GPU test window")
def test_eagle_real_greedy_kernel_rejects_masked_sibling_and_accepts_boundary_end():
    from sglang.srt.speculative.eagle_utils import eagle_sample
    device = "cuda"
    seq_lens = torch.tensor([17 + 8190, 400], device=device)
    shaping = build_think_shaping(
        [_floor_req(), _req([], None)], device=device, seq_lens=seq_lens
    )
    # root -> (END, token2); token2 -> END. The END sibling at depth1
    # must be rejected before the floor, not close the request speculatively.
    positions = (seq_lens[:, None] + torch.tensor([0, 1, 1, 2], device=device)).flatten()
    verify = SimpleNamespace(
        draft_token_num=4, max_tree_depth=3, tree_topk=2, positions=positions,
        draft_token=torch.tensor([[1, END, 2, END]] * 2, device=device).flatten(),
        retrieve_index=torch.arange(8, device=device).reshape(2, 4),
        retrieve_next_token=torch.tensor([[1, -1, 3, -1]] * 2, device=device),
        retrieve_next_sibling=torch.tensor([[-1, 2, -1, -1]] * 2, device=device),
    )
    info = _sampling_info(shaping)
    batch = SimpleNamespace(
        device=device, seq_lens=seq_lens, sampling_info=info,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
    )
    logits = torch.zeros(2, 4, 12, device=device)
    logits[:, :, 2] = 1
    logits[:, :, END] = 5
    logits[:, 3, 1] = 9
    predict, accepted, indices = eagle_sample(
        verify, batch, SimpleNamespace(next_token_logits=logits.view(-1, 12))
    )
    assert accepted.tolist() == [3, 2]  # includes the target bonus token
    assert indices.tolist() == [[0, 2, 3], [4, 5, -1]]
    assert predict[indices[0]].tolist() == [2, END, 1]
    assert predict[indices[1, :2]].tolist() == [END, END]
    torch.cuda.synchronize()
