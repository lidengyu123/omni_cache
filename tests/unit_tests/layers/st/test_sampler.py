import pytest
import torch
import torch_npu

import omni.layers.sampler as sampler_mod
from omni.layers.sampler import (
    _apply_penalties,
    _get_logprobs_adapter,
    _multinomial,
    _apply_top_k_top_p_faster,
    _modify_greedy_probs_inplace,
    RejectionSampler,
    apply_top_k_only,
    apply_top_k_top_p,
    random_choice,
    random_sample,
)
from vllm.sequence import Logprob


@pytest.fixture(scope="module")
def npu_device():
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("NPU is required for sampler tests.")
    device = torch.device("npu")
    torch.npu.set_device(device)
    return device


def _scatter_back(sorted_logits: torch.Tensor, sorted_idx: torch.Tensor, template: torch.Tensor):
    full = torch.full_like(template, float("-inf"))
    full.scatter_(1, sorted_idx, sorted_logits)
    return full


def _ensure_bin_counts():
    if hasattr(sampler_mod, "_get_bin_counts_and_mask"):
        return sampler_mod._get_bin_counts_and_mask

    def _get_bin_counts_and_mask(tokens: torch.Tensor, vocab_size: int, num_seqs: int):
        tokens = tokens.view(num_seqs, -1)
        valid = tokens >= 0
        rows = torch.arange(num_seqs, device=tokens.device).unsqueeze(1).expand_as(tokens)
        valid_rows = rows[valid]
        valid_tokens = tokens[valid]
        counts = torch.zeros(num_seqs, vocab_size, device=tokens.device, dtype=torch.float32)
        if valid_tokens.numel():
            counts.index_put_((valid_rows, valid_tokens), torch.ones_like(valid_tokens, dtype=torch.float32), accumulate=True)
        mask = counts > 0
        return counts, mask

    sampler_mod._get_bin_counts_and_mask = _get_bin_counts_and_mask
    return sampler_mod._get_bin_counts_and_mask


def test_modify_greedy_probs_inplace_sets_one_hot(npu_device):
    logprobs = torch.randn(2, 4, device=npu_device, dtype=torch.float32)
    probs = torch.ones_like(logprobs)
    sample_indices = torch.tensor([0, 1], device=npu_device, dtype=torch.long)
    greedy_samples = torch.tensor([3, 0], device=npu_device, dtype=torch.long)

    _modify_greedy_probs_inplace(logprobs, probs, sample_indices, greedy_samples)

    expected = torch.zeros_like(probs)
    expected[0, 3] = 1.0
    expected[1, 0] = 1.0
    assert torch.allclose(probs, expected)


def test_apply_top_k_only_masks_logits(npu_device):
    logits = torch.tensor(
        [
            [1.0, 0.5, 2.5, -0.5],
            [0.0, -0.2, 0.3, 4.0],
        ],
        device=npu_device,
        dtype=torch.float32,
    )
    k = torch.tensor([2, 3], device=npu_device, dtype=torch.long)

    masked = apply_top_k_only(logits.clone(), k.clone())

    expected = torch.tensor(
        [
            [1.0, float("-inf"), 2.5, float("-inf")],
            [0.0, float("-inf"), 0.3, 4.0],
        ],
        device=npu_device,
        dtype=torch.float32,
    )
    assert torch.equal(torch.isinf(masked), torch.isinf(expected))
    assert torch.allclose(
        masked.masked_fill(torch.isinf(masked), 0.0),
        expected.masked_fill(torch.isinf(expected), 0.0),
    )


def test_apply_top_k_top_p_faster_matches_reference(npu_device):
    logits = torch.tensor(
        [
            [2.0, 1.5, 0.2, -0.5],
            [0.5, 0.1, -0.2, 3.0],
        ],
        device=npu_device,
        dtype=torch.float32,
    )
    top_ps = torch.tensor([0.7, 0.6], device=npu_device, dtype=torch.float32)
    top_ks = torch.tensor([3, 4], device=npu_device, dtype=torch.int64)

    fast_logits, fast_idx, _ = _apply_top_k_top_p_faster(logits.clone(), top_ps, top_ks)
    fast_full = _scatter_back(fast_logits, fast_idx, logits)

    ref_sorted, ref_idx = apply_top_k_top_p(logits.clone(), top_ks, top_ps)
    ref_full = _scatter_back(ref_sorted, ref_idx, logits)

    assert torch.allclose(fast_full.cpu(), ref_full.cpu(), equal_nan=True)


def test_random_sample_and_choice_return_expected_indices(npu_device):
    stream = torch_npu.npu.Stream()
    probs = torch.tensor(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        device=npu_device,
        dtype=torch.float32,
    )
    idx = torch.tensor(
        [
            [5, 6, 7],
            [9, 10, 11],
        ],
        device=npu_device,
        dtype=torch.int64,
    )
    generators = {1: torch.Generator(device="npu").manual_seed(42)}

    sampled = random_sample(probs.clone(), idx, generators, stream)
    choice = random_choice(probs.clone(), generators, stream)

    assert torch.equal(sampled.cpu(), torch.tensor([7, 10]))
    assert torch.equal(choice.cpu(), torch.tensor([2, 1]))


def test_apply_penalties_matches_manual(npu_device):
    get_counts = _ensure_bin_counts()
    logits = torch.tensor(
        [
            [1.5, -0.2, 0.8, 0.0, -1.0],
            [0.6, 0.4, -0.5, 0.9, 0.1],
        ],
        device=npu_device,
        dtype=torch.float32,
    )
    prompt_tokens = torch.tensor([[0, 1, 4], [2, 3, 2]], device=npu_device, dtype=torch.long)
    output_tokens = torch.tensor([[1, 4], [3, 2]], device=npu_device, dtype=torch.long)
    presence = torch.tensor([0.2, 0.3], device=npu_device, dtype=torch.float32)
    frequency = torch.tensor([0.4, 0.1], device=npu_device, dtype=torch.float32)
    repetition = torch.tensor([1.5, 1.2], device=npu_device, dtype=torch.float32)

    result = _apply_penalties(
        logits.clone(),
        prompt_tokens,
        output_tokens,
        presence.clone(),
        frequency.clone(),
        repetition.clone(),
        True,
        True,
        True,
    )

    vocab_size = logits.shape[1]
    num_seqs = logits.shape[0]
    _, prompt_mask = get_counts(prompt_tokens, vocab_size, num_seqs)
    output_counts, output_mask = get_counts(output_tokens, vocab_size, num_seqs)

    expected = logits.clone()
    rep = (repetition - 1).unsqueeze(1).repeat(1, vocab_size)
    rep = rep * (prompt_mask | output_mask) + 1
    expected = torch.where(expected > 0, expected / rep, expected * rep)
    expected -= frequency.unsqueeze(1) * output_counts
    expected -= presence.unsqueeze(1) * output_mask

    assert torch.allclose(result, expected, atol=1e-6)


def test_multinomial_seeded_reproducible(npu_device):
    probs = torch.tensor(
        [
            [0.2, 0.5, 0.3],
            [0.6, 0.1, 0.3],
        ],
        device=npu_device,
        dtype=torch.float32,
    )
    num_samples = 2
    k = num_samples
    seeds = {
        0: torch.Generator(device="npu").manual_seed(10),
        1: torch.Generator(device="npu").manual_seed(20),
    }

    out = _multinomial(probs.clone(), num_samples, k, seeds)

    # Manual reproduction of the algorithm for determinism check
    seeds_expected = {
        0: torch.Generator(device="npu").manual_seed(10),
        1: torch.Generator(device="npu").manual_seed(20),
    }
    q = torch.empty_like(probs).repeat_interleave(num_samples, dim=0)
    start = 0
    for idx in range(len(q) // k):
        end = start + k
        gen = seeds_expected[idx]
        q[start:end].exponential_(1.0, generator=gen)
        start = end
    q.add_(sampler_mod.FP32_EPS)
    expected = probs.repeat_interleave(num_samples, dim=0).div_(q).argmax(dim=1).view(-1, num_samples)

    assert torch.equal(out.cpu(), expected.cpu())


def test_get_logprobs_adapter_handles_greedy_and_rank(npu_device):
    logprobs = torch.tensor(
        [[-1.0, -0.5, -2.0], [-0.1, -0.3, -0.9]],
        device=npu_device,
        dtype=torch.float32,
    )
    sample_results = [[(1, None)], [(0, None)]]

    prompt_lp, sample_lp = _get_logprobs_adapter(
        need_log_probs=False,
        fully_greedy_mode=False,
        slice_indexes=None,
        logprobs=logprobs,
        sampling_metadata=None,
        sample_results=sample_results,
    )

    assert prompt_lp == [None, None]
    assert isinstance(sample_lp[0][0][1], Logprob)
    assert sample_lp[0][0][1].logprob == pytest.approx(logprobs[0, 1].item())
    assert sample_lp[1][0][0].logprob == pytest.approx(logprobs[1, 0].item())


def test_get_logprobs_adapter_greedy_mode(npu_device):
    logprobs = torch.zeros(2, 3, device=npu_device, dtype=torch.float32)
    sample_results = [[(2, None)], [(1, None)]]

    prompt_lp, sample_lp = _get_logprobs_adapter(
        need_log_probs=False,
        fully_greedy_mode=True,
        slice_indexes=None,
        logprobs=logprobs,
        sampling_metadata=None,
        sample_results=sample_results,
    )

    for entry, expected_id in zip(sample_lp, [2, 1]):
        lp = entry[0][expected_id]
        assert isinstance(lp, Logprob)
        assert lp.logprob == 0
        assert lp.rank == 1


def test_rejection_sampler_get_accepted_matches_ratios(npu_device):
    class DummyRejection(RejectionSampler):
        def __init__(self):
            pass

    sampler = DummyRejection()
    sampler._create_uniform_samples = lambda seeded, bs, k_minus_one, device: torch.tensor(
        [[0.2, 0.5, 0.8]], device=device, dtype=torch.float32
    )

    target_probs = torch.tensor(
        [[[0.7, 0.3], [0.6, 0.4], [0.2, 0.8]]],
        device=npu_device,
        dtype=torch.float32,
    )
    draft_probs = torch.tensor(
        [[[0.5, 0.5], [0.5, 0.5], [0.4, 0.6]]],
        device=npu_device,
        dtype=torch.float32,
    )
    draft_token_ids = torch.tensor([[1, 0, 1]], device=npu_device, dtype=torch.long)

    accepted = sampler._get_accepted(target_probs, draft_probs, draft_token_ids, seeded_seqs={})

    dt_ids = draft_token_ids.view(1, 3, 1)
    sel_draft = torch.gather(draft_probs, -1, dt_ids).view(1, 3)
    sel_target = torch.gather(target_probs, -1, dt_ids).view(1, 3)
    ratios = sel_target / sel_draft
    ratios.clamp_max_(1)
    expected = sampler._create_uniform_samples({}, 1, 2, npu_device) < ratios

    assert torch.equal(accepted, expected)
