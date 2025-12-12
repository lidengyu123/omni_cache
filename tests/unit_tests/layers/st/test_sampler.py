import pytest
import torch
import torch_npu

from omni.layers.sampler import (
    _apply_top_k_top_p_faster,
    _modify_greedy_probs_inplace,
    apply_top_k_only,
    apply_top_k_top_p,
    random_choice,
    random_sample,
)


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
