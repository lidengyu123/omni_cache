import torch
from vllm.utils import async_tensor_h2d, is_pin_memory_available
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.sampler import Sampler
from vllm.v1.outputs import LogprobsTensors, SamplerOutput
from omni.adaptor_manager.adaptor_manager import register
from omni.accelerators.reasoning_compression.config import ENV
from omni.accelerators.reasoning_compression.think_compressor import (
    ThinkCompressor,
)


@register("vllm.v1.sample.sampler.Sampler.run_reasoner_sampler")
def run_reasoner_sampler(
    self,
    logits: torch.Tensor,
    sampling_metadata: SamplingMetadata,
) -> torch.Tensor:
    """
    Guided decoding during reasoner thinking compression and repetition detection

    Args:
        logits: original logits
        sampling_metadata: sampling config and sequence data

    Output:
        logits: modified logits with only selected tokens with valid prob
    """
    # Send the current sequence status to generation monitor
    # Only repetition detection and verifier based think compression rely on the additional monitor
    if ENV.REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION or ENV.REASONER_EARLY_THINK_STOPPING_ENABLE_COMPRESSION:
        self.think_compressor.get_thinking_status(sampling_metadata)

    # Update logits for guided decoding as required
    if self.enable_early_stop:
        tags_to_fix = []
        for _seq_data in sampling_metadata.seq_data:
            self.think_compressor.update_guided_decoding_info(_seq_data, tags_to_fix)

        for index, tag_to_fix in enumerate(tags_to_fix):
            if tag_to_fix is not None:
                logits[index, :] = float("-inf")
                logits[index, tag_to_fix] = 0

    return logits


@register("vllm.v1.sample.sampler.Sampler.update_sampled_token_ids")
def update_sampled_token_ids(
    self,
    token_ids: torch.Tensor,
    sampling_metadata: SamplingMetadata,
) -> torch.Tensor:
    """
    Guided decoding during reasoner thinking compression and repetition detection

    Args:
        logits: original logits
        sampling_metadata: sampling config and sequence data

    Output:
        logits: modified logits with only selected tokens with valid prob
    """
    # If guided decoding for thinking compression is not enabled, skip now
    if self.enable_early_stop is False:
        return token_ids

    # Send the current sequence status to generation monitor
    # Only repetition detection and verifier based think compression rely on the additional monitor
    if ENV.REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION or ENV.REASONER_EARLY_THINK_STOPPING_ENABLE_COMPRESSION:
        self.think_compressor.get_thinking_status(sampling_metadata)

    # Update logits for guided decoding as required
    if self.enable_early_stop:
        return self.think_compressor.update_sampled_token_ids(token_ids, sampling_metadata.seq_data)

    return token_ids


@register("vllm.v1.sample.sampler.Sampler.__init__")
def __init__(self):
    super(Sampler, self).__init__()
    self.topk_topp_sampler = TopKTopPSampler()
    self.pin_memory = is_pin_memory_available()

    # additional think_compressor instance to not significantly modify sampler
    self.think_compressor = None
    self.enable_early_stop = False

    if ENV.REASONER_EARLY_THINK_STOPPING_ENABLED:
        self.think_compressor = ThinkCompressor()
        self.enable_early_stop = self.think_compressor.enable_early_stop


@register("vllm.v1.sample.sampler.Sampler.get_flag_enable_early_stop")
def get_flag_enable_early_stop(self) -> bool:
    return self.enable_early_stop


@register("vllm.v1.sample.sampler.Sampler.set_flag_enable_early_stop")
def set_flag_enable_early_stop(self, target_flag: bool) -> None:
    self.enable_early_stop = target_flag


@register("vllm.v1.sample.sampler.Sampler.forward")
def forward(
    self,
    logits: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    is_bonus_token: bool = False,
) -> SamplerOutput:
    # NOTE(woosuk): Use the original logits (before any penalties or
    # temperature scaling) for the top-k logprobs.
    # This is different from the V0 sampler, which uses the logits that
    # is used for sampling (after penalties and temperature scaling).
    # TODO(rob): provide option for logprobs post sampling.
    # See https://vllm-dev.slack.com/archives/C07UUL8E61Z/p1735907856007919 # noqa: E501
    num_logprobs = sampling_metadata.max_num_logprobs
    if num_logprobs is not None:
        raw_logprobs = self.compute_logprobs(logits)

    # Use float32 for the logits.
    logits = logits.to(torch.float32)
    # Apply allowed token ids.
    logits = self.apply_allowed_token_ids(logits, sampling_metadata)
    # Apply bad words exclusion.
    logits = self.apply_bad_words(logits, sampling_metadata)
    # Apply logits bias.
    logits = self.apply_logits_bias(logits, sampling_metadata)
    # Apply penalties (e.g., min_tokens, freq_penalties).
    logits = self.apply_penalties(logits, sampling_metadata)
    # Sample the next token.
    sampled = self.sample(logits, sampling_metadata)
    # Convert sampled token ids to int64 (long) type to ensure compatibility
    # with subsequent operations that may use these values as indices.
    # This conversion is necessary because FlashInfer sampling operations
    # return int32 (while PyTorch argmax and topk return int64).
    sampled = sampled.long()

    # Gather the logprobs of the topk and sampled token (if requested).
    # Get logprobs and rank tensors (if requested)
    logprobs_tensors = (
        None if num_logprobs is None else self.gather_logprobs(raw_logprobs, num_logprobs, token_ids=sampled)
    )

    # Use int32 to reduce the tensor size.
    sampled = sampled.to(torch.int32)

    # For TrimR thinking compression
    if not is_bonus_token:
        sampled = self.update_sampled_token_ids(sampled, sampling_metadata)

    # These are GPU tensors.
    sampler_output = SamplerOutput(
        # The sampled tokens are expanded to 2D tensor with shape
        # [num_requests, 1], where each row represents one generated
        # token per request.
        sampled_token_ids=sampled.unsqueeze(-1),
        logprobs_tensors=logprobs_tensors,
    )
    return sampler_output
