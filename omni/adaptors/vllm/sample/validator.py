import torch
from typing import Any
import torch_npu

from vllm.v1.outputs import SamplerOutput
from vllm.v1.sample.rejection_sampler import RejectionSampler as RejectionSamplerV1
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

from omni.layers.sampler import random_choice
from omni.models.config_loader.loader import model_extra_config

class SimpleValidator(RejectionSamplerV1):

    def __init__(self, runner, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.previous_frequency_penalties = []
        self.previous_repetition_penalties = []
        self.previous_presence_penalties = []
        self.main_sampler = runner.sampler
        self.runner = runner
        self.minus_one = None
        self.minus_ones = None
        self.force_accept_rate = model_extra_config.operator_opt_config.control_accept_rate
        self.enable_force_accept = self.force_accept_rate >= 0 and self.force_accept_rate <= 1

    def forward(self,
                metadata: SpecDecodeMetadata,
                draft_probs: Any,
                logits: torch.Tensor,
                input_ids: torch.Tensor,
                sampling_metadata,
    ) -> SamplerOutput:
        num_logprobs = sampling_metadata.max_num_logprobs
        if num_logprobs is not None:
            raise ("Logprobs gathered is not supported in current version")
        if self.minus_one is None:
            # prepare const on npu
            self.minus_one = -torch.ones(1, 1, device=input_ids.device, dtype=input_ids.dtype)
            self.minus_ones = -torch.ones(
                (self.runner.max_num_reqs, self.runner.num_tokens_per_reqs_decode),
                dtype=input_ids.dtype,
                device=input_ids.device,
            )

        batch_size = len(metadata.num_draft_tokens)

        key_tokens = input_ids[metadata.logits_indices]

        all_sampled_tokens = self.main_sampler.apply_sampling_params(
            logits, sampling_metadata, metadata, key_tokens, do_sample=True,
        )

        last_accepted_index = metadata.bonus_logits_indices - metadata.cu_num_draft_tokens
        last_accepted_index[1:] += metadata.cu_num_draft_tokens[:-1]
        
        valid_flag = torch.ones(batch_size, dtype=bool, device=input_ids.device)
        if self.enable_force_accept:
            with torch_npu.npu.stream(self.main_sampler.sampler_preparing_stream): 
                forced_accepted = torch.empty_like(key_tokens, dtype=torch.float32).uniform_() < self.force_accept_rate

        if (metadata.max_spec_len == torch.tensor(metadata.num_draft_tokens)).all():
            accepted = key_tokens.roll(-1, 0) == all_sampled_tokens if not self.enable_force_accept else forced_accepted
            accepted[metadata.bonus_logits_indices] = ~valid_flag
            _, accepted_num = accepted.view(batch_size, -1).min(-1)
            accepted_num = accepted_num.to(torch.int32)
            offset = self.runner.arange_npu_int32[:metadata.max_spec_len + 1]
            output_token_ids = torch.where(offset[None, :] <= accepted_num[:, None], all_sampled_tokens.view(batch_size, -1), self.minus_one)
        else:
            output_token_ids = self.minus_ones[:batch_size, :metadata.max_spec_len + 1].clone()
            indices = last_accepted_index.clone()
            accepted_num = torch.zeros_like(last_accepted_index)
            for i in range(metadata.max_spec_len + 1):
                now_indices = indices % key_tokens.numel()
                sampled_token_ids = all_sampled_tokens[now_indices]
                if i > 0:
                    valid_flag &= output_token_ids[:, i - 1] == key_tokens[now_indices] if not self.enable_force_accept else forced_accepted[now_indices]
                    valid_flag &= indices <= metadata.bonus_logits_indices
                    sampled_token_ids = torch.where(valid_flag, sampled_token_ids, self.minus_one[0])
                    accepted_num += valid_flag

                output_token_ids[:, i] = sampled_token_ids
                indices += 1
        last_accepted_index += accepted_num
        forward_tokens = output_token_ids.gather(1, accepted_num.view(-1, 1)).reshape(-1)

        self.main_sampler.revert_rejected_tokens(accepted_num, key_tokens, metadata)
        if self.main_sampler.penalty_cache is not None:
            self.main_sampler.save_token_ids(forward_tokens)

        sampler_output = SamplerOutput(
            sampled_token_ids = output_token_ids,
            logprobs_tensors = None
        )

        return sampler_output, forward_tokens, last_accepted_index, accepted_num

class SparseRejectionSamplerValidator(RejectionSamplerV1):

    #TODO(fanyuda): support the feature combo of sparse rejection sampler and mixture of spec decoding

    def __init__(self, main_sampler, topk, max_num_tokens, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.previous_frequency_penalties = []
        self.previous_repetition_penalties = []
        self.previous_presence_penalties = []
        self.main_sampler = main_sampler
        self.minus_one = None
        self.topk = topk
        self.max_num_tokens = max_num_tokens
        self.arange = None
        self.float_one = None

    def forward(self,
                metadata: SpecDecodeMetadata,
                draft_probs: Any,
                logits: torch.Tensor,
                input_ids: torch.Tensor,
                sampling_metadata,
    ) -> SamplerOutput:
        num_logprobs = sampling_metadata.max_num_logprobs
        if num_logprobs is not None:
            raise ("Logprobs gathered is not supported in current version")
        if self.minus_one is None:
            # prepare const on npu
            self.minus_one = -torch.ones(1, 1, device=input_ids.device, dtype=input_ids.dtype)
            self.float_one = torch.ones(1, device=logits.device, dtype=logits.dtype)
            self.arange = torch.arange(self.max_num_tokens, device=input_ids.device)

        batch_size = len(metadata.num_draft_tokens)
        output_token_ids = torch.ones(
            (batch_size, metadata.max_spec_len + 1),
            dtype=input_ids.dtype,
            device=input_ids.device,
        ) * self.minus_one[0]

        key_tokens = input_ids[metadata.logits_indices]


        num_sampling_tokens_per_req = (metadata.logits_indices.numel() // batch_size)
        num_spec_tokens_per_req = num_sampling_tokens_per_req - 1
        output = self.main_sampler.apply_sampling_params(
            logits, sampling_metadata, metadata, key_tokens,
        )

        num_total_tokens = sum([i + 1 for i in metadata.num_draft_tokens])
        num_total_draft_tokens = num_total_tokens - batch_size
        num_draft_tokens = metadata.cu_num_draft_tokens.clone()
        num_draft_tokens[1:] -= metadata.cu_num_draft_tokens[:-1]

        last_accepted_index = metadata.bonus_logits_indices - num_draft_tokens
        
        accepted_num = torch.zeros_like(last_accepted_index)

        main_probs = None
        vocab_size = logits.shape[1]
        num_tokens = logits.shape[0]

        main_probs = torch.zeros_like(logits)
        if isinstance(output, tuple):
            probs, idx = output
            main_probs.view(-1)[(idx + (self.arange[:logits.shape[0]] * vocab_size)[:, None]).view(-1)] = probs.view(-1)
        else:
            all_sampled_tokens = output.argmax(dim=-1)
            main_probs[self.arange[:num_tokens], all_sampled_tokens] = self.float_one[0]

        if metadata.max_spec_len > 0:
            # decode phase
            # Currently, we always assume that all the requests share the same number of speculated tokens

            target_token_probs = main_probs.view(-1)[self.arange[:num_tokens] * vocab_size + key_tokens]
            
            # flag to check whether numbers of spec tokens are all equal
            if True:
                topk_spec_token_probs = self.main_sampler.prob_cache.topk_spec_token_probs[:batch_size].view(-1, vocab_size)
            else:
                # aribrary numbers of spec tokens
                prob_indices = torch.arange(batch_size, device=logits.device) * metadata.max_spec_len
                indices[1:] -= metadata.cu_num_draft_tokens[:-1]
                indices = indices.repeat_interleave(
                    repeats=num_draft_tokens + 1,
                    dim=0,
                    output_size=num_total_tokens,
                ) + torch.arange(input_ids.numel(), device=input_ids.device)
                topk_spec_token_probs = self.main_sampler.prob_cache.topk_spec_token_probs[:batch_size].view(-1, vocab_size)[indices]
            
            # last prob of each request is 0.0
            draft_token_probs = topk_spec_token_probs.view(-1)[self.arange[:num_tokens] * vocab_size + key_tokens]

            accepted_probs = target_token_probs / draft_token_probs
            # TODO put uniform to dsa stream
            accepted = torch.empty_like(accepted_probs).uniform_() < accepted_probs # boolean mask
            computed_msk = self.main_sampler.prob_cache.computed[:batch_size].repeat_interleave(
                repeats=num_draft_tokens + 1, dim=0, output_size=num_total_tokens,
            )
            accepted &= computed_msk

            valid_flag = torch.ones(batch_size, dtype=bool, device=input_ids.device)

            indices = last_accepted_index.clone() - self.arange[:batch_size]
            end_indices = metadata.bonus_logits_indices - self.arange[:batch_size]
            for _ in range(metadata.max_spec_len):
                valid_flag &= accepted[indices % accepted.numel()]
                valid_flag &= indices <= end_indices
                accepted_num += valid_flag
                indices += 1

        last_accepted_index += accepted_num

        if metadata.max_spec_len > 0:
            probs = main_probs[last_accepted_index] - topk_spec_token_probs[last_accepted_index]
            probs /= probs.sum(dim=-1, keep_dim=True)
            # do sample to get forward_tokens

        self.main_sampler.revert_rejected_tokens(accepted_num, key_tokens, metadata)
        if self.main_sampler.penalty_cache is not None:
            self.main_sampler.save_token_ids(forward_tokens)


        sampler_output = SamplerOutput(
            sampled_token_ids = output_token_ids,
            logprobs_tensors = None
        )

        return sampler_output, forward_tokens, last_accepted_index, accepted_num

    def _reject_sampling(self, generators, target_probs, topk_spec_token_ids, topk_spec_token_probs) -> torch.Tensor:
        if self.topk > 0:
            draft_probs = torch.zeros_like(target_probs)
            draft_probs = self.recover_sparse_prob(draft_probs, topk_spec_token_probs, topk_spec_token_ids)
        else:
            draft_probs = topk_spec_token_probs
        recovered_probs = target_probs - draft_probs

        sampled_token_ids = random_choice(recovered_probs, generators, self.main_sampler.sampler_preparing_stream)
        return sampled_token_ids

    def recover_sparse_prob(self, recovered_prob: torch.Tensor, prob: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        batch_size, idx_size = prob.shape
        i_indices = self.arange[:batch_size].unsqueeze(1).expand(-1, idx_size)
        j_indices = idx

        recovered_prob[i_indices.flatten(), j_indices.flatten()] = prob.flatten()
        return recovered_prob

    def recover_prob_topk(self, prob: torch.Tensor, idx: torch.Tensor, vocab_size: int, topk: int) -> torch.Tensor:
        prob = prob[:, -topk:]
        idx = idx[:, -topk:]

        recovered_prob = torch.zeros((prob.shape[0], vocab_size), device=prob.device)
        return self.recover_sparse_prob(recovered_prob, prob, idx)