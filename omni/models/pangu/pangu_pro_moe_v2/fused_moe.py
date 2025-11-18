# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from the vllm-ascend project to reuse its model components
#  for omni-infer integration.
# Adapted from vllm/tests/kernels/test_moe.py

from typing import Callable, Optional

import torch
import torch_npu

from vllm.logger import init_logger
from vllm.distributed import (get_dp_group, get_ep_group,
                              get_tensor_model_parallel_world_size)
# from vllm.model_executor.layers.fused_moe.layer import UnquantizedFusedMoEMethod
# from vllm.model_executor.layers.fused_moe.layer import FusedMoE
from vllm.model_executor.layers.quantization.base_config import (QuantizationConfig, QuantizeMethodBase)
from typing import Callable, Optional, Union
from vllm.config import ParallelConfig, get_current_vllm_config
from vllm.model_executor.layers.fused_moe.layer import (
    UnquantizedFusedMoEMethod, FusedMoE, FusedMoEMethodBase,
    FusedMoEParallelConfig, MoEConfig, determine_expert_map)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.attention.layer import Attention
from vllm.model_executor.layers.fused_moe.layer import UnquantizedFusedMoEMethod
logger = init_logger(__name__)

PANGU_DEBUG = False
def debug_data(data, prefix=None, rank=0):
    if not PANGU_DEBUG:
        return
    if isinstance(data, torch.Tensor):
        suffix = f"{data} {data.dtype} {data.shape} {data.float().sum()}"
    elif isinstance(data, list):
        suffix = f"{data}"
    elif isinstance(data, int):
        suffix = f"{data}"
    elif isinstance(data, str):
        suffix = f"{data}"
    else:
        suffix = f"{data}" 
    local_rank = torch.distributed.get_rank()
    if rank == -1 or rank == local_rank:
        frame = inspect.stack()[1]
        data_name = frame.code_context[0].split('(')[1].split(',')[0]
        print(f"rank:{local_rank} file:{frame.filename} line:{frame.lineno} prefix:{prefix} {data_name} {suffix}",
              flush=True)


def fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    expert_map: torch.Tensor = None,
    apply_router_weight_on_input: bool = False,
    max_num_tokens: Optional[int] = None,
) -> torch.Tensor:
    """
    Fused experts with top-k routing.

    Args:
        hidden_states: Hidden states of shape (num_tokens, hidden_size).
        w1: Expert weights1 of shape (num_experts, intermediate_size * 2, hidden_size).
        w2: Expert weights2 of shape (num_experts, hidden_size, intermediate_size).
        topk_weights: Routing weights of shape (num_tokens, top_k).
        topk_ids: Selected expert IDs of shape (num_tokens, top_k).
        top_k: Number of experts to select.
        expert_map: Expert mapping of shape (num_experts,).

    Returns:
        hidden_states: Hidden states after routing.
    """
    """
    # Check constraints.
    assert hidden_states.shape[1] == w1.shape[2], "Hidden size mismatch"
    assert topk_weights.shape == topk_ids.shape, "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    """

    original_shape = hidden_states.shape

    num_tokens = hidden_states.shape[:-1].numel()
    num_experts = w1.shape[0]
    dtype = hidden_states.dtype
    device = hidden_states.device

    ep_size = get_ep_group().world_size
    n_total_expert = num_experts * ep_size
    local_group_start = get_ep_group().rank_in_group * num_experts
    local_group_end = (get_ep_group().rank_in_group + 1) * num_experts
    expert_range = [local_group_start, local_group_end]

    if apply_router_weight_on_input:
        assert (topk_weights.dim() == 2), "`topk_weights` should be in shape (num_tokens, topk)"
        _, topk = topk_weights.shape
        assert (topk == 1), "Only support topk=1 when `apply_router_weight_on_input` is True"
        hidden_states = hidden_states * topk_weights.to(hidden_states.dtype)
    
    debug_data(expert_map, f"expert_map")
    if expert_map is not None:
        # Generate token indices and flatten
        token_indices = (torch.arange(num_tokens,
                                      device=device,
                                      dtype=torch.int64).unsqueeze(1).expand(
                                          -1, top_k).reshape(-1))

        # Flatten token-to-expert mappings and map to local experts
        weights_flat = topk_weights.view(-1)
        experts_flat = topk_ids.view(-1)
        local_experts_flat = expert_map[experts_flat]

        # Filter valid token-expert pairs
        mask = local_experts_flat != -1
        filtered_weights = torch.where(
            mask, weights_flat, 0).to(dtype)
        filtered_experts = torch.where(
            mask, local_experts_flat,
            torch.full_like(local_experts_flat,
                            num_experts)).to(topk_ids.dtype)

        # Sort by local expert IDs
        sort_indices = torch.argsort(filtered_experts.float())
        sorted_token_indices = token_indices[sort_indices]
        sorted_weights = filtered_weights[sort_indices]

        # Compute token counts with minlength of num_experts
        # This is equivalent to but faster than: torch.bincount(filtered_experts, minlength=num_experts)[:-1]
        token_counts = torch.zeros(num_experts + 1,
                                   device=device,
                                   dtype=torch.int64)
        ones = torch.ones_like(filtered_experts, dtype=torch.int64)
        token_counts.scatter_add_(0, filtered_experts.to(torch.int64), ones)
        token_counts = token_counts[:num_experts]
        expert_token_count = token_counts # torch.cumsum(token_counts, dim=0, dtype=torch.int64)

        # Rearrange hidden_states
        sorted_hidden_states = hidden_states[sorted_token_indices]
    else:
        sorted_hidden_states, expanded_row_idx, expert_token_count, _ = torch_npu.npu_moe_init_routing_v2(
            hidden_states,
            topk_ids,
            scale=None,
            active_num=topk_ids.numel(),
            expert_capacity=-1,
            expert_num=n_total_expert,
            drop_pad_mode=0,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            quant_mode=-1,
            active_expert_range=expert_range,
            row_idx_type=0,
        )

    debug_data(sorted_hidden_states, f"sorted_hidden_states")
    # debug_data(expanded_row_idx, f"expanded_row_idx")
    debug_data(expert_token_count, f"expert_token_count")



    gate_up_out = torch_npu.npu_grouped_matmul(
        x=[sorted_hidden_states],
        weight=[w1.transpose(1, 2)],
        split_item=2,
        group_list_type=1, # 0, # 0:cusum 1:count
        group_type=0,
        group_list=expert_token_count,
    )[0]
    debug_data(gate_up_out, f"gate_up_out")
    gate_up_out = torch_npu.npu_swiglu(gate_up_out)
    debug_data(gate_up_out, f"gate_up_out_after_swi")
    down_out = torch_npu.npu_grouped_matmul(
        x=[gate_up_out],
        weight=[w2.transpose(1, 2)],
        split_item=2,
        group_list_type=1,
        group_type=0,
        group_list=expert_token_count,
    )[0]
    debug_data(down_out, f"down_out")
    if expert_map is not None:
        weighted_down_out = down_out * sorted_weights.unsqueeze(1)

        final_hidden_states = torch.zeros(*original_shape,
                                          device=hidden_states.device,
                                          dtype=dtype)

        # npu_grouped_matmul output random values at [num_valid_tokens:, ...]
        # This created multiple NaN and index_add_ will mix them up which harms accuracy
        # remove this mask and filter after it being fixed
        num_valid_tokens = mask.sum()
        valid_token_mask = (torch.arange(
            0, sorted_token_indices.shape[0], device=device).unsqueeze(1) <
                            num_valid_tokens)
        valid_output = torch.where(
            valid_token_mask, weighted_down_out,
            0).to(dtype)
        final_hidden_states.index_add_(0, sorted_token_indices, valid_output)
    else:
        scales = (torch.ones_like(topk_weights)
                  if apply_router_weight_on_input else topk_weights)
        final_hidden_states = torch_npu.npu_moe_finalize_routing(
            down_out,
            skip1=None,
            skip2=None,
            bias=None,
            scales=scales,
            expanded_src_to_dst_row=expanded_row_idx,
            export_for_source_row=topk_ids,
            drop_pad_mode=2
        )
    group_list_type = 1
    return final_hidden_states, expert_token_count, group_list_type


def native_grouped_topk(
    topk_weights: torch.Tensor,
    num_expert_group: Optional[int],
    topk_group: Optional[int],
):
    topk_group = 0 if topk_group is None else topk_group
    num_expert_group = 0 if num_expert_group is None else num_expert_group

    num_token = topk_weights.shape[0]
    grouped_weights = topk_weights.view(num_token, num_expert_group, -1).max(dim=-1).values
    topk_group_indices = torch.topk(grouped_weights.to(torch.float32),
                                    k=topk_group,
                                    dim=-1,
                                    sorted=False)[1]
    topk_group_mask = torch.zeros_like(grouped_weights)
    topk_group_mask.scatter_(1, topk_group_indices, 1)
    topk_weight_mask = (topk_group_mask.unsqueeze(-1).expand(
        num_token, num_expert_group,
        topk_weights.shape[-1] // num_expert_group).reshape(num_token, -1))
    topk_weights = topk_weights.masked_fill(~topk_weight_mask.bool(), 0.0)

    return topk_weights

def select_experts(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    top_k: int,
    use_grouped_topk: bool,
    renormalize: bool,
    topk_group: Optional[int] = None,
    num_expert_group: Optional[int] = None,
    scaling_factor: Optional[float] = None,
    custom_routing_function: Optional[Callable] = None,
    scoring_func: str = "softmax",
    e_score_correction_bias: Optional[torch.Tensor] = None,
    global_num_experts: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Select top-k experts based on router logits.

    Args:
        hidden_states: Hidden states of shape (num_tokens, hidden_size).
        router_logits: Router logits of shape (num_tokens, num_experts).
        top_k: Number of experts to select.
        use_grouped_topk: Whether to group experts before selecting top-k.
        renormalize: Whether to renormalize the routing weights.
        topk_group: Number of expert groups to select from.
        num_expert_group: Number of experts in each group.
        custom_routing_function: Custom routing function.
        scoring_func: Scoring function to use.
        e_score_correction_bias: Correction bias to apply to expert scores.

    Returns:
        topk_weights: Routing weights of shape (num_tokens, top_k).
        topk_ids: Selected expert IDs of shape (num_tokens, top_k).

    Raises:
        ValueError: If an unsupported scoring function is provided.
    """

    def _renormalize_topk_weights(
        topk_weights: torch.Tensor,
        renormalize: bool,
    ):
        if renormalize:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1,
                                                           keepdim=True) + 1e-20)
        return topk_weights

    if scoring_func == "softmax":
        # vLLM use dtype float here
        if not use_grouped_topk and custom_routing_function is None:
            topk_weights, topk_ids, _ = torch_npu.npu_moe_gating_top_k_softmax(
                x=router_logits, finished=None, k=top_k)
            topk_weights = _renormalize_topk_weights(topk_weights, renormalize)
            return topk_weights, topk_ids

        topk_weights = router_logits.softmax(dim=-1)
    elif scoring_func == "sigmoid":
        topk_weights, topk_ids, _ = torch_npu.npu_moe_gating_top_k(
                router_logits,
                k=top_k,  # topk当前写8
                bias=e_score_correction_bias.to(torch.bfloat16),
                k_group=1,  # fix: 4
                group_count=1,  # fix 8
                group_select_mode=1,  # 0: group中的最大; 1: topk2.sum(fix)
                renorm=0,  # 0: softmax->topk(fix); 1: topk->softmax
                norm_type=1,  # 0: softmax; 1: sigmoid(fix)
                routed_scaling_factor=scaling_factor,
                eps=float(1e-20),
            )
        return topk_weights, topk_ids
    else:
        raise ValueError(f"Unsupported scoring function: {scoring_func}")

    if use_grouped_topk:
        assert topk_group is not None
        assert num_expert_group is not None

        if e_score_correction_bias is not None:
            # Store original scores before applying correction bias. We use biased
            # scores for expert selection but original scores for routing weights
            original_weights = topk_weights
            topk_weights = topk_weights + e_score_correction_bias.unsqueeze(0)

        # will change to npu_group_topk when the latest CANN and NNAL is available
        topk_weights = native_grouped_topk(topk_weights, num_expert_group,
                                           topk_group)
        # bfloat16 is not supported in torch.topk with ge graph.
        if e_score_correction_bias is not None:
            topk_ids = torch.topk(topk_weights.to(torch.float32),
                                  k=top_k,
                                  dim=-1,
                                  sorted=False)[1]
            # Use original unbiased scores for the routing weights
            topk_weights = original_weights.gather(1, topk_ids)
        else:
            topk_weights, topk_ids = torch.topk(topk_weights.to(torch.float32),
                                                k=top_k,
                                                dim=-1,
                                                sorted=False)
        topk_ids = topk_ids.to(torch.int32)
        topk_weights = _renormalize_topk_weights(topk_weights, renormalize)
        return topk_weights, topk_ids

    if custom_routing_function is not None:
        topk_weights, topk_ids = custom_routing_function(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=top_k,
            renormalize=renormalize,
            global_num_experts=global_num_experts,
        )
        # Required by npu_moe_init_routing
        topk_ids = topk_ids.to(torch.int32)
        return topk_weights, topk_ids

    if scoring_func == "sigmoid" and not use_grouped_topk:
        if e_score_correction_bias is not None:
            topk_weights_for_routing = topk_weights + e_score_correction_bias
            _, topk_ids = torch.topk(topk_weights_for_routing, k=top_k, dim=1)
            topk_weights = torch.gather(topk_weights, dim=1, index=topk_ids).type_as(router_logits)
        else:
            topk_weights, topk_ids = torch.topk(topk_weights, k=top_k, dim=1)
    else:
        topk_weights, topk_ids = topk_weights.topk(top_k, dim=-1)

    topk_weights = topk_weights.to(hidden_states.dtype)

    # Required by npu_moe_init_routing
    topk_ids = topk_ids.to(torch.int32)

    topk_weights = _renormalize_topk_weights(topk_weights, renormalize)

    if scaling_factor is not None:
        topk_weights = topk_weights * scaling_factor

    return topk_weights, topk_ids

# This function will be patched to UnquantizedFusedMoEMethod.forward_oot
def UnquantizedFusedMoEMethod_apply(
    self,
    layer: torch.nn.Module,
    x: torch.Tensor,
    router_logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
    use_grouped_topk: bool = False,
    topk_group: Optional[int] = None,
    num_expert_group: Optional[int] = None,
    scaling_factor: Optional[float] = None,
    global_num_experts: int = -1,
    expert_map: Optional[torch.Tensor] = None,
    custom_routing_function: Optional[Callable] = None,
    scoring_func: str = "softmax",
    e_score_correction_bias: Optional[torch.Tensor] = None,
    apply_router_weight_on_input: bool = False,
    activation: str = "silu",
) -> torch.Tensor:
    return self.forward(
        x=x,
        layer=layer,
        router_logits=router_logits,
        top_k=top_k,
        renormalize=renormalize,
        use_grouped_topk=use_grouped_topk,
        topk_group=topk_group,
        num_expert_group=num_expert_group,
        # patch for pangu 72Bv2: need a scaling_factor for router experts
        scaling_factor=scaling_factor,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        custom_routing_function=custom_routing_function,
        scoring_func=scoring_func,
        e_score_correction_bias=e_score_correction_bias,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input)


def forward_oot(
    self,
    layer: torch.nn.Module,
    x: torch.Tensor,
    use_grouped_topk: bool,
    top_k: int,
    router_logits: torch.Tensor,
    renormalize: bool,
    topk_group: Optional[int] = None,
    num_expert_group: Optional[int] = None,
    scaling_factor: Optional[float] = None,
    custom_routing_function: Optional[Callable] = None,
    scoring_func: str = "softmax",
    e_score_correction_bias: Optional[torch.Tensor] = None,
    global_num_experts: Optional[int] = None,
    expert_map: Optional[torch.Tensor] = None,
    apply_router_weight_on_input: bool = False,
    activation: str = "silu",
) -> torch.Tensor:
    # print("scaling_factor_test", scaling_factor)
    topk_weights, topk_ids = select_experts(
        hidden_states=x,
        router_logits=router_logits,
        top_k=top_k,
        use_grouped_topk=use_grouped_topk,
        renormalize=renormalize,
        topk_group=topk_group,
        num_expert_group=num_expert_group,
        scaling_factor=scaling_factor,
        custom_routing_function=custom_routing_function,
        scoring_func=scoring_func,
        e_score_correction_bias=e_score_correction_bias,
        global_num_experts=global_num_experts,
    )
    assert global_num_experts is not None

    result = fused_experts(
        hidden_states=x,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        top_k=top_k,
        expert_map=expert_map, # expert_map, # use moe routing op  !!!!!!!!!!!!!!!!!
        apply_router_weight_on_input=apply_router_weight_on_input,
        max_num_tokens=None)

    return result


from omni.models.config_loader.loader import model_extra_config
UNQUANT_MODE = 0
STATIC_QUANT_MODE = 1
DYNAMIC_QUANT_MODE = 2
import os
from vllm.distributed import get_world_group, get_pp_group, get_ep_group, get_tp_group
from vllm.platforms import current_platform
MOE_DP_CHUNK_SIZE = 256


def FusedMoE__init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        params_dtype: Optional[torch.dtype] = None,
        reduce_results: bool = False,
        renormalize: bool = True,
        use_grouped_topk: bool = False,
        num_expert_group: Optional[int] = None,
        topk_group: Optional[int] = None,
        quant_config: Optional[QuantizationConfig] = None,
        # patch for pangu 72Bv2: need a scaling_factor for router experts
        scaling_factor: Optional[float] = None,
        tp_size: Optional[int] = None,
        ep_size: Optional[int] = None,
        dp_size: Optional[int] = None,
        prefix: str = "",
        custom_routing_function: Optional[Callable] = None,
        scoring_func: str = "softmax",
        e_score_correction_bias: Optional[torch.Tensor] = None,
        apply_router_weight_on_input: bool = False,
        activation: str = "silu",
        first_k_dense_replace: int = 3,
        **kwargs
):
    super(FusedMoE, self).__init__()
    if params_dtype is None:
        params_dtype = torch.get_default_dtype()
    self.params_dtype = params_dtype

    vllm_config = get_current_vllm_config()
    self.moe_parallel_config: FusedMoEParallelConfig = (
        FusedMoEParallelConfig.make(
            tp_size_=(tp_size if tp_size is not None else
                        get_tensor_model_parallel_world_size()),
            dp_size_=(dp_size if dp_size is not None else
                        get_dp_group().world_size),
            vllm_parallel_config=vllm_config.parallel_config))

    self.global_num_experts = num_experts

    # For smuggling this layer into the fused moe custom op
    self.use_direct_call = self.dp_size == 1
    if not self.use_direct_call:
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError("Duplicate layer name: {}".format(prefix))
        compilation_config.static_forward_context[prefix] = self
        self.layer_name = prefix


    # print("self.use_ep", self.use_ep)
    # Determine expert maps
    if self.use_ep:
        self.local_num_experts, self.expert_map = determine_expert_map(
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            global_num_experts=self.global_num_experts)
        # print("self.expert_map", self.expert_map)
    else:
        self.local_num_experts, self.expert_map = (self.global_num_experts,
                                                    None)

    self.top_k = top_k

    check(intermediate_size % self.tp_size == 0)
    self.hidden_size = hidden_size
    self.intermediate_size_per_partition = intermediate_size // self.tp_size
    self.reduce_results = reduce_results
    self.renormalize = renormalize
    self.use_grouped_topk = use_grouped_topk
    if self.use_grouped_topk:
        check(num_expert_group is not None and topk_group is not None)
    self.num_expert_group = num_expert_group
    self.topk_group = topk_group
    # patch for pangu 72Bv2: need a scaling_factor for router experts
    self.scaling_factor = scaling_factor
    self.custom_routing_function = custom_routing_function
    self.scoring_func = scoring_func
    self.e_score_correction_bias = e_score_correction_bias
    self.apply_router_weight_on_input = apply_router_weight_on_input
    self.activation = activation

    # Only support float8 for now.
    quant_dtype = params_dtype


    moe = MoEConfig(
        num_experts=self.global_num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden_size,
        num_local_experts=self.local_num_experts,
        moe_parallel_config=self.moe_parallel_config,
        in_dtype=params_dtype,
        # quant_dtype=quant_dtype,
        max_num_tokens=None,
    )
    self.moe_config = moe
    self.quant_config = quant_config

    # Note: get_quant_method will look at the layer's local_num_experts
    # for heuristic purposes, so it must be initialized first.
    quant_method: Optional[QuantizeMethodBase] = None
    quant_method = (UnquantizedFusedMoEMethod(moe) if quant_config is None
                    else AscendCompressedTensorsW8A8Int8MoEMethod())

    check(quant_method is not None)
    check(isinstance(quant_method, FusedMoEMethodBase))
    self.quant_method = quant_method

    moe_quant_params = {
        "num_experts": self.local_num_experts,
        "hidden_size": hidden_size,
        "intermediate_size_per_partition":
        self.intermediate_size_per_partition,
        "params_dtype": params_dtype,
        "weight_loader": self.weight_loader,
    }
    self.quant_method.create_weights(layer=self, **moe_quant_params)


import inspect
def check(judge, prefix=None):
    if not judge:
        frame = inspect.stack()[1]
        raise RuntimeError(f"file:{frame.filename} line:{frame.lineno} prefix:{prefix}")

def FusedMoE_forward_impl(self, hidden_states: torch.Tensor,
                     router_logits: torch.Tensor):
    check(self.quant_method is not None)
    # if (self.moe_parallel_config.use_pplx_kernels
    #         or self.moe_parallel_config.use_deepep_ll_kernels):
    #     return self.forward_impl_chunked(hidden_states, router_logits)

    do_naive_dispatch_combine: bool = (
        self.dp_size > 1
        and not self.moe_parallel_config.use_deepep_ht_kernels)
    if do_naive_dispatch_combine:
        hidden_states, router_logits = get_ep_group().dispatch(
            hidden_states, router_logits)

    # Matrix multiply.
    final_hidden_states = self.quant_method.apply(
        layer=self,
        x=hidden_states,
        router_logits=router_logits,
        top_k=self.top_k,
        renormalize=self.renormalize,
        use_grouped_topk=self.use_grouped_topk,
        global_num_experts=self.global_num_experts,
        expert_map=self.expert_map,
        topk_group=self.topk_group,
        num_expert_group=self.num_expert_group,
        # patch for pangu 72Bv2: need a scaling_factor for router experts
        scaling_factor=self.scaling_factor,
        custom_routing_function=self.custom_routing_function,
        scoring_func=self.scoring_func,
        e_score_correction_bias=self.e_score_correction_bias,
        activation=self.activation,
        apply_router_weight_on_input=self.apply_router_weight_on_input,
    )

    if do_naive_dispatch_combine:
        final_hidden_states = get_ep_group().combine(final_hidden_states)

    if self.reduce_results and (self.tp_size > 1 or self.ep_size > 1):
        # Default set to False. (May have to add shared expert outputs.
        final_hidden_states = self.maybe_all_reduce_tensor_model_parallel(
            final_hidden_states)

    return final_hidden_states


def Attention_forward(
    self,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    # For some alternate attention backends like MLA the attention output
    # shape does not match the query shape, so we optionally let the model
    # definition specify the output tensor shape.
    output_shape: Optional[torch.Size] = None,
    # patch for pangu 72Bv2 with attention sink
    sink_query: Optional[torch.Tensor] = None,
    sink_key: Optional[torch.Tensor] = None,
    sink_value: Optional[torch.Tensor] = None,
    v_head_size: Optional[int] = None,
) -> torch.Tensor:
    """
    The KV cache is stored inside this class and is accessed via
    `self.kv_cache`.

    Attention metadata (`attn_metadata`) is set using a context manager in
    the model runner's `execute_model` method. It is accessed via forward
    context using
    `vllm.forward_context.get_forward_context().attn_metadata`.
    """
    if self.calculate_kv_scales:
        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata.enable_kv_scales_calculation:
            self.calc_kv_scales(query, key, value)
    # print("self.use_output_test", self.use_output)   #true
    if self.use_output:
        output_shape = (output_shape
                        if output_shape is not None else query.shape)
        output = torch.empty(output_shape,
                                dtype=query.dtype,
                                device=query.device)
        hidden_size = output_shape[-1]
        forward_context: ForwardContext = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        # We skip reshaping query, key and value tensors for the MLA
        # backend since these tensors have different semantics and are
        # processed differently.
        if not self.use_mla:
            # Reshape the query, key, and value tensors.
            # NOTE(woosuk): We do this outside the custom op to minimize the
            # CPU overheads from the non-CUDA-graph regions.
            query = query.view(-1, self.num_heads, self.head_size)
            # patch for pangu 72Bv2: v head size is different from q and k
            if v_head_size is None:
                v_head_size = hidden_size // self.num_heads
            output = output.view(-1, self.num_heads, v_head_size)
            if key is not None:
                key = key.view(-1, self.num_kv_heads, self.head_size)
            if value is not None:
                # patch for pangu 72Bv2: v head size is different from q and k
                value = value.view(-1, self.num_kv_heads, value.shape[-1] // self.num_kv_heads)
        if self.use_direct_call:
            if isinstance(attn_metadata, dict):
                attn_metadata = attn_metadata[self.layer_name]
            self_kv_cache = self.kv_cache[forward_context.virtual_engine]
            self.impl.forward(self,
                                query,
                                key,
                                value,
                                self_kv_cache,
                                attn_metadata,
                                output=output,
                                # patch for pangu 72Bv2 with attention sink
                                **(dict(sink_query=sink_query,
                                sink_key=sink_key,
                                sink_value=sink_value,
                                v_head_size=v_head_size) if sink_query is not None else {}))
        else:
            torch.ops.vllm.unified_attention_with_output(
                query, key, value, output, self.layer_name)
        return output.view(-1, hidden_size)
    else:
        if self.use_direct_call:
            forward_context = get_forward_context()
            attn_metadata = forward_context.attn_metadata
            if isinstance(attn_metadata, dict):
                attn_metadata = attn_metadata[self.layer_name]
            self_kv_cache = self.kv_cache[forward_context.virtual_engine]
            return self.impl.forward(self, query, key, value,
                                        self_kv_cache, attn_metadata)
        else:
            return torch.ops.vllm.unified_attention(
                query, key, value, self.layer_name)

def _load_per_channel_weight_scale(self, expert_data: torch.Tensor,
                                    shard_dim: int, shard_id: str,
                                    loaded_weight: torch.tensor,
                                    tp_rank: int):
    # adapt loaded_weight shape
    loaded_weight = loaded_weight.squeeze(-1)
    # adapt end
    # for per channel weight quantization
    if shard_id == "w2":
        expert_data.copy_(loaded_weight)
    elif shard_id in ("w1", "w3"):
        self._load_w13(shard_id=shard_id,
                        shard_dim=shard_dim,
                        loaded_weight=loaded_weight,
                        expert_data=expert_data,
                        tp_rank=tp_rank)

from vllm.platforms import current_platform
from vllm.model_executor.utils import set_weight_attrs
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import CompressedTensorsMoEMethod
from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
SEQ_SPLIT_LENGTH = 4096
torch.npu.config.allow_internal_format = True


class AscendCompressedTensorsW8A8Int8MoEMethod(CompressedTensorsMoEMethod):

    def __init__(self):
        self.warm_up = True
        self.n_routed_experts = None
        self.smooth_scale = None

    def create_weights(
            self,
            layer: torch.nn.Module,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
    ) -> None:
        # Fused gate_up_proj (column parallel)
        w13_weight = torch.nn.Parameter(torch.empty(num_experts,
                                                    2 * intermediate_size_per_partition,
                                                    hidden_size,
                                                    dtype=torch.int8),
                                        requires_grad=False)
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        # down_proj (row parallel)
        w2_weight = torch.nn.Parameter(torch.empty(num_experts,
                                                   hidden_size,
                                                   intermediate_size_per_partition,
                                                   dtype=torch.int8),
                                       requires_grad=False)
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.CHANNEL.value})

        w13_scale = torch.nn.Parameter(torch.ones(num_experts,
                                                  2 * intermediate_size_per_partition,
                                                  dtype=torch.float32
                                                  if params_dtype == torch.float16 else torch.bfloat16),
                                       requires_grad=False)
        w13_offset = torch.nn.Parameter(torch.zeros(num_experts,
                                                    2 * intermediate_size_per_partition,
                                                    dtype=torch.float32
                                                    if params_dtype == torch.float16 else torch.bfloat16),
                                        requires_grad=False)
        layer.register_parameter("w13_weight_scale", w13_scale)
        layer.register_parameter("w13_weight_offset", w13_offset)
        set_weight_attrs(w13_scale, extra_weight_attrs)
        set_weight_attrs(w13_offset, extra_weight_attrs)


        w2_scale = torch.nn.Parameter(torch.ones(num_experts,
                                                 hidden_size,
                                                 dtype=torch.float32
                                                 if params_dtype == torch.float16 else torch.bfloat16),
                                      requires_grad=False)
        w2_offset = torch.nn.Parameter(torch.zeros(num_experts,
                                                   hidden_size,
                                                   dtype=torch.float32
                                                   if params_dtype == torch.float16 else torch.bfloat16),
                                       requires_grad=False)
        layer.register_parameter("w2_weight_scale", w2_scale)
        layer.register_parameter("w2_weight_offset", w2_offset)
        set_weight_attrs(w2_scale, extra_weight_attrs)
        set_weight_attrs(w2_offset, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.w13_weight = torch.nn.Parameter(layer.w13_weight.transpose(1, 2).contiguous(), requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(layer.w2_weight.transpose(1, 2).contiguous(), requires_grad=False)
        if model_extra_config.operator_opt_config.gmm_nz:
            layer.w13_weight.data = torch_npu.npu_format_cast(layer.w13_weight, 29)
            layer.w2_weight.data = torch_npu.npu_format_cast(layer.w2_weight, 29)
        if os.getenv('ROLE', None)=='prefill':
            layer.w2_weight_scale = torch.nn.Parameter(layer.w2_weight_scale.to(torch.bfloat16), requires_grad=False)
        elif not model_extra_config.operator_opt_config.cast_w2_scale_f32:
            layer.w2_weight_scale = torch.nn.Parameter(layer.w2_weight_scale.to(torch.float32), requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(layer.w13_weight_scale.to(torch.float32), requires_grad=False)
        self.n_routed_experts = len(layer.w13_weight)
        self.local_expert_indices_offset = (
                get_ep_group().rank_in_group * self.n_routed_experts
        )
        self.local_expert_indices = [
            self.local_expert_indices_offset + i for i in range(self.n_routed_experts)
        ]
        self.smooth_scale = torch.ones((self.n_routed_experts, layer.w13_weight_scale.shape[-1] // 2),
                                       dtype=torch.float32, device=current_platform.device_type)
        torch._dynamo.mark_static(self.smooth_scale)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        renormalize: bool,
        use_grouped_topk: bool = False,
        topk_group: Optional[int] = None,
        num_expert_group: Optional[int] = None,
        scaling_factor: Optional[float] = None,
        global_num_experts: int = -1,
        expert_map: Optional[torch.Tensor] = None,
        custom_routing_function: Optional[Callable] = None,
        scoring_func: str = "softmax",
        e_score_correction_bias: Optional[torch.Tensor] = None,
        apply_router_weight_on_input: bool = False,
        activation: str = "silu",
    ) -> torch.Tensor:
        # print("scaling_factor_test", scaling_factor)
        topk_weights, topk_ids = select_experts(
            hidden_states=x,
            router_logits=router_logits,
            top_k=top_k,
            use_grouped_topk=use_grouped_topk,
            renormalize=renormalize,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            scaling_factor=scaling_factor,
            custom_routing_function=custom_routing_function,
            scoring_func=scoring_func,
            e_score_correction_bias=e_score_correction_bias,
            global_num_experts=global_num_experts,
        )
        assert global_num_experts is not None

        result = fused_experts_w8a8(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            top_k=top_k,
            expert_map=expert_map, # expert_map, # use moe routing op  !!!!!!!!!!!!!!!!!
            apply_router_weight_on_input=apply_router_weight_on_input,
            max_num_tokens=None)

        return result


def fused_experts_w8a8(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    expert_map: torch.Tensor = None,
    apply_router_weight_on_input: bool = False,
    max_num_tokens: Optional[int] = None,
) -> torch.Tensor:
    """
    Fused experts with top-k routing.

    Args:
        hidden_states: Hidden states of shape (num_tokens, hidden_size).
        w1: Expert weights1 of shape (num_experts, intermediate_size * 2, hidden_size).
        w2: Expert weights2 of shape (num_experts, hidden_size, intermediate_size).
        topk_weights: Routing weights of shape (num_tokens, top_k).
        topk_ids: Selected expert IDs of shape (num_tokens, top_k).
        top_k: Number of experts to select.
        expert_map: Expert mapping of shape (num_experts,).

    Returns:
        hidden_states: Hidden states after routing.
    """
    """
    # Check constraints.
    assert hidden_states.shape[1] == w1.shape[2], "Hidden size mismatch"
    assert topk_weights.shape == topk_ids.shape, "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    """

    original_shape = hidden_states.shape

    num_tokens = hidden_states.shape[:-1].numel()
    num_experts = w1.shape[0]
    dtype = hidden_states.dtype
    # print(f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!{dtype}")
    device = hidden_states.device

    ep_size = get_ep_group().world_size
    n_total_expert = num_experts * ep_size
    local_group_start = get_ep_group().rank_in_group * num_experts
    local_group_end = (get_ep_group().rank_in_group + 1) * num_experts
    expert_range = [local_group_start, local_group_end]


    
    debug_data(expert_map, f"expert_map")
      
    # Generate token indices and flatten
    token_indices = (torch.arange(num_tokens,
                                    device=device,
                                    dtype=torch.int64).unsqueeze(1).expand(
                                        -1, top_k).reshape(-1))

    # Flatten token-to-expert mappings and map to local experts
    weights_flat = topk_weights.view(-1)
    experts_flat = topk_ids.view(-1)
    local_experts_flat = expert_map[experts_flat]

    # Filter valid token-expert pairs
    mask = local_experts_flat != -1
    filtered_weights = torch.where(
        mask, weights_flat, 0).to(dtype)
    filtered_experts = torch.where(
        mask, local_experts_flat,
        torch.full_like(local_experts_flat,
                        num_experts)).to(topk_ids.dtype)

    # Sort by local expert IDs
    sort_indices = torch.argsort(filtered_experts.float())
    sorted_token_indices = token_indices[sort_indices]
    sorted_weights = filtered_weights[sort_indices]

    # Compute token counts with minlength of num_experts
    # This is equivalent to but faster than: torch.bincount(filtered_experts, minlength=num_experts)[:-1]
    token_counts = torch.zeros(num_experts + 1,
                                device=device,
                                dtype=torch.int64)
    ones = torch.ones_like(filtered_experts, dtype=torch.int64)
    token_counts.scatter_add_(0, filtered_experts.to(torch.int64), ones)
    token_counts = token_counts[:num_experts]
    expert_token_count = token_counts # torch.cumsum(token_counts, dim=0, dtype=torch.int64)

    # Rearrange hidden_states
    sorted_hidden_states = hidden_states[sorted_token_indices]


    debug_data(sorted_hidden_states, f"sorted_hidden_states")
    # debug_data(expanded_row_idx, f"expanded_row_idx")
    debug_data(expert_token_count, f"expert_token_count")

    sorted_hidden_states, pertoken_scale = torch_npu.npu_dynamic_quant(sorted_hidden_states)

    gate_up_out = torch_npu.npu_grouped_matmul(
        x=[sorted_hidden_states],
        weight=[w1],
        bias=None,
        split_item=3,
        output_dtype=torch.int32,
        group_list_type=1, # 0, # 0:cusum 1:count
        group_type=0,
        group_list=expert_token_count,
    )[0]
    debug_data(gate_up_out, f"gate_up_out")
    # gate_up_out = torch_npu.npu_swiglu(gate_up_out)
    n_routed_experts = len(w1)
    scale_2 = torch.ones((n_routed_experts, w1_scale.shape[-1] // 2), dtype=torch.float32,
                            device=current_platform.device_type)
    gate_up_out, pertoken_scale = torch_npu.npu_dequant_swiglu_quant(gate_up_out,
                                                                    weight_scale=w1_scale,
                                                                    activation_scale=pertoken_scale,
                                                                    bias=None, quant_scale=scale_2,
                                                                    quant_offset=None,
                                                                    group_index=expert_token_count,
                                                                    activate_left=True, quant_mode=1)
    debug_data(gate_up_out, f"gate_up_out_after_swi")
    # print(w2_scale[0].dtype)
    w2_scale = w2_scale.to(torch.bfloat16)
    down_out = torch_npu.npu_grouped_matmul(
        x=[gate_up_out],
        weight=[w2],
        scale=[w2_scale],
        per_token_scale=[pertoken_scale],
        bias=None,
        split_item=3,
        output_dtype=dtype,
        group_list_type=1,
        group_type=0,
        group_list=expert_token_count,
    )[0]
    debug_data(down_out, f"down_out")

    weighted_down_out = down_out * sorted_weights.unsqueeze(1)

    final_hidden_states = torch.zeros(*original_shape,
                                        device=hidden_states.device,
                                        dtype=dtype)

    # npu_grouped_matmul output random values at [num_valid_tokens:, ...]
    # This created multiple NaN and index_add_ will mix them up which harms accuracy
    # remove this mask and filter after it being fixed
    num_valid_tokens = mask.sum()
    valid_token_mask = (torch.arange(
        0, sorted_token_indices.shape[0], device=device).unsqueeze(1) <
                        num_valid_tokens)
    valid_output = torch.where(
        valid_token_mask, weighted_down_out,
        0).to(dtype)
    final_hidden_states.index_add_(0, sorted_token_indices, valid_output)

    group_list_type = 1
    return final_hidden_states, expert_token_count, group_list_type


def patch_fused_moe_ops():
    FusedMoE.__init__ = FusedMoE__init__
    FusedMoE.forward_impl = FusedMoE_forward_impl
    FusedMoE._load_per_channel_weight_scale = _load_per_channel_weight_scale
    UnquantizedFusedMoEMethod.apply = UnquantizedFusedMoEMethod_apply
    UnquantizedFusedMoEMethod.forward_oot = forward_oot
    Attention.forward = Attention_forward
    logger.info("UnquantizedFusedMoEMethod.forward_oot is replaced.")

