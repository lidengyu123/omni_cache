# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
export GLOO_SOCKET_IFNAME=enp23s0f3
export TP_SOCKET_IFNAME=enp23s0f3
# enp67s0f5
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=fork
export VLLM_ENABLE_MC2=0
export USING_LCCL_COM=0
export ASCEND_LAUNCH_BLOCKING=1
export ENABLE_PREFILL_TND=1
export TORCHDYNAMO_VERBOSE=0
export OMNI_USE_PANGU=1
export PYTHONUNBUFFERED=1
# export TORCH_LOGS="+dynamo"
# export TORCH_LOGS=""
# unset TORCH_LOGS
# export OMNI_USE_QWEN=1
# 混部模式开启enable_hybrid_graph_mode
        # --additional-config '{ "enable_hybrid_graph_mode": true}' \
# --max-num-batched-tokens 512 
python start_api_servers.py \
        --num-servers 1 \
        --model-path /mnt/sfs_turbo/bucket-910c-6055/rrj/model/MoE_74BA15B/vllm_ascend_mtp/eighth_2550b/fix/iter_0009500/ \
        --master-ip 8.8.8.8 \
        --tp 4 \
        --master-port 35678 \
        --served-model-name PanguProMoE \
        --log-dir apiserverlog \
        --extra-args "--enable-expert-parallel --long-prefill-token-threshold 1024 " \
        --gpu-util 0.8 \
        --base-api-port 9555 \
        --max-model-len 4096 \
        --no-enable-prefix-caching \
        --additional-config '{"graph_model_compile_config":{"level":1, "use_ge_graph_cached":false}, "enable_hybrid_graph_mode": false, "expert_parallel_size": 4, "expert_tensor_parallel_size": 1}'


# EXTRA_ARGS里 把no enable chunked prefill删了，通过控制--max-num-batched-tokens和--long-prefill-token-threshold 实现chunked prefill
# EXTRA_ARGS='--max-num-batched-tokens 32768 --enforce-eager --no-enable-prefix-caching --enable-expert-parallel --disable-log-requests --max-num-seqs 16 --long-prefill-token-threshold 32768'

