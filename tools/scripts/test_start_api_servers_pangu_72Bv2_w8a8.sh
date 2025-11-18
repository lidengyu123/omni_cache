# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

export GLOO_SOCKET_IFNAME=enp23s0f3
export TP_SOCKET_IFNAME=enp23s0f3
# enp67s0f5
# export GLOO_SOCKET_IFNAME=lo
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=fork
export VLLM_ENABLE_MC2=0
export USING_LCCL_COM=0
export ASCEND_LAUNCH_BLOCKING=1
export ENABLE_PREFILL_TND=1
export TORCHDYNAMO_VERBOSE=0
export OMNI_USE_PANGU=1
export HCCL_DETERMINISTIC=true
export CLOSE_MATMUL_K_SHIFT=1

python start_api_servers.py \
        --num-servers 1 \
        --model-path /mnt/sfs_turbo/bucket-910c-6055/x60083148/w8a8dynamic_1025/ \
        --master-ip 8.8.8.8 \
        --tp 4 \
        --master-port 35678 \
        --served-model-name PanguProMoE \
        --log-dir apiserverlog \
        --extra-args "--max-num-seqs 96 --enable-expert-parallel --disable-log-requests" \
        --gpu-util 0.8 \
        --base-api-port 9559 \
        --max-model-len 4096 \
        --no-enable-prefix-caching \
        --additional-config '{"graph_model_compile_config":{"level":1, "use_ge_graph_cached":false}, "enable_hybrid_graph_mode": true, "expert_parallel_size": 4, "expert_tensor_parallel_size": 1}'