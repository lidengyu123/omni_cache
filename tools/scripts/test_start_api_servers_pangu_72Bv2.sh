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
# export OMNI_USE_QWEN=1

python start_api_servers.py \
        --num-servers 1 \
        --model-path /mnt/sfs_turbo/bucket-910c-6055/rrj/model/MoE_74BA15B/vllm_ascend_mtp/eighth_2550b/fix/iter_0009500/ \
        --master-ip 8.8.8.8 \
        --tp 4 \
        --master-port 35678 \
        --served-model-name PanguProMoE \
        --log-dir apiserverlog \
        --extra-args "--enforce-eager --enable-expert-parallel " \
        --gpu-util 0.6 \
        --base-api-port 9555 \
        --max-model-len 4096 \
        --no-enable-prefix-caching \
        --additional-config '{ "enable_hybrid_graph_mode": true}' # 混部模式开启enable_hybrid_graph_mode
