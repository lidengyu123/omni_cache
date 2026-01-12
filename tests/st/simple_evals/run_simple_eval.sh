#!/bin/bash

CRTDIR=$(pwd)
host=$1
case_level=$2
DATASET="mgsm drop mmlu humaneval gpqa "
DATASET=$3
export PYTHONPATH=${CRTDIR}:$PYTHONPATH

python simple_evals.py --dataset ${DATASET} \
--served-model-name deepseek \
--url http://${host}/v1 \
--max-tokens 10240 \
--temperature 0.5 \
--num-threads 150
