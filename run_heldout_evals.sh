#!/bin/bash
# 池外 held-out 贪心评测驱动（PREREG_V2.md §2.3）：逐 checkpoint × 逐题集，结果落盘 logs/heldout/<set>_<ckpt>.json
# 口径与 train89 完全一致（c4_rollout 原样：贪心 temp=0、G=1、MAX_RUNS=5/MAX_TURNS=6、同一套判分 + 查重门）。
# 注意：--n 必须显式给大（c4_rollout 默认 n=8 是 M0 冒烟值；LCB 评测曾因漏传 --n 误跑前 8 题）。
#
# 用法：bash run_heldout_evals.sh <gpu> <ckpt_name> <model_path_in_container> [set:tasks:hidden ...]
#   例：bash run_heldout_evals.sh 2 grpo_it1 /work/checkpoints/c4_grpo/iter1_merged
#   题集默认：taco（TACO-273）+ train89；APPS/合并集按需追加
set -u
GPU=${1:?gpu}; NAME=${2:?ckpt name}; MODEL=${3:?model path}; shift 3
SETS=${*:-"taco:data/c4_taco/tasks.jsonl:data/c4_taco/hidden.jsonl train89:data/c4/tasks_train.jsonl:data/c4/hidden_train.jsonl"}
REPO=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$REPO/logs/heldout"
for spec in $SETS; do
  sname=${spec%%:*}; rest=${spec#*:}; tasks=${rest%%:*}; hidden=${rest#*:}
  out=logs/heldout/${sname}_${NAME}.json
  if [ -s "$REPO/$out" ]; then echo "skip $out"; continue; fi
  echo "=== [$NAME] $sname on GPU $GPU -> $out"
  docker run --rm --gpus "\"device=$GPU\"" --security-opt seccomp=unconfined \
    -v /mnt/nas3/shared/model:/models:ro -v "$REPO":/work -w /work \
    -e HF_HUB_OFFLINE=1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
    1cat-vllm:v100-1.3.0 python c4_rollout.py --model "$MODEL" --tasks "$tasks" --hidden "$hidden" \
    --n 100000 --G 1 --temperature 0.0 --show -1 --out "$out" 2>&1 | grep -v "^INFO\|^WARNING\|it/s\]" | tail -20
done
echo "DONE $NAME"
