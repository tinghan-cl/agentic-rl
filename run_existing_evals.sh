#!/bin/bash
# 既有 checkpoint 的 held-out-550 + train89 贪心补测（PREREG_V2.md §2.4；结果 logs/heldout/<set>_<name>.json）
# 口径与 run_heldout_evals.sh 相同（c4_rollout 贪心 temp=0、G=1、--n 100000；已存在的输出自动跳过）。
#
# 用法：bash run_existing_evals.sh <gpu> <A|B|C>
#   A：rft, grpo_it1, grpo_it3, gigpo_it0, gigpo_it1, gigpo_it3（已有 merged）
#   B：replay_R0, replay_R1, base（多轮基座）
#   C：LoRA-only 需先合并（CPU，m2_merge 到 checkpoints/_tmp_merge/<name>，评完即删，省配额）：
#      grpo_it0 → 迭代起点 c4_rft_merged；grpo_it2 → c4_grpo/iter1_merged；gigpo_it2 → c4_gigpo/iter1_merged
set -u
GPU=${1:?gpu}; GROUP=${2:?group A|B|C}
REPO=$(cd "$(dirname "$0")" && pwd)
HELD="heldout:data/heldout/tasks.jsonl:data/heldout/hidden.jsonl train89:data/c4/tasks_train.jsonl:data/c4/hidden_train.jsonl"
run_eval() { bash "$REPO/run_heldout_evals.sh" "$GPU" "$1" "$2" $HELD; }
merge_eval() {
  local name=$1 adapter=$2 base=$3 out=checkpoints/_tmp_merge/$1
  mkdir -p "$REPO/checkpoints/_tmp_merge"
  echo "=== merge $name: $adapter onto $base"
  docker run --rm -e CUDA_VISIBLE_DEVICES= -v "$REPO":/work -w /work -e HF_HUB_OFFLINE=1 \
    1cat-vllm:v100-1.3.0 python m2_merge.py "$adapter" "$out" "$base" 2>&1 | grep -v "^INFO\|^WARNING\|it/s\]" | tail -3
  run_eval "$name" "/work/$out"
  # 合并产物是 root 属主（docker 写入），宿主机 rm 会 Permission denied、残留 7.6GB/个吃配额 → 用容器删
  docker run --rm -v "$REPO":/work 1cat-vllm:v100-1.3.0 rm -rf "/work/$out"
}
cd "$REPO"
case $GROUP in
  A) run_eval rft /work/checkpoints/c4_rft_merged
     run_eval grpo_it1 /work/checkpoints/c4_grpo/iter1_merged
     run_eval grpo_it3 /work/checkpoints/c4_grpo/iter3_merged
     run_eval gigpo_it0 /work/checkpoints/c4_gigpo/iter0_merged
     run_eval gigpo_it1 /work/checkpoints/c4_gigpo/iter1_merged
     run_eval gigpo_it3 /work/checkpoints/c4_gigpo/iter3_merged ;;
  B) run_eval replay_R0 /work/checkpoints/c4_replay/iter0_R0_merged
     run_eval replay_R1 /work/checkpoints/c4_replay/iter0_R1_merged
     run_eval base /models/Qwen3-4B-Instruct-2507 ;;
  C) merge_eval grpo_it0 checkpoints/c4_grpo/iter0_lora checkpoints/c4_rft_merged
     merge_eval grpo_it2 checkpoints/c4_grpo/iter2_lora checkpoints/c4_grpo/iter1_merged
     merge_eval gigpo_it2 checkpoints/c4_gigpo/iter2_lora checkpoints/c4_gigpo/iter1_merged ;;
  C3) merge_eval gigpo_it2 checkpoints/c4_gigpo/iter2_lora checkpoints/c4_gigpo/iter1_merged ;;   # C 的末项单独跑（与 C 并行时 C 到这一步会自动跳过已有输出）
  *) echo "unknown group $GROUP"; exit 1 ;;
esac
echo "EVAL_GROUP_${GROUP}_DONE"
