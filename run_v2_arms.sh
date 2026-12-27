#!/bin/bash
# C4 v2 实验臂启动器（PREREG_V2.md §三）：R0 / G1 / T1 / T2，第 0 轮共用 replay 轨迹。
# 每臂独立 --out（policy_merged 复用一个目录，省配额），LoRA 逐轮落盘，每轮贪心评测 train89 + held-out。
#
# 用法：bash run_v2_arms.sh <gpu> <R0|G1|T1|T2> [额外 c4_train_v2.py 参数]
#   例：bash run_v2_arms.sh 2 R0        bash run_v2_arms.sh 4 T1
# 教师臂（T1/T2）把 Qwen3-8B 以只读挂进 /models_t，教师子进程在 rollout 引擎释放后用同一张卡
# （rollout 结束 → del llm → 教师子进程算缓存并退出 → 再加载 HF 训练），不需要第二张卡。
set -eu
GPU=${1:?gpu}; ARM=${2:?arm: R0|G1|T1|T2}; shift 2
REPO=$(cd "$(dirname "$0")" && pwd)
COMMON="--replay-iter0 checkpoints/c4_grpo/iter0_rollouts.jsonl --seed 42
  --eval train89:data/c4/tasks_train.jsonl:data/c4/hidden_train.jsonl heldout:data/heldout/tasks.jsonl:data/heldout/hidden.jsonl"
TEACHER="--kl-ref teacher --kl-beta 0 --teacher-model /models_t/Qwen3-8B --teacher-gpu 0
  --teacher-cache logs/teacher/c4_grpo_iter0.T8B.jsonl"
MOUNT=""
case $ARM in
  R0) ARGS="--adv epi --kl-ref base --kl-beta 0.05 --reward-mode shaped --constraint-gate none" ;;
  G1) ARGS="--adv epi --kl-ref base --kl-beta 0.05 --reward-mode outcome --constraint-gate lagrangian --lam 1.0" ;;
  T1) ARGS="$TEACHER --beta-teacher 10"; MOUNT="-v /mnt/storage/tinghan.cl/models:/models_t:ro" ;;   # β*=10（§三定标）
  T2) ARGS="$TEACHER --beta-teacher 1";  MOUNT="-v /mnt/storage/tinghan.cl/models:/models_t:ro" ;;   # β*/10
  *) echo "unknown arm $ARM"; exit 1 ;;
esac
mkdir -p "$REPO/logs/v2"
docker run -d --name "v2_$ARM" --gpus "\"device=$GPU\"" --security-opt seccomp=unconfined \
  -v /mnt/nas3/shared/model:/models:ro $MOUNT -v "$REPO":/work -w /work \
  -e HF_HUB_OFFLINE=1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  1cat-vllm:v100-1.3.0 python c4_train_v2.py $ARGS --tag "$ARM" --out "checkpoints/c4_v2_$ARM" $COMMON "$@"
echo "launched v2_$ARM on GPU $GPU: docker logs v2_$ARM | tr '\r' '\n' | grep -v 'it/s'"
