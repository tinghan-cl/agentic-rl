"""C4 v2 统一实验训练器（c4_train_gigpo.py 的扩展拷贝；基线文件保持逐 bit 可复现不动）

动机（PREREG_V2.md）：把简历方案里的三件事在**同一套代码、同一份数据、同一 seed**下做成
可配对的臂，而不是三次各自为政的实验：
  (a) KL-to-teacher 混合目标      —— --kl-ref teacher（OPD/GKD：教师逐 token 稠密信号）
  (b) 约束门进优势构造            —— --constraint-gate {none,filter,lagrangian}（样本级门控）
  (c) turn 级信用分配             —— --adv {epi,gigpo}（沿用 WS-2 的 R0/R1 路径）

单变量纪律：奖励/数据/超参默认值与 c4_train.py 逐项相同；每个臂只动一个开关。
配对设计：--replay-iter0 <jsonl> 让所有臂的第 0 轮消费**同一份**历史 rollouts
（iter0 完美配对，教师缓存也逐 bit 相同），其后各臂 on-policy 自采样。

loss（epi 路径；token 平均 logp）：
    loss = -(a_i · lp) + β_base · k3(ref − lp) + β_T · (−mean_t[A_t · lp_t])
    A_t = clip(exp(T_t − lp_t).detach() − 1, max=C)      # 教师 = 更强策略的 per-token 优势
    k3(x) = exp(x) − x − 1                               # 与 c4_train 逐字同式的 k3 估计
  - --kl-ref base：β_T=0，β_base=0.05（基线）
  - --kl-ref teacher：β_base=0，β_T>0（锚点从 SFT 初始策略换成教师）

约束门（优势构造，不动奖励标量——C-GRPO 式标量 Lagrangian 的负结果）：
  违规轨迹 v_i = (r_format==0) ∨ (r_over>0) ∨ dup_ref
    none        : a_i = (r_i − μ_G)/σ_G，全组（基线）
    filter      : 违规 a_i=0；合规 a_i 在合规子集内归一化（|C|=1 → 0）
    lagrangian  : 同 filter，但违规 a_i = −λ（"乘子定松紧"：全败组里也有信号——
                  学会至少交出合法答案；λ 固定，不做对偶上升）
  --reward-mode outcome：r_i = r_pass（去掉 0.2·格式 − 0.2·超限 的手工权重；势函数
  shaping 的替代物：过程性信息全部移到优势构造里）

每轮保存 LoRA + 合并到 {out}/policy_merged（覆盖复用，控磁盘）→ 贪心评测（train89 +
held-out，results 落盘供 stats_tools 配对分析）→ 下一轮从该目录采样。

用法（docker 双卡：学生 0 / 教师 1）：
  python -u c4_train_v2.py --replay-iter0 checkpoints/c4_grpo/iter0_rollouts.jsonl \
      --kl-ref teacher --beta-teacher 0.5 --teacher-gpu 1 --teacher-model /models_t/Qwen3-8B \
      --teacher-cache-dir logs/teacher --tag T1 --out checkpoints/c4_v2_T1 \
      --eval train89:data/c4/tasks_train.jsonl:data/c4/hidden_train.jsonl \
            heldout:data/c4_taco/tasks.jsonl:data/c4_taco/hidden.jsonl
"""
import argparse
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from m3_env import grpo_advantages
from c4_gigpo import gigpo_advantages
from c4_rollout import rollout, load_tasks
from mask_utils import encode_chat_assistant_only, encode_chat_assistant_turns
from teacher_logprobs import protocol_mask_positions

# ---- 超参（与 c4_train.py 逐项相同——单变量纪律）----
N_ITERS = 4
GROUP_SIZE = 4
LR = 5e-6
KL_BETA = 0.05
MAX_LEN = 4096
ACC = 8
MAX_EFFECTIVE = 192
TEMP = 1.0

LORA = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0,
                  target_modules="all-linear", task_type="CAUSAL_LM")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adv", choices=["epi", "gigpo"], default="epi")
    ap.add_argument("--replay-iter0", default=None, help="历史 iter0 rollouts jsonl（第 0 轮跳过采样）")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--omega", type=float, default=1.0)
    ap.add_argument("--no-std", type=int, default=0, help="1=优势不除 σ（Dr.GRPO 式去偏差，探索用）")
    # 约束门 / 奖励
    ap.add_argument("--reward-mode", choices=["shaped", "outcome"], default="shaped")
    ap.add_argument("--constraint-gate", choices=["none", "filter", "lagrangian"], default="none")
    ap.add_argument("--lam", type=float, default=1.0, help="lagrangian 门的乘子 λ")
    # KL 锚点
    ap.add_argument("--kl-ref", choices=["base", "teacher"], default="base")
    ap.add_argument("--beta-teacher", type=float, default=0.0)
    ap.add_argument("--teacher-clip", type=float, default=20.0, help="A_t = clip(exp(x)−1, max=C)")
    ap.add_argument("--teacher-model", default=None)
    ap.add_argument("--teacher-tokenizer", default=None)
    ap.add_argument("--teacher-gpu", default=None, help="教师子进程 CUDA_VISIBLE_DEVICES（容器内编号）")
    ap.add_argument("--teacher-gpu-util", type=float, default=0.85,
                    help="教师引擎 gpu_memory_utilization 上限；启动时空闲不够时自动降档（下限 0.6）")
    ap.add_argument("--teacher-cache-dir", default="logs/teacher")
    ap.add_argument("--teacher-cache", default=None, help="iter0 预算好的教师缓存（replay-iter0 用）")
    # 路径 / 规模
    ap.add_argument("--base", default="checkpoints/c4_rft_merged")
    ap.add_argument("--out", default="checkpoints/c4_v2")
    ap.add_argument("--tasks", default="data/c4/tasks_train.jsonl")
    ap.add_argument("--hidden", default="data/c4/hidden_train.jsonl")
    ap.add_argument("--n-iters", type=int, default=N_ITERS)
    ap.add_argument("--group-size", type=int, default=GROUP_SIZE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--kl-beta", type=float, default=KL_BETA)
    ap.add_argument("--max-effective", type=int, default=MAX_EFFECTIVE)
    ap.add_argument("--gpu-util", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--eager", type=int, default=1)
    ap.add_argument("--prefix", type=int, default=-1)
    # 评测
    ap.add_argument("--eval", nargs="*", default=[], help="name:tasks:hidden ...（每轮合并后贪心评测）")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--keep-merged", type=int, default=0, help="1=保留每轮 merged（磁盘！）")
    ap.add_argument("--start-iter", type=int, default=0,
                    help="断点续跑：从第几轮开始；配 --base 指向本臂 policy_merged（= 上一轮合并策略，与常规流程逐字等价）")
    ap.add_argument("--reuse-rollouts", type=int, default=1,
                    help="start-iter 轮若已有落盘 rollouts（同策略采样）则直接复用，省一轮 rollout")
    return ap.parse_args()


# ---------------- logp 工具 ----------------
def seq_logp(logits, input_ids, mask):
    """assistant token 平均 logp（与 c4_train.py 逐字相同）"""
    logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    tok_logp = logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    m = mask[:, 1:]
    return (tok_logp * m).sum(-1) / m.sum(-1).clamp(min=1)


def turn_weighted_logp(logits, input_ids, mask, a_tok):
    """per-turn 优势加权的 token 平均 logp（均匀优势下 == c·seq_logp，启动自检）"""
    logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    tok_logp = logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    m = mask[:, 1:]
    return (tok_logp * m * a_tok[:, 1:]).sum(-1) / m.sum(-1).clamp(min=1)


def token_logp(logits, input_ids):
    """(B, T−1) 逐 token logp（与 input_ids[:, 1:] 对齐）"""
    logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    return logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def teacher_loss(tok_lp, mask, t_lp, clip_c):
    """−mean_t[A_t·lp_t]，A_t = clip(exp(T_t−lp_t).detach()−1, max=clip_c)。
    返回 (loss, 被裁剪 token 占比)。"""
    m = mask[:, 1:]
    x = (t_lp[:, 1:] - tok_lp).detach()
    a = (torch.exp(x) - 1.0).clamp(max=clip_c)
    clipped = ((torch.exp(x) - 1.0) > clip_c) & (m > 0)
    loss = -(a * tok_lp * m).sum() / m.sum().clamp(min=1)
    return loss, float(clipped.sum()) / max(1.0, float(m.sum()))


def identity_selftest():
    """恒等性自检（CPU、随机张量）：(1) turn 加权路径在均匀优势下 == 原路径；
    (2) 教师 loss 在 x→0 时梯度→0、在 x>0 时梯度方向 = 提高 lp。"""
    torch.manual_seed(0)
    B, T, V = 1, 17, 29
    logits = torch.randn(B, T, V, requires_grad=True)
    ids = torch.randint(0, V, (B, T))
    mask = torch.zeros(B, T)
    mask[0, 3:9] = 1.0
    mask[0, 12:15] = 1.0
    c = 1.37
    a_tok = torch.full((B, T), c)
    ref = -(c * seq_logp(logits, ids, mask))
    new = -turn_weighted_logp(logits, ids, mask, a_tok)
    d = abs(float(ref.detach()) - float(new.detach()))
    assert d < 1e-6, f"恒等性自检失败: diff={d}"
    # 教师 loss
    lp = token_logp(logits, ids)
    t_lp = torch.zeros(B, T)
    t_lp[:, 1:] = lp.detach()                 # 教师 == 学生 → A_t = 0
    l0, _ = teacher_loss(lp, mask, t_lp, 20.0)
    assert abs(float(l0)) < 1e-6, "teacher loss 应为 0 当 T==lp"
    l0.backward()
    assert float(logits.grad.abs().max()) < 1e-6, "教师梯度应为 0 当 T==lp"
    logits2 = logits.detach().requires_grad_(True)
    lp2 = token_logp(logits2, ids)
    t2 = t_lp.clone()
    t2[0, 4] = lp2.detach()[0, 3] + 2.0       # 教师在第 4 位更自信 → 梯度应提高该位 logp
    l2, frac = teacher_loss(lp2, mask, t2, 20.0)
    l2.backward()
    # 对该 token 的 logits 梯度 = −A_t · ∂lp/∂logits；A_t>0 → loss 下降 ⇔ lp 上升
    g = logits2.grad[0, 3]
    onehot = F.one_hot(ids[0, 4], V).float()
    assert float(-(g * onehot).sum()) > 0, "梯度方向错误：应提高被教师看好的 token 的 logp"
    print(f"identity/teacher selftest PASS (diff={d:.2e}, clipped_frac={frac:.3f})", flush=True)


def encode_trajectory(tok, messages):
    ids, _, labels = encode_chat_assistant_only(tok, messages, max_len=MAX_LEN)
    mask = [1 if l != -100 else 0 for l in labels]
    return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.float32)


def encode_trajectory_turns(tok, messages):
    ids, _, labels, spans = encode_chat_assistant_turns(tok, messages, max_len=MAX_LEN)
    mask = [1 if l != -100 else 0 for l in labels]
    return (torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.float32), spans)


def ids_sha1(ids):
    return hashlib.sha1(json.dumps(list(ids)).encode()).hexdigest()


def build_llm_for_rollout(model_path, args):
    from vllm import LLM
    kw = dict(dtype="float16", gpu_memory_utilization=args.gpu_util,
              max_model_len=8192, enforce_eager=bool(args.eager))
    if args.prefix in (0, 1):
        kw["enable_prefix_caching"] = bool(args.prefix)
    t0 = time.perf_counter()
    llm = LLM(model=model_path, **kw)
    print(f"  [engine] built in {time.perf_counter()-t0:.1f}s kwargs={kw}", flush=True)
    return llm


# ---------------- 优势构造 ----------------
def is_violator(r):
    return (r.get("r_format", 1.0) == 0) or (r.get("r_over", 0.0) > 0) or bool((r.get("grade") or {}).get("dup_ref"))


def trajectory_reward(r, mode):
    return r["r_pass"] if mode == "outcome" else r["reward"]


def build_advantages(results, G, args):
    """返回 (a_epi list, A_turns|None, viol list, info)。
    gate=none：组内归一化（基线）；filter/lagrangian：合规子集内归一化 + 违规 0 / −λ。
    --no-std：不除 σ。gigpo：turn 级优势沿用 c4_gigpo，违规轨迹的 A_turn 整条替换为门值。"""
    rewards = [trajectory_reward(r, args.reward_mode) for r in results]
    viol = [is_violator(r) for r in results]
    n = len(results)
    a = np.zeros(n, dtype=np.float32)
    info = {"n_viol": int(sum(viol)), "gate": args.constraint_gate, "reward_mode": args.reward_mode}
    n_groups = n_mixed = n_allfail = n_single = 0
    for i in range(0, n, G):
        idx = list(range(i, min(i + G, n)))
        n_groups += 1
        if args.constraint_gate == "none":
            g = np.array([rewards[k] for k in idx])
            mu, sd = g.mean(), (g.std() if not args.no_std else 1.0)
            a[idx] = (g - mu) / (sd + 1e-6)
            continue
        C = [k for k in idx if not viol[k]]
        V = [k for k in idx if viol[k]]
        if len(C) >= 1 and V:
            n_mixed += 1
        if C and all(results[k]["r_pass"] == 0 for k in C) and not V:
            n_allfail += 1            # 全败合规组：结果奖励无信号（基线下优势全 0 被滤掉）
        if len(C) >= 2:
            g = np.array([rewards[k] for k in C])
            mu, sd = g.mean(), (g.std() if not args.no_std else 1.0)
            a[C] = (g - mu) / (sd + 1e-6)
        elif len(C) == 1:
            a[C] = 0.0
            n_single += 1
        if V:
            a[V] = -args.lam if args.constraint_gate == "lagrangian" else 0.0
    info.update({"n_groups": n_groups, "n_groups_mixed": n_mixed, "n_groups_compliant_allfail": n_allfail,
                 "n_groups_single_compliant": n_single,
                 "frac_nonzero_adv": float((np.abs(a) > 1e-4).mean())})
    if args.adv == "gigpo":
        A_turns, a_epi_g, ginfo = gigpo_advantages(results, G, gamma=args.gamma, omega=args.omega)
        # 门只作用于违规轨迹：整条 turn 优势替换为门值（合规轨迹保持 gigpo 重分配）
        for i in range(n):
            if viol[i] and args.constraint_gate != "none":
                A_turns[i] = np.full(len(A_turns[i]), a[i], dtype=np.float32)
        info.update({k: v for k, v in ginfo.items() if k != "epi_source"})
        return a.tolist(), A_turns, viol, info
    return a.tolist(), None, viol, info


# ---------------- 教师缓存 ----------------
TEACHER_MIN_UTIL = 0.6   # Qwen3-8B fp16 权重 ≈16GB/32GB，低于此教师引擎根本装不下


def _gpu_free_gb(device):
    free, total = torch.cuda.mem_get_info(device)
    return free / 2 ** 30, total / 2 ** 30


def ensure_teacher_cache(results, cache_path, args, rollouts_path):
    """缓存存在 → 直接用；否则用 teacher_logprobs.py 子进程算（教师 GPU = 容器内 cuda:<teacher_gpu>，
    默认就是训练卡：rollout 引擎释放后教师子进程独占，退出后再加载 HF 训练，不需要第二张卡）。"""
    if os.path.exists(cache_path):
        print(f"  [teacher] cache hit {cache_path}", flush=True)
    else:
        assert args.teacher_model and args.teacher_gpu, "kl-ref=teacher 需要 --teacher-model 与 --teacher-gpu"
        assert os.path.exists(rollouts_path), rollouts_path
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.teacher_gpu))
        base_cmd = [sys.executable, "teacher_logprobs.py", "--model", args.teacher_model,
                    "--tokenizer", args.teacher_tokenizer or args.base, "--in", rollouts_path, "--out", cache_path]
        # 显存门：vLLM 启动时按 gpu_memory_utilization 检查"启动那一刻的空闲显存"。上一轮引擎 / EngineCore
        # 子进程释放有延迟、父进程自己也留着 2-5GB，差 0.7GB 就会让整臂中断（T2 iter3 实测：空闲 26.21 vs
        # 需要 26.97GiB）。先等显存回落（≤5min），仍不够就把利用率降到刚好放得下（下限 TEACHER_MIN_UTIL）；
        # 子进程失败同样降档重试，最多 3 次。
        util = args.teacher_gpu_util
        t_dev = int(args.teacher_gpu)             # 容器内编号；torch.cuda.mem_get_info 要 int 不要 '0'
        for attempt in range(1, 4):
            waited = 0
            while _gpu_free_gb(t_dev)[0] < util * _gpu_free_gb(t_dev)[1] + 0.5 and waited < 300:
                time.sleep(30)
                waited += 30
            free, total = _gpu_free_gb(t_dev)
            if free < util * total + 0.5:
                util = max(TEACHER_MIN_UTIL, round((free - 0.5) / total, 2))
                print(f"  [teacher] 显存未回落（free {free:.1f}/{total:.1f} GiB），util 降至 {util}", flush=True)
                if free < TEACHER_MIN_UTIL * total:
                    raise RuntimeError(f"教师 GPU {args.teacher_gpu} 空闲显存 {free:.1f} GiB 装不下教师模型，"
                                       f"换卡或等别人释放后再续跑（--start-iter）")
            cmd = base_cmd + ["--gpu-util", str(util)]
            print(f"  [teacher] computing (attempt {attempt}): {' '.join(cmd)}", flush=True)
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, env=env)
            # 以输出是否完整为准而非退出码：教师子进程曾在解释器退出阶段被 vLLM teardown 竞态 SIGABRT
            # （输出已完整落盘，rc=−6 却让整臂在 iter2 中断；teacher_logprobs.py 已改为 _exit(0) 规避）
            complete = os.path.exists(cache_path) and sum(1 for _ in open(cache_path)) == len(results)
            if proc.returncode == 0 or complete:
                break
            if os.path.exists(cache_path):
                os.remove(cache_path)          # 半截缓存不能留，否则下次 cache hit 污染
            util = max(TEACHER_MIN_UTIL, round(util - 0.1, 2))
            print(f"  [teacher] 子进程失败 rc={proc.returncode}（输出不完整），60s 后以 util={util} 重试", flush=True)
            time.sleep(60)
        else:
            raise RuntimeError(f"teacher_logprobs.py 失败（已重试 3 次，输出缺失/不完整）: {' '.join(base_cmd)}")
        print(f"  [teacher] done in {time.perf_counter()-t0:.0f}s (rc={proc.returncode}, util={util})", flush=True)
    rows = [json.loads(l) for l in open(cache_path)]
    assert len(rows) == len(results), f"教师缓存行数 {len(rows)} != 轨迹数 {len(results)}"
    return rows


def teacher_tensor(cache_row, ids):
    assert cache_row["ids_sha1"] == ids_sha1(ids.tolist()), "教师缓存 ids 不对齐（tokenizer/编码漂移）"
    assert cache_row["n"] == len(ids)
    t = torch.zeros(len(ids), dtype=torch.float32)
    for k in range(1, len(ids)):
        t[k] = cache_row["lp"][k]
    return t


# ---------------- 评测 ----------------
def parse_eval_specs(specs):
    out = []
    for s in specs:
        name, tasks, hidden = s.split(":")
        out.append((name, tasks, hidden))
    return out


def greedy_eval(model_dir, eval_specs, args, out_dir, it):
    """合并后贪心评测（temp=0, G=1），results 落盘 {out}/eval_{name}_iter{it}{tag}.json"""
    from c4_rollout import rollout as _rollout
    llm = None
    summary = {}
    try:
        for name, tasks_path, hidden_path in eval_specs:
            tasks, hidden = load_tasks(tasks_path, hidden_path)
            t0 = time.perf_counter()
            res, llm = _rollout(model_dir, tasks, hidden, G=1, temperature=0.0,
                                max_new_tokens=args.max_new_tokens, llm=llm)
            path = f"{out_dir}/eval_{name}_iter{it}{args._tag}.json"
            json.dump(res, open(path, "w"), ensure_ascii=False)
            n = len(res)
            summary[name] = {
                "avg_pass": round(sum((r["grade"] or {}).get("pass_rate") or 0 for r in res) / n, 4),
                "full_pass": round(sum(1 for r in res if ((r["grade"] or {}).get("pass_rate") or 0) >= 1.0) / n, 4),
                "submit": round(sum(1 for r in res if r["answer_code"]) / n, 4),
                "fmt_pct": round(sum(r["r_format"] for r in res) / n * 100, 1),
                "runs": round(sum(r["n_runs"] for r in res) / n, 2),
                "dup": sum(1 for r in res if (r["grade"] or {}).get("dup_ref")),
                "timeout": sum(1 for r in res if (r["grade"] or {}).get("timed_out")),
                "n": n, "wall_s": round(time.perf_counter() - t0, 1), "path": path,
            }
            print(f"  [eval] {name} iter{it}: {json.dumps(summary[name])}", flush=True)
    finally:
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    return summary


# ---------------- 主循环 ----------------
def main():
    args = parse_args()
    args._tag = f"_{args.tag}" if args.tag else ""
    identity_selftest()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    tag = args._tag
    tasks, hidden = load_tasks(args.tasks, args.hidden)
    eval_specs = parse_eval_specs(args.eval)
    print(json.dumps({"adv": args.adv, "kl_ref": args.kl_ref, "beta_base": args.kl_beta,
                      "beta_teacher": args.beta_teacher, "teacher_clip": args.teacher_clip,
                      "reward_mode": args.reward_mode, "gate": args.constraint_gate, "lam": args.lam,
                      "no_std": args.no_std, "seed": args.seed, "replay_iter0": args.replay_iter0,
                      "start_iter": args.start_iter,
                      "base": args.base, "out": out_dir, "eval": eval_specs}, ensure_ascii=False), flush=True)
    if args.kl_ref == "teacher":
        assert args.beta_teacher > 0, "--kl-ref teacher 需要 --beta-teacher > 0"
        assert args.kl_beta == 0.0, "--kl-ref teacher 时基线 KL 置 0（--kl-beta 0）"
    tok = AutoTokenizer.from_pretrained(args.base)
    policy_dir = args.base
    merged_dir = f"{out_dir}/policy_merged{tag}"
    prev_fmt = 100.0
    stats_path = f"{out_dir}/stats{tag}.jsonl"
    if args.start_iter > 0:
        # 断点续跑：保留 start-iter 之前的 stats 行，丢弃其后可能残留的半截行；熔断参照 = 上一完成轮的 fmt
        kept = []
        if os.path.exists(stats_path):
            kept = [l for l in open(stats_path) if json.loads(l)["iter"] < args.start_iter]
        with open(stats_path, "w") as f:
            f.writelines(kept)
        if kept:
            prev_fmt = json.loads(kept[-1])["fmt_pct"]
        assert kept, f"续跑要求 stats 中已有 iter<{args.start_iter} 的完整行: {stats_path}"
        print(f"  resume: start_iter={args.start_iter} base={policy_dir} stats_rows_kept={len(kept)} prev_fmt={prev_fmt}",
              flush=True)
    elif os.path.exists(stats_path):
        os.remove(stats_path)

    for it in range(args.start_iter, args.n_iters):
        print(f"\n===== ITER {it}{tag} =====", flush=True)
        t_iter = time.perf_counter()

        # ---- 1. rollout / replay ----
        if it == 0 and args.replay_iter0:
            results = [json.loads(l) for l in open(args.replay_iter0)]
            print(f"  replay-iter0: {len(results)} trajectories from {args.replay_iter0}", flush=True)
            rollouts_path = args.replay_iter0
        elif it == args.start_iter and args.start_iter > 0 and args.reuse_rollouts \
                and os.path.exists(f"{out_dir}/iter{it}{tag}_rollouts.jsonl"):
            rollouts_path = f"{out_dir}/iter{it}{tag}_rollouts.jsonl"
            results = [json.loads(l) for l in open(rollouts_path)]
            print(f"  resume: reuse {len(results)} trajectories from {rollouts_path} (same policy as --base)",
                  flush=True)
        else:
            llm = build_llm_for_rollout(policy_dir, args)
            results, llm = rollout(policy_dir, tasks, hidden, G=args.group_size,
                                   temperature=TEMP, max_new_tokens=args.max_new_tokens, llm=llm)
            del llm
            gc.collect()
            torch.cuda.empty_cache()
            rollouts_path = f"{out_dir}/iter{it}{tag}_rollouts.jsonl"
            with open(rollouts_path, "w") as f:
                for r in results:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # ---- 2. 教师缓存 ----
        t_cache = None
        if args.kl_ref == "teacher":
            cache_path = (args.teacher_cache if (it == 0 and args.replay_iter0 and args.teacher_cache)
                          else f"{args.teacher_cache_dir}/{os.path.basename(out_dir)}_iter{it}{tag}.T.jsonl")
            t_cache = ensure_teacher_cache(results, cache_path, args, rollouts_path)

        # ---- 3. 优势 ----
        a_epi, A_turns, viol, ginfo = build_advantages(results, args.group_size, args)
        rewards = [r["reward"] for r in results]
        stat = {
            "iter": it, "tag": args.tag, "adv": args.adv, "seed": args.seed,
            "kl_ref": args.kl_ref, "beta_teacher": args.beta_teacher, "gate": args.constraint_gate,
            "lam": args.lam, "reward_mode": args.reward_mode, "no_std": bool(args.no_std),
            "replay_iter0": bool(it == 0 and args.replay_iter0),
            "avg_reward": round(sum(rewards) / len(rewards), 4),
            "avg_pass": round(sum(r["r_pass"] for r in results) / len(results), 4),
            "fmt_pct": round(sum(r["r_format"] for r in results) / len(results) * 100, 1),
            "submit_pct": round(sum(1 for r in results if r["answer_code"]) / len(results) * 100, 1),
            "avg_runs": round(sum(r["n_runs"] for r in results) / len(results), 2),
            "dup_cnt": sum(1 for r in results if (r["grade"] or {}).get("dup_ref")),
            "grade_timeout_cnt": sum(1 for r in results if (r["grade"] or {}).get("timed_out")),
            **ginfo,
        }
        print(json.dumps(stat, ensure_ascii=False), flush=True)

        # 坍缩熔断（口径与 c4_train.py 一致；replay-iter0 的 fmt 与历史基线同值，可直接作参照）
        if it > 0 and stat["fmt_pct"] < 0.5 * prev_fmt:
            print(f"ABORT: fmt_pct collapsed ({prev_fmt} -> {stat['fmt_pct']})", flush=True)
            return
        prev_fmt = stat["fmt_pct"]

        # ---- 4. HF + LoRA 策略更新 ----
        t_train = time.perf_counter()
        base = AutoModelForCausalLM.from_pretrained(policy_dir, torch_dtype=torch.float16).cuda()
        base.config.use_cache = False
        model = get_peft_model(base, LORA)
        model.gradient_checkpointing_enable()
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

        if args.adv == "gigpo":
            traj = [(i, r) for i, r in enumerate(results)
                    if any(abs(x) > 1e-4 for x in A_turns[i])]
        else:
            traj = [(i, r) for i, r in enumerate(results) if abs(a_epi[i]) > 1e-4]
        n_effective_gate = sum(1 for i, _ in traj if viol[i])
        print(f"  effective trajectories: {len(traj)}/{len(results)} (violators w/ nonzero adv: {n_effective_gate})", flush=True)
        if not traj:
            print("no non-zero advantage; skip update this iter", flush=True)
            stat["loss"] = 0.0
            with open(stats_path, "a") as f:
                f.write(json.dumps(stat, ensure_ascii=False) + "\n")
            continue
        random.shuffle(traj)               # seed 已显式固定
        traj = traj[:args.max_effective]

        opt.zero_grad()
        n_acc, tot_loss = 0, 0.0
        tot_kl_t, clip_frac_num, clip_frac_den = 0.0, 0.0, 0.0
        mask_num, mask_den = 0, 0.0
        for i, r in traj:
            if args.adv == "gigpo" or t_cache is not None:
                ids, mask, spans = encode_trajectory_turns(tok, r["messages"])
            else:
                ids, mask = encode_trajectory(tok, r["messages"])
            if mask.sum() < 3:
                continue
            a_tok = None
            if args.adv == "gigpo":
                span_js = set(j for (_s, _e, j) in spans)
                a_tok = torch.zeros(len(ids), dtype=torch.float32)
                for (s, e, j) in spans:
                    if j < len(A_turns[i]):
                        a_tok[s:e] = float(A_turns[i][j])
                if a_tok.abs().sum() == 0:
                    continue
            ids_b = ids.unsqueeze(0).cuda()
            mask_b = mask.unsqueeze(0).cuda()
            out = model(input_ids=ids_b)
            if args.adv == "gigpo":
                lp = turn_weighted_logp(out.logits, ids_b, mask_b, a_tok.unsqueeze(0).cuda())
            else:
                lp = seq_logp(out.logits, ids_b, mask_b)
            loss = -lp if args.adv == "gigpo" else -(a_epi[i] * lp)
            if args.kl_beta > 0:
                lp_seq = seq_logp(out.logits, ids_b, mask_b)
                with torch.no_grad(), model.disable_adapter():
                    ref_lp = seq_logp(model(input_ids=ids_b).logits, ids_b, mask_b).detach()
                x = ref_lp - lp_seq
                loss = loss + args.kl_beta * (torch.exp(x) - x - 1.0)
            if t_cache is not None:
                # 协议位（每轮首 token + <run_code>/</run_code>、<answer>/</answer>）不进教师项：
                # 教师在这些位置的 x≈−40/−14 是 chat 模板与自创标记的格式惊讶，不是能力信号
                t_mask = mask.clone()
                excl = protocol_mask_positions(tok, ids.tolist(), spans, r["messages"])
                for k in excl:
                    t_mask[k] = 0.0
                t_mask_b = t_mask.unsqueeze(0).cuda()
                t_lp = teacher_tensor(t_cache[i], ids).unsqueeze(0).cuda()
                l_t, frac = teacher_loss(token_logp(out.logits, ids_b), t_mask_b, t_lp, args.teacher_clip)
                loss = loss + args.beta_teacher * l_t
                tot_kl_t += float(-l_t.detach())
                clip_frac_num += frac * float(t_mask_b.sum())
                clip_frac_den += float(t_mask_b.sum())
                mask_num += len(excl)
                mask_den += float(mask_b.sum())
            (loss / ACC).backward()
            tot_loss += float(loss.detach())
            n_acc += 1
            if n_acc % ACC == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            if n_acc % 64 == 0:
                print(f"  step {n_acc}/{len(traj)} loss~{tot_loss/n_acc:.4f}", flush=True)
        if n_acc % ACC != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        stat["train_wall_s"] = round(time.perf_counter() - t_train, 1)
        stat["n_effective"] = n_acc
        stat["n_effective_violators"] = n_effective_gate
        if t_cache is not None:
            stat["teacher_adv_mean"] = round(tot_kl_t / max(1, n_acc), 4)
            stat["teacher_clip_frac"] = round(clip_frac_num / max(1.0, clip_frac_den), 5)
            stat["teacher_masked_frac"] = round(mask_num / max(1.0, mask_den), 4)

        # ---- 5. 保存 LoRA + 合并（覆盖复用）----
        lora_dir = f"{out_dir}/iter{it}{tag}_lora"
        model.save_pretrained(lora_dir)
        merged = model.merge_and_unload()
        if args.keep_merged:
            merged_dir_it = f"{out_dir}/iter{it}{tag}_merged"
            merged.save_pretrained(merged_dir_it, safe_serialization=True)
            tok.save_pretrained(merged_dir_it)
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tok.save_pretrained(merged_dir)
        del model, base, merged, opt
        gc.collect()
        torch.cuda.empty_cache()
        policy_dir = merged_dir

        # ---- 6. 贪心评测 ----
        if eval_specs and (it + 1) % args.eval_every == 0:
            stat["eval"] = greedy_eval(merged_dir, eval_specs, args, out_dir, it)

        stat["loss"] = round(tot_loss / max(n_acc, 1), 4)
        stat["iter_wall_s"] = round(time.perf_counter() - t_iter, 1)
        with open(stats_path, "a") as f:
            f.write(json.dumps(stat, ensure_ascii=False) + "\n")
        print(json.dumps({"saved": lora_dir, "merged": merged_dir}, ensure_ascii=False), flush=True)

    if not args.keep_merged and os.path.isdir(merged_dir):
        import shutil
        shutil.rmtree(merged_dir, ignore_errors=True)
    print(f"C4 v2 {args.tag} training done.")


if __name__ == "__main__":
    main()
    # 同 teacher_logprobs.py：所有产物已在 main() 内落盘，跳过解释器退出阶段的 vLLM teardown
    # （偶发 SIGABRT rc=134 会让 chain_wait.sh 之类下游脚本把成功跑完误判为失败）
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
