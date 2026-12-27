"""教师逐 token logprob 缓存（vLLM prompt_logprobs）—— KL-to-teacher 混合目标的原料

动机（PREREG_V2.md §4）：把 KL 锚点从"SFT 初始策略"（x=policy−ref 极小，β=0.05 的
k3 梯度 ~5e-4/token，几乎惰性）换成**更强的教师**：教师在行的 token 上给稠密信号，
教师在行的外面由结果奖励探索（OPD / GKD 思路：教师 logprob 作为 per-token 优势
A_t = exp(T_t − lp_t).detach() − 1 的 REINFORCE，与 k3 梯度逐 token 等价）。

实现纪律：
  - 独立进程、独立 GPU（8B fp16 ≈ 16GB，与学生训练不同卡），结果落盘 jsonl；
    replay 臂共享同一份缓存 → 教师信号对配对臂**逐 bit 相同**；
  - token 序列必须与训练器逐 bit 一致：同用 mask_utils.encode_chat_assistant_turns
    （同 tokenizer：Qwen3-8B 与 Qwen3-4B-Instruct-2507 的 tokenizer.json 实测相同）；
    缓存里存 ids 的 sha1，训练器加载时断言一致，防错位；
  - 教师 tokenizer 与学生不同则拒绝运行（vocab_size 不等直接报错）。

输出：每行 {task_id, row, ids_sha1, n, lp:[null, T_1, ..., T_{n-1}], lp_assist_mean}
  lp[k] = 教师对该轨迹第 k 个 token（给定前缀）的 logprob；lp_assist_mean 只统计
  assistant token（诊断用，不进训练）。

用法（docker 内，单卡）：
  python teacher_logprobs.py --model /mnt/storage/tinghan.cl/models/Qwen3-8B \
      --tokenizer /models/Qwen3-4B-Instruct-2507 \
      --in checkpoints/c4_grpo/iter0_rollouts.jsonl --out logs/teacher/c4_grpo_iter0.T8B.jsonl
校准（β_T 定标，只看 logprob 不看结果，预注册允许；给 rollouts 则按协议位剔除后统计 = 训练口径）：
  python teacher_logprobs.py --calibrate logs/teacher/c4_grpo_iter0.T8B.jsonl \
      --calibrate-student logs/teacher/c4_grpo_iter0.S.jsonl \
      --calibrate-rollouts checkpoints/c4_grpo/iter0_rollouts.jsonl --tokenizer checkpoints/c4_rft_merged
协议位剔除（protocol_mask_positions）：每轮首 token + <run_code>/</run_code>、<answer>/</answer>。
  实测首 token x≈−40（教师 chat 模板期待 <think>），标记 token x≈−14；这些是格式惊讶不是能力信号。
"""
import argparse
import hashlib
import json
import os
import sys


def encode_ids(tok, messages, max_len):
    from mask_utils import encode_chat_assistant_turns
    ids, _, labels, _ = encode_chat_assistant_turns(tok, messages, max_len=max_len)
    mask = [1 if l != -100 else 0 for l in labels]
    return list(ids), mask


def ids_sha1(ids):
    return hashlib.sha1(json.dumps(ids).encode()).hexdigest()


def score(model_path, tokenizer_path, in_path, out_path, max_len=4096,
          gpu_util=0.85, max_model_len=8192, batch=64, dtype="float16"):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    tok_s = AutoTokenizer.from_pretrained(tokenizer_path)
    tok_t = AutoTokenizer.from_pretrained(model_path)
    assert len(tok_s) == len(tok_t), f"tokenizer vocab mismatch: student {len(tok_s)} vs teacher {len(tok_t)}"
    rows = [json.loads(l) for l in open(in_path)]
    encs = [encode_ids(tok_s, r["messages"], max_len) for r in rows]
    llm = LLM(model=model_path, dtype=dtype, gpu_memory_utilization=gpu_util,
              max_model_len=max_model_len, enforce_eager=True)
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)
    out_rows = []
    for b0 in range(0, len(encs), batch):
        chunk = encs[b0:b0 + batch]
        outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids, _ in chunk], sp)
        for j, (out, (ids, mask)) in enumerate(zip(outs, chunk)):
            plp = out.prompt_logprobs
            assert plp is not None and len(plp) == len(ids), f"prompt_logprobs length mismatch {len(plp)} vs {len(ids)}"
            lp = [None]
            for pos in range(1, len(ids)):
                lp.append(float(plp[pos][ids[pos]].logprob))
            a = [v for v, m in zip(lp[1:], mask[1:]) if m]
            out_rows.append({"task_id": rows[b0 + j]["task_id"], "row": b0 + j,
                             "ids_sha1": ids_sha1(ids), "n": len(ids), "lp": lp,
                             "lp_assist_mean": (sum(a) / len(a)) if a else None})
        print(f"  [teacher] {min(b0 + batch, len(encs))}/{len(encs)}", flush=True)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"teacher": model_path, "in": in_path, "out": out_path, "n": len(out_rows),
                      "mean_lp_assist": sum(r["lp_assist_mean"] for r in out_rows if r["lp_assist_mean"] is not None) / max(1, sum(1 for r in out_rows if r["lp_assist_mean"] is not None))},
                     ensure_ascii=False), flush=True)


OPENERS = ("<run_code>", "<answer>")
CLOSERS = ("</run_code>", "</answer>")


def protocol_mask_positions(tok, ids, spans, messages):
    """教师稠密信号的排除位（PREREG_V2.md §三「协议位剔除」）：每个 assistant 轮的首 token
    以及开头/结尾的协议标记（<run_code>、</run_code>、<answer>、</answer>）。

    依据（iter0 replay 轨迹上的教师/学生 logprob 诊断，训练前测得）：Qwen3-8B 的 chat 模板让它在
    每轮开头期待 <think> 特殊 token → 首 token（'<'）的 x = T − lp 在 925/925 轮上 ≈ −40；
    SFT 自创的标记 token 也是 x ≈ −14（'<run_code>' 的 '>'）与 −8~−17（'</run_code>'/'</answer>'
    的 '>'）。这些位置的分歧度量的是格式惊讶而非教师能力，A_t ≈ −1 会系统性地压低"开轮/收尾"
    token，故从教师项中剔除；代码/推理内容一律保留。返回 set(token index)。
    字符区间→token 区间按前缀解码长度累积映射（多字节字符安全）。"""
    assistant = [m for m in messages if m.get("role") == "assistant"]
    excl = set()
    for (a, b, j) in spans:
        excl.add(a)
        if j >= len(assistant) or b <= a + 1:
            continue
        content = assistant[j]["content"]
        full = tok.decode(ids[a:b])
        pos = full.find(content)
        if pos < 0:
            continue
        lo_c, hi_c = pos, pos + len(content)
        ranges = []
        for o in OPENERS:
            if content.startswith(o):
                ranges.append((lo_c, lo_c + len(o)))
        for c in CLOSERS:
            if content.endswith(c):
                ranges.append((hi_c - len(c), hi_c))
        if not ranges:
            continue
        cand = sorted(set(list(range(a, min(b, a + 8))) + list(range(max(a + 1, b - 8), b))))
        for k in cand:
            s, e = len(tok.decode(ids[a:k])), len(tok.decode(ids[a:k + 1]))
            if any(s < hi and e > lo for (lo, hi) in ranges):
                excl.add(k)
    return excl


def round_125(v):
    """1-2-5 尾数取整（预注册定标规则）"""
    import math
    e = math.floor(math.log10(v))
    m = v / 10 ** e
    m = min([1.0, 2.0, 5.0, 10.0], key=lambda c: abs(math.log(c / m)))
    return m * 10 ** e


def calibrate(teacher_path, student_path, rollouts_path=None, tokenizer_path=None, clip=20.0):
    """x_t = T_t − lp_t（assistant token），A_t = clip(exp(x)−1, max=clip)。
    给出 rollouts（+tokenizer）时按 protocol_mask_positions 剔除协议位后统计（训练口径）；
    否则退化为全 token 统计（会被首 token 伪影主导，仅作对照）。
    预注册规则：β* = 1 / mean|A_t|，按 1-2-5 尾数取整；T2 = β*/10。"""
    from collections import Counter
    T, S = [json.loads(l) for l in open(teacher_path)], [json.loads(l) for l in open(student_path)]
    assert len(T) == len(S), "cache row count mismatch"
    import math
    R = [json.loads(l) for l in open(rollouts_path)] if rollouts_path else None
    if R:
        assert len(R) == len(T), "rollouts row count mismatch"
        from transformers import AutoTokenizer
        from mask_utils import encode_chat_assistant_turns
        tok = AutoTokenizer.from_pretrained(tokenizer_path)
    groups = {"eligible": [], "first": [], "markup": []}
    for i, (t, s) in enumerate(zip(T, S)):
        assert t["ids_sha1"] == s["ids_sha1"], f"ids mismatch at row {t['row']}"
        pos2grp = {}
        if R:
            ids, _, labels, spans = encode_chat_assistant_turns(tok, R[i]["messages"], max_len=4096)
            assert len(ids) == t["n"] and ids_sha1(ids) == t["ids_sha1"], f"ids mismatch at row {t['row']}"
            first = set(a for (a, b, j) in spans)
            excl = protocol_mask_positions(tok, ids, spans, R[i]["messages"])
            for (a, b, j) in spans:                      # 只统计 assistant token（= 训练里 teacher_loss 的 mask）
                for k in range(a, b):
                    if k > 0:
                        pos2grp[k] = "first" if k in first else ("markup" if k in excl else "eligible")
        else:
            pos2grp = {k: "eligible" for k in range(1, len(t["lp"]))}
        for k, grp in pos2grp.items():
            a, b = t["lp"][k], s["lp"][k]
            if a is None or b is None:
                continue
            groups[grp].append(a - b)

    def q(v, p):
        v = sorted(v)
        return v[min(len(v) - 1, int(p * len(v)))] if v else None

    el = groups["eligible"]
    n = len(el)
    n_ex = len(groups["first"]) + len(groups["markup"])
    out = {"n_eligible": n, "n_excluded": n_ex, "clip": clip}
    for name in ("first", "markup"):
        v = groups[name]
        out[f"n_{name}"] = len(v)
        if v:
            out[f"mean_x_{name}"] = round(sum(v) / len(v), 2)
            out[f"frac_x_lt_-10_{name}"] = round(sum(1 for x in v if x < -10) / len(v), 3)
    if n:
        absA = lambda c: sum((min(math.exp(min(50.0, x)) - 1.0, c) if x > 0 else (1.0 - math.exp(min(50.0, x)))) for x in el) / n
        out.update({
            "frac_eligible_of_assistant": round(n / (n + n_ex), 4),
            "mean_x": round(sum(el) / n, 3), "frac_teacher_higher": round(sum(1 for x in el if x > 0) / n, 3),
            "mean_absA_clip3": round(absA(3.0), 4), "mean_absA_clip10": round(absA(10.0), 4),
            "mean_absA_clip20": round(absA(20.0), 4),
            "frac_clipped_clip20": round(sum(1 for x in el if math.exp(min(50.0, x)) - 1.0 > clip) / n, 6),
            "q99_abs_x": round(q([abs(x) for x in el], 0.99), 2),
            "beta_star_raw": round(1.0 / absA(clip), 3), "beta_star_125": round_125(1.0 / absA(clip)),
        })
        out["beta_T2_125"] = round_125(out["beta_star_125"] / 10.0)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--tokenizer", default="/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--in", dest="in_path", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--calibrate", default=None, help="教师缓存 jsonl（β_T 定标模式）")
    ap.add_argument("--calibrate-student", default=None, help="学生（RFT）自身 logprob 缓存 jsonl")
    ap.add_argument("--calibrate-rollouts", default=None, help="定标用轨迹 jsonl（按协议位剔除后统计，训练口径）")
    ap.add_argument("--calibrate-clip", type=float, default=20.0)
    args = ap.parse_args()
    if args.calibrate:
        assert args.calibrate_student
        calibrate(args.calibrate, args.calibrate_student, args.calibrate_rollouts, args.tokenizer,
                  args.calibrate_clip)
    else:
        assert args.model and args.in_path and args.out
        score(args.model, args.tokenizer, args.in_path, args.out, args.max_len, args.gpu_util,
              args.max_model_len, args.batch)
        # vLLM 1.3.0 在 V100 上解释器退出阶段偶发 EngineCore 线程 teardown 竞态：
        # "terminate called without an active exception" → SIGABRT，但输出早已落盘关闭。
        # 这里显式 _exit(0) 跳过 teardown，避免调用方 subprocess(check=True) 误判失败。
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
