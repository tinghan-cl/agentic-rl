"""C4 池外 held-out：基座"从零解"筛查（污染量化 + frontier 分层；docker 单卡）

动机（PREREG_V2.md §2.3）：held-out 题池来自公开竞赛题（TACO/APPS），基座 Qwen3-4B-Instruct-2507
的训练语料很可能含原题题解。LCB 评测里"直答满分率 76%"就是这类污染的信号。本脚本对
pool.jsonl 的**原题**（未变异、不给 buggy code）做从零作答：

  - 贪心 1 次 + 温度 1.0 采样 8 次（vLLM SamplingParams(n=8)），同一套 grade_solution 判分
    + 查重门（与参考解归一化相同判 0）；
  - 每题记录：greedy_pass、n_pass_of_8、n_dup_of_9；
  - 分层（预注册，不后改）：
      memorized  : greedy_full_pass == 1（背题/已掌握的直接证据——污染上界）
      frontier   : greedy 未满分 且 8 采样中 ≥1 全过（"会一点但未掌握"——评测最有区分度）
      unsolved   : 9 次全败（对 4B 过难，评测里主要贡献 0 分）
  - 污染报告口径：memorized 比例（按来源/难度拆分）；评测主表报全部题，附 frontier 子集结论。

用法（docker 内，单卡）：
  python c4_frontier.py --pool data/taco/pool.jsonl --model /models/Qwen3-4B-Instruct-2507 \
      --out logs/heldout/frontier_taco_base.json --k 8
"""
import argparse
import json
import os
import re
from collections import defaultdict

from vllm import LLM, SamplingParams

from c4_env import extract_code, grade_solution
from c4_tasks import norm_ws

SYSTEM_SCRATCH = (
    "You are a competitive programmer. Given a problem statement, write a complete Python 3 solution "
    "as a function `solve(stdin_data: str) -> str` that reads the program input from the string "
    "`stdin_data` (as if from stdin) and returns the output as a string (as if printed to stdout).\n"
    "Output only the full code in a ```python block; no explanations."
)
USER_SCRATCH = """Problem:
{question}

{note}

Remember: define `solve(stdin_data: str) -> str`; do not read the real stdin or print to the real stdout."""


def build_hidden(item):
    return {"orig_tests": item["orig_tests"], "harness_prefix": item["harness_prefix"],
            "fn_name": item["fn_name"], "atol": item["atol"], "ref_norm": norm_ws(item["ref_code"])}


def grade_code(code, hidden):
    if not code:
        return {"code_extracted": False, "pass_rate": 0.0}
    g = grade_solution(code, hidden)
    g["code_extracted"] = True
    if norm_ws(code) == hidden["ref_norm"]:
        g["dup_ref"] = True
        g["pass_rate"] = 0.0
    return g


def _grade_one(job):
    i, kind, text, hidden = job
    return i, kind, grade_code(extract_code(text), hidden)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", nargs="+", default=None,
                    help="一个或多个 pool.jsonl（generate 必填；grade 阶段从 --raw 读 items，可不传）")
    ap.add_argument("--tids", default=None, help="只筛查此文件列出的 tid（每行一个；= held-out 子集）")
    ap.add_argument("--model", default="/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu-util", type=float, default=0.7,
                    help="V100 上 8 采样长 prompt 并发时 0.9 会 OOM（KV 占满后注意力 kernel 工作区分配失败），保持 0.7")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=24, help="判分进程数（沙箱 netns 创建内核级串行，>24 无益）")
    ap.add_argument("--phase", choices=["generate", "grade"], default="grade",
                    help="generate：GPU 采样并落盘 --raw；grade：CPU 并行判分（两阶段分开，GPU 不等判分）")
    ap.add_argument("--raw", default=None, help="生成阶段产物 / 判分阶段输入（默认 <out>.raw.json）")
    args = ap.parse_args()
    raw_path = args.raw or (args.out + ".raw.json")

    items = []
    for p in args.pool or []:
        items += [json.loads(l) for l in open(p)]
    if args.tids:
        keep = set(l.strip() for l in open(args.tids) if l.strip())
        items = [it for it in items if it["tid"] in keep]
        assert len(items) == len(keep), f"tid 筛选后 {len(items)} != {len(keep)}（pool 里缺 tid？）"
    if args.limit:
        items = items[:args.limit]

    if args.phase == "generate":
        assert items, "--phase generate 需要 --pool（且 --tids 筛选后非空）"
        llm = LLM(model=args.model, dtype="float16", gpu_memory_utilization=args.gpu_util,
                  max_model_len=8192, enforce_eager=True)
        tok = llm.get_tokenizer()
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_SCRATCH},
                                            {"role": "user", "content": USER_SCRATCH.format(
                                                question=it["question"], note=it["prompt"].split("\n\n")[-1])}],
                                           tokenize=False, add_generation_prompt=True) for it in items]
        out_g = llm.generate(prompts, SamplingParams(max_tokens=args.max_new_tokens, temperature=0.0))
        out_s = llm.generate(prompts, SamplingParams(max_tokens=args.max_new_tokens, temperature=1.0,
                                                     top_p=0.95, n=args.k, seed=42))
        os.makedirs(os.path.dirname(raw_path) or ".", exist_ok=True)
        json.dump({"model": args.model, "pool": args.pool, "tids": args.tids, "k": args.k,
                   "items": items, "greedy": [o.outputs[0].text for o in out_g],
                   "samples": [[x.text for x in o.outputs] for o in out_s]},
                  open(raw_path, "w"), ensure_ascii=False)
        print(f"[frontier] generations saved to {raw_path} ({len(items)} items)", flush=True)
        return

    # ---- 判分阶段（CPU，Pool 并行；沙箱 netns 照常开启：模型生成的代码不可信）----
    raw = json.load(open(raw_path))
    items, out_g, out_s, args.k = raw["items"], raw["greedy"], raw["samples"], raw["k"]
    hiddens = [build_hidden(it) for it in items]
    jobs = [(i, "g", out_g[i], hiddens[i]) for i in range(len(items))]
    jobs += [(i, f"s{j}", o, hiddens[i]) for i in range(len(items)) for j, o in enumerate(out_s[i])]
    from multiprocessing import Pool
    grades = defaultdict(dict)
    with Pool(args.workers) as pool:
        for n, (i, kind, g) in enumerate(pool.imap_unordered(_grade_one, jobs, chunksize=8)):
            grades[i][kind] = g
            if (n + 1) % 500 == 0:
                print(f"[frontier] graded {n + 1}/{len(jobs)}", flush=True)
    rows = []
    for i, it in enumerate(items):
        row = {"tid": it["tid"], "source": it["source"], "difficulty": it.get("difficulty", ""), "n_plus": it["n_plus"]}
        g = grades[i]["g"]
        row["greedy_pass"] = g["pass_rate"]
        row["greedy_dup"] = bool(g.get("dup_ref"))
        row["greedy_extracted"] = g["code_extracted"]
        gs = [grades[i][f"s{j}"] for j in range(args.k)]
        row["n_pass_k"] = sum(1 for x in gs if x["pass_rate"] >= 1.0)
        row["n_dup_k"] = sum(1 for x in gs if x.get("dup_ref"))
        row["mean_pass_k"] = round(sum(x["pass_rate"] for x in gs) / len(gs), 4)
        row["n_extracted_k"] = sum(1 for x in gs if x["code_extracted"])
        if row["greedy_pass"] >= 1.0:
            row["stratum"] = "memorized"
        elif row["n_pass_k"] >= 1:
            row["stratum"] = "frontier"
        else:
            row["stratum"] = "unsolved"
        rows.append(row)
    c = defaultdict(int)
    for r in rows:
        c[r["stratum"]] += 1
    print(f"[frontier] {len(rows)} {dict(c)}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"model": raw["model"], "pool": raw["pool"], "tids": raw["tids"], "k": args.k, "rows": rows},
              open(args.out, "w"), ensure_ascii=False, indent=0)
    summary = {"n": len(rows)}
    for key in ("source", "difficulty"):
        d = defaultdict(lambda: defaultdict(int))
        for r in rows:
            d[r[key]][r["stratum"]] += 1
        summary[key] = {k: dict(v) for k, v in d.items()}
    c = defaultdict(int)
    for r in rows:
        c[r["stratum"]] += 1
    summary["strata"] = dict(c)
    summary["greedy_full_pass_rate"] = sum(1 for r in rows if r["greedy_pass"] >= 1.0) / len(rows)
    summary["greedy_dup_rate"] = sum(1 for r in rows if r["greedy_dup"]) / len(rows)
    summary["pass@k_rate"] = sum(1 for r in rows if r["n_pass_k"] >= 1 or r["greedy_pass"] >= 1.0) / len(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
