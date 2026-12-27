"""C4 池外 held-out 扩池 · Step2: 函数式题池 → AST 单点变异 → tasks/hidden（docker 内跑，CPU）

与 c4_tasks.build 同一套验收规则（可见测试必须失败、隐藏通过率 <0.95、资源型异常判废），
区别只在：
  (1) 输入是 c4_taco_pool.py 产出的 pool.jsonl 而非 MBPP parquet；
  (2) 逐题验证并行化（mp.Pool），600 题级建池在分钟级完成——c4_tasks 的 _guarded 是
      fork 子进程，不能在 daemonic worker 里调用，故这里改用 subprocess 沙盒（sandbox_exec）
      实现同样的验证；隐藏通过率直接用 c4_env.grade_solution（= 评测时的真实判分器，
      口径零漂移）；
  (3) 每题 rng 用字符串种子 `f"{seed}:{tid}"`——可复现且不依赖进程级 hash 随机化。

用法（docker 内）：
  python c4_ext_build.py --pool data/taco/pool.jsonl --out data/c4_taco --seed 42 --workers 48
  python c4_ext_build.py --pool data/apps/pool.jsonl --out data/c4_apps --seed 42 --workers 48
产出：<out>/tasks.jsonl / hidden.jsonl / build_stats.json（schema 与 data/c4 完全一致，c4_rollout 直接可用）
"""
import argparse
import json
import os
import random
import time
from multiprocessing import Pool

import c4_env
from c4_env import grade_solution, sandbox_exec
from c4_tasks import make_mutants, norm_ws

# 建池只跑参考解 + 单点变异体（可信代码），关闭 unshare 网络隔离——
# 3.10 内核 netns 创建串行，并发下会把沙盒拖成假超时。RLIMIT 照常。
c4_env._UNSHARE_OK = False

MAX_PLUS_RATE = 0.95
VISIBLE_TIMEOUT = 5


def visible_fails(mut, visible_test):
    """变异体 + 可见 assert。返回 (must_fail: True/False, timed_out)。
    True = 可见测试失败（合格变异体方向）；False = 可见测试通过（弃）；timed_out → 弃。"""
    script = (mut + "\n\ntry:\n    " + visible_test +
              "\n    print('VISIBLE_TEST: PASSED')\nexcept Exception:\n    print('VISIBLE_TEST: FAILED')\n")
    r = sandbox_exec(script, VISIBLE_TIMEOUT)
    return ("VISIBLE_TEST: PASSED" not in r["stdout"], r["timed_out"])


def _build_one(args):
    """单题：变异 → 验证 → (task, hidden, stat)。无有效变异体返回 (None, None, stat)"""
    item, seed = args
    rng = random.Random(f"{seed}:{item['tid']}")
    st = {"tid": item["tid"], "tried": 0, "rej_visible_pass": 0, "rej_visible_blown": 0,
          "rej_plus_rate": 0, "rej_grade_blown": 0}
    hidden_dict = {"orig_tests": item["orig_tests"], "harness_prefix": item["harness_prefix"],
                   "fn_name": item["fn_name"], "atol": item["atol"]}
    for mut in make_mutants(item["ref_code"], rng, k=8):
        st["tried"] += 1
        must_fail, to = visible_fails(mut, item["visible_test"])
        if to:
            st["rej_visible_blown"] += 1
            continue
        if not must_fail:
            st["rej_visible_pass"] += 1
            continue
        g = grade_solution(mut, hidden_dict)
        if g["timed_out"] or not g["code_ok"]:
            st["rej_grade_blown"] += 1
            continue
        rate, n_plus = g["pass_rate"], g["n_plus"]
        if not (0.0 <= rate < MAX_PLUS_RATE):
            st["rej_plus_rate"] += 1
            continue
        # 用真实沙盒生成"失败输出"展示文本（与 c4_tasks.build / rollout 反馈同格式）
        r = sandbox_exec(mut + "\n\ntry:\n    " + item["visible_test"] +
                         "\nexcept Exception:\n    import traceback; traceback.print_exc(limit=2)\n",
                         timeout=VISIBLE_TIMEOUT)
        fail_output = (r["stdout"] + r["stderr"]).strip()[-800:] or "(no output)"
        tid = item["tid"]
        task = {
            "task_id": tid, "source": item["source"], "difficulty": item.get("difficulty", ""),
            "prompt": item["prompt"], "func_name": item["fn_name"],
            "buggy_code": mut, "visible_test": item["visible_test"],
            "fail_output": fail_output, "n_plus": n_plus,
            "mut_plus_rate": round(rate, 4),      # 难度标签，不进 prompt
        }
        hidden = {
            "task_id": tid, "ref_code": item["ref_code"], "fn_name": item["fn_name"],
            "ref_norm": norm_ws(item["ref_code"]),  # rollout 查重用（与参考解相同判 0）
            "orig_tests": item["orig_tests"],
            "harness_prefix": item["harness_prefix"], "atol": item["atol"], "plus_ok": True,
        }
        st["ok"] = True
        return task, hidden, st
    return None, None, st


def build_from_pool(pool_path, out_dir, seed=42, workers=48):
    items = [json.loads(l) for l in open(pool_path)]
    print(f"[ext_build] pool={len(items)} from {pool_path}", flush=True)
    tasks, hidden, stats, rej = [], [], {"built": 0}, []
    agg = {"tried": 0, "rej_visible_pass": 0, "rej_visible_blown": 0, "rej_plus_rate": 0, "rej_grade_blown": 0}
    t0 = time.time()
    with Pool(workers) as pool:
        for k, (task, hid, st) in enumerate(pool.imap_unordered(_build_one, [(it, seed) for it in items])):
            for key in agg:
                agg[key] += st.get(key, 0)
            if task is None:
                stats["no_valid_mutant"] = stats.get("no_valid_mutant", 0) + 1
                rej.append(st)
                continue
            tasks.append(task)
            hidden.append(hid)
            stats["built"] += 1
            by = stats.setdefault("by_source", {})
            by[task["source"]] = by.get(task["source"], 0) + 1
            byd = stats.setdefault("by_difficulty", {})
            byd[task.get("difficulty", "")] = byd.get(task.get("difficulty", ""), 0) + 1
            if (k + 1) % 50 == 0:
                print(f"[ext_build] {k + 1}/{len(items)} built={stats['built']} {time.time()-t0:.0f}s", flush=True)
    tasks.sort(key=lambda t: t["task_id"])
    hidden.sort(key=lambda h: h["task_id"])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "tasks.jsonl"), "w") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "hidden.jsonl"), "w") as f:
        for h in hidden:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    stats.update(agg)
    stats["pool"] = len(items)
    stats["mut_plus_rate_mean"] = (sum(t["mut_plus_rate"] for t in tasks) / len(tasks)) if tasks else None
    with open(os.path.join(out_dir, "build_stats.json"), "w") as f:
        json.dump({"stats": stats, "rejected": rej}, f, ensure_ascii=False, indent=1)
    print(json.dumps({"stats": stats, "out": out_dir, "elapsed_s": round(time.time() - t0)}, ensure_ascii=False, indent=1))
    return tasks, hidden


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()
    build_from_pool(args.pool, args.out, args.seed, args.workers)
