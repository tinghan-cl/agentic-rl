"""C4 池外 held-out 扩池 · Step1: TACO / APPS 程序级题 → 函数式题池（docker 内跑，CPU only）

动机（PREREG_V2.md §2）：train89 训练/评测同池、LCB 池外仅 21 题，n=89 时 +2.2pt = 2 道题、
统计上不可区分。需要一个**从未参与任何训练**、规模 ≥300 的 held-out 集，所有对照报配对 CI。

TACO（BAAI/TACO test 1000 题，五档各 200）与 APPS（codeparrot/apps test 5000 题）都是
stdin/stdout 竞赛程序，与现有函数级沙盒（buggy function + 可见 assert）不同构。本脚本做
**程序→函数**封装：

    import sys, io
    def _norm(s): ...                      # 可见 assert / 隐藏 harness 同一个归一化
    def solve(stdin_data: str) -> str:
        _in, _out = io.StringIO(stdin_data), io.StringIO()
        _old = (sys.stdin, sys.stdout)
        sys.stdin, sys.stdout = _in, _out
        try:
            <原程序缩进 8 格，main 守卫已展开>
        finally:
            sys.stdin, sys.stdout = _old
        return _out.getvalue()

- 原程序的 import / 顶层 def 自然工作；`if __name__ == '__main__':` 守卫用 AST 展开
  （c4_tasks 的验证器与 c4_env 的判分沙盒 __name__ 不同，不能依赖任何一方）；
- 封装语义是否被破坏（sys.stdin.buffer 直读 fd、special judge 多解等）**不靠人工判断**：
  参考解必须在选中测试上全过且无超时，否则弃题；弃题原因计数落盘（透明）；
- 输出比较：逐行 rstrip + 整体 strip 的归一化精确匹配（竞争性评测口径），
  可见 assert / 隐藏 harness / 构建验证三处用**同一个** _norm，防口径漂移；
- ref_code 统一经 ast.unparse 归一化：变异体与参考解同格式，查重门（norm_ws 相等判 0）
  才能拦住"只改一个 token 后照抄"的退化提交。

测试选择（预注册，不后改）：每题 ≤30 个 case；按输入大小排序后等距分层抽样（首个 case
= 题目样例，必选，作可见测试）；单 case 输入 ≤20KB、输出 ≤8KB；参考解单 case ≤3s。
候选解按长度升序最多 8 个，取**全过者中最短**的作参考解。

用法（docker 内，CPU）：
  python c4_taco_pool.py --source taco --path data/taco/ALL/test-00000-of-00001.parquet \
      --difficulties EASY,MEDIUM,MEDIUM_HARD --out data/taco/pool.jsonl
  python c4_taco_pool.py --source apps --path data/apps/test.jsonl \
      --difficulties introductory,interview --out data/apps/pool.jsonl
"""
import argparse
import ast
import json
import os
import time
from multiprocessing import Pool

import c4_env
from c4_env import sandbox_exec

# 建池只跑**官方题解**（可信代码），不需要网络隔离：关掉 unshare。
# 实测（3.10 内核）netns 创建是内核级串行的：24 并发下 unshare 平均 2.2s/次、最长 4.6s，
# 把 3s 的单 case 超时打成假超时（24 workers 时 159/290 超时，1 worker 时 0/290）。
# RLIMIT（CPU/内存/禁写）照常生效；rollout 判分路径（c4_env 自身）不受影响。
c4_env._UNSHARE_OK = False

MAX_IN_BYTES = 20_000
MAX_OUT_BYTES = 8_000
PER_TEST_TIMEOUT = 3          # 参考解单 case 超时（秒）
MAX_SOLUTION_TRIALS = 8       # 每题最多尝试的候选解数（按长度升序）
MAX_TESTS = 30

INTERFACE_NOTE = (
    "[Interface] The implementation defines `solve(stdin_data: str) -> str`: a stdin/stdout "
    "program wrapped as a function. Keep the wrapper (`solve`, `_norm`) and fix the program "
    "logic so the output matches the expected stdout."
)


def norm_out(s: str) -> str:
    """输出归一化：逐行 rstrip + 整体 strip。可见 assert / 隐藏 harness / 构建验证三处共用。"""
    return "\n".join(l.rstrip() for l in s.splitlines()).strip()


NORM_SRC = ("def _norm(s):\n"
            "    return '\\n'.join(l.rstrip() for l in s.splitlines()).strip()")


def unwrap_main_guard(prog: str):
    """AST 展开 `if __name__ == '__main__':` 守卫（body 提升到顶层）；解析失败返回 None"""
    try:
        tree = ast.parse(prog)
    except SyntaxError:
        return None
    body = []
    for node in tree.body:
        if isinstance(node, ast.If):
            t = node.test
            if _is_main_test(t):
                body.extend(node.body)
                continue
        body.append(node)
    tree.body = body
    return ast.unparse(tree)


def _is_main_test(t):
    if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)
            and len(t.comparators) == 1):
        return False
    l, r = t.left, t.comparators[0]
    def is_name(n):
        return isinstance(n, ast.Name) and n.id == "__name__"
    def is_main(n):
        return isinstance(n, ast.Constant) and n.value == "__main__"
    return (is_name(l) and is_main(r)) or (is_main(l) and is_name(r))


def wrap_program(prog_src: str) -> str:
    """已展开 main 守卫、已 unparse 的程序 → 完整参考解源码（import + _norm + solve 封装）"""
    lines = prog_src.split("\n")
    body = "\n".join(("        " + l) if l.strip() else "" for l in lines)
    src = ("import sys, io\n\n" + NORM_SRC + "\n\n\n"
           "def solve(stdin_data: str) -> str:\n"
           "    _in, _out = io.StringIO(stdin_data), io.StringIO()\n"
           "    _old = (sys.stdin, sys.stdout)\n"
           "    sys.stdin, sys.stdout = _in, _out\n"
           "    try:\n"
           f"{body}\n"
           "    finally:\n"
           "        sys.stdin, sys.stdout = _old\n"
           "    return _out.getvalue()\n")
    return ast.unparse(ast.parse(src))      # 归一化格式（与 make_mutants 的 unparse 同口径）


def visible_assert(stdin: str, expected_norm: str) -> str:
    return f"assert _norm(solve({stdin!r})) == {expected_norm!r}"


def make_harness_prefix(tests):
    """隐藏 harness：c4_env.grade_solution 约定（inputs / results / assertion(got, exp, atol)）"""
    inputs = ",\n".join("(" + json.dumps(t["stdin"]) + ",)" for t in tests)
    results = ",\n".join(json.dumps(t["stdout_norm"]) for t in tests)
    return (NORM_SRC + "\n\n"
            "def assertion(got, exp, atol=0):\n"
            "    assert _norm(got) == exp, 'output mismatch'\n\n"
            f"inputs = [{inputs}]\n\nresults = [{results}]\n")


def _select_tests(io_obj):
    """分层抽样：按输入大小排序，等距取 MAX_TESTS-1 个；首个 case（题目样例）必选"""
    pairs = list(zip(io_obj["inputs"], io_obj["outputs"]))
    pairs = [(i, o) for i, o in pairs
             if isinstance(i, str) and isinstance(o, str)
             and len(i) <= MAX_IN_BYTES and len(o) <= MAX_OUT_BYTES]
    if not pairs:
        return []
    first, rest = pairs[0], pairs[1:]
    rest.sort(key=lambda p: len(p[0]))
    n_rest = min(len(rest), MAX_TESTS - 1)
    if n_rest:
        step = len(rest) / n_rest
        rest = [rest[min(len(rest) - 1, int(k * step))] for k in range(n_rest)]
    return [first] + rest


def _check_one(args):
    """(code, stdin, exp_norm) → (ok, timed_out)。沙盒里跑 solve(stdin) 并比较归一化输出。"""
    code, stdin, exp_norm = args
    script = code + f"\n\n_got = _norm(solve({stdin!r}))\nprint('RC_OK', _got == {exp_norm!r})\n"
    r = sandbox_exec(script, PER_TEST_TIMEOUT)
    return ("RC_OK True" in r["stdout"], r["timed_out"])


def load_items(source, path, difficulties):
    """TACO parquet / APPS jsonl → 统一 item dict {pid, tid, difficulty, question, url, date, io_obj, sols}"""
    items = []
    if source == "taco":
        import pandas as pd
        df = pd.read_parquet(path)
        df = df[df["difficulty"].isin(difficulties)]
        for pid, row in enumerate(df.to_dict("records")):
            if row["difficulty"] not in difficulties:
                continue
            try:
                io_obj = json.loads(row["input_output"]) if isinstance(row["input_output"], str) else row["input_output"]
                sols = json.loads(row["solutions"]) if isinstance(row["solutions"], str) else row["solutions"]
            except Exception:
                continue
            items.append({"pid": pid, "tid": f"taco_{pid:04d}", "source": "taco",
                          "difficulty": row["difficulty"], "question": row["question"],
                          "url": row.get("url", ""), "date": str(row.get("date", "")),
                          "io_obj": io_obj, "sols": sols})
    elif source == "apps":
        n_skipped = 0
        with open(path) as f:
            for pid, l in enumerate(f):
                d = json.loads(l)
                if d["difficulty"] not in difficulties:
                    continue
                try:
                    io_obj = json.loads(d["input_output"])
                    sols = json.loads(d["solutions"])
                except Exception:
                    n_skipped += 1
                    continue
                items.append({"pid": d.get("id", pid), "tid": f"apps_{d.get('id', pid)}", "source": "apps",
                              "difficulty": d["difficulty"], "question": d["question"],
                              "url": d.get("url", ""), "date": "", "io_obj": io_obj, "sols": sols})
        print(f"[load] apps: invalid input_output/solutions skipped={n_skipped}", flush=True)
    else:
        raise ValueError(source)
    return items


def _prep_problem(args):
    """单题：选测试 → 候选解封装（main 守卫展开 + unparse）"""
    item, = args
    try:
        tests = _select_tests(item["io_obj"])
    except Exception:
        return None, "io_shape_error"
    if len(tests) < 5:
        return None, "too_few_tests"
    sols = [s for s in item["sols"] if isinstance(s, str) and s.strip()]
    sols.sort(key=len)
    cands = []
    for prog in sols[:MAX_SOLUTION_TRIALS]:
        unwrapped = unwrap_main_guard(prog)
        if unwrapped is None:
            continue
        try:
            cands.append(wrap_program(unwrapped))
        except SyntaxError:
            continue
    if not cands:
        return None, "no_parseable_solution"
    norm_tests = [{"stdin": i, "stdout_norm": norm_out(o)} for i, o in tests]
    return {"item": item, "tests": norm_tests, "cands": cands}, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["taco", "apps"], default="taco")
    ap.add_argument("--path", default="data/taco/ALL/test-00000-of-00001.parquet")
    ap.add_argument("--out", default="data/taco/pool.jsonl")
    ap.add_argument("--difficulties", default="EASY,MEDIUM,MEDIUM_HARD")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 题（调试）")
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()
    difficulties = set(args.difficulties.split(","))

    items = load_items(args.source, args.path, difficulties)
    if args.limit:
        items = items[:args.limit]
    print(f"pool[{args.source}]: {len(items)} problems ({args.difficulties})", flush=True)

    stats, reject_detail = {}, []
    def bump(k, n=1):
        stats[k] = stats.get(k, 0) + n

    t0 = time.time()
    with Pool(args.workers) as pool:
        # --- 阶段 A：解析 + 候选解封装 + 首 case 快筛 ---
        prepped = []
        for rec, why in pool.imap_unordered(_prep_problem, [(it,) for it in items]):
            bump(why if rec is None else "prepped")
            if rec is not None:
                prepped.append(rec)
        first_jobs = [(k, ci, p["cands"][ci], p["tests"][0]) for k, p in enumerate(prepped)
                      for ci in range(len(p["cands"]))]
        first_ok = {}
        for (k, ci, _, _), (ok, _) in zip(first_jobs, pool.map(_check_one, [
                (c, t["stdin"], t["stdout_norm"]) for _, _, c, t in first_jobs])):
            first_ok[(k, ci)] = ok
        print(f"[A] prepped={len(prepped)} stats={json.dumps(stats)} {time.time()-t0:.0f}s", flush=True)

        # --- 阶段 B：首 case 通过的候选解**全部并行**跑其余 case；每题取全过者中最短 ---
        jobs, keys = [], []
        for k, p in enumerate(prepped):
            for ci in range(len(p["cands"])):
                if not first_ok[(k, ci)]:
                    continue
                for t in p["tests"][1:]:
                    jobs.append((p["cands"][ci], t["stdin"], t["stdout_norm"]))
                    keys.append((k, ci))
        print(f"[B] jobs={len(jobs)}", flush=True)
        res = pool.map(_check_one, jobs, chunksize=4)
        per = {}
        for key, r in zip(keys, res):
            per.setdefault(key, []).append(r)
        out = []
        for k, p in enumerate(prepped):
            item, tests = p["item"], p["tests"]
            passing = [ci for ci in range(len(p["cands"])) if first_ok[(k, ci)]
                       and all(ok and not to for ok, to in per.get((k, ci), []))]
            if not passing:
                # 诊断：最短候选的失败模式（超时 vs 不匹配），透明落盘
                cands_ok = [ci for ci in range(len(p["cands"])) if first_ok[(k, ci)]]
                if not cands_ok:
                    bump("no_solution_passes_first")
                    reject_detail.append({"tid": item["tid"], "why": "first_case_fail"})
                    continue
                rs = per.get((k, cands_ok[0]), [])
                bump("no_solution_passes_all")
                reject_detail.append({"tid": item["tid"], "why": "all_cases_fail", "n_cands": len(cands_ok),
                                      "best_cand_timeouts": sum(1 for _, to in rs if to),
                                      "best_cand_mismatch": sum(1 for ok, to in rs if not ok and not to),
                                      "n_tests": len(rs)})
                continue
            ci = passing[0]        # 候选按长度升序 → 第一个全过者即最短
            out.append({
                "tid": item["tid"], "source": item["source"],
                "difficulty": item["difficulty"], "question": item["question"].strip(),
                "url": item["url"], "date": item["date"],
                "prompt": item["question"].strip() + "\n\n" + INTERFACE_NOTE,
                "ref_code": p["cands"][ci], "fn_name": "solve",
                "visible_test": visible_assert(tests[0]["stdin"], tests[0]["stdout_norm"]),
                "harness_prefix": make_harness_prefix(tests), "atol": 0,
                "n_plus": len(tests), "plus_ok": True,
                "orig_tests": [visible_assert(tests[0]["stdin"], tests[0]["stdout_norm"])],
                "n_tests_total": len(item["io_obj"]["inputs"]), "cand_rank": ci,
            })
            bump("ok")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.sort(key=lambda r: str(r["tid"]))
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out.replace(".jsonl", "_rejected.json"), "w") as f:
        json.dump(reject_detail, f, ensure_ascii=False, indent=0)
    n_tests = [r["n_plus"] for r in out]
    by_diff, by_src = {}, {}
    for r in out:
        by_diff[r["difficulty"]] = by_diff.get(r["difficulty"], 0) + 1
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    print(json.dumps({"stats": stats, "n_out": len(out), "by_difficulty": by_diff, "by_source": by_src,
                      "tests_min_med_max": [min(n_tests), sorted(n_tests)[len(n_tests) // 2], max(n_tests)] if n_tests else None,
                      "elapsed_s": round(time.time() - t0), "out": args.out}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
