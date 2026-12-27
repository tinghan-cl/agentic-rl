"""C4 v2 池外 held-out 题集组装（PREREG_V2.md §2.1 / §2.2）

held-out-ALL = TACO 全部建成题（273）∪ APPS 按难度比例分层抽样的固定子集（seed 42，默认 277）
→ 约 550 题，两个来源体量相当；评测口径与 train89 完全一致（c4_rollout 原样）。
frontier 子集 = 基座从零筛查（c4_frontier.py）后 stratum != unsolved 的题，评测里作次要结论。

用法（宿主机，纯标准库）：
  python c4_heldout.py select --taco data/c4_taco --apps data/c4_apps --out data/heldout --n-apps 277
  python c4_heldout.py frontier --heldout data/heldout --frontier logs/heldout/frontier_heldout_base.json
"""
import argparse
import json
import os
import random
from collections import defaultdict


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def dump_jsonl(rows, p):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def select(taco_dir, apps_dir, out_dir, n_apps, seed):
    taco_tasks, taco_hidden = load_jsonl(f"{taco_dir}/tasks.jsonl"), load_jsonl(f"{taco_dir}/hidden.jsonl")
    apps_tasks, apps_hidden = load_jsonl(f"{apps_dir}/tasks.jsonl"), load_jsonl(f"{apps_dir}/hidden.jsonl")
    assert len(taco_tasks) == len(taco_hidden) and len(apps_tasks) == len(apps_hidden)
    # 按难度比例分层（seed 固定；task_id 排序后抽样，保证可复现）
    by_d = defaultdict(list)
    for t in sorted(apps_tasks, key=lambda x: x["task_id"]):
        by_d[t["difficulty"]].append(t)
    N = len(apps_tasks)
    quota = {d: n_apps * len(v) / N for d, v in by_d.items()}
    take = {d: int(round(q)) for d, q in quota.items()}
    diff = n_apps - sum(take.values())
    order = sorted(by_d, key=lambda d: -(quota[d] - take[d]) if diff > 0 else (quota[d] - take[d]))
    for d in order[:abs(diff)]:
        take[d] += 1 if diff > 0 else -1
    rng = random.Random(seed)
    picked = []
    for d in sorted(by_d):
        picked += rng.sample(by_d[d], take[d])
    picked_ids = set(t["task_id"] for t in picked)
    tasks = taco_tasks + picked
    hidden = taco_hidden + [h for h in apps_hidden if h["task_id"] in picked_ids]
    hid_by_id = {h["task_id"]: h for h in hidden}
    tasks = [t for t in tasks if t["task_id"] in hid_by_id]
    hidden = [hid_by_id[t["task_id"]] for t in tasks]
    os.makedirs(out_dir, exist_ok=True)
    dump_jsonl(tasks, f"{out_dir}/tasks.jsonl")
    dump_jsonl(hidden, f"{out_dir}/hidden.jsonl")
    with open(f"{out_dir}/tids.txt", "w") as f:
        f.write("\n".join(t["task_id"] for t in tasks) + "\n")
    src, cnt = defaultdict(int), defaultdict(int)
    for t in tasks:
        src[t["source"]] += 1
        cnt[f"{t['source']}/{t['difficulty']}"] += 1
    comp = {"n_total": len(tasks), "seed": seed, "n_apps_requested": n_apps, "apps_quota": take,
            "apps_pool_total": N, "taco_total": len(taco_tasks), "by_source": dict(sorted(src.items())),
            "by_source_difficulty": dict(sorted(cnt.items()))}
    json.dump(comp, open(f"{out_dir}/composition.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(comp, ensure_ascii=False, indent=1))


def frontier_subset(heldout_dir, frontier_json):
    fr = json.load(open(frontier_json))
    stratum = {r["tid"]: r["stratum"] for r in fr["rows"]}
    tasks = load_jsonl(f"{heldout_dir}/tasks.jsonl")
    hidden = {h["task_id"]: h for h in load_jsonl(f"{heldout_dir}/hidden.jsonl")}
    keep = [t for t in tasks if stratum.get(t["task_id"]) in ("memorized", "frontier")]
    missing = [t["task_id"] for t in tasks if t["task_id"] not in stratum]
    assert not missing, f"frontier 结果缺 {len(missing)} 题，例如 {missing[:3]}"
    dump_jsonl(keep, f"{heldout_dir}/tasks_frontier.jsonl")
    dump_jsonl([hidden[t["task_id"]] for t in keep], f"{heldout_dir}/hidden_frontier.jsonl")
    c = defaultdict(int)
    for t in keep:
        c[f"{t['source']}/{stratum[t['task_id']]}"] += 1
    print(json.dumps({"n_frontier_subset": len(keep), "of": len(tasks), "by": dict(sorted(c.items()))},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("select")
    s.add_argument("--taco", default="data/c4_taco")
    s.add_argument("--apps", default="data/c4_apps")
    s.add_argument("--out", default="data/heldout")
    s.add_argument("--n-apps", type=int, default=277)
    s.add_argument("--seed", type=int, default=42)
    f = sub.add_parser("frontier")
    f.add_argument("--heldout", default="data/heldout")
    f.add_argument("--frontier", required=True)
    a = ap.parse_args()
    if not a.cmd:
        ap.error("需要子命令 select / frontier")
    if a.cmd == "select":
        select(a.taco, a.apps, a.out, a.n_apps, a.seed)
    else:
        frontier_subset(a.heldout, a.frontier)
