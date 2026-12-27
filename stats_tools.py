"""配对统计工具（纯标准库，宿主机 / docker 均可跑）—— PREREG_V2.md §3 的统计口径

动机：既有报告只有点估计（train89 n=89：+2.2pt = 2 道题；LCB n=21），无法区分"真效应"与
"两道题的抖动"。本工具对**同一题集**上的多份 c4_rollout 结果（--out 落盘的 results.json）
做逐题配对分析：

  指标（每系统）
    - avg_pass      逐题 pass_rate 均值（G>1 时先在题内平均）
    - full_pass     pass_rate==1.0 的题占比 + Wilson 95% CI
    - pass@k        无偏估计 1 − C(n−c,k)/C(n,k)（G≥k 时可用；Chen et al. 2021）
  配对检验（每个系统 vs --ref）
    - Δavg_pass     逐题差均值 + **配对 bootstrap 95% CI**（按题重采样 10000 次）
                    + **符号翻转置换检验**双侧 p（10000 次，零假设：差值对称于 0）
    - Δfull_pass    二元差 + **精确 McNemar**（discordant 二项检验）+ 配对 bootstrap CI
    - 胜/负/平       逐题 pass_rate 比较计数
  多系统校正：Holm–Bonferroni（对 m 个对照的 p 值）

用法：
  python stats_tools.py --ref base.json --sys grpo.json=GRPO-iter1 gigpo.json=GiGPO-iter1 \
      --out logs/heldout_stats.json --md logs/heldout_stats.md [--boot 10000 --seed 0]
输入格式：c4_rollout.py --out 的 results.json（list，每项含 task_id / grade.pass_rate），
或 train 脚本的 iter*_rollouts.jsonl（每行同构，含 task_id）。
"""
import argparse
import json
import math
import os
import random
from collections import defaultdict


# ---------------- 输入 ----------------
def load_results(path):
    """results.json / rollouts.jsonl → {task_id: [pass_rate, ...]}"""
    if path.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(path) if l.strip()]
    else:
        rows = json.load(open(path))
    per = defaultdict(list)
    for r in rows:
        g = r.get("grade") or {}
        pr = g.get("pass_rate")
        if pr is None:
            pr = 0.0 if not r.get("r_pass") else float(r["r_pass"])
        per[str(r["task_id"])].append(float(pr))
    return dict(per)


# ---------------- 点估计 ----------------
def per_task_means(per):
    return {t: sum(v) / len(v) for t, v in per.items()}


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def comb(n, k):
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    num = 1
    for i in range(k):
        num = num * (n - i) // (i + 1)
    return num


def pass_at_k(per, k):
    """无偏 pass@k：对每题 1 − C(n−c,k)/C(n,k)，题间平均"""
    vals = []
    for t, v in per.items():
        n, c = len(v), sum(1 for x in v if x >= 1.0)
        if n < k:
            continue
        vals.append(1.0 - comb(n - c, k) / comb(n, k))
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


# ---------------- 配对检验 ----------------
def paired_bootstrap_ci(diffs, n_boot=10000, seed=0, alpha=0.05):
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def signflip_p(diffs, n_perm=10000, seed=1):
    """双侧符号翻转置换 p 值：|mean| 不小于观测的比例（含观测本身）"""
    rng = random.Random(seed)
    n = len(diffs)
    obs = abs(sum(diffs) / n)
    cnt = 0
    for _ in range(n_perm):
        s = 0.0
        for d in diffs:
            s += d if rng.random() < 0.5 else -d
        if abs(s / n) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def exact_mcnemar(b, c):
    """discordant 二项精确检验（b = ref 败/系统胜，c = ref 胜/系统败），双侧"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * p)


def holm(pvals):
    """Holm–Bonferroni 校正，返回 {label: (p_raw, p_adj, reject@0.05)}"""
    m = len(pvals)
    order = sorted(pvals.items(), key=lambda kv: kv[1])
    out, running = {}, 0.0
    for rank, (lab, p) in enumerate(order):
        adj = min(1.0, (m - rank) * p)
        running = max(running, adj)
        out[lab] = (p, running, running < 0.05)
    return out


def compare(ref_means, sys_means, n_boot, seed):
    tasks = sorted(set(ref_means) & set(sys_means))
    diffs = [sys_means[t] - ref_means[t] for t in tasks]
    n = len(diffs)
    mean_d = sum(diffs) / n if n else 0.0
    lo, hi = paired_bootstrap_ci(diffs, n_boot, seed) if n else (0.0, 0.0)
    p_flip = signflip_p(diffs, n_boot, seed + 1) if n else 1.0
    b = sum(1 for t in tasks if sys_means[t] >= 1.0 and ref_means[t] < 1.0)
    c = sum(1 for t in tasks if ref_means[t] >= 1.0 and sys_means[t] < 1.0)
    d_full = [1.0 if sys_means[t] >= 1.0 else 0.0 for t in tasks]
    r_full = [1.0 if ref_means[t] >= 1.0 else 0.0 for t in tasks]
    fd = [a - b_ for a, b_ in zip(d_full, r_full)]
    flo, fhi = paired_bootstrap_ci(fd, n_boot, seed + 2) if n else (0.0, 0.0)
    wins = sum(1 for d in diffs if d > 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    return {
        "n_pairs": n,
        "delta_avg_pass": mean_d, "delta_avg_pass_ci95": [lo, hi], "signflip_p": p_flip,
        "delta_full_pass": sum(fd) / n if n else 0.0, "delta_full_pass_ci95": [flo, fhi],
        "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": exact_mcnemar(b, c),
        "wins": wins, "losses": losses, "ties": n - wins - losses,
        "ci_excludes_zero": (lo > 0 or hi < 0),
    }


def analyze(ref_path, sys_paths_labels, n_boot=10000, seed=0):
    ref_per = load_results(ref_path)
    ref_means = per_task_means(ref_per)
    report = {"ref": {"path": ref_path, "n_tasks": len(ref_means)}, "systems": {}}
    for path, label in sys_paths_labels:
        per = load_results(path)
        means = per_task_means(per)
        Gs = sorted({len(v) for v in per.values()})
        n = len(means)
        full = sum(1 for v in means.values() if v >= 1.0)
        entry = {
            "path": path, "n_tasks": n, "n_samples_per_task": Gs,
            "avg_pass": sum(means.values()) / n if n else 0.0,
            "full_pass": full / n if n else 0.0, "full_pass_wilson95": wilson(full, n),
            "submit_rate": None,
        }
        for k in (1, 2, 4, 8):
            if k <= max(Gs):
                pak, nk = pass_at_k(per, k)
                if pak is not None:
                    entry[f"pass@{k}"] = pak
        entry["vs_ref"] = compare(ref_means, means, n_boot, seed)
        entry["vs_ref"]["n_shared_tasks"] = len(set(ref_means) & set(means))
        report["systems"][label] = entry
    holm_p = holm({lab: e["vs_ref"]["signflip_p"] for lab, e in report["systems"].items()})
    for lab, e in report["systems"].items():
        e["vs_ref"]["signflip_p_holm"], e["vs_ref"]["signflip_reject005_holm"] = holm_p[lab][1], holm_p[lab][2]
    report["config"] = {"n_boot": n_boot, "seed": seed}
    return report


def to_markdown(rep, title="Held-out 配对统计"):
    L = [f"## {title}", "",
         f"参考系统：`{rep['ref']['path']}`（n={rep['ref']['n_tasks']}）；bootstrap {rep['config']['n_boot']} 次，seed {rep['config']['seed']}。",
         "", "| 系统 | n | avg_pass | full_pass [Wilson95] | Δavg_pass [配对 bootstrap 95% CI] | sign-flip p (Holm) | Δfull_pass | McNemar b/c p | 胜/负/平 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for lab, e in rep["systems"].items():
        v = e["vs_ref"]
        w = e["full_pass_wilson95"]
        L.append(f"| {lab} | {e['n_tasks']} | {e['avg_pass']:.4f} | {w[0]:.3f} [{w[1]:.3f}, {w[2]:.3f}] | "
                 f"{v['delta_avg_pass']:+.4f} [{v['delta_avg_pass_ci95'][0]:+.4f}, {v['delta_avg_pass_ci95'][1]:+.4f}] | "
                 f"{v['signflip_p_holm']:.4f} | {v['delta_full_pass']:+.3f} | "
                 f"{v['mcnemar_b']}/{v['mcnemar_c']} p={v['mcnemar_p']:.4f} | {v['wins']}/{v['losses']}/{v['ties']} |")
    for k in (1, 2, 4, 8):
        if any(f"pass@{k}" in e for e in rep["systems"].values()):
            L += ["", f"pass@{k}: " + ", ".join(f"{lab}={e[f'pass@{k}']:.3f}" for lab, e in rep["systems"].items() if f"pass@{k}" in e)]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--sys", nargs="+", required=True, help="path=label ...")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--title", default="Held-out 配对统计")
    args = ap.parse_args()
    pairs = [(p.split("=", 1) if "=" in p else (p, os.path.basename(p))) for p in args.sys]
    rep = analyze(args.ref, pairs, args.boot, args.seed)
    md = to_markdown(rep, args.title)
    print(md)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(rep, open(args.out, "w"), ensure_ascii=False, indent=1)
    if args.md:
        os.makedirs(os.path.dirname(args.md) or ".", exist_ok=True)
        open(args.md, "w").write(md)
