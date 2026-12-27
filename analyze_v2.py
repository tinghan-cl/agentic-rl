"""C4 v2 结果汇总 + 配对统计（PREREG_V2.md §2.3 / §5；宿主机 python3 即可，纯标准库）

输入：
  - 既有 checkpoint 的 held-out / train89 贪心结果  logs/heldout/{heldout,train89}_<name>.json
  - 新臂逐轮结果  checkpoints/c4_v2_<arm>/eval_{heldout,train89}_iter<k>_<arm>.json
  - 污染分层      logs/heldout/frontier_heldout_base.json（frontier 子集 = memorized ∪ frontier）
输出：--out json（stats_tools.analyze 的完整结构）+ --md markdown 表。

用法：python3 analyze_v2.py [--boot 10000] [--seed 0] --out logs/v2/analysis.json --md logs/v2/analysis.md
"""
import argparse
import glob
import json
import os

import stats_tools as S

HELD = "logs/heldout"
FRONTIER_JSON = f"{HELD}/frontier_heldout_base.json"
EXISTING = ["base", "rft", "replay_R0", "replay_R1", "grpo_it0", "grpo_it1", "grpo_it2", "grpo_it3",
            "gigpo_it0", "gigpo_it1", "gigpo_it2", "gigpo_it3"]
ARMS = ["R0", "G1", "T1", "T2"]


def exists(path):
    return os.path.exists(path) and os.path.getsize(path) > 0


def load(path):
    return S.load_results(path)


def restrict(d, tids):
    return {k: v for k, v in d.items() if k in tids}


def verdict(v, expected=1):
    """confirmed: CI 排除 0 且 Holm p<0.05；directional: CI 含 0 且 |Δ|≥1pt；否则 null"""
    lo, hi = v["delta_avg_pass_ci95"]
    p = v.get("signflip_p_holm", v.get("signflip_p"))
    if (lo > 0 or hi < 0) and p is not None and p < 0.05:
        return "confirmed" if (v["delta_avg_pass"] > 0) == (expected > 0) else "confirmed(opposite)"
    if abs(v["delta_avg_pass"]) >= 0.01:
        return "directional" if (v["delta_avg_pass"] > 0) == (expected > 0) else "directional(opposite)"
    return "null"


def fmt_ci(v):
    lo, hi = v["delta_avg_pass_ci95"]
    return f"{v['delta_avg_pass'] * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]"


def row(label, v):
    p = v.get("signflip_p_holm", v.get("signflip_p"))
    return (f"| {label} | {v['n_pairs']} | {fmt_ci(v)} | "
            f"{'<' + format(p, '.3f').lstrip('0') if p is not None else '—'} | "
            f"{v['delta_full_pass'] * 100:+.1f} | {v['wins']}/{v['losses']}/{v['ties']} | "
            f"{verdict(v)} |")


def adv_mass(path, G=4):
    """优势质量核算：同一份轨迹分别按 R0 口径（组内归一化 shaped）与 G1 口径（合规子集归一化 outcome
    + 违规 −λ）算优势，比较正/负优势的轨迹数与总量。iter0 replay 是三臂共用的同一份轨迹（精确配对）；
    之后各臂用自己的 on-policy 轨迹（描述性）。纯标准库。"""
    rows = [json.loads(l) for l in open(path)]

    def viol(r):
        return r["r_format"] == 0 or r["r_over"] > 0 or bool((r.get("grade") or {}).get("dup_ref"))

    def norm(vals):
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
        return [(v - m) / (sd + 1e-6) for v in vals]

    out = {arm: {"pos_n": 0, "neg_n": 0, "pos_mass": 0.0, "neg_mass": 0.0, "n": 0, "groups": {}} for arm in ("R0", "G1")}
    for i in range(0, len(rows), G):
        idx = list(range(i, min(i + G, len(rows))))
        a0 = norm([rows[k]["total"] for k in idx])
        C = [k for k in idx if not viol(rows[k])]
        V = [k for k in idx if viol(rows[k])]
        a1 = [0.0] * len(idx)
        if len(C) >= 2:
            nc = norm([rows[k]["r_pass"] for k in C])
            for k, v in zip(C, nc):
                a1[k - i] = v
        for k in V:
            a1[k - i] = -1.0
        key = f"C{len(C)}V{len(V)}"
        for arm, a in (("R0", a0), ("G1", a1)):
            o = out[arm]
            o["groups"].setdefault(key, {"groups": 0, "pos_n": 0, "neg_n": 0})
            o["groups"][key]["groups"] += 1
            for v in a:
                o["n"] += 1
                if v > 0.1:
                    o["pos_n"] += 1; o["pos_mass"] += v; o["groups"][key]["pos_n"] += 1
                elif v < -0.1:
                    o["neg_n"] += 1; o["neg_mass"] += v; o["groups"][key]["neg_n"] += 1
    for arm in out:
        out[arm]["pos_mass"] = round(out[arm]["pos_mass"], 1)
        out[arm]["neg_mass"] = round(out[arm]["neg_mass"], 1)
    return out


HEAD = "| 对比 (sys vs ref) | n | Δavg_pass pt [95% CI] | Holm p | Δfull pt | win/loss/tie | 判定 |\n|---|---|---|---|---|---|---|"


def outcome_breakdown(path):
    """贪心评测结果分解：full / partial / 有答案零分 / 无答案（其中用完轮数）/ ctx；并给查重门反转事实
    （dup 题按隐藏测试原始通过率 plus_rate 计 = 没有查重门时会报出的分）。"""
    rows = json.load(open(path))
    n = len(rows)
    g = lambda r: r.get("grade") or {}
    pr = [float(g(r).get("pass_rate") or 0.0) for r in rows]
    ans = [bool(r.get("answer_code")) for r in rows]
    dup = [bool(g(r).get("dup_ref")) for r in rows]
    raw = [float(g(r).get("plus_rate") or 0.0) for r in rows]
    out = {
        "n": n,
        "avg_pass": round(sum(pr) / n, 4),
        "full": sum(1 for p in pr if p >= 1.0),
        "partial": sum(1 for p, a in zip(pr, ans) if 0.0 < p < 1.0 and a),
        "zero_with_answer": sum(1 for p, a in zip(pr, ans) if p == 0.0 and a),
        "no_answer": sum(1 for a in ans if not a),
        "no_answer_runs5": sum(1 for r, a in zip(rows, ans) if not a and r.get("n_runs", 0) >= 5),
        "ctx_exhausted": sum(1 for r in rows if r.get("ctx_exhausted")),
        "dup": sum(dup),
        "dup_full": sum(1 for d, p in zip(dup, raw) if d and p >= 1.0),
        "avg_pass_ungated": round(sum(r if d else p for r, d, p in zip(raw, dup, pr)) / n, 4),
    }
    out["memorised_share"] = round(out["dup_full"] / n, 4)
    return out


STRATA = ("memorized", "frontier", "unsolved")


def stratum_map():
    """tid → memorized / frontier / unsolved（基座从零筛查 c4_frontier.py；未入筛查表的题 = unsolved）"""
    if not exists(FRONTIER_JSON):
        return None
    m = {r["tid"]: r["stratum"] for r in json.load(open(FRONTIER_JSON))["rows"]}
    for l in open("data/heldout/tids.txt"):
        if l.strip():
            m.setdefault(l.strip(), "unsolved")
    return m


def by_stratum(path, strat):
    """逐层 avg_pass / full 计数 / dup 计数（污染通道核对：逐字复现落在哪一层、增益来自哪一层）"""
    out = {s: {"n": 0, "full": 0, "dup": 0, "pass": 0.0} for s in STRATA}
    for r in json.load(open(path)):
        g = r.get("grade") or {}
        d = out[strat[str(r["task_id"])]]
        d["n"] += 1
        d["pass"] += float(g.get("pass_rate") or 0.0)
        d["full"] += int((g.get("pass_rate") or 0) >= 1.0)
        d["dup"] += int(bool(g.get("dup_ref")))
    for d in out.values():
        d["avg"] = round(d["pass"] / d["n"], 4) if d["n"] else 0.0
    return out


def all_heldout_paths():
    """(label, path)：既有 checkpoint + 新臂逐轮，只列已落盘的"""
    for n in EXISTING:
        p = f"{HELD}/heldout_{n}.json"
        if exists(p):
            yield n, p
    for arm in ARMS:
        for it in range(4):
            p = f"checkpoints/c4_v2_{arm}/eval_heldout_iter{it}_{arm}.json"
            if exists(p):
                yield f"{arm} iter{it}", p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="logs/v2/analysis.json")
    ap.add_argument("--md", default="logs/v2/analysis.md")
    a = ap.parse_args()
    md = ["# C4 v2 配对统计汇总（stats_tools.analyze；paired bootstrap 95% CI，10k 次，seed 0；Holm 校正）\n"]
    report = {"existing": {}, "arms": {}, "frontier_subset": {}}

    # ---------- 既有 checkpoint：held-out 550 + train89 ----------
    frontier_tids = None
    if exists(FRONTIER_JSON):
        fr = json.load(open(FRONTIER_JSON))
        frontier_tids = set(r["tid"] for r in fr["rows"] if r["stratum"] in ("memorized", "frontier"))
        md.append(f"\n污染分层（基座从零筛查 550 题）：" + json.dumps(
            {k: sum(1 for r in fr["rows"] if r["stratum"] == k) for k in ("memorized", "frontier", "unsolved")},
            ensure_ascii=False) + f"；frontier 子集 n={len(frontier_tids)}\n")
    for setname in ("heldout", "train89"):
        paths = {n: f"{HELD}/{setname}_{n}.json" for n in EXISTING if exists(f"{HELD}/{setname}_{n}.json")}
        if len(paths) < 2:
            continue
        for ref_name in ("rft", "grpo_it1"):
            if ref_name not in paths:
                continue
            ref = load(paths[ref_name])
            sysl = [(load(p), n) for n, p in paths.items() if n != ref_name]
            rep = S.analyze(paths[ref_name], [(p, n) for n, p in paths.items() if n != ref_name],
                            n_boot=a.boot, seed=a.seed)
            report["existing"][f"{setname}_vs_{ref_name}"] = rep
            md.append(f"\n## 既有 checkpoint · {setname} · ref = {ref_name}\n")
            md.append(HEAD)
            for (sm, n) in sysl:
                v = rep["systems"][n]["vs_ref"]
                md.append(row(n, v))
            md.append(f"\n绝对值：")
            md.append("| 模型 | avg_pass | full_pass [Wilson] | submit | dup |\n|---|---|---|---|---|")
            for n, p in paths.items():
                d = json.load(open(p))
                means = S.per_task_means(load(p))
                fl = [1.0 if m >= 1.0 else 0.0 for m in means.values()]
                w = S.wilson(sum(fl), len(fl))
                md.append(f"| {n} | {sum(means.values()) / len(means):.4f} | {sum(fl) / len(fl):.4f} "
                          f"[{w[0]:.3f},{w[2]:.3f}] | {sum(1 for r in d if r.get('answer_code')) / len(d):.3f} | "
                          f"{sum(1 for r in d if (r.get('grade') or {}).get('dup_ref'))} |")
            if frontier_tids:
                # frontier 子集（memorized ∪ frontier）
                sub_ref = S.per_task_means(restrict(ref, frontier_tids))
                if len(sub_ref) >= 30:
                    tmp = f"/tmp/_v2_frontier_{setname}_{ref_name}.json"
                    json.dump([{"task_id": t, "grade": {"pass_rate": m}} for t, m in sub_ref.items()],
                              open(tmp, "w"))
                    subs = []
                    for n, p in paths.items():
                        if n == ref_name:
                            continue
                        d = S.per_task_means(restrict(load(p), frontier_tids))
                        tp = f"/tmp/_v2_frontier_{setname}_{n}.json"
                        json.dump([{"task_id": t, "grade": {"pass_rate": m}} for t, m in d.items()], open(tp, "w"))
                        subs.append((tp, n))
                    rep2 = S.analyze(tmp, subs, n_boot=a.boot, seed=a.seed)
                    report["frontier_subset"][f"{setname}_vs_{ref_name}"] = rep2
                    md.append(f"\nfrontier 子集（n={len(sub_ref)}）· ref = {ref_name}\n")
                    md.append(HEAD)
                    for (_, n) in subs:
                        md.append(row(n, rep2["systems"][n]["vs_ref"]))

    # ---------- 既有 checkpoint：同轮配对（GiGPO it_k vs GRPO it_k；turn-level replay vs episode replay）----------
    PAIRS = [("gigpo_it0", "grpo_it0"), ("gigpo_it1", "grpo_it1"), ("gigpo_it2", "grpo_it2"), ("gigpo_it3", "grpo_it3"),
             ("replay_R1", "replay_R0"), ("grpo_it0", "replay_R0")]
    report["same_iter"] = {}
    for setname in ("heldout", "train89"):
        lines = None
        for sysn, refn in PAIRS:
            ps, pr = f"{HELD}/{setname}_{sysn}.json", f"{HELD}/{setname}_{refn}.json"
            if not (exists(ps) and exists(pr)):
                continue
            if lines is None:
                lines = [f"\n## 既有 checkpoint · {setname} · 同轮配对（GiGPO it_k vs GRPO it_k；turn-level replay vs episode replay）\n", HEAD]
            rep = S.analyze(pr, [(ps, sysn)], n_boot=a.boot, seed=a.seed)
            v = rep["systems"][sysn]["vs_ref"]
            report["same_iter"][f"{setname}_{sysn}_vs_{refn}"] = v
            lines.append(row(f"{sysn} vs {refn}", v))
        if lines:
            md += lines

    # ---------- 新臂：逐轮、同轮配对（iter0 完全配对）----------
    for setname in ("heldout", "train89"):
        md.append(f"\n## 新臂 · {setname} · 同轮配对（ref = R0 同轮；iter0 = 同一份 replay 轨迹）\n")
        md.append("| iter | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
        md_abs = ["| iter | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS)]
        for it in range(4):
            cells, cells_abs = [], []
            files = {arm: f"checkpoints/c4_v2_{arm}/eval_{setname}_iter{it}_{arm}.json" for arm in ARMS}
            have = {arm: p for arm, p in files.items() if exists(p)}
            for arm in ARMS:
                if arm not in have:
                    cells.append("—"); cells_abs.append("—"); continue
                d = load(have[arm])
                means = list(d.values())
                cells_abs.append(f"{sum(sum(v) / len(v) for v in means) / len(means):.4f}")
                if arm == "R0" or "R0" not in have:
                    cells.append("ref"); continue
                rep = S.analyze(have["R0"], [(have[arm], arm)], n_boot=a.boot, seed=a.seed)
                v = rep["systems"][arm]["vs_ref"]
                report["arms"][f"{setname}_iter{it}_{arm}_vs_R0"] = v
                cells.append(f"{fmt_ci(v)} {verdict(v)}")
            md.append("| " + str(it) + " | " + " | ".join(cells) + " |")
            md_abs.append("| " + str(it) + " | " + " | ".join(cells_abs) + " |")
        md.append("\n绝对 avg_pass：\n")
        md += md_abs
    # 各臂 vs RFT（held-out，逐轮）
    rft = f"{HELD}/heldout_rft.json"
    if exists(rft):
        md.append("\n### 新臂 held-out vs RFT（历史冷启动起点）\n")
        md.append("| arm | iter0 | iter1 | iter2 | iter3 |\n|---|---|---|---|---|")
        for arm in ARMS:
            cells = []
            for it in range(4):
                p = f"checkpoints/c4_v2_{arm}/eval_heldout_iter{it}_{arm}.json"
                if not exists(p):
                    cells.append("—"); continue
                rep = S.analyze(rft, [(p, arm)], n_boot=a.boot, seed=a.seed)
                v = rep["systems"][arm]["vs_ref"]
                report["arms"][f"heldout_iter{it}_{arm}_vs_RFT"] = v
                cells.append(f"{fmt_ci(v)} {verdict(v)}")
            md.append(f"| {arm} | " + " | ".join(cells) + " |")
    # 训练侧 stats
    md.append("\n## 训练侧 stats（各臂逐轮）\n")
    md.append("| arm | iter | avg_pass(train, temp1) | fmt% | submit% | n_viol | mixed | allfail | single | nonzero | loss | T_adv | clip | masked |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        p = f"checkpoints/c4_v2_{arm}/stats_{arm}.jsonl"
        if not exists(p):
            continue
        for l in open(p):
            s = json.loads(l)
            md.append(f"| {arm} | {s['iter']} | {s.get('avg_pass')} | {s.get('fmt_pct')} | {s.get('submit_pct')} | "
                      f"{s.get('n_viol')} | {s.get('n_groups_mixed')} | {s.get('n_groups_compliant_allfail')} | "
                      f"{s.get('n_groups_single_compliant')} | {round(s.get('frac_nonzero_adv', 0), 3)} | {s.get('loss')} | "
                      f"{s.get('teacher_adv_mean', '—')} | {s.get('teacher_clip_frac', '—')} | {s.get('teacher_masked_frac', '—')} |")
    # ---------- 基座从零分层 × 逐字复现（污染通道核对；held-out 贪心）----------
    strat = stratum_map()
    if strat:
        ns = {s: sum(1 for v in strat.values() if v == s) for s in STRATA}
        md.append("\n## 基座从零分层 · held-out：avg_pass（full；dup）\n")
        md.append("| policy | " + " | ".join(f"{s} (n={ns[s]})" for s in STRATA) + " | dup 合计 | dup 落在 unsolved |\n|---|" + "---|" * (len(STRATA) + 2))
        report["strata"] = {}
        for label, p in all_heldout_paths():
            o = by_stratum(p, strat)
            report["strata"][label] = o
            cells = [f"{o[s]['avg']:.3f} ({o[s]['full']}; {o[s]['dup']})" for s in STRATA]
            md.append(f"| {label} | " + " | ".join(cells) + f" | {sum(o[s]['dup'] for s in STRATA)} | {o['unsolved']['dup']} |")
    # ---------- 结果分解 + 查重门反转事实（held-out 贪心）----------
    report["outcomes"] = {}
    for setname in ("heldout", "train89"):
        any_row = False
        lines = [f"\n## 结果分解（{setname} 贪心）：full / partial / 有答案零分 / 无答案（其中用完轮数）/ ctx；"
                 "ungated = dup 题按隐藏测试原始通过率计（没有查重门时会报的分）\n",
                 "| arm | iter | avg_pass | full | partial | zero(ans) | no-ans | no-ans&runs≥5 | ctx | dup | ungated | ungated−gated | dup/n |\n"
                 "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            for it in range(4):
                p = f"checkpoints/c4_v2_{arm}/eval_{setname}_iter{it}_{arm}.json"
                if not exists(p):
                    continue
                o = outcome_breakdown(p)
                report["outcomes"][f"{setname}_iter{it}_{arm}"] = o
                any_row = True
                lines.append(f"| {arm} | {it} | {o['avg_pass']:.4f} | {o['full']} | {o['partial']} | {o['zero_with_answer']} | "
                             f"{o['no_answer']} | {o['no_answer_runs5']} | {o['ctx_exhausted']} | {o['dup']} | "
                             f"{o['avg_pass_ungated']:.4f} | {100 * (o['avg_pass_ungated'] - o['avg_pass']):+.1f} | {100 * o['memorised_share']:.1f}% |")
        if any_row:
            md.extend(lines)
    # ---------- 优势质量核算（R0 口径 vs G1 口径作用在同一份轨迹上）----------
    report["adv_mass"] = {}
    dumps = [("replay_iter0", "checkpoints/c4_grpo/iter0_rollouts.jsonl")]
    for arm in ARMS:
        for it in range(1, 4):
            p = f"checkpoints/c4_v2_{arm}/iter{it}_{arm}_rollouts.jsonl"
            if exists(p):
                dumps.append((f"{arm}_iter{it}", p))
    if any(exists(p) for _, p in dumps):
        md.append("\n## 优势质量核算（|a|>0.1 的轨迹数 / 优势总和；R0 口径 vs G1 口径，同一份轨迹）\n")
        md.append("| 轨迹来源 | n | R0 pos n/mass | R0 neg n/mass | G1 pos n/mass | G1 neg n/mass | pos 质量比 G1/R0 | neg 质量比 |\n|---|---|---|---|---|---|---|---|")
        for name, p in dumps:
            if not exists(p):
                continue
            am = adv_mass(p)
            report["adv_mass"][name] = am
            r0, g1 = am["R0"], am["G1"]
            md.append(f"| {name} | {r0['n']} | {r0['pos_n']} / {r0['pos_mass']} | {r0['neg_n']} / {r0['neg_mass']} | "
                      f"{g1['pos_n']} / {g1['pos_mass']} | {g1['neg_n']} / {g1['neg_mass']} | "
                      f"{g1['pos_mass'] / r0['pos_mass'] if r0['pos_mass'] else float('nan'):.2f} | "
                      f"{g1['neg_mass'] / r0['neg_mass'] if r0['neg_mass'] else float('nan'):.2f} |")
        md.append("\n按组构成（iter0 replay）：R0 → G1 正优势轨迹数\n")
        am = report["adv_mass"].get("replay_iter0")
        if am:
            md.append("| 组型 (C 合规数 / V 违规数) | 组数 | R0 pos | R0 neg | G1 pos | G1 neg |\n|---|---|---|---|---|---|")
            for key in sorted(am["R0"]["groups"]):
                g0, g1 = am["R0"]["groups"][key], am["G1"]["groups"].get(key, {"pos_n": 0, "neg_n": 0})
                md.append(f"| {key} | {g0['groups']} | {g0['pos_n']} | {g0['neg_n']} | {g1['pos_n']} | {g1['neg_n']} |")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(report, open(a.out, "w"), ensure_ascii=False, indent=1)
    open(a.md, "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
