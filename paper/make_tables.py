#!/usr/bin/env python3
"""从 analyze_v2.py 的 analysis.json + 原始评测文件生成论文 LaTeX 表（宿主机 python3 即可，纯标准库）

输入：logs/v2/analysis.json（先跑 `python3 analyze_v2.py`）、logs/heldout/*.json、
      checkpoints/c4_v2_<arm>/eval_*.json 与 stats_<arm>.jsonl、logs/heldout/frontier_heldout_base.json
输出：paper/tab_existing.tex / tab_arms.tex / tab_frontier.tex / tab_behaviour.tex / tab_outcomes.tex / tab_dup.tex / fig_curves.tex / fig_delta.tex / macros.tex
用法：python3 paper/make_tables.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELD = os.path.join(ROOT, "logs/heldout")
ANA = os.path.join(ROOT, "logs/v2/analysis.json")
OUT = os.path.join(ROOT, "paper")

EXISTING = ["base", "rft", "replay_R0", "replay_R1", "grpo_it0", "grpo_it1", "grpo_it2", "grpo_it3",
            "gigpo_it0", "gigpo_it1", "gigpo_it2", "gigpo_it3"]
NICE = {"base": "Base multi-turn", "rft": "RFT (iteration start)", "replay_R0": "Replay R0 (epi., iter)",
        "replay_R1": "Replay R1 (turn-level, iter)", "grpo_it0": "GRPO iter 0", "grpo_it1": "GRPO iter 1",
        "grpo_it2": "GRPO iter 2", "grpo_it3": "GRPO iter 3", "gigpo_it0": "GiGPO iter 0",
        "gigpo_it1": "GiGPO iter 1", "gigpo_it2": "GiGPO iter 2", "gigpo_it3": "GiGPO iter 3"}
ARMS = ["R0", "G1", "T1", "T2"]
STRATA = ("memorized", "frontier", "unsolved")


def exists(p):
    return os.path.exists(p) and os.path.getsize(p) > 0


def load_eval(path):
    if not exists(path):
        return None
    rows = json.load(open(path))
    n = len(rows)
    g = lambda r: r.get("grade") or {}
    means = [float(g(r).get("pass_rate") or 0.0) for r in rows]
    ans = [bool(r.get("answer_code")) for r in rows]
    dup = [bool(g(r).get("dup_ref")) for r in rows]
    raw = [float(g(r).get("plus_rate") or 0.0) for r in rows]
    return {
        "n": n, "avg": sum(means) / n, "full": sum(1 for m in means if m >= 1.0) / n,
        "n_full": sum(1 for m in means if m >= 1.0),
        "partial": sum(1 for m in means if 0.0 < m < 1.0),
        "zero_ans": sum(1 for m, a in zip(means, ans) if m == 0.0 and a),
        "submit": sum(ans) / n,
        "noans": sum(1 for a in ans if not a),
        "noans_runs5": sum(1 for r, a in zip(rows, ans) if not a and r.get("n_runs", 0) >= 5),
        "runs5": sum(1 for r in rows if r.get("n_runs", 0) >= 5),
        "fmt": sum(r.get("r_format", 0) for r in rows) / n,
        "runs": sum(r.get("n_runs", 0) for r in rows) / n,
        "dup": sum(dup),
        "dup_full": sum(1 for d, p in zip(dup, raw) if d and p >= 1.0),
        "ungated": sum(p if d else m for p, d, m in zip(raw, dup, means)) / n,
        "ctx": sum(1 for r in rows if r.get("ctx_exhausted")),
    }


def wilson_full(ev):
    k, n = round(ev["full"] * ev["n"]), ev["n"]
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return "[{:.3f},{:.3f}]".format(max(0.0, c - h), min(1.0, c + h))


def pct(x, d=1, sign=False):
    return ("{:+." + str(d) + "f}").format(x * 100) if sign else ("{:.%df}" % d).format(x * 100)


def verdict(v):
    lo, hi = v["delta_avg_pass_ci95"]
    p = v.get("signflip_p_holm", v.get("signflip_p"))
    if (lo > 0 or hi < 0) and p is not None and p < 0.05:
        return "c"
    if abs(v["delta_avg_pass"]) >= 0.01:
        return "d"
    return "n"


def ci(v, d=1):
    lo, hi = v["delta_avg_pass_ci95"]
    return "${}^{{[{},{}]}}$".format(pct(v["delta_avg_pass"], d, True), pct(lo, d, True), pct(hi, d, True))


def pstr(v):
    p = v.get("signflip_p_holm", v.get("signflip_p"))
    if p is None:
        return "--"
    return "<0.001" if p < 0.001 else "{:.3f}".format(p)


VERDICT_LEGEND = ("c: confirmed (95\\% CI excludes 0 and Holm $p<0.05$); d: directional (CI contains 0, "
                  "$|\\deltaavg|\\ge 1$ pt); n: null.")


def table_existing(rep):
    L = ["\\begin{table}[t]", "\\centering\\scriptsize",
         "\\caption{Existing checkpoints on the held-out 550 tasks (greedy; train89 numbers are in the "
         "repository README). \\(\\deltaavg\\) differences are paired against RFT on all 550 tasks, and, for the "
         "turn-level (GiGPO-style) checkpoints, against the episode-level checkpoint of the same iteration "
         "(95\\% paired bootstrap CI in superscript; " + VERDICT_LEGEND + ")}",
         "\\label{tab:existing}",
         "\\begin{tabular}{lrrll}", "\\toprule",
         "Checkpoint & avg & full\\% [Wilson] & vs RFT & vs same-iter episode-level\\\\", "\\midrule"]
    ex = rep.get("existing", {})
    si = rep.get("same_iter", {})
    counterpart = {"gigpo_it0": "grpo_it0", "gigpo_it1": "grpo_it1", "gigpo_it2": "grpo_it2", "gigpo_it3": "grpo_it3",
                   "replay_R1": "replay_R0"}
    for name in EXISTING:
        t = load_eval(os.path.join(HELD, "train89_%s.json" % name))
        h = load_eval(os.path.join(HELD, "heldout_%s.json" % name))
        if h is None and t is None:
            continue
        cells = [NICE[name]]
        cells.append(("{:.4f}".format(h["avg"]) if h else "(train89 {:.4f})".format(t["avg"])))
        cells.append("{} {}".format(pct(h["full"]), wilson_full(h)) if h else "--")
        v = ex.get("heldout_vs_rft", {}).get("systems", {}).get(name, {}).get("vs_ref")
        cells.append(ci_text(v) + " " + verdict(v) if (v and name != "rft") else ("ref" if name == "rft" else "--"))
        w = si.get("heldout_%s_vs_%s" % (name, counterpart[name])) if name in counterpart else None
        cells.append(ci_text(w) + " " + verdict(w) if w else ("--" if name in counterpart and not (
            exists(os.path.join(HELD, "heldout_%s.json" % counterpart[name]))) else ""))
        L.append(" & ".join(cells) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    # frontier subset contrasts
    fs = rep.get("frontier_subset", {}).get("heldout_vs_rft", {})
    if fs:
        n_sub = fs["ref"]["n_tasks"]
        L += ["\\begin{table}[t]", "\\centering\\scriptsize",
              "\\caption{Frontier subset (memorized $\\cup$ frontier: held-out tasks the base model solves at least "
              "once from scratch; n=" + str(n_sub) + ") : paired $\\deltaavg$ of every checkpoint against RFT on the same subset.}",
              "\\label{tab:frontiercontrast}", "\\begin{tabular}{llll}", "\\toprule",
              "Checkpoint & $\\deltaavg$ vs RFT (pt) & Holm $p$ & verdict\\\\", "\\midrule"]
        for name in EXISTING:
            v = fs["systems"].get(name, {}).get("vs_ref")
            if v is None:
                continue
            L.append("{} & {} & {} & {}\\\\".format(NICE[name], ci_text(v), pstr(v), "ref" if name == "rft" else verdict(v)))
        L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L)


def ci_text(v, d=1):
    """纯文本模式的 Δ [CI]（上标），给 \\scriptsize 宽表用"""
    lo, hi = v["delta_avg_pass_ci95"]
    return "{}\\textsuperscript{{[{},{}]}}".format(pct(v["delta_avg_pass"], d, True), pct(lo, d, True), pct(hi, d, True))


def table_arms(rep):
    arms = rep.get("arms", {})
    L = ["\\begin{table}[t]", "\\centering\\scriptsize",
         "\\caption{New arms, greedy $\\deltaavg$ per iteration on the held-out 550 (top) and train89 (bottom). "
         "Iteration 0 replays identical trajectories in every arm. Cells: absolute value; against R0 at the same "
         "iteration, paired $\\deltaavg$ with 95\\% CI (superscript) and verdict (" + VERDICT_LEGEND + ")}",
         "\\label{tab:arms}", "\\begin{tabular}{rllll}", "\\toprule",
         "iter & R0 (reference) & G1 (constraint gate) & T1 ($\\beta_T{=}10$) & T2 ($\\beta_T{=}1$)\\\\", "\\midrule"]
    for setname, label in (("heldout", "Held-out-550"), ("train89", "train89")):
        if setname == "train89":
            L.append("\\midrule\\multicolumn{5}{l}{\\emph{%s}}\\\\" % label)
        for it in range(4):
            cells = [str(it)]
            for arm in ARMS:
                p = os.path.join(ROOT, "checkpoints/c4_v2_%s/eval_%s_iter%d_%s.json" % (arm, setname, it, arm))
                ev = load_eval(p)
                if ev is None:
                    cells.append("--"); continue
                s = "{:.4f}".format(ev["avg"])
                if arm != "R0":
                    v = arms.get("%s_iter%d_%s_vs_R0" % (setname, it, arm))
                    if v:
                        s += " {} {}".format(ci_text(v), verdict(v))
                cells.append(s)
            L.append(" & ".join(cells) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L)


def table_behaviour(rep):
    L = ["\\begin{table}[t]", "\\centering\\scriptsize",
         "\\caption{Behavioural diagnostics per arm and iteration. Left: greedy held-out evaluation (runs per episode, "
         "submit rate, episodes ending without an answer, duplicate-gate hits, context-exhausted episodes). Right: "
         "training-side statistics of that iteration's rollout (violating trajectories, fraction of groups with "
         "non-zero advantage, teacher term: mean teacher advantage, clipped-token fraction, masked-token fraction).}",
         "\\label{tab:behaviour}", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{llrrrrr|rrrrr}", "\\toprule",
         "arm & iter & runs & submit & no-ans & dup & ctx & viol & nonzero & $\\bar A_T$ & clip & masked\\\\", "\\midrule"]
    for arm in ARMS:
        stats_p = os.path.join(ROOT, "checkpoints/c4_v2_%s/stats_%s.jsonl" % (arm, arm))
        st = {}
        if exists(stats_p):
            for l in open(stats_p):
                s = json.loads(l)
                st[s["iter"]] = s
        for it in range(4):
            ev = load_eval(os.path.join(ROOT, "checkpoints/c4_v2_%s/eval_heldout_iter%d_%s.json" % (arm, it, arm)))
            s = st.get(it)
            if ev is None and s is None:
                continue
            kl = s.get("teacher_kl_mean", s.get("teacher_adv_mean"))
            L.append("{} & {} & {} & {} & {} & {} & {} & {} & {} & {} & {} & {}\\\\".format(
                arm, it,
                "{:.2f}".format(ev["runs"]) if ev else "--",
                pct(ev["submit"]) if ev else "--",
                ev["noans"] if ev else "--",
                ev["dup"] if ev else "--",
                ev["ctx"] if ev else "--",
                s.get("n_viol", "--") if s else "--",
                "{:.2f}".format(s.get("frac_nonzero_adv", 0)) if s and s.get("frac_nonzero_adv") is not None else "--",
                "{:.4f}".format(kl) if isinstance(kl, (int, float)) else "--",
                "{:.3f}".format(s["teacher_clip_frac"]) if s and isinstance(s.get("teacher_clip_frac"), (int, float)) else "--",
                "{:.3f}".format(s["teacher_masked_frac"]) if s and isinstance(s.get("teacher_masked_frac"), (int, float)) else "--"))
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    return "\n".join(L)


def table_frontier():
    p = os.path.join(HELD, "frontier_heldout_base.json")
    if not exists(p):
        return "% frontier json missing\n"
    fr = json.load(open(p))
    rows = fr["rows"]
    strata = ("memorized", "frontier", "unsolved")

    def counts(key):
        d = {}
        for r in rows:
            d.setdefault(r.get(key, ""), {}).setdefault(r["stratum"], 0)
            d[r[key]][r["stratum"]] += 1
        return d

    def line(label, sel):
        c = {s: sum(1 for r in sel if r["stratum"] == s) for s in strata}
        n = len(sel)
        greedy = sum(1 for r in sel if r["greedy_pass"] >= 1.0)
        pk = sum(1 for r in sel if r["n_pass_k"] >= 1 or r["greedy_pass"] >= 1.0)
        dup = sum(1 for r in sel if r["greedy_dup"])
        return "{} & {} & {} & {} & {} & {} & {} & {}\\\\".format(
            str(label).replace("_", "\\_"), n, c["memorized"], c["frontier"], c["unsolved"],
            pct(greedy / n), pct(pk / n), pct(dup / n))

    L = ["\\begin{table}[t]", "\\centering\\small",
         "\\caption{Contamination screening of the held-out 550 tasks: base model solving the original problems "
         "from scratch (one greedy + eight samples at temperature 1.0, same hidden tests and duplicate gate). "
         "Greedy full = memorised (upper bound on ``already mastered''); pass@9 = greedy or any sample passes; "
         "dup = greedy answer whitespace-equal to the dataset's reference solution.}",
         "\\label{tab:frontier}", "\\begin{tabular}{lrrrrrrr}", "\\toprule",
         "Slice & $n$ & memorized & frontier & unsolved & greedy full & pass@9 & dup\\\\", "\\midrule",
         line("All", rows)]
    src = counts("source")
    for k in sorted(src):
        L.append(line(k, [r for r in rows if r.get("source") == k]))
    L.append("\\midrule")
    dif = counts("difficulty")
    for k in sorted(dif):
        L.append(line(k, [r for r in rows if r.get("difficulty") == k]))
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L)


ARM_STYLE = {"R0": "black,mark=*", "G1": "blue!70!black,mark=square*", "T1": "red!70!black,mark=triangle*",
             "T2": "orange!85!black,mark=diamond*"}


def _coords(pts):
    return " ".join("(%d,%.4f)" % (it, a) for it, a in pts if a is not None)


def fig_curves():
    """各臂逐轮贪心曲线（held-out-550 左 / train89 右），RFT 为迭代起点水平线（pgfplots，无需 matplotlib）"""
    panels = []
    for setname, label in (("heldout", "Held-out-550"), ("train89", "train89")):
        plots, last_it = [], 0
        for arm in ARMS:
            pts = [(it, (load_eval(os.path.join(ROOT, "checkpoints/c4_v2_%s/eval_%s_iter%d_%s.json" %
                                                 (arm, setname, it, arm))) or {}).get("avg")) for it in range(4)]
            if any(a is not None for _, a in pts):
                last_it = max(last_it, max(it for it, a in pts if a is not None))
                plots.append("\\addplot[%s] coordinates {%s}; \\addlegendentry{%s}" % (ARM_STYLE[arm], _coords(pts), arm))
        rft = load_eval(os.path.join(HELD, "%s_rft.json" % setname))
        if rft:
            plots.append("\\addplot[gray,dashed] coordinates {(-0.2,%.4f) (%d,%.4f)}; \\addlegendentry{RFT (start)}" % (rft["avg"], last_it, rft["avg"]))
        panels.append("\\begin{minipage}[t]{0.49\\textwidth}\\centering\n\\begin{tikzpicture}\n\\begin{axis}[width=0.97\\linewidth,height=5.6cm,xlabel={iteration},ylabel={%s $\\deltaavg$ (greedy)},"
                      "xtick={0,1,2,3},xmin=-0.2,xmax=3.2,grid=major,grid style={gray!20},"
                      "legend style={font=\\scriptsize,at={(0.5,-0.3)},anchor=north,legend columns=3},"
                      "title={\\small %s},title style={font=\\small}]\n%s\n\\end{axis}\n\\end{tikzpicture}\n\\end{minipage}" % (label, label, "\n".join(plots)))
    return ("\\begin{figure}[t]\n\\centering\n%s\n\\caption{Greedy $\\deltaavg$ per iteration for every arm "
            "(iteration 0 replays identical trajectories in all arms, so the first update is exactly paired; "
            "iterations 1--3 are on-policy). Left: held-out-550. Right: train89 (training pool). The dashed line is "
            "the RFT checkpoint every arm starts from.}\n\\label{fig:curves}\n\\end{figure}\n"
            % "\n\\hfill\n".join(panels))


def fig_delta(rep):
    """G1 / T1 / T2 对 R0 的配对 Δavg_pass（点）与 95% 配对 bootstrap CI（误差棒），held-out-550"""
    arms = rep.get("arms", {})
    plots = []
    for arm in ("G1", "T1", "T2"):
        pts = []
        for it in range(4):
            v = arms.get("heldout_iter%d_%s_vs_R0" % (it, arm))
            if not v:
                continue
            lo, hi = v["delta_avg_pass_ci95"]
            d = v["delta_avg_pass"]
            pts.append("(%d,%.2f) +=(0,%.2f) -=(0,%.2f)" % (it, d * 100, (hi - d) * 100, (d - lo) * 100))
        if pts:
            plots.append("\\addplot[%s,error bars/.cd,y dir=both,y explicit] coordinates {%s}; \\addlegendentry{%s vs R0}"
                         % (ARM_STYLE[arm], " ".join(pts), arm))
    if not plots:
        return "% delta figure: no arm results yet\n"
    return ("\\begin{figure}[t]\n\\centering\n\\begin{tikzpicture}\n\\begin{axis}[width=0.6\\textwidth,height=6cm,xlabel={iteration},"
            "ylabel={paired $\\deltaavg$ vs R0 (points)},xtick={0,1,2,3},xmin=-0.2,xmax=3.2,grid=major,grid style={gray!20},"
            "legend style={font=\\scriptsize,at={(0.5,-0.3)},anchor=north,legend columns=3},"
            "extra y ticks={0},extra y tick labels={},extra y tick style={grid=major,grid style={black!60}}]\n%s\n\\end{axis}\n\\end{tikzpicture}\n"
            "\\caption{Paired difference against R0 at the same iteration on the held-out 550 tasks (points) with 95\\%% "
            "paired bootstrap intervals over tasks (bars). Iteration 0 is exactly paired (same trajectories); later "
            "iterations are on-policy, so intervals include sampling noise between arms.}\n\\label{fig:delta}\n\\end{figure}\n"
            % "\n".join(plots))


def table_outcomes():
    """held-out 贪心结果分解：full / partial / 有答案零分 / 无答案（其中用完轮数）/ ctx（各臂逐轮）。"""
    L = ["\\begin{table}[t]", "\\centering\\scriptsize",
         "\\caption{Outcome breakdown of the greedy held-out evaluation (550 tasks) per arm and iteration: tasks fully "
         "solved, solved partially, submitted but scoring zero, and episodes ending without an answer (of which the "
         "number that had exhausted the five-run budget), plus context-exhausted episodes.}",
         "\\label{tab:outcomes}", "\\begin{tabular}{llrrrrrrr}", "\\toprule",
         "arm & iter & avg & full & partial & zero (ans.) & no ans. & \\quad of which $\\geq$5 runs & ctx\\\\", "\\midrule"]
    any_row = False
    for arm in ARMS:
        for it in range(4):
            ev = load_eval(os.path.join(ROOT, "checkpoints/c4_v2_%s/eval_heldout_iter%d_%s.json" % (arm, it, arm)))
            if ev is None:
                continue
            any_row = True
            L.append("{} & {} & {:.3f} & {} & {} & {} & {} & {} & {}\\\\".format(
                arm, it, ev["avg"], ev["n_full"], ev["partial"], ev["zero_ans"], ev["noans"], ev["noans_runs5"], ev["ctx"]))
    if not any_row:
        return "% outcome table: no arm results yet\n"
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L)


def stratum_map():
    """tid → memorized / frontier / unsolved（基座从零筛查；未入筛查表的题 = unsolved）"""
    p = os.path.join(HELD, "frontier_heldout_base.json")
    if not exists(p):
        return None
    m = {r["tid"]: r["stratum"] for r in json.load(open(p))["rows"]}
    for l in open(os.path.join(ROOT, "data/heldout/tids.txt")):
        if l.strip():
            m.setdefault(l.strip(), "unsolved")
    return m


def eval_strata(path, strat):
    """逐层 avg_pass / dup 计数"""
    out = {s: {"n": 0, "dup": 0, "pass": 0.0} for s in STRATA}
    for r in json.load(open(path)):
        g = r.get("grade") or {}
        d = out[strat[str(r["task_id"])]]
        d["n"] += 1
        d["pass"] += float(g.get("pass_rate") or 0.0)
        d["dup"] += int(bool(g.get("dup_ref")))
    for d in out.values():
        d["avg"] = d["pass"] / d["n"] if d["n"] else 0.0
    return out


def all_heldout_evals():
    """(label, path, is_arm)：既有 checkpoint + 新臂逐轮，只列已落盘的"""
    for name in EXISTING:
        p = os.path.join(HELD, "heldout_%s.json" % name)
        if exists(p):
            yield NICE[name], p, False
    for arm in ARMS:
        for it in range(4):
            p = os.path.join(ROOT, "checkpoints/c4_v2_%s/eval_heldout_iter%d_%s.json" % (arm, it, arm))
            if exists(p):
                yield "%s iter %d" % (arm, it), p, True


def table_dup():
    """查重门反转事实：gated（报告口径）vs ungated（dup 题按隐藏测试原始通过率计）+ 逐字复现率 + 逐字复现落在哪一层。"""
    strat = stratum_map()
    rows = []
    for label, p, _ in all_heldout_evals():
        ev = load_eval(p)
        if ev is not None:
            rows.append((label, ev, eval_strata(p, strat) if strat else None))
    if not rows:
        return "% dup table: no results yet\n"
    has_strata = rows[0][2] is not None
    L = ["\\begin{table}[t]", "\\centering\\scriptsize",
         "\\caption{The duplicate gate as a contamination detector (greedy, held-out 550). \\emph{Gated} is the reported "
         "$\\deltaavg$; \\emph{ungated} scores duplicate-gated episodes by their raw hidden-test pass rate, i.e.\\ what "
         "would be reported without the gate. Every gated episode passed all hidden tests (verbatim reference "
         "solutions), so the share of such episodes is a direct measurement of verbatim reproduction. "
         "The last three columns locate the verbatim episodes in the base model's from-scratch strata "
         "(Table~\\ref{tab:frontier}): \\emph{unsolved} counts episodes on tasks the base could not solve in any "
         "of nine from-scratch attempts.}",
         "\\label{tab:dup}", "\\begin{tabular}{lrrrrrrr}", "\\toprule",
         "policy & gated & ungated & verbatim $n$ & share & \\multicolumn{3}{c}{verbatim by stratum (memo./frontier/unsolved)}\\\\",
         "\\midrule"]
    prev_group = None
    for label, ev, st in rows:
        is_arm = label.split(" iter")[0] in ARMS
        if prev_group is not None and is_arm != prev_group:
            L.append("\\midrule")
        prev_group = is_arm
        by = " & ".join(str(st[s]["dup"]) for s in STRATA) if st else " & ".join(["--"] * 3)
        L.append("{} & {:.3f} & {:.3f} & {} & {:.1f}\\% & {}\\\\".format(
            label, ev["avg"], ev["ungated"], ev["dup_full"], 100.0 * ev["dup_full"] / ev["n"], by))
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L)


def table_strata():
    """按基座从零分层的 avg_pass：既有 checkpoint + 新臂（增益来自哪一层 / 坍缩发生在哪一层）"""
    strat = stratum_map()
    if not strat:
        return "% strata table: frontier json missing\n"
    ns = {s: sum(1 for v in strat.values() if v == s) for s in STRATA}
    L = ["\\begin{table}[t]", "\\centering\\scriptsize",
         "\\caption{Greedy $\\deltaavg$ by from-scratch stratum of the base model (held-out 550; strata from "
         "Table~\\ref{tab:frontier}). \\emph{Unsolved} = tasks the base could not solve in nine from-scratch attempts, "
         "so gains there cannot be memorisation of the base; \\emph{memorized} = tasks the base already solves greedily.}",
         "\\label{tab:strata}", "\\begin{tabular}{lrrrr}", "\\toprule",
         "policy & memorized (%d) & frontier (%d) & unsolved (%d) & all (550)\\\\" % (ns["memorized"], ns["frontier"], ns["unsolved"]),
         "\\midrule"]
    prev_group = None
    for label, p, is_arm in all_heldout_evals():
        if prev_group is not None and is_arm != prev_group:
            L.append("\\midrule")
        prev_group = is_arm
        st = eval_strata(p, strat)
        ev = load_eval(p)
        L.append("{} & {:.3f} & {:.3f} & {:.3f} & {:.3f}\\\\".format(label, st["memorized"]["avg"], st["frontier"]["avg"], st["unsolved"]["avg"], ev["avg"]))
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L)


_DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three"}


def mname(s):
    """LaTeX 宏名不能含数字（\\dT1Iter0 会被切成 \\dT + "1Iter0"），数字换成英文单词"""
    return "".join(_DIGITS.get(ch, ch) for ch in s)


def macros(rep):
    """论文正文引用的关键数字（避免手抄）：\\newcommand 形式"""
    m = []
    fr_p = os.path.join(HELD, "frontier_heldout_base.json")
    if exists(fr_p):
        rows = json.load(open(fr_p))["rows"]
        n = len(rows)
        for s in ("memorized", "frontier", "unsolved"):
            k = sum(1 for r in rows if r["stratum"] == s)
            m.append("\\newcommand{\\frontier%s}{%d\\ (%.1f\\%%)}" % (s.capitalize(), k, 100.0 * k / n))
        m.append("\\newcommand{\\frontierDup}{%.1f\\%%}" % (100.0 * sum(1 for r in rows if r["greedy_dup"]) / n))
        m.append("\\newcommand{\\frontierPassAtNine}{%.1f\\%%}" % (
            100.0 * sum(1 for r in rows if r["n_pass_k"] >= 1 or r["greedy_pass"] >= 1.0) / n))
    ex = rep.get("existing", {}).get("heldout_vs_rft", {}).get("systems", {})
    for name in ("grpo_it1", "gigpo_it1", "base"):
        v = ex.get(name, {}).get("vs_ref")
        if v:
            lo, hi = v["delta_avg_pass_ci95"]
            m.append("\\newcommand{\\d%sVsRft}{%s}" % (mname(name.replace("_", "")), ci(v)))
            m.append("\\newcommand{\\d%sVsRftLo}{%.1f}" % (mname(name.replace("_", "")), lo * 100))
    ex2 = rep.get("existing", {}).get("heldout_vs_grpo_it1", {}).get("systems", {})
    v = ex2.get("gigpo_it1", {}).get("vs_ref")
    if v:
        m.append("\\newcommand{\\dgigpoitOneVsGrpo}{%s}" % ci(v))
    arms = rep.get("arms", {})
    for arm in ("G1", "T1", "T2"):
        for it in range(4):
            v = arms.get("heldout_iter%d_%s_vs_R0" % (it, arm))
            if v:
                m.append("\\newcommand{\\d%sIter%s}{%s}" % (mname(arm), mname(str(it)), ci(v)))
    return "\n".join(m) + "\n"


def main():
    rep = json.load(open(ANA)) if exists(ANA) else {}
    for fname, body in (("tab_existing.tex", table_existing(rep)), ("tab_arms.tex", table_arms(rep)),
                        ("tab_behaviour.tex", table_behaviour(rep)), ("tab_frontier.tex", table_frontier()),
                        ("tab_outcomes.tex", table_outcomes()), ("tab_dup.tex", table_dup()), ("tab_strata.tex", table_strata()),
                        ("fig_curves.tex", fig_curves()), ("fig_delta.tex", fig_delta(rep)),
                        ("macros.tex", macros(rep))):
        open(os.path.join(OUT, fname), "w").write(body)
        print("wrote paper/%s (%d lines)" % (fname, body.count("\n")))


if __name__ == "__main__":
    main()
