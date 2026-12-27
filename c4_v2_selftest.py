"""c4_train_v2 / stats_tools 的 CPU 自检（docker 内无 GPU 亦可跑；无需模型权重）

  python c4_v2_selftest.py
覆盖：
  1. 恒等性：turn 加权路径在均匀优势下 == 原路径；教师 loss 在 T==lp 时梯度为 0、
     T 更自信时梯度方向 = 提高该 token logp（c4_train_v2.identity_selftest）
  2. 约束门：none / filter / lagrangian 在四种组型（混合、全败、单合规、全违规）下的
     优势取值逐项断言；--no-std；gigpo 路径下违规轨迹 A_turn 整条替换
  3. 教师缓存对齐：ids_sha1 一致通过、篡改一个 token 必报错
  4. stats_tools：合成数据里植入 +0.10 的配对差 → CI 排除 0；零差 → CI 含 0；
     McNemar b=10,c=0 → p<0.01；Holm 单调性
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

import c4_train_v2 as T
import stats_tools as S


def mk(r_pass, r_format=1.0, r_over=0.0, dup=False, n_turns=2):
    reward = 1.0 * r_pass + 0.2 * r_format - 0.2 * r_over
    return {"task_id": "t", "reward": reward, "r_pass": r_pass, "r_format": r_format,
            "r_over": r_over, "grade": {"dup_ref": dup}, "n_runs": 1, "answer_code": "x" if r_format else None}


def test_gates():
    class A:
        pass
    a = A()
    a.reward_mode, a.constraint_gate, a.lam, a.no_std, a.adv, a.gamma, a.omega = "shaped", "none", 1.0, 0, "epi", 1.0, 1.0
    G = 4
    # 组1 混合：合规 [1.0, 0.0]，违规 ×2（format=0, pass=0）
    # 组2 全败合规：[0,0,0,0]
    # 组3 单合规 + 3 违规
    # 组4 全违规
    results = [mk(1.0), mk(0.0), mk(0.0, r_format=0.0), mk(0.0, r_format=0.0),
               mk(0.0), mk(0.0), mk(0.0), mk(0.0),
               mk(0.7), mk(0.0, r_format=0.0), mk(0.0, r_over=0.5), mk(0.0, dup=True),
               mk(0.0, r_format=0.0), mk(0.0, r_format=0.0), mk(0.0, r_format=0.0), mk(0.0, r_format=0.0)]
    viol = [T.is_violator(r) for r in results]
    assert viol == [False, False, True, True, False, False, False, False, False, True, True, True, True, True, True, True]
    # none：组内归一化，违规与否无关（与 numpy 直算一致）
    a_none, _, _, info = T.build_advantages(results, G, a)
    g1 = np.array([r["reward"] for r in results[:4]])
    assert np.allclose(a_none[:4], (g1 - g1.mean()) / (g1.std() + 1e-6), atol=1e-5)
    assert np.allclose(a_none[4:8], 0.0)
    assert info["n_viol"] == 9
    # filter：违规=0；合规子集归一化；单合规=0
    a.constraint_gate = "filter"
    a_f, _, _, info_f = T.build_advantages(results, G, a)
    assert np.allclose(a_f[:2], [1.0, -1.0]) and np.allclose(a_f[2:4], 0.0)
    assert np.allclose(a_f[4:8], 0.0)
    assert abs(a_f[8]) < 1e-6 and np.allclose(a_f[9:12], 0.0)
    assert np.allclose(a_f[12:], 0.0)
    assert info_f["n_groups_mixed"] == 2 and info_f["n_groups_compliant_allfail"] == 1 and info_f["n_groups_single_compliant"] == 1
    # lagrangian：违规 = −λ；合规不变
    a.constraint_gate, a.lam = "lagrangian", 1.0
    a_l, _, _, _ = T.build_advantages(results, G, a)
    assert np.allclose(a_l[:2], [1.0, -1.0]) and np.allclose(a_l[2:4], -1.0) and abs(a_l[8]) < 1e-6
    assert np.allclose(a_l[9:12], -1.0) and np.allclose(a_l[12:], -1.0)
    assert np.allclose(a_l[4:8], 0.0), "全败合规组无违规 → 仍为 0"
    # outcome 奖励：r = r_pass（违规但 pass>0 的样本：format=0 时 pass 实际为 0；用 r_over>0 且 pass=0.5 构造）
    a.reward_mode = "outcome"
    r2 = [mk(0.5, r_over=0.5), mk(0.0), mk(1.0), mk(0.0)]
    a2, _, v2, _ = T.build_advantages(r2, G, a)
    assert v2[0] is True and abs(a2[0] - (-1.0)) < 1e-6, "outcome 模式下违规者仍被门控为 −λ"
    a.reward_mode, a.constraint_gate = "shaped", "none"
    # no_std（outcome 奖励，便于手算：(r − mean) 不除 σ）
    a.reward_mode, a.no_std = "outcome", 1
    a_ns, _, _, _ = T.build_advantages([mk(1.0), mk(0.5), mk(0.0), mk(0.0)], G, a)
    assert np.allclose(a_ns, [0.625, 0.125, -0.375, -0.375], atol=1e-5)
    a.no_std, a.reward_mode = 0, "shaped"
    # gigpo 路径：违规轨迹 A_turn 整条替换为门值
    a.adv, a.constraint_gate = "gigpo", "lagrangian"
    rs = []
    for k in range(8):
        r = mk(1.0 if k % 2 == 0 else 0.0, r_format=(0.0 if k >= 6 else 1.0))
        r["messages"] = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                         {"role": "assistant", "content": "<run_code>x</run_code>"},
                         {"role": "user", "content": "Execution result:\nVISIBLE_TEST: FAILED"}]
        r["turn_texts"] = ["<run_code>x</run_code>"]
        rs.append(r)
    a_g, A_turns, v_g, _ = T.build_advantages(rs, G, a)
    for i in range(8):
        if v_g[i]:
            assert all(abs(x - (-1.0)) < 1e-6 for x in A_turns[i]), f"违规轨迹 {i} A_turn 应整条为 −λ: {A_turns[i]}"
    print("gates PASS", flush=True)


def test_teacher_align():
    ids = torch.tensor([1, 2, 3, 4, 5])
    row = {"n": 5, "lp": [None, -1.0, -2.0, -3.0, -4.0], "ids_sha1": T.ids_sha1(ids.tolist())}
    t = T.teacher_tensor(row, ids)
    assert torch.allclose(t, torch.tensor([0.0, -1.0, -2.0, -3.0, -4.0]))
    try:
        T.teacher_tensor(row, torch.tensor([1, 2, 3, 4, 6]))
        raise RuntimeError("应报错：ids 篡改")
    except AssertionError:
        pass
    print("teacher align PASS", flush=True)


def test_protocol_mask():
    """协议位剔除：首 token + 开头/结尾标记；代码 token 与多字节字符边界不受影响"""
    from mask_utils import encode_chat_assistant_turns
    from teacher_logprobs import protocol_mask_positions, round_125
    tok_path = "checkpoints/c4_rft_merged"
    if not os.path.isdir(tok_path):
        print("protocol mask SKIP (no tokenizer)", flush=True)
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_path)
    code = "def f(s):\n    return s.count('apple')  # ≤ 3\n"
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": f"<run_code>{code}</run_code>"},
            {"role": "user", "content": "Execution result:\nok"},
            {"role": "assistant", "content": f"<answer>```python\n{code}```</answer>"},
            {"role": "user", "content": "Execution result:\nok"},
            {"role": "assistant", "content": "plain text, no markup"}]
    ids, _, labels, spans = encode_chat_assistant_turns(tok, msgs, max_len=4096)
    excl = protocol_mask_positions(tok, ids, spans, msgs)
    assert len(spans) == 3
    for (a, b, j) in spans:
        assert a in excl
    ex_txt = lambda a, b: "".join(tok.decode([ids[k]]) for k in sorted(x for x in excl if a <= x < b))
    # 轮 0/1：剔除 token 必须覆盖开/闭标记，且不含代码内容（def/apple/多字节 '≤' 之后仍精确）
    for (a, b, j), (o, c) in zip(spans[:2], [("<run_code>", "</run_code>"), ("<answer>", "</answer>")]):
        ex = ex_txt(a, b)
        assert o in ex and c in ex, (j, ex)
        for bad in ("def", "apple", "return", "≤", "count"):
            assert bad not in ex, (j, ex)
        n_markup = sum(len(tok.encode(s, add_special_tokens=False)) for s in (o, c))
        assert len([x for x in excl if a <= x < b]) <= 1 + n_markup, (j, sorted(x - a for x in excl if a <= x < b))
    # 轮 2：无标记 → 仅首 token
    a, b, _ = spans[2]
    assert [x for x in excl if a <= x < b] == [a]
    # 协议轮的首 token 一定是 '<'（纯文本轮只剔首 token，不要求是 '<'）
    assert all(tok.decode([ids[a]]) == "<" for (a, b, j) in spans[:2])
    assert round_125(10.3) == 10.0 and round_125(0.094) == 0.1 and round_125(3.1) == 2.0 and round_125(1.0) == 1.0
    print("protocol mask PASS", flush=True)


def test_stats():
    d = tempfile.mkdtemp()
    def dump(per, name):
        rows = [{"task_id": t, "grade": {"pass_rate": p}} for t, p in per]
        p = os.path.join(d, name)
        json.dump(rows, open(p, "w"))
        return p
    ref = dump([(f"t{i}", 0.5) for i in range(60)], "ref.json")
    sysb = dump([(f"t{i}", 0.6 if i < 50 else 0.5) for i in range(60)], "sys.json")
    rep = S.analyze(ref, [(sysb, "sys")], n_boot=2000, seed=0)
    v = rep["systems"]["sys"]["vs_ref"]
    assert abs(v["delta_avg_pass"] - 50 / 60 * 0.1) < 1e-9
    assert v["ci_excludes_zero"], f"植入 +0.10 应排除 0: {v['delta_avg_pass_ci95']}"
    assert v["signflip_p_holm"] < 0.01
    null = dump([(f"t{i}", 0.5) for i in range(60)], "null.json")
    rep2 = S.analyze(ref, [(null, "null")], n_boot=2000, seed=0)
    assert not rep2["systems"]["null"]["vs_ref"]["ci_excludes_zero"]
    assert S.exact_mcnemar(10, 0) < 0.01 and abs(S.exact_mcnemar(5, 5) - 1.0) < 1e-9
    h = S.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"][1] == 0.03 and h["c"][1] == 0.06 and h["b"][1] == 0.06 and h["a"][2] and not h["c"][2]
    assert abs(S.pass_at_k({"t": [1.0, 0.0, 0.0, 0.0]}, 2)[0] - 0.5) < 1e-9   # 1 − C(3,2)/C(4,2) = 0.5
    assert abs(S.pass_at_k({"t": [1.0, 1.0, 0.0, 0.0]}, 2)[0] - (1 - 1 / 6)) < 1e-9
    w = S.wilson(0, 0)
    assert w == (0.0, 0.0, 1.0)
    print("stats PASS", flush=True)
    print(S.to_markdown(rep, "合成数据自检"))


if __name__ == "__main__":
    T.identity_selftest()
    test_gates()
    test_teacher_align()
    test_protocol_mask()
    test_stats()
    print("ALL SELFTESTS PASS")
