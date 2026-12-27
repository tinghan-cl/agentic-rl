# C4 v2 预注册：turn 级信用分配 × 约束门 × KL-to-teacher × 池外 held-out 扩池（2026-12-26，训练未开跑前落盘）

> 动机：简历技术方案优化建议（`resume_v2/简历技术方案优化建议_20261226.md`）点名三件事——
> (a) KL-to-teacher 混合目标、(b) 约束门进优势构造（不走标量 Lagrangian）、(c) turn 级信用分配的
> 配对对照——以及 #5「89 题 → ≥300 题去污染评测 + 配对 CI」、#6「技术报告真投 arXiv」。
> 本文档在**任何新训练跑之前**锁定：数据构建规则、统计口径、实验臂、判定规则。结果无论高低照实回填。

## 一、要回答的问题

| # | 问题 | 为什么现在答不了 |
|---|---|---|
| Q1 | 主线 GRPO 的增益是"池内过拟合"还是真泛化？ | train89 训练/评测同池；LCB 池外仅 21 题且直答满分率 76% |
| Q2 | GiGPO 的 train89 增益（+0.45pt）是否可区分于噪声？ | n=89 时 +2.2pt = 2 道题；从未报过 CI |
| Q3 | 把格式/超限/查重这些"手调惩罚项"从奖励标量移到**优势构造**（样本级门控），是否更稳？ | 基线用 0.2·格式 − 0.2·超限 的手工权重，C-GRPO 式标量 Lagrangian 有负结果 |
| Q4 | 把 KL 锚点从 SFT 初始策略（x≈0，k3 梯度 ~5e-4/token，几乎惰性）换成更强教师，稠密信号是否有用？ | 从未试过；OPD/GKD 的证据都在单轮任务 |

## 二、数据与评测协议（预注册，不后改）

### 2.1 held-out 题池构建（`c4_taco_pool.py` → `c4_ext_build.py`）

- **来源**：TACO test split（BAAI/TACO，EASY / MEDIUM / MEDIUM_HARD 三档）+ APPS test
  （introductory / interview 两档）。全部**从未参与任何训练**（训练池只来自 MBPP+/HumanEval+）。
- **程序→函数封装**：`solve(stdin_data: str) -> str`，原程序的 `if __name__ == '__main__'` 守卫
  用 AST 展开；`sys.stdin/stdout` 换成 StringIO；输出比较 = 逐行 rstrip + strip 的归一化精确匹配。
  可见 assert / 隐藏 harness / 构建验证三处用**同一个** `_norm`。
- **参考解**：候选解按长度升序最多 8 个，封装后必须在选中测试上**全过且无超时**（≤3s/case），
  取最短合格者；封装破坏语义的题自然被弃（不靠人工判断），弃题原因计数落盘。
- **测试**：每题 ≤30 个 case，按输入大小排序后等距分层抽样，首个 case（题目样例）必选作可见测试；
  单 case 输入 ≤20KB、输出 ≤8KB。
- **变异**：`c4_tasks.make_mutants`（seed=42，每题 `Random(f"42:{tid}")`），验收与原管线一致：
  可见测试必须失败、隐藏通过率 <0.95、资源型异常判废；隐藏通过率用 `c4_env.grade_solution`
  真实判分器计算。`ref_code` 经 `ast.unparse` 归一化，使查重门（norm_ws 相等判 0）可拦"改一词照抄"。
- **产物 schema 与 data/c4 完全一致**（`c4_rollout` 直接可用）。
- **题集组装（训练前固定，`c4_heldout.py select`，2026-12-26）**：held-out-ALL = TACO 全部建成 273 题 ∪
  APPS 按难度比例分层、seed 42 抽样的 277 题（interview 230 / introductory 47）= **550 题**（两个来源体量
  相当，APPS 全量 2329 不全用是评测时长所限：每 checkpoint 贪心一轮 ≈ 26 min）。组成落盘
  `data/heldout/composition.json`，tid 清单 `data/heldout/tids.txt`；污染筛查与所有评测都用这 550 题。

### 2.2 污染量化（`c4_frontier.py`）

基座 Qwen3-4B-Instruct-2507 对 pool 原题**从零作答**（不给 buggy code）：贪心 1 次 + 温度 1.0
采样 8 次（seed 42），同一套 `grade_solution` + 查重门。分层：

| 层 | 定义 | 含义 |
|---|---|---|
| memorized | 贪心满分 | 背题/已掌握的直接证据（**污染上界**） |
| frontier | 贪心未满分 且 8 采样 ≥1 全过 | 会一点但未掌握——评测最有区分度的子集 |
| unsolved | 9 次全败 | 对 4B 过难，评测里主要贡献 0 分 |

报告口径：memorized / frontier / unsolved 比例（按来源、难度拆分）+ dup 率（逐字等于参考解）。
**评测主表报全部题**；frontier 子集作次要结论。memorized >30% 时结论必须标注"污染不可忽略"。

### 2.3 评测与统计口径（`stats_tools.py`）

- 每个 checkpoint：贪心（temp=0，G=1），SYSTEM/USER_TMPL/MAX_RUNS=5/MAX_TURNS=6 与 train89 完全一致；
  在 train89、held-out-ALL、held-out-frontier 三个集合上报 avg_pass / full_pass。
- **配对检验**（同题集上任意两 checkpoint）：Δavg_pass 的**配对 bootstrap 95% CI**（按题重采样
  10000 次，seed 0）+ **符号翻转置换检验**双侧 p（10000 次）；full_pass 的**精确 McNemar**；
  Wilson 95% CI；有 G>1 采样时报无偏 pass@k。多对照 Holm–Bonferroni 校正。
- **判定规则**：
  - **confirmed**：CI 排除 0 且 Holm 校正 p < 0.05；
  - **directional**：CI 含 0 但点估计方向一致且 |Δ| ≥ 1pt；
  - **null**：其余。
- 评测顺序、seed、题集版本在跑之前固定；不因结果删题、不换指标。

### 2.4 待评测的既有 checkpoint（全部 merged 形态，LoRA 形态按需合并）

基座多轮（Qwen3-4B-Instruct-2507）、RFT merged、GRPO iter0–3、GiGPO iter0–3、replay R0/R1。
对每个 checkpoint 在新 held-out 上补测，**无论高低全部进表**；与 train89/LCB 的既有数字并列，
回答 Q1/Q2。

## 三、新实验臂（`c4_train_v2.py`，单变量纪律 + iter0 配对 replay）

所有臂：同数据（train89）、同超参（N_ITERS=4, G=4, LR=5e-6, LoRA r=32, ACC=8, MAX_EFFECTIVE=192）、
同 seed=42、同 `--replay-iter0 checkpoints/c4_grpo/iter0_rollouts.jsonl`
→ **第 0 轮所有臂消费同一份轨迹**（完美配对；教师缓存逐 bit 相同），其后各臂 on-policy 自采样。
每轮保存 LoRA + 合并 → 贪心评测 train89 + held-out（results 落盘）。

| 臂 | 开关 | 与 R0 的唯一差异 | 假设 |
|---|---|---|---|
| **R0** | `--adv epi --kl-ref base --kl-beta 0.05 --reward-mode shaped --constraint-gate none` | （= c4_train.py 基线） | 参照 |
| **G1** | `--reward-mode outcome --constraint-gate lagrangian --lam 1.0` | 优势构造：合规子集内归一化，违规轨迹 a=−λ | 全败组也有信号（学会至少交合法答案）；格式项不再污染结果优势 |
| **T1** | `--kl-ref teacher --beta-teacher β* --kl-beta 0 --teacher-clip 20` | KL 锚点：SFT 初始策略 → Qwen3-8B 教师 | 教师在行处稠密信号，教师在行外由结果奖励探索 |
| **T2** | 同 T1，`--beta-teacher β*/10` | 教师权重敏感性 | — |
| B1（探索性） | ARPO 式熵门控分支 | 新采样器，不可 replay | 仅作方向性证据 |

- **教师**：Qwen3-8B（fp16，独立子进程、与 rollout 共用同一张卡——引擎释放后教师独占，`teacher_logprobs.py` 缓存逐 token logprob；tokenizer 与学生
  实测相同，缓存存 ids sha1 断言对齐）。
- **协议位剔除（训练前定稿，`teacher_logprobs.protocol_mask_positions`）**：教师项**不含**每个 assistant
  轮的首 token 与开头/结尾的协议标记（`<run_code>`/`</run_code>`、`<answer>`/`</answer>`）。依据是
  训练前在 iter0 replay 轨迹上测得的 logprob 诊断：Qwen3-8B 的 chat 模板让它在每轮开头期待 `<think>`
  特殊 token，首 token（`<`）的 x = T − lp 在 **925/925 轮上 ≈ −40**（A_t ≈ −1）；SFT 自创的标记
  token 也是 x ≈ −14（`<run_code>` 的 `>`）与 −8~−17（闭合标记）。这些位置的分歧度量的是格式惊讶
  而非教师能力，若不剔除会系统性压低"开轮/收尾"token。代码与推理内容一律保留（实测 94.2%
  的 assistant token 进入教师项）。
- **教师信号定标（只看 logprob、不看结果）**：`β* = 1 / mean|A_t|`（A_t = exp(T_t − lp_t)−1，在 iter0
  replay 轨迹的 assistant token 上统计、协议位剔除后，学生 = RFT merged），按 1-2-5 尾数取整；使教师项与
  |a|≈1 的结果优势同量级。定标数字在训练前回填到本节。
- **β* 定标结果（2026-12-26 训练前回填，`teacher_logprobs.py --calibrate`）**：剔除 6746 个协议位
  （首 token 925 + 标记 5821）后 eligible token 108606；mean x = −0.211，教师更高占比 0.495（两侧平衡），
  mean|A_t| = 0.0895（clip=20；clip=10 为 0.0857，clip=3 为 0.078），clip=20 裁剪占比 0.023%，
  q99|x| = 6.6。**β* raw = 11.2 → β* = 10；T2 = β*/10 = 1。** 不剔除协议位的全量 assistant 统计会被首 token
  主导（115352 token：mean x −0.65、mean|A| 0.105、3.3% 的 token 被打成 A≈−1；β raw 9.5），故以剔除后口径定标。
- **A_t 裁剪**：`clip(exp(x)−1, max=20)`（教师比学生自信 e^3 以上的 token 不再放大；裁剪占比进 stats）。
- **违规定义**：`r_format==0 ∨ r_over>0 ∨ dup_ref`。合规子集内 shaped 奖励 = r_pass + 常数
  （合规者 fmt 全为 1）→ G1 的归一化优势与 outcome 模式**逐 bit 相同**，故 G1 vs R0 是纯单变量。
- **全败合规组**（r_pass 全 0 且无违规）：各臂优势全 0，照基线滤掉（不引入第二机制）。

### 3.1 判定规则（预注册）

- **保真度门（先于一切比较）**：R0 第 0 轮（replay）贪心 train89 与历史 replay R0（0.7401）
  差 ≤0.01，否则先查代码再谈结论；不作逐 bit 复现主张（shuffle 子集/fp16 非确定性）。
- **G1 vs R0**（Q3）：第 0 轮配对比较为**主判据**（同轨迹，唯一差异=优势构造）；
  held-out Δavg_pass confirmed → PASS；directional 且违规率/提交率改善 → 方向性 PASS；否则如实报 null。
  次要：全败组占比、submit/fmt、held-out frontier 子集。
- **T1 vs R0**（Q4）：同上口径。额外看 `teacher_clip_frac`（>1% 说明裁剪过紧，结论降级为方向性）。
- **T1 vs T2**：β 单调性（T2 应弱于 T1 或同向）；若 T2 > T1 则 β* 定标假设被证伪，如实报告。
- **B1**：只报方向性；不作 PASS/FAIL 主张。
- **Q1/Q2（既有 checkpoint 的 held-out 补测）**：描述性报告——GRPO-vs-RFT、GiGPO-vs-GRPO 的
  held-out Δ + CI；LCB 的"GiGPO 增益未迁移"结论是否在 n≥300 上复现，照实写。

## 四、资源与时间预算（预注册时估计）

| 项 | 预算 | 实测回填 |
|---|---|---|
| TACO 池（600 题→pool→变异） | ~15 min CPU | pool 281（6 min）；built **273**（53s）|
| APPS 池（introductory/interview 3454 题） | ~30 min CPU | pool **2418**（18.5 min，48 核）；built **2329**（3.3 min）|
| held-out 组装（TACO 273 ∪ APPS 277） | — | **550** 题，`c4_heldout.py select` |
| 基座从零筛查（550 题 ×9，判分 24 进程并行） | ~6 min GPU | 生成 **55 min**（GPU 3，gpu-util 0.7，贪心 1 + 采样 8，长题 768 new tokens）+ 判分 **12 min**（24 进程 spawn）= 67 min，估计低估 11×；坑：gpu-util 0.9 在 V100 上 8 采样长 prompt 批量生成 OOM（注意力 kernel 工作区 108 MiB 分配失败，空闲仅 24 MiB）→ 整套栈统一 0.7 |
| 既有 12 checkpoint × (train89 + held-out 550) 贪心 | ~2.5 h GPU（三卡并行）| 实测 train89 ≈ 6 min、held-out-550 ≈ 72–81 min/ckpt（生成 ≈ 70 min + 判分；§2.1 的 26 min 估计低估 3×，LCB 21 题是短题）→ 12 ckpt 三卡 ≈ 6 h |
| 每臂 4 iters（含每轮 train89 + held-out 550 评测） | ~3 h GPU | iter0（replay：训练+合并+两套评测）实测 ≈ 115 min；iter1 实测 91–105 min/iter（R0 96 / G1 105 / T1 91；其中 held-out 评测 67–83 min、训练 3.6–3.9 min、train89 4–5 min）→ 每臂 ≈ 7 h，估计低估 2× |
| 教师缓存（Qwen3-8B，356 轨迹 iter0） | — | 已算；β* 定标见 §三 |

评测时长的两条实测教训（预注册后、首批评测中落地，详见 `C4_README.md` 坑记录 11–13）：held-out
长题多轮后 prompt 超过 8192 会让 vLLM 抛校验异常、整批评测中途崩（首次 R0/G1 评测在第 14 min 死亡）
→ 统一"上下文预算守卫"（所有 checkpoint 同口径）；判分改 8 进程 spawn Pool，与串行结果 0/89 不一致，
89 题判分 72 s → 35 s（550 题 ≈ 7 min → ≈ 1.5 min；含 netns 内核串行开销）。

构建期发现（先于任何评测落盘）：3.10 内核 `unshare -rn` 的 netns 创建是内核级串行的，24 并发下
单次 2.2s（最长 4.6s），把 3s 单 case 超时打成假超时（159/290）；建池脚本关闭网络隔离
（只跑可信题解/变异体，RLIMIT 照常）后 0/290。rollout 判分路径未改。

## 五、结果回填

### 5.1 构建统计（2026-12-26）

| 来源 | 原题 | 封装后参考解全过（pool） | 变异建成 | 难度分布 | 弃题主因 |
|---|---|---|---|---|---|
| TACO EASY/MEDIUM/MEDIUM_HARD | 600 | 281 | 273 | E81 / M96 / MH96 | 无解全过 192、测试 <5 73、首例不过 52 |
| APPS introductory/interview（test split） | 3454 | 2418 | 2329 | interview 1933 / introductory 396 | 测试 <5 697、首例不过 250、无解全过 89；变异无合格 89 |
| **held-out-ALL** | — | — | **550** | TACO E81/M96/MH96 + APPS interview 230 / introductory 47 | seed 42 抽样，见 §2.1 |

变异体验收：可见测试必失败 + 隐藏通过率 ∈ [0, 0.95) + 资源型异常判废（两套数据同一口径）；
隐藏通过率均值 TACO 0.214 / APPS 0.223。

### 5.2 污染量化（基座从零作答）（2026-12-27 回填，`logs/heldout/frontier_heldout_base.json`）

基座 Qwen3-4B-Instruct-2507 对 550 题**不给 buggy code、只看题面**从零作答（贪心 1 + 温度 1 采样 8，同一套隐藏测试 + 查重门）：

| 切片 | n | memorized（贪心满分） | frontier（贪心未满分、采样 ≥1 全过） | unsolved（9 次全败） | 贪心满分率 | pass@9 | dup（逐字=参考解） |
|---|---|---|---|---|---|---|---|
| **全部** | 550 | **181（32.9%）** | 100（18.2%） | 269（48.9%） | 32.9% | 51.1% | **0.0%** |
| APPS | 277 | 107 | 43 | 127 | 38.6% | 54.2% | 0.0% |
| TACO | 273 | 74 | 57 | 142 | 27.1% | 48.0% | 0.0% |
| introductory / interview | 47 / 230 | 24 / 83 | 4 / 39 | 19 / 108 | 51.1% / 36.1% | 59.6% / 53.0% | 0.0% |
| EASY / MEDIUM / MEDIUM_HARD | 81 / 96 / 96 | 27 / 26 / 21 | 17 / 27 / 13 | 37 / 43 / 62 | 33.3% / 27.1% / 21.9% | 54.3% / 55.2% / 35.4% | 0.0% |

**memorized 32.9% > 30% → 触发预注册阈值：本文所有 held-out 结论一律标注"污染不可忽略"。** 含义：三分之一的 held-out 题基座不训就会，
这是"已掌握"的**上界**、"见过题"的**下界**；分布不均（APPS 38.6% vs TACO 27.1%；introductory 51% vs MEDIUM_HARD 22%），
所以所有对比一律在同一 550 题上配对，不跨集合比绝对值。

两条边界事实：(1) 基座从零作答 **550 贪心 + 4400 采样 0 次逐字复现参考解**——参考解文本对基座不可检索，后续 T1/T2 训练中出现的逐字复现
（§5.4）不是学生自己的记忆；(2) 修复设定与筛查设定不同：轨迹里给的是"参考解 AST 变异一次"的 buggy code，单点改对的修复可能与参考解文本重合，
这就是 RFT/GRPO 各 checkpoint 3–4% 的查重门基线（`tab_dup`）。

frontier 子集 = memorized ∪ frontier（n=281，基座至少能解一次的题）作次要结论（`logs/v2/analysis.md` "frontier 子集"节、论文 tab:frontiercontrast）；
269 道 unsolved 对几乎所有 checkpoint 都贡献 0 分，只稀释配对差不增加区分度。

**分层 × 逐字复现核对**（§5.4 预留的核对项；`analyze_v2.py` "基座从零分层"节、论文 tab:strata / tab_dup 末三列）：

| policy | memorized avg (dup) | frontier avg (dup) | unsolved avg (dup) | dup 合计 |
|---|---|---|---|---|
| RFT（起点） | 0.735 (11) | 0.627 (5) | 0.305 (3) | 19 |
| R0 iter3 | 0.768 (10) | 0.679 (3) | **0.411** (5) | 18 |
| G1 iter3 | 0.764 (12) | 0.634 (4) | 0.313 (2) | 18 |
| T1 iter0 → iter3 | 0.703 → **0.362** (15 → 61) | 0.589 → 0.232 (7 → 26) | 0.313 → **0.165** (12 → **45**) | 34 → 132 |
| T2 iter0 → iter3 | 0.681 → 0.443 (13 → 55) | 0.599 → 0.286 (5 → 26) | 0.317 → 0.275 (9 → 37) | 27 → 118 |

读法：(a) **朴素 GRPO 的增益落在基座解不出的 unsolved 层**（RFT→R0 iter3：0.305→0.411；历史 GRPO it3 0.438），memorized 层贴顶（0.735→0.768）
——GRPO 在这个 benchmark 上不是在抬"背题分"，是在加解；(b) T1 的 132 次逐字复现里 **45 次（34%）落在基座 9 次全败的 unsolved 题**（T2：37/118 = 31%），
且 T1 在 memorized 层从 0.703 跌到 0.362——既毁掉学生会做的题，又在学生根本不会的题上逐字吐出参考解：这段文本只能来自教师。
（原核对项"T1 逐字复现的题是否落在基座从零解不出的 stratum"——**是，三分之一落在那里，其余在 memorized/frontier 层同步上升**。）；
(c) G1 的 unsolved 层停在 0.265–0.313（R0 同期 0.319→0.411）——查重/合规门扣分的恰恰是"再提交一次就可能对"的难题。


### 5.3 既有 checkpoint 的 held-out 补测（2026-12-27 回填；`analyze_v2.py` → `logs/v2/analysis.md` "既有 checkpoint"节）

全部 12 个既有 checkpoint（greedy、同一套 SYSTEM/MAX_RUNS=5/MAX_TURNS=6/上下文守卫）放到 held-out-550 上；Δ 为配对差 pt
[95% CI]（配对 bootstrap 10k，seed 0），p 为符号翻转置换 + Holm（对同一 ref 的全部对照一起校正）：

| checkpoint | held-out avg_pass | full [Wilson] | submit | dup | vs RFT（n=550） | 同轮配对（GiGPO vs GRPO / R1 vs R0） | frontier 子集 vs RFT（n=281） |
|---|---|---|---|---|---|---|---|
| base（多轮基座） | 0.1841 | 0.155 [0.127, 0.187] | 0.278 | 4 | **−32.1** [−36.4, −27.6] confirmed 反向 | — | **−40.1** [−47.2, −33.0] |
| rft（冷启动起点） | 0.5050 | 0.416 | 0.638 | 19 | ref | — | ref |
| replay_R0（episode replay） | 0.5282 | 0.415 | 0.698 | 17 | +2.3 [+0.1, +4.7] directional | — | +2.7 [−0.0, +5.5] directional |
| replay_R1（turn-level replay） | 0.5112 | 0.416 | 0.665 | 19 | +0.6 [−1.8, +3.0] null | vs replay_R0 **−1.7** [−3.9, +0.4] directional 反向（p=0.12） | −0.3 [−3.7, +3.0] null |
| grpo_it0（历史 replay 起点） | 0.5220 | | | | +1.7 [−0.7, +4.1] directional | vs replay_R0 −0.6 [−2.9, +1.7] null（复现 v2 的 replay） | +1.1 [−2.5, +4.7] null |
| grpo_it1 | 0.5763 | 0.411 | 0.875 | 20 | **+7.1** [+4.6, +9.7] confirmed（p<0.001，W/L 134/40） | — | +3.9 [+0.6, +7.1] directional（Holm p=0.12） |
| grpo_it2 | 0.5604 | | | | **+5.5** [+2.8, +8.2] confirmed | — | +3.3 [+0.0, +6.6] directional（raw p=0.056） |
| grpo_it3 | 0.5818 | 0.424 | 0.975 | 19 | **+7.7** [+4.7, +10.7] confirmed（W/L 143/54） | — | +2.3 [−1.5, +6.0] directional |
| gigpo_it0 | 0.5181 | 0.400 | 0.709 | 21 | +1.3 [−1.1, +3.6] directional | vs grpo_it0 **−0.4** [−2.8, +1.9] null | +0.7 [−2.4, +3.8] null |
| gigpo_it1 | 0.5552 | 0.411 | 0.807 | 17 | **+5.0** [+2.6, +7.5] confirmed | vs grpo_it1 **−2.1** [−4.3, +0.1] directional 反向（p=0.07，W/L 54/79） | +2.3 [−1.1, +5.5] directional |
| gigpo_it2 | 0.5569 | | | | **+5.2** [+2.7, +7.6] confirmed | vs grpo_it2 **−0.4** [−2.9, +2.1] null | +3.7 [+0.2, +7.0]（raw p=0.037，Holm 后 n.s.） |
| gigpo_it3 | 0.5623 | | | | **+5.7** [+3.0, +8.5] confirmed | vs grpo_it3 **−2.0** [−4.6, +0.7] null（p=0.15，W/L 67/90） | +1.7 [−1.9, +5.3] null |

train89 同口径：rft 0.7287、replay_R0 0.7401、replay_R1 0.7401、grpo_it0 0.7200、grpo_it1 0.7516（vs rft +2.3 [−1.6, +6.4] directional）、
grpo_it2 0.7425、grpo_it3 0.7435（vs rft +1.5 [-3.1, +6.0]）、gigpo_it0 0.7341、gigpo_it1 0.7452（+1.7 [−1.9, +5.7] directional）、gigpo_it2 0.7537、
gigpo_it3 0.7200；同轮 GiGPO vs GRPO 的 train89 差 +1.4 / −0.6 / +1.1 / −2.4，CI 全含 0——89 题在 0.72–0.75 饱和。

**Q1 读法（GRPO 的 train89 增益是否迁移）：迁移。** grpo_it1 / it2 / it3 vs rft 在 550 题上 +7.1 / +5.5 / +7.7 confirmed；与 v2 新臂 R0
的 +4.5（iter0→1）同向同量级（R0 it3 vs rft **+7.2** [+4.4, +10.1]）。但两条限定必须一起报：(a) 在 frontier 子集（n=281）上
只剩 +3.9 / +3.3 / +2.3 directional（Holm 后均不 confirmed）——增益的大头在 unsolved 层（§5.2 末表：RFT 0.305 → grpo_it1/it3 0.410 / 0.438，memorized 层
0.735 → 0.772 / 0.763 贴顶）："GRPO 在加解，不是在抬背题分"，但也不是严格的 frontier 增益；(b) 污染不可忽略（§5.2 阈值触发）。

**Q2 读法（turn-level 信用的 train89 增益是否迁移）：不迁移，LCB 21 题的结论在 n=550 上复现。** turn-level replay（replay_R1）
vs 同轨迹 episode replay **−1.7** [−3.9, +0.4] directional 反向；历史 GiGPO 臂 vs 同轮 GRPO：it0 **−0.4** [−2.8, +1.9] null、
it1 **−2.1** [−4.3, +0.1] directional 反向、it2 **−0.4** [−2.9, +2.1] null、it3 **−2.0** [−4.6, +0.7] null——四轮 CI 全含 0、点估计全为负
（原 run 里 train89 贪心峰值 0.7561 vs 0.7414 的领先，在 held-out 上方向相反）。
描述性结论（turn-level 臂未在配对协议下重训，§三 只重评），不作为与 G1/T1 同等级的配对阴性结果。


### 5.4 新臂 R0 / G1 / T1 / T2

**保真度门**：R0 第 0 轮（replay）贪心 train89 = **0.7401**，与历史 replay R0（0.7401）差 0.0000 → PASS。
**非确定性记录**：G1 第 0 轮 train89 第一次跑 0.7183、因 held-out 崩溃重跑 0.7295（同一份权重、
同一贪心口径，差 1.1pt = 1 道题）；fp16 + vLLM 批内归约顺序导致贪心解码逐 run 有 ±1 题级抖动，
这是后面所有 |Δ|≈1pt "directional" 判定的噪声底。

**第 0 轮（replay，三臂消费同一份轨迹，唯一差异 = 目标函数）配对结果**（`analyze_v2.py`，2026-12-27 回填；
iter1–3 为 on-policy，跑完后补全下表）：

| 臂 vs R0 | held-out-550 Δavg_pass [95% CI] | 判定 | train89 Δavg_pass [95% CI] | 判定 |
|---|---|---|---|---|
| G1（约束门） | **−4.3** [−6.9, −1.8]（Holm p<0.001） | confirmed（**反向**） | −1.1 [−3.4, +0.2] | directional（反向） |
| T1（β*=10） | **−3.1** [−6.1, +0.0] | directional（反向） | −3.4 [−9.0, +1.1] | directional（反向） |

iter0 held-out 绝对值：R0 0.5224 / G1 0.4790 / T1 0.4919（full 0.413 / 0.407 / 0.413）。
行为诊断（held-out 550 贪心）：无合法 `<answer>` 的 episode R0 164 / G1 227 / T1 208——全部是
`<run_code>` 开头、用完 MAX_TURNS 仍未提交（runs≥5 的 episode 215 / 233 / 218）；提交率
0.702 / 0.587 / 0.622；dup 门命中 17 / 16 / **34**；ctx_exhausted 2 / 2 / 1。

- **G1 第 0 轮读法**：约束门把违规轨迹（含"用完轮数没提交"）统一打成 a=−λ，而在 held-out 这类
  更难的题上，全败组里**没有任何一条合法提交**可作正例——负优势只压低"继续 run_code"的 token，
  却没有信号教"何时提交"，结果提交率反而从 70% 掉到 59%。"全败组也有信号"的假设在**有合规样本**的组里成立、
  在**全违规**组里变成纯负压。
- **T1 第 0 轮读法**：教师项把策略拉向 Qwen3-8B 的分布，8B 对竞赛题更倾向写出接近标准题解的代码，
  dup 门命中翻倍（17→34，全部判 0）；`teacher_clip_frac` 0.00022、协议位剔除 5.5%、T_adv 均值 −0.014。

**第 1 轮（on-policy，各臂用自己 iter0 合并策略采样）配对结果**（2026-12-27 回填）：

| 臂 vs R0 | held-out-550 Δavg_pass [95% CI] | 判定 | train89 Δavg_pass [95% CI] | 判定 |
|---|---|---|---|---|
| G1（约束门） | **−6.9** [−10.3, −3.6]（sign-flip p=0.0001；McNemar 38/42 p=0.74） | confirmed（反向，连续两轮） | −1.7 [−4.6, +0.2]（2/7） | directional（反向） |
| T1（β*=10） | **−12.9** [−17.1, −8.8]（p=0.0001；McNemar 62/89 p=0.034） | confirmed（反向，较 iter0 扩大 4×） | **−14.3** [−22.9, −6.4]（p=0.0006；McNemar 2/14 p=0.004） | confirmed（反向） |

iter1 held-out 绝对值：R0 **0.5675** / G1 0.4982 / T1 0.4382（full 0.420 / 0.413 / 0.371）；提交率 0.824 / 0.602 / 0.611；
dup 门 17 / 10 / **65**。R0 自身较 iter0 +4.5pt（0.5224→0.5675）——**朴素 GRPO 在去污染 held-out 上是正增益**，
这是后面所有"机制 vs R0"比较的真实基线：两个机制不是"没帮上忙"，而是**把本来会涨的分拉低了**。
G1 的 held-out Δ 在 full-pass 翻转上仍平衡（38/42），差距全在部分分（wins/losses 60/139）——与 iter0
"压 partial、不教提交"的读法一致。T1 训练侧没有崩（on-policy rollouts fmt 90.7、pass 0.687、dup 36），
但贪心评测里 dup 门命中 17→34→65、train89 0.706→0.617：教师项把策略持续拉向"标准题解形态"并被判零，
这是教师锚定的真实代价而非格式崩塌。

**运行事故（如实记录）**：T1 在 iter2 教师缓存算完落盘后，`teacher_logprobs.py` 子进程在解释器退出阶段被
vLLM EngineCore teardown 竞态打成 SIGABRT（rc=−6），`subprocess(check=True)` 把整臂打断（03:40 CST）。
修复：子进程写完输出后 `os._exit(0)` 跳过 teardown；调用方以"输出行数 == 轨迹数"判成功而非退出码。
T1 以 `--start-iter 2 --base checkpoints/c4_v2_T1/policy_merged_T1` 续跑（03:50 CST）：iter2 的 356 条 on-policy
轨迹与教师缓存均来自打断前同一策略（iter1 合并权重），**逐字等价于不间断流程**（常规流程每轮的训练基座
本就是上一轮的 policy_merged、KL 参考亦如此），未重采样；iter0–1 的 stats 行保留。

**运行事故 2（如实记录）**：T2 在 iter3 的 356 条 on-policy 轨迹落盘后，教师子进程引擎启动失败
（`Free memory on device cuda:0 (26.21/31.73 GiB) ... less than desired GPU memory utilization (0.85, 26.97 GiB)`，
10:58 CST）：on-policy 轮里教师与训练共用一张卡，父进程自己残留 2–5 GB、上一轮引擎释放有延迟，iter1/2 恰好够用、
iter3 差 0.76 GB。修复：`ensure_teacher_cache` 启动前查空闲显存——先等回落（≤5 min），仍不够就把教师 `--gpu-util`
降到刚好放得下（下限 0.6），子进程失败同样降档重试 3 次（`--teacher-gpu-util` 为上限）。T2 以
`--start-iter 3 --base checkpoints/c4_v2_T2/policy_merged_T2` 续跑（11:00 CST），复用打断前落盘的 356 条 iter3 轨迹，
逐字等价于不间断流程；iter0–2 的 stats 行保留。

**第 2 轮配对结果**（2026-12-27 回填；`analyze_v2.py` 新增"结果分解"与"查重门反转事实"两表）：

| 臂 vs R0 | held-out-550 Δavg_pass [95% CI] | 判定 | train89 Δavg_pass [95% CI] | 判定 |
|---|---|---|---|---|
| G1（约束门） | **−4.5** [−7.8, −1.3]（Holm p=0.008；McNemar 48/37 p=0.28） | confirmed（反向，三轮连续，幅度回落 −6.9→−4.5） | +0.7 [−1.5, +3.4]（0.7453 vs 0.7385） | null |
| T1（β*=10） | **−25.6** [−29.8, −21.1]（p=0.0001；McNemar 42/127 p<0.001） | confirmed（反向，持续扩大 −3.1→−12.9→−25.6） | **−26.2** [−36.0, −16.7]（McNemar 2/22） | confirmed（反向） |

iter2 held-out 绝对值：R0 0.5669 / G1 0.5220 / T1 0.3114。R0 自 iter1 起进入平台（0.5675→0.5669）。
- **G1 的结果分解**（full / partial / 有答案零分 / 无答案）：R0 232 / 171 / 58 / 89，G1 **243** / **82** / 23 / **202**——
  G1 的 full-pass 反而比 R0 多 11 题（不显著），但把"部分分"换成了"不提交"：partial 几乎减半、无答案翻倍
  （全部是用完 5 轮仍 `<run_code>`）。训练池 train89 上 G1 已追平 R0（+0.7，null）。读法：约束门的"合规才算"
  在训练池内学会的是"一次写对或别交"，到 held-out 更难的题上就表现为全有或全无。
- **T1 的真实机理 = 教师把参考题解漏给学生**：T1 held-out 查重门命中 124/550（**22.5%**，iter0 6.2% → iter1 11.8%），
  R0 稳定 3%、G1 2%；124 条命中**全部**是隐藏测试满分（逐字复现参考解），即没有查重门时 T1 会报出 0.5369 而非
  0.3114（ungated−gated +22.6pt）。即便 ungated 口径 T1 仍低于 R0（0.537 vs 0.603），结论方向不变，但只有查重门
  让"教师锚定 → 逐字背诵"这条污染通道可见。Qwen3-8B 对 TACO/APPS 题目的记忆经由蒸馏进入 4B 学生，是
  KL-to-teacher 在污染数据集上的一条**隐性污染路径**——这是本轮最重要的单条发现，写入技术报告 §7.3。
  （核对已落盘：T1 iter3 的 132 次逐字复现中 45 次落在基座 9 次全败的 unsolved 层、61 次 memorized、26 次 frontier；见 §5.2 末表。）

**第 3 轮配对结果**（2026-12-27 回填；R0 / G1 / T1 三臂全部跑完 4 轮）：

| 臂 vs R0 | held-out-550 Δavg_pass [95% CI] | 判定 | train89 Δavg_pass [95% CI] | 判定 |
|---|---|---|---|---|
| G1（约束门） | **−5.7** [−9.1, −2.4]（Holm p=0.0008；McNemar 53/39 p=0.17；wins/losses 72/134） | confirmed（反向，**四轮全负**，幅度 −4.3/−6.9/−4.5/−5.7） | +0.5 [−1.8, +3.3]（0.7461 vs 0.7414） | null（连续两轮追平） |
| T1（β*=10） | **−33.5** [−37.9, −29.1]（p=0.0001；McNemar 46/153 p<0.001） | confirmed（反向，单调坍缩 −3.1→−12.9→−25.6→−33.5） | **−29.0** [−38.8, −19.3] | confirmed（反向） |

iter3 held-out 绝对值：R0 **0.5772** / G1 0.5198 / T1 0.2421；R0 自 iter1 起平台（0.5675 / 0.5669 / 0.5772，±1pt 内）。
结果分解（full / partial / 有答案零分 / 无答案 / dup 门命中）：R0 225 / 202 / 68 / 55 / 18，G1 **239** / 86 / 35 / **190** / 18，
T1 118 / 24 / 136 / **272** / **132**（24.0%，iter0 6.2% → 11.8% → 22.5% → 24.0%；R0 稳定 3%）；ungated 口径 R0 0.610 / G1 0.553 / T1 0.482。
训练侧（temp-1 rollouts，iter0→iter3）：fmt% R0 90.2→**96.6** / G1 90.2→86.5 / T1 90.2→83.7；违规轨迹数（格式 / 超轮 / 逐字复现）
R0 61→**35** / G1 61→**73** / T1 61→**112**；train pass R0 0.7065→0.7459 / G1 →0.7198 / T1 →0.5803。
T1 教师统计全程在标定区（adv 均值 −0.0142 / −0.0087 / +0.0112 / −0.0135，clip ≤0.022%，masked 5.4–6.4%）。
- **G1 的结论**：约束门四轮在两个池上没有赢过一次配对比较；held-out 上 full-pass 比 R0 多（239 vs 225，不显著），但 partial 不到 R0 一半、
  不提交是 R0 的 3.5 倍。训练侧 R0 的违规数在自然下降（61→35）、G1 反而上升（61→73）——被门打成 a=−λ 的轨迹里"用完轮数仍 run_code"占多数，
  门只压低这些轨迹的全部 token，而能示范"何时合法提交"的合规轨迹在门下优势为 0，**没有正例可学**；朴素 shaped reward 里"合规但没解出"的轨迹
  相对违规者拿到的隐性合规信用（compliance credit）恰恰是教会提交的信号。主判据（G1 > R0）**不成立且方向相反**。
- **T1 的结论**：主判据（T1 > R0）**不成立且方向相反**，且是单调坍缩——每多一轮教师锚定，逐字复现参考解的份额就再升一截；
  即便 ungated 口径 T1 也低于 R0（0.482 vs 0.610），查重门不翻转结论、只让通道可见。训练侧 fmt 仍 84–91%（未触发熔断），
  坍缩是向"教师记忆的题解"漂移而非格式崩塌。

**T2（β_T=1，弱教师锚）第 0 轮（replay，与 R0 / T1 同一份轨迹）**（2026-12-27 回填）：

| 臂 vs R0 | held-out-550 Δavg_pass [95% CI] | 判定 | train89 Δavg_pass [95% CI] | 判定 |
|---|---|---|---|---|
| T2（β_T=1） | **−3.4** [−6.4, −0.5]（sign-flip p=0.026；McNemar 32/32 p=1.0；wins/losses 49/88） | confirmed（反向） | −4.4 [−9.0, −1.0]（p=0.097；McNemar 0/4） | directional（反向） |

iter0 held-out 绝对值：T2 0.4880（full 0.413 与 R0 持平；partial 73 / 有答案零分 43 / 无答案 207），与 T1 同轮 0.4919（−3.1）不可区分；
dup 门命中 27，介于 R0 17 与 T1 34 之间；ungated 0.5371。教师统计：adv 均值 −0.0158、clip 0.00026、masked 5.5%——与 T1 同一批
缓存、只是 β 缩 10 倍，信号形态相同。读法：第 0 轮的 −3pt 级损失来自教师项本身（把合规轨迹的优势从结果信号上挪开），
与强度关系不大；β_T 是否决定后续坍缩速度，看 iter1–3。

**T2 第 1 轮（on-policy）**（2026-12-27 回填）：held-out **0.4573**，vs R0 同轮 **−11.0** [−14.9, −7.1]（sign-flip p=0.0001；
McNemar 51/72 p=0.07；wins/losses 80/168）confirmed（反向）；train89 0.6226，**−13.7** [−21.9, −6.1]（McNemar 2/13 p=0.007）confirmed（反向）。
dup 门命中 62/550（**11.3%**，iter0 4.9%），ungated 0.5701；结果分解 210 / 71 / 66 / 203。与 T1 同轮（0.4382、dup 65 = 11.8%、−12.9）
配对差 **+1.9**（p=0.16，CI 含 0）——**不可区分**。训练侧 fmt 89.9%、违规 66、教师统计 adv 均值 −0.0214 / clip 0.00018 / masked 5.7%。
读法：β_T 缩 10 倍**没有**放慢坍缩的起始——第 1 轮 dup 份额与 T1 同步从 ~5–6% 翻到 ~11–12%。目前看"蒸馏 = 污染通道"对强度稳健，
不是 β_T=10 的强度效应；第 2–3 轮看幅度是否也跟上 T1（T1 第 2 轮 −25.6）。

**T2 第 2 轮**（2026-12-27 回填）：held-out **0.3651**，vs R0 同轮 **−20.2** [−24.6, −15.8]（p=0.0001；McNemar 53/109）confirmed（反向）；
train89 0.5228，**−21.6** [−30.7, −12.9]（McNemar 2/18）confirmed（反向）。dup 门命中 103/550（**18.7%**，T1 同轮 22.5%），全部隐藏测试满分；
ungated 0.5523（gated 0.3651）；结果分解 176 / 43 / 110 / 221。与 T1 同轮配对差 **+5.4** [+2.0, +8.8]（p=0.0024）——第 2 轮起 T2 比 T1
慢一拍（−20.2 vs −25.6；dup 18.7% vs 22.5%），但方向、单调性与机理（逐字复现）完全一致。训练侧 fmt 90.4%、违规 73、
教师统计 adv 均值 +0.0035 / clip 0.00012 / masked 5.7%。
单调性检验中期读法：**起始不依赖 β_T**（第 1 轮两臂 dup 份额同步翻倍），**斜率略依赖 β_T**（β=1 慢约 5pt/轮）；"蒸馏 = 污染通道"对强度稳健。

**T2 第 3 轮**（2026-12-27 回填）：held-out **0.3324**，vs R0 同轮 **−24.5** [−29.0, −19.9]（p=0.0001；McNemar 62/133；wins/losses 72/268）confirmed（反向）；
train89 0.5047，**−23.7** [−33.7, −14.2]（McNemar 4/21）confirmed（反向）。dup 门命中 118/550（**21.5%**，T1 同轮 24.0%），全部隐藏测试满分；
ungated 0.5469（gated 0.3324；R0 同轮 ungated 0.610）；结果分解 154 / 45 / 121 / 230。与 T1 同轮配对差 **+9.0** [+5.8, +12.3]（p=0.0001；McNemar 58/22）
——与 T1 的差距逐轮拉开（+1.9 n.s. → +5.4 → +9.0）；train89 上 +5.3 [−1.1, +11.9] directional。训练侧 fmt 85.7%、违规 103、pass 0.624、
教师统计 adv 均值 −0.0146 / clip 0.0001 / masked 5.9%。

**T2 结论（4 轮齐）**：逐轮损失 −3.4 / −11.0 / −20.2 / −24.5，是 T1（−3.1 / −12.9 / −25.6 / −33.5）慢一拍的同一条轨迹；
预注册单调性检验读法：**起始不依赖 β_T**（两臂第 1 轮 dup 份额同步翻倍：4.9→11.3% vs 6.2→11.8%），**斜率依赖 β_T**（约 5pt/轮）。
"教师权重缩 10 倍买到的是时间，不是安全。" Q4 中 T2 vs T1 的预期（T2 ≥ T1 的方向）在第 2 轮起成立、第 1 轮不可区分。

（本节事故：第 3 轮首次启动 10:58 CST 时教师子进程因启动瞬间空闲显存差 0.76 GiB 被 vLLM 拒启，`--start-iter 3 --base policy_merged_T2`
11:00 续跑成功，复用已落盘 rollout 与缓存、位级等价；见"运行事故 2"与 C4_README 坑 16。）

**分层 × 逐字复现核对**：见 §5.2 末表——T1 132 次逐字复现中 45 次落在基座 9 次全败的 unsolved 层（T2 37/118），排除"学生自己背出来的"这一替代解释。

### 5.5 B1 分支（探索性）——**未运行**（2026-12-27 如实记录）

ARPO 式熵门控分支需要 rollout 引擎支持**状态分叉**（锁步批量生成中为高熵轮次派生子序列并各自续写），
与本仓库"vLLM 锁步 + 每轮重新编码整段 messages"的结构不兼容，改造量比本轮三个机制大一个量级
（与第九轮对 Tree-GRPO 的取舍同理）。本轮不占用 GPU 预算去改引擎，B1 只保留为预注册里的探索性条目，
**不作任何方向性主张**。本文 turn 级信用分配的证据仍全部来自 2026-09 的 GiGPO 式复现（Stage 0 反事实
"新增信号=0 是数学必然"、配对 replay R1−R0=0.0000、全量 4 iters 主判据 PASS 但增益未迁移到 LCB），
本轮只把那批既有 checkpoint 放到去污染 held-out-550 上补测（§5.3）。

## 六、诚实边界（主动项）

- 单 run 单 seed（replay 第 0 轮除外）；fp16 + vLLM 非确定性；不主张逐 bit 复现。
- held-out 的参考解为数据集自带题解（非官方 judge），special-judge 多解题在构建期被自然剔除
  （"no_solution_passes_all" 192/600）——这让 held-out 偏向"输出唯一"的题，如实记录。
- 教师为通用 instruct 模型（Qwen3-8B），未针对 agent 格式训练；教师在 `<run_code>` 轮上的
  "专业性"有限，T1 的结果只能说明"更强通用锚点"的效果，不能外推到"agent 专家教师"。
  教师的 chat 模板伪影（每轮首 token x ≈ −40）是**实测发现并剔除**的，不是先验假设——这说明
  跨模板蒸馏前必须先做 logprob 诊断，否则稠密信号会被格式位劫持（技术报告单列一条教训）。
- TACO/APPS 题目时间跨度早于 Qwen3 训练截止，memorized 层只能给污染**下界**（从零答不出 ≠ 没见过）。
