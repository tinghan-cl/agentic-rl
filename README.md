# 自研轻量 Agentic RL 训练栈（多轮 GRPO）+ 两个可插拔环境

> 单卡 V100（sm_70）上从零自研的**多轮工具调用 Agentic RL 训练栈**，配套两个可插拔环境：
> **检索环境**（多跳问答 `<search>`）与**代码执行环境**（多轮修码 `<run_code>`）。
> 核心论点：**环境是可插拔组件、训练层零改动复用**——同一套多轮可验证奖励 GRPO 方法横跨两类环境成立。

全部数字均为真实跑出（8×V100，Qwen3-4B）。本仓库只开源**代码 + 实验日志**；模型权重、检索索引、
数据集 parquet、训练日志等大体积产物不入仓（见 `.gitignore`，按下方命令重建）。

---

## 为什么自研（不用 verl / OpenRLHF / LLaMA-Factory）

- **V100 sm_70 无可用 kernel**：verl 官方镜像的预编译 torch 不含 sm_70，实测预研记录在案；
- **多轮 rollout 需与训练交替**且要自定义环境回复格式，现成框架的多轮接口约束多。

自研栈的三件核心工程（两环境共用）：
1. **vLLM 锁步多轮 rollout**：批量生成 → 解析工具标签 → 环境调用 → messages 追加 → next_active，
   单卡上 vLLM 推理与 HF/LoRA 训练交替；
2. **disable_adapter 零显存参考 KL**：参考模型 = 关闭 adapter 的同一份权重，不额外占显存；
3. **稳定性纪律**：组内归一化优势（GRPO）、零优势过滤（DAPO 动态采样同源）、作答/提交率熔断、
   逐轮轨迹落盘（崩溃可复盘）。

---

## 代码修码 Agent RL（多轮修码，可验证奖励）

把检索 Agent 项目的检索环境换成**代码执行沙盒**：模型看失败测试 → `<run_code>` 执行 → 看 stdout → 再修，
上限 5 轮，以 `<answer>` 提交终版；奖励 = 隐藏测试逐 case 通过率（稠密）。

### 环境设计（~100 行核心，无容器）

- **禁网** `unshare -rn` + **限时限内存禁写** `RLIMIT_CPU/AS(4GB)/FSIZE(0)` + 输出截断 + 最小 env；
- 与 2026 去 Docker 化趋势同向（SWE-MiniSandbox, ICML 2026）；
- **关键坑**：变异体验证必须在 **fork 子进程 + RLIMIT** 里跑——collatz 类变异（`3n+1→3n-1`）
  产生 bigint 指数爆炸，单次 C 级乘法进程内 SIGALRM 拦不住（实测膨胀到 46.8GiB 触发宿主机 OOM）。
  详见 [`C4_README.md`](C4_README.md) 坑记录 9。

### 奖励与防 reward hacking

`R = 1.0*r_pass + 0.2*r_format − 0.2*r_over`
- `r_pass` = 隐藏测试逐 case 通过率（稠密，缓解组内优势全零）；**终止门控**：无合法 `<answer>` → 0；
- **三道防作弊门**：① 禁网断远程泄题；② 隐藏测试只读、永不进 prompt、篡改判 0；
  ③ **查重门**：提交代码与参考解归一化相同 → 判 0（封堵逐字背诵污染）；
- 过程奖励默认不加（μCode"一步可恢复 MDP"理论，ICML 2025, arXiv 2502.20380）。

### 关键结果（89 净题训练子集，贪心解码）

**benchmark 污染一手实测**：Qwen3-4B-Instruct-2507 对 MBPP+ ∪ HumanEval+ 污染率 **76.5%**
（直答满分或逐字背参考解；MBPP+ 74.3% / HumanEval+ 81.0%），判 0 门 + 背题筛选后训练仅留 89 净题。

**三组对照 + GRPO 训练进程曲线**：

| 模型 | avg_pass（贪心） | submit | format_ok | avg_runs | dup |
|---|---|---|---|---|---|
| 基座直答（无执行反馈） | 0.2370 | — | — | — | — |
| 基座多轮（执行反馈，**+22.8pt**） | 0.4648 | 77.5% | 77.5% | 1.27 | 12 |
| RFT 多轮（93 正例冷启动，目标线） | 0.7295 | 88.8% | 88.8% | 1.76 | 8 |
| GRPO iter0 | 0.7305 | 88.8% | 88.8% | 1.82 | 6 |
| **GRPO iter1（峰值，+2.2pt over RFT）** | **0.7516** | **100%** | **100%** | 1.57 | 6 |
| GRPO iter2 | 0.7436 | 100% | 100% | 1.60 | 6 |
| GRPO iter3 | 0.7435 | 100% | 100% | 1.44 | 6 |

- **多轮 GRPO 超过 RFT 目标线**：贪心峰值 iter1 **0.7516（+2.2pt）**，对基座 +27.9pt（相对 60%）；
  格式/提交率一步到 100%，修复轮数收敛（1.82→1.44）。
- **修复行为深挖（`c4_deepdive.py`，配对判分修正自身叙事）**：轮数收敛 **不是**"学会修"——
  一次修对率 29.2%→**65.2%**（修复需求下降），而失败后修复成功率 11.1%→**0%**（小样本）。
  配对 Δ（首跑沙盒重判 vs 终版，对称 dup 门控）：基座在"首跑已过可见测试"上**过度编辑丢 9.3pt**，
  GRPO 把这个损失通道收敛到 **0.0**（学会"跑一次验证、过了原样提交"）；训练收益大头在**首版质量**
  （首跑 gated 0.6344→**0.7512**，+11.7pt）。F 分支（首跑失败 15~18 题、终版仅 0.07~0.17）是全部 headroom。
- **训练分 ≠ 部署分**：训练分布（temp 1.0）avg_pass 单调升 0.7065→0.7354，但**确定性贪心 iter1 见顶后平台**
  ——与检索 Agent 项目"贪心/采样口径背离"同现象**跨环境复现**，部署按贪心口径选 **iter1**。
  iter1→iter3 题级 diff：掉分**仅 1 题**、单题噪声 ±1.1pt > 回落 0.8pt，故为"iter1 起进入平台"而非系统性过拟合。
- **RL 收益形态由任务结构决定**（两环境镜像，一手日志对照）：检索 Agent 项目多跳 QA"一搜即对率 0%、天然多步"→
  RL 提升**多步内终答质量**（多搜 EM 1.40%→26.71%）；代码 Agent 项目函数级修码"一步可恢复"→ RL 最大化**一次成功率**。
- **reward hacking 无演化**：dup/grade_timeout 全程钉死 6/2，逐字 dup 全判 0，
  difflib 相似度抽查未见"改写绕查重"。

完整实验日志（M0 环境原型 → M1 基线 → M2 GRPO → M3 评测消融 → LCB 池外 → v2 预注册轮，16 条坑记录）：
[`C4_README.md`](C4_README.md)。

### v2 预注册轮：去污染 held-out-550 上的单变量对照（[PREREG_V2.md](PREREG_V2.md)）

550 道 TACO ∪ APPS test 题经同一套 AST 变异管线修成函数级修码任务（从未参与训练），第 0 轮所有臂 replay
**同一份** 356 条轨迹（首个更新精确配对），之后 on-policy；配对 bootstrap 95% CI + 置换 p + McNemar + Holm。

| 臂（唯一差异） | held-out avg_pass iter0→3 | Δ vs 同轮 R0 [95% CI] | 判定 |
|---|---|---|---|
| R0 朴素 episode GRPO | 0.5224 / **0.5675** / 0.5669 / 0.5772 | 参照（第 1 轮 **+4.5pt** over RFT 起点，之后平台） | — |
| G1 约束门（`--constraint-gate lagrangian`） | 0.4790 / 0.4982 / 0.5220 / 0.5198 | −4.3 / −6.9 / −4.5 / −5.7，四个 CI 全排 0 | **confirmed 反向，四轮全负** |
| T1 KL-to-teacher（Qwen3-8B，β_T=10） | 0.4919 / 0.4382 / 0.3114 / 0.2421 | −3.1 / −12.9 / −25.6 / −33.5 | **confirmed 反向，单调坍缩** |
| T2 同 T1，β_T=1 | 0.4880 / 0.4573 / 0.3651 / 0.3324 | −3.4 / −11.0 / −20.2 / −24.5，四个 CI 全排 0 | **confirmed 反向，慢一拍的同一条坍缩轨迹** |

- **约束门拿掉了 shaped reward 的隐性"合规信用"**：同一份轨迹上正优势质量 62.9→33.3、负质量 ×1.5；能示范
  "何时合法提交"的合规轨迹优势归零，策略学成"一次写对或别交"——held-out full-pass 反而比 R0 多（239 vs 225），
  但 partial 86 vs 202、不提交 190 vs 55。
- **KL-to-teacher 是污染通道**：逐字复现参考题解的 episode 份额 3%→24%（dup 门命中全部隐藏测试满分）；
  去掉查重门 T1 会报 0.482 而非 0.242，仍低于 R0 的 0.610。教师统计全程在标定区（clip ≤0.03%），信号"正常工作"正是问题所在。
  β_T 缩 10 倍（T2）**起始不变**（第 1 轮 dup 份额同样翻倍到 11.3%）、**斜率慢约 5pt/轮**（−3.4 / −11.0 / −20.2 / −24.5，
  与 T1 同轮配对差 +1.9 n.s. → +5.4 → +9.0）——缩教师权重买到的是时间不是安全。
- **基座从零筛查：污染不可忽略**。550 题里基座贪心从零满分 **181（32.9%，超 30% 预注册阈值）**、采样能解 100、9 次全败 269；
  基座从零 **0 次逐字复现参考解**（550 贪心 + 4400 采样）。分层看：朴素 GRPO 的增益落在基座解不出的 unsolved 层
  （RFT→R0 iter3 0.305→0.411，memorized 层贴顶 0.735→0.768）；T1 的 132 次逐字复现里 **45 次落在 unsolved 层**（T2 37/118）
  ——学生自己从没解出的题被逐字吐出参考解，只能来自教师。
- **既有 checkpoint 补测（Q1/Q2）**：历史 GRPO it1 / it2 / it3 vs RFT **+7.1** [+4.6, +9.7] / **+5.5** [+2.8, +8.2] / **+7.7** [+4.7, +10.7] confirmed
  （it0 +1.7 [−0.7, +4.1] directional）——同样的对比在 train89 上只有 +2.3 / +1.5 且 CI 含 0（89 题在
  0.72–0.75 饱和），held-out 才分辨得出；frontier 子集（n=281）上缩到 +3.9 / +2.3 directional，大头在基座解不出的 unsolved 层。
  **turn-level 信用的增益不迁移**：同轮 GiGPO vs GRPO it0–3 = −0.4 / −2.1 / −0.4 / −2.0（CI 全含 0、全为负），turn-level replay vs
  episode replay −1.7 [−3.9, +0.4]——LCB 21 题的结论在 n=550 上复现（描述性：turn-level 臂只重评未重训）。

---

## 检索 Agent RL（多跳问答，多轮 `<search>`）

同一套训练栈的检索环境：Qwen3-4B 训成"检索—推理—再检索"的多步 Agent（HotpotQA / Bamboogle）。

- **结果**：多跳 QA EM 由无检索 **4.20 → 26.60**（F1 13.15→37.04，n=500 贪心），
  超同检索器单次真实 RAG（13.80）**+12.8pp**，距 oracle 上界 3.4pp；OOD Bamboogle EM 20.0；
  RL 消融 +21.2pp；作答率 4.4%→99.6%，平均搜索 3.96→2.65（学会"少搜早答"）。
- **过程奖励门控教训**：不门控时"搜而不答"白拿过程分，一轮更新作答率 20%→0.2%（坍缩）；
  门控后一轮抬到 86%。
- 完整日志：[`M0_README.md`](M0_README.md)。

---

## 规模化与引擎优化（2026-09 迭代轮）

对标后训练工程的三个硬课题（规模放大 / 多机多卡 / vLLM·SGLang 深度定制），
在 8×V100 边界内做的迭代轮——**每个数字实测、估算显式标注**：

- **vLLM 深度定制实证**（`poc_vllm_bench.py`，`logs/poc_vllm/`）：CUDA graph 在
  sm_70 上 89 题交付负载 generate wall **−35.5%**（290→443 out tok/s）且贪心
  **0/89 翻转**（预注册不变性判据）；prefix caching V1 默认态审计（"没配置"≠"没开"）
  与 KV 容量约束（101k KV vs ~222k 并发会话前缀）；六配置矩阵+跨 run 噪声 ~10% 口径。
- **共置量化**：训练 iter 全环 rollout 相 **78.8%** vs 训练相 21.2%——
  "rollout 是第一瓶颈"的单卡实测；换载税本体仅 ~2–3%。
- **vLLM EngineCore fork 死锁排查**（[`ENGINE_HANG_RCA.md`](ENGINE_HANG_RCA.md)）：
  训练循环内建引擎 4/4 挂死 → 全新容器二分 E1-E12 → 模块组合触发的
  fork-while-threaded 死锁 → `VLLM_WORKER_MULTIPROC_METHOD=spawn` 修复。
- **GiGPO 式 turn 级优势**（`c4_gigpo.py` / `c4_train_gigpo.py`，单测 31/31）：
  Stage 0 离线反事实（"新增信号=0 是数学必然，真实机理是 mixed 组内信用重分配"）、
  Stage 1.5 配对 replay 完美单变量对照（R1−R0=0.0000，GATE-PASS-NO-SIGNAL）、
  Stage 2 全量 4 iters（`logs/poc_gigpo/`，详见 `C4_README.md` §三-D）。
- **规模放大方案**（[`SCALE_UP.md`](SCALE_UP.md)）：实测锚点表 + verl 组件级
  迁移映射（≈1.5–2 周）+ 8B/30B-MoE/70B 三档外推模型（假设显式）+
  千卡 disaggregated 预案（设计级，如实标注）+ 工程要求映射表。

---

## 代码结构

```
共享训练栈（两环境复用）
  m3_env.py            GRPO 组内归一化优势（环境无关，代码 Agent 项目直接 import 复用）
  mask_utils.py        encode_chat_assistant_only（仅 assistant token 计损失）
  m2_merge.py          LoRA merge 到 base

代码 Agent 项目：代码执行环境（c4_*）
  c4_env.py            无容器沙盒（unshare 禁网 + rlimit）+ 稠密奖励 + 判分
  c4_tasks.py          AST 单点变异注入 bug + MBPP+/HumanEval+ 双源任务构建
  c4_test_env.py       25 项 CPU 单测（沙盒防御 / 判分 / 防泄漏审计）
  c4_rollout.py        vLLM 锁步多轮 rollout（<run_code> 反馈进 messages）
  c4_baseline.py       基座直答基线 + 背题筛选
  c4_rft.py            RFT：采样 → 正例过滤 → LoRA SFT 冷启动
  c4_train.py          多轮 GRPO 训练循环（训练层逐行复用 m3_train.py）
  c4_fix_dup.py        task_id 撞车修复（见坑记录 10）
  c4_deepdive.py       修复行为深挖（Phase1 轨迹统计 + Phase2 首跑沙盒重判分配对，纯日志无 GPU）
  poc_vllm_bench.py    WS-1 vLLM 定制实证（A0 冒烟/A1 六配置矩阵+不变性/计时代理）
  c4_gigpo.py          GiGPO 式 turn 级优势（锚点=(task, 可见判定 P/F/E 全前缀)）
  c4_train_gigpo.py    turn 级优势训练臂（c4_train 姊妹拷贝，超参全不动，含 --replay）
  poc_gigpo_offline.py Stage 0 离线反事实（γ/ω 网格、锚点密度、信用重分配统计）
  poc_gigpo_test.py    31 项 CPU 单测（spans 对齐/恒等性/锚点分组）
  poc_gigpo_compare.py Stage 1.5/2 配对对比器（修复指标族+隐藏判分+预注册判定）

代码 Agent 项目 v2：池外 held-out 扩池 + 三机制单变量对照（PREREG_V2.md）
  c4_taco_pool.py     Step1 TACO/APPS 程序级题 → 函数式题池（solve(stdin)->stdout，AST 展开 main 守卫）
  c4_ext_build.py     Step2 题池 → AST 单点变异 → tasks/hidden（与 c4_tasks 同验收规则，mp.Pool 并行验证）
  c4_heldout.py       题集组装（TACO 273 ∪ APPS 277 = held-out-550，seed 42）+ frontier 子集切分
  c4_frontier.py      基座从零解筛查（贪心 1 + 采样 8）→ memorized / frontier / unsolved 分层 + dup 率
  c4_train_v2.py      统一实验训练器：--kl-ref teacher（KL-to-teacher）/ --constraint-gate（优势构造门）/ --replay-iter0
  teacher_logprobs.py 教师逐 token logprob 缓存（vLLM prompt_logprobs）+ 协议位剔除 + β* 定标（只看 logprob）
  stats_tools.py      配对统计：配对 bootstrap CI + 符号翻转置换 + 精确 McNemar + Wilson + Holm
  analyze_v2.py       结果汇总（既有 checkpoint 补测 + 各臂逐轮）→ logs/v2/analysis.{json,md}
  c4_v2_selftest.py   CPU 自检（教师 loss 梯度方向 / 门控恒等性 / 统计工具）
  run_v2_arms.sh      R0 / G1 / T1 / T2 实验臂启动器（每臂独立 --out，第 0 轮共用 replay 轨迹）
  run_heldout_evals.sh / run_existing_evals.sh   held-out-550 + train89 贪心补测（12 个既有 checkpoint）
  paper/              arXiv 技术报告源码（main.tex + make_tables.py 自动出表 + citations_verified.md）

检索 Agent 项目：检索环境（m*_* / zh_*）
  m0_rollout.py m1_baseline*.py m2_sft_*.py m3_prep_rl_data.py
  m3_rollout.py m3_train.py m3_train_reinforce.py build_bm25_index.py textproc.py
  zh_*.py              中文迁移子实验（字 bigram 分词 + 四级门控）
```

---

## 复现（代码 Agent 项目）

> 长任务铁律：在 docker 内跑必须 `--security-opt seccomp=unconfined`（否则默认 seccomp 拦截
> `unshare -rn`，禁网静默降级）；长训练用 `docker run -d --name xxx`（detached，生命周期与会话解耦，
> 切勿 `--rm` + 后台/管道——docker client 被杀会连坐容器静默死亡，见坑记录 8）。

```bash
# 0. 数据：下载 EvalPlus 的 MBPP+ / HumanEval+ parquet 放到 data/mbpp/
#    mbppplus.parquet, humanevalplus.parquet

# 1. 沙盒单测（25 项，纯 CPU）
python c4_test_env.py

# 2. 构建任务池（AST 单点变异注入 bug + 判分表）
python c4_tasks.py --n 400 --seed 42 \
  --parquets data/mbpp/mbppplus.parquet,data/mbpp/humanevalplus.parquet
#    → data/c4/tasks.jsonl + hidden.jsonl

# 3. 基座直答基线 + 背题筛选（剔除污染题 → 89 净题训练池）
python c4_baseline.py --model Qwen/Qwen3-4B-Instruct-2507
#    → data/c4/tasks_train.jsonl + hidden_train.jsonl

# 4. 基座多轮贪心基线（执行反馈价值）
python c4_rollout.py --model Qwen/Qwen3-4B-Instruct-2507 \
  --tasks data/c4/tasks_train.jsonl --hidden data/c4/hidden_train.jsonl \
  --temperature 0 --G 1 --out logs/c4_baseline_multiturn.json

# 5. RFT 冷启动（采样 → 正例过滤 → LoRA SFT）
python c4_rft.py --model Qwen/Qwen3-4B-Instruct-2507
#    → checkpoints/c4_rft_merged

# 6. 多轮 GRPO 训练（训练层复用 m3_train.py）
python c4_train.py --base checkpoints/c4_rft_merged --n-iters 4 --group-size 4
#    → checkpoints/c4_grpo/iter{0..3}_merged + stats.jsonl

# 7. 贪心评测（按交付口径选点 = iter1）
python c4_rollout.py --model checkpoints/c4_grpo/iter1_merged \
  --tasks data/c4/tasks_train.jsonl --hidden data/c4/hidden_train.jsonl \
  --temperature 0 --G 1 --out logs/c4_grpo_iter1_multiturn.json

# --- v2：池外 held-out-550（PREREG_V2.md §2；数据集 TACO / APPS 的 test parquet 放到 data/taco / data/apps）---
# 8. 程序级题 → 函数式题池 → AST 变异 → 题集组装（CPU，48 核分钟级）
python c4_taco_pool.py --source taco --out data/taco/pool.jsonl
python c4_taco_pool.py --source apps  --out data/apps/pool.jsonl
python c4_ext_build.py --pool data/taco/pool.jsonl --out data/c4_taco   # → data/c4_taco/{tasks,hidden}.jsonl
python c4_ext_build.py --pool data/apps/pool.jsonl  --out data/c4_apps
python c4_heldout.py select            # → data/heldout/{tasks,hidden}.jsonl + tids.txt + composition.json

# 9. 基座从零解筛查（污染量化 + frontier 分层；单卡）
python c4_frontier.py --phase generate --pool data/taco/pool.jsonl data/apps/pool.jsonl \
  --tids data/heldout/tids.txt --k 8 --out logs/heldout/frontier_heldout_base.json
python c4_frontier.py --phase grade --out logs/heldout/frontier_heldout_base.json --workers 24
python c4_heldout.py frontier --heldout data/heldout --frontier logs/heldout/frontier_heldout_base.json

# 10. 既有 12 个 checkpoint 补测 + 四个实验臂（R0 基线 / G1 约束门 / T1 T2 KL-to-teacher）
bash run_existing_evals.sh 2 A && bash run_existing_evals.sh 2 B && bash run_existing_evals.sh 2 C
bash run_v2_arms.sh 2 R0   # T1/T2 需把 Qwen3-8B 以只读挂到 /models_t（脚本内已写）
python c4_v2_selftest.py && python analyze_v2.py --out logs/v2/analysis.json --md logs/v2/analysis.md
```

基座模型路径按实际环境替换（本仓库实测用本地挂载的 Qwen3-4B-Instruct-2507，HF_HUB_OFFLINE=1）。

---

## 坑记录精华（后人勿踩，完整 16 条见 C4_README.md §五）

1. **docker 必须 `seccomp=unconfined`**：默认 seccomp 拦截 `unshare -rn`，禁网静默降级。
2. **`--rm` + 后台/管道 = 容器静默死亡**：docker client 被杀触发容器 stop+rm，无 traceback、
   表象酷似崩溃。长任务用 `docker run -d --name xxx`，产物走 `-v` 挂载。
3. **变异体验证必须在 rlimit 子进程里跑**：collatz bigint 爆炸，进程内 SIGALRM 拦不住 C 级乘法，
   RLIMIT_CPU（内核级 SIGXCPU）+ RLIMIT_AS 才是超时保证。
4. **结构化结果通道必须恒短**：判分输出改聚合计数（非 0/1 数组），否则千级 case 输出超截断长度
   → JSON 解析失败 → 参考解误判 0 分。
5. **按 id join 的文件落盘后必须断言 id 唯一**：HumanEval 不同题共用函数名致 task_id 撞车、
   判分静默用错参考解；对账数字（总数 = 各分支之和）是最便宜的完整性检查。
6. **上下文预算守卫（坑 14）**：多轮 held-out 里 prompt + 本轮生成上限超过 max_model_len 时，
   vLLM 直接抛 `VLLMValidationError` 让整批评测崩（首次 R0/G1 评测第 14 min 死亡）——
   在 turn≥1 统一把超预算序列按 `ctx_exhausted` 收尾，所有 checkpoint 同口径，不删题。
7. **引擎进程里 `del llm` 会挂死；带引擎线程的进程判分并行必须 spawn + `__main__` 守卫（坑 13）**：
   fork 式 Pool 与 vLLM 引擎线程是同一族死锁；spawn 子进程会重新 import 入口脚本，没有守卫就
   整个脚本被重跑（表象：worker 每 2 s 重新生成、永远不结束）。
8. **跨模板蒸馏前先做教师 logprob 诊断**：Qwen3-8B 的 chat 模板让它在每轮开头期待 `<think>`，
   首 token 的 x = T − lp 在 925/925 轮上 ≈ −40——不剔除协议位，稠密信号会被格式位劫持。
9. **vLLM 引擎在解释器退出阶段可能 SIGABRT（坑 15）**：子进程输出已完整落盘却 rc=−6，
   `check=True` 把跑了 3 小时的臂在 iter2 打断。子进程写完 `os._exit(0)`，父进程按输出完整性
   判成功；`c4_train_v2.py --start-iter K --base <policy_merged>` 续跑与不间断流程逐字等价。
10. **共用卡上的引擎启动前先查空闲显存（坑 16）**：vLLM 按 `gpu_memory_utilization` 检查启动瞬间的
   空闲显存，父进程残留 + 上一轮引擎释放延迟让 T2 iter3 差 0.76 GB 直接 `EngineCore failed to start`。
   教师阶段现在先等显存回落、再自动降档（下限 0.6）并重试；共用卡上"够用"是运气不是设计。

---

## 与文献的关系

本仓库是这条线在**低算力（单卡 V100）下的独立实践**：RLTF（arXiv 2307.04349，测试反馈在线 RL 开山）
→ CodeRL → μCode（arXiv 2502.20380，一步可恢复 MDP，ICML 2025）→ MURPHY（arXiv 2511.07833，多轮 GRPO）
→ 小模型 RLVR（arXiv 2605.30478）；去 Docker 化沙盒对标 SWE-MiniSandbox（arXiv 2602.11210，ICML 2026）。
不刷单点 SOTA（算力不允许），而是把"轻量可验证环境 + 防作弊 + 跨环境迁移"做通并拿到诚实对照数字。

v2 轮（2026-12）对照的 2025–2026 坐标（全部经 arXiv API 核验，见 `paper/citations_verified.md`）：
GRPO 系（arXiv 2402.03300）→ DAPO（2503.14476）→ Dr.\ GRPO（2503.20783，长度/标准差偏差）→
GSPO（2507.18071）→ CISPO（2506.13585，MiniMax-M1）；**turn 级信用分配**：GiGPO（2505.10978，锚点分组）、
ARPO（2507.19849，分支熵门控）、iStar（2509.19199，隐式步奖励）、IGPO（2510.14967）、StepSearch（2505.15107）——
本仓库的 GiGPO 式复现给出的是**反例/边界证据**（Stage 0 反事实"新增信号=0 是数学必然"、replay 配对 R1−R0=0）；
**KL-to-teacher**：On-Policy Distillation（Thinking Machines 2025 博客）与 GKD（arXiv 2306.13649）——
本仓库补的是**跨模板蒸馏的 logprob 诊断**（教师 chat 模板的首 token 伪影）与 β* 定标；
**约束进优势构造**：C-GRPO（2602.05863）的标量 Lagrangian 负结果 → 本仓库的样本级门控；
**held-out 与污染**：EvalPlus（2305.01210）、TACO（2312.14852）、APPS（2105.09938）、
LiveCodeBench（2403.07974）、"One Model, Two Verdicts"（2612.19439）——本仓库给的是
**memorized/frontier/unsolved 三层筛查 + 配对 bootstrap CI** 的小算力实现；框架层对照 verl（2409.19256）、
AReaL（2505.24298）、SkyRL（2511.16108）。

## License

[MIT](LICENSE) © 2026 Chen Liang (陈亮)
