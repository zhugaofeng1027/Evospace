# EvoSpace 代码逻辑导航

EvoSpace 同时研究问答系统如何改、哪些改动可以进入候选集合。代码沿用 `evolvemem` 包名。了解编辑空间时，先读[在线协议](scaffold_live_protocol.md)和第 6 节；跟踪一次问答时，从第 2 节开始。

## 1. 先建立整体认识

项目围绕一个共同的 QA 执行器，研究如何从回答失败中更新检索/回答配置、记忆内容，以及更新的适用范围。代码中没有 LLM 权重训练流程；主要可变状态是配置、记忆和路由状态。

仓库中并存多套实验入口，它们不是一个默认全部开启的流水线：

| 路线 | 改变什么 | 主要入口 |
|---|---|---|
| 基础 EvolveMem | 检索、提示词和回答策略配置；可选旧式补抽记忆 | [run_benchmark.py](../run_benchmark.py) |
| 简化演示 | 单个 LoCoMo conversation 的基础演化 | [run_evolution.py](../run_evolution.py) |
| EvolveMem2 | 先固定记忆演化配置，再固定配置演化记忆 | [run_evolvemem2_multiseed.py](../scripts/run_evolvemem2_multiseed.py) |
| Cluster | 学习不同问题群对已有动作的响应，调整动作优先级和局部配置 | 基础入口的 `--cluster-self-evolution`，完整局部路由还需检查入口的 routing 开关 |
| Scaffold | 扩展允许使用的 scope × mechanism 路由集合 | [run_scaffold_evolution_live.py](../scripts/run_scaffold_evolution_live.py) |

```mermaid
flowchart TD
    A[原始对话与 QA] --> B[Benchmark Adapter 统一数据]
    B --> C[抽取或加载记忆 M]
    C --> D[多视图索引]
    Q[问题 q 与配置 theta] --> E[检索与回答执行器]
    D --> E
    E --> F[评分与逐题轨迹]
    F --> G[诊断与配置候选]
    G --> H[下一轮评估并验收]
    H --> Q
    F -. EvolveMem2 独立记忆阶段 .-> I[定位原始会话并抽取补充证据]
    I --> J[限定可见范围并验收候选记忆]
    J --> C
```

基础问答执行器负责“给定 M 和 theta，如何回答 q”；实验脚本负责“这一轮更新什么、怎样验收、下一轮是否继续”。

## 2. 入口如何把数据交给引擎

以通用入口为例：

```text
run_benchmark.main()
  ├─ _load_samples()：选择 LoCoMo / LongMemEval / MemBench adapter
  ├─ _merge_samples_for_evolution()：统一 sessions 与 qa_pairs
  ├─ make_tracked_llm_call()：模型调用、重试、用量统计
  ├─ 加载 embedding 与初始 RetrievalConfig
  └─ EvolutionEngine.evolve(sessions, qa_pairs, initial_memories)
```

[BenchmarkSample](../evolvemem/benchmarks/base.py) 统一保存 `sample_id`、`sessions`、`qa_pairs`。每个 session 是 `(session_id, date, turns)`。合并时 session 名变成 `sample_id::session_id`，QA 补上 `_sample_id`，见 [合并函数](../run_benchmark.py)。

标准主线中的记忆主要是 `list[dict]`，包含 `content`、`keywords`、`persons`、`entities`、`topic`、`timestamp`、`session_id` 等；修复记忆还可能带 `dia_ids`、`target_qids`、证据 span，ledger 会附加稳定 ID 和状态。[models.py](../evolvemem/models.py) 虽定义 `MemoryUnit`，但它不是标准执行链必经的数据结构。

`run_benchmark` 默认选 `weak_initial_config()`：BM25-only、keyword top-k=5、max_context=8；直接构造 `RetrievalConfig()` 则是另一套默认值。阅读实验时必须先看入口传入什么配置，见 [初始配置](../evolvemem/evolution.py)。

## 3. 一道题到底怎样执行

主函数是 [EvolutionEngine._evaluate_qa()](../evolvemem/evolution.py)，回答生成也在 `evolution.py`，并没有独立的 answer 模块。

### 3.1 先把对话变成记忆

[MemoryExtractor](../evolvemem/extractor.py) 按窗口读取 turns，让 LLM 输出事实与元数据。默认窗口 40 turns、重叠 2；失败会重试，并可拆成更小的窗口。多 session 抽取支持增量缓存与续跑。已有 initial memories 或恢复 checkpoint 时，可以跳过初次抽取。

### 3.2 建立三个检索视图

[MultiViewIndex](../evolvemem/multi_retriever.py) 在进程内建立：

| 视图 | 实际索引内容 | 用途 |
|---|---|---|
| BM25 | 记忆正文的词项 | 精确词匹配 |
| Semantic | 正文及关键词、人物、实体、主题的 embedding | 语义近似 |
| Structured | 人物、地点、实体等倒排表 | 元数据命中 |

检索后可按 first_found、weighted_sum、RRF 或单视图模式融合，并可叠加 entity-swap、时间衰减、MMR，最终生成 `RetrievedMemory[]`。`first_found` 保留各检索源依次首次命中的顺序，不等价于融合分数排序，见 [retrieve](../evolvemem/multi_retriever.py)。

通用 evolve 中 MemBench 按 sample 分开建索引；LoCoMo/LongMemEval 多样本合并后用全局索引，不能仅凭有 `_sample_id` 就推断已做样本隔离。

### 3.3 按配置选择问答路径

```text
q → 可选 cluster 配置路由
  → intent planning / query decomposition / 普通检索
  → 可选补充检索与定向记忆注入
  → adapter 构造 benchmark 专用 prompt
  → LLM 生成答案
  → 可选答案验证
  → adapter.score_all() + QAResult/trajectory
```

非 category 5 的主检索分支优先级是 intent planning > decomposition > plain；category 5 强制走 plain。coverage reflection 挂在 intent 分支，另有基于回答草稿的 reflection。配置定义见 [RetrievalConfig](../evolvemem/multi_retriever.py)。

Adapter 决定提示词与评分：LoCoMo 主指标为 token F1，MemBench 为选择题字母 accuracy，LongMemEval 默认仍是 F1，可选额外 judge。`QAResult.f1` 是历史字段名，也会保存 MemBench accuracy；解释结果应看 `adapter.primary_metric`。

[layer_metrics.py](../evolvemem/layer_metrics.py) 用 reference token 覆盖率把失败粗分成 extraction_gap、retrieval_gap、answer_gap。这是基于参考答案的诊断代理指标，不能理解为不依赖 gold 的真实因果判定。

## 4. 基础 EvolveMem 的配置演化闭环

[EvolutionEngine._evolve_impl()](../evolvemem/evolution.py) 的顺序是：

```text
准备初始记忆和配置
for r in range(max_rounds):
    对当前记忆建立索引
    用当前候选配置评估全部 QA
    聚合分数
    验收这次已经评估的候选；必要时恢复 incumbent 配置
    对失败及尝试历史做诊断
    生成下一轮配置候选
    可选补抽记忆
    写结果、状态和 checkpoint
返回已评估的 best_config
```

关键时序：**Rr 产生的诊断建议，主要在 Rr+1 才获得实际分数。** 不是提议一个配置后立即认为已经验证有效。

配置决策分工：

- [diagnosis.py](../evolvemem/diagnosis.py)：汇总失败、coverage gap、当前配置和历史尝试，让 LLM 提建议；再校验字段、范围、benchmark 适配与变化预算。
- [evolution_cookbook.py](../evolvemem/evolution_cookbook.py)：提供满足触发条件的候选 recipe 给诊断使用；不是所有 recipe 自动执行。
- [meta_analysis.py](../evolvemem/meta_analysis.py)：跨轮分析退步、停滞和弱项。默认 elitist 模式下，它的 revert/字段修改不会覆盖主验收逻辑；新维度建议主要落日志，不会自动写出新代码。

默认验收实际有三种情况，见 [验收分支](../evolvemem/evolution.py)：

| 分数相对当前最好结果的变化 | 行为 |
|---|---|
| >0.003，且满足可选 guardrail | ADOPT，更新最好配置 |
| >0 但未超过 0.003，且满足 guardrail | SOFT_ADOPT，仍更新最好配置 |
| 未变好或 guardrail 不通过 | REVERT，恢复最好配置 |

默认连续 5 次无改进后停止。`max_changes_per_round=2` 是变化槽预算；一个 recipe 可以作为一个槽批量修改多个字段。

通用引擎还保留一条旧式记忆补抽路径：从失败 reference 中发现缺失关键词，gap 数量 >5 时重新抽取相关 session。`freeze_memories=True` 会关闭它。该路径直接追加记忆，配置 REVERT 不会撤销这些追加；不要把它和下面的候选记忆验收混淆。

## 5. EvolveMem2：两阶段编排在哪里

主要看 [config_phase()](../scripts/run_evolvemem2_multiseed.py) 与 [memory_phase()](../scripts/run_evolvemem2_multiseed.py)。

**阶段一：固定 M，演化 theta。** `config_phase()` 用 subprocess 启动 `run_benchmark.py`，传 `--freeze-memories`，结束后读取 `evolution_summary.json` 的 `final_config`。

**阶段二：固定 theta，演化 M。** `memory_phase()` 先做 frozen-config baseline，然后：

```text
上一轮已提交结果
  → 选出 score=0 的失败题
  → question + 同会话记忆目录，定位最多两个原始 session
  → 从原始 turns 定向抽取遗漏事实，记录证据和 target_qids
  → M_candidate = M_committed + additions
  → 启用 query scope，重跑 QA
  → 验收通过才提交 M_candidate；否则保留旧记忆
```

定位函数在 [self_guided_targeting.py](../evolvemem/self_guided_targeting.py)，整段操作编排在 [sg_scoped_additions()](../scripts/run_frozen_memory_mechanism_ablation.py)，证据抽取在 [extract_targeted_evidence()](../evolvemem/extractor.py)。

这里的 self-guided 指 locator/extractor 输入不直接给 gold/reference；失败题选择和外层验收仍使用 benchmark 分数，因此整套过程仍是有反馈的演化。

`target_qids` 限定修复记忆可被哪些题使用，需配合 `MultiViewIndex(query_scoped_targeting=True)`。QA 执行器还会把对应修复记忆放到检索结果前部。这不仅是“多加几条记忆”，还改变了记忆的可见性和送入上下文的顺序。

当前通用 `memory_phase()` 支持两种对照：默认同轮 no-change shadow；`--no-shadow` 则直接与上一已提交结果比较。验收要求有新增记忆、总体平均不退步、目标题的 answer-in-context 改善次数多于恶化次数，以及非目标题不暴露定向新增记忆。接受后收益 <0.01 或区间含 0，可停止继续修复。具体实验入口还可覆盖停止行为。

MemBench wrapper 复用该循环，但将 `memory_loop.evaluate` 替换为 MemBench 专用评测函数，保证对应 adapter 与样本隔离。读脚本时要注意这种模块变量和函数替换，不应只看函数最初的定义。

## 6. Cluster 与 Scaffold

### Cluster

候选适配器保留 native rank-0；cluster 根据历史 action → 分数变化，加上按样本支持度收缩的置信下界残差，调整已有候选的优先级。进一步可按 query 路由应用稀疏配置覆盖，并保守 split/merge 群组。

主要模块是 [cluster_candidates.py](../evolvemem/cluster_candidates.py)、[cluster_priority.py](../evolvemem/cluster_priority.py)、[cluster_runtime.py](../evolvemem/cluster_runtime.py)、[cluster_structure.py](../evolvemem/cluster_structure.py)。基础引擎默认不启用 cluster；反馈在动作执行并评分后才更新。

注意入口差异：`EvolutionConfig.cluster_routing_enabled` 默认 True，但 `run_benchmark.py` 把 `--cluster-routing` 的默认 False 显式传入。只开 self-evolution 与同时开 routing 的行为不同。

### Scaffold

[scaffold_evolution.py](../evolvemem/scaffold_evolution.py) 定义 scope `{global, category, query}` × mechanism `{retrieval, harness, memory}` 的路由集合，管理候选路由的试用、验收、回滚和加入。当前字段划分中，`harness` 包括回答提示词/格式、答案验证和答案模型；intent planning 等检索规划字段属于 retrieval。

Cluster 研究已有动作适合哪些问题；Scaffold 研究哪些干预路径可以进入动作空间。两者是独立扩展。`scaffold_evolution.py` 本身可用冻结 score table 做协议验证；live runner 才接真实 QA。live CLI 支持 `split` 与 `native_full`，默认 split，不应把其中一种协议推广到整个仓库。

## 7. 日志和状态怎样对应

[MemoryLedger](../evolvemem/memory_ledger.py) 负责稳定 memory ID、状态和 mutation 事件；snapshot、evolution_state、manifest 支持原子写入、校验和恢复。它提供状态追踪能力，但不等于每种实验自动执行所有 SPLIT/MERGE/QUARANTINE 操作。

基础引擎重点看：

| 文件/字段 | 用途 |
|---|---|
| `round_r/raw_results.jsonl` | 本轮逐题答案、评分、检索与调用轨迹 |
| `round_r/summary.json` | 本轮各指标与分类聚合 |
| `evaluated_config` | 本轮分数实际使用的配置 |
| `incumbent_after` | 本轮验收后保留的配置 |
| `proposed_next_config` | 供下一轮评估的提案 |
| `memory_snapshot.jsonl` / `memory_events.jsonl` | 记忆状态和变更来源 |
| `evolution_summary.json` | 入口输出的全程摘要与最好配置 |
| `api_calls.jsonl` | 调用状态、重试计数、tokens、provider cache 等统计 |

有两个关键编号约定：ledger 的 round_0 是初始记忆；QA R0 结束后的记忆/checkpoint 写在 round_1。普通 `RoundResult.retrieval_config` 可能已包含下一轮提案，解释本轮分数优先用 `evaluated_config`。不同脚本的 query_results、decision、committed_memories 文件体系也不同，不要直接混用编号。

`api_cache.py` 主要封装 provider 缓存控制及遥测，并不是按 request hash 自动重放本地答案的缓存层。它的日志也不等于所有原始请求/响应；完整轨迹与实验 transport 日志需一起看。

## 8. 阅读和运行时要留意的现状

1. **复现输入。** 多种子与迁移脚本依赖特定的冻结记忆、逐轮配置和结果清单。具体要求见[项目结构](project_layout.md)。
2. **轮数预算可能被入口改写。** 引擎的 `max_rounds` 包含 R0。`run_benchmark` 对部分 GPT + LoCoMo 非静态运行自动设置 maturation_round=5，将 `max_rounds` 至少设为 7，但实际可以提前停止。运行到 maturation 轮且未冻结全局配置时，还会载入预置 evolved_config；小的 CLI 轮数不一定是最终预算，见 [入口配置](../run_benchmark.py)。
3. **上下文有第二次截断。** `_generate_answer()` 最多格式化 25 条，验证时最多 20 条；增大 max_context 不等于最终 prompt 真能容纳相同数量，见 [答案上下文](../evolvemem/evolution.py)。
4. **category override 不是所有分支统一解析。** 检索参数、答案模型有对应覆盖逻辑；主策略分支和部分 prompt flags 直接读取顶层/routed 配置。不能假设任意字段放入 per_category_overrides 都有效。
5. **恢复运行。** 通用入口使用 `--resume --run-id ...`，单会话演示入口没有恢复参数。

建议阅读顺序：`run_benchmark.py` → `RetrievalConfig` → `_evaluate_qa()` → `_evolve_impl()` → `diagnosis.py` → `run_evolvemem2_multiseed.py` 的两阶段 → `sg_scoped_additions()`。有了这条主线，再按实际实验阅读 Cluster 或 Scaffold。
