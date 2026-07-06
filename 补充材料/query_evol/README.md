# Query 进化 Pipeline

## 项目结构

```
query_synthesis/
├── README.md
├── prompts/                  # 各阶段 LLM prompt 文件
│   ├── L3_evolution.md
│   └── L4_validation.md
├── scripts/
│   ├── initialize_tasks/     # 从原始数据集提取 metadata 和决策树，生成初始样本
│   └── run_tasks/            # 对初始样本执行 L3→L4 演化循环
└── sampling/                 # 数据抽样工具
```

## 使用流程

### 步骤一：初始化任务

使用 `scripts/initialize_tasks` 从原始 JSONL 数据集批量生成每个任务的 metadata 和决策树：

```bash
python scripts/initialize_tasks/pipeline.py \
    --input  /path/to/dataset.jsonl \
    --output /path/to/data/tasks \
    --workers 8
```

执行完成后，`data/tasks/` 下每个子目录包含 `metadata.json` 和 `sample.json`，可作为演化阶段的输入。

详见 [scripts/initialize_tasks/README.md](scripts/initialize_tasks/README.md)。

### 步骤二：运行演化

使用 `scripts/run_tasks` 对初始样本执行 L3→L4 演化循环，将 query 和决策树演化为更复杂的版本：

```bash
# 标准批量运行
python scripts/run_tasks/run_batch.py \
    -t /path/to/data/tasks \
    -o /path/to/results \
    -r 3 -c 4

# 带算子频率控制的批量运行
python scripts/run_tasks/run_batch_with_limit.py \
    -t /path/to/data/tasks \
    -o /path/to/results \
    -r 2 -c 10
```

详见 [scripts/run_tasks/README.md](scripts/run_tasks/README.md)。

---

## Query 进化流程图

```
初始样本
(query, 决策树, operators, metadata)
          │
          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  L3 → L4 演化循环（重复 N 轮，默认 N=3）                                  │
│                                                                         │
│   ┌─────────────────────────────────────────────────────────────────┐   │
│   │  L3：Query 演化                                                  │   │
│   │  输入：query / 决策树 / operators / metadata / domain             │   │
│   │        failure_reason（上轮 L4 失败时传入）/                       │   │
|   |        banned_operators（控制算子频率时输入）                       │   │
│   │  输出：selected_operation / reasoning /                          │   │
│   │        query / decision_tree / operators                        │   │
│   └──────────────────────────────┬──────────────────────────────────┘   │
│                                  │                                      │
│                                  ▼                                      │
│   ┌─────────────────────────────────────────────────────────────────┐   │
│   │  L4：验证 + 修复                                                  │   │
│   │  检查1：语义正确性（query 是否自然、有业务价值）                       │   │
│   │  检查2：表述明确性（时间范围、阈值等是否有量化定义）                     │   │
│   │  检查3：字段可执行性（字段/表名是否存在、类型是否匹配）                  │   │
│   │  → 有失败项时尝试直接修复，输出修复后的样本                            │   │
│   └──────────┬──────────────────────────────────┬───────────────────┘   │
│              │ overall_passed=true              │ overall_passed=false  │
│              │                                  │                       │
│              │                          failure_reason → 下一次 L3 重试   │
│              ▼                      （当前轮次最多重试 L4_RETRY 次，可设为0，|
|                                        检查失败后不重试）                   │
│   更新当前样本，进入下一轮（或达到 N 轮后终止）                            │
└─────────────────────────────────────────────────────────────────────────┘
          │
          ▼
最终样本（取最后一次 overall_passed=true 的结果）
```

### 进化轮数说明

在L3执行复杂度进化时，llm可能会在一步演化插入多个算子，因此复杂度有可能大幅上升。当进化轮数设置较大时（例如N=4，对某些样本N=3），最终进化结果可能会过于复杂。因此推荐进化轮数设置为2或3.

### 进化成功比例

当前query进化会有一定概率进化失败。在之前的实验中，当进化轮数N=2时，约30%的样本演化轮数为0（即进化失败），20%样本演化轮数为1（只进化1轮），50%样本演化轮数为2（成功进化两轮）。

---

## 各 Prompt 说明

### L3 — Query 演化
位置：`prompts/L3_evolution.md`

| | 内容 |
|---|---|
| **输入占位符** | `{query}` / `{decision_tree}` / `{operators}` / `{metadata}` / `{domain}` / `{failure_reason}` / `{banned_operators}` |
| **输出字段** | `selected_operation` / `reasoning` / `query` / `decision_tree` / `operators` |

**三种演化操作：**

- **嵌套（Nesting）**：将决策树中某个节点替换为 `f(节点)`，在该节点外包裹新分析步骤，决策树深度 +1。可发生在叶节点、中间节点或根节点。
- **增加并列条件（Widening）**：在同一层增加独立的并列分支，扩展分析覆盖的维度或对象（时间并列、指标并列、维度交叉、集合运算等），决策树宽度 +1。
- **原位增强（Inplace Enhancement）**：在现有步骤上附加额外变换（排名、占比、移动平均、分箱等），不引入新子步骤，决策树结构不变但某步骤变复杂。

输出前需按四项标准自检：query 与决策树对齐、业务术语有量化定义、字段存在于 metadata、语言自然流畅。

---

### L4 — 验证 + 修复
位置：`prompts/L4_validation.md`

| | 内容 |
|---|---|
| **输入占位符** | `{query}` / `{decision_tree}` / `{operators}` / `{metadata}` |
| **输出字段** | `check1_passed` / `check2_passed` / `check3_passed` / `overall_passed` / `failure_reason` / `query` / `decision_tree` / `operators` |

**三项检查：**

- **检查1 语义正确性**：query 语言是否自然流畅，问题是否有实际业务价值（排除句子结构混乱、无意义的查询等）。
- **检查2 表述明确性**：业务术语、时间范围、阈值等是否有明确量化定义（排除"近期"、"显著"、"高峰时段"等模糊描述）。
- **检查3 字段可执行性**：决策树中字段名/表名是否存在于 metadata，操作与字段类型是否匹配，数据是否能支撑该分析（排除字段不存在、类型不匹配、数据范围无法覆盖等问题）。

有失败项时按修复原则就地修改 query 或决策树后输出。最终修复失败时将 `failure_reason` 返回给 L3 重试。

---

### 其他 Prompt（仅供参考，当前未被脚本使用）

- **L1**：在仅有数据文件但没有query的情况下，根据数据文件 metadata、领域模板（可选）和种子数据（可选）生成初始 query，不含决策树；决策树由 `initialize_tasks/sample_generator.py` 单独调用另一个 prompt 生成。
- **L2a**：对单条样本做语义等价改写、时间窗口替换、指标替换等多维度增强，生成 N 条变体。
- **L2b**：离线统计当前数据集的算子分布，对欠采样算子补充新样本以平衡训练集。
- **L5-A**：给定领域标签，生成该领域的常用分析问题模板，供 L1 参考。
- **L5-B**：将已演化样本的 query 措辞替换为领域专业表达，或基于领域模板重新生成样本。
