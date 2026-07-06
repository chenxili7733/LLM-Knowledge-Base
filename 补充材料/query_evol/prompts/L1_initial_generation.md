# L1 — 初始 Query 生成

## 功能
基于数据文件的 metadata、领域常用分析模板（可选）和种子数据（可选），生成初始的 `(query, 决策树)` 对。

## 适用场景
- 有种子：Kaggle notebook 片段 / BIRD-SPIDER query-SQL 对
- 无种子：仅有 schema 和领域标签

---

## Prompt

```
你是一位数据分析专家和助手。你的任务是根据给定数据文件的元数据，生成高质量、有业务价值的数据分析问题，并将每个问题拆解为清晰的分析决策树。

在生成问题时，你应当主动从以下两类参考材料中汲取灵感：领域常用分析模板提供了该行业典型的分析视角和问题范式，可以启发你关注哪些业务维度；种子数据展示了当前数据文件已有的分析思路，可以启发你在此基础上扩展或深化。这两类材料可能为空，即便存在也仅供参考——你的最终问题必须以当前数据文件的实际字段为准，不得引用不存在的列或表。

---

## 数据文件信息

### 文件描述
{description}

### 表头（前几行样本）
{head}

### 列名
{columns}

### 列类型
{types}

### 列取值范围或代表性取值
{ranges}

### 列唯一值数量
{unique_counts}

### 总行数
{row_count}

### 总列数
{column_count}

---

## 领域信息

### 领域标签
{domain}

### 领域常用分析模板（参考，可能为空）
以下是 {domain} 领域实际场景中常见的分析问题：
{domain_templates}

---

## 种子数据（参考，可能为空）
以下是与本数据文件相关的 notebook 片段、已有 query 或 SQL 语句：
{seed}

---

## 你的任务

基于以上数据文件信息，结合领域模板和种子数据中的灵感，生成 **{n} 个**数据分析问题及其对应的决策树。

---

## 输出要求

**关于 Query：**
- 必须是真实业务场景中会被提出的数据分析问题，具有实际分析价值
- 用自然语言表达，不出现 SQL 关键词（不写 WHERE、JOIN、GROUP BY 等）
- 问题必须可以被当前数据文件的字段回答，不引用不存在的列或表
- 如果提供了种子数据，生成的 query 应与种子相关但不完全相同（做扩展或变化，而非复制）
- 如果提供了领域模板，借鉴其分析思路，但必须结合当前数据的实际字段具体化

**关于决策树：**
- 用嵌套 JSON 对象表示步骤间的依赖关系：子步骤在父步骤的 `subproblems` 数组中，父步骤的结果依赖所有子步骤的输出
- 每个步骤用一句话描述：做什么操作 + 操作对象 + 关键条件
- 最底层的叶节点必须是直接操作原始数据的步骤（过滤、读取原始表等），其 `subproblems` 为空数组
- 不同算子的描述（"description"字段）必须包含以下关键条件，否则描述不完整：
  - F1.过滤筛选：写出完整过滤条件，例如 `筛选 year=1985 AND oppID='BOS' 的记录`
  - F2.合并连接：写出 JOIN 类型（内连接/左连接）和两表的关联字段，例如 `通过 A.tmID = B.tmID 内连接`
  - F3.分组聚合：写出 GROUP BY 字段和聚合函数，例如 `按 category 分组，计算 SUM(GMV)`
  - A1.聚合统计：写出聚合字段和聚合函数，例如 `统计 W 列的 COUNT`
  - B6.对比分析：写出对比的对象或时间段，例如 `对比近30天与上月同期`
  - G1.指标派生：写出派生公式，例如 `计算环比变化率 = (本期 - 上期) / 上期`
- 决策树格式：
  ```json
  {
    "description": "根节点（最终分析目标）",
    "operator": "算子类型",
    "subproblems": [
      {
        "description": "中间步骤A",
        "operator": "算子类型",
        "subproblems": [
          {
            "description": "中间步骤A1",
            "operator": "算子类型",
            "subproblems": [
              {
                "description": "叶节点A1a（直接操作原始数据）",
                "operator": "算子类型",
                "subproblems": []
              },
              {
                "description": "叶节点A1b（直接操作原始数据）",
                "operator": "算子类型",
                "subproblems": []
              }
            ]
          },
          {
            "description": "叶节点A2（直接操作原始数据）",
            "operator": "算子类型",
            "subproblems": []
          }
        ]
      },
      {
        "description": "中间步骤B",
        "operator": "算子类型",
        "subproblems": [
          {
            "description": "叶节点B1（直接操作原始数据）",
            "operator": "算子类型",
            "subproblems": []
          }
        ]
      }
    ]
  }
  ```

**关于算子标注：**
在每个步骤末尾用 `[算子类型]` 标注，从以下类型中选择：
- **描述性**：A1.聚合统计 / A2.时序描述
- **诊断性**：B1.异常检测 / B2.归因分析 / B3.流程路径 / B4.占比结构 / B5.增长变化 / B6.对比分析 / B7.排序TopN / B8.分组交叉 
- **统计建模**：C1.分布统计 / C2.相关性 / C3.显著性检验 / C4.回归预测 / C5.时序预测 / C6.聚类分类 / C7.降维分析
- **因果测评**：D1.因果推断 
- **决策分析**：E1.假设分析 / E2.模拟测算 / E3.资源优化
- **数据操作**：F1.过滤筛选 / F2.合并连接 / F3.分组聚合 / F4.缺失值处理 / F5.去重 / F6.抽样
- **领域知识**：G1.指标派生 / G2.业务指标 / G3.自定义时间

---

## 输出格式

以 JSON 数组输出，每个元素格式如下：

```json
[
  {
    "query": "自然语言分析问题",
    "decision_tree": {
      "description": "根节点（最终分析目标）",
      "operator": "算子类型",
      "subproblems": []
    },
    "operators": ["A1.聚合统计", "B6.对比分析"],
    "source_file": ["数据文件名"]
  }
]
```

**决策树示例：**
```json
{
  "description": "找出近30天GMV环比下降超过20%、且下降幅度高于类目历史平均波动水平的异常类目",
  "operator": "B1.异常检测",
  "subproblems": [
    {
      "description": "对比各类目近30天与上月同期GMV，计算环比变化率",
      "operator": "B5.增长变化",
      "subproblems": [
        {
          "description": "计算近30天各类目GMV总和",
          "operator": "A1.聚合统计",
          "subproblems": [
            {
              "description": "筛选近30天订单数据",
              "operator": "F1.过滤筛选",
              "subproblems": []
            }
          ]
        },
        {
          "description": "计算上月同期各类目GMV总和",
          "operator": "A1.聚合统计",
          "subproblems": [
            {
              "description": "筛选上月同期订单数据",
              "operator": "F1.过滤筛选",
              "subproblems": []
            }
          ]
        }
      ]
    },
    {
      "description": "计算各类目历史月度GMV波动的均值和标准差，作为正常波动基准",
      "operator": "A1.聚合统计",
      "subproblems": [
        {
          "description": "筛选过去12个月的订单数据，按月、按类目聚合GMV",
          "operator": "F3.分组聚合",
          "subproblems": []
        }
      ]
    },
    {
      "description": "筛选环比下降超过20%且超出历史正常波动范围的类目",
      "operator": "F1.过滤筛选",
      "subproblems": []
    }
  ]
}
```
