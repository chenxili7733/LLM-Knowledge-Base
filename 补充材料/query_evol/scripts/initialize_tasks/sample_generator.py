import json
import re
import subprocess
import sys

MODEL = "glm-5"
RETRIES = 2


def _call_json(prompt: str) -> dict | list:
    """通过 mc --code --model MODEL 调用 LLM，返回解析后的 JSON。失败时最多重试 retries 次。"""
    for attempt in range(RETRIES + 1):
        raw = ""
        try:
            result = subprocess.run(
                ["mc", "--code", "--model", MODEL],
                input=prompt.encode("utf-8"),
                capture_output=True,
            )
            if result.returncode != 0:
                raise RuntimeError(f"mc 命令失败: {result.stderr.decode('utf-8', errors='ignore')}")

            raw = result.stdout.decode("utf-8", errors="ignore").strip()
            if not raw:
                raise ValueError("LLM 返回空内容")

            # 取最后一个 ```json ... ``` 块（兼容 CoT + JSON 混合输出）
            blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", raw, re.DOTALL)
            if blocks:
                cleaned = blocks[-1].strip()
            else:
                matches = list(re.finditer(r"\{.*\}", raw, re.DOTALL))
                if not matches:
                    raise ValueError("输出中未找到 JSON")
                cleaned = matches[-1].group(0)

            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                pass

            try:
                from json_repair import repair_json
                return repair_json(cleaned, return_objects=True)
            except Exception:
                pass

            raise ValueError(f"JSON 解析失败: {cleaned[:200]}")

        except Exception as e:
            if attempt < RETRIES:
                print(f"!! 第 {attempt + 1} 次失败，重试中：{e}")
            else:
                print(f"!! 重试耗尽，返回空：{e}")
                print(f"LLM返回内容: {repr(raw)}", file=sys.stderr)

    return {}


# ── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
你是一位数据分析专家。给定一个数据分析问题（query）和对应数据文件的 metadata，完成两项任务：
1. 为数据文件生成一段简洁的自然语言描述
2. 将分析问题拆解为清晰的决策树，并标注每个步骤的算子类型

## 任务一：文件描述

根据文件名、列名、列类型、样本数据等 metadata，用 1-3 句话描述该数据文件：
- 说明数据的主题领域和核心内容
- 说明主要包含哪些维度或指标
- 不要复述列名列表，用自然语言概括

## 任务二：决策树格式

决策树用嵌套 JSON 对象表示步骤间的依赖关系：
- 子步骤放在父步骤的 `subproblems` 数组中
- 父步骤的结果依赖所有子步骤的输出
- 每个步骤用一句话描述：做什么操作 + 操作对象 + 关键条件
- 最底层的叶节点必须是直接操作原始数据的步骤（过滤、读取原始表等），其 `subproblems` 为空数组
- 不同算子的描述（"description"字段）必须包含以下关键条件，否则描述不完整：
  - F1.过滤筛选：写出完整过滤条件，例如 `筛选 year=1985 AND oppID='BOS' 的记录`
  - F2.合并连接：写出 JOIN 类型（内连接/左连接）和两表的关联字段，例如 `通过 A.tmID = B.tmID 内连接`
  - F3.分组聚合：写出 GROUP BY 字段和聚合函数，例如 `按 category 分组，计算 SUM(GMV)`
  - A1.聚合统计：写出聚合字段和聚合函数，例如 `统计 W 列的 COUNT`
  - B6.对比分析：写出对比的对象或时间段，例如 `对比近30天与上月同期`
  - G1.指标派生：写出派生公式，例如 `计算环比变化率 = (本期 - 上期) / 上期`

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
          "description": "叶节点A1（直接操作原始数据）",
          "operator": "算子类型",
          "subproblems": []
        }
      ]
    },
    {
      "description": "叶节点B（直接操作原始数据）",
      "operator": "算子类型",
      "subproblems": []
    }
  ]
}
```

## 算子类型

每个节点的 `operator` 字段从以下类型中选择一个：

- **描述性**：A1.聚合统计 / A2.时序描述
- **诊断性**：B1.异常检测 / B2.归因分析 / B3.流程路径 / B4.占比结构 / B5.增长变化 / B6.对比分析 / B7.排序TopN / B8.分组交叉
- **统计建模**：C1.分布统计 / C2.相关性 / C3.显著性检验 / C4.回归预测 / C5.时序预测 / C6.聚类分类 / C7.降维分析
- **因果测评**：D1.因果推断
- **决策分析**：E1.假设分析 / E2.模拟测算 / E3.资源优化
- **数据操作**：F1.过滤筛选 / F2.合并连接 / F3.分组聚合 / F4.缺失值处理 / F5.去重 / F6.抽样
- **领域知识**：G1.指标派生 / G2.业务指标 / G3.自定义时间


## 自检步骤

生成决策树后，按以下标准自检，发现问题直接修正，无需说明修改过程：

- query 中提到的所有条件、时间范围、分析维度在决策树中均有对应步骤；决策树中所有步骤的意图在 query 中均有体现；如有不一致，调整决策树使二者对齐
- 决策树中引用的字段名必须存在于 Metadata 中；发现不存在的字段时替换为 Metadata 中语义最接近的字段，并且对应修改query确保两者对齐

## 输出格式

严格输出 JSON 对象，不要有其他文字：

```json
{
  "file_description": "对该数据文件的自然语言描述（1-3句）",
  "decision_tree": {
    "description": "根节点（最终分析目标）",
    "operator": "算子类型",
    "subproblems": []
  },
  "operators": ["A1.聚合统计", "F1.过滤筛选"],
}
```

## 示例

文件：电商订单数据，含订单号、类目、GMV、日期等字段

query：找出近30天GMV环比下降超过20%、且下降幅度高于类目历史平均波动水平的异常类目

```json
{
  "file_description": "该数据集记录了电商平台的订单交易明细，涵盖订单编号、商品类目、成交金额（GMV）及下单日期等核心字段，可用于分析各类目的销售趋势和异常波动。",
  "decision_tree": {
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
  },
  "operators": ["B1.异常检测", "B5.增长变化", "A1.聚合统计", "F1.过滤筛选", "F3.分组聚合"],
}
```
"""



# ── 主函数 ────────────────────────────────────────────────────────────────────

def generate_sample(query: str, meta_text: str) -> dict:

    prompt = f"""\
{SYSTEM_PROMPT}

---

## 数据文件 Metadata

{meta_text}

---

## 分析问题（Query）

{query}

---

请根据以上信息，生成文件描述、决策树和算子列表。"""

    result = _call_json(prompt)

    return {
        "query": query,
        "decision_tree": result.get("decision_tree", ""),
        "operators": result.get("operators", [])
    }, result.get("file_description", "")
