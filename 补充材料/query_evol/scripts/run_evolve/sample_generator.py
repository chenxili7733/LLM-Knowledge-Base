import json
import os
import re
import sys

from openai import OpenAI

# ── 配置 ─────────────────────────────────────────────────────────────────────
MODEL   = "glm-5.2"
RETRIES = 2

def _normalize_base_url(url):
    """去掉环境变量中多余的 /chat/completions 后缀，OpenAI SDK 会自动追加。"""
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    return url

_client = OpenAI(
    api_key  = os.environ.get("OPENAI_API_KEY", ""),
    base_url = _normalize_base_url(os.environ.get("OPENAI_BASE_URL", "")),
)


def set_model(model):
    global MODEL
    MODEL = model


# ── 工具函数 ──────────────────────────────────────────────────────────────────

def _fix_json(text):
    """移除 JSON 尾逗号（LLM 最常见的格式错误），返回修复后的字符串。"""
    return re.sub(r",\s*([}\]])", r"\1", text)


def _normalize_operators(ops):
    """将 LLM 可能返回的嵌套/混合 operators 展平为字符串列表，防止 unhashable type: list。"""
    if not ops:
        return []
    flat = []
    for item in (ops if isinstance(ops, list) else [ops]):
        if isinstance(item, list):
            flat.extend(str(x) for x in item if x)
        elif item:
            flat.append(str(item))
    return flat


def _call_json(prompt):
    """调用 OpenAI 兼容 API（同步），返回解析后的 JSON dict。失败时最多重试 RETRIES 次。"""
    for attempt in range(RETRIES + 1):
        raw = ""
        try:
            response = _client.chat.completions.create(
                model      = MODEL,
                messages   = [{"role": "user", "content": prompt}],
                max_tokens = 4096,
            )
            raw = response.choices[0].message.content.strip()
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
                return json.loads(_fix_json(cleaned))
            except json.JSONDecodeError:
                pass

            raise ValueError("JSON 解析失败: " + cleaned[:200])

        except Exception as e:
            if attempt < RETRIES:
                print("!! 第 " + str(attempt + 1) + " 次失败，重试中：" + str(e))
            else:
                print("!! 重试耗尽，返回空：" + str(e))
                print("LLM返回内容: " + repr(raw), file=sys.stderr)

    return {}


# ── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
你是一位数据分析专家。给定一个数据分析问题（query）和对应数据文件的 Metadata，\
将分析问题拆解为清晰的决策树并标注每个步骤的算子类型。

## 决策树格式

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
- 决策树中引用的字段名必须存在于 Metadata 中；发现不存在的字段时替换为 Metadata 中语义最接近的字段，并对应修改 query 确保两者对齐

## 输出格式

严格输出 JSON 对象，不要有其他文字：

```json
{
  "decision_tree": {
    "description": "根节点（最终分析目标）",
    "operator": "算子类型",
    "subproblems": []
  },
  "operators": ["A1.聚合统计", "F1.过滤筛选"]
}
```

## 示例

文件：电商订单数据，含订单号、类目、GMV、日期等字段

query：找出近30天GMV环比下降超过20%、且下降幅度高于类目历史平均波动水平的异常类目

```json
{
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
  "operators": ["B1.异常检测", "B5.增长变化", "A1.聚合统计", "F1.过滤筛选", "F3.分组聚合"]
}
```
"""


# ── 主函数 ────────────────────────────────────────────────────────────────────

def generate_sample(query, meta_text):
    """
    接收已提取的 meta_text，调用 API 生成初始决策树。
    返回 {"query", "decision_tree", "operators"}，失败时 decision_tree 为空字符串。
    """
    prompt = (
        SYSTEM_PROMPT
        + "\n\n---\n\n"
        + "## 数据文件 Metadata\n\n"
        + meta_text
        + "\n\n---\n\n"
        + "## 分析问题（Query）\n\n"
        + query
        + "\n\n---\n\n"
        + "请根据以上信息，生成决策树和算子列表。"
    )

    result = _call_json(prompt)

    return {
        "query"        : query,
        "decision_tree": result.get("decision_tree", ""),
        "operators"    : _normalize_operators(result.get("operators", [])),
    }
