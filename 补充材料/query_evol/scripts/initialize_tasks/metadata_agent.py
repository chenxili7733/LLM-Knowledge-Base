"""
metadata_agent.py

用 mc --code agent 探索数据文件，将结构化 metadata 写入指定路径。
agent 直接执行代码读取文件、采样数据、理解结构，
输出同时包含：
  - 结构化字段（供存档和复用）
  - meta_text 字段（可直接放入 LLM prompt 的文本描述）
"""

import json
import os
import re
import subprocess
import sys

MODEL = "glm-5"
RETRIES = 2

# ── System Prompt ──────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
你是一位数据分析专家，给定一组数据文件路径，请通过编写并执行代码来探索这些文件，提取结构化 metadata，并将结果写入指定的 JSON 文件。

## 探索要求

对每个文件：
1. 读取文件结构（列名、数据类型）
2. 统计行数
3. 对数值列计算 min / max
4. 采样 3-5 行真实数据作为示例（帮助理解业务含义）
5. 用 1-3 句自然语言描述该文件的业务内容和核心字段

对于 ZIP 文件：解压后对内部文件分别探索。
对于无法用 pandas 直接读取的格式（.tflx / .yxdb 等）：\
读取二进制内容提取可读字符串，结合文件名推断业务含义。

## 输出格式

将结果写入指定路径，JSON 结构如下：

```json
{
  "files": [
    {
      "file_name": "xxx.xlsx",
      "file_type": "xlsx",
      "sheets": {
        "Sheet1": {
          "columns": [{"name": "列名", "type": "数据类型", "min": ..., "max": ...}],
          "row_count": 1000,
          "sample_rows": [{"列名": "值", ...}]
        }
      },
      "description": "该文件记录了..."
    }
  ],
  "meta_text": "供 LLM 直接使用的纯文本描述，包含所有文件的结构和业务含义"
}
```

单 sheet / CSV 文件不需要 "sheets" 层级，直接在文件对象中写 columns / row_count / sample_rows。

## meta_text 格式要求

meta_text 是一段结构化纯文本，每个文件单独一节，格式示例：

```
【文件：sales.csv】
描述：该文件记录了2024年电商平台的订单明细，包含订单号、商品类目、GMV等核心字段。
列：order_id(int64), category(object), gmv(float64)[0~9999], date(object)
行数：50000 行
示例数据：
  order_id=10001, category=食品, gmv=128.5, date=2024-01-01
  order_id=10002, category=服饰, gmv=299.0, date=2024-01-01
```

多个文件之间用空行分隔。
"""


# ── Agent 调用 ──────────────────────────────────────────────────────────────────

def _call_agent(prompt: str) -> bool:
    """调用 mc --code agent，返回是否成功（以 returncode 判断）。"""
    for attempt in range(RETRIES + 1):
        try:
            result = subprocess.run(
                ["mc", "--code", "--model", MODEL],
                input=prompt.encode("utf-8"),
                capture_output=True,
            )
            if result.returncode == 0:
                return True
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"mc 返回非零退出码: {stderr[:200]}")
        except Exception as e:
            if attempt < RETRIES:
                print(f"  !! 第 {attempt + 1} 次失败，重试中：{e}", file=sys.stderr)
            else:
                print(f"  !! 重试耗尽：{e}", file=sys.stderr)
    return False


# ── 主接口 ──────────────────────────────────────────────────────────────────────

def extract_metadata_agent(
    file_paths: list[str],
    metadata_output_path: str,
) -> str:
    """
    调用 agent 探索 file_paths 中的所有文件，将 metadata 写入 metadata_output_path。

    返回值：meta_text（从写好的 JSON 中读取，供后续 sample_generator 使用）。
    若 agent 失败或未能写入文件，返回空字符串。
    """
    if not file_paths:
        return ""

    files_str = "\n".join(f"  - {p}" for p in file_paths)

    prompt = f"""\
{_SYSTEM_PROMPT}

---

## 本次任务

数据文件列表：
{files_str}

请探索以上文件并将 metadata JSON 写入：
  {metadata_output_path}

注意：直接写文件，不要在对话中输出 JSON 内容。\
"""

    success = _call_agent(prompt)

    # 读取 agent 写入的 metadata
    if success and os.path.exists(metadata_output_path):
        try:
            with open(metadata_output_path, encoding="utf-8") as f:
                meta = json.load(f)
            meta_text = meta.get("meta_text", "")
            if meta_text:
                return meta_text
        except Exception as e:
            print(f"  !! 读取 metadata.json 失败：{e}", file=sys.stderr)

    # 兜底：agent 未写入或写入内容异常，返回空
    return ""
