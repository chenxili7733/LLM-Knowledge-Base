"""
从两类 content.md 中提取有用信息：
  - dataset/output  (Preppin' Data): 提取 ### Context / ### Input / ### Requirements / ### Output
  - dataset/output 2 (Alteryx):      提取 --- 之后、UPDATE 之前的核心描述段落
"""

import re
import json
from pathlib import Path


# ─────────────────────────────────────────────
# Preppin' Data：按固定 Markdown 标题提取
# ─────────────────────────────────────────────
PREPPIN_SECTIONS = ["Context", "Input", "Inputs", "Requirements", "Output", "Outputs"]

def extract_preppin(text: str) -> dict:
    result = {}
    # 找所有三级标题的位置
    pattern = re.compile(r"^###\s+(.+)$", re.MULTILINE)
    matches = list(pattern.finditer(text))

    for i, m in enumerate(matches):
        title = m.group(1).strip()
        # 只保留目标章节
        if not any(s.lower() in title.lower() for s in PREPPIN_SECTIONS):
            continue
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        # 去掉图片链接 [![](...)](...) 和普通链接中的 URL
        content = re.sub(r"\[!\[.*?\]\(.*?\)\]\(.*?\)", "", content)
        content = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", content)
        # 去掉空行堆叠
        content = re.sub(r"\n{3,}", "\n\n", content).strip()
        if content:
            result[title] = content

    return result


# ─────────────────────────────────────────────
# Alteryx：提取 --- 之后、UPDATE 之前的正文
# ─────────────────────────────────────────────
ALTERYX_NOISE_PATTERNS = [
    # 套话段落（跨行匹配到下一个空行）
    r"Here at Alteryx we know the importance.+?(?=\n\n|\Z)",
    r"Since many Alteryx users.+?(?=\n\n|\Z)",
    r"We hope you enjoy(ed)?.+?(?=\n\n|\Z)",
    r"You may notice that we have started classifying.+?(?=\n\n|\Z)",
    r"Please keep in mind that this is just one solution.+?(?=\n\n|\Z)",
    r"Hopefully you had fun.+?(?=\n\n|\Z)",
    # "Check and see what the result should look like..."
    r"Check and see what the result should look like.+?(?=\n\n|\Z)",
    # 行内的碎片链接文字（爬虫产物）
    r"\n(challenge|here|HERE)\n",
    # "The link to the solution for last challenge #X is."
    r"The link to the solution for last.{0,30}is\.?\s*",
    # "As always we look forward to your feedback..."
    r"As always[,\s].{0,80}(feedback|comments)[^.]*\.",
    # "We have listed this as a(n) beginner/intermediate/advanced..."
    r"We have listed this as an? (beginner|intermediate|advanced).+?(?=\n\n|\Z)",
]

def extract_alteryx(text: str) -> dict:
    # 取 --- 之后的内容
    parts = text.split("---", 1)
    body = parts[1].strip() if len(parts) > 1 else text

    # 截断到第一个 UPDATE
    update_match = re.search(r"\nUPDATE\b", body, re.IGNORECASE)
    if update_match:
        body = body[:update_match.start()].strip()

    # 去掉套话段落（DOTALL 跨行）
    for pattern in ALTERYX_NOISE_PATTERNS:
        body = re.sub(pattern, "", body, flags=re.DOTALL | re.IGNORECASE)

    # 去掉多余空行
    body = re.sub(r"\n{3,}", "\n\n", body).strip()

    return {"description": body} if body else {}


# ─────────────────────────────────────────────
# 主函数：处理整个数据集目录
# ─────────────────────────────────────────────
def process_dataset(dataset_dir: str, source_type: str) -> list:
    """
    source_type: "preppin" | "alteryx"
    返回所有 challenge 的提取结果列表
    """
    dataset_dir = Path(dataset_dir)
    results = []

    for challenge_dir in sorted(dataset_dir.iterdir()):
        if not challenge_dir.is_dir():
            continue
        content_file = challenge_dir / "content.md"
        if not content_file.exists():
            continue

        text = content_file.read_text(encoding="utf-8")

        if source_type == "preppin":
            extracted = extract_preppin(text)
        else:
            extracted = extract_alteryx(text)

        if extracted:
            results.append({
                "challenge": challenge_dir.name,
                "source_type": source_type,
                **extracted,
            })
        else:
            print(f"[警告] 未提取到内容: {challenge_dir.name}")

    return results


# ─────────────────────────────────────────────
if __name__ == "__main__":
    base = Path(__file__).parent / "dataset"

    # Preppin' Data
    preppin_results = process_dataset(base / "output", "preppin")
    out1 = base / "output" / "_extracted_content.json"
    out1.write_text(json.dumps(preppin_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Preppin'] {len(preppin_results)} 个 challenge → {out1}")

    # Alteryx
    alteryx_results = process_dataset(base / "output 2", "alteryx")
    out2 = base / "output 2" / "_extracted_content.json"
    out2.write_text(json.dumps(alteryx_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Alteryx] {len(alteryx_results)} 个 challenge → {out2}")

    # 抽查前3条
    print("\n── Preppin' 样本 ──")
    for r in preppin_results[:2]:
        print(f"\n{r['challenge']}")
        for k, v in r.items():
            if k not in ("challenge", "source_type"):
                print(f"  [{k}] {v[:120]}...")

    print("\n── Alteryx 样本 ──")
    for r in alteryx_results[:2]:
        print(f"\n{r['challenge']}")
        print(f"  [description] {r.get('description','')[:200]}...")
