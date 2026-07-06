"""
parse_output.py

为 dataset/output 中的 Preppin' Data 挑战任务提取 metadata，
输出到 data/output/，每个任务一个子文件夹，包含 metadata.json。

描述提取策略：
  1. 找到挑战标题（### YYYY: Week N - ...）
  2. 跳过前置寒暄（Created by / Welcome to / This is a great way to learn...）
  3. 收集正文直到遇到 ### Output 小标题
  4. 正文中：删除 markdown/HTML 链接、图片嵌入；小标题去掉 ### 格式只保留文字
"""

import json
import math
import re
import sqlite3
from pathlib import Path

import pandas as pd

SRC_DIR = Path("/Users/lichenxi/query_synthesis/dataset/output")
DST_DIR = Path("/Users/lichenxi/query_synthesis/data/output")
MAX_ROWS = 50_000


# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────

def safe_val(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    try:
        import numpy as np
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return float(v)
        if isinstance(v, np.bool_):
            return bool(v)
    except ImportError:
        pass
    return v


def is_binary_series(s: pd.Series) -> bool:
    if s.dtype != object:
        return False
    sample = s.dropna().head(5)
    return len(sample) > 0 and all(isinstance(v, (bytes, bytearray)) for v in sample)


def column_metadata(df: pd.DataFrame) -> dict:
    cols = []
    for col in df.columns:
        ser = df[col]
        if is_binary_series(ser):
            continue
        entry = {"name": col, "type": str(ser.dtype)}
        if pd.api.types.is_numeric_dtype(ser):
            entry["min"] = safe_val(ser.min())
            entry["max"] = safe_val(ser.max())
        cols.append(entry)
    return {"columns": cols, "row_count": len(df), "column_count": len(cols)}


# ──────────────────────────────────────────────
# 数据文件 metadata 提取
# ──────────────────────────────────────────────

READABLE_EXTS = {".csv", ".xlsx", ".xls"}


def extract_file_metadata(path: Path) -> dict:
    ext = path.suffix.lower().lstrip(".")
    meta = {"source_file": path.name}
    try:
        if ext == "csv":
            try:
                df = pd.read_csv(path, nrows=MAX_ROWS, low_memory=False)
            except UnicodeDecodeError:
                df = pd.read_csv(path, nrows=MAX_ROWS, low_memory=False, encoding="latin-1")
            meta.update(column_metadata(df))
        elif ext in ("xlsx", "xls"):
            xl = pd.ExcelFile(path)
            sheets = xl.sheet_names
            if len(sheets) == 1:
                df = xl.parse(sheets[0], nrows=MAX_ROWS)
                meta.update(column_metadata(df))
                meta["sheet"] = sheets[0]
            else:
                meta["sheets"] = {}
                for s in sheets:
                    try:
                        df = xl.parse(s, nrows=MAX_ROWS)
                        meta["sheets"][s] = column_metadata(df)
                    except Exception as e:
                        meta["sheets"][s] = {"error": str(e)}
    except Exception as e:
        meta["error"] = str(e)
    return meta


# ──────────────────────────────────────────────
# 描述提取
# ──────────────────────────────────────────────

# 博客页面固定前缀行（出现在挑战标题之前，直接丢弃整个前缀区域）
_BLOG_HEADER_END_RE = re.compile(
    r'(Get link\s*\n.*?Other Apps)',
    re.DOTALL,
)

# 前置寒暄：挑战标题下方、正文开始之前的这些行跳过
_PREAMBLE_RE = re.compile(
    r'^('
    # 作者行
    r'(created|challenge)\s+by[\s:\[]'
    # Welcome to...
    r'|welcome\s+to\b'
    # "This is a great way to learn..."
    r'|this\s+is\s+a\s+great\s+way\s+to\s+learn'
    # 孤立日期行，如 "January 03, 2024"
    r'|[A-Z][a-z]+\s+\d{1,2},\s+\d{4}'
    # "For anyone new to the challenges..."
    r'|for\s+anyone\s+new\s+to\s+the\s+challenges'
    # 孤立空白 / 纯 \xa0
    r'|\s*$'
    r')',
    re.IGNORECASE,
)

# 正文终止：遇到 ### Output（或 Outputs）小标题停止
_STOP_HEADING_RE = re.compile(
    r'^###\s+Output',
    re.IGNORECASE,
)

# 博客页脚开始标志：遇到这些直接截断整个文档
_FOOTER_START_RE = re.compile(
    r'^('
    r'\s*After you finish'          # "After you finish the challenge..."
    r'|\s*You can also post'        # "You can also post your solution..."
    r'|\s*###\s+Popular posts'      # "### Popular posts from this blog"
    r'|\s*###\s+Contributors'
    r'|\s*###\s+Archive'
    r'|\s*###\s+Labels'
    r'|\s*Powered by Blogger'
    r')',
    re.IGNORECASE,
)

# 社交分享小块（紧跟在标题后面，需要整块跳过）
_SOCIAL_SHARE_RE = re.compile(
    r'^\s*\*\s*(Get link|Facebook|X|Pinterest|Email|Other Apps)\s*$',
    re.IGNORECASE,
)

# 图片嵌入：[![...](img_url)](link_url) 或 ![...](url)
_IMG_RE = re.compile(
    r'!?\[(?:[^\]]*)\]\([^)]*(?:blogger\.googleusercontent|lh\d+\.googleusercontent'
    r'|drive\.google|\.png|\.jpg|\.jpeg|\.gif|\.svg)[^)]*\)(\([^)]*\))?',
    re.IGNORECASE,
)

# markdown 链接 → 保留文字
_LINK_RE = re.compile(r'\[([^\]]+)\]\([^)]+\)')

# HTML 标签
_HTML_TAG_RE = re.compile(r'<[^>]+>')

# 小标题（### xxx）→ 去掉 ### 只保留文字
_HEADING_RE = re.compile(r'^#{1,4}\s+(.+)', re.MULTILINE)

# 孤立的 \xa0 / &nbsp; 行
_NBSP_LINE_RE = re.compile(r'^\s*(\xa0|&nbsp;)\s*$')

# 下载链接行（"You can download it from here" 等）
_DOWNLOAD_LINE_RE = re.compile(
    r'(you can (?:download|find) (?:it|them|the (?:input|output|data)) (?:from )?here'
    r'|download (?:it|them) here'
    r'|input (?:the )?data)',
    re.IGNORECASE,
)


def _clean_line(line: str) -> str:
    """清理单行：去图片、转链接为文字、去HTML标签。"""
    line = _IMG_RE.sub('', line)
    line = _LINK_RE.sub(r'\1', line)
    line = _HTML_TAG_RE.sub(' ', line)
    line = re.sub(r'\s{2,}', ' ', line)
    return line.strip()


def extract_description(content: str) -> dict:
    """
    从 Preppin' Data content.md 提取结构化描述。

    返回 {"title": ..., "description": ...}
    """
    # ── 1. 找挑战标题（### YYYY: Week N ...）
    title = ""
    title_pos = 0
    title_m = re.search(r'^###\s+(\d{4}:\s+Week\s+\d+.*?)$', content, re.MULTILINE)
    if title_m:
        title = title_m.group(1).strip()
        title_pos = title_m.end()
    else:
        # 回退：找第一个 # 标题
        h1_m = re.search(r'^#{1,3}\s+(.+)', content, re.MULTILINE)
        if h1_m:
            title = h1_m.group(1).strip()
            title_pos = h1_m.end()

    # 清理标题中的链接
    title = _LINK_RE.sub(r'\1', title).strip()

    # ── 2. 取标题之后的正文
    body = content[title_pos:]

    # ── 3. 截断页脚
    lines = body.split('\n')
    body_lines = []
    for line in lines:
        if _FOOTER_START_RE.match(line):
            break
        body_lines.append(line)
    body = '\n'.join(body_lines)

    # ── 4. 逐行处理
    lines = body.split('\n')
    result_lines = []
    preamble_done = False      # 是否已跳过前置寒暄
    preamble_skip_count = 0    # 连续跳过的行数（防止过度跳过）

    for line in lines:
        stripped = line.strip()

        # 遇到 ### Output 停止
        if _STOP_HEADING_RE.match(stripped):
            break

        # 前置寒暄跳过（只在正文开头，最多跳 15 行，包含社交分享块）
        if not preamble_done:
            # 先清理链接再判断（日期链接行清理后变成纯日期）
            stripped_clean = _LINK_RE.sub(r'\1', stripped).strip()
            stripped_clean = _HTML_TAG_RE.sub('', stripped_clean).strip()
            if (not stripped_clean
                    or _PREAMBLE_RE.match(stripped_clean)
                    or _NBSP_LINE_RE.match(line)
                    or _SOCIAL_SHARE_RE.match(stripped)):
                preamble_skip_count += 1
                if preamble_skip_count <= 30:
                    continue
            else:
                preamble_done = True

        # 小标题：去掉 ### 保留文字
        heading_m = re.match(r'^(#{1,4})\s+(.+)', stripped)
        if heading_m:
            heading_text = _clean_line(heading_m.group(2))
            if heading_text:
                result_lines.append(heading_text)
            continue

        # 图片行（整行都是图片）→ 跳过
        cleaned = _clean_line(line)
        if not cleaned:
            result_lines.append('')
            continue

        # \xa0 孤立行 → 空行
        if _NBSP_LINE_RE.match(line):
            result_lines.append('')
            continue

        result_lines.append(cleaned)

    # ── 5. 合并、去除首尾多余空行、清理末尾残留
    description = '\n'.join(result_lines)
    description = re.sub(r'\n{3,}', '\n\n', description)
    # 去掉末尾孤立的 ### 残留及其后内容（如 "### \n\nThe full output can be\xa0."）
    description = re.sub(r'\n+###\s*\n.*$', '', description, flags=re.DOTALL)
    description = re.sub(r'[\xa0\s]+$', '', description)
    description = description.strip('\n')

    return {"title": title, "description": description}


# ──────────────────────────────────────────────
# 主处理逻辑
# ──────────────────────────────────────────────

def process_challenge(challenge_dir: Path) -> dict:
    name = challenge_dir.name
    dst = DST_DIR / name
    dst.mkdir(parents=True, exist_ok=True)

    # ── 1. 收集数据文件 metadata
    data_files_meta = []
    for f in sorted(challenge_dir.iterdir()):
        if f.suffix.lower() not in READABLE_EXTS or not f.is_file():
            continue
        meta = extract_file_metadata(f)
        data_files_meta.append(meta)

    # ── 2. 提取描述
    content_path = challenge_dir / "content.md"
    desc_result = {"title": "", "description": ""}
    if content_path.exists():
        content_text = content_path.read_text(encoding="utf-8", errors="replace")
        desc_result = extract_description(content_text)

    # ── 3. 写 metadata.json
    metadata_out = {
        "id": name,
        "description": desc_result["description"],
        "data_files": data_files_meta,
    }
    with open(dst / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata_out, f, ensure_ascii=False, indent=2, default=str)

    return {
        "id": name,
        "n_data_files": len(data_files_meta),
        "desc_empty": not bool(desc_result["description"].strip()),
        "title": desc_result["title"],
    }


# ──────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────

def main():
    DST_DIR.mkdir(parents=True, exist_ok=True)

    dirs = sorted([
        d for d in SRC_DIR.iterdir()
        if d.is_dir() and not d.name.startswith("_")
    ])

    print(f"Found {len(dirs)} challenges. Processing...")

    results = []
    for idx, d in enumerate(dirs):
        try:
            r = process_challenge(d)
            results.append(r)
            status = "OK" if r["n_data_files"] > 0 else "NO_DATA"
            print(f"[{idx+1:>3}/{len(dirs)}] {status:8s} {r['id'][:55]}  "
                  f"files={r['n_data_files']}  empty={r['desc_empty']}")
        except Exception as e:
            import traceback
            print(f"[{idx+1:>3}/{len(dirs)}] ERROR    {d.name}: {e}")
            traceback.print_exc()
            results.append({"id": d.name, "n_data_files": 0, "desc_empty": True})

    total = len(results)
    has_data = sum(1 for r in results if r.get("n_data_files", 0) > 0)
    desc_empty = sum(1 for r in results if r.get("desc_empty", True))

    print(f"\n{'='*60}")
    print(f"总任务数:      {total}")
    print(f"有数据文件:    {has_data}")
    print(f"描述为空:      {desc_empty}")

    summary_path = DST_DIR / "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"汇总已保存: {summary_path}")


if __name__ == "__main__":
    main()
