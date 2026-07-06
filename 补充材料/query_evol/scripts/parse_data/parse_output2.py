"""
parse_output2.py

解析 dataset/output 2 中的 Alteryx 挑战任务，输出到 data/output2/。

每个任务子文件夹包含：
  - 数据文件（csv / xlsx，多种格式轮转以增加多样性；多表关联任务使用 sqlite）
  - metadata.json（所有数据文件的结构化元数据 + 任务描述文本）

格式策略：
  - 有多个表且存在明确关联列（外键）的任务 → 单个 .sqlite 文件（多表）
  - 其他任务 → csv / xlsx 轮转（不再使用 json 存储表格数据）

支持的源格式：
  - .yxmd   : Alteryx workflow XML（直接解析）
  - .yxzp   : Alteryx 打包文件（ZIP，内含 yxmd/yxwz + 可能的外部数据文件）

数据来源优先级：
  1. yxzp/yxmd 中 TextInput 工具的内嵌数据
  2. yxzp 中打包的外部文件（xlsx / csv / txt 等）
  3. 任务目录下直接存在的外部数据文件
"""

import io
import json
import math
import re
import shutil
import sqlite3
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import pandas as pd

# ──────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────
SRC_DIR = Path("/Users/lichenxi/query_synthesis/dataset/output 2")
DST_DIR = Path("/Users/lichenxi/query_synthesis/data/output2")

# 输出格式轮转：csv / xlsx（不含 json）
FORMAT_ROTATION = ["csv", "xlsx"]

# 任务间主格式轮转
TASK_FORMAT_ROTATION = ["csv", "xlsx", "csv", "csv", "xlsx", "csv", "xlsx", "csv"]

MAX_ROWS = 50_000

# SQLite 候选条件
SQLITE_MIN_TABLES = 2          # 至少 2 个有数据的表
SQLITE_MIN_SHARED_COLS = 1     # 至少 1 对有意义的共享列
SQLITE_MAX_TOTAL_ROWS = 500_000
# 这些列名太通用，不算有意义的关联键
_GENERIC_COLS = {'id', 'name', 'date', 'year', 'month', 'value', 'type',
                 'code', '', 'flag', 'count', 'total', 'rank', 'index'}


# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────

def safe_val(v):
    """把 numpy 标量转成 JSON 可序列化类型。"""
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    try:
        import numpy as np
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, (np.bool_,)):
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
# Alteryx XML 解析
# ──────────────────────────────────────────────

def parse_textinput_node(node: ET.Element) -> Optional[pd.DataFrame]:
    """从 TextInput 工具节点提取 DataFrame。"""
    fields_node = node.find(".//Fields")
    if fields_node is None:
        return None
    fields = [f.get("name", f"col_{i}") for i, f in enumerate(fields_node.findall("Field"))]
    if not fields:
        return None

    data_node = node.find(".//Data")
    if data_node is None:
        return None

    rows = []
    for r in data_node.findall("r"):
        cells = [c.text for c in r.findall("c")]
        # 补齐列数
        while len(cells) < len(fields):
            cells.append(None)
        rows.append(cells[:len(fields)])

    if not rows:
        return None

    return pd.DataFrame(rows, columns=fields)


def extract_textinputs_from_xml(root: ET.Element) -> list[dict]:
    """从工作流 XML 根节点提取所有 TextInput 数据，返回 [{tool_id, df, label}]。"""
    results = []
    for node in root.findall(".//Node"):
        gui = node.find("GuiSettings")
        if gui is None:
            continue
        plugin = gui.get("Plugin", "")
        if "TextInput" not in plugin:
            continue
        tool_id = node.get("ToolID", "?")
        df = parse_textinput_node(node)
        if df is not None and len(df) > 0:
            # 尝试从注释或 TextBox 附近推断标签
            ann = node.find(".//Annotation/Name")
            label = ann.text.strip() if ann is not None and ann.text else f"tool{tool_id}"
            results.append({"tool_id": tool_id, "df": df, "label": label})
    return results


def load_xml_from_path(path: str) -> Optional[ET.Element]:
    try:
        tree = ET.parse(path)
        return tree.getroot()
    except ET.ParseError:
        return None


def load_xml_from_bytes(data: bytes) -> Optional[ET.Element]:
    try:
        return ET.fromstring(data)
    except ET.ParseError:
        return None


# ──────────────────────────────────────────────
# 外部数据文件读取（来自 yxzp 或目录）
# ──────────────────────────────────────────────

READABLE_EXTS = {".csv", ".xlsx", ".xls", ".json", ".txt", ".ndjson"}


def read_external_file(name: str, data: bytes) -> Optional[pd.DataFrame]:
    """将字节流按扩展名解析为 DataFrame。"""
    ext = Path(name).suffix.lower()
    try:
        if ext == ".csv":
            try:
                return pd.read_csv(io.BytesIO(data), nrows=MAX_ROWS, low_memory=False)
            except UnicodeDecodeError:
                return pd.read_csv(io.BytesIO(data), nrows=MAX_ROWS, low_memory=False, encoding="latin-1")
        elif ext in (".xlsx", ".xls"):
            return pd.read_excel(io.BytesIO(data), nrows=MAX_ROWS)
        elif ext in (".json", ".ndjson"):
            try:
                return pd.read_json(io.BytesIO(data))
            except Exception:
                return pd.read_json(io.BytesIO(data), lines=True)
        elif ext == ".txt":
            # 尝试 TSV / CSV
            for sep in ["\t", ",", "|"]:
                try:
                    df = pd.read_csv(io.BytesIO(data), sep=sep, nrows=MAX_ROWS, low_memory=False)
                    if len(df.columns) > 1:
                        return df
                except Exception:
                    pass
    except Exception:
        pass
    return None


# ──────────────────────────────────────────────
# SQLite 候选判断
# ──────────────────────────────────────────────

def _meaningful_shared_cols(cols_a: set, cols_b: set) -> set:
    """返回两组列名中有意义的共同列（过滤通用词）。"""
    return (cols_a & cols_b) - _GENERIC_COLS


def should_use_sqlite(collected_dfs: list[dict]) -> bool:
    """
    判断该任务是否应整合为 SQLite：
    - 至少 SQLITE_MIN_TABLES 个有数据的表
    - 至少一对表之间有 SQLITE_MIN_SHARED_COLS 个有意义的共享列
    - 总行数不超过 SQLITE_MAX_TOTAL_ROWS
    - 至少有一个文件名有业务语义（不是 tool123）
    """
    valid = [item for item in collected_dfs if len(item["df"]) > 0]
    if len(valid) < SQLITE_MIN_TABLES:
        return False

    total_rows = sum(len(item["df"]) for item in valid)
    if total_rows > SQLITE_MAX_TOTAL_ROWS:
        return False

    # 至少一个有语义的文件名
    has_semantic = any(
        not re.match(r'^tool\d+$', item["label"], re.IGNORECASE)
        for item in valid
    )
    if not has_semantic:
        return False

    # 检查是否有共享列
    col_sets = [
        set(c.lower().strip() for c in item["df"].columns)
        for item in valid
    ]
    for i in range(len(col_sets)):
        for j in range(i + 1, len(col_sets)):
            if len(_meaningful_shared_cols(col_sets[i], col_sets[j])) >= SQLITE_MIN_SHARED_COLS:
                return True
    return False


def save_as_sqlite(collected_dfs: list[dict], dst_dir: Path, db_stem: str) -> tuple[Optional[Path], list[str]]:
    """
    将多个 DataFrame 写入单个 SQLite 文件，返回 (db_path, [table_names])。
    表名用 label 清理后得到，重复时加后缀。
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    db_path = dst_dir / f"{db_stem}.sqlite"
    table_names = []
    seen: dict[str, int] = {}

    conn = sqlite3.connect(str(db_path))
    try:
        for item in collected_dfs:
            df = item["df"]
            if len(df) == 0:
                continue
            raw = re.sub(r'[^\w]', '_', item["label"])[:40].strip('_') or "table"
            # 去重
            if raw in seen:
                seen[raw] += 1
                tname = f"{raw}_{seen[raw]}"
            else:
                seen[raw] = 0
                tname = raw
            df.to_sql(tname, conn, if_exists="replace", index=False)
            table_names.append(tname)
        conn.commit()
    finally:
        conn.close()

    return db_path, table_names


# ──────────────────────────────────────────────
# 数据文件保存（格式轮转，仅 csv / xlsx）
# ──────────────────────────────────────────────

def save_dataframe(df: pd.DataFrame, dst_dir: Path, stem: str, fmt: str) -> Optional[Path]:
    """将 DataFrame 保存为 csv 或 xlsx，返回保存路径。"""
    dst_dir.mkdir(parents=True, exist_ok=True)
    out = dst_dir / f"{stem}.{fmt}"
    try:
        if fmt == "csv":
            df.to_csv(out, index=False)
        elif fmt == "xlsx":
            df.to_excel(out, index=False)
        return out
    except Exception:
        # 保存失败时降级为 csv
        if fmt != "csv":
            fallback = dst_dir / f"{stem}.csv"
            try:
                df.to_csv(fallback, index=False)
                return fallback
            except Exception:
                pass
    return None


# ──────────────────────────────────────────────
# Metadata 提取
# ──────────────────────────────────────────────

def extract_sqlite_metadata(path: Path, source_label: str) -> dict:
    """从 SQLite 文件提取所有表的 metadata。"""
    meta = {"source_file": path.name, "format": "sqlite", "tables": {}}
    try:
        conn = sqlite3.connect(str(path))
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        table_names = [r[0] for r in cur.fetchall()]
        for tname in table_names:
            try:
                cur.execute(f'PRAGMA table_info("{tname}")')
                pragma = cur.fetchall()
                _BLOB = {"BLOB", "BINARY", "VARBINARY", "IMAGE"}
                _NUM  = {"INTEGER","INT","REAL","FLOAT","DOUBLE","NUMERIC","DECIMAL",
                         "BIGINT","SMALLINT","TINYINT"}
                valid_cols = [(r[1], r[2]) for r in pragma if r[2].upper() not in _BLOB]
                numeric_cols = [n for n, t in valid_cols if t.upper().split("(")[0] in _NUM]
                ranges = {}
                if numeric_cols:
                    agg = ", ".join(f'MIN("{c}"), MAX("{c}")' for c in numeric_cols)
                    cur.execute(f'SELECT {agg} FROM "{tname}"')
                    row = cur.fetchone()
                    for i, cn in enumerate(numeric_cols):
                        ranges[cn] = (row[i*2], row[i*2+1])
                columns = []
                for n, t in valid_cols:
                    entry = {"name": n, "type": t}
                    if n in ranges:
                        entry["min"], entry["max"] = ranges[n]
                    columns.append(entry)
                cur.execute(f'SELECT COUNT(*) FROM "{tname}"')
                row_count = cur.fetchone()[0]
                meta["tables"][tname] = {
                    "columns": columns,
                    "row_count": row_count,
                    "column_count": len(columns),
                }
            except Exception as e:
                meta["tables"][tname] = {"error": str(e)}
        conn.close()
    except Exception as e:
        meta["error"] = str(e)
    return meta


def extract_file_metadata(path: Path, source_label: str) -> dict:
    """从已保存的数据文件提取 metadata，附带 source_label。"""
    ext = path.suffix.lower().lstrip(".")
    if ext == "sqlite":
        return extract_sqlite_metadata(path, source_label)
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
# content.md 任务描述提取
# ──────────────────────────────────────────────

# 前置寒暄行：--- 之后这些行直接跳过
_PREAMBLE_RE = re.compile(
    r'^('
    r'(a solution|the solution)\s+to\s+(last|this)\s+week'   # "A solution to last week..."
    r'|(the\s+)?link\s+to\s+(last\s+week|the\s+solution)'    # "The link to last week / the solution"
    r'|here\s+is\s+(a\s+new\s+|an?\s+)?challenge'            # "Here is a new challenge..."
    r'|here\s+are\s+'                                         # "Here are..."
    r'|happy\b'                                               # "Happy thanksgiving..."
    r'|hi\b'                                                  # "Hi everyone..."
    r'|hello\b'                                               # "Hello..."
    r'|thank\s+you\b'                                         # "Thank you..."
    r'|greetings\b'
    r'|this\s+week\s+and\s+next'
    r'|following\s+our\s+users'
    r'|aside\s+from'
    r'|after\s+this\s+weekly'
    r'|update:'
    r'|updated:'
    r'|we\s+hope\b'
    r'|as\s+always\b'
    r'|i\s+know\s+you\b'
    r'|HERE$'                                                 # 孤立的 "HERE"（超链接残留）
    r')',
    re.IGNORECASE,
)

# 后置终止行：遇到这些行停止收集正文
_TRAILER_RE = re.compile(
    r'^('
    r'good\s+luck\b'                                          # "Good luck!"
    r'|once\s+you\s+have\s+completed'                        # "Once you have completed your challenge..."
    r'|include\s+your\s+solution'                            # "include your solution file..."
    r'|attach.*solution'                                      # "attach ... solution"
    r'|source\s*:\s*(https?://)?'                             # "Source: ..." / "Source:" 行
    r'|thank\s+you\s+for\s+(your\s+)?submission'             # "Thank you for your submission"
    r'|^\[?\d{4}\]?\s*$'                                     # 孤立年份行
    r')',
    re.IGNORECASE,
)


def extract_description(content: str) -> dict:
    """
    从 content.md 文本提取任务描述。

    策略：
      1. 找到 "---" 分隔符后的正文
      2. 跳过前置寒暄行（link to last week / greeting 等）
      3. 收集正文直到遇到后置终止行（good luck / source URL 等）
      4. 返回完整正文（而非单句摘要）

    返回 {"title": ..., "description": ..., "match_rule": ...}
    """
    # 清理 markdown 链接和 HTML 标签
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', content)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = text.strip()

    # 提取标题
    title = ""
    title_m = re.search(r'^#\s+(.+)', text, re.MULTILINE)
    if title_m:
        title = title_m.group(1).strip()

    # 找 "---" 分隔符，取其后内容
    parts = text.split("---\n", 1)
    body = parts[1] if len(parts) > 1 else text

    lines = body.split("\n")

    # 阶段1：跳过前置寒暄行（允许跳过空行和 HERE 残留）
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if not stripped or _PREAMBLE_RE.match(stripped):
            idx += 1
        else:
            break

    # 阶段2：收集正文，遇到后置终止行停止
    body_lines = []
    for line in lines[idx:]:
        stripped = line.strip()
        if _TRAILER_RE.match(stripped):
            break
        body_lines.append(line)

    description = "\n".join(body_lines).strip()
    # 去除开头的孤立标点（"HERE." / "here!" 超链接残留）
    description = re.sub(r'^[.!?,;\s]+', '', description).strip()

    # 如果正文为空（极少数情况），回退到 --- 后全部内容
    if not description:
        description = body.strip()
        rule = "fallback_full_body"
    else:
        rule = "body_between_preamble_and_trailer"

    return {
        "title": title,
        "description": description.strip("\n"),
        "match_rule": rule,
    }


# ──────────────────────────────────────────────
# 主处理逻辑：单个任务
# ──────────────────────────────────────────────

def process_challenge(challenge_dir: Path, task_idx: int) -> dict:
    """
    处理单个挑战目录，返回处理结果摘要。
    """
    name = challenge_dir.name
    dst = DST_DIR / name
    dst.mkdir(parents=True, exist_ok=True)

    # ── 1. 收集数据来源 ──────────────────────────
    # 优先使用 solution 文件（而非 start_file）
    files = list(challenge_dir.iterdir())

    def pick_workflow_file():
        """选 solution 优先，其次 start，其次任意 yxzp/yxmd。"""
        for priority in ["solution", "start"]:
            for f in files:
                if priority in f.name.lower() and f.suffix in (".yxzp", ".yxmd"):
                    return f
        for f in files:
            if f.suffix in (".yxzp", ".yxmd"):
                return f
        return None

    wf_file = pick_workflow_file()

    collected_dfs = []   # list of {"df": DataFrame, "label": str, "origin": str}
    extra_files = []     # list of {"name": str, "data": bytes, "origin": str}

    if wf_file:
        if wf_file.suffix == ".yxzp":
            try:
                with zipfile.ZipFile(wf_file) as z:
                    # 找 XML 工作流
                    xml_names = [n for n in z.namelist() if n.endswith((".yxmd", ".yxwz"))]
                    for xn in xml_names:
                        xml_bytes = z.read(xn)
                        root = load_xml_from_bytes(xml_bytes)
                        if root is not None:
                            for item in extract_textinputs_from_xml(root):
                                item["origin"] = f"{wf_file.name}::{xn}"
                                collected_dfs.append(item)
                    # 找外部数据文件
                    for inner_name in z.namelist():
                        ext = Path(inner_name).suffix.lower()
                        if ext in READABLE_EXTS and not inner_name.endswith((".yxmd", ".yxwz", ".yxmc")):
                            data = z.read(inner_name)
                            extra_files.append({
                                "name": Path(inner_name).name,
                                "data": data,
                                "origin": f"{wf_file.name}::{inner_name}",
                            })
            except Exception as e:
                pass
        elif wf_file.suffix == ".yxmd":
            root = load_xml_from_path(str(wf_file))
            if root is not None:
                for item in extract_textinputs_from_xml(root):
                    item["origin"] = wf_file.name
                    collected_dfs.append(item)

    # 目录下直接存在的外部数据文件
    dir_ext_exts = {".csv", ".xlsx", ".xls", ".json", ".txt"}
    for f in files:
        if f.suffix.lower() in dir_ext_exts and f.is_file():
            try:
                extra_files.append({
                    "name": f.name,
                    "data": f.read_bytes(),
                    "origin": f"dir::{f.name}",
                })
            except Exception:
                pass

    # 解析外部文件为 DataFrame
    for ef in extra_files:
        df = read_external_file(ef["name"], ef["data"])
        if df is not None and len(df) > 0:
            collected_dfs.append({
                "df": df,
                "label": Path(ef["name"]).stem,
                "origin": ef["origin"],
                "tool_id": None,
            })

    # ── 2. 保存数据文件 ───────────────────────────
    task_base_fmt = TASK_FORMAT_ROTATION[task_idx % len(TASK_FORMAT_ROTATION)]
    saved_files = []
    use_sqlite = should_use_sqlite(collected_dfs)

    if use_sqlite:
        # sqlite 任务：所有表写入单个 SQLite 文件，不再另存散文件
        db_path, table_names = save_as_sqlite(collected_dfs, dst, name)
        if db_path and db_path.exists():
            origins = list({item.get("origin", "") for item in collected_dfs if item.get("origin")})
            saved_files.append({
                "path": db_path,
                "label": name,
                "origin": "; ".join(origins),
                "format": "sqlite",
            })
    else:
        # 非 sqlite 任务：逐表保存为 csv / xlsx
        for i, item in enumerate(collected_dfs):
            df = item["df"]
            label = re.sub(r'[^\w\-]', '_', item["label"])[:40] or f"data_{i}"
            fmt = FORMAT_ROTATION[i % len(FORMAT_ROTATION)] if i > 0 else task_base_fmt
            out_path = save_dataframe(df, dst, label, fmt)
            if out_path:
                saved_files.append({
                    "path": out_path,
                    "label": item["label"],
                    "origin": item.get("origin", ""),
                    "format": fmt,
                })

    # ── 3. 如果无数据文件，删除目标目录并返回 ─────
    if not saved_files:
        shutil.rmtree(dst, ignore_errors=True)
        return {
            "id": name,
            "n_data_files": 0,
            "desc_rule": "no_data_deleted",
            "desc_empty": True,
            "skipped": True,
        }

    # ── 4. 提取 metadata ──────────────────────────
    metadata_list = []
    for sf in saved_files:
        meta = extract_file_metadata(sf["path"], sf["label"])
        meta.pop("source_label", None)
        meta["origin"] = sf["origin"]
        meta["format"] = sf["format"]
        metadata_list.append(meta)

    # ── 5. 提取任务描述 ───────────────────────────
    content_path = challenge_dir / "content.md"
    task_desc = {"title": "", "description": "", "match_rule": "no_content_md"}
    if content_path.exists():
        content_text = content_path.read_text(encoding="utf-8", errors="replace")
        task_desc = extract_description(content_text)

    # ── 6. 写 metadata.json ───────────────────────
    metadata_out = {
        "id": name,
        "description": task_desc["description"],
        "data_files": metadata_list,
    }
    with open(dst / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata_out, f, ensure_ascii=False, indent=2, default=str)

    return {
        "id": name,
        "n_data_files": len(saved_files),
        "use_sqlite": use_sqlite,
        "desc_rule": task_desc["match_rule"],
        "desc_empty": not bool(task_desc["description"].strip()),
        "skipped": False,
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
            r = process_challenge(d, idx)
            results.append(r)
            status = "OK" if r["n_data_files"] > 0 else "NO_DATA"
            print(f"[{idx+1:>3}/{len(dirs)}] {status:8s} {r['id'][:60]}  "
                  f"files={r['n_data_files']}  rule={r['desc_rule']}")
        except Exception as e:
            print(f"[{idx+1:>3}/{len(dirs)}] ERROR    {d.name}: {e}")
            results.append({"id": d.name, "n_data_files": 0,
                             "desc_rule": "error", "desc_empty": True})

    # ── 统计报告 ──────────────────────────────────
    total = len(results)
    kept   = sum(1 for r in results if not r.get("skipped", True))
    skipped = sum(1 for r in results if r.get("skipped", False))
    sqlite_count = sum(1 for r in results if r.get("use_sqlite", False))
    desc_empty = sum(1 for r in results if r.get("desc_empty", True) and not r.get("skipped", False))
    rule_counts: dict[str, int] = {}
    for r in results:
        if not r.get("skipped", False):
            rule_counts[r["desc_rule"]] = rule_counts.get(r["desc_rule"], 0) + 1

    print(f"\n{'='*60}")
    print(f"总任务数:          {total}")
    print(f"保留任务:          {kept}  (删除无数据任务 {skipped} 个)")
    print(f"SQLite 任务:       {sqlite_count}")
    print(f"描述为空:          {desc_empty} ({desc_empty/max(kept,1):.1%})")
    print(f"\n描述提取规则分布:")
    for rule, cnt in sorted(rule_counts.items(), key=lambda x: -x[1]):
        print(f"  {rule:<40s} {cnt:>4}")

    # 保存汇总
    summary_path = DST_DIR / "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n汇总已保存: {summary_path}")


if __name__ == "__main__":
    main()
