"""
metadata_extractor.py

从 CSV / XLSX / SQLite / ZIP / TXT 文件中提取结构化 metadata，包含以下 4 项：
  description    - 文件描述（预留空字符串）
  columns        - 列名及类型列表 [{"name": ..., "type": ...}]
  row_count      - 总行数
  column_count   - 总列数

BLOB/binary 列会被自动过滤，不写入 metadata。

SQLite 文件：以上字段按表名分组，存放在 "tables" 键下。
多 Sheet XLSX：以上字段按 sheet 名分组，存放在 "sheets" 键下。
ZIP 文件：解压后对内部数据文件递归提取，存放在 "zip_contents" 键下。
TXT 文件：记录总行数与前若干行预览，存放在 "preview" 键下。
不支持格式（.tflx/.yxdb 等）：降级为文件名 + 大小，不抛异常。
"""

import math
import os
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

MAX_ROWS = 50_000     # 每个表/文件最多读取行数

# pandas dtype 前缀中视为二进制/不可用的类型
_BINARY_DTYPES = ("object",)  # bytes 列在 pandas 里是 object，需额外检查


def _safe(value):
    """将 numpy/pandas 标量转为 JSON 可序列化的 Python 原生类型。"""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        import numpy as np
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
    except ImportError:
        pass
    return value


def _is_binary_series(series: pd.Series) -> bool:
    """判断列是否为二进制数据（bytes 类型）。"""
    if series.dtype != object:
        return False
    sample = series.dropna().head(5)
    return len(sample) > 0 and all(isinstance(v, (bytes, bytearray)) for v in sample)


def _column_metadata(df: pd.DataFrame) -> dict:
    """从 DataFrame 提取列名、类型，过滤 binary 列；数值列附带 min/max。"""
    columns = []
    for col in df.columns:
        series = df[col]
        if _is_binary_series(series):
            continue
        entry = {"name": col, "type": str(series.dtype)}
        if pd.api.types.is_numeric_dtype(series):
            entry["min"] = _safe(series.min())
            entry["max"] = _safe(series.max())
        columns.append(entry)

    return {
        "columns": columns,
        "row_count": len(df),
        "column_count": len(columns),
    }


def _extract_csv(path: str) -> dict:
    try:
        df = pd.read_csv(path, nrows=MAX_ROWS, low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(path, nrows=MAX_ROWS, low_memory=False, encoding="latin-1")
    meta = _column_metadata(df)
    meta["description"] = ""
    return meta


def _extract_xlsx(path: str) -> dict:
    xl = pd.ExcelFile(path)
    sheets = xl.sheet_names
    if len(sheets) == 1:
        df = xl.parse(sheets[0], nrows=MAX_ROWS)
        meta = _column_metadata(df)
        meta["description"] = ""
        meta["sheet"] = sheets[0]
        return meta
    else:
        sheets_meta = {}
        for name in sheets:
            try:
                df = xl.parse(name, nrows=MAX_ROWS)
                sheets_meta[name] = _column_metadata(df)
            except Exception as e:
                sheets_meta[name] = {"error": str(e)}
        return {"description": "", "sheets": sheets_meta}


def _extract_sqlite(path: str) -> dict:
    conn = sqlite3.connect(path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        table_names = [r[0] for r in cur.fetchall()]
        tables_meta = {}
        for table in table_names:
            try:
                # 用 PRAGMA 获取列信息，避免读取全量数据
                cur.execute(f'PRAGMA table_info("{table}")')
                pragma_cols = cur.fetchall()  # (cid, name, type, notnull, dflt, pk)

                _BLOB_TYPES = {"BLOB", "BINARY", "VARBINARY", "IMAGE"}
                _NUMERIC_TYPES = {"INTEGER", "INT", "REAL", "FLOAT", "DOUBLE",
                                  "NUMERIC", "DECIMAL", "BIGINT", "SMALLINT", "TINYINT"}

                valid_cols = [
                    (row[1], row[2])
                    for row in pragma_cols
                    if row[2].upper() not in _BLOB_TYPES
                ]
                numeric_cols = [
                    name for name, typ in valid_cols
                    if typ.upper().split("(")[0] in _NUMERIC_TYPES
                ]

                # 一次查询取所有数值列的 min/max
                ranges = {}
                if numeric_cols:
                    agg_exprs = ", ".join(
                        f'MIN("{c}"), MAX("{c}")' for c in numeric_cols
                    )
                    cur.execute(f'SELECT {agg_exprs} FROM "{table}"')
                    row = cur.fetchone()
                    for i, col_name in enumerate(numeric_cols):
                        ranges[col_name] = (row[i * 2], row[i * 2 + 1])

                columns = []
                for name, typ in valid_cols:
                    entry = {"name": name, "type": typ}
                    if name in ranges:
                        entry["min"], entry["max"] = ranges[name]
                    columns.append(entry)

                cur.execute(f'SELECT COUNT(*) FROM "{table}"')
                row_count = cur.fetchone()[0]

                tables_meta[table] = {
                    "columns": columns,
                    "row_count": row_count,
                    "column_count": len(columns),
                }
            except Exception as e:
                tables_meta[table] = {"error": str(e)}
        return {"description": "", "tables": tables_meta}
    finally:
        conn.close()


# ── ZIP 内部允许递归解析的扩展名 ─────────────────────────────────────────────
_ZIP_PARSEABLE = {".csv", ".xlsx", ".xls", ".txt", ".sqlite"}


def _extract_zip(path: str) -> dict:
    """
    解压 ZIP，对内部每个可解析文件调用对应提取函数。
    内部文件的 metadata 以文件名为 key 存放在 "zip_contents" 字典中。
    """
    contents: dict = {}
    with zipfile.ZipFile(path, "r") as zf:
        entries = [
            name for name in zf.namelist()
            if not name.startswith("__MACOSX")
            and not name.endswith("/")
            and Path(name).suffix.lower() in _ZIP_PARSEABLE
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for name in entries:
                zf.extract(name, tmpdir)
                inner_path = os.path.join(tmpdir, name)
                try:
                    contents[name] = extract_metadata(inner_path)
                except Exception as e:
                    contents[name] = {"error": str(e)}

    # 如果 zip 内没有可解析文件，记录所有条目名称作为参考
    if not contents:
        with zipfile.ZipFile(path, "r") as zf:
            all_names = [n for n in zf.namelist() if not n.endswith("/")]
        contents = {"_all_entries": all_names}

    return {"description": "", "zip_contents": contents}


_TXT_PREVIEW_LINES = 30   # 预览行数


def _extract_txt(path: str) -> dict:
    """
    读取纯文本文件：统计总行数，保留前 _TXT_PREVIEW_LINES 行作为预览。
    """
    encodings = ["utf-8", "utf-8-sig", "gbk", "latin-1"]
    for enc in encodings:
        try:
            preview_lines = []
            total = 0
            with open(path, encoding=enc) as f:
                for line in f:
                    total += 1
                    if len(preview_lines) < _TXT_PREVIEW_LINES:
                        preview_lines.append(line.rstrip("\n"))
            return {
                "description": "",
                "row_count": total,
                "preview": "\n".join(preview_lines),
            }
        except (UnicodeDecodeError, LookupError):
            continue
    raise ValueError(f"无法以任何常用编码读取文件：{path}")


def extract_metadata(file_path: str) -> dict:
    """
    从数据文件提取 metadata，根据扩展名自动选择解析方式。

    支持：.csv  .xlsx  .xls  .sqlite  .zip  .txt
    其他格式：返回文件名、扩展名、大小，不抛异常。
    """
    if file_path is None:
        raise ValueError("file_path 为 None，无法提取 metadata")
    ext = Path(file_path).suffix.lower().lstrip(".")
    if ext == "csv":
        return _extract_csv(file_path)
    elif ext in ("xlsx", "xls"):
        return _extract_xlsx(file_path)
    elif ext == "sqlite":
        return _extract_sqlite(file_path)
    elif ext == "zip":
        return _extract_zip(file_path)
    elif ext == "txt":
        return _extract_txt(file_path)
    else:
        return {
            "description"    : "",
            "file_name"      : os.path.basename(file_path),
            "format"         : Path(file_path).suffix,
            "file_size_bytes": os.path.getsize(file_path),
        }


def metadata_to_text(meta: dict, file_type: str) -> str:
    """
    将 metadata dict 渲染为适合放入 LLM prompt 的文本块。
    description 字段：非空时作为已知描述输出，空时提示 LLM 需要生成。
    """
    lines = []

    def render_table(m: dict, prefix: str = "") -> None:
        cols = m.get("columns", [])
        col_parts = []
        for c in cols:
            s = f"{c['name']}({c['type']})"
            if "min" in c and "max" in c:
                s += f"[{c['min']}~{c['max']}]"
            col_parts.append(s)
        lines.append(f"{prefix}列：{', '.join(col_parts)}")
        lines.append(f"{prefix}行数：{m.get('row_count')} 行")

    # ── 按格式分支渲染 ───────────────────────────────────────────────────────
    if file_type == "sqlite":
        for tname, tm in meta.get("tables", {}).items():
            lines.append(f"\n[表: {tname}]")
            render_table(tm, prefix="  ")

    elif file_type in ("xlsx", "xls"):
        sheets = meta.get("sheets")
        if sheets:
            for sname, sm in sheets.items():
                lines.append(f"\n[Sheet: {sname}]")
                render_table(sm, prefix="  ")
        else:
            render_table(meta)

    elif file_type == "zip":
        contents = meta.get("zip_contents", {})
        all_entries = contents.get("_all_entries")
        if all_entries:
            lines.append(f"ZIP 内含 {len(all_entries)} 个条目（均为不可解析格式）：")
            lines.append(", ".join(all_entries[:20]))
        else:
            for inner_name, inner_meta in contents.items():
                lines.append(f"\n[ZIP内文件: {inner_name}]")
                if "error" in inner_meta:
                    lines.append(f"  解析失败：{inner_meta['error']}")
                else:
                    inner_type = Path(inner_name).suffix.lower().lstrip(".")
                    # 递归渲染内部文件（不追加 description，避免重复）
                    inner_text = metadata_to_text(
                        {k: v for k, v in inner_meta.items() if k != "description"},
                        inner_type,
                    )
                    for l in inner_text.splitlines():
                        lines.append("  " + l)

    elif file_type == "txt":
        lines.append(f"文件类型：纯文本")
        lines.append(f"总行数：{meta.get('row_count')} 行")
        preview = meta.get("preview", "")
        if preview:
            lines.append(f"前 {_TXT_PREVIEW_LINES} 行预览：")
            lines.append(preview)

    elif "format" in meta:
        # 不支持的格式：仅输出文件基本信息
        lines.append("文件名：" + meta.get("file_name", ""))
        lines.append("格式：" + meta.get("format", ""))
        lines.append("文件大小：" + str(meta.get("file_size_bytes", 0)) + " 字节")

    else:
        # csv 及其他表格格式
        render_table(meta)

    desc = meta.get("description", "").strip()
    if desc:
        lines.append(f"数据文件描述：{desc}")

    return "\n".join(lines)
