"""
build_pipeline_input.py — 第一步：从 tb_task_paths_with_id.jsonl 构建 pipeline 输入

对每条记录，列举 tb_task_path 目录，过滤掉任务框架文件，
将剩余的数据文件（或子目录中的数据文件）整理为 pipeline.py 所需的 JSONL 格式：
    { "id", "question", "dataset", "tb_task_path",
      "attachments": [{"file_path", "file_type"}] }

文件发现策略（通用，不依赖 dataset 类型）：
─────────────────────────────────────────────────────────────
1. 列举 tb_task_path/ 的直接子项
2. 过滤掉固定的任务框架文件/目录：
       Dockerfile  docker-compose.yaml  run-tests.sh
       solution.sh  task.yaml  tests/
3. 剩余子项分两类处理：
   · 文件：扩展名在 DATA_EXTENSIONS 中 → 直接作为附件
   · 目录（如 data/）：列举其中的文件，全部作为附件
─────────────────────────────────────────────────────────────

用法（在有 tb_task_path 访问权限的机器上运行）：
    python build_pipeline_input.py \\
        --input  /path/to/tb_task_paths_with_id.jsonl \\
        --output /path/to/pipeline_input.jsonl
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# ──────────────────────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────────────────────

# 任务框架文件/目录，不是数据，过滤掉
FRAMEWORK_NAMES = {
    "Dockerfile",
    "docker-compose.yaml",
    "run-tests.sh",
    "solution.sh",
    "task.yaml",
    "tests",
}

# 认可的数据文件扩展名
DATA_EXTENSIONS = {
    ".xlsx", ".xls", ".csv", ".json", ".txt",
    ".zip", ".sqlite", ".yxdb", ".tflx",
}


# ──────────────────────────────────────────────────────────────
# 核心：文件发现
# ──────────────────────────────────────────────────────────────

def file_type(path: str) -> str:
    return Path(path).suffix.lstrip(".").lower() or "unknown"


def find_data_files(tb_task_path: str) -> list[dict]:
    """
    列举 tb_task_path，过滤框架文件，返回数据附件列表。
    路径不可达（远端）时返回空列表，由调用方输出占位。
    """
    if not os.path.isdir(tb_task_path):
        return []

    attachments: list[dict] = []

    for name in sorted(os.listdir(tb_task_path)):
        if name.startswith(".") or name in FRAMEWORK_NAMES:
            continue

        full = os.path.join(tb_task_path, name)

        if os.path.isfile(full):
            # 直接数据文件
            if Path(name).suffix.lower() in DATA_EXTENSIONS:
                attachments.append({"file_path": full, "file_type": file_type(full)})

        elif os.path.isdir(full):
            # 子目录（如 data/）：列举其中的数据文件（一层，不递归）
            for sub in sorted(os.listdir(full)):
                if sub.startswith("."):
                    continue
                sub_full = os.path.join(full, sub)
                if os.path.isfile(sub_full) and Path(sub).suffix.lower() in DATA_EXTENSIONS:
                    attachments.append({"file_path": sub_full, "file_type": file_type(sub_full)})

    return attachments


# ──────────────────────────────────────────────────────────────
# question 清洗
# ──────────────────────────────────────────────────────────────

def strip_constraints(query: str) -> str:
    """去掉 query 末尾的 \\nConstraints: ... 部分，保留纯业务问题文本。"""
    idx = query.find("\nConstraints:")
    return query[:idx].strip() if idx != -1 else query.strip()


# ──────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────

def build_record(raw: dict) -> dict:
    query = raw.get("query", "")
    tb_task_path = raw.get("tb_task_path", "")
    attachments = find_data_files(tb_task_path)
    return {
        "id": raw["id"],
        "question": strip_constraints(query),
        "dataset": raw.get("dataset", ""),
        "tb_task_path": tb_task_path,
        "attachments": attachments,
    }


def run(input_path: str, output_path: str, workers: int = 16) -> None:
    with open(input_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    print(f"共 {len(records)} 条，并发数 {workers}，开始处理…")

    # executor.map 保持输入顺序，适合写入有序 JSONL
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(build_record, records))

    no_attach = 0
    with open(output_path, "w", encoding="utf-8") as fout:
        for rec, raw in zip(results, records):
            if not rec["attachments"]:
                no_attach += 1
                rec["attachments"] = [
                    {"file_path": None, "file_type": None,
                     "_hint": f"{raw.get('tb_task_path', '')}  (路径不可达或目录为空)"}
                ]
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total = len(records)
    print(f"完成。总计 {total} 条")
    print(f"  附件为空（路径不可达）: {no_attach} ")
    print(f"  正常提取附件:          {total - no_attach}")
    print(f"输出: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="构建 pipeline.py 输入文件")
    parser.add_argument("--input",   required=True, help="tb_task_paths_with_id.jsonl 路径")
    parser.add_argument("--output",  required=True, help="输出 pipeline_input.jsonl 路径")
    parser.add_argument("--workers", type=int, default=16, help="并发线程数（默认 16）")
    args = parser.parse_args()
    run(args.input, args.output, args.workers)


if __name__ == "__main__":
    main()
