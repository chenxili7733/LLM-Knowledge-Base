"""
pipeline.py — 主入口

输出目录结构：
  <output_dir>/
  ├── sample_0/
  │   ├── metadata.json        提取的 metadata
  │   └── sample.json          { query, decision_tree, operators }
  ├── sample_1/
  │   └── ...
  └── ...

用法：
  python pipeline.py \\
      --input /path/to/data.jsonl \\
      --output /path/to/output_dir
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

# 确保当前目录在 path 中（方便相对 import）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from metadata_agent import extract_metadata_agent
from sample_generator import generate_sample


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def process_one(record: dict, output_dir: str) -> str:
    id = record["id"]
    sample_dir = os.path.join(output_dir, id)
    os.makedirs(sample_dir, exist_ok=True)

    question = record["question"]
    metadata_path = os.path.join(sample_dir, "metadata.json")

    # ── 1. agent 探索附件，直接写入 metadata.json ─────────────────────────
    file_paths = [
        att["file_path"]
        for att in record.get("attachments", [])
        if att.get("file_path") is not None
    ]

    if not file_paths:
        print(f"  !! [{id}] 无有效附件路径，跳过 metadata 提取")

    meta_text = extract_metadata_agent(file_paths, metadata_path)

    if not meta_text:
        print(f"  !! [{id}] metadata 提取失败或为空，将以空 metadata 继续")

    # ── 2. 调用 LLM 生成 sample.json ─────────────────────────────────────
    sample, desp = generate_sample(question, meta_text)

    sample_path = os.path.join(sample_dir, "sample.json")
    with open(sample_path, "w", encoding="utf-8") as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)

    return id, desp != ""


def run(jsonl_path: str, output_dir: str, workers: int = 8) -> None:
    print(f"加载数据集：{jsonl_path}")
    records = load_jsonl(jsonl_path)
    os.makedirs(output_dir, exist_ok=True)
    print(f"共 {len(records)} 条，并发数 {workers}")

    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_one, r, output_dir): r["id"] for r in records}
        with tqdm(total=len(futures), desc="处理进度") as bar:
            for future in as_completed(futures):
                id = futures[future]
                try:
                    _, success = future.result()
                    if not success:
                        failed += 1
                        tqdm.write(f"  !! [{id}] desp 为空，视为失败")
                except Exception as e:
                    failed += 1
                    tqdm.write(f"  !! [{id}] 异常：{e}")
                bar.set_postfix_str(f"失败: {failed}")
                bar.update(1)

    print(f"\n完成。成功: {len(records) - failed}，失败: {failed}，输出目录：{output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="提取 metadata 并生成 sample.json"
    )
    parser.add_argument(
        "--input",
        default="/Users/lichenxi/query_synthesis/sampled_data.jsonl",
        help="输入 JSONL 文件路径",
    )
    parser.add_argument(
        "--output",
        default="/Users/lichenxi/query_synthesis/data/test",
        help="输出目录（默认 ./test）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="并发线程数（默认 8）",
    )
    args = parser.parse_args()

    run(
        jsonl_path=args.input,
        output_dir=args.output,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
