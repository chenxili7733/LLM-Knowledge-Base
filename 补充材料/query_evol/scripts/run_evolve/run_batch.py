"""
run_batch.py — 批量串行完成决策树提取 + L3→L4 演化。

输入格式（JSONL，每行一条任务）：
    {"id": "task_001", "question": "分析...", "attachments": [{"file_path": "/abs/path/file.csv", "file_type": "csv"}]}

    可选字段：
      "domain"   — 领域标签（如 "电商"），不填则为空
      "rounds"   — 该任务的演化轮数，不填则使用全局 --rounds

输出目录结构：
    <output_dir>/
    ├── run_<timestamp>/
    │   ├── task_001/
    │   │   ├── sample.json    # 初始决策树
    │   │   └── result.json    # 演化结果
    │   ├── task_002/
    │   │   ├── sample.json
    │   │   └── result.json
    │   └── summary.txt

用法：
    python run_batch.py \\
        --input_jsonl path/to/tasks.jsonl \\
        --output_dir  path/to/results \\
        --rounds      3 \\
        --concurrency 8 \\
        [--domain "电商"] \\
        [--model  glm-5]
"""

import argparse
import collections
import json
import logging
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

# ── 导入 run_single ───────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_single import run_full_pipeline, set_debug, set_model  # noqa: E402


# ── 统计 ──────────────────────────────────────────────────────────────────────

def collect_stats(output_dir: str, task_ids: list) -> dict:
    """
    从各任务的 result.json 和 sample.json 中收集统计数据。
    返回：evolution_counts、operators_before、operators_after 三个 Counter。
    """
    evolution_counts  = collections.Counter()
    operators_before  = collections.Counter()
    operators_after   = collections.Counter()

    for task_id in task_ids:
        task_dir    = os.path.join(output_dir, task_id)
        result_path = os.path.join(task_dir, "result.json")
        sample_path = os.path.join(task_dir, "sample.json")

        if not os.path.exists(result_path):
            continue
        with open(result_path, encoding="utf-8") as f:
            result = json.load(f)

        evolution_counts[result.get("evolution_count", 0)] += 1

        if os.path.exists(sample_path):
            with open(sample_path, encoding="utf-8") as f:
                sample = json.load(f)
            for op in sample.get("operators", []):
                operators_before[op] += 1

        for op in result.get("operators", []):
            operators_after[op] += 1

    return {
        "evolution_counts": dict(sorted(evolution_counts.items())),
        "operators_before": dict(operators_before.most_common()),
        "operators_after" : dict(operators_after.most_common()),
    }


def _format_counter(counter: dict, indent: str = "  ") -> list:
    if not counter:
        return [f"{indent}（无数据）"]
    max_key_len = max(len(str(k)) for k in counter)
    return [f"{indent}{str(k):<{max_key_len}}  {v}" for k, v in counter.items()]


# ── 单任务执行 ────────────────────────────────────────────────────────────────

def run_single_task(
    task: dict,
    output_dir: str,
    default_rounds: int,
    default_domain: str,
) -> tuple:
    """
    执行单个任务，返回 (task_id, status, duration)。
    task 字段：id, question, attachments, [domain], [rounds]
    """
    task_id  = task["id"]
    start    = time.time()
    task_out = os.path.join(output_dir, task_id)

    try:
        query      = task["question"]
        data_files = [a["file_path"] for a in task["attachments"]]
        domain     = task.get("domain", default_domain)
        rounds     = task.get("rounds", default_rounds)

        if not query:
            raise ValueError("question 为空")
        if not data_files:
            raise ValueError("attachments 为空")

        run_full_pipeline(
            query      = query,
            data_files = data_files,
            output_dir = task_out,
            domain     = domain,
            n_rounds   = rounds,
            task_name  = task_id,
        )

        duration = time.time() - start
        logging.debug(f"[{task_id}] 完成，耗时 {duration:.2f}s")
        return task_id, "completed", duration

    except Exception as e:
        duration = time.time() - start
        logging.error(f"[{task_id}] 失败：{e}")
        os.makedirs(task_out, exist_ok=True)
        with open(os.path.join(task_out, "error.txt"), "w", encoding="utf-8") as f:
            f.write(str(e))
        return task_id, "failed", duration


# ── 入口 ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="批量串行完成决策树提取 + L3→L4 演化"
    )
    parser.add_argument(
        "-i", "--input_jsonl", required=True,
        help="输入 JSONL 文件，每行含 id / question / attachments"
    )
    parser.add_argument(
        "-o", "--output_dir", required=True,
        help="结果根目录，自动创建带时间戳的子目录"
    )
    parser.add_argument(
        "-r", "--rounds",      type=int, default=3,
        help="默认演化轮数（默认 3，可被任务级 rounds 字段覆盖）"
    )
    parser.add_argument(
        "-c", "--concurrency", type=int, default=8,
        help="并发数（默认 8）"
    )
    parser.add_argument(
        "-d", "--domain",      default="",
        help="默认领域标签（如 '电商'），可被任务级 domain 字段覆盖"
    )
    parser.add_argument(
        "-m", "--model",       default="",
        help="模型名称，不传则使用 run_single.py 中的默认值"
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="调试模式：错误输出到 stdout"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    if args.model:
        set_model(args.model)
        logging.info(f"模型：{args.model}")
    if args.debug:
        set_debug(True)
        logging.info("[调试模式]")

    # ── 读取任务列表 ─────────────────────────────────────────────────────────
    if not os.path.exists(args.input_jsonl):
        logging.error(f"输入文件不存在：{args.input_jsonl}")
        sys.exit(1)

    tasks = []
    with open(args.input_jsonl, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                logging.warning(f"第 {lineno} 行 JSON 解析失败，跳过：{e}")
                continue
            if "id" not in rec or "question" not in rec or "attachments" not in rec:
                logging.warning(f"第 {lineno} 行缺少必要字段 (id/question/attachments)，跳过")
                continue
            tasks.append(rec)

    if not tasks:
        logging.error("输入文件中没有有效任务")
        sys.exit(1)

    # ── 创建带时间戳的输出目录 ────────────────────────────────────────────────
    timestamp  = time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"run_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    logging.info(
        f"发现 {len(tasks)} 个任务，并发数={args.concurrency}，演化轮数={args.rounds}"
    )
    logging.info(f"结果将保存到：{output_dir}")

    # ── 并发执行 ─────────────────────────────────────────────────────────────
    results     = []
    durations   = []
    start_total = time.time()
    pbar        = tqdm(total=len(tasks), desc="进度")

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        future_map = {
            executor.submit(
                run_single_task, task, output_dir, args.rounds, args.domain
            ): task["id"]
            for task in tasks
        }

        for future in as_completed(future_map):
            task_id = future_map[future]
            try:
                name, status, duration = future.result()
                results.append((name, status, duration))
                if status == "completed":
                    durations.append(duration)
            except Exception as exc:
                logging.error(f"任务 {task_id} 异常：{exc}")
                results.append((task_id, "exception", 0))

            pbar.update(1)

    pbar.close()
    total_duration = time.time() - start_total

    # ── 汇总统计 ─────────────────────────────────────────────────────────────
    completed_ids = [name for name, status, _ in results if status == "completed"]
    stats         = collect_stats(output_dir, completed_ids)

    status_list   = [r[1] for r in results]
    avg_dur = sum(durations) / len(durations) if durations else 0
    max_dur = max(durations) if durations else 0
    tp90    = 0
    if durations:
        sorted_d = sorted(durations)
        tp90     = sorted_d[math.ceil(0.9 * len(sorted_d)) - 1]

    summary_lines = [
        "=" * 50,
        "批量演化运行摘要",
        "-" * 50,
        f"输入文件：      {args.input_jsonl}",
        f"输出目录：      {output_dir}",
        f"演化轮数：      {args.rounds}",
        f"并发数：        {args.concurrency}",
        "-" * 50,
        f"总任务数：      {len(tasks)}",
        f"成功：          {status_list.count('completed')}",
        f"失败：          {status_list.count('failed') + status_list.count('exception')}",
        "-" * 50,
        f"总耗时：        {total_duration:.2f}s",
    ]
    if durations:
        summary_lines += [
            f"平均耗时：      {avg_dur:.2f}s",
            f"TP90 耗时：     {tp90:.2f}s",
            f"最长耗时：      {max_dur:.2f}s",
        ]
    summary_lines += [
        "=" * 50,
        "",
        "演化轮数分布（成功轮数: 样本数）：",
        "-" * 50,
    ]
    summary_lines += _format_counter(stats["evolution_counts"])
    summary_lines += ["", "演化前算子分布：", "-" * 50]
    summary_lines += _format_counter(stats["operators_before"])
    summary_lines += ["", "演化后算子分布：", "-" * 50]
    summary_lines += _format_counter(stats["operators_after"])
    summary_lines += ["", "=" * 50, "", "任务详情：", "-" * 50]
    for name, status, duration in sorted(results):
        summary_lines.append(f"  {name}: {status} ({duration:.2f}s)")

    summary_text = "\n".join(summary_lines)
    print("\n" + summary_text)

    summary_path = os.path.join(output_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)
    logging.info(f"摘要已保存到：{summary_path}")


if __name__ == "__main__":
    main()
