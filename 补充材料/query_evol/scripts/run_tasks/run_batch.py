"""
run_batch.py — 批量对多个数据文件运行 L3→L4 演化循环。

目录结构约定（每个任务是一个子目录）：
    tasks/
    ├── task_001/
    │   ├── data.csv           # 原始数据文件（供 L4 agent 读取）
    │   ├── metadata.json      # 数据文件的 metadata
    │   └── sample.json        # L1 生成的初始样本
    ├── task_002/
    │   ├── data.csv
    │   ├── metadata.json
    │   └── sample.json
    └── ...

用法：
    python run_batch.py \
        --task_dir path/to/tasks \
        --output_dir path/to/results \
        --rounds 3 \
        --concurrency 4 \
        [--domain "电商"]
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

# 复用 run_single 的核心逻辑
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_single import run_pipeline, set_model


def collect_stats(output_dir: str, tasks: list[tuple[str, str]]) -> dict:
    """从各任务的 result.json 和原始 sample.json 中收集统计数据。
    tasks: list of (task_dir, task_name)
    """
    evolution_counts = collections.Counter()   # 成功演化轮数分布
    operators_before = collections.Counter()   # 演化前算子分布
    operators_after  = collections.Counter()   # 演化后算子分布

    for task_dir, task_name in tasks:
        result_path = os.path.join(output_dir, task_name, "result.json")
        sample_path = os.path.join(task_dir, "sample.json")

        if not os.path.exists(result_path):
            continue
        with open(result_path, encoding="utf-8") as f:
            result = json.load(f)

        # 成功演化轮数
        evolution_counts[result.get("evolution_count", 0)] += 1

        # 演化前算子（从原始 sample.json 读取）
        if os.path.exists(sample_path):
            with open(sample_path, encoding="utf-8") as f:
                initial = json.load(f)
            for op in initial.get("operators", []):
                operators_before[op] += 1

        # 演化后算子
        for op in result.get("operators", []):
            operators_after[op] += 1

    return {
        "evolution_counts": dict(sorted(evolution_counts.items())),
        "operators_before": dict(operators_before.most_common()),
        "operators_after": dict(operators_after.most_common()),
    }


def format_counter(counter: dict, indent: str = "  ") -> list[str]:
    """将 counter dict 格式化为对齐的文本行。"""
    if not counter:
        return [f"{indent}（无数据）"]
    max_key_len = max(len(str(k)) for k in counter)
    return [f"{indent}{str(k):<{max_key_len}}  {v}" for k, v in counter.items()]


def run_single_task(task_dir: str, task_name: str, output_dir: str, rounds: int, domain: str,
                    banned_operators: list[str] = None) -> tuple[str, str, float]:
    """单个任务的执行逻辑，返回 (task_name, status, duration)。"""
    start_time = time.time()
    try:
        metadata_path = os.path.join(task_dir, "metadata.json")
        sample_path = os.path.join(task_dir, "sample.json")

        for path, name in [(metadata_path, "metadata.json"), (sample_path, "sample.json")]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{name} 不存在：{path}")

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        with open(sample_path, "r", encoding="utf-8") as f:
            initial_sample = json.load(f)

        result = run_pipeline(
            initial_sample=initial_sample,
            metadata=metadata,
            domain=domain,
            n_rounds=rounds,
            task_name=task_name,
            banned_operators=banned_operators,
        )

        # 保存结果
        task_output_dir = os.path.join(output_dir, task_name)
        os.makedirs(task_output_dir, exist_ok=True)
        output_path = os.path.join(task_output_dir, "result.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        duration = time.time() - start_time
        logging.debug(f"[{task_name}] 完成，耗时 {duration:.2f}s，输出：{output_path}")
        return task_name, "completed", duration

    except Exception as e:
        duration = time.time() - start_time
        logging.error(f"[{task_name}] 失败：{e}")
        # 记录错误信息
        task_output_dir = os.path.join(output_dir, task_name)
        os.makedirs(task_output_dir, exist_ok=True)
        with open(os.path.join(task_output_dir, "error.txt"), "w", encoding="utf-8") as f:
            f.write(str(e))
        return task_name, "failed", duration


def main():
    parser = argparse.ArgumentParser(description="批量运行 L3→L4 演化循环")
    parser.add_argument("-t", "--task_dir", required=True, help="任务根目录，每个子目录为一个任务")
    parser.add_argument("-o", "--output_dir", required=True, help="结果输出目录")
    parser.add_argument("-r", "--rounds", type=int, default=3, help="每个任务的演化轮数（默认 3）")
    parser.add_argument("-c", "--concurrency", type=int, default=10, help="并发数（默认 10）")
    parser.add_argument("-d", "--domain", default="", help="领域标签（如 '电商')")
    parser.add_argument("-m", "--model", default="", help="模型名称，不传则使用 run_single.py 中的默认值")
    parser.add_argument("--debug", action="store_true", help="调试模式：不重试，失败的 LLM 原始输出打印到 stdout")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    if args.model:
        set_model(args.model)
        logging.info(f"模型：{args.model}")

    if args.debug:
        from run_single import set_debug
        set_debug(True)
        logging.info("[调试模式] 不重试，错误输出到 stdout")

    if not os.path.exists(args.task_dir):
        logging.error(f"任务目录不存在：{args.task_dir}")
        sys.exit(1)

    # 发现所有任务子目录
    tasks = []
    for item in sorted(os.listdir(args.task_dir)):
        item_path = os.path.join(args.task_dir, item)
        if os.path.isdir(item_path):
            tasks.append((item_path, item))

    if not tasks:
        logging.error(f"未找到任何任务子目录：{args.task_dir}")
        sys.exit(1)

    # 创建带时间戳的输出目录
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"run_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    logging.info(f"发现 {len(tasks)} 个任务，并发数={args.concurrency}，演化轮数={args.rounds}")
    logging.info(f"结果将保存到：{output_dir}")

    results = []
    durations = []
    start_time_total = time.time()

    pbar = tqdm(total=len(tasks), desc="进度")

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        future_to_task = {
            executor.submit(run_single_task, task_path, task_name, output_dir, args.rounds, args.domain): task_name
            for task_path, task_name in tasks
        }

        for future in as_completed(future_to_task):
            task_name = future_to_task[future]
            try:
                name, status, duration = future.result()
                results.append((name, status, duration))
                if status == "completed":
                    durations.append(duration)
            except Exception as exc:
                logging.error(f"任务 {task_name} 异常：{exc}")
                results.append((task_name, "exception", 0))

            if pbar:
                pbar.update(1)
            else:
                print(f"进度：{len(results)}/{len(tasks)}")

    if pbar:
        pbar.close()

    total_duration = time.time() - start_time_total
    status_list = [r[1] for r in results]

    # 收集演化统计
    completed_tasks = [(td, tn) for td, tn in tasks if any(r[0] == tn and r[1] == "completed" for r in results)]
    stats = collect_stats(output_dir, completed_tasks)

    # 计算统计指标
    avg_duration = sum(durations) / len(durations) if durations else 0
    max_duration = max(durations) if durations else 0
    tp90_duration = 0
    if durations:
        sorted_durations = sorted(durations)
        index = math.ceil(0.9 * len(sorted_durations)) - 1
        tp90_duration = sorted_durations[index]

    summary_lines = [
        "=" * 50,
        "批量演化运行摘要",
        "-" * 50,
        f"任务目录：      {args.task_dir}",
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
            f"平均耗时：      {avg_duration:.2f}s",
            f"TP90 耗时：     {tp90_duration:.2f}s",
            f"最长耗时：      {max_duration:.2f}s",
        ]
    summary_lines += [
        "=" * 50,
        "",
        "演化轮数分布（成功轮数: 样本数）：",
        "-" * 50,
    ]
    summary_lines += format_counter(stats["evolution_counts"])

    summary_lines += [
        "",
        "演化前算子分布：",
        "-" * 50,
    ]
    summary_lines += format_counter(stats["operators_before"])

    summary_lines += [
        "",
        "演化后算子分布：",
        "-" * 50,
    ]
    summary_lines += format_counter(stats["operators_after"])

    summary_lines += [
        "",
        "=" * 50,
        "",
        "任务详情：",
        "-" * 50,
    ]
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
