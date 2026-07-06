"""
run_batch_with_limit.py — 带动态禁用算子调控的批量演化脚本。

在 run_batch.py 的基础上增加以下逻辑：
- 将所有任务分批执行（默认每批 20 个）
- 每批完成后统计已演化样本的算子分布
- 若某算子的每任务出现频率超过阈值，将其加入禁用列表
- 禁用列表通过 L3 prompt 的 {banned_operators} 占位符注入到下一批任务

用法：
    python run_batch_with_limit.py \
        -t path/to/tasks \
        -o path/to/results \
        [-r 2] [-c 10] [-b 20] [-m model_name] \
        [--op-limit B1.异常检测:0.15,C3.显著性检验:0.1]
"""

import argparse
import json
import logging
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_single import set_model, set_debug
from run_batch import collect_stats, format_counter, run_single_task

# ── 默认算子上限（每任务出现频率，超过则禁用） ──────────────────────────────────
DEFAULT_OP_LIMITS: dict[str, float] = {
    "B1.异常检测":   0.05,
    "C3.显著性检验": 0.05,
    "C2.相关性":    0.1,
    "B7.排序TopN": 0.4,
    "B6.对比分析": 0.4
}


def update_op_counts(output_dir: str, new_task_names: list[str],
                     op_limits: dict[str, float],
                     op_task_count: dict[str, int]) -> None:
    """将本批新完成的任务中受监控算子的任务数累加到 op_task_count（原地修改）。"""
    watched = set(op_limits)
    for task_name in new_task_names:
        path = os.path.join(output_dir, task_name, "result.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        for op in set(d.get("operators", [])) & watched:
            op_task_count[op] = op_task_count.get(op, 0) + 1


def update_banned(op_task_count: dict[str, int], op_limits: dict[str, float],
                  num_tasks: int, current_banned: list[str]) -> tuple[list[str], list[str]]:
    """根据当前算子任务数和上限，返回新的禁用列表及本批新增的禁用算子。"""
    newly_banned = []
    banned_set = set(current_banned)
    if num_tasks == 0:
        return sorted(banned_set), newly_banned
    for op, limit in op_limits.items():
        if op not in banned_set and op_task_count.get(op, 0) / num_tasks > limit:
            newly_banned.append(op)
            banned_set.add(op)
    return sorted(banned_set), newly_banned


def main():
    parser = argparse.ArgumentParser(description="带动态禁用算子调控的批量演化")
    parser.add_argument("-t", "--task_dir",    required=True, help="任务根目录")
    parser.add_argument("-o", "--output_dir",  required=True, help="结果输出目录")
    parser.add_argument("-r", "--rounds",      type=int, default=2,  help="演化轮数（默认 2）")
    parser.add_argument("-c", "--concurrency", type=int, default=10, help="并发数（默认 10）")
    parser.add_argument("-b", "--batch_size",  type=int, default=20, help="每批任务数（默认 20）")
    parser.add_argument("-d", "--domain",      default="", help="领域标签")
    parser.add_argument("-m", "--model",       default="", help="模型名称")
    parser.add_argument(
        "--op-limit", default="",
        help="算子上限，格式：算子1:阈值1,算子2:阈值2，如 B1.异常检测:0.15,C3.显著性检验:0.1"
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    if args.model:
        set_model(args.model)
        logging.info(f"模型：{args.model}")
    if args.debug:
        set_debug(True)
        logging.info("[调试模式]")

    op_limits = dict(DEFAULT_OP_LIMITS)
    if args.op_limit:
        for item in args.op_limit.split(","):
            op, limit = item.strip().split(":")
            op_limits[op.strip()] = float(limit.strip())
    logging.info(f"算子上限配置：{op_limits}")

    if not os.path.exists(args.task_dir):
        logging.error(f"任务目录不存在：{args.task_dir}")
        sys.exit(1)

    tasks = [(os.path.join(args.task_dir, item), item)
             for item in sorted(os.listdir(args.task_dir))
             if os.path.isdir(os.path.join(args.task_dir, item))]
    if not tasks:
        logging.error(f"未找到任何任务子目录：{args.task_dir}")
        sys.exit(1)
    random.shuffle(tasks)
    num_tasks = len(tasks)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"run_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    logging.info(f"发现 {len(tasks)} 个任务，批大小={args.batch_size}，并发数={args.concurrency}")
    logging.info(f"结果将保存到：{output_dir}")

    batches = [tasks[i:i+args.batch_size] for i in range(0, len(tasks), args.batch_size)]

    all_results: list[tuple[str, str, float]] = []
    all_durations: list[float] = []
    banned_operators: list[str] = []
    completed_task_names: list[str] = []
    op_task_count: dict[str, int] = {}
    batch_log: list[dict] = []

    pbar = tqdm(total=len(tasks), desc="进度")

    for batch_idx, batch in enumerate(batches):
        logging.info(
            f"--- 第 {batch_idx+1}/{len(batches)} 批，任务数={len(batch)}，"
            f"当前禁用算子={banned_operators or '无'} ---"
        )

        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            future_to_task = {
                executor.submit(
                    run_single_task,
                    task_path, task_name, output_dir,
                    args.rounds, args.domain,
                    list(banned_operators),  # 传副本避免并发修改
                ): task_name
                for task_path, task_name in batch
            }
            batch_completed: list[str] = []
            for future in as_completed(future_to_task):
                task_name = future_to_task[future]
                try:
                    name, status, duration = future.result()
                    all_results.append((name, status, duration))
                    if status == "completed":
                        all_durations.append(duration)
                        completed_task_names.append(name)
                        batch_completed.append(name)
                except Exception as exc:
                    logging.error(f"任务 {task_name} 异常：{exc}")
                    all_results.append((task_name, "exception", 0))
                pbar.update(1)

        # 批次完成后增量更新算子计数，再判断禁用
        update_op_counts(output_dir, batch_completed, op_limits, op_task_count)
        banned_operators, newly_banned = update_banned(op_task_count, op_limits, num_tasks, banned_operators)
        op_rates = {op: round(cnt / num_tasks, 3) for op, cnt in sorted(op_task_count.items(), key=lambda x: -x[1])}
        batch_log.append({
            "batch": batch_idx + 1,
            "completed_so_far": len(completed_task_names),
            "op_rates": op_rates,
            "banned_operators": list(banned_operators),
            "newly_banned": newly_banned,
        })
        if newly_banned:
            logging.info(f"第{batch_idx+1}批后新增禁用：{newly_banned}，当前禁用列表：{banned_operators}")
        else:
            logging.info(f"第{batch_idx+1}批后无新增禁用算子")

    pbar.close()

    # ── 汇总统计 ──────────────────────────────────────────────────────────────
    total_duration = sum(d for _, _, d in all_results)
    status_list = [r[1] for r in all_results]
    avg_duration = sum(all_durations) / len(all_durations) if all_durations else 0
    max_duration = max(all_durations) if all_durations else 0
    tp90_duration = 0
    if all_durations:
        sd = sorted(all_durations)
        tp90_duration = sd[math.ceil(0.9 * len(sd)) - 1]

    completed_tasks = [(td, tn) for td, tn in tasks
                       if any(r[0] == tn and r[1] == "completed" for r in all_results)]
    stats = collect_stats(output_dir, completed_tasks)

    summary_lines = [
        "=" * 55,
        "批量演化运行摘要（自适应禁用算子版）",
        "-" * 55,
        f"任务目录：      {args.task_dir}",
        f"输出目录：      {output_dir}",
        f"演化轮数：      {args.rounds}",
        f"批大小：        {args.batch_size}",
        f"并发数：        {args.concurrency}",
        f"算子上限：      {op_limits}",
        "-" * 55,
        f"总任务数：      {len(tasks)}",
        f"成功：          {status_list.count('completed')}",
        f"失败：          {status_list.count('failed') + status_list.count('exception')}",
        "-" * 55,
        f"总耗时：        {total_duration:.2f}s",
    ]
    if all_durations:
        summary_lines += [
            f"平均耗时：      {avg_duration:.2f}s",
            f"TP90 耗时：     {tp90_duration:.2f}s",
            f"最长耗时：      {max_duration:.2f}s",
        ]
    summary_lines += ["=" * 55, "", "演化轮数分布（成功轮数: 样本数）：", "-" * 55]
    summary_lines += format_counter(stats["evolution_counts"])
    summary_lines += ["", "演化前算子分布：", "-" * 55]
    summary_lines += format_counter(stats["operators_before"])
    summary_lines += ["", "演化后算子分布：", "-" * 55]
    summary_lines += format_counter(stats["operators_after"])
    summary_lines += ["", "=" * 55, "", "各批禁用算子变化：", "-" * 55]
    for entry in batch_log:
        summary_lines.append(
            f"  第{entry['batch']:2d}批（已完成{entry['completed_so_far']}个）"
            f"  新增禁用: {entry['newly_banned'] or '无'}"
            f"  当前禁用: {entry['banned_operators'] or '无'}"
        )
    summary_lines += ["", "=" * 55, "", "任务详情：", "-" * 55]
    for name, status, duration in sorted(all_results):
        summary_lines.append(f"  {name}: {status} ({duration:.2f}s)")

    summary_text = "\n".join(summary_lines)
    print("\n" + summary_text)

    summary_path = os.path.join(output_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    batch_log_path = os.path.join(output_dir, "batch_op_log.json")
    with open(batch_log_path, "w", encoding="utf-8") as f:
        json.dump(batch_log, f, ensure_ascii=False, indent=2)

    logging.info(f"摘要已保存到：{summary_path}")
    logging.info(f"批次算子日志：{batch_log_path}")


if __name__ == "__main__":
    main()
