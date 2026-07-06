"""
测试 run_batch_with_limit.py 中的 update_op_counts 和 update_banned。
不调用 LLM，所有 result.json 通过临时文件模拟。
"""

import json
import os
import tempfile
import unittest

from run_batch_with_limit import update_op_counts, update_banned

OP_LIMITS = {
    "B1.异常检测":   0.05,
    "C3.显著性检验": 0.05,
    "C2.相关性":    0.1,
    "B7.排序TopN": 0.4,
    "B6.对比分析": 0.4,
}


def _write_result(output_dir: str, task_name: str, operators: list[str]) -> None:
    task_dir = os.path.join(output_dir, task_name)
    os.makedirs(task_dir, exist_ok=True)
    with open(os.path.join(task_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump({"operators": operators}, f)


class TestUpdateOpCounts(unittest.TestCase):

    def test_basic_increment(self):
        """新完成的任务中出现的受监控算子应被累加。"""
        with tempfile.TemporaryDirectory() as d:
            _write_result(d, "t1", ["B1.异常检测", "F1.过滤筛选"])
            _write_result(d, "t2", ["B1.异常检测", "C2.相关性"])

            counts = {}
            update_op_counts(d, ["t1", "t2"], OP_LIMITS, counts)

            self.assertEqual(counts["B1.异常检测"], 2)
            self.assertEqual(counts["C2.相关性"], 1)
            # F1.过滤筛选 不在 op_limits 里，不应被记录
            self.assertNotIn("F1.过滤筛选", counts)

    def test_incremental_two_batches(self):
        """第二批只累加新任务，不重复计算第一批。"""
        with tempfile.TemporaryDirectory() as d:
            _write_result(d, "t1", ["B1.异常检测"])
            _write_result(d, "t2", ["B1.异常检测"])
            _write_result(d, "t3", ["B1.异常检测"])

            counts = {}
            update_op_counts(d, ["t1", "t2"], OP_LIMITS, counts)
            self.assertEqual(counts["B1.异常检测"], 2)

            # 第二批只加 t3
            update_op_counts(d, ["t3"], OP_LIMITS, counts)
            self.assertEqual(counts["B1.异常检测"], 3)

    def test_duplicate_operators_in_one_task(self):
        """同一个任务中重复出现的算子只计一次任务数。"""
        with tempfile.TemporaryDirectory() as d:
            _write_result(d, "t1", ["B1.异常检测", "B1.异常检测", "B1.异常检测"])

            counts = {}
            update_op_counts(d, ["t1"], OP_LIMITS, counts)
            self.assertEqual(counts["B1.异常检测"], 1)

    def test_missing_result_file_skipped(self):
        """result.json 不存在的任务应被跳过，不抛异常。"""
        with tempfile.TemporaryDirectory() as d:
            counts = {}
            update_op_counts(d, ["nonexistent_task"], OP_LIMITS, counts)
            self.assertEqual(counts, {})

    def test_empty_batch(self):
        """空批次不修改 counts。"""
        with tempfile.TemporaryDirectory() as d:
            counts = {"B1.异常检测": 3}
            update_op_counts(d, [], OP_LIMITS, counts)
            self.assertEqual(counts["B1.异常检测"], 3)

    def test_no_watched_operators(self):
        """任务中的算子全部不在 op_limits 内，counts 不变。"""
        with tempfile.TemporaryDirectory() as d:
            _write_result(d, "t1", ["F1.过滤筛选", "A1.聚合统计"])
            counts = {}
            update_op_counts(d, ["t1"], OP_LIMITS, counts)
            self.assertEqual(counts, {})


class TestUpdateBanned(unittest.TestCase):

    def test_operator_exceeds_limit(self):
        """算子频率超过阈值应被加入禁用列表。"""
        # B1 出现 6/100 = 0.06 > 0.05
        counts = {"B1.异常检测": 6}
        banned, newly = update_banned(counts, OP_LIMITS, 100, [])
        self.assertIn("B1.异常检测", banned)
        self.assertIn("B1.异常检测", newly)

    def test_operator_at_limit_not_banned(self):
        """恰好等于阈值不触发禁用（严格大于才禁）。"""
        # B1 出现 5/100 = 0.05，不超过 0.05
        counts = {"B1.异常检测": 5}
        banned, newly = update_banned(counts, OP_LIMITS, 100, [])
        self.assertNotIn("B1.异常检测", banned)
        self.assertEqual(newly, [])

    def test_already_banned_not_duplicated(self):
        """已在禁用列表中的算子不应再次出现在 newly_banned。"""
        counts = {"B1.异常检测": 10}
        banned, newly = update_banned(counts, OP_LIMITS, 100, ["B1.异常检测"])
        self.assertNotIn("B1.异常检测", newly)
        self.assertEqual(banned.count("B1.异常检测"), 1)

    def test_zero_num_tasks(self):
        """num_tasks=0 时直接返回，不报除零错误。"""
        counts = {"B1.异常检测": 1}
        banned, newly = update_banned(counts, OP_LIMITS, 0, [])
        self.assertEqual(banned, [])
        self.assertEqual(newly, [])

    def test_multiple_operators_mixed(self):
        """部分超限、部分未超限：只禁超限的。"""
        # B1: 10/100=0.10 > 0.05 → 禁
        # C2: 8/100=0.08 <= 0.10 → 不禁
        # B7: 45/100=0.45 > 0.40 → 禁
        counts = {"B1.异常检测": 10, "C2.相关性": 8, "B7.排序TopN": 45}
        banned, newly = update_banned(counts, OP_LIMITS, 100, [])
        self.assertIn("B1.异常检测", banned)
        self.assertIn("B7.排序TopN", banned)
        self.assertNotIn("C2.相关性", banned)
        self.assertEqual(set(newly), {"B1.异常检测", "B7.排序TopN"})

    def test_banned_list_is_sorted(self):
        """返回的禁用列表应有序。"""
        counts = {"B7.排序TopN": 50, "B1.异常检测": 10}
        banned, _ = update_banned(counts, OP_LIMITS, 100, [])
        self.assertEqual(banned, sorted(banned))

    def test_cumulative_ban_across_calls(self):
        """模拟两批：第一批禁 B1，第二批在此基础上再禁 C3。"""
        counts = {"B1.异常检测": 6}
        banned, _ = update_banned(counts, OP_LIMITS, 100, [])
        self.assertIn("B1.异常检测", banned)

        counts["C3.显著性检验"] = 8
        banned, newly = update_banned(counts, OP_LIMITS, 100, banned)
        self.assertIn("B1.异常检测", banned)
        self.assertIn("C3.显著性检验", banned)
        self.assertEqual(newly, ["C3.显著性检验"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
