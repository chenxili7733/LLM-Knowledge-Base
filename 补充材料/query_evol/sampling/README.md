# sampling

从多个数据源目录中贪心采样，使结果集尽可能逼近目标分布。

## 文件

| 文件 | 说明 |
|------|------|
| `sample.py` | 主采样脚本，执行贪心采样并输出 JSONL |
| `stats.py` | 决策树结构统计工具，可独立运行 |

## 采样目标

采样同时优化三个分布，权重随进度动态调整：

- **算子分布**（operator）：每个问题中包含各算子的比例，权重 α 从 0.7 线性衰减至 0.3
- **节点数分布**（node-count bin）：决策树节点数落在三个区间 [1-3] / [4-6] / [7+] 的比例，权重 β = 1 − α − γ
- **领域分布**（domain）：电商/游戏/金融等行业领域的比例，权重 γ 固定为 0.1

每步贪心选择使综合得分最大的候选样本。

## 用法

```bash
# 运行采样，结果写入 `OUTPUT_PATH`
python sampling/sample.py
```

## 配置（sample.py 顶部）

| 变量 | 说明 |
|------|------|
| `DATA_DIRS` | 输入数据目录列表，每个子目录下应有 `sample.json` |
| `SOURCE_JSONL` | 原始记录文件，含 `id`、`domain` 等字段 |
| `OUTPUT_PATH` | 输出 JSONL 路径 |
| `K` | 采样数量，默认 1000 |
| `TARGET_OP` | 目标算子分布（算子名 → 目标比例） |
| `TARGET_BIN` | 目标节点数区间分布 |
| `TARGET_DOMAIN` | 目标领域分布 |

## 数据格式

输入：每个样本目录下的 `sample.json` 须包含 `decision_tree` 字段（树形结构，节点含 `operator` 和 `subproblems`）。

输出：从 `SOURCE_JSONL` 取原始字段，附加 `source`（来源目录名）字段后写入 JSONL。
