# run_tasks

对已初始化的任务目录批量执行 L3→L4 演化循环，将初始样本（query + 决策树）逐步演化为更复杂的分析问题。

## 文件说明

```
run_tasks/
├── run_single.py           # 单任务入口
├── run_batch.py            # 批量运行
└── run_batch_with_limit.py # 批量运行，带算子比例控制
```

## 任务目录约定

每个任务是 `--task_dir` 下的一个子目录，需包含：

```
tasks/
├── task_001/
│   ├── metadata.json   # initialize_tasks 生成的 metadata
│   └── sample.json     # initialize_tasks 生成的初始样本
├── task_002/
│   └── ...
```

## run_single.py — 单任务

```bash
python run_single.py \
    --metadata path/to/metadata.json \
    --sample   path/to/sample.json \
    --output   path/to/result.json \
    --rounds   3 
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--metadata` | 必填 | metadata JSON 文件路径 |
| `--sample` | 必填 | 初始样本 JSON 文件路径 |
| `--output` | 必填 | 输出 JSON 文件路径 |
| `--rounds` | `3` | 演化轮数 |
| `--model` | `glm-5` | 模型名称 |
| `--debug` | `false` | 是否在解析错误时打印llm原始输出 |

## run_batch.py — 批量运行

```bash
python run_batch.py \
    -t path/to/tasks \
    -o path/to/results \
    -r 3 \
    -c 10 \
    -d "电商"
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `-t / --task_dir` | 必填 | 任务根目录 |
| `-o / --output_dir` | 必填 | 结果输出目录 |
| `-r / --rounds` | `3` | 每任务演化轮数 |
| `-c / --concurrency` | `10` | 并发数 |
| `-m / --model` | `glm-5` | 模型名称 |
| `--debug` | `false` | 调试模式 |

## run_batch_with_limit.py — 带算子比例控制的批量运行

在 `run_batch.py` 基础上增加算子频率控制：将任务分批执行，每批结束后统计已演化样本的算子分布，若某算子出现频率超过阈值则将其加入禁用列表，后续批次的 L3 演化不再引入该算子。
- 这里算子频率指使用该算子的任务占全部任务的比例

```bash
python run_batch_with_limit.py \
    -t path/to/tasks \
    -o path/to/results \
    -r 2 \
    -c 10 \
    -b 20 \
    --op-limit "B1.异常检测:0.15,C3.显著性检验:0.1"
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `-t / --task_dir` | 必填 | 任务根目录 |
| `-o / --output_dir` | 必填 | 结果输出目录 |
| `-r / --rounds` | `2` | 每任务演化轮数 |
| `-c / --concurrency` | `10` | 批内并发数 |
| `-b / --batch_size` | `20` | 每批任务数 |
| `-m / --model` | `glm-5` | 模型名称 |
| `--op-limit` | 内置默认值 | 算子上限，格式：`算子:阈值,算子:阈值` |
| `--debug` | `false` | 调试模式 |

内置默认算子上限：

| 算子 | 频率上限 |
|------|----------|
| B1.异常检测 | 0.05 |
| C3.显著性检验 | 0.05 |
| C2.相关性 | 0.10 |
| B7.排序TopN | 0.40 |
| B6.对比分析 | 0.40 |

## 输出结构

批量脚本在 `output_dir` 下按时间戳创建子目录：

```
results/
└── run_20240511_143022/
    ├── task_001/
    │   └── result.json
    ├── task_002/
    │   └── result.json
    ├── summary.txt           # 运行摘要（耗时、成功率、算子分布）
    └── batch_op_log.json     # 各批次算子频率及禁用变化（仅 with_limit 版）
```

**result.json 格式：**
```json
{
  "query": "演化后的最终 query",
  "decision_tree": { ... },
  "operators": ["B1.异常检测", "F1.过滤筛选"],
  "evolution_count": 2,
  "evolution_history": [
    {
      "round": 1,
      "selected_operation": "嵌套-叶节点",
      "query": "...",
      "passed": true
    }
  ]
}
```

## 依赖

需要在 `PATH` 中可访问 `mc` 命令（LLM 调用工具）：

```bash
pip install tqdm json_repair
```
