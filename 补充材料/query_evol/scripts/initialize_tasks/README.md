# initialize_tasks

从 JSONL 数据集中批量提取 metadata，并调用 LLM 为每条数据生成初始样本（query + 决策树 + 算子列表）。

## 文件说明

```
initialize_tasks/
├── pipeline.py            # 主入口
├── metadata_extractor.py  # 从 CSV / XLSX / SQLite 提取 metadata
└── sample_generator.py    # 调用 LLM 生成 sample.json
```
## 用法

```bash
python pipeline.py \
    --input /path/to/dataset.jsonl \
    --output /path/to/output_dir \
    --workers 8
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input` | `sampled_data.jsonl` | 输入 JSONL 文件 |
| `--output` | `data/test` | 输出目录 |
| `--workers` | `8` | 并发线程数 |

## 输入格式

`--input` 指定一个 JSONL 文件，每行一个 JSON 对象，需包含以下字段：

```json
{
  "id": "唯一标识符",
  "question": "原始分析问题",
  "attachments": [
    {
      "file_path": "/path/to/data.csv",
      "file_type": "csv"
    }
  ]
}
```

`file_type` 支持：`csv`、`xlsx`、`xls`、`sqlite`。

## 输出结构

```
<output_dir>/
├── <id_1>/
│   ├── metadata.json   # 提取的数据文件结构信息
│   └── sample.json     # 包含{ query, decision_tree, operators }
├── <id_2>/
│   └── ...
└── ...
```

**metadata.json：**
```json
{
  "description": "该数据集记录了...",
  "columns": [{"name": "col1", "type": "int64", "min": 0, "max": 100}],
  "row_count": 5000,
  "column_count": 12
}
```

**sample.json：**
```json
{
  "query": "找出近30天GMV环比下降超过20%的类目",
  "decision_tree": {
    "description": "根节点",
    "operator": "B1.异常检测",
    "subproblems": []
  },
  "operators": ["B1.异常检测", "F1.过滤筛选"]
}
```

## 配置

脚本通过`mc --code`实现，调用配置在 `sample_generator.py` 顶部：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MODEL` | `"glm-5"` | 调用的模型名称 |
| `RETRIES` | `2` | LLM 调用失败后的重试次数 |
