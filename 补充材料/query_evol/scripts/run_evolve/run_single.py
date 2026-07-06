"""
run_single.py — 串行完成决策树提取 + L3→L4 演化，从原始 query 和数据文件开始。

流程：
  1. 用 metadata_extractor 提取各数据文件的结构化元数据，拼接为 meta_text
  2. 调用 sample_generator.generate_sample 生成初始决策树（sample.json）
  3. 运行 L3→L4 演化循环，每轮将 meta_text 注入 L3/L4 prompt（result.json）

输出目录下：
  sample.json  — 原始决策树（L1 阶段）
  result.json  — 最终演化结果

用法：
    python run_single.py \\
        --query "分析近30天各类目GMV变化趋势" \\
        --data_files /path/to/file1.csv /path/to/file2.xlsx \\
        --output_dir /path/to/output/task_001 \\
        [--domain "电商"] \\
        [--rounds 3] \\
        [--task_name task_001] \\
        [--model glm-4-plus]
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime

from openai import OpenAI

# ── 路径设置 ─────────────────────────────────────────────────────────────────
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
_INIT_DIR    = os.path.join(_SCRIPT_DIR, "..", "initialize_tasks")

sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, _INIT_DIR)

from sample_generator import generate_sample               # noqa: E402
from metadata_extractor import extract_metadata, metadata_to_text  # noqa: E402

# ── 配置 ─────────────────────────────────────────────────────────────────────
MODEL              = "glm-5.2"
L3_PROMPT_PATH     = os.path.join(_PROJECT_DIR, "prompts", "L3_evolution.md")
L4_PROMPT_PATH     = os.path.join(_PROJECT_DIR, "prompts", "L4_validation.md")
L4_PROMPT_PATH_V2  = os.path.join(_PROJECT_DIR, "prompts", "L4_validation_v2.md")
L4_RETRY           = 1   # 每轮 L4 失败后 L3 重试次数
L3_RETRY           = 2   # 每轮 L3 JSON 解析失败后的重试次数

_debug_mode = True

def _normalize_base_url(url):
    """去掉环境变量中多余的 /chat/completions 后缀，OpenAI SDK 会自动追加。"""
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    return url

_client = OpenAI(
    api_key  = os.environ.get("OPENAI_API_KEY", ""),
    base_url = _normalize_base_url(os.environ.get("OPENAI_BASE_URL", "")),
)


def set_debug(enabled):
    global _debug_mode
    _debug_mode = enabled


def set_model(model):
    global MODEL
    MODEL = model


# ── LLM 工具函数 ──────────────────────────────────────────────────────────────

def _fix_json(text):
    """移除 JSON 尾逗号（LLM 最常见的格式错误），返回修复后的字符串。"""
    return re.sub(r",\s*([}\]])", r"\1", text)


def _normalize_operators(ops):
    """将 LLM 可能返回的嵌套/混合 operators 展平为字符串列表，防止 unhashable type: list。"""
    if not ops:
        return []
    flat = []
    for item in (ops if isinstance(ops, list) else [ops]):
        if isinstance(item, list):
            flat.extend(str(x) for x in item if x)
        elif item:
            flat.append(str(item))
    return flat


def _load_prompt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def _fill_template(template, **kwargs):
    """用 {key} 替换模板占位符，不受 JSON 中花括号干扰。"""
    for key, value in kwargs.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def _print_debug(task_name, stage, raw):
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sep = "=" * 60
    print("\n" + sep)
    print("[" + ts + "] task=" + task_name + " stage=" + stage)
    print("--- LLM raw output ---")
    print(raw)
    print(sep)
    sys.stdout.flush()


MAX_TOKENS = 4096   # L3 输出含长 query + 嵌套决策树，需要充足的输出空间


def _call_json(prompt, stage="", task_name=""):
    """调用 OpenAI 兼容 API，返回解析后的 JSON dict。解析失败直接抛出异常。"""
    response = _client.chat.completions.create(
        model      = MODEL,
        messages   = [{"role": "user", "content": prompt}],
        max_tokens = MAX_TOKENS,
    )
    raw = response.choices[0].message.content.strip()
    print("  [api] task=" + task_name + " stage=" + stage + " model=" + MODEL)

    if not raw:
        raise ValueError("LLM 返回空内容")

    # 取最后一个 ```json ... ``` 块（兼容 CoT + JSON 混合输出）
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", raw, re.DOTALL)
    if blocks:
        cleaned = blocks[-1].strip()
    else:
        matches = list(re.finditer(r"\{.*\}", raw, re.DOTALL))
        if not matches:
            if _debug_mode:
                _print_debug(task_name, stage, raw)
            raise ValueError("输出中未找到 JSON")
        cleaned = matches[-1].group(0)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    try:
        return json.loads(_fix_json(cleaned))
    except json.JSONDecodeError:
        pass

    if _debug_mode:
        _print_debug(task_name, stage, raw)
    raise ValueError("JSON 解析失败: " + cleaned[:200])


# ── 元数据提取 ────────────────────────────────────────────────────────────────

def build_meta_text(data_files):
    """从多个数据文件提取元数据，每个文件为独立一节，拼接为 prompt 文本。"""
    parts = []
    for fp in data_files:
        header    = "【文件：" + os.path.basename(fp) + "】"
        file_type = os.path.splitext(fp)[1].lower().lstrip(".")
        try:
            meta = extract_metadata(fp)
            text = metadata_to_text(meta, file_type)
            parts.append(header + "\n" + text)
        except Exception as e:
            parts.append(header + "\n（元数据提取失败：" + str(e) + "）")
    return "\n\n".join(parts)


# ── L3：演化 ─────────────────────────────────────────────────────────────────

def run_l3(
    sample,
    meta_text,
    domain="",
    failure_reason="",
    banned_operators=None,
    round_num=0,
    retry_num=0,
    task_name="",
):
    template    = _load_prompt(L3_PROMPT_PATH)
    stage_label = "L3-轮" + str(round_num) if retry_num == 0 else "L3-轮" + str(round_num) + "-重试" + str(retry_num)

    banned_str = ""
    if banned_operators:
        banned_str = "###本轮禁用算子\n以下算子在本次演化中**不得引入**：" + "、".join(banned_operators)

    if failure_reason:
        failure_reason = "### 上一轮query进化失败原因\n" + failure_reason

    prompt = _fill_template(
        template,
        query            = sample["query"],
        decision_tree    = json.dumps(sample["decision_tree"], ensure_ascii=False, indent=2),
        operators        = ", ".join(sample.get("operators", [])),
        metadata         = meta_text,
        domain           = domain,
        failure_reason   = failure_reason,
        banned_operators = banned_str,
    )
    result = _call_json(prompt, stage=stage_label, task_name=task_name)
    return {
        "query"             : result["query"],
        "decision_tree"     : result["decision_tree"],
        "operators"         : _normalize_operators(result.get("operators", sample.get("operators", []))),
        "selected_operation": result.get("selected_operation", ""),
        "reasoning"         : result.get("reasoning", ""),
    }


# ── L4：验证 + 修复 ───────────────────────────────────────────────────────────

def run_l4(
    sample,
    meta_text,
    round_num=0,
    retry_num=0,
    task_name="",
):
    template    = _load_prompt(L4_PROMPT_PATH)
    stage_label = "L4-轮" + str(round_num) if retry_num == 0 else "L4-轮" + str(round_num) + "-重试" + str(retry_num)
    prompt = _fill_template(
        template,
        query         = sample["query"],
        decision_tree = json.dumps(sample["decision_tree"], ensure_ascii=False, indent=2),
        operators     = ", ".join(sample.get("operators", [])),
        metadata      = meta_text,
    )
    return _call_json(prompt, stage=stage_label, task_name=task_name)


# ── L4 v2：仅验证/修复 query，不涉及决策树 ────────────────────────────────────

def run_l4_v2(
    sample,
    meta_text,
    round_num=0,
    retry_num=0,
    task_name="",
):
    """
    新版 L4：只输入 query + metadata，输出是否通过和修复后的 query。
    不检查也不修改决策树，返回 dict 中不含 decision_tree / operators。
    """
    template    = _load_prompt(L4_PROMPT_PATH_V2)
    stage_label = "L4v2-轮" + str(round_num) if retry_num == 0 else "L4v2-轮" + str(round_num) + "-重试" + str(retry_num)
    prompt = _fill_template(
        template,
        query    = sample["query"],
        metadata = meta_text,
    )
    return _call_json(prompt, stage=stage_label, task_name=task_name)


# ── 演化循环 ──────────────────────────────────────────────────────────────────

def _run_l3_l4(
    sample, meta_text, domain, failure_reason,
    round_num, retry_num, task_name, banned_operators=None,
):
    """
    执行一次完整的 L3→L4v2，返回 (evolved, validated)，失败直接抛出异常。
    validated 来自 L4v2，仅含 overall_passed / failure_reason / query，
    不含 decision_tree / operators（由 evolved 保留）。
    """
    evolved   = run_l3(sample, meta_text, domain, failure_reason=failure_reason,
                       banned_operators=banned_operators,
                       round_num=round_num, retry_num=retry_num, task_name=task_name)
    validated = run_l4_v2(evolved, meta_text,
                          round_num=round_num, retry_num=retry_num, task_name=task_name)
    return evolved, validated


def run_evolution(
    initial_sample,
    meta_text,
    domain,
    n_rounds,
    task_name="",
    banned_operators=None,
):
    """运行 n_rounds 轮 L3→L4 演化，返回最终结果 dict（含 evolution_history）。"""
    sample             = initial_sample.copy()
    last_passed_sample = initial_sample.copy()
    history            = []
    failure_reason     = ""

    for i in range(n_rounds):
        round_num = i + 1

        # 外层重试：L3 JSON 解析/调用失败时重试
        l3_succeeded = False
        for l3_attempt in range(L3_RETRY + 1):
            try:
                evolved, validated = _run_l3_l4(
                    sample, meta_text, domain, failure_reason,
                    round_num=round_num, retry_num=l3_attempt, task_name=task_name,
                    banned_operators=banned_operators,
                )
                l3_succeeded = True
                break
            except Exception as e:
                if l3_attempt < L3_RETRY:
                    print("[" + task_name + "] 轮" + str(round_num) + " L3 调用失败（第"
                          + str(l3_attempt + 1) + "次），重试：" + str(e))
                else:
                    print("[" + task_name + "] 轮" + str(round_num) + " LLM 调用失败：" + str(e) + "，停止演化")

        if not l3_succeeded:
            break

        passed         = validated.get("overall_passed", False)
        failure_reason = validated.get("failure_reason", "")

        # 子循环：L4 失败后完整重走 L3→L4
        for retry in range(L4_RETRY):
            if passed:
                break
            print("[" + task_name + "] 轮" + str(round_num) + " 验证失败，子循环重试 "
                  + str(retry + 1) + "/" + str(L4_RETRY) + "：" + failure_reason)
            try:
                evolved, validated = _run_l3_l4(
                    sample, meta_text, domain, failure_reason,
                    round_num=round_num, retry_num=retry + 1, task_name=task_name,
                    banned_operators=banned_operators,
                )
            except Exception as e:
                print("[" + task_name + "] 轮" + str(round_num) + " 重试失败：" + str(e))
                break
            passed         = validated.get("overall_passed", False)
            failure_reason = validated.get("failure_reason", "")

        # L4v2 只修复 query，decision_tree / operators 始终取自 L3（evolved）
        final_query = validated.get("query", evolved["query"])
        history.append({
            "round"             : round_num,
            "selected_operation": evolved.get("selected_operation", ""),
            "reasoning"         : evolved.get("reasoning", ""),
            "query"             : final_query,
            "decision_tree"     : evolved["decision_tree"],
            "operators"         : evolved.get("operators", []),
            "passed"            : passed,
            "failure_reason"    : failure_reason,
            "banned_operators"  : banned_operators or [],
        })

        if not passed:
            print("[" + task_name + "] 轮" + str(round_num) + " 重试仍失败，退出演化")
            break

        last_passed_sample = {
            "query"        : final_query,
            "decision_tree": evolved["decision_tree"],
            "operators"    : evolved.get("operators", []),
        }
        sample         = last_passed_sample.copy()
        failure_reason = ""
        print("[" + task_name + "] 轮" + str(round_num) + " 通过验证")

    successful_rounds = sum(1 for h in history if h["passed"])
    return {
        "query"            : last_passed_sample["query"],
        "decision_tree"    : last_passed_sample["decision_tree"],
        "operators"        : last_passed_sample.get("operators", []),
        "evolution_history": history,
        "evolution_count"  : successful_rounds,
    }


# ── 完整流程：提取决策树 + 演化 ───────────────────────────────────────────────

def run_full_pipeline(
    query,
    data_files,
    output_dir,
    domain="",
    n_rounds=3,
    task_name="",
    banned_operators=None,
):
    """
    完整流程：
      1. 提取 metadata → build_meta_text
      2. generate_sample → 保存 sample.json
      3. run_evolution（meta_text 注入 L3/L4）→ 保存 result.json
    返回演化结果 dict。
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── Step 1：提取 metadata（仅此一次，后续 L1/L3/L4 共用） ─────────────────
    print("[" + task_name + "] Step 1: 提取数据文件 metadata ...")
    meta_text = build_meta_text(data_files)

    # ── Step 2：生成初始决策树 ────────────────────────────────────────────────
    print("[" + task_name + "] Step 2: 生成初始决策树 ...")
    initial_sample = generate_sample(query, meta_text)

    if not initial_sample.get("decision_tree"):
        raise RuntimeError("[" + task_name + "] sample_generator 返回空决策树，停止")

    print("[" + task_name + "] 初始决策树提取完成，算子：" + str(initial_sample.get("operators", [])))

    sample_path = os.path.join(output_dir, "sample.json")
    with open(sample_path, "w", encoding="utf-8") as f:
        json.dump(initial_sample, f, ensure_ascii=False, indent=2)
    print("[" + task_name + "] sample.json 已保存：" + sample_path)

    # ── Step 3：L3→L4 演化 ───────────────────────────────────────────────────
    print("[" + task_name + "] Step 3: 开始 " + str(n_rounds) + " 轮演化 ...")
    result = run_evolution(
        initial_sample   = initial_sample,
        meta_text        = meta_text,
        domain           = domain,
        n_rounds         = n_rounds,
        task_name        = task_name,
        banned_operators = banned_operators,
    )

    result_path = os.path.join(output_dir, "result.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("[" + task_name + "] result.json 已保存：" + result_path)
    print("[" + task_name + "] 完成。成功演化 " + str(result["evolution_count"]) + " 轮，最终 query：" + result["query"])

    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="串行完成决策树提取 + L3→L4 演化，输出 sample.json 和 result.json"
    )
    parser.add_argument("--query",      required=True,  help="数据分析问题")
    parser.add_argument("--data_files", nargs="+", required=True, help="数据文件路径列表")
    parser.add_argument("--output_dir", required=True,  help="结果输出目录")
    parser.add_argument("--rounds",     type=int, default=3, help="演化轮数（默认 3）")
    parser.add_argument("--domain",     default="",     help="领域标签（如 '电商'）")
    parser.add_argument("--task_name",  default="",     help="任务名称（用于日志，默认取输出目录名）")
    parser.add_argument("--model",      default=MODEL,  help="模型名称（默认 " + MODEL + "）")
    parser.add_argument("--debug",      action="store_true", help="调试模式：错误输出到 stdout")
    args = parser.parse_args()

    if args.debug:
        set_debug(True)
        print("[调试模式] 错误输出到 stdout")
    set_model(args.model)

    task_name = args.task_name or os.path.basename(os.path.abspath(args.output_dir))

    run_full_pipeline(
        query      = args.query,
        data_files = args.data_files,
        output_dir = args.output_dir,
        domain     = args.domain,
        n_rounds   = args.rounds,
        task_name  = task_name,
    )


if __name__ == "__main__":
    main()
