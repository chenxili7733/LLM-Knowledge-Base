import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime


sys_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(sys_path, "prepare_sample"))


MODEL      = "glm-5"
PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
L3_PROMPT_PATH = os.path.join(PROJECT_DIR, "prompts", "L3_evolution.md")
L4_PROMPT_PATH = os.path.join(PROJECT_DIR, "prompts", "L4_validation.md")
L4_RETRY = 0  # 每轮 L4 失败后 L3 重试次数，直接在此修改

_debug_mode: bool = True


def set_debug(enabled: bool) -> None:
    global _debug_mode
    _debug_mode = enabled


def set_model(model: str) -> None:
    global MODEL
    MODEL = model


def load_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()

def _call_json(prompt: str, stage: str = "", task_name: str = "") -> dict:
    """通过 mc --code --model MODEL 调用 LLM，返回解析后的 JSON。解析失败直接抛出异常。"""
    result = subprocess.run(
        ["mc", "--code", "--model", MODEL],
        input=prompt.encode("utf-8"),
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"mc 命令失败: {result.stderr.decode('utf-8', errors='ignore')}")

    raw = result.stdout.decode("utf-8", errors="ignore").strip()
    print(f"  [mc] task={task_name} stage={stage} model={MODEL}")

    if not raw:
        raise ValueError("LLM 返回空内容")

    # 取最后一个 ```json ... ``` 块（兼容 CoT + JSON 混合输出）
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", raw, re.DOTALL)
    if blocks:
        cleaned = blocks[-1].strip()
    else:
        # 降级：取最后一个 { ... } 块
        matches = list(re.finditer(r"\{.*\}", raw, re.DOTALL))
        if not matches:
            if _debug_mode:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                sep = "=" * 60
                print(f"\n{sep}")
                print(f"[{ts}] task={task_name} stage={stage}")
                print(f"--- LLM raw output ---")
                print(raw)
                print(sep)
                sys.stdout.flush()
            raise ValueError("输出中未找到 JSON")
        cleaned = matches[-1].group(0)

    # 1) 尝试直接解析
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # 2) 使用 json_repair 修复各种 JSON 错误（裸引号、缺括号、尾逗号等）
    try:
        from json_repair import repair_json
        return repair_json(cleaned, return_objects=True)
    except Exception:
        pass

    # 3) json_repair 也失败，抛出异常
    if _debug_mode:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        sep = "=" * 60
        print(f"\n{sep}")
        print(f"[{ts}] task={task_name} stage={stage}")
        print(f"--- LLM raw output ---")
        print(raw)
        print(sep)
        sys.stdout.flush()
    raise ValueError(f"JSON 解析失败: {cleaned[:200]}")


# ── L3：演化 ─────────────────────────────────────────────────────────────────

def _fill_template(template: str, **kwargs) -> str:
    """用 {key} 替换模板占位符，不受 JSON 中花括号干扰。"""
    for key, value in kwargs.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def run_l3(sample: dict, metadata: dict, domain: str = "", failure_reason: str = "", 
           banned_operators: list[str] = None,
           round_num: int = 0, retry_num: int = 0, task_name: str = "") -> dict:
    template = load_prompt(L3_PROMPT_PATH)
    stage_label = f"L3-轮{round_num}" if retry_num == 0 else f"L3-轮{round_num}-重试{retry_num}"

    if banned_operators:
        banned_str = "###本轮禁用算子\n以下算子在本次演化中**不得引入**：" + "、".join(banned_operators)
    else:
        banned_str = ""
    
    if failure_reason:
        failure_reason += "### 上一轮query进化失败原因\n"

    prompt = _fill_template(
        template,
        query=sample["query"],
        decision_tree=json.dumps(sample["decision_tree"], ensure_ascii=False, indent=2),
        operators=", ".join(sample.get("operators", [])),
        metadata=json.dumps(metadata, ensure_ascii=False, indent=2),
        source_file="",
        domain=domain,
        failure_reason=failure_reason,
        banned_operators=banned_str,
    )
    result = _call_json(prompt, stage=stage_label, task_name=task_name)
    return {
        "query": result["query"],
        "decision_tree": result["decision_tree"],
        "operators": result.get("operators", sample.get("operators", [])),
        "selected_operation": result.get("selected_operation", ""),
        "reasoning": result.get("reasoning", ""),
    }


# ── L4：验证 + 修复 ───────────────────────────────────────────────────────────

def run_l4(sample: dict, metadata: dict, round_num: int = 0, retry_num: int = 0, task_name: str = "") -> dict:
    template = load_prompt(L4_PROMPT_PATH)
    stage_label = f"L4-轮{round_num}" if retry_num == 0 else f"L4-轮{round_num}-重试{retry_num}"
    prompt = _fill_template(
        template,
        query=sample["query"],
        decision_tree=json.dumps(sample["decision_tree"], ensure_ascii=False, indent=2),
        operators=", ".join(sample.get("operators", [])),
        metadata=json.dumps(metadata, ensure_ascii=False, indent=2),
    )
    return _call_json(prompt, stage=stage_label, task_name=task_name)


# ── 主流程 ────────────────────────────────────────────────────────────────────

def _run_l3_l4(sample: dict, metadata: dict, domain: str, failure_reason: str,
               round_num: int, retry_num: int, task_name: str,
               banned_operators: list[str] = None) -> tuple[dict, dict]:
    """执行一次完整的 L3→L4，返回 (evolved, validated)，失败直接抛出异常。"""
    evolved = run_l3(sample, metadata, domain, failure_reason=failure_reason,
                     banned_operators=banned_operators,
                     round_num=round_num, retry_num=retry_num, task_name=task_name)
    validated = run_l4(evolved, metadata, round_num=round_num, retry_num=retry_num, task_name=task_name)
    return evolved, validated


def run_pipeline(
    initial_sample: dict,
    metadata: dict,
    domain: str,
    n_rounds: int,
    task_name: str = "",
    banned_operators: list[str] = None,
) -> dict:
    sample = initial_sample.copy()
    last_passed_sample = initial_sample.copy()
    history = []
    failure_reason = ""

    for i in range(n_rounds):
        round_num = i + 1
        try:
            evolved, validated = _run_l3_l4(
                sample, metadata, domain, failure_reason,
                round_num=round_num, retry_num=0, task_name=task_name,
                banned_operators=banned_operators,
            )
            passed = validated.get("overall_passed", False)
            failure_reason = validated.get("failure_reason", "")

            # 子循环：L4 失败后完整重走 L3→L4
            for retry in range(L4_RETRY):
                if passed:
                    break
                print(f"[{task_name}] 轮{round_num} 验证失败，子循环重试 {retry + 1}/{L4_RETRY}：{failure_reason}")
                evolved, validated = _run_l3_l4(
                    sample, metadata, domain, failure_reason,
                    round_num=round_num, retry_num=retry, task_name=task_name,
                    banned_operators=banned_operators,
                )
                passed = validated.get("overall_passed", False)
                failure_reason = validated.get("failure_reason", "")

        except Exception as e:
            print(f"[{task_name}] 轮{round_num} LLM 调用失败：{e}，停止演化")
            break

        history.append({
            "round": round_num,
            "selected_operation": evolved.get("selected_operation", ""),
            "reasoning": evolved.get("reasoning", ""),
            "query": validated.get("query", evolved["query"]),
            "decision_tree": validated.get("decision_tree", evolved["decision_tree"]),
            "operators": validated.get("operators", evolved.get("operators", [])),
            "passed": passed,
            "failure_reason": failure_reason,
            "banned_operators": banned_operators or [],
        })

        if not passed:
            print(f"[{task_name}] 轮{round_num} 重试仍失败，退出演化")
            break

        last_passed_sample = {
            "query": validated["query"],
            "decision_tree": validated["decision_tree"],
            "operators": validated.get("operators", evolved["operators"]),
        }
        sample = last_passed_sample.copy()
        failure_reason = ""
        print(f"[{task_name}] 轮{round_num} 通过验证")

    return _build_result(last_passed_sample, history)


def _build_result(last_passed_sample: dict, history: list) -> dict:
    """构造最终返回值：query 等取最后通过验证的结果，history 保留所有中间信息。"""
    successful_rounds = sum(1 for h in history if h["passed"])
    return {
        "query": last_passed_sample["query"],
        "decision_tree": last_passed_sample["decision_tree"],
        "operators": last_passed_sample.get("operators", []),
        "evolution_history": history,
        "evolution_count": successful_rounds,
    }


# ── 入口 ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="对单个数据文件运行 L3→L4 演化循环")
    parser.add_argument("--metadata", required=True, help="metadata JSON 文件路径")
    parser.add_argument("--sample", required=True, help="初始样本 JSON 文件路径（L1 输出）")
    parser.add_argument("--rounds", type=int, default=3, help="演化轮数（默认 3）")
    parser.add_argument("--output", required=True, help="输出 JSON 文件路径")
    parser.add_argument("--domain", default="", help="领域标签（如 '电商'）")
    parser.add_argument("--model", default=MODEL, help=f"模型名称（默认 {MODEL}）")
    parser.add_argument("--debug", action="store_true", help="调试模式：不重试，失败的 LLM 原始输出打印到 stdout")
    args = parser.parse_args()

    if args.debug:
        set_debug(True)
        print("[调试模式] 不重试，错误输出到 stdout")

    set_model(args.model)

    with open(args.metadata, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(args.sample, "r", encoding="utf-8") as f:
        initial_sample = json.load(f)

    task_name = os.path.splitext(os.path.basename(args.sample))[0]
    print(f"开始演化：{args.rounds} 轮，模型：{MODEL}")
    print(f"初始 query：{initial_sample['query']}")

    result = run_pipeline(
        initial_sample=initial_sample,
        metadata=metadata,
        domain=args.domain,
        n_rounds=args.rounds,
        task_name=task_name,
    )

    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n完成。最终 query：{result['query']}")
    print(f"输出已保存到：{output_path}")


if __name__ == "__main__":
    main()
