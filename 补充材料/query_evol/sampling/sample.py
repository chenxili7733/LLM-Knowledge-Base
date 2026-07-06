"""
Greedy sampling from one or more data source directories.
Objective: approximate target operator distribution + target node-count distribution
Score = alpha * operator_score + beta * node_bin_score
alpha decays as operator distribution converges; beta grows correspondingly.
"""

import json
import os
import random
from collections import defaultdict

from sampling.stats import count_nodes, tree_depth, tree_max_width, print_stats

# ── Config ────────────────────────────────────────────────────────────────────

DATA_DIRS = [
    "/Users/lichenxi/query_synthesis/data/datamind",
    "/Users/lichenxi/query_synthesis/data/datamind5k",
]
SOURCE_JSONL = "/Users/lichenxi/programs/query-filter/train/data/data_with_domain.jsonl"
OUTPUT_PATH = "/Users/lichenxi/query_synthesis/data/sampled_1k.jsonl"
K = 1000
RANDOM_SEED = 42

# Target operator distribution (fraction of problems containing each operator),
# derived from datamind_evolved 680 stats
TARGET_OP = {
    "F1.过滤筛选":   0.99,
    "F3.分组聚合":   0.6,
    "F2.合并连接":   0.5,
    "B7.排序TopN":  0.17,
    "B6.对比分析":   0.3,
    "A1.聚合统计":   0.4,
    "G1.指标派生":   0.15,
    "B4.占比结构":   0.3,
    "C2.相关性":    0.07,
    "F7.窗口函数":   0.2,
    "C1.分布统计":   0.07,
    "C3.显著性检验":  0.05,
    "B1.异常检测":   0.1,
    "B5.增长变化":   0.2,
    "B8.分组交叉":   0.3,
    "C4.回归预测":   0.05,
    "B2.归因分析":   0.05,
    "A2.时序描述":   0.1,
    "F4.缺失值处理":  0.02,
    "D1.因果推断":   0.05,
    "B3.流程路径":   0.1,
}

# Target node-count bin distribution
# bins: [1-3]=30%, [4-7]=45%, [8+]=25%
# "不够的话优先用最近的补充" → soft target, no hard rejection
NODE_BINS = [(1, 3), (4, 6), (7, float("inf"))]
TARGET_BIN = {0: 0.25, 1: 0.5, 2: 0.25}

# Target domain distribution (fraction of problems per domain).
# Unlisted domains share the remaining budget equally.
_DOMAIN_FIXED = {
    "电商/零售":  0.2,
    "游戏/娱乐":  0.3,
    "金融/银行":  0.1,
    "交通/出行": 0.1,
    "医疗/健康": 0.05,

}
_OTHER_DOMAINS = [
    "教育/学术", "影视/传媒", "房地产",
    "餐饮/食品", "科技/IT", "地理/人口", "人力资源/HR", "体育/运动",
    "未分类", "法律/犯罪", "物流/供应链", "音乐/艺术", "政府/公共",
    "图像/视觉", "企业运营", "酒店/旅游", "政治/立法", "医疗记录/EHR",
    "环境/能源", "经济/宏观", "农业/农村", "工业/制造", "医学/生命科学",
    "商业/企业管理", "电信/通信", "科学/探索", "科研/学术机构", "水利/资源",
]
_other_share = round((1.0 - sum(_DOMAIN_FIXED.values())) / len(_OTHER_DOMAINS), 4)
TARGET_DOMAIN = {**_DOMAIN_FIXED, **{d: _other_share for d in _OTHER_DOMAINS}}

ALPHA_INIT  = 0.7   # weight for operator score at start
GAMMA_INIT  = 0.1   # weight for domain score at start
# alpha decays linearly to 0.3; gamma stays fixed; beta = 1 - alpha - gamma
ALPHA_FINAL = 0.3
GAMMA       = 0.1

# ── Helpers ───────────────────────────────────────────────────────────────────

def node_bin(n):
    for i, (lo, hi) in enumerate(NODE_BINS):
        if lo <= n <= hi:
            return i
    return len(NODE_BINS) - 1


def load_all_samples(data_dirs):
    seen_ids = set()
    samples = []
    for data_dir in data_dirs:
        if not os.path.isdir(data_dir):
            print(f"[warn] data dir not found, skipping: {data_dir}")
            continue
        for name in sorted(os.listdir(data_dir)):
            # deduplicate across sources by sample name
            if name in seen_ids:
                continue
            path = os.path.join(data_dir, name, "sample.json")
            if not os.path.isfile(path):
                continue
            with open(path) as f:
                try:
                    d = json.load(f)
                except json.JSONDecodeError:
                    continue
            # skip samples without a decision tree
            if not d.get("decision_tree"):
                continue
            seen_ids.add(name)
            d["_id"] = name
            d["_source"] = os.path.basename(data_dir)
            d["_node_counts"] = count_nodes(d.get("decision_tree"))
            d["_total_nodes"] = sum(d["_node_counts"].values())
            d["_bin"] = node_bin(d["_total_nodes"])
            d["_depth"] = tree_depth(d.get("decision_tree"))
            d["_width"] = tree_max_width(d.get("decision_tree"))
            # set of operators present in this sample (for problem-count tracking)
            d["_op_set"] = set(d.get("operators") or d["_node_counts"].keys())
            samples.append(d)
    return samples


# ── Greedy sampler ────────────────────────────────────────────────────────────

def greedy_sample(samples, k, target_op, target_bin, target_domain,
                  alpha_init, alpha_final, gamma):
    random.seed(RANDOM_SEED)

    selected = []
    selected_ids = set()

    op_problem_count = defaultdict(int)
    bin_count = defaultdict(int)
    domain_count = defaultdict(int)

    all_ops = set(target_op.keys())
    all_domains = set(target_domain.keys())

    def current_op_dist():
        n = len(selected) or 1
        return {op: op_problem_count[op] / n for op in all_ops}

    def current_bin_dist():
        n = len(selected) or 1
        return {b: bin_count[b] / n for b in range(len(NODE_BINS))}

    def current_domain_dist():
        n = len(selected) or 1
        return {d: domain_count[d] / n for d in all_domains}

    def score(candidate, alpha, beta):
        cur_op = current_op_dist()
        cur_bin = current_bin_dist()
        cur_dom = current_domain_dist()

        n_after = len(selected) + 1

        # operator score
        op_score = 0.0
        for op in all_ops:
            gap = target_op.get(op, 0.0) - cur_op.get(op, 0.0)
            if op in candidate["_op_set"]:
                op_score += gap / n_after

        # node-bin score
        b = candidate["_bin"]
        bin_score = target_bin.get(b, 0.0) - cur_bin.get(b, 0.0)

        # domain score
        dom = candidate.get("_domain", "N/A")
        domain_score = (target_domain.get(dom, 0.0) - cur_dom.get(dom, 0.0)) / n_after

        return alpha * op_score + beta * bin_score + gamma * domain_score

    candidates = list(samples)

    for step in range(k):
        if not candidates:
            print(f"[warn] ran out of candidates at step {step}")
            break

        progress = step / k
        alpha = alpha_init + (alpha_final - alpha_init) * progress
        beta = 1.0 - alpha - gamma

        best = max(candidates, key=lambda c: score(c, alpha, beta))

        selected.append(best)
        selected_ids.add(best["_id"])
        candidates = [c for c in candidates if c["_id"] != best["_id"]]

        for op in best["_op_set"]:
            op_problem_count[op] += 1
        bin_count[best["_bin"]] += 1
        domain_count[best.get("_domain", "N/A")] += 1

        if (step + 1) % 100 == 0:
            cur_op = current_op_dist()
            cur_bin = current_bin_dist()
            top_gaps = sorted(
                [(op, target_op.get(op, 0) - cur_op.get(op, 0)) for op in all_ops],
                key=lambda x: -abs(x[1])
            )[:3]
            print(f"step {step+1:4d} | alpha={alpha:.2f} | "
                  f"bin dist: { {b: f'{v:.2f}' for b,v in cur_bin.items()} } | "
                  f"top gaps: {[(o, f'{g:+.3f}') for o,g in top_gaps]}")

    return selected


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading samples...")
    samples = load_all_samples(DATA_DIRS)
    print(f"Loaded {len(samples)} samples")

    print(f"Loading source records from {SOURCE_JSONL} ...")
    source_records = {}
    with open(SOURCE_JSONL) as f:
        for line in f:
            rec = json.loads(line)
            source_records[rec["id"]] = rec

    for s in samples:
        s["_domain"] = source_records.get(s["_id"], {}).get("domain", "N/A")

    print(f"\nGreedy sampling {K} samples...")
    selected = greedy_sample(
        samples, K,
        TARGET_OP, TARGET_BIN, TARGET_DOMAIN,
        ALPHA_INIT, ALPHA_FINAL, GAMMA,
    )

    # ── Write output ──────────────────────────────────────────────────────────
    selected_index = {s["_id"]: s["_source"] for s in selected}

    missing = [sid for sid in selected_index if sid not in source_records]

    if missing:
        print(f"[warn] {len(missing)} selected ids not found in source jsonl: {missing[:5]}")

    with open(OUTPUT_PATH, "w") as f:
        written = 0
        for s in selected:
            sid = s["_id"]
            if sid not in source_records:
                continue
            out = dict(source_records[sid])
            out["source"] = selected_index[sid]
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            written += 1
    print(f"Wrote {written} records to {OUTPUT_PATH}")

    # ── Final stats ───────────────────────────────────────────────────────────
    print_stats(selected, source_records, TARGET_OP, TARGET_BIN, NODE_BINS)


if __name__ == "__main__":
    main()
