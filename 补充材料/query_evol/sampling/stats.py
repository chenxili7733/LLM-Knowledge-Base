"""
Tree structure statistics and sample distribution reporting.
"""

import json
import os
from collections import Counter, defaultdict

# ── Tree helpers ──────────────────────────────────────────────────────────────

def count_nodes(tree):
    if not tree:
        return {}
    counter = defaultdict(int)
    stack = [tree]
    while stack:
        node = stack.pop()
        op = node.get("operator")
        if op:
            counter[op] += 1
        for sub in node.get("subproblems", []):
            stack.append(sub)
    return dict(counter)


def total_nodes(tree):
    return sum(count_nodes(tree).values())


def tree_depth(tree):
    if not tree or not tree.get("subproblems"):
        return 1
    return 1 + max((tree_depth(sub) for sub in tree["subproblems"]), default=0)


def tree_max_width(tree):
    if not tree:
        return 0
    max_w = len(tree.get("subproblems", []))
    for sub in tree.get("subproblems", []):
        max_w = max(max_w, tree_max_width(sub))
    return max_w


def total_breadth(node):
    """所有非叶节点的子节点数之和（总分支数）"""
    children = node.get("subproblems", [])
    if not children:
        return 0
    return len(children) + sum(total_breadth(c) for c in children)


def level_widths(node):
    """每一层的节点数（BFS）"""
    widths = []
    queue = [node]
    while queue:
        widths.append(len(queue))
        next_queue = []
        for n in queue:
            next_queue.extend(n.get("subproblems", []))
        queue = next_queue
    return widths


# ── Sample distribution report ────────────────────────────────────────────────

def print_stats(selected, source_records, target_op, target_bin, node_bins):
    op_problem_count = defaultdict(int)
    depth_count = defaultdict(int)
    width_count = defaultdict(int)
    nodes_count = defaultdict(int)
    rank_count = defaultdict(int)
    domain_count = defaultdict(int)

    for s in selected:
        for op in s["_op_set"]:
            op_problem_count[op] += 1
        depth_count[s["_depth"]] += 1
        width_count[s["_width"]] += 1
        nodes_count[s["_total_nodes"]] += 1
        rec = source_records.get(s["_id"], {})
        rank_count[rec.get("v0_rank", "N/A")] += 1
        domain_count[rec.get("domain", "N/A")] += 1

    n = len(selected)

    print("\n── Operator distribution (fraction of problems) ───────────────────")
    print(f"{'算子':<22} {'目标':>8} {'实际':>8} {'差值':>8}")
    print("-" * 52)
    all_ops = set(target_op) | set(op_problem_count)
    for op in sorted(all_ops, key=lambda o: -target_op.get(o, 0)):
        target = target_op.get(op, 0.0)
        actual = op_problem_count[op] / n if n else 0
        print(f"{op:<22} {target:>7.1%} {actual:>7.1%} {actual-target:>+7.1%}")

    print("\n── Node-count distribution ────────────────────────────────────────")
    bin_labels = ["1-3", "4-7", "8+"]
    for b, label in enumerate(bin_labels):
        lo, hi = node_bins[b]
        cnt = sum(v for k, v in nodes_count.items() if lo <= k <= hi)
        print(f"  [{label}]  target={target_bin[b]:.0%}  actual={cnt/n:.0%}  count={cnt}")

    print("\n── Tree depth distribution ────────────────────────────────────────")
    for d in sorted(depth_count):
        bar = "█" * (depth_count[d] * 40 // n)
        print(f"  depth {d:2d}: {depth_count[d]:4d} ({depth_count[d]/n:5.1%})  {bar}")

    print("\n── Tree max-width distribution ────────────────────────────────────")
    for w in sorted(width_count):
        bar = "█" * (width_count[w] * 40 // n)
        print(f"  width {w:2d}: {width_count[w]:4d} ({width_count[w]/n:5.1%})  {bar}")

    print("\n── Tree nodes distribution ────────────────────────────────────────")
    for nd in sorted(nodes_count):
        bar = "█" * (nodes_count[nd] * 40 // n)
        print(f"  nodes {nd:2d}: {nodes_count[nd]:4d} ({nodes_count[nd]/n:5.1%})  {bar}")

    print("\n── Depth × Width heatmap (count) ──────────────────────────────────")
    depths = sorted(depth_count)
    widths = sorted(width_count)
    dw_count = defaultdict(int)
    for s in selected:
        dw_count[(s["_depth"], s["_width"])] += 1
    header = f"{'d\\w':>5}" + "".join(f"{w:>6}" for w in widths)
    print(header)
    for d in depths:
        row = f"  d={d:2d}" + "".join(f"{dw_count[(d,w)]:>6}" for w in widths)
        print(row)

    print("\n── v0_rank distribution ───────────────────────────────────────────")
    for rank in sorted(rank_count):
        bar = "█" * (rank_count[rank] * 40 // n)
        print(f"  {rank:>4}: {rank_count[rank]:4d} ({rank_count[rank]/n:5.1%})  {bar}")

    print("\n── Domain distribution ────────────────────────────────────────────")
    for domain in sorted(domain_count, key=lambda d: -domain_count[d]):
        bar = "█" * (domain_count[domain] * 40 // n)
        print(f"  {domain:<20} {domain_count[domain]:4d} ({domain_count[domain]/n:5.1%})  {bar}")


# ── Standalone mode: raw tree stats on a data directory ──────────────────────

def _run_raw_stats(base_dir):
    dirs = sorted(os.listdir(base_dir))
    stats = []
    for d in dirs:
        path = os.path.join(base_dir, d, "sample.json")
        try:
            with open(path) as f:
                data = json.load(f)
            tree = data["decision_tree"]
            d_val = tree_depth(tree)
            mb = tree_max_width(tree)
            lw = level_widths(tree)
            stats.append({
                "depth": d_val,
                "max_breadth": mb,
                "total_branches": total_breadth(tree),
                "level_widths": lw,
            })
        except Exception:
            pass

    total = len(stats)
    print(f"样本总数: {total}\n")

    depth_cnt = Counter(s["depth"] for s in stats)
    print("【深度 (Depth) 分布】")
    print(f"{'depth':>6}  {'count':>6}  {'%':>6}  bar")
    for k in sorted(depth_cnt):
        cnt = depth_cnt[k]
        bar = "█" * (cnt // 10)
        print(f"{k:>6}  {cnt:>6}  {cnt/total*100:>5.1f}%  {bar}")
    print(f"  mean={sum(s['depth'] for s in stats)/total:.2f}  "
          f"median={sorted(s['depth'] for s in stats)[total//2]}")
    print()

    mb_cnt = Counter(s["max_breadth"] for s in stats)
    print("【最大宽度 (Max Breadth) 分布】")
    print(f"{'max_brd':>8}  {'count':>6}  {'%':>6}  bar")
    for k in sorted(mb_cnt):
        cnt = mb_cnt[k]
        bar = "█" * (cnt // 10)
        print(f"{k:>8}  {cnt:>6}  {cnt/total*100:>5.1f}%  {bar}")
    print()

    max_d = max(s["depth"] for s in stats)
    print("【各层平均节点数（按深度对齐）】")
    for level in range(max_d):
        vals = [s["level_widths"][level] for s in stats if len(s["level_widths"]) > level]
        avg = sum(vals) / len(vals)
        coverage = len(vals) / total
        bar = "▓" * int(avg * 5)
        print(f"  level {level+1}: avg_nodes={avg:.2f}  coverage={coverage:.1%}  {bar}")
    print()

    print("【深度 × 最大宽度 联合分布（count）】")
    max_b_show = 8
    print(f"{'depth\\mbrd':>10}", end="")
    for b in range(max_b_show + 1):
        print(f"  {b:>4}", end="")
    print()
    for d in sorted(depth_cnt):
        print(f"  depth={d:>2}", end="")
        for b in range(max_b_show + 1):
            cnt = sum(1 for s in stats if s["depth"] == d and s["max_breadth"] == b)
            print(f"  {cnt:>4}" if cnt else "     .", end="")
        print()


if __name__ == "__main__":
    import sys
    base = sys.argv[1] if len(sys.argv) > 1 else "/Users/lichenxi/query_synthesis/data/datamind"
    _run_raw_stats(base)
