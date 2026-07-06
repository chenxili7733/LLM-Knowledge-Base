"""
domain_classify_challenges.py — 统计 output / output2 中数据分析挑战任务的领域分布。

每个子目录是一个任务，读取子目录名称 + content.md 的前 60 行进行分类。

用法：
    python domain_classify_challenges.py
"""

import os
import re
from collections import Counter, defaultdict

# ── 领域关键词表（文件夹名 + content 文本，均转小写匹配）──────────────────────

DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "航空/出行": [
        "airline", "flight", "airport", "air", "travel", "passenger", "booking",
        "ticket", "route", "prep air", "flow card",
    ],
    "零售/电商": [
        "retail", "shop", "store", "product", "sales", "order", "purchase",
        "customer", "consumer", "ecommerce", "e-commerce", "inventory",
        "supermarket", "grocery", "merchandise", "price",
    ],
    "人力资源/HR": [
        "hr", "human resource", "employee", "staff", "payroll", "salary",
        "position", "hire", "recruitment", "workforce", "headcount",
        "department", "job", "worker", "hierarchy",
    ],
    "金融/银行": [
        "finance", "financial", "bank", "banking", "loan", "credit", "payment",
        "transaction", "investment", "stock", "fund", "insurance", "mortgage",
        "account", "balance", "interest", "tax", "revenue", "profit",
    ],
    "物流/仓储": [
        "logistics", "warehouse", "shipping", "delivery", "freight",
        "supply chain", "distribution", "inventory", "dispatch", "route",
        "miles", "shipment",
    ],
    "医疗/健康": [
        "medical", "health", "hospital", "patient", "doctor", "clinic", "drug",
        "disease", "diagnosis", "treatment", "pharmacy", "healthcare",
        "fitness", "exercise", "workout",
    ],
    "体育/运动": [
        "sport", "sports", "athlete", "match", "tournament", "league", "team",
        "baseball", "football", "soccer", "basketball", "hockey", "tennis",
        "win", "score", "season",
    ],
    "餐饮/食品": [
        "restaurant", "food", "menu", "recipe", "meal", "cuisine", "dining",
        "catering", "drink", "beverage", "coffee",
    ],
    "房地产": [
        "real estate", "property", "house", "apartment", "rent", "mortgage",
        "building", "estate", "housing",
    ],
    "教育/学术": [
        "education", "school", "student", "teacher", "course", "exam", "grade",
        "university", "college", "academic", "learning", "curriculum",
    ],
    "科技/IT": [
        "software", "system", "server", "database", "network", "security",
        "api", "cloud", "tech", "technology", "code", "programming",
        "json", "xml", "html", "parse", "parsing",
    ],
    "营销/广告": [
        "marketing", "campaign", "advertising", "ad", "brand", "promotion",
        "digital marketing", "analytics", "engagement", "impression", "click",
        "retention", "churn",
    ],
    "地理/空间": [
        "geo", "spatial", "location", "map", "coordinate", "postcode",
        "postal", "region", "area", "address", "city", "country",
    ],
    "时间序列/统计": [
        "time series", "running average", "moving average", "month-over-month",
        "date", "date parsing", "date-time", "rolling", "cumulative",
        "week over week", "year over year", "trend",
    ],
    "游戏/娱乐": [
        "game", "gaming", "player", "score", "level", "entertainment",
        "music", "film", "movie", "disney", "simpson",
    ],
    "农业/食品生产": [
        "agriculture", "farm", "crop", "livestock", "harvest",
        "food production", "brewery", "wine",
    ],
    "数据工程/ETL": [
        "etl", "data prep", "data preparation", "pipeline", "transform",
        "cleaning", "reshape", "pivot", "unpivot", "aggregate",
        "preppin", "alteryx", "tableau prep",
    ],
}


def classify(text: str) -> str | None:
    text_lower = text.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                return domain
    return None


def read_task(task_dir: str) -> tuple[str, str]:
    """返回 (folder_name, content_text前60行)。"""
    folder_name = os.path.basename(task_dir)
    content_path = os.path.join(task_dir, "content.md")
    content = ""
    if os.path.exists(content_path):
        with open(content_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = []
            for i, line in enumerate(f):
                if i >= 60:
                    break
                lines.append(line)
            content = "".join(lines)
    return folder_name, content


def classify_directory(base_dir: str) -> tuple[Counter, list[dict]]:
    domain_counter: Counter = Counter()
    unclassified = []

    entries = sorted(os.listdir(base_dir))
    for entry in entries:
        task_dir = os.path.join(base_dir, entry)
        if not os.path.isdir(task_dir):
            continue
        folder_name, content = read_task(task_dir)
        combined = folder_name + " " + content
        domain = classify(combined)
        if domain:
            domain_counter[domain] += 1
        else:
            unclassified.append({
                "folder": folder_name,
                "snippet": content[:200].replace("\n", " ").strip(),
            })

    return domain_counter, unclassified


def print_stats(label: str, counter: Counter, unclassified: list[dict], show_unc: int = 10):
    total = sum(counter.values()) + len(unclassified)
    print(f"\n{'='*60}")
    print(f"  {label}  (共 {total} 个任务)")
    print(f"{'='*60}")
    print(f"{'领域':<20}{'数量':>8}{'占比':>10}")
    print(f"{'-'*60}")
    for domain, count in counter.most_common():
        pct = count / total * 100
        print(f"{domain:<20}{count:>8}{pct:>9.1f}%")
    print(f"{'-'*60}")
    unc = len(unclassified)
    print(f"{'未分类':<20}{unc:>8}{unc/total*100:>9.1f}%")
    print(f"{'合计':<20}{total:>8}{'100.0%':>10}")

    if show_unc > 0 and unclassified:
        print(f"\n  未分类样本（前 {min(show_unc, unc)} 条）：")
        print(f"  {'-'*55}")
        for item in unclassified[:show_unc]:
            print(f"  [{item['folder']}]")
            print(f"  {item['snippet'][:150]}")
            print()


def merge_counters(c1: Counter, c2: Counter) -> Counter:
    merged = Counter()
    for k, v in c1.items():
        merged[k] += v
    for k, v in c2.items():
        merged[k] += v
    return merged


if __name__ == "__main__":
    dir1 = "/Volumes/WenshuSpace/下载/output"
    dir2 = "/Volumes/WenshuSpace/下载/output 2"

    counter1, unc1 = classify_directory(dir1)
    counter2, unc2 = classify_directory(dir2)

    print_stats("output（Preppin' Data）", counter1, unc1, show_unc=5)
    print_stats("output 2（Alteryx Challenges）", counter2, unc2, show_unc=5)

    merged = merge_counters(counter1, counter2)
    all_unc = unc1 + unc2
    print_stats("合并统计", merged, all_unc, show_unc=8)
