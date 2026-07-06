"""
add_domain_field.py

读取 data/output/ 和 data/output2/ 下每个任务的 metadata.json，
根据 description + 数据文件名 进行领域分类，将 domain 字段写回 metadata.json。

分类逻辑：关键词表顺序匹配，取第一个命中的领域；未命中则为 "其他"。
"""

import json
from pathlib import Path

# ── 合并后的领域关键词表（优先级从上到下）──────────────────────────────────────
DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "航空/出行": [
        "airline", "flight", "airport", "prep air", "flow card",
        "passenger", "boarding", "aviation", "airways",
    ],
    "旅游/酒店": [
        "travel", "hotel", "tourism", "booking", "reservation", "destination",
        "holiday", "vacation", "cruise",
    ],
    "交通/出行": [
        "traffic", "transport", "vehicle", "car", "bus", "train",
        "taxi", "ride", "driving", "maritime", "vessel", "bike", "cycling",
        "car rental",
    ],
    "零售/电商": [
        "retail", "shop", "store", "product", "sales", "order", "purchase",
        "customer", "consumer", "ecommerce", "e-commerce", "e_commerce",
        "inventory", "supermarket", "grocery", "merchandise", "sku",
        "seller", "buyer", "cart",
    ],
    "金融/银行": [
        "finance", "financial", "bank", "banking", "loan", "credit", "payment",
        "transaction", "investment", "stock", "fund", "insurance", "mortgage",
        "account", "balance", "interest", "tax", "revenue", "profit",
        "securities", "options trading",
    ],
    "人力资源/HR": [
        "hr", "human resource", "human_resource", "employee", "staff", "payroll",
        "salary", "position", "hire", "recruitment", "workforce", "headcount",
        "department", "worker", "hierarchy", "attendance",
    ],
    "医疗/健康": [
        "medical", "health", "hospital", "patient", "doctor", "clinic", "drug",
        "disease", "diagnosis", "treatment", "pharmacy", "healthcare",
        "fitness", "exercise", "workout", "pcos", "fertility",
        "immunization", "encounter", "ehr", "synthea",
    ],
    "体育/运动": [
        "sport", "sports", "athlete", "match", "tournament", "league", "team",
        "baseball", "football", "soccer", "basketball", "hockey", "tennis",
        "nhl", "sailing", "cycling race",
    ],
    "餐饮/食品": [
        "restaurant", "food", "menu", "recipe", "meal", "cuisine", "dining",
        "catering", "drink", "beverage", "coffee", "cocktail", "brewery",
        "craft brewery", "wine",
    ],
    "房地产": [
        "real estate", "real_estate", "property", "house", "apartment",
        "rent", "building", "estate", "housing",
    ],
    "教育/学术": [
        "education", "school", "student", "teacher", "course", "exam", "grade",
        "university", "college", "academic", "learning", "curriculum",
        "survey", "questionnaire",
    ],
    "科技/IT": [
        "software", "system", "server", "database", "network", "security",
        "api", "cloud", "tech", "technology", "code", "programming",
        "json", "xml", "html", "parse", "parsing", "pipeline", "nlp",
        "machine learning", "ml", "sensor", "benchmark", "authentication",
    ],
    "营销/广告": [
        "marketing", "campaign", "advertising", "brand", "promotion",
        "digital marketing", "engagement", "impression", "click",
        "retention", "churn",
    ],
    "地理/空间": [
        "geo", "spatial", "location", "map", "coordinate", "postcode",
        "postal", "region", "area", "address", "city", "country",
        "geography", "population", "demographic", "world",
    ],
    "游戏/娱乐": [
        "game", "gaming", "player", "score", "level", "entertainment",
        "spell", "ability", "pokemon", "genshin",
    ],
    "影视/传媒": [
        "film", "movie", "cinema", "director", "actor", "box office",
        "disney", "simpson", "tv", "television", "media",
        "book", "publishing",
    ],
    "音乐/艺术": [
        "music", "song", "album", "artist", "band", "track", "playlist",
        "shakespeare", "literature",
    ],
    "环境/能源": [
        "environment", "energy", "climate", "weather", "pollution", "carbon",
        "renewable", "solar", "wind", "flood", "air quality", "oceanographic",
        "marine", "astronomical", "space", "mars",
    ],
    "农业/食品生产": [
        "agriculture", "farm", "crop", "livestock", "harvest",
        "food production", "squirrel", "biological", "taxonomy", "genomic",
    ],
    "物流/仓储": [
        "logistics", "warehouse", "shipping", "delivery", "freight",
        "supply chain", "distribution", "dispatch", "shipment",
    ],
    "法律/犯罪": [
        "crime", "criminal", "justice", "law", "legal", "police",
        "incident", "recidivism", "forensic",
    ],
    "政府/公共": [
        "government", "public", "policy", "regulation", "municipal",
        "election", "voter", "congress", "senate", "legislator",
    ],
    "经济/宏观": [
        "economic", "economics", "macro", "gdp", "global economy",
        "consumption", "savings", "expenditure",
    ],
    "工业/制造": [
        "manufacturing", "industrial", "component", "electronic component",
    ],
    "社交/媒体": [
        "social media", "social network", "follower", "like",
        "comment", "platform", "content creator",
    ],
    "时间序列/统计": [
        "time series", "running average", "moving average", "rolling",
        "cumulative", "trend", "forecasting",
    ],
    "数据工程/ETL": [
        "etl", "data prep", "data preparation", "reshape", "pivot",
        "unpivot", "aggregate", "preppin", "alteryx", "tableau prep",
        "transform", "cleaning",
    ],
}


def classify(text: str) -> str:
    """对文本进行领域分类，返回领域名，未命中返回 '其他'。"""
    text_lower = text.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                return domain
    return "其他"


def build_classify_text(meta: dict) -> str:
    """从 metadata 构建用于分类的文本：description + 数据文件名 + sqlite表名。"""
    parts = [meta.get("description", "")]
    for f in meta.get("data_files", []):
        parts.append(f.get("source_file", ""))
        for tname in f.get("tables", {}).keys():
            parts.append(tname)
    return " ".join(parts)


def process_dir(base: Path) -> tuple[dict, int]:
    domain_counts: dict[str, int] = {}
    changed = 0
    for meta_path in sorted(base.rglob("metadata.json")):
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as e:
            print(f"  读取失败: {meta_path}  ({e})")
            continue
        domain = classify(build_classify_text(meta))
        meta["domain"] = domain
        domain_counts[domain] = domain_counts.get(domain, 0) + 1
        changed += 1
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    return domain_counts, changed


def print_stats(label: str, counts: dict, total: int):
    print(f"\n{'='*55}")
    print(f"  {label}  (共 {total} 个任务)")
    print(f"{'='*55}")
    print(f"{'领域':<22}{'数量':>6}{'占比':>9}")
    print(f"{'-'*55}")
    for domain, cnt in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"{domain:<22}{cnt:>6}{cnt/total*100:>8.1f}%")
    print(f"{'='*55}")


def main():
    targets = [
        Path("/Users/lichenxi/query_synthesis/data/output"),
        Path("/Users/lichenxi/query_synthesis/data/output2"),
    ]
    all_counts: dict[str, int] = {}
    for base in targets:
        if not base.exists():
            print(f"目录不存在，跳过: {base}")
            continue
        counts, changed = process_dir(base)
        print_stats(base.name, counts, changed)
        for d, c in counts.items():
            all_counts[d] = all_counts.get(d, 0) + c
    total = sum(all_counts.values())
    if total > 0:
        print_stats("合并统计", all_counts, total)


if __name__ == "__main__":
    main()
