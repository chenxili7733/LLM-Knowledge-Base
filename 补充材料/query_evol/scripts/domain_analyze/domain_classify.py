"""
domain_classify.py — 对 data.jsonl 中的 query 进行领域分类统计。

用法：
    python domain_classify.py [--data_path path/to/data.jsonl] [--show_unclassified N]
"""

import json
import argparse
from collections import Counter

# ── 领域关键词表 ──────────────────────────────────────────────────────────────
# 每个领域对应文件名关键词和 query 关键词（均为小写）

DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "电商/零售": [
        "ecommerce", "e_commerce", "retail", "shop", "store", "order", "product",
        "cart", "purchase", "sales", "inventory", "sku", "merchant", "seller",
        "buyer", "customer", "商品", "订单", "购买", "零售", "店铺", "销售",
        "fashion_boutique", "startup_pitch", "digital_content", "color_management",
    ],
    "金融/银行": [
        "finance", "financial", "bank", "banking", "loan", "credit", "payment",
        "transaction", "investment", "stock", "fund", "insurance", "mortgage",
        "account", "balance", "interest", "金融", "银行", "贷款", "理财", "基金",
        "securities", "options_trading", "financial_news",
    ],
    "医疗/健康": [
        "medical", "health", "hospital", "patient", "doctor", "clinic", "drug",
        "disease", "diagnosis", "treatment", "pharmacy", "healthcare", "medicine",
        "医疗", "健康", "医院", "患者", "药品", "诊断",
        "pcos", "fertility", "animal_shelter", "emotion_recognition",
        "fitness", "personal_fitness", "activity_tracking", "workout",
    ],
    "教育/学术": [
        "education", "school", "student", "teacher", "course", "exam", "grade",
        "university", "college", "academic", "学生", "课程", "考试", "学校", "教育",
        "survey", "questionnaire", "research_data",
    ],
    "物流/供应链": [
        "logistics", "supply_chain", "warehouse", "shipping", "delivery", "freight",
        "inventory", "supplier", "物流", "供应链", "仓库", "配送", "运输",
    ],
    "交通/出行": [
        "traffic", "transport", "vehicle", "car", "bus", "train", "flight",
        "taxi", "ride", "driving", "交通", "出行", "车辆", "航班",
        "maritime_vessel", "vessel", "shipping_vessel", "car_rental",
        "bike_sharing", "bike", "cycling",
    ],
    "餐饮/食品": [
        "restaurant", "food", "menu", "recipe", "meal", "cuisine", "dining",
        "catering", "餐饮", "食品", "菜单", "美食", "餐厅",
    ],
    "房地产": [
        "real_estate", "property", "house", "apartment", "rent", "mortgage",
        "building", "estate", "房地产", "房屋", "租房", "楼盘",
    ],
    "人力资源/HR": [
        "hr", "human_resource", "employee", "salary", "payroll", "recruitment",
        "staff", "workforce", "attendance", "人力", "员工", "薪资", "招聘", "考勤",
    ],
    "科技/IT": [
        "software", "system", "server", "database", "network", "security",
        "api", "cloud", "tech", "technology", "科技", "系统", "网络", "安全",
        "dialogue_system", "bioinformatics", "pipeline", "nlp",
        "natural_language_processing", "captcha", "sensor", "security_event",
        "performance_benchmark", "eye_tracking", "benchmark", "evaluation",
        "configuration", "config",
        "machine_learning", "ml_experiment", "experiment_tracking",
        "authorization", "authentication", "browser_extension",
        "process_management", "scheduling", "cpu_instruction",
        "behavioral_experiment",
    ],
    "游戏/娱乐": [
        "game", "gaming", "player", "score", "level", "achievement", "quest",
        "entertainment", "游戏", "娱乐", "玩家", "关卡",
        "spell", "ability", "genshin", "pokemon", "pokemon_go",
    ],
    "环境/能源": [
        "environment", "energy", "climate", "weather", "pollution", "carbon",
        "renewable", "solar", "wind", "环境", "能源", "气候", "天气", "污染",
        "flood_risk", "urban_pluvial", "pluvial",
        "air_quality", "oceanographic", "meteorological", "marine_life",
        "shellfish", "concrete_mix", "aerospace", "propulsion",
        "astronomical", "observation_data",
    ],
    "政府/公共": [
        "government", "public", "policy", "regulation", "municipal", "civic",
        "政府", "公共", "政策", "法规", "市政",
        "election", "voter", "political_office", "representative",
    ],
    "农业/农村": [
        "agriculture", "farm", "crop", "livestock", "harvest", "农业", "农村",
        "农场", "作物", "畜牧",
        "squirrel_observation", "biological_sequence", "taxonomy",
        "genomic", "genomics",
    ],
    "体育/运动": [
        "sport", "sports", "athlete", "match", "tournament", "league", "team",
        "体育", "运动", "赛事", "联赛", "球队",
        "sailing", "football_club", "sailing_competition",
    ],
    "医学/生命科学": [
        "covid", "pandemic", "epidemiology", "mortality", "survival",
        "maritime_passenger", "titanic",
        "researcher_information", "research_profile",
        "socioeconomic", "population_statistics",
    ],
    "商业/企业管理": [
        "enterprise", "vendor", "contract", "resource_cost", "digital_marketing",
        "marketing_analytics", "campaign", "clothing_sizing", "measurement_tracking",
    ],
    "科学/探索": [
        "mars_exploration", "space_mission", "celestial", "astronomical_observation",
    ],
    "影视/传媒": [
        "film", "movie", "cinema", "director", "actor", "box_office", "disney",
        "simpson", "tv", "television", "media", "entertainment",
        "影视", "电影", "导演", "演员",
        "book_publishing", "book", "publishing",
    ],
    "电信/通信": [
        "telecom", "telecommunication", "signal", "network_measurement",
        "chat_application", "chat_settings",
        "电信", "通信", "信号",
    ],
    "法律/犯罪": [
        "crime", "criminal", "justice", "law", "legal", "police", "incident",
        "recidivism", "forensic",
        "犯罪", "法律", "警察", "司法",
    ],
    "经济/宏观": [
        "economic", "economics", "macro", "gdp", "demographic", "global_economy",
        "consumption", "savings", "expenditure",
        "经济", "宏观", "人口",
    ],
    "水利/资源": [
        "water_resource", "water_management", "hydrology",
        "水资源", "水利",
    ],
    "音乐/艺术": [
        "music", "song", "album", "artist", "band", "track", "playlist",
        "music_tracker", "shakespeare", "literature",
        "音乐", "艺术", "歌曲", "专辑",
    ],
    "地理/人口": [
        "world", "country", "geography", "population", "city", "region",
        "address", "demographic", "mondial", "geo",
        "地理", "人口", "城市", "国家",
    ],
    "图像/视觉": [
        "image", "vision", "object_detection", "bounding_box",
        "图像", "视觉",
    ],
    "医疗记录/EHR": [
        "synthea", "ehr", "immunization", "encounter", "procedure",
        "patient_record",
    ],
    "企业运营": [
        "works_cycles", "enterprise_resource", "erp", "work_order",
    ],
    "政治/立法": [
        "legislator", "congress", "senate", "politician", "legislation",
        "政治", "立法",
    ],
    "工业/制造": [
        "electronic_component", "component_specification", "manufacturing",
        "brewery", "craft_brewery",
        "工业", "制造", "电子元件",
    ],
    "科研/学术机构": [
        "research_grant", "grant", "collaboration", "institution",
        "科研", "科学研究",
    ],
    "体育/冰球": [
        "hockey", "nhl", "ice_hockey",
    ],
    "旅游/酒店": [
        "travel", "hotel", "tourism", "booking", "reservation", "destination",
        "旅游", "酒店", "预订", "景点", "出游",
    ],
    "社交/媒体": [
        "social", "media", "content", "post", "user", "follower", "like",
        "comment", "platform", "社交", "媒体", "内容", "用户",
    ],
}


def classify(text: str) -> str | None:
    """对单条文本（文件名 + query 拼接）进行领域分类，返回领域名或 None。"""
    text_lower = text.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                return domain
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="/Users/lichenxi/programs/query-filter/train/data/data.jsonl")
    parser.add_argument("--show_unclassified", type=int, default=0,
                        help="打印前 N 条未分类样本（默认不打印）")
    args = parser.parse_args()

    domain_counter: Counter = Counter()
    unclassified = []

    with open(args.data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            question = obj.get("question", "")
            # 从 attachments 中提取文件名
            filenames = []
            for att in obj.get("attachments", []):
                fname = att.get("file_name", "") or att.get("name", "")
                if fname:
                    filenames.append(fname)
            combined = " ".join(filenames) + " " + question
            domain = classify(combined)
            if domain:
                domain_counter[domain] += 1
            else:
                unclassified.append({
                    "filenames": filenames,
                    "question": question[:120],
                })

    total = sum(domain_counter.values()) + len(unclassified)
    print(f"\n{'='*55}")
    print(f"{'领域分布统计':^55}")
    print(f"{'='*55}")
    print(f"{'领域':<20}{'数量':>8}{'占比':>10}")
    print(f"{'-'*55}")
    for domain, count in domain_counter.most_common():
        pct = count / total * 100
        print(f"{domain:<20}{count:>8}{pct:>9.1f}%")
    print(f"{'-'*55}")
    unc = len(unclassified)
    print(f"{'未分类':<20}{unc:>8}{unc/total*100:>9.1f}%")
    print(f"{'合计':<20}{total:>8}{'100.0%':>10}")
    print(f"{'='*55}\n")

    if args.show_unclassified > 0:
        print(f"前 {args.show_unclassified} 条未分类样本：")
        print("-" * 55)
        for item in unclassified[:args.show_unclassified]:
            print(f"文件：{item['filenames']}")
            print(f"问题：{item['question']}")
            print()


if __name__ == "__main__":
    main()
