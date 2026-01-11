# coding=utf-8

import json
import os
import time
import random
import re
import requests
import yaml
import difflib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import pytz

# === 0. 核心配置 ===
BASE_DIR = Path(__file__).resolve().parent
SIMILARITY_THRESHOLD = 0.6
DEFAULT_BROAD_CATEGORIES = {
    "社会民生": [
        "曝光", "回应", "调查", "通报", "网友", "发生", "导致", "原因", "男子", "女子", 
        "甚至", "建议", "提醒", "去世", "身亡", "发现", "医院", "学校", "警方", "判刑",
        "大爷", "大妈", "孩子", "学生", "老师", "医生", "司机", "乘客", "居民"
    ],
    "科技财经": [
        "股市", "A股", "跌", "涨", "银行", "黄金", "苹果", "华为", "小米", "AI", 
        "芯片", "发布", "手机", "微信", "支付宝", "马斯克", "特斯拉", "比亚迪", 
        "营收", "利润", "破产", "收购", "裁员", "大模型", "显卡", "游戏"
    ],
    "国际局势": [
        "美国", "俄", "乌", "以色列", "总统", "冲突", "袭击", "外交部", "宣布", 
        "战争", "制裁", "选举", "投票", "抗议", "示威", "大使馆", "联合国", "北约"
    ],
    "娱乐体育": [
        "明星", "电影", "电视剧", "演唱会", "夺冠", "输", "赢", "比赛", "奥运", 
        "官宣", "恋情", "离婚", "塌房", "歌手", "演员", "票房", "冠军", "金牌", 
        "国足", "篮球", "NBA", "网红", "直播"
    ]
}

# === 新增配置：指定需要生成独立MD汇总文档的分类 ===
# 你可以在这里添加或删除分类名称
TARGET_MD_TOPICS = ["社会民生", "科技财经", "国际局势"] 

# === 1. 基础工具函数 (保持不变) ===

def get_beijing_time():
    return datetime.now(pytz.timezone("Asia/Shanghai"))

def format_date_folder():
    return get_beijing_time().strftime("%Y年%m月%d日")

def format_time_filename():
    return get_beijing_time().strftime("%H时%M分")

def clean_title(title: str) -> str:
    if not isinstance(title, str):
        title = str(title)
    cleaned_title = title.replace("\n", " ").replace("\r", " ")
    cleaned_title = re.sub(r"\s+", " ", cleaned_title)
    return cleaned_title.strip()

def ensure_directory_exists(directory: str):
    Path(directory).mkdir(parents=True, exist_ok=True)

def get_output_path(subfolder: str, filename: str) -> str:
    date_folder = format_date_folder()
    output_dir = BASE_DIR / "output" / date_folder / subfolder
    ensure_directory_exists(str(output_dir))
    return str(output_dir / filename)

def load_config():
    config_path = BASE_DIR / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"请先在代码目录下创建 config.yaml 文件: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

# === 2. 数据获取类 (保持不变) ===

class DataFetcher:
    def __init__(self, proxy_url: Optional[str] = None):
        self.proxy_url = proxy_url

    def fetch_data(self, id_info, max_retries=2, min_retry_wait=3, max_retry_wait=5):
        if isinstance(id_info, tuple):
            id_value, alias = id_info
        else:
            id_value = id_info
            alias = id_value

        url = f"https://newsnow.busiyi.world/api/s?id={id_value}&latest"
        proxies = {"http": self.proxy_url, "https": self.proxy_url} if self.proxy_url else None
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Connection": "keep-alive",
        }

        retries = 0
        while retries <= max_retries:
            try:
                response = requests.get(url, proxies=proxies, headers=headers, timeout=10)
                response.raise_for_status()
                data_json = json.loads(response.text)
                if data_json.get("status") not in ["success", "cache"]:
                    raise ValueError(f"响应状态异常")
                print(f"获取 {alias} 成功")
                return response.text, id_value, alias
            except Exception as e:
                retries += 1
                if retries <= max_retries:
                    time.sleep(random.uniform(min_retry_wait, max_retry_wait))
                else:
                    print(f"请求 {alias} 失败: {e}")
                    return None, id_value, alias
        return None, id_value, alias

    def crawl_websites(self, ids_list, request_interval=1000):
        results = {}
        id_to_name = {}
        failed_ids = []
        for i, id_info in enumerate(ids_list):
            if isinstance(id_info, tuple):
                id_value, name = id_info
            else:
                id_value = id_info
                name = id_value
            id_to_name[id_value] = name
            response, _, _ = self.fetch_data(id_info)
            if response:
                try:
                    data = json.loads(response)
                    results[id_value] = {}
                    for index, item in enumerate(data.get("items", []), 1):
                        title = item["title"]
                        if title not in results[id_value]:
                            results[id_value][title] = {
                                "ranks": [index],
                                "url": item.get("url", ""),
                                "mobileUrl": item.get("mobileUrl", ""),
                            }
                except Exception:
                    failed_ids.append(id_value)
            else:
                failed_ids.append(id_value)
            if i < len(ids_list) - 1:
                time.sleep(request_interval / 1000)
        return results, id_to_name, failed_ids

# === 3. 核心业务逻辑 (修改部分) ===

def save_raw_data(results: Dict, id_to_name: Dict) -> str:
    """保存原始数据"""
    file_path = get_output_path("txt", f"{format_time_filename()}.txt")
    with open(file_path, "w", encoding="utf-8") as f:
        for id_value, title_data in results.items():
            name = id_to_name.get(id_value, id_value)
            f.write(f"{id_value} | {name}\n")
            sorted_titles = sorted(
                [(info["ranks"][0] if info["ranks"] else 999, title, info["url"]) 
                 for title, info in title_data.items()],
                key=lambda x: x[0]
            )
            for rank, title, url in sorted_titles:
                clean = clean_title(title)
                line = f"{rank}. {clean}"
                if url: line += f" [URL:{url}]"
                f.write(line + "\n")
            f.write("\n")
    print(f"✅ 原始数据已保存至: {file_path}")
    return file_path

def calculate_similarity(text1: str, text2: str) -> float:
    """计算两个字符串的相似度 (0-1)"""
    return difflib.SequenceMatcher(None, text1, text2).ratio()

def sanitize_filename(name: str) -> str:
    """【新增】清洗文件名，去除非法字符"""
    # 去除 Windows/Linux 文件名非法字符
    cleaned = re.sub(r'[\\/*?:"<>|]', "", name)
    # 去除换行符和多余空格
    cleaned = cleaned.replace('\n', '').replace('\r', '').strip()
    return cleaned

def analyze_topic_hotness(topic: str, items: List[Dict], keywords: List[str], output_dir: Path):
    """
    功能：对主题下的内容进行热点分析
    修改点：增加生成独立MD文件的逻辑
    """
    # 1. 基于关键词的初步聚类
    keyword_analysis = {}
    assigned_item_ids = set()

    for item in items:
        title = item["title"].lower()
        source = item["source"]
        item_id = item["raw_line"]
        
        matched_keyword = False
        for kw in keywords:
            kw_lower = kw.lower()
            if kw_lower in title:
                if kw not in keyword_analysis:
                    keyword_analysis[kw] = {"sources": set(), "items": []}
                
                keyword_analysis[kw]["sources"].add(source)
                if item not in keyword_analysis[kw]["items"]:
                    keyword_analysis[kw]["items"].append(item)
                    assigned_item_ids.add(item_id)
                matched_keyword = True
    
    hot_clusters = []
    for kw, data in keyword_analysis.items():
        hot_clusters.append({
            "keyword": kw,
            "source_count": len(data["sources"]),
            "sources": data["sources"],
            "items": data["items"]
        })

    # 2. 语义二次匹配
    for item in items:
        if item["raw_line"] in assigned_item_ids:
            continue

        best_cluster = None
        max_score = 0
        
        for cluster in hot_clusters:
            if not cluster["items"]: continue
            representative_title = cluster["items"][0]["title"]
            score = calculate_similarity(item["title"], representative_title)
            
            if score > SIMILARITY_THRESHOLD and score > max_score:
                max_score = score
                best_cluster = cluster

        if best_cluster:
            best_cluster["items"].append(item)
            best_cluster["sources"].add(item["source"])
            best_cluster["source_count"] = len(best_cluster["sources"])
            assigned_item_ids.add(item["raw_line"])

    # 3. 排序
    hot_clusters.sort(key=lambda x: (x["source_count"], len(x["items"])), reverse=True)

    # 4. 保存分析结果 (TXT汇总)
    if hot_clusters:
        analysis_file = output_dir / f"{topic}_热点分析.txt"
        with open(analysis_file, "w", encoding="utf-8") as f:
            f.write(f"=== {topic} 跨站热点分析 ===\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            for cluster in hot_clusters:
                if cluster["source_count"] < 2 and len(cluster["items"]) < 2:
                    continue

                f.write(f"🔥 热点聚合: 【{cluster['keyword']}】 (覆盖 {cluster['source_count']} 个站点, 共 {len(cluster['items'])} 条)\n")
                f.write(f"   涉及站点: {', '.join(cluster['sources'])}\n")
                
                sorted_items = sorted(cluster["items"], key=lambda x: x["raw_line"].split('.')[0])
                
                for item in sorted_items:
                    url_str = f"  [LINK: {item['url']}]" if item['url'] else ""
                    f.write(f"   - [{item['source']}] {item['title']}{url_str}\n")
                f.write("\n" + "-"*50 + "\n\n")
        
        print(f"  - 🔥 已生成热点分析: {analysis_file}")

        # === 【新增功能】生成独立的MD汇总文档 ===
        # 检查当前 topic 是否在用户指定的 TARGET_MD_TOPICS 中
        if topic in TARGET_MD_TOPICS:
            print(f"  - 正在为 {topic} 生成独立热点MD文档...")
            for cluster in hot_clusters:
                # 过滤：只处理有一定热度的新闻（至少2个站点或2条内容）
                if cluster["source_count"] < 2 and len(cluster["items"]) < 2:
                    continue
                
                # 准备文件名参数
                hot_val = cluster["source_count"] # 热度值（站点数）
                kw = sanitize_filename(cluster["keyword"]) # 关键词
                # 取第一条新闻标题作为主标题，并截取前20个字防止文件名过长
                first_title = sanitize_filename(cluster["items"][0]["title"])[:20]
                
                # 格式：热度值+关键词+第一个内容标题.md
                filename = f"{hot_val}热度_{kw}_{first_title}.md"
                md_path = output_dir / filename
                
                # 写入MD内容
                with open(md_path, "w", encoding="utf-8") as md:
                    md.write(f"# {cluster['items'][0]['title']}\n\n")
                    md.write(f"**关键词**: {cluster['keyword']}\n")
                    md.write(f"**热度指数**: 🔥 {hot_val} 个站点关注\n")
                    md.write(f"**涉及站点**: {', '.join(cluster['sources'])}\n")
                    md.write(f"**更新时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
                    md.write("## 详细报道汇总\n\n")
                    
                    sorted_items = sorted(cluster["items"], key=lambda x: x["raw_line"].split('.')[0])
                    
                    for idx, item in enumerate(sorted_items, 1):
                        md.write(f"### {idx}. [{item['source']}] {item['title']}\n")
                        if item['url']:
                            md.write(f"> 🔗 [点击查看原文]({item['url']})\n\n")
                        else:
                            md.write("> (暂无链接)\n\n")
                    
                    md.write("---\n*由自动脚本生成*\n")

def classify_and_save_topics(raw_file_path: str, topics_config: Dict):
    """
    读取本地txt文件，分类（用户配置+通用大类兜底），并进行热点分析
    """
    if not os.path.exists(raw_file_path):
        print("错误：找不到原始数据文件")
        return

    print(f"正在读取文件进行分类与分析: {raw_file_path}")
    
    # 1. 读取原始数据 (带URL提取)
    all_titles = []
    current_source = "未知来源"
    with open(raw_file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if " | " in line:
                current_source = line.split(" | ")[1]
                continue
            if re.match(r'^\d+\.', line):
                url_match = re.search(r'\[URL:(.*?)\]', line)
                url = url_match.group(1) if url_match else ""
                content = re.sub(r'^\d+\.\s*', '', line)
                content = re.sub(r'\s*\[URL:.*\]$', '', content)
                content = re.sub(r'\s*\[MOBILE:.*\]$', '', content)
                
                all_titles.append({
                    "source": current_source, 
                    "title": content, 
                    "url": url,
                    "raw_line": line
                })

    # 2. 合并分类配置
    processing_topics = topics_config.copy()
    for category, keywords in DEFAULT_BROAD_CATEGORIES.items():
        if category not in processing_topics:
            processing_topics[category] = keywords
        else:
            processing_topics[category] = list(set(processing_topics[category] + keywords))

    classified_results = {topic: [] for topic in processing_topics.keys()}
    unclassified_items = [] 

    # === 第一轮：精确关键词匹配 ===
    for item in all_titles:
        title_text = item["title"].lower()
        matched = False
        for topic, keywords in processing_topics.items():
            for keyword in keywords:
                if keyword.lower() in title_text:
                    classified_results[topic].append(item)
                    matched = True
                    break
            if matched: break
        
        if not matched:
            unclassified_items.append(item)

    # === 第二轮：语义相似度兜底 ===
    still_unclassified = []
    if unclassified_items:
        print(f"  - 正在对 {len(unclassified_items)} 条未分类新闻进行语义兜底...")
        for item in unclassified_items:
            title_text = item["title"].lower()
            best_topic = None
            max_score = 0
            
            for topic, keywords in processing_topics.items():
                for keyword in keywords:
                    score = calculate_similarity(title_text, keyword.lower())
                    if keyword.lower() in title_text: 
                        score = 1.0
                    if score > max_score:
                        max_score = score
                        best_topic = topic

            if max_score >= 0.45 and best_topic:
                classified_results[best_topic].append(item)
            else:
                still_unclassified.append(item)

    # 3. 保存分类文件 & 4. 热点分析
    date_folder = format_date_folder()
    topic_dir = BASE_DIR / "output" / date_folder / "分类"
    ensure_directory_exists(str(topic_dir))
    
    for topic, items in classified_results.items():
        if not items: continue
            
        # 保存基础分类文件
        topic_file = topic_dir / f"{topic}.txt"
        with open(topic_file, "w", encoding="utf-8") as f:
            f.write(f"=== {topic} ({len(items)}条) ===\n\n")
            for item in items:
                f.write(f"[{item['source']}] {item['raw_line']}\n")
        print(f"  - 已生成分类文件: {topic_file}")

        # === 关键点：执行热点分析 (含MD生成) ===
        analyze_topic_hotness(topic, items, processing_topics[topic], topic_dir)

    # 保存依然无法分类的新闻
    if still_unclassified:
        unclassified_file = topic_dir / "未分类.txt"
        with open(unclassified_file, "w", encoding="utf-8") as f:
            f.write(f"=== 未分类新闻 ({len(still_unclassified)}条) ===\n")
            f.write("说明：以下新闻未命中任何配置的关键词，且语义相似度过低。\n\n")
            for item in still_unclassified:
                f.write(f"[{item['source']}] {item['raw_line']}\n")
        print(f"  - ⚠️ 已保存未分类新闻: {unclassified_file}")

def main():
    print(f"当前代码根目录: {BASE_DIR}")
    try:
        config = load_config()
    except Exception as e:
        print(f"配置加载失败: {e}")
        return

    proxy = config["crawler"]["default_proxy"] if config["crawler"]["use_proxy"] else None
    fetcher = DataFetcher(proxy_url=proxy)
    ids = [(p["id"], p["name"]) for p in config["platforms"]]
    
    print("=== 开始抓取热点新闻 ===")
    results, id_to_name, _ = fetcher.crawl_websites(ids, request_interval=config["crawler"]["request_interval"])
    
    raw_file_path = save_raw_data(results, id_to_name)
    
    if "topics" in config and config["topics"]:
        print("\n=== 开始进行主题分类与热点分析 ===")
        classify_and_save_topics(raw_file_path, config["topics"])
    else:
        print("未配置 topics，跳过分类步骤")

if __name__ == "__main__":
    main()