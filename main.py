# coding=utf-8

import json
import os
import time
import random
import re
import requests
import yaml
import difflib  # 新增：用于计算文本相似度
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import pytz

# === 0. 核心配置 ===
BASE_DIR = Path(__file__).resolve().parent
SIMILARITY_THRESHOLD = 0.6  # 语义兜底匹配的相似度阈值 (0-1)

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

def analyze_topic_hotness(topic: str, items: List[Dict], keywords: List[str], output_dir: Path):
    """
    功能：对主题下的内容进行热点分析
    逻辑：统计同一个关键词在不同站点出现的次数
    """
    # 结构: { "关键词": { "sources": {"微博", "知乎"}, "items": [item1, item2] } }
    keyword_analysis = {}

    for item in items:
        title = item["title"].lower()
        source = item["source"]
        
        # 遍历该主题的所有关键词，看这条新闻命中了哪些
        for kw in keywords:
            kw_lower = kw.lower()
            if kw_lower in title:
                if kw not in keyword_analysis:
                    keyword_analysis[kw] = {"sources": set(), "items": []}
                
                keyword_analysis[kw]["sources"].add(source)
                # 避免同一条新闻重复添加（如果标题里有多个相同的词）
                if item not in keyword_analysis[kw]["items"]:
                    keyword_analysis[kw]["items"].append(item)

    # 筛选出至少在 2 个不同站点出现的关键词，或者虽然只有1个站点但有多条新闻
    hot_clusters = []
    for kw, data in keyword_analysis.items():
        source_count = len(data["sources"])
        # 只有当关键词在不同站点出现，或者总条数较多时才算热点
        if source_count >= 1: 
            hot_clusters.append({
                "keyword": kw,
                "source_count": source_count,
                "sources": list(data["sources"]),
                "items": data["items"]
            })

    # 排序：优先按站点数量降序，其次按新闻总数降序
    hot_clusters.sort(key=lambda x: (x["source_count"], len(x["items"])), reverse=True)

    # 保存分析结果
    if hot_clusters:
        analysis_file = output_dir / f"{topic}_热点分析.txt"
        with open(analysis_file, "w", encoding="utf-8") as f:
            f.write(f"=== {topic} 跨站热点分析 ===\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            for cluster in hot_clusters:
                # 只展示至少有2个站点，或者单站点但有多条新闻的
                if cluster["source_count"] < 2 and len(cluster["items"]) < 2:
                    continue

                f.write(f"🔥 关键词: 【{cluster['keyword']}】 (覆盖 {cluster['source_count']} 个站点)\n")
                f.write(f"   涉及站点: {', '.join(cluster['sources'])}\n")
                
                # 对该关键词下的新闻按排名排序（假设raw_line开头是排名）
                sorted_items = sorted(cluster["items"], key=lambda x: x["raw_line"].split('.')[0])
                
                for item in sorted_items:
                    f.write(f"   - [{item['source']}] {item['title']}\n")
                f.write("\n" + "-"*50 + "\n\n")
        
        print(f"  - 🔥 已生成热点分析: {analysis_file}")

def classify_and_save_topics(raw_file_path: str, topics_config: Dict):
    """读取本地txt文件，分类，兜底匹配，并进行热点分析"""
    if not os.path.exists(raw_file_path):
        print("错误：找不到原始数据文件")
        return

    print(f"正在读取文件进行分类与分析: {raw_file_path}")
    
    # 1. 读取原始数据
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
                content = re.sub(r'^\d+\.\s*', '', line)
                content = re.sub(r'\s*\[URL:.*\]$', '', content)
                content = re.sub(r'\s*\[MOBILE:.*\]$', '', content)
                all_titles.append({"source": current_source, "title": content, "raw_line": line})

    # 2. 分类 (精确匹配 + 语义兜底)
    classified_results = {topic: [] for topic in topics_config.keys()}
    unclassified_items = [] # 暂存未匹配项

    # 第一轮：精确关键词匹配
    for item in all_titles:
        title_text = item["title"].lower()
        matched = False
        for topic, keywords in topics_config.items():
            for keyword in keywords:
                if keyword.lower() in title_text:
                    classified_results[topic].append(item)
                    matched = True
                    break
            if matched: break
        
        if not matched:
            unclassified_items.append(item)

    # 第二轮：语义相似度兜底 (针对未匹配项)
    if unclassified_items:
        print(f"  - 正在对 {len(unclassified_items)} 条未分类新闻进行语义兜底...")
        for item in unclassified_items:
            title_text = item["title"].lower()
            best_topic = None
            max_score = 0
            
            for topic, keywords in topics_config.items():
                # 拿标题去和该主题下的每个关键词比对相似度
                for keyword in keywords:
                    # 使用 difflib 计算相似度
                    score = calculate_similarity(title_text, keyword.lower())
                    # 如果关键词很短而标题很长，相似度会偏低，这里做一个简单的加权
                    # 如果关键词包含在标题里（虽然第一轮没匹配到，可能是大小写或特殊符问题），分数为1
                    if keyword.lower() in title_text: 
                        score = 1.0
                    
                    if score > max_score:
                        max_score = score
                        best_topic = topic

            # 如果最高相似度超过阈值，则归入该类
            if max_score >= SIMILARITY_THRESHOLD and best_topic:
                classified_results[best_topic].append(item)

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

        # === 新增：执行热点分析 ===
        analyze_topic_hotness(topic, items, topics_config[topic], topic_dir)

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