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

# === 新增依赖 ===
import numpy as np
try:
    import torch
    from sentence_transformers import SentenceTransformer, util
    from bs4 import BeautifulSoup
    # === 修改点 1: 引入 html2text 用于保留格式、图片和表格 ===
    import html2text
except ImportError:
    print("请先安装依赖: pip install sentence-transformers numpy torch beautifulsoup4 html2text")
    exit()

# === 0. 核心配置 ===
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "text2vec-base-chinese" 
ONLINE_MODEL_NAME = "shibing624/text2vec-base-chinese"

SIMILARITY_THRESHOLD = 0.65 
CLASSIFICATION_THRESHOLD = 0.40 

DEFAULT_BROAD_CATEGORIES = {
    "科技": ["人工智能, AI, 芯片, 半导体, 华为, 苹果, 手机数码, 互联网大厂, 黑科技, 机器人, 5G, 创新发布, 软件系统, 程序员, 算法"],
    "财经": ["股票, A股, 股市跌涨, 基金, 银行理财, 黄金, 汇率, 企业营收, 破产收购, 裁员降薪, 经济数据, 投资消费, 金融市场, 上市IPO"],
    "政治": ["政策法规, 官方会议, 领导人考察, 改革措施, 纪委通报, 贪腐调查, 基层治理, 人事任免, 政府工作, 制度建设"],
    "教育": ["学校, 老师学生, 高考中考, 考研, 招生录取, 校园生活, 课程教材, 学术研究, 论文, 教育部, 培训机构, 寒暑假"],
    "娱乐": ["明星八卦, 绯闻恋情, 离婚出轨, 塌房丑闻, 演唱会, 综艺节目, 娱乐圈, 狗仔爆料, 粉丝应援, 歌手偶像"],
    "影视": ["电影票房, 电视剧, 网剧, 影评, 上映定档, 导演演员, 剧集剧情, 动画动漫, 影视奖项, 预告片"],
    "体育": ["奥运会, 足球, 篮球, NBA, 夺冠金牌, 比赛输赢, 运动员, 国家队, 体育赛事, 乒乓球, 排球, 俱乐部"],
    "国际": ["国际局势, 外交关系, 总统选举, 联合国, 跨国冲突, 恐怖袭击, 示威游行, 制裁抗议, 美国欧洲, 全球热点"],
    "军事": ["国防军事, 武器装备, 航母战机, 导弹演习, 部队军人, 战争冲突, 军事战略, 边境巡逻, 军工科技"],
    "汽车": ["新能源汽车, 电动车, 车型发布, 汽车销量, 试驾评测, 降价促销, 车企动态, 自动驾驶, 交通事故, 购车指南"],
    "房产": ["房价走势, 楼市调控, 房地产开发, 烂尾楼, 房贷利率, 业主维权, 小区物业, 租房市场, 土地拍卖, 购房政策"],
    "游戏": ["电子竞技, 游戏攻略, 手游端游, 夺冠比赛, 职业选手, 版本更新, Steam, 游戏版号, 游戏主播, 虚拟世界"],
    "健康": ["医疗健康, 养生保健, 疾病治疗, 医院医生, 病毒疫情, 饮食营养, 心理健康, 药品安全, 医学科普, 身体检查"],
    "历史": ["考古发现, 文物保护, 历史人物, 古代朝代, 博物馆, 遗址发掘, 历史事件, 文化遗产, 传统文化, 史料记载"]
}

TARGET_MD_TOPICS = ["科技", "财经", "国际"] 

# === 1. 模型加载与自动下载逻辑 ===

def load_model():
    global embedder
    if MODEL_PATH.exists():
        print(f"✅ 正在加载本地模型: {MODEL_PATH} ...")
        try:
            embedder = SentenceTransformer(str(MODEL_PATH))
            print("模型加载完成！")
        except Exception as e:
            print(f"❌ 本地模型加载失败: {e}")
            download_model()
    else:
        print(f"⚠️ 本地模型不存在: {MODEL_PATH}")
        download_model()

def download_model():
    global embedder
    print(f"⬇️ 开始自动下载模型: {ONLINE_MODEL_NAME}")
    try:
        embedder = SentenceTransformer(ONLINE_MODEL_NAME)
        ensure_directory_exists(str(MODEL_PATH))
        embedder.save(str(MODEL_PATH))
        print(f"✅ 模型已下载并保存至: {MODEL_PATH}")
    except Exception as e:
        print(f"❌ 模型下载失败: {e}")
        exit()

# === 2. 基础工具函数 ===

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
        return {"crawler": {"use_proxy": False, "request_interval": 1000}, "platforms": []}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

# === 3. 向量缓存管理 ===

def get_vector_cache_path() -> Path:
    date_folder = format_date_folder()
    cache_dir = BASE_DIR / "output" / date_folder
    ensure_directory_exists(str(cache_dir))
    return cache_dir / "vectors_cache.json"

def load_vector_cache() -> Dict[str, List[float]]:
    cache_path = get_vector_cache_path()
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def save_vector_cache(cache_data: Dict[str, List[float]]):
    cache_path = get_vector_cache_path()
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False)
    except Exception as e:
        print(f"⚠️ 保存缓存失败: {e}")

def get_embeddings_with_cache(titles: List[str]) -> Dict[str, np.ndarray]:
    cache = load_vector_cache()
    title_to_embedding = {}
    missing_titles = []

    for title in titles:
        if title in cache:
            title_to_embedding[title] = np.array(cache[title], dtype=np.float32)
        else:
            missing_titles.append(title)

    if missing_titles:
        print(f"⚡ 需要计算 {len(missing_titles)} 条新标题的向量...")
        new_embeddings = embedder.encode(missing_titles, convert_to_numpy=True)
        for title, emb in zip(missing_titles, new_embeddings):
            title_to_embedding[title] = emb
            cache[title] = emb.tolist()
        save_vector_cache(cache)
    
    return title_to_embedding

# === 4. 数据获取类 ===

class DataFetcher:
    def __init__(self, proxy_url: Optional[str] = None):
        self.proxy_url = proxy_url

    def fetch_data(self, id_info, max_retries=2):
        if isinstance(id_info, tuple):
            id_value, alias = id_info
        else:
            id_value = id_info
            alias = id_value

        url = f"https://newsnow.busiyi.world/api/s?id={id_value}&latest"
        proxies = {"http": self.proxy_url, "https": self.proxy_url} if self.proxy_url else None
        headers = {"User-Agent": "Mozilla/5.0"}

        retries = 0
        while retries <= max_retries:
            try:
                response = requests.get(url, proxies=proxies, headers=headers, timeout=10)
                response.raise_for_status()
                data_json = json.loads(response.text)
                if data_json.get("status") not in ["success", "cache"]:
                    raise ValueError("Status error")
                print(f"获取 {alias} 成功")
                return response.text, id_value, alias
            except Exception:
                retries += 1
                time.sleep(2)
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

# === 5. 核心业务逻辑 ===

def save_raw_data(results: Dict, id_to_name: Dict) -> str:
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

def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/*?:"<>|]', "", name)
    cleaned = cleaned.replace('\n', '').replace('\r', '').strip()
    return cleaned

# === 修改点 2: 使用 html2text 保留图片、表格和格式 ===
def fetch_url_content(url: str) -> str:
    """抓取网页并转换为 Markdown，增强了对特定网站（如华尔街见闻）的解析"""
    if not url:
        return "无链接"
    
    # 模拟更真实的浏览器 Headers
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        "Cookie": "wscn_uuid=guest;" # 简单的 Cookie 有时能绕过基础检查
    }
    
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        resp.encoding = resp.apparent_encoding
        
        soup = BeautifulSoup(resp.text, 'html.parser')
        
        # 移除干扰元素
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'iframe', 'noscript', 'svg', 'button']):
            tag.decompose()
            
        content_node = None
        
        # --- 针对特定网站的规则 ---
        if "wallstreetcn.com" in url:
            # 华尔街见闻通常在 rich-text 或 article-body 中
            content_node = soup.find('div', class_='rich-text') or soup.find('div', class_='article-body')
        
        # --- 通用规则：如果上面没找到，尝试常见的内容容器 ---
        if not content_node:
            # 常见的正文 class 列表
            common_classes = [
                'article-content', 'article_content', 'post-content', 'entry-content', 
                'rich_media_content', 'main-text', 'content-main', 'article-body'
            ]
            for cls in common_classes:
                content_node = soup.find(class_=cls)
                if content_node:
                    break
        
        # --- 兜底规则：找 article 标签 ---
        if not content_node:
            content_node = soup.find('article')

        # --- 最终兜底：使用 body ---
        target_html = str(content_node) if content_node else str(soup.body) if soup.body else str(soup)

        # 转换为 Markdown
        converter = html2text.HTML2Text()
        converter.ignore_links = False
        converter.ignore_images = False
        converter.ignore_tables = False
        converter.body_width = 0
        converter.protect_links = True
        
        markdown_content = converter.handle(target_html)
        markdown_content = re.sub(r'\n\s*\n', '\n\n', markdown_content)
        
        if len(markdown_content) < 50:
            return f"内容过短，可能抓取失败或为纯图/视频。原始长度: {len(resp.text)}"
            
        return markdown_content.strip()

    except Exception as e:
        return f"内容抓取失败: {str(e)}"

def analyze_topic_hotness(topic: str, items: List[Dict], embedding_map: Dict[str, np.ndarray], output_dir: Path):
    if not items: return

    titles = [item["title"] for item in items]
    embeddings = np.stack([embedding_map[t] for t in titles])
    embeddings_tensor = torch.tensor(embeddings)

    clusters = util.community_detection(embeddings_tensor, min_community_size=1, threshold=SIMILARITY_THRESHOLD)

    hot_clusters = []
    for cluster_indices in clusters:
        cluster_items = [items[i] for i in cluster_indices]
        sources = set(item["source"] for item in cluster_items)
        representative_title = min([item["title"] for item in cluster_items], key=len)

        hot_clusters.append({
            "keyword": representative_title,
            "source_count": len(sources),
            "sources": sources,
            "items": cluster_items
        })

    hot_clusters.sort(key=lambda x: (x["source_count"], len(x["items"])), reverse=True)

    analysis_file = output_dir / f"{topic}_热点分析.txt"
    with open(analysis_file, "w", encoding="utf-8") as f:
        f.write(f"=== {topic} 跨站热点分析 ===\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        for cluster in hot_clusters:
            if cluster["source_count"] < 2 and len(cluster["items"]) < 2:
                continue
            f.write(f"🔥 热点: 【{cluster['keyword']}】 (覆盖 {cluster['source_count']} 站)\n")
            for item in cluster["items"]:
                f.write(f"   - [{item['source']}] {item['title']}\n")
            f.write("\n")

    # 生成 MD 文档
    if topic in TARGET_MD_TOPICS:
        for cluster in hot_clusters:
            if cluster["source_count"] < 2 and len(cluster["items"]) < 2:
                continue
            
            hot_val = cluster["source_count"]
            kw = sanitize_filename(cluster["keyword"])[:15]
            first_title = sanitize_filename(cluster["items"][0]["title"])[:20]
            
            filename = f"{hot_val}热度_{kw}_{first_title}.md"
            md_path = output_dir / filename
            
            print(f"    > 正在生成MD并抓取内容(含图表): {filename} ...")
            
            with open(md_path, "w", encoding="utf-8") as md:
                md.write(f"# {cluster['items'][0]['title']}\n\n")
                md.write(f"**热度指数**: 🔥 {hot_val} 个站点关注\n")
                md.write(f"**涉及站点**: {', '.join(cluster['sources'])}\n")
                md.write("## 详细报道\n\n")
                for idx, item in enumerate(cluster["items"], 1):
                    md.write(f"### {idx}. [{item['source']}] {item['title']}\n")
                    if item['url']:
                        md.write(f"> 🔗 [原文链接]({item['url']})\n\n")
                        
                        # === 抓取并追加带格式的内容 ===
                        md.write("**摘要/正文内容**:\n\n")
                        content = fetch_url_content(item['url'])
                        md.write(content)
                        md.write("\n\n---\n\n")
                        time.sleep(0.5)

def classify_and_save_topics(raw_file_path: str):
    if not os.path.exists(raw_file_path):
        print("错误：找不到原始数据文件")
        return

    print(f"正在读取文件并进行向量化分类: {raw_file_path}")
    
    all_items = []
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
                
                all_items.append({
                    "source": current_source, 
                    "title": content, 
                    "url": url,
                    "raw_line": line
                })

    if not all_items:
        return

    titles = [item["title"] for item in all_items]
    embedding_map = get_embeddings_with_cache(titles)

    print("正在计算分类语义中心...")
    category_embeddings = {}
    for cat, keywords in DEFAULT_BROAD_CATEGORIES.items():
        anchor_text = ",".join(keywords)
        category_embeddings[cat] = embedder.encode(anchor_text, convert_to_tensor=True)
    
    cat_names = list(category_embeddings.keys())
    cat_matrix = torch.stack([category_embeddings[name] for name in cat_names])

    title_embeddings_list = [embedding_map[t] for t in titles]
    title_embeddings_tensor = torch.tensor(np.stack(title_embeddings_list))

    classified_results = {k: [] for k in DEFAULT_BROAD_CATEGORIES.keys()}
    unclassified_items = []

    cos_scores = util.cos_sim(title_embeddings_tensor, cat_matrix)

    for i, item in enumerate(all_items):
        scores = cos_scores[i]
        best_score_idx = torch.argmax(scores).item()
        best_score = scores[best_score_idx].item()
        best_category = cat_names[best_score_idx]

        if best_score >= CLASSIFICATION_THRESHOLD:
            classified_results[best_category].append(item)
        else:
            unclassified_items.append(item)

    date_folder = format_date_folder()
    base_topic_dir = BASE_DIR / "output" / date_folder / "分类"
    ensure_directory_exists(str(base_topic_dir))
    
    for topic, items in classified_results.items():
        if not items: continue
        
        # 创建大类文件夹
        specific_topic_dir = base_topic_dir / topic
        ensure_directory_exists(str(specific_topic_dir))
            
        topic_file = specific_topic_dir / f"{topic}_汇总.txt"
        with open(topic_file, "w", encoding="utf-8") as f:
            f.write(f"=== {topic} ({len(items)}条) ===\n\n")
            for item in items:
                f.write(f"[{item['source']}] {item['raw_line']}\n")
        print(f"  - 已生成分类文件: {topic_file}")

        analyze_topic_hotness(topic, items, embedding_map, specific_topic_dir)

    if unclassified_items:
        unclassified_file = base_topic_dir / "未分类.txt"
        with open(unclassified_file, "w", encoding="utf-8") as f:
            for item in unclassified_items:
                f.write(f"[{item['source']}] {item['raw_line']}\n")

def main():
    load_model()
    try:
        config = load_config()
    except Exception:
        return

    proxy = config["crawler"].get("default_proxy") if config["crawler"].get("use_proxy") else None
    fetcher = DataFetcher(proxy_url=proxy)
    
    ids = [(p["id"], p["name"]) for p in config.get("platforms", [])]
    
    if ids:
        print("=== 开始抓取热点新闻 ===")
        results, id_to_name, _ = fetcher.crawl_websites(ids, request_interval=config["crawler"].get("request_interval", 1000))
        raw_file_path = save_raw_data(results, id_to_name)
    else:
        txt_dir = BASE_DIR / "output" / format_date_folder() / "txt"
        if txt_dir.exists():
            files = sorted(txt_dir.glob("*.txt"), key=os.path.getmtime, reverse=True)
            if files:
                raw_file_path = str(files[0])
            else:
                return
        else:
            return
    
    print("\n=== 开始进行语义分类与热点分析 ===")
    classify_and_save_topics(raw_file_path)

if __name__ == "__main__":
    main()