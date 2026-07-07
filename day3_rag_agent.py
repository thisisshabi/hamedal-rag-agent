"""
Day 3: RAG + Agent 融合
学习目标：
1. 把 RAG 检索变成 Agent 的一个工具
2. Agent 智能组合"RAG 查资料"+"其他工具"
3. 完整售前场景演示

业务场景：海外售前助手
- 用 RAG 查真实产品资料
- 用结构化工具计算报价
- 用 LLM 整合给出方案
"""
import sys
sys.path.insert(0, r"D:\RAGfile\agent_learning")
from load_key import *

import os
import json
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Chroma

# ============== 1. 加载 RAG 系统 ==============
print("=" * 60)
print("📚 加载 RAG 知识库（614 chunks）...")
print("=" * 60)

bge_embeddings = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vectorstore = Chroma(
    persist_directory=r"D:\RAGfile\rag_learning\chroma_db_bge",
    embedding_function=bge_embeddings,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
print("✓ RAG 向量库加载完成\n")

# ============== 2. LLM ==============
llm = ChatOpenAI(
    model="qwen-turbo",
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
print("✓ LLM 准备就绪\n")

# ============== 3. 工具 1：RAG 检索（核心） ==============
@tool
def search_product_knowledge(query: str) -> str:
    """从产品资料库中搜索相关信息。
    输入是搜索关键词或问题（中文或英文），比如：
    - "A21S 的 AI 降噪能力"
    - "30 人会议室推荐什么设备"
    - "VM33 视频分辨率"
    - "什么是 BYOM"
    返回最相关的 4 个资料片段（包含来源文件）。"""
    docs = retriever.invoke(query)
    if not docs:
        return "资料库中没有找到相关信息。"

    results = []
    for i, doc in enumerate(docs, 1):
        source = os.path.basename(doc.metadata.get("source", "未知"))
        page = doc.metadata.get("page", "?")
        content = doc.page_content[:300].strip()
        results.append(f"[资料 {i}] 来源: {source} 第 {page} 页\n{content}")

    return "\n\n".join(results)

# ============== 4. 工具 2：产品数据库（结构化） ==============
PRODUCT_DATABASE = {
    "A21S": {"name": "A21S Speakerphone", "type": "麦克风", "price_usd": 450, "ai_feature": "AI 2.0 降噪（300+ 噪声）", "max_daisy_chain": 8},
    "C30R": {"name": "C30R 360° Camera", "type": "摄像机", "price_usd": 1200, "ai_feature": "AI 自动构图 + 发言人跟踪", "max_daisy_chain": None},
    "V540D": {"name": "V540D UHD PTZ", "type": "摄像机", "price_usd": 1800, "ai_feature": "10x 光学变焦 + 低光优化", "max_daisy_chain": None},
    "VM20": {"name": "VM20 Streaming Camera", "type": "直播摄像机", "price_usd": 380, "ai_feature": "AI 跟踪", "max_daisy_chain": None},
    "AMix100S": {"name": "AMix100S Audio Mixer", "type": "音频混音器", "price_usd": 950, "ai_feature": "支持 8 路麦克风", "max_daisy_chain": None},
}

@tool
def lookup_product_price(product_code: str) -> str:
    """查询产品精确价格。输入是产品型号（字符串），比如 'A21S'、'C30R'。
    当用户问"XX 多少钱"、"XX 价格"时使用（查 RAG 资料可能不准，这里查结构化数据）。"""
    product = PRODUCT_DATABASE.get(product_code.upper())
    if not product:
        return f"未找到型号 {product_code}。常见型号：A21S / C30R / V540D / VM20 / AMix100S"
    return f"{product['name']}: ${product['price_usd']} USD"

@tool
def calculate_proposal_cost(items_json: str) -> str:
    """计算方案总价。输入是 JSON 格式的设备清单（字符串），比如：
    '[{"model":"A21S","qty":4},{"model":"C30R","qty":1}]'
    当用户问"总价多少"、"报价多少"时使用。"""
    try:
        items = json.loads(items_json)
    except json.JSONDecodeError:
        return f"JSON 格式错误。请使用: [{{'model': 'A21S', 'qty': 4}}]"

    total = 0
    breakdown = []
    for item in items:
        model = item.get("model", "").upper()
        qty = item.get("qty", 0)
        if model not in PRODUCT_DATABASE:
            return f"未知型号: {model}"
        if not isinstance(qty, int) or qty <= 0:
            return f"数量错误: {model}"
        subtotal = PRODUCT_DATABASE[model]["price_usd"] * qty
        total += subtotal
        breakdown.append(f"  {model} × {qty} = ${subtotal}")

    breakdown_str = "\n".join(breakdown)
    return f"报价明细：\n{breakdown_str}\n\n总价: ${total} USD"

# ============== 5. 工具 3：会议室规模推荐 ==============
@tool
def recommend_setup(num_people: str) -> str:
    """根据人数推荐会议室设备配置。输入是人数（数字字符串），比如 '5'、'10'、'20'。"""
    try:
        num = int(num_people)
    except (ValueError, TypeError):
        return f"人数参数错误: '{num_people}' 不是有效数字"

    if num <= 4:
        config = [{"model": "A11", "qty": 1}, {"model": "VM20", "qty": 1}]
        scenario = "Huddle Room (4 人以下)"
    elif num <= 10:
        config = [{"model": "C30R", "qty": 1}, {"model": "A21S", "qty": 2}]
        scenario = "Small Meeting Room (5-10 人)"
    elif num <= 25:
        config = [{"model": "V540D", "qty": 1}, {"model": "C30R", "qty": 1}, {"model": "A21S", "qty": 4}, {"model": "AMix100S", "qty": 1}]
        scenario = "Medium Meeting Room (11-25 人)"
    else:
        config = [{"model": "V540D", "qty": 2}, {"model": "C30R", "qty": 1}, {"model": "A21S", "qty": 6}, {"model": "AMix100S", "qty": 1}]
        scenario = "Large Meeting Room (25 人以上)"

    config_str = ", ".join(f"{item['model']}×{item['qty']}" for item in config)
    return f"推荐场景：{scenario}\n设备配置：{config_str}"

# ============== 6. 工具 4：客户需求解析 ==============
@tool
def parse_customer_requirements(description: str) -> str:
    """从客户描述中提取关键需求。输入是客户的需求描述（一段文字）。"""
    description_lower = description.lower()

    num_people = "未明确"
    keywords_num = {
        "10人": 10, "20人": 20, "30人": 30, "50人": 50, "60人": 60,
        "10 people": 10, "20 people": 20, "30 people": 30, "50 people": 50, "60 people": 60,
        "small": 5, "medium": 15, "large": 30, "huge": 50,
    }
    for keyword, num in keywords_num.items():
        if keyword in description_lower:
            num_people = num
            break

    scenario = "未明确"
    if any(kw in description_lower for kw in ["court", "legal", "law", "法院", "法庭", "律所", "诉讼"]):
        scenario = "法律/法庭"
    elif any(kw in description_lower for kw in ["school", "university", "education", "classroom", "lecture", "学校", "大学", "教室", "课堂", "教育"]):
        scenario = "教育"
    elif any(kw in description_lower for kw in ["直播", "live", "streaming", "podcast", "内容创作", "creator"]):
        scenario = "内容创作/直播"
    elif any(kw in description_lower for kw in ["企业", "office", "company", "会议室", "conference"]):
        scenario = "企业办公"

    features = []
    feature_map = {
        "ai 降噪": "AI 降噪", "noise cancel": "AI 降噪",
        "tracking": "AI 跟踪", "自动构图": "AI 跟踪", "auto-framing": "AI 跟踪",
        "4k": "4K 画质", "uhd": "4K 画质",
        "wireless": "无线", "daisy chain": "级联扩展",
    }
    for keyword, label in feature_map.items():
        if keyword in description_lower and label not in features:
            features.append(label)

    parts = [
        "解析结果：",
        f"- 人数：{num_people}",
        f"- 场景：{scenario}",
        f"- 关键功能：{', '.join(features) if features else '未明确'}",
    ]
    return "\n".join(parts)

# ============== 7. 工具 5：方案大纲生成 ==============
@tool
def generate_proposal_outline(params: str) -> str:
    """生成方案 PPT 大纲。输入是 JSON 字符串，格式：
    '{"scenario": "法律/法庭", "num_people": 30, "budget": "中"}'
    返回标准 5 页方案 PPT 的大纲。"""
    try:
        data = json.loads(params)
        scenario = data.get("scenario", "未指定")
        num_people = data.get("num_people", "未指定")
        budget = data.get("budget", "中")
    except (json.JSONDecodeError, AttributeError, TypeError):
        return "参数格式错误。请传入 JSON: {'scenario': 'XX', 'num_people': 30, 'budget': '中'}"

    return f"""📋 方案 PPT 大纲（{scenario}，{num_people} 人，预算：{budget}）

【Slide 1: Cover / 封面】
- 客户名称 + 项目名称
- Hamedal Logo
- 日期：{num_people} 人 {scenario} 会议方案

【Slide 2: Executive Summary / 摘要】
- 客户核心需求
- 推荐方案亮点（3 个 bullet）
- 预估投资范围

【Slide 3: Recommended Solution / 推荐方案】
- 设备清单表格（型号 + 数量 + 单价）
- 部署架构图
- 关键技术亮点（基于 RAG 检索的 AI 能力）

【Slide 4: Implementation Plan / 实施计划】
- Phase 1: 现场勘测（1 周）
- Phase 2: 设备安装（1-2 周）
- Phase 3: 调试培训（1 周）

【Slide 5: Why Hamedal / 我们的优势】
- AI 2.0 降噪技术（基于 RAG 真实资料）
- 全球客户案例
- 售后保障"""

# ============== 8. 组装 Agent ==============
tools = [
    search_product_knowledge,    # RAG 检索
    lookup_product_price,        # 查价格
    calculate_proposal_cost,     # 算总价
    recommend_setup,             # 推荐配置
    parse_customer_requirements, # 解析需求
    generate_proposal_outline,   # 出大纲
]

print(f"✓ 已注册 {len(tools)} 个工具：")
for t in tools:
    print(f"   - {t.name}")

print("\n" + "=" * 60)
print("🧠 组装 Agent...")
print("=" * 60)

prompt = hub.pull("hwchase17/react")

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt,
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=10,
)
print("✓ Agent 组装完成（含 RAG 工具）\n")

# ============== 9. 测试 ==============
print("=" * 60)
print("🚀 RAG + Agent 售前助手已启动！")
print("=" * 60)
print("\n试试这些场景：")
print("  1. A21S 是什么？有什么 AI 功能？")
print("  2. 30 人会议室推荐什么配置？要报价")
print("  3. 客户说：'意大利法院 30 人法庭会议，要 AI 降噪'。帮我完整方案")
print("  4. BYOM 是什么意思？适用什么场景？")
print("  输入 'quit' 退出\n")

while True:
    user_input = input("💬 销售/客户: ").strip()
    if not user_input or user_input.lower() in ("quit", "exit", "q"):
        print("\n👋 拜拜！")
        break

    print()
    try:
        result = agent_executor.invoke({"input": user_input})
        print(f"\n🤖 Agent 最终回答:\n{result['output']}\n")
    except Exception as e:
        print(f"❌ 错误: {e}\n")
    print("-" * 60)