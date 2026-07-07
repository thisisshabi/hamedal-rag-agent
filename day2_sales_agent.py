"""
Day 2: 售前助手 Agent（5+ 工具版本，已修复类型 bug）
学习目标：
1. 5+ 个真实业务工具
2. 工具错误处理（参数容错）
3. 多工具协作
4. Agent 的"工具选择"策略
"""
import sys
sys.path.insert(0, r"D:\RAGfile\agent_learning")
from load_key import *

import os
import json
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub

# ============== 1. LLM ==============
print("=" * 60)
print("🤖 初始化 LLM...")
print("=" * 60)

llm = ChatOpenAI(
    model="qwen-turbo",
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
print("✓ LLM 准备就绪\n")

# ============== 2. 真实业务工具（5 个） ==============

# ---------- 产品数据库（模拟） ----------
PRODUCT_DATABASE = {
    "A21S": {"name": "A21S Speakerphone", "type": "麦克风", "price_usd": 450, "ai_feature": "AI 2.0 降噪（300+ 噪声）", "max_daisy_chain": 8},
    "C30R": {"name": "C30R 360° Camera", "type": "摄像机", "price_usd": 1200, "ai_feature": "AI 自动构图 + 发言人跟踪", "max_daisy_chain": None},
    "V540D": {"name": "V540D UHD PTZ", "type": "摄像机", "price_usd": 1800, "ai_feature": "10x 光学变焦 + 低光优化", "max_daisy_chain": None},
    "VM20": {"name": "VM20 Streaming Camera", "type": "直播摄像机", "price_usd": 380, "ai_feature": "AI 跟踪", "max_daisy_chain": None},
    "AMix100S": {"name": "AMix100S Audio Mixer", "type": "音频混音器", "price_usd": 950, "ai_feature": "支持 8 路麦克风", "max_daisy_chain": None},
}

@tool
def lookup_product(product_code: str) -> str:
    """查询产品参数和价格。输入是产品型号字符串，比如 'A21S'、'C30R'、'V540D'。
    当用户问"XX 产品多少钱"、"XX 产品参数"、"XX 有什么功能"时使用。"""
    product = PRODUCT_DATABASE.get(product_code.upper())
    if not product:
        return f"未找到型号 {product_code}。常见型号：A21S / C30R / V540D / VM20 / AMix100S"
    return f"""产品：{product['name']}
类型：{product['type']}
价格：${product['price_usd']}
AI 特性：{product['ai_feature']}
最大级联：{product['max_daisy_chain'] if product['max_daisy_chain'] else '不支持'}"""

@tool
def calculate_proposal_cost(items_json: str) -> str:
    """计算方案总价。输入是 JSON 格式的设备清单（字符串），比如：
    '[{"model":"A21S","qty":4},{"model":"C30R","qty":1}]'
    当用户问"总价多少"、"报价多少"、"总共多少钱"时使用。"""
    try:
        items = json.loads(items_json)
    except json.JSONDecodeError:
        return f"JSON 格式错误。请使用这种格式: [{{'model': 'A21S', 'qty': 4}}]"

    total = 0
    breakdown = []
    for item in items:
        model = item.get("model", "").upper()
        qty = item.get("qty", 0)
        if model not in PRODUCT_DATABASE:
            return f"未知型号: {model}"
        if not isinstance(qty, int) or qty <= 0:
            return f"数量错误: {model} 的数量应该是正整数"
        subtotal = PRODUCT_DATABASE[model]["price_usd"] * qty
        total += subtotal
        breakdown.append(f"  {model} × {qty} = ${subtotal}")

    breakdown_str = "\n".join(breakdown)
    return f"报价明细：\n{breakdown_str}\n\n总价: ${total} USD"

@tool
def recommend_setup(num_people: str) -> str:
    """根据人数推荐会议室设备配置。输入是人数（数字字符串），比如 '5'、'10'、'20'。
    返回推荐的型号和数量。"""
    try:
        num = int(num_people)
    except (ValueError, TypeError):
        return f"人数参数错误: '{num_people}' 不是有效数字，请输入纯数字"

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

@tool
def parse_customer_requirements(description: str) -> str:
    """从客户描述中提取关键需求。
    输入是客户的需求描述（一段文字）。
    返回提取出的：人数、场景、关键功能需求。"""
    description_lower = description.lower()

    # 提取人数
    num_people = "未明确"
    keywords_num = {
        "10人": 10, "20人": 20, "30人": 30, "50人": 50,
        "10 people": 10, "20 people": 20, "30 people": 30, "50 people": 50,
        "10 ppl": 10, "small": 5, "medium": 15, "large": 30, "huge": 50,
    }
    for keyword, num in keywords_num.items():
        if keyword in description_lower:
            num_people = num
            break

    # 提取场景
    scenario = "未明确"
    if any(kw in description_lower for kw in ["court", "legal", "law", "法院", "法庭", "律所", "诉讼"]):
        scenario = "法律/法庭"
    elif any(kw in description_lower for kw in ["school", "university", "education", "classroom", "lecture", "学校", "大学", "教室", "课堂", "教育"]):
        scenario = "教育"
    elif any(kw in description_lower for kw in ["hospital", "clinic", "medical", "医院", "诊所", "医疗"]):
        scenario = "医疗"
    elif any(kw in description_lower for kw in ["直播", "live", "streaming", "podcast", "内容创作", "creator"]):
        scenario = "内容创作/直播"
    elif any(kw in description_lower for kw in ["企业", "office", "company", "会议室", "conference"]):
        scenario = "企业办公"

    # 提取关键功能
    features = []
    feature_map = {
        "ai 降噪": "AI 降噪", "noise cancel": "AI 降噪",
        "tracking": "AI 跟踪", "自动构图": "AI 跟踪", "auto-framing": "AI 跟踪",
        "4k": "4K 画质", "uhd": "4K 画质",
        "wireless": "无线", "daisy chain": "级联扩展",
        "zoom": "Zoom 兼容", "teams": "Teams 兼容", "webex": "Webex 兼容",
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

@tool
def generate_proposal_outline(params: str) -> str:
    """生成方案 PPT 大纲。输入是 JSON 字符串，格式：
    '{"scenario": "法律/法庭", "num_people": 30}'
    返回标准 5 页方案 PPT 的大纲。"""
    try:
        data = json.loads(params)
        scenario = data.get("scenario", "未指定")
        num_people = data.get("num_people", "未指定")
    except (json.JSONDecodeError, AttributeError, TypeError):
        # 容错：尝试从字符串中提取
        scenario = "未指定"
        num_people = "未指定"
        return f"参数格式错误。请传入 JSON: '{{'scenario': 'XX', 'num_people': 30}}'"

    return f"""📋 方案 PPT 大纲（{scenario}，{num_people} 人）

【Slide 1: Cover / 封面】
- 客户名称 + 项目名称
- Hamedal Logo
- 日期

【Slide 2: Executive Summary / 摘要】
- 客户核心需求（1-2 句话）
- 推荐方案亮点（3 个 bullet）
- 预估投资范围

【Slide 3: Recommended Solution / 推荐方案】
- 设备清单表格
- 部署架构图
- 关键技术亮点

【Slide 4: Implementation Plan / 实施计划】
- Phase 1: 现场勘测（1 周）
- Phase 2: 设备安装（1-2 周）
- Phase 3: 调试培训（1 周）
- Phase 4: 售后支持

【Slide 5: Why Hamedal / 我们的优势】
- AI 2.0 降噪技术
- 全球客户案例
- 售后保障"""

# 工具列表
tools = [lookup_product, calculate_proposal_cost, recommend_setup, parse_customer_requirements, generate_proposal_outline]
print(f"✓ 已注册 {len(tools)} 个工具：")
for t in tools:
    print(f"   - {t.name}")

# ============== 3. 创建 Agent ==============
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
    max_iterations=8,
)
print("✓ Agent 组装完成\n")

# ============== 4. 测试 ==============
print("=" * 60)
print("🚀 售前助手 Agent 已启动！")
print("=" * 60)
print("\n试试这些场景：")
print("  1. A21S 这个产品多少钱？有什么功能？")
print("  2. 20 人会议室推荐什么配置？")
print("  3. 一个 20 人会议室推荐配置并报价")
print("  4. 客户说：'意大利法院 30 人法庭会议，要 AI 降噪'。解析需求并出方案")
print("  5. 客户说：'学校混合教学 60 人阶梯教室'。解析需求并生成方案大纲")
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