"""
Day 4: 海外客户邮件助手（综合实战项目）

业务场景：海外技术支持工程师收到的客户邮件
- 自动分析邮件意图
- 自动检索产品资料找答案
- 自动生成英文回复草稿
- 输出到屏幕供工程师审核

工作流：
1. 读邮件（用户提供）
2. 解析意图（售前/售后/技术/其他）
3. 提取关键问题
4. RAG 检索产品资料
5. 整合生成英文回复

工具集：
- analyze_email_intent（分析意图）
- extract_email_question（提取问题）
- search_product_knowledge（RAG 检索）
- generate_email_reply（生成回复）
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

# ============== 1. 加载 RAG ==============
print("=" * 60)
print("📚 加载 RAG 知识库...")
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
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
print("✓ RAG 向量库加载完成\n")

# ============== 2. LLM ==============
llm = ChatOpenAI(
    model="qwen-turbo",
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
print("✓ LLM 准备就绪\n")

# ============== 3. 工具：邮件意图分析 ==============
@tool
def analyze_email_intent(email_content: str) -> str:
    """分析客户邮件的意图。输入是英文邮件正文。
    返回邮件的意图类型（presales / postsales / technical / other）和紧急程度（high / medium / low）。

    意图类型说明：
    - presales: 售前咨询（询问产品、报价、方案）
    - postsales: 售后问题（已购买，遇到问题）
    - technical: 技术支持（需要技术参数、兼容性）
    - other: 其他（合作、感谢、闲聊）
    """
    # 这是一个简化版，真实项目可以用 LLM 分类
    email_lower = email_content.lower()

    intent = "other"
    if any(kw in email_lower for kw in ["quote", "price", "buy", "purchase", "rfp", "proposal", "quotation", "how much", "cost"]):
        intent = "presales"
    elif any(kw in email_lower for kw in ["issue", "problem", "not working", "broken", "error", "fail"]):
        intent = "postsales"
    elif any(kw in email_lower for kw in ["spec", "specification", "compatible", "datasheet", "manual", "configure"]):
        intent = "technical"

    # 紧急程度
    urgency = "medium"
    if any(kw in email_lower for kw in ["urgent", "asap", "immediately", "critical", "emergency"]):
        urgency = "high"
    elif any(kw in email_lower for kw in ["when you have time", "no rush", "fyi"]):
        urgency = "low"

    return f"意图: {intent}\n紧急程度: {urgency}"

# ============== 4. 工具：问题提取 ==============
@tool
def extract_email_question(email_content: str) -> str:
    """从客户邮件中提取核心问题。输入是英文邮件正文。
    返回客户最想问的 1-3 个关键问题（用英文）。"""
    # 用 LLM 提取（通过 prompt 而不是工具内部调用）
    # 简化版：基于关键词提取
    email_lower = email_content.lower()

    questions = []
    if "price" in email_lower or "cost" in email_lower or "how much" in email_lower:
        questions.append("What is the price of the product?")
    if "spec" in email_lower or "specification" in email_lower:
        questions.append("What are the technical specifications?")
    if "compatible" in email_lower or "support" in email_lower:
        questions.append("Is it compatible with [platform]?")
    if "ship" in email_lower or "delivery" in email_lower or "lead time" in email_lower:
        questions.append("What is the delivery time?")
    if "warranty" in email_lower or "guarantee" in email_lower:
        questions.append("What is the warranty policy?")
    if "demo" in email_lower or "trial" in email_lower:
        questions.append("Can we get a demo or trial?")

    if not questions:
        questions.append("General inquiry - need to identify the core question from context")

    return "Extracted questions:\n" + "\n".join(f"- {q}" for q in questions)

# ============== 5. 工具：RAG 检索 ==============
@tool
def search_product_knowledge(query: str) -> str:
    """从产品资料库中搜索相关信息。输入是搜索关键词（中文或英文），比如：
    - "A21S AI noise cancellation"
    - "30 person meeting room solution"
    - "VM33 video resolution"
    - "BYOM what is"
    返回最相关的 5 个资料片段（包含来源文件 + 页码）。"""
    docs = retriever.invoke(query)
    if not docs:
        return "资料库中没有找到相关信息。"

    results = []
    for i, doc in enumerate(docs, 1):
        source = os.path.basename(doc.metadata.get("source", "未知"))
        page = doc.metadata.get("page", "?")
        content = doc.page_content[:400].strip()
        results.append(f"[资料 {i}] Source: {source}, Page {page}\n{content}")

    return "\n\n".join(results)

# ============== 6. 工具：英文邮件生成 ==============
@tool
def generate_email_reply(params: str) -> str:
    """生成英文邮件回复草稿。输入是 JSON 字符串，格式：
    '{"customer_name": "Mr. Smith", "intent": "presales", "key_points": ["point1", "point2"], "context": "retrieved product info"}'
    返回完整的英文邮件草稿（Subject + Body）。"""
    try:
        data = json.loads(params)
        customer_name = data.get("customer_name", "Dear Customer")
        intent = data.get("intent", "general")
        key_points = data.get("key_points", [])
        context = data.get("context", "")
    except (json.JSONDecodeError, AttributeError, TypeError):
        return "参数格式错误。请传入 JSON: {'customer_name': 'XX', 'intent': 'presales', 'key_points': [...], 'context': '...'}"

    if intent == "presales":
        subject = "Re: Your Inquiry - Hamedal Solution Overview"
        body_template = """Dear {customer_name},

Thank you for your inquiry about our products. We are pleased to provide the following information:

{points}

We would be happy to schedule a product demonstration or technical discussion at your convenience. Please let us know your preferred time.

Best regards,
Hamedal Overseas Support Team
"""
    elif intent == "technical":
        subject = "Re: Technical Specifications - Hamedal Products"
        body_template = """Dear {customer_name},

Thank you for your technical inquiry. Please find the relevant specifications below:

{points}

For more detailed datasheets or to discuss specific use cases, please feel free to reach out.

Best regards,
Hamedal Technical Support Team
"""
    elif intent == "postsales":
        subject = "Re: Support Request - Hamedal Products"
        body_template = """Dear {customer_name},

Thank you for reaching out regarding the issue. Our team will investigate the following:

{points}

Could you please provide additional details (purchase date, serial number, troubleshooting steps already tried) so we can assist you more efficiently?

Best regards,
Hamedal Customer Support Team
"""
    else:
        subject = "Re: Your Message - Hamedal"
        body_template = """Dear {customer_name},

Thank you for your message. We acknowledge receipt and will respond accordingly.

{points}

Best regards,
Hamedal Team
"""

    points_text = "\n".join(f"• {p}" for p in key_points)
    body = body_template.format(customer_name=customer_name, points=points_text)

    return f"""Subject: {subject}

{body}"""

# ============== 7. 组装 Agent ==============
tools = [
    analyze_email_intent,
    extract_email_question,
    search_product_knowledge,
    generate_email_reply,
]

print(f"✓ 已注册 {len(tools)} 个工具：")
for t in tools:
    print(f"   - {t.name}")

print("\n" + "=" * 60)
print("🧠 组装邮件助手 Agent...")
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
print("✓ 邮件助手 Agent 组装完成\n")

# ============== 8. 邮件样本 ==============
SAMPLE_EMAILS = [
    {
        "from": "Mr. Smith (US law firm)",
        "content": """Dear Hamedal Team,

We are a mid-sized law firm in Chicago with 50 attorneys. We are planning to upgrade our 12 conference rooms for depositions and client meetings. We need:

1. High-quality video (4K if possible)
2. AI noise cancellation for clear recordings
3. Camera tracking when speaker moves
4. Compatible with our existing Zoom setup

Could you please provide:
- Product recommendations
- Pricing for 12 rooms
- Demo availability

Looking forward to your reply.

Best regards,
John Smith
Operations Manager
""",
    },
    {
        "from": "Ms. Mueller (German university)",
        "content": """Hello,

We are Technical University of Munich, planning hybrid teaching setup for 60 lecture halls. We need cameras with AI tracking and good audio pickup for both in-person and remote students. The solution must be GDPR compliant.

Can you send us a proposal with:
- Equipment list
- Technical specifications
- Implementation timeline

Thank you,
Anna Mueller
IT Director
""",
    },
    {
        "from": "Mr. Garcia (Spanish integrator)",
        "content": """Hi,

Quick question - is the A21S speakerphone compatible with Microsoft Teams? One of our clients wants to use it for a small meeting room. Also, what's the max daisy chain support?

Thanks,
Carlos Garcia
""",
    },
]

# ============== 9. 主循环 ==============
print("=" * 60)
print("🚀 海外客户邮件助手已启动！")
print("=" * 60)
print("\n选择模式：")
print("  1. 使用内置邮件样本（3 封）")
print("  2. 粘贴自己的客户邮件")
print("  3. 退出\n")

while True:
    mode = input("选择 (1/2/3): ").strip()

    if mode == "3":
        print("\n👋 拜拜！")
        break

    if mode == "1":
        print("\n" + "=" * 60)
        print("📧 内置邮件样本：")
        for i, email in enumerate(SAMPLE_EMAILS, 1):
            print(f"  {i}. {email['from']}")
        print("  0. 返回上级菜单")

        choice = input("\n选择邮件 (1/2/3/0): ").strip()
        if choice == "0":
            continue

        try:
            email = SAMPLE_EMAILS[int(choice) - 1]
        except (ValueError, IndexError):
            print("❌ 无效选择")
            continue

        print(f"\n📨 邮件来源: {email['from']}")
        print("=" * 60)
        print(email["content"])
        print("=" * 60)
        user_input = f"处理这封客户邮件：\n\n{email['content']}"

    elif mode == "2":
        print("\n粘贴客户邮件（输入空行结束）：")
        lines = []
        while True:
            line = input()
            if not line:
                break
            lines.append(line)
        user_input = f"处理这封客户邮件：\n\n" + "\n".join(lines)

    else:
        print("❌ 无效选择")
        continue

    print()
    try:
        result = agent_executor.invoke({"input": user_input})
        print(f"\n{'='*60}")
        print(f"📮 Agent 生成的邮件回复草稿：")
        print(f"{'='*60}")
        print(result["output"])
        print()
    except Exception as e:
        print(f"❌ 错误: {e}\n")