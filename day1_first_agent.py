"""
Day 1: 你的第一个 Agent
学习目标：
1. 理解 Agent 的 4 个核心概念（Tool / LLM / Agent / ReAct）
2. 跑通一个有 3 个工具的 Agent
3. 看到 Agent 的"思考过程"

业务场景：模拟"AI 售前助手"
- 能查产品参数（calculator 模拟算配置）
- 能做简单的产品选型建议
- 能回答关于产品的问题
"""
import sys
sys.path.insert(0, r"D:\RAGfile\agent_learning")
from load_key import *  # 自动加载 API Key

import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub

# ============== 1. 定义 LLM（Agent 的大脑） ==============
print("=" * 60)
print("🤖 初始化 Agent 大脑（通义千问 qwen-turbo）...")
print("=" * 60)

llm = ChatOpenAI(
    model="qwen-turbo",
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
print("✓ LLM 准备就绪\n")

# ============== 2. 定义 3 个工具（Agent 的"手脚"） ==============

@tool
def calculator(expression: str) -> str:
    """用于数学计算。输入应该是一个合法的数学表达式，比如 '2+3*4' 或 '(10+5)/3'。
    当用户问"多少"、"计算"、"乘"、"加"、"减"、"除"等数学问题时使用。"""
    try:
        result = eval(expression)
        return f"计算结果: {result}"
    except Exception as e:
        return f"计算错误: {e}"

@tool
def recommend_meeting_room_setup(num_people: int) -> str:
    """根据参会人数推荐会议室设备配置。
    输入是人数（整数），比如 5、10、20、30。
    返回推荐的设备配置建议。"""
    if num_people <= 4:
        return f"""Huddle Room 配置（{num_people} 人）：
- 1× A11 Speakerphone（入门级麦克风）
- 1× VM20 摄像机
- USB 即插即用，无需额外配置"""
    elif num_people <= 10:
        return f"""Small Meeting Room 配置（{num_people} 人）：
- 1× C30R 360° 摄像机
- 2× A21S Speakerphone（级联）
- 1× NearHub S Series IWB（可选）"""
    elif num_people <= 25:
        return f"""Medium Meeting Room 配置（{num_people} 人）：
- 1× V540D UHD PTZ 摄像机
- 1× C30R 360° 备份
- 4× A21S Speakerphone（级联）
- 1× AMix100S 音频混音器"""
    else:
        return f"""Large Meeting Room 配置（{num_people} 人）：
- 2× V540D UHD PTZ 摄像机
- 1× C30R 全景备份
- 4-8× A21S Speakerphone（多机级联）
- 1× AMix100S 混音器
- 1× NearHub Rooms 管理平台"""

@tool
def get_current_date() -> str:
    """获取今天的日期。
    当用户问"今天几号"、"今天日期"、"现在是什么时候"时使用。"""
    from datetime import datetime
    return f"今天是 {datetime.now().strftime('%Y年%m月%d日')}"

# 工具列表
tools = [calculator, recommend_meeting_room_setup, get_current_date]
print(f"✓ 已注册 {len(tools)} 个工具：")
for t in tools:
    print(f"   - {t.name}: {t.description.split('。')[0]}")

# ============== 3. 创建 Agent ==============
print("\n" + "=" * 60)
print("🧠 组装 Agent...")
print("=" * 60)

# 加载 ReAct 提示词模板
prompt = hub.pull("hwchase17/react")

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt,
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,           # 关键：打印 Agent 的思考过程
    handle_parsing_errors=True,  # 容忍 LLM 输出格式错误
    max_iterations=5,       # 最多思考 5 步
)
print("✓ Agent 组装完成\n")

# ============== 4. 测试 Agent ==============
print("=" * 60)
print("🚀 你的第一个 Agent 已启动！")
print("=" * 60)
print("\n试试这些问题（从易到难）：")
print("  1. 简单：今天几号？")
print("  2. 单工具：8 人会议室推荐什么配置？")
print("  3. 单工具：计算 (200 * 3) + 50 等于多少？")
print("  4. 多步推理：一个 8 人会议室配 2 个设备，5 个会议室配多少个？")
print("  5. 综合：30 人会议室要多少台 A21S？")
print("  输入 'quit' 退出\n")

while True:
    user_input = input("💬 你: ").strip()
    if not user_input or user_input.lower() in ("quit", "exit", "q"):
        print("\n👋 拜拜！")
        break

    print()
    try:
        result = agent_executor.invoke({"input": user_input})
        print(f"\n🤖 Agent 最终回答: {result['output']}\n")
    except Exception as e:
        print(f"❌ 错误: {e}\n")
    print("-" * 60)