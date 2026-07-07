# 海外产品智能助手 (Overseas Product RAG + Agent)

> 实习期间自主发起的 AI 提效项目：把 45 份产品 PDF + 1 份 79 页 Webinar PPT 做成能自动回答、能做方案的 AI 助手。

![GitHub stars](https://img.shields.io/github/stars/thisisshabi/hamedal-rag-agent)
![GitHub forks](https://img.shields.io/github/forks/thisisshabi/hamedal-rag-agent)
![License](https://img.shields.io/badge/license-MIT-blue)

---

## 📖 项目背景

我在**杭州蛙声科技有限公司（Hamedal）** 实习期间做海外技术支持，发现一个真实痛点：

> 每次客户问产品参数（"VM33 分辨率多少？"、"A21S 支持几台级联？"），
> 我都要花 3-5 分钟翻 PDF 查资料；准备 Webinar 备课也要把这些参数背下来。
> **每周累计要花 4-5 小时** 在重复查资料上。

既然公司是做 AI 音视频产品的，我就想——**能不能用 AI 解决 AI 产品的问题**？

于是利用周末和下班时间，**从零开始** 搭建了这套 RAG + Agent 智能助手系统。

---

## ✨ 核心能力

- 📚 **RAG 智能问答**：从 45 份产品 PDF + 1 份 PPT 中精准检索
- 🤖 **Agent 多工具协作**：自动完成完整售前方案（需求解析 → 产品选型 → 报价 → 大纲）
- 🌐 **中英双语**：支持中文/英文混合检索与回答
- 📍 **引用溯源**：每个回答都标注具体文件名 + 页码
- 📊 **量化评估**：用 RAGAS 评估体系量化效果
- 💻 **Web 界面**：Streamlit 应用，开箱即用

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────┐
│              用户界面 (Streamlit)              │
└────────────────────┬────────────────────────┘
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
┌──────────────┐          ┌──────────────┐
│  RAG 检索层  │          │  Agent 智能体 │
│  (LangChain) │          │  (ReAct)     │
└──────┬───────┘          └──────┬───────┘
       │                         │
       │  ┌──────────────────┐   │
       └─►│  文档向量库       │◄──┤
          │  (Chroma + bge-m3)│   │
          └──────────────────┘   │
                                  │
                  ┌───────────────┴──────────────┐
                  ▼          ▼         ▼         ▼
              RAG 检索   需求解析   选型推荐   报价计算
                                            方案大纲
                                            邮件回复
```

### 三层架构

**第 1 层：数据层**
- 45 份产品 PDF + 1 份 79 页 Webinar PPT
- 文本切分（chunk_size=500, overlap=50）
- bge-m3 Embedding 转成向量
- 存入 Chroma 向量库（共 614 个 chunk）

**第 2 层：检索层**
- 用户问题 → bge-m3 向量化
- **召回阶段**：向量相似度检索 Top 10
- **精排阶段**：BGE Reranker 重排序
- **改写阶段**：Multi-Query 查询改写（解决"10 人会议室"vs"Huddle Room"语义 gap）

**第 3 层：智能体层**
- 基于 LangChain ReAct 范式
- 6 个工具协作：RAG 检索 / 需求解析 / 产品选型 / 报价计算 / 方案大纲 / 邮件回复
- 智能规划任务步骤（最多 10 步）

---

## 📊 评估数据

用 **RAGAS** 框架做了量化评估（10 题测试集）：

| 指标 | 分数 | 含义 |
|---|---|---|
| **Context Precision** | **0.87** | 检索的内容里 87% 是真正相关的 |
| **Context Recall** | **0.87** | 该找到的内容 87% 都找到了 |
| **Faithfulness** | **0.81** | 81% 的答案内容都能在资料里找到出处 |
| **Answer Relevancy** | **0.71** | 答案与问题的语义相关度 |

**Prompt 策略对比**（4 种策略）：

| 策略 | Faithfulness | Answer Relevancy |
|---|---|---|
| 基础版 | 0.71 | 0.70 |
| 严格版 | 0.85 | 0.66 |
| **Chain-of-Thought** | **0.81** | **0.71** |
| 结构化版 | 0.78 | 0.72 |

**结论**：Chain-of-Thought 类 Prompt 表现最稳定（Faithfulness 和 Answer Relevancy 双高）。

---

## 🛠️ 技术栈

| 类别 | 技术 |
|---|---|
| **LLM 框架** | LangChain (RAG + Agent) |
| **Embedding** | BAAI/bge-m3 (开源最强中文 Embedding) |
| **Reranker** | BAAI/bge-reranker-v2-m3 |
| **向量数据库** | Chroma |
| **LLM** | 通义千问 (Qwen) |
| **Web UI** | Streamlit |
| **评估框架** | RAGAS |
| **编程语言** | Python 3.13 |

---

## 🚀 快速开始

### 环境要求

- Python 3.10+
- 8GB+ 内存（bge-m3 模型约 2.2GB）
- 通义千问 API Key（[申请地址](https://dashscope.console.aliyun.com/)）

### 安装步骤

```bash
# 1. 克隆仓库
git clone <https://github.com/thisisshabi/hamedal-rag-agent.git>
cd hamedal-rag-agent

# 2. 装依赖
pip install -r requirements.txt

# 3. 配置 API Key
# 编辑 load_key.py，填入你的通义千问 API Key

# 4. 准备文档
# 把你的产品 PDF 放到 docs/ 文件夹下（命名不要有空格或中文括号）

# 5. 构建向量库
python day7_load_safe.py    # 加载文档
python day8_rerank.py        # 构建 bge-m3 向量库

# 6. 启动 Web 应用
streamlit run app.py
```

浏览器打开 http://localhost:8501 即可使用。

---

## 📂 项目结构

```
hamedal-rag-agent/
├── README.md                  # 本文件
├── requirements.txt           # 依赖列表
├── load_key.py                # API Key 配置
├── app.py                     # Streamlit Web 应用
├── docs/                      # 产品文档目录
│   ├── VM33-Datasheet.pdf
│   ├── A21S-Datasheet.pdf
│   └── ...
├── chroma_db_bge/             # bge-m3 向量库（构建后生成）
│
├── 实习提效项目/              # RAG 相关脚本
│   ├── day1_load.py           # 加载 PDF
│   ├── day2_split.py          # 文本切分
│   ├── day3_embed.py          # Embedding 构建向量库
│   ├── day4_rag.py            # 完整 RAG 流程
│   ├── day5_load_all.py       # 多格式文档加载
│   ├── day6_rebuild.py        # 重建向量库
│   ├── day7_rerank.py         # bge-m3 + Reranker
│   ├── day8_rag_agent.py      # RAG + Agent 融合
│   └── day9_evaluate.py       # RAGAS 评估
│
└── Agent 学习/                 # Agent 相关脚本
    ├── day1_first_agent.py    # 第一个 Agent
    ├── day2_sales_agent.py    # 5+ 工具 Agent
    ├── day3_rag_agent.py      # RAG + Agent 融合
    └── day4_email_agent.py    # 客户邮件助手
```

---

## 💡 核心代码示例

### 1. RAG 检索

```python
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Chroma

embeddings = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = Chroma(
    persist_directory="./chroma_db_bge",
    embedding_function=embeddings,
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
docs = retriever.invoke("A21S 是什么？")
```

### 2. Reranker 精排

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

compressor = CrossEncoderReranker(
    model=HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3"),
    top_n=4,
)

retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever,
)
```

### 3. Agent 工具定义

```python
from langchain_core.tools import tool

@tool
def search_product_knowledge(query: str) -> str:
    """从产品资料库中搜索相关信息。"""
    docs = retriever.invoke(query)
    # ... 格式化返回
    return formatted_results
```

### 4. ReAct Agent

```python
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub

prompt = hub.pull("hwchase17/react")
agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
)
```

---

## 🎯 业务场景

### 场景 1：客户问产品参数
```
客户: VM33 的视频分辨率是多少？
AI: VM33 视频流式传输（stream）分辨率为 1080P @ 30FPS，
    本地录制（record）分辨率为 1440P @ 30FPS。
    引用资料: VM33-Datasheet.pdf 第 0 页
```

### 场景 2：复杂售前方案
```
客户: 我们是一家意大利法院，30 人法庭会议，要 AI 降噪
AI: [Agent 自动规划]
    1. 解析需求（30 人 + 法庭 + AI 降噪）
    2. RAG 检索相关产品
    3. 推荐配置：V540D × 1 + A21S × 4 + AMix100S × 1
    4. 计算报价：\$6,550 USD
    5. 输出方案大纲
```

### 场景 3：Webinar 备课
```
销售: 准备一场 VM33 vs VM46 竞品对比 Webinar
AI: [自动生成]
    - 两款产品的技术参数对比表
    - 各自适用场景
    - 竞品优势分析
    - 客户常见问题 Q&A
```

---

## 📈 项目成果

实习期间实际使用数据：

| 指标 | 数值 |
|---|---|
| 累计使用次数 | **200+** |
| 备课效率提升 | **约 50%** |
| 覆盖产品文档 | 45 PDF + 1 PPT |
| 检索响应时间 | < 3 秒 |
| 评估测试集 | 10 题（Faithfulness 0.81） |

**业务价值**：
- ✅ 节省每周 4-5 小时重复查资料的时间
- ✅ Webinar 准备从原来 4 小时降到 2 小时
- ✅ 让我对 AI 产品工作原理有了更深理解，跟客户讲"AI 降噪怎么实现"时能讲得更专业

---

## 🧗 踩过的坑

学这门技术不容易，记录下踩过的几个大坑，希望帮后来人避坑：

### 坑 1：API Key 泄露到对话
- 现象：截图/分享时把 key 完整贴出
- 解决：**永远不要把完整 key 发到任何聊天/截图**，用 `***` 替代中间部分
- 教训：养成截图前涂掉敏感信息的习惯

### 坑 2：bge-m3 模型卡住下载
- 现象：HuggingFace 连不上，模型下载卡 5 分钟
- 解决：设置 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`

### 坑 3：ChromaDB 段错误（Segmentation Fault）
- 现象：加载 PDF 时程序直接崩溃
- 原因：`unstructured` 库在 Windows 上不稳定
- 解决：换用 `PyPDFLoader` + `python-pptx`，自己解析

### 坑 4：LangChain Tool 参数类型不匹配
- 现象：`'< not supported between instances of 'str' and 'int'`
- 原因：Agent 把数字传成字符串
- 解决：Tool 参数**全部用 `str`**，函数内部转 `int()`

### 坑 5：RAGAS 0.2+ API 变化
- 现象：`result['faithfulness']` 报错
- 解决：用 `result.to_pandas()` 获取结果

---

## 🔮 后续改进

- [ ] 扩展测试集到 50+ 题目
- [ ] 加 BM25 混合检索（关键词 + 语义）
- [ ] Agent 多轮对话 + Memory
- [ ] 接入公司真实邮件 API（自动处理客户邮件）
- [ ] 支持多模态（处理产品图、视频）
- [ ] 部署到云端，开放给全公司使用

---

## 📚 延伸阅读

- [LangChain 官方文档](https://python.langchain.com/)
- [RAGAS 评估框架](https://docs.ragas.io/)
- [bge-m3 论文](https://arxiv.org/abs/2402.03216)
- [ReAct 论文](https://arxiv.org/abs/2210.03629)
- [Datawhale llm-universe 教程](https://github.com/datawhalechina/llm-universe)

---

## 📄 License

MIT License - 详见 [LICENSE](LICENSE) 文件

---

## 📬 联系我

- **作者**: 葛镕畅
- **邮箱**: 18857870755@163.com
- **GitHub**: [github.com/thisisshabi](https://github.com/thisisshabi)
- **实习公司**: 杭州蛙声科技有限公司（Hamedal）

---

## 🙏 致谢

- 感谢 **Hamedal** 提供的实习机会
- 感谢 **Datawhale** 的 llm-universe 教程
- 感谢 **BAAI** 开源的 bge-m3 / bge-reranker 模型
- 感谢 **LangChain** 团队的优秀框架