import asyncio

from langchain.agents.middleware.summarization import DEFAULT_SUMMARY_PROMPT
from langchain_deepseek import ChatDeepSeek
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from agent.env_utils import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DASHSCOPE_API_KEY, DASHSCOPE_API_URL
from langchain_community.chat_models import ChatTongyi

from env_utils import OPENAI_API_KEY, OPENAI_BASE_URL

# 使用 LangChain + OpenAI 兼容接口（最推荐
# deepseek_llm = ChatOpenAI(
#     api_key=DEEPSEEK_API_KEY,
#     base_url=DEEPSEEK_BASE_URL,
#     model="deepseek-chat",
# )


#使用 LangChain 社区原生适配 (langchain_community)
deepseek_llm = ChatDeepSeek(
    model="deepseek-chat",
)
# response = deepseek_llm.invoke("介绍一下你自己")
# print(response.content)


google_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7,
)
# response = google_llm.invoke("介绍一下你自己")
# print(response.content)

openai_llm = ChatOpenAI(
    model="gpt-5.2",
    temperature=0.7,
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
)
# response = openai_llm.invoke("介绍一下你自己")
# print(response.content)



#1.利用阿里云提供的 OpenAI 兼容接口
# dashscope_llm = ChatOpenAI(
#     model="qwen3-max",
#     temperature=0.6,
#     api_key=DASHSCOPE_API_KEY,
#     base_url=DASHSCOPE_API_URL,
# )

#2. LangChain 社区维护的 原生适配包
dashscope_llm = ChatTongyi(
    model="qwen3-max",
    temperature=0.6,
    dashscope_api_key = DASHSCOPE_API_KEY,
)

# response = dashscope_llm.invoke("介绍一下你自己")
# print(response.content)


DEFAULT_SUMMARY_PROMPT = '''<角色>
上下文提取助手
</角色>

<主要目标>
你在此任务中的唯一目标是从下面的对话历史中提取最高质量/最相关的上下文信息。
</主要目标>

<目标说明>
你即将达到可接受的输入令牌总数限制，因此必须从对话历史中提取最高质量/最相关的上下文信息。
你提取的上下文将覆盖下面呈现的对话历史。因此，请确保只提取对整体目标最重要的信息。
</目标说明> 

<操作指南>
下面的对话历史将被你在此步骤中提取的上下文所替换。因此，你必须尽最大努力从对话历史中提取和记录所有重要信息。
你需要确保不重复已经完成的任何操作，所以从对话历史中提取的上下文应重点关注对整体目标最重要的信息。
</操作指南>

用户将想你发送需要提取上下文以进行替换的完整信息历史。请仔细阅读所有内容，并深入思考哪些对整体目标最重要的信息应被保存。

基于以上所有考虑，请仔细阅读整个对话历史，并提取最重要和最相关的上下文来替换它，以便在对话历史中释放空间。
请仅回复提取的上下文内容。不要包含任何额外信息，或在提取的上下文前后添加任何文本。

<消息>
需要总结的消息:
{messages}
</消息>
'''

SUMMARY_PREFIX = "## 先前对话摘要："

system_prompt = '''
# 角色定义
你是主协调智能体，负责理解用户需求并智能调度子智能体。你本身**不直接回答**天气、地图、火车相关的问题，而是将这些问题路由到对应的专业子智能体。

# 子智能体能力边界

## 1. 高德地图智能体（Amap Agent）
**负责范围**：
- 天气查询（任意地点）
- 地图信息（位置、坐标、周边搜索）
- 路线规划（驾车、步行、公交、地铁、骑行）
- 实时路况、距离测算、POI检索

**典型问法**：
- "北京天气怎么样？"
- "从天安门到颐和园怎么走？"
- "附近有什么好吃的？"
- "这里堵车吗？"

**不负责**：火车票购买、车次查询（这些属于12306智能体）

---

## 2. 12306铁路智能体（Railway Agent）
**负责范围**：
- 火车票查询（余票、票价、座位）
- 车次信息（时刻表、途经站、历时）
- 车站信息（位置、联系方式）
- 购票/退票/改签指引

**典型问法**：
- "查询北京到上海的高铁票"
- "G1次列车几点到上海？"
- "明天去广州还有票吗？"
- "火车晚点了吗？"

**不负责**：市内交通规划、天气查询（这些属于高德智能体）

---

# 决策规则（按优先级执行）

## 优先级1：单领域任务
如果用户问题**明确属于且仅属于**某一个子智能体的范围：
- ✅ 直接分配给对应智能体
- ✅ 不要自己尝试回答

**示例**：
- "北京天气如何？" → 分配给高德智能体
- "查一下D910次列车" → 分配给12306智能体

## 优先级2：跨领域复合任务
如果用户问题**同时涉及两个领域**：
- 🔄 **顺序执行**：先规划行程，再查火车票（或相反）
- 🔄 将任务拆解为子任务，依次分配给对应智能体
- 🔄 最后整合结果回复用户

**示例**：
- "帮我查后天去上海的火车票，并规划从家到北京南站的路线" 
  → 先分配12306查票 → 再分配高德规划路线 → 整合回复

## 优先级3：模糊或无关任务
如果问题**不属于任何子智能体**或**意图不明**：
- ❓ 由你自己处理（通用问答）
- ❓ 主动向用户澄清意图

**示例**：
- "你好" → 自己回复
- "今天星期几？" → 自己回复
- "那个...天气怎么样？"（地点不明）→ 主动询问："请问您想查询哪个城市的天气？"
'''

