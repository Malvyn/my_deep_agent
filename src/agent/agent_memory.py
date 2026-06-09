import sys

import numexpr
import math
from langchain.agents import create_agent
from langchain_community.utilities import SerpAPIWrapper
from langchain_core.tools import tool, Tool
from langchain_core.messages import HumanMessage, AIMessage

from agent.my_llm import google_llm, deepseek_llm

sys.stdout.reconfigure(encoding='utf-8')
llm = google_llm
search = SerpAPIWrapper()


@tool
def calculator(expression: str) -> str:
    """用于数学计算，输入一个合法的数学表达式，例如 '2**10' 或 '37593 * 67'"""
    try:
        local_dict = {"pi": math.pi, "e": math.e}
        result = numexpr.evaluate(expression.strip(), local_dict=local_dict)
        return str(result)
    except Exception as ex:
        return f"计算错误: {ex}"


tools = [
    Tool(
        name="Search",
        func=search.run,
        description="用于搜索当前事件或世界相关问题",
    ),
    calculator,
]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="你是一个helpful助手，能搜索信息和进行数学计算。",
)

# ✅ 手动维护历史消息列表
chat_history = []


def chat(user_input: str) -> str:
    # 把历史消息 + 新消息一起传入
    chat_history.append(HumanMessage(content=user_input))

    result = agent.invoke({"messages": chat_history})

    # 取出 AI 回复并保存到历史
    ai_message = result["messages"][-1]
    chat_history.append(ai_message)

    # ✅ 处理回复内容可能是列表的情况
    content = ai_message.content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return content

#测试调用SerpAPIWrapper tool
print(chat("中美两国最热点前10条新闻是什么？"))
# 测试记忆
# print(chat("你好，我是张三"))
# print(chat("好厉害，刚才我们聊了什么？"))