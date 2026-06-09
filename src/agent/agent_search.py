import sys
import numexpr
import math

from langchain.agents import create_agent
from langchain_community.utilities import SerpAPIWrapper
from langchain_core.tools import tool, Tool
from langchain_experimental.plan_and_execute import (
    PlanAndExecute,
    load_chat_planner,
    load_agent_executor,   # ✅ 用这个，不要手动构造 PlanAndExecute(agent, planner)
)

from agent.my_llm import google_llm, deepseek_llm

# plan-and-execute 模式下，会先计划，再执行工具
sys.stdout.reconfigure(encoding='utf-8')

llm = deepseek_llm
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

# ✅ 正确：planner 用 llm，executor 用 load_agent_executor
planner = load_chat_planner(llm)
executor = load_agent_executor(llm, tools, verbose=True)

# ✅ 正确：用关键字参数构造 PlanAndExecute
agent = PlanAndExecute(
    planner=planner,
    executor=executor,
    verbose=True,
)

print(agent.invoke({"input": "在纽约，100美元能买几束玫瑰花？"}))