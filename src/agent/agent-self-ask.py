import sys
import os

from dotenv import load_dotenv
from langchain_classic import hub
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.self_ask_with_search.base import create_self_ask_with_search_agent
from langchain_community.tools import TavilyAnswer

load_dotenv()

from langchain_fireworks import Fireworks

# 初始化模型
llm = Fireworks(
    api_key=os.getenv("FIREWORKS_API_KEY"),
    model="accounts/fireworks/models/kimi-k2p6",
    max_tokens=5000
)

tools = [TavilyAnswer(max_results=1, name="Intermediate Answer", tavily_api_key=os.getenv("TAVILY_API_KEY"))]

# 获取 prompt
prompt = hub.pull("hwchase17/self-ask-with-search")
print("生成的prompt是:", prompt)

agent = create_self_ask_with_search_agent(llm, tools, prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=10,
)

result = agent_executor.invoke({"input": "Who was the previous US president before the current one?"})
print(result)