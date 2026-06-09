from langchain.agents import create_agent
from langchain_classic import hub
from langchain_classic.agents import AgentExecutor
from langchain_community.agent_toolkits.load_tools import load_tools
from dotenv import load_dotenv

from agent.my_llm import deepseek_llm, google_llm, openai_llm

load_dotenv()

tools = load_tools(["serpapi", "llm-math"], llm=openai_llm)

agent = create_agent(
    model=openai_llm,
    tools=tools,
    debug=False,
)

inputs = {"messages": [{"role": "user", "content": "请问现任的中国主席是谁？他的年龄是多少？请问中文告诉我这两个问题的答案"}]}
result = agent.invoke(inputs)
print(result["messages"][-1].content)


