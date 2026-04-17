# 开发多步骤，多子智能体的负责的一个Agent项目
# 路线规划，火车票查询，数据分析、爬取网页等各种能力的agent
from sys import prefix

from deepagents import CompiledSubAgent, create_deep_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from agent.mcp_tool_config import my12306_mcp_server_config, chart_mcp_server_config, gaode_map_server_config
from agent.my_llm import dashscope_llm, system_prompt, DEFAULT_SUMMARY_PROMPT, SUMMARY_PREFIX

# ─────────────────────────────────────────────
# MCP client — created once at module load time
# ─────────────────────────────────────────────
mcp_client = MultiServerMCPClient({
    "gaode_map": gaode_map_server_config,
    "my12306":   my12306_mcp_server_config,
    "chart":     chart_mcp_server_config,
})

# ─────────────────────────────────────────────
# Cached graph — built once, reused on every
# subsequent request so LangGraph doesn't need
# to re-fetch MCP tools each time.
# ─────────────────────────────────────────────
_cached_graph = None


async def create_my_agent():
    global _cached_graph

    # Return the already-built graph on subsequent calls — avoids 7s MCP round-trips
    if _cached_graph is not None:
        return _cached_graph

    # Fetch tools from all MCP servers (runs only once at startup)
    gaode_tools   = await mcp_client.get_tools(server_name="gaode_map")
    railway_tools = await mcp_client.get_tools(server_name="my12306")
    chart_tools   = await mcp_client.get_tools(server_name="chart")

    print(f'高德地图工具: {gaode_tools}')
    print(f'高德地图工具数量: {len(gaode_tools)}')

    # 子智能体：高德地图
    # 子智能体：高德地图（含摘要中间件）
    gaode_subagent = CompiledSubAgent(
        name="gaode_assistant",
        description="专门处理查询天气、地图信息和规划行程路线的智能体",
        runnable=create_agent(
            model=dashscope_llm,
            tools=gaode_tools,
            system_prompt="您是一位高德地图的子Agent，负责查询天气、地图信息和规划行程路线",
            middleware=[
                SummarizationMiddleware(
                    summary_prompt = DEFAULT_SUMMARY_PROMPT,
                    prefix = SUMMARY_PREFIX,
                    model=dashscope_llm,
                    trigger=("tokens", 4000),
                    keep=("messages", 3),
                ),
            ],
        ),
    )

    # 子智能体：12306 铁路
    railway_subagent = CompiledSubAgent(
        name="railway_assistant",
        description="专门处理查询火车票、火车信息和火车行程的智能体",
        runnable=create_agent(
            model=dashscope_llm,
            tools=railway_tools,
            system_prompt="您是一位12306铁路查询的子Agent，负责查询火车票、火车信息和火车行程",
        ),
    )

    # 子智能体：图表生成
    chart_subagent = CompiledSubAgent(
        name="chart_assistant",
        description="专门处理数据分析和图表生成的智能体",
        runnable=create_agent(
            model=dashscope_llm,
            tools=chart_tools,
            system_prompt="您是一位数据可视化的子Agent，负责生成图表和数据分析",
        ),
    )

    _cached_graph = create_deep_agent(
        model=dashscope_llm,
        subagents=[gaode_subagent, railway_subagent, chart_subagent],
        system_prompt=system_prompt,
    )

    return _cached_graph


# LangGraph awaits this async factory once at startup
agent = create_my_agent

# 1. 自己写一个界面，把agent运行起来
# 2. 采用fastAPI把agent部署到后端服务里面，对外提供restful的API接口