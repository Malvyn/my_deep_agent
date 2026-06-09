import asyncio
import time
from langchain.agents import create_agent
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.tools import tool
from agent.mcp_tool_config import gaode_map_server_config, my12306_mcp_server_config, chart_mcp_server_config
from agent.my_llm import deepseek_llm
from skills.skills_list import SKILLS


# ── Rate Limiter ────────────────────────────────────────────────────────────────

class RateLimiter:
    def __init__(self, calls_per_second: float = 1.0):
        self.min_interval = 1.0 / calls_per_second
        self.last_called: float = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self.last_called
            if elapsed < self.min_interval:
                await asyncio.sleep(self.min_interval - elapsed)
            self.last_called = time.monotonic()


_rate_limiters: dict[str, RateLimiter] = {
    "gaode": RateLimiter(calls_per_second=1.0),
    "12306": RateLimiter(calls_per_second=2.0),
    "fenxi": RateLimiter(calls_per_second=5.0),
}


def wrap_with_rate_limit(tool_: BaseTool, server_name: str) -> BaseTool:
    limiter = _rate_limiters.get(server_name)
    if limiter is None:
        return tool_

    original_arun = tool_._arun

    async def rate_limited_arun(*args, **kwargs):
        max_retries = 3
        last_error = None

        for attempt in range(max_retries):
            try:
                await limiter.acquire()
                return await original_arun(*args, **kwargs)
            except Exception as e:
                last_error = e
                if "EXCEEDED_THE_LIMIT" in str(e) and attempt < max_retries - 1:
                    wait = 2 ** attempt
                    print(f"[{tool_.name}] QPS超限，{wait}秒后重试 ({attempt + 1}/{max_retries})")
                    await asyncio.sleep(wait)
                else:
                    break

        # ✅ 返回字符串而非抛出异常，确保 ToolMessage 始终被注入，不破坏消息链
        return f"工具调用失败: {str(last_error)}"

    tool_._arun = rate_limited_arun
    tool_.handle_tool_error = False  # ✅ 关闭，避免与 MCP 适配器的消息注入冲突
    return tool_


def apply_rate_limits(tools: list[BaseTool]) -> list[BaseTool]:
    wrapped = []
    for t in tools:
        matched = False
        for server_name in _rate_limiters:
            if t.name.startswith(server_name):
                wrapped.append(wrap_with_rate_limit(t, server_name))
                matched = True
                break
        if not matched:
            wrapped.append(t)
    return wrapped


# ── load_skills tool ────────────────────────────────────────────────────────────

@tool
async def load_skills(skill_name: str) -> str:
    """将技能的完整内容加载到智能体的上下文中

    当你需要关于如何处理特定类型的详细信息时，使用此工具。
    这将为你提供该技能领域的全面指令、政策和指南

    参数：
        skill_name: 要加载的技能名称（例如："gaode_navigation", "railway_booking", "data_analysis"）
    """
    for skill in SKILLS:
        if skill["name"] == skill_name:
            return f"已加载技能: {skill_name}\n\n{skill['content']}"

    available = ", ".join([skill["name"] for skill in SKILLS])
    return f"未找到技能: {skill_name}\n可用技能: {available}"


# ── System prompt ───────────────────────────────────────────────────────────────

def build_system_prompt() -> str:
    skill_text = "\n".join(
        [f"- {skill['name']}: {skill['description']}" for skill in SKILLS]
    )
    return f"""您是一个多功能智能助手，具备地图导航、铁路查询和数据分析能力。

可用技能:
{skill_text}

使用 load_skills 工具查看每个技能的详细指南。

请遵循以下工作流程：
1. 首先分析用户请求属于哪个领域。
2. 使用 load_skills 工具加载相应的技能说明。
3. 按照技能说明中的指导使用合适的工具。
4. 提供专业、准确的回答

专注以为用户提供最佳的服务体验。"""


# ── Agent factory ───────────────────────────────────────────────────────────────

async def create_skills_based_agent():
    mcp_client = MultiServerMCPClient({
        "gaode": gaode_map_server_config,
        "12306": my12306_mcp_server_config,
        "fenxi": chart_mcp_server_config,
    })

    all_mcp_tools = await mcp_client.get_tools()
    print(f"所有工具数量 - {len(all_mcp_tools)}")
    for t in all_mcp_tools:
        print(f"  工具名: {t.name}")

    rate_limited_tools = apply_rate_limits(all_mcp_tools)
    all_tools = rate_limited_tools + [load_skills]

    agent = create_agent(
        model=deepseek_llm,
        tools=all_tools,
        system_prompt=build_system_prompt(),
    )
    return agent


skills_agent = asyncio.run(create_skills_based_agent())