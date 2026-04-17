from langchain_mcp_adapters.client import MultiServerMCPClient

# 高德地图 mcp server config
gaode_map_server_config = {
    "url": "https://mcp.amap.com/mcp?key=5597fe715b007a5a3ae2159db99d86e0",
    "transport": "streamable_http",   # ✅ correct key name for newer versions
}

# 12306 mcp server config
my12306_mcp_server_config = {
    "url": "https://mcp.api-inference.modelscope.net/994f9ef94b6a46/mcp",
    "transport": "streamable_http",
}

# 图表 mcp server config
chart_mcp_server_config = {
    "url": "https://mcp.api-inference.modelscope.net/a86f3e7c6a6142/mcp",
    "transport": "streamable_http",
}