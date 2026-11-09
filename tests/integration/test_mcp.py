import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVER_PATH = PROJECT_ROOT / "mcp_demo" / "mcp_server.py"


def get_text_content(result):
    """提取 MCP 返回结果中的文本内容。"""
    return [
        item.text
        for item in result.content
        if hasattr(item, "text")
    ]


async def run_mcp_integration_test():
    # 1. 检查 MCP Server 文件是否存在
    assert SERVER_PATH.exists(), (
        f"MCP Server 文件不存在：{SERVER_PATH}"
    )

    # 2. 配置 MCP Server 启动参数
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
    )

    # 3. 启动 MCP Server，建立客户端连接
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # 4. 测试工具列表
            tools_result = await session.list_tools()
            tool_names = {
                tool.name
                for tool in tools_result.tools
            }

            assert "add" in tool_names
            assert "get_weather" in tool_names
            assert "search_knowledge_base" in tool_names

            # 5. 测试计算工具
            add_result = await session.call_tool(
                "add",
                arguments={"a": 10, "b": 20},
            )

            assert not add_result.is_error
            add_text = "\n".join(get_text_content(add_result))
            assert "30" in add_text

            # 6. 测试天气工具
            weather_result = await session.call_tool(
                "get_weather",
                arguments={"city": "上海"},
            )

            assert not weather_result.is_error
            assert get_text_content(weather_result)

            # 7. 测试 RAG 知识库检索工具
            rag_result = await session.call_tool(
                "search_knowledge_base",
                arguments={"query": "LangGraph Checkpoint"},
            )

            assert not rag_result.is_error
            assert get_text_content(rag_result)

            # 8. 测试 Resource 列表
            resources_result = await session.list_resources()
            resource_uris = {
                str(resource.uri)
                for resource in resources_result.resources
            }

            assert "study://notes/python" in resource_uris
            assert "study://roadmap" in resource_uris

            # 9. 测试 Python 学习笔记 Resource
            python_result = await session.read_resource(
                "study://notes/python"
            )

            assert python_result.contents
            assert any(
                getattr(item, "text", None)
                for item in python_result.contents
            )

            # 10. 测试学习路线 Resource
            roadmap_result = await session.read_resource(
                "study://roadmap"
            )

            assert roadmap_result.contents
            assert any(
                getattr(item, "text", None)
                for item in roadmap_result.contents
            )


def test_mcp_server_integration():
    """验证 MCP Server、Tools 和 Resources 的集成情况。"""
    asyncio.run(run_mcp_integration_test())