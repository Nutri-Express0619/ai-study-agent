import sys
import asyncio
from pathlib import Path
from contextlib import AsyncExitStack

from mcp import (
    ClientSession,
    StdioServerParameters
)

from mcp.client.stdio import stdio_client


# =====================
# MCP Server 路径
# =====================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MCP_SERVER_PATH = (
    PROJECT_ROOT
    / "mcp_demo"
    / "mcp_server.py"
)


# =====================
# 创建 MCP 连接参数
# =====================

def get_server_params():

    return StdioServerParameters(
        command=sys.executable,
        args=[
            str(MCP_SERVER_PATH)
        ],
    )


# =====================
# MCP 客户端
# =====================

class MCPClient:

    def __init__(self):

        self.session = None

        # 统一管理异步资源
        self._exit_stack = None

    async def connect(self):
        """建立 MCP 连接，并自动管理资源生命周期。"""

        if self._exit_stack is not None:
            raise RuntimeError("MCP 客户端已经连接，不能重复连接")

        exit_stack = AsyncExitStack()

        try:

            # 1. 建立 stdio 连接
            read_stream, write_stream = (
                await exit_stack.enter_async_context(
                    stdio_client(get_server_params())
                )
            )

            # 2. 建立 MCP Session
            session = await exit_stack.enter_async_context(
                ClientSession(
                    read_stream,
                    write_stream
                )
            )

            # 3. 初始化 MCP
            await session.initialize()

            # 初始化成功后保存资源
            self.session = session
            self._exit_stack = exit_stack

        except BaseException:

            # 初始化过程中发生异常或取消任务，
            # 自动释放已经建立的资源
            try:
                await exit_stack.aclose()
            finally:
                self.session = None
                self._exit_stack = None

            raise

    async def disconnect(self):
        """释放 MCP 连接，支持重复调用。"""

        exit_stack = self._exit_stack

        # 先清空引用，防止重复释放
        self.session = None
        self._exit_stack = None

        if exit_stack is not None:
            await exit_stack.aclose()

    async def __aenter__(self):
        """支持 async with。"""

        await self.connect()

        return self

    async def __aexit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):
        """退出 async with 时自动释放资源。"""

        await self.disconnect()

        return False

    def _get_session(self):
        """获取有效 Session。"""

        if self.session is None:
            raise RuntimeError(
                "MCP 客户端尚未连接，或连接已经关闭"
            )

        return self.session

    async def list_tools(self):
        """获取 MCP 工具列表。"""

        session = self._get_session()

        result = await session.list_tools()

        return result.tools

    async def call_tool(
        self,
        name,
        arguments
    ):
        """调用 MCP 工具。"""

        session = self._get_session()

        result = await session.call_tool(
            name,
            arguments=arguments
        )

        return result


# =====================
# 测试
# =====================

async def test():

    async with MCPClient() as client:

        tools = await client.list_tools()

        print("=== MCP 工具列表 ===")

        for tool in tools:
            print(tool.name)

        result = await client.call_tool(
            "search_knowledge_base",
            {
                "query": "LangGraph"
            }
        )

        print("\n=== 测试结果 ===")

        for item in result.content:

            if hasattr(item, "text"):
                print(item.text)


if __name__ == "__main__":

    asyncio.run(test())