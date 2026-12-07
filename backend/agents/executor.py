
"""Executor Agent: executes plan steps using MCP tools."""

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from backend.agents.state import AgentState
from backend.core.config import settings

logger = logging.getLogger(__name__)

EXECUTOR_SYSTEM_PROMPT = """
You are an execution agent with access to tools via MCP servers.

1. Choose the most appropriate tool.
2. Pass correct parameters.
3. Synthesize tool outputs clearly.
4. Cite sources where available.
5. If a tool fails, explain the failure.
"""


def get_mcp_endpoint(url: str, port: int) -> str:
    """Build an MCP endpoint from configuration."""

    if url:
        endpoint = url.strip().rstrip("/")
        if not endpoint.startswith(("http://", "https://")):
            endpoint = f"http://{endpoint}"
    else:
        endpoint = f"http://localhost:{port}"

    if not endpoint.endswith("/mcp"):
        endpoint += "/mcp"

    return endpoint


class ExecutorAgent:

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    async def _get_mcp_tools(self) -> list[dict]:
        """Discover tools from configured MCP servers."""

        servers = [
            (
                get_mcp_endpoint(
                    settings.postgres_mcp_url,
                    settings.postgres_mcp_port
                )
            ),
            (
                get_mcp_endpoint(
                    settings.document_mcp_url,
                    settings.document_mcp_port
                )
            ),
            (
                get_mcp_endpoint(
                    settings.notification_mcp_url,
                    settings.notification_mcp_port
                )
            ),
        ]

        tools = []

        for endpoint in servers:
            try:
                async with streamablehttp_client(endpoint) as (
                    read,
                    write,
                    _
                ):
                    async with ClientSession(read, write) as session:
                        await session.initialize()

                        result = await session.list_tools()

                        for tool in result.tools:
                            tools.append({
                                "name": tool.name,
                                "description": tool.description or "",
                                "input_schema": tool.inputSchema,
                                "_endpoint": endpoint,
                            })

            except Exception:
                logger.exception(
                    "Could not connect to MCP server: %s",
                    endpoint
                )

        return tools

    async def _call_mcp_tool(
        self,
        tool_name: str,
        tool_args: dict,
        endpoint: str
    ) -> str:
        """Execute an MCP tool."""

        try:
            async with streamablehttp_client(endpoint) as (
                read,
                write,
                _
            ):
                async with ClientSession(read, write) as session:
                    await session.initialize()

                    result = await session.call_tool(
                        tool_name,
                        arguments=tool_args
                    )

                    if result.isError:
                        return f"MCP tool returned an error: {result.content}"

                    return "\n".join(
                        item.text
                        for item in result.content
                        if hasattr(item, "text")
                    ) or "No result returned"

        except Exception as exc:
            logger.exception("MCP tool execution failed: %s", tool_name)
            return f"Tool call failed: {str(exc)}"

    async def execute(self, state: AgentState) -> AgentState:

        logger.info(
            "[Executor] Executing step %s/%s",
            state.current_step + 1,
            len(state.plan)
        )

        current_step = (
            state.plan[state.current_step]
            if state.plan and state.current_step < len(state.plan)
            else state.task
        )

        tools = await self._get_mcp_tools()

        tool_definitions = [
            {
                "name": tool["name"],
                "description": tool["description"],
                "input_schema": tool["input_schema"],
            }
            for tool in tools
        ]

        messages = [
            SystemMessage(content=EXECUTOR_SYSTEM_PROMPT),
            HumanMessage(
                content=f"""
Original task: {state.task}

Current step: {current_step}

Previous results:
{json.dumps(state.tool_results[-3:], indent=2, default=str)}

Critique:
{state.critique or "None"}

Execute this step using the available tools.
"""
            )
        ]

        llm_with_tools = (
            self.llm.bind_tools(tool_definitions)
            if tool_definitions
            else self.llm
        )

        response = await llm_with_tools.ainvoke(messages)

        tool_results = list(state.tool_results)

        if getattr(response, "tool_calls", None):

            for tool_call in response.tool_calls:

                tool_name = tool_call["name"]
                tool_args = tool_call.get("args", {})

                matching_tool = next(
                    (
                        tool for tool in tools
                        if tool["name"] == tool_name
                    ),
                    None
                )

                if matching_tool is None:
                    result = f"Tool not found: {tool_name}"
                else:
                    result = await self._call_mcp_tool(
                        tool_name,
                        tool_args,
                        matching_tool["_endpoint"]
                    )

                tool_results.append({
                    "step": state.current_step,
                    "tool": tool_name,
                    "args": tool_args,
                    "result": result,
                })

                logger.info(
                    "[Executor] Tool %s completed",
                    tool_name
                )

        synthesis_prompt = f"""
Original task:
{state.task}

Current step:
{current_step}

Tool results:
{json.dumps(tool_results, indent=2, default=str)}

Provide a clear answer based on the available results.
Do not invent tool outputs or sources.
"""

        synthesis = await self.llm.ainvoke([
            HumanMessage(content=synthesis_prompt)
        ])

        state.tool_results = tool_results
        state.final_answer = synthesis.content

        if state.plan:
            state.current_step = min(
                state.current_step + 1,
                len(state.plan) - 1
            )

        state.messages = state.messages + [response, synthesis]
        state.revision_count += 1

        return state
