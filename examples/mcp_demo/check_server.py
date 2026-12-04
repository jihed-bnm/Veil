"""Start veil's MCP server like Claude Code does, and time each step.

    uv run python examples/mcp_demo/check_server.py

Prints where it gets stuck, plus anything the server writes to stderr.
"""

import asyncio
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, stdio_client

DEMO = Path(__file__).resolve().parent
START = time.perf_counter()


def step(msg: str) -> None:
    print(f"[{time.perf_counter() - START:6.1f}s] {msg}", flush=True)


async def main() -> None:
    params = StdioServerParameters(
        command=sys.executable,  # this venv's Python directly: rules out uv as the cause
        args=["-m", "veil.mcp_server", "--root", str(DEMO)],
    )
    step("starting the server process")
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        step("process started, sending the MCP handshake")
        await asyncio.wait_for(session.initialize(), 60)
        step("handshake OK")
        tools = await asyncio.wait_for(session.list_tools(), 30)
        step(f"tools: {sorted(t.name for t in tools.tools)}")
        result = await asyncio.wait_for(
            session.call_tool("redact_text", {"text": "mail sarah.martin@gmail.com"}), 120
        )
        step(f"redact_text -> {result.content[0].text}")
    step("all good: the server works")


try:
    asyncio.run(main())
except TimeoutError:
    step("TIMED OUT at the step above")
except BaseException as exc:  # noqa: BLE001
    step(f"FAILED: {type(exc).__name__}: {exc}")
    raise
