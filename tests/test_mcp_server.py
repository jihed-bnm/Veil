"""The MCP server: the agent works with placeholders, files on disk get real values."""

import asyncio

import pytest

from veil import Veil
from veil.mcp_server import VeilTools, build_server

EMAIL = "sarah.martin@gmail.com"
IBAN = "FR76 3000 6000 0112 3456 7890 189"


@pytest.fixture
def tools(tmp_path):
    (tmp_path / "customer.txt").write_text(f"Customer email: {EMAIL}\nIBAN: {IBAN}\n")
    return VeilTools(tmp_path, veil=Veil())


def test_read_returns_placeholders_only(tools):
    text = tools.read_file_redacted("customer.txt")
    assert EMAIL not in text and IBAN not in text
    assert "<EMAIL_1>" in text and "<IBAN_1>" in text


def test_write_restores_real_values_but_reports_only_counts(tools, tmp_path):
    tools.read_file_redacted("customer.txt")
    msg = tools.write_file_restored("out/reply.txt", "Refund to <IBAN_1>, receipt to <EMAIL_1>.")
    assert (tmp_path / "out/reply.txt").read_text() == f"Refund to {IBAN}, receipt to {EMAIL}."
    assert "restored 2 placeholders" in msg
    assert EMAIL not in msg and IBAN not in msg


def test_sessions_are_separate(tools):
    tools.read_file_redacted("customer.txt", session="a")
    assert "No placeholders" in tools.list_placeholders(session="b")
    listing = tools.list_placeholders(session="a")
    assert "<EMAIL_1>" in listing and EMAIL not in listing


def test_same_value_same_placeholder_across_files(tools, tmp_path):
    (tmp_path / "other.txt").write_text(f"Also from {EMAIL}")
    tools.read_file_redacted("customer.txt")
    assert tools.read_file_redacted("other.txt") == "Also from <EMAIL_1>"


@pytest.mark.parametrize("path", ["../secret.txt", "/etc/passwd"])
def test_paths_outside_root_are_refused(tools, path):
    with pytest.raises(ValueError, match="outside"):
        tools.read_file_redacted(path)
    with pytest.raises(ValueError, match="outside"):
        tools.write_file_restored(path, "x")


def test_no_silent_overwrite(tools):
    with pytest.raises(FileExistsError):
        tools.write_file_restored("customer.txt", "oops")
    tools.write_file_restored("customer.txt", "replaced", overwrite=True)


def test_server_exposes_the_four_tools(tools):
    pytest.importorskip("mcp")
    server = build_server(tools)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {
        "read_file_redacted",
        "redact_text",
        "write_file_restored",
        "list_placeholders",
    }
    result = asyncio.run(server.call_tool("redact_text", {"text": f"mail {EMAIL}"}))
    assert "<EMAIL_1>" in str(result) and EMAIL not in str(result)


def test_errors_reach_the_agent_with_a_reason(tools):
    pytest.importorskip("mcp")
    server = build_server(tools)
    # In-process, call_tool raises; over stdio the agent gets this message as an error result.
    with pytest.raises(Exception, match="overwrite=true"):
        asyncio.run(
            server.call_tool("write_file_restored", {"path": "customer.txt", "content": "x"})
        )


NOISY_SERVER = """
import sys
from veil import mcp_server
from veil.engine import Veil

class Noisy:
    name, priority = "noisy", 10

    def detect(self, text):
        print("library chatter on stdout")  # like torch / transformers sometimes do
        return []

original = mcp_server.VeilTools.__init__
mcp_server.VeilTools.__init__ = lambda self, root, veil=None: original(self, root, Veil([Noisy()]))
sys.argv = ["veil-mcp", "--root", sys.argv[1]]
mcp_server.main()
"""


def test_real_stdio_server_answers_even_when_libraries_print(tmp_path):
    # Regression: the handshake once went to stderr (a stdout redirect hijacked the
    # protocol channel) and every client timed out after 30 s.
    pytest.importorskip("mcp")
    import sys

    from mcp import ClientSession, StdioServerParameters, stdio_client

    script = tmp_path / "noisy_server.py"
    script.write_text(NOISY_SERVER)

    async def run() -> str:
        params = StdioServerParameters(command=sys.executable, args=[str(script), str(tmp_path)])
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await asyncio.wait_for(session.initialize(), 15)
            result = await asyncio.wait_for(session.call_tool("redact_text", {"text": "hi"}), 15)
            return result.content[0].text

    assert asyncio.run(run()) == "hi"
