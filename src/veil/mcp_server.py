"""MCP server: agents read and write files through veil and only ever see placeholders.

    customers.txt --read_file_redacted--> agent sees <PERSON_1>, <EMAIL_1>
    agent's draft --write_file_restored--> reply.txt gets the real values

Run with `veil-mcp --root <folder>` (stdio). Tools only touch files inside the
root. Detection uses the same VEIL_* variables as the proxy.
"""

from __future__ import annotations

import argparse
import functools
import re
from collections import Counter
from pathlib import Path

from veil.engine import Veil
from veil.vault import Vault

MAX_BYTES = 2_000_000  # refuse huge files: they wouldn't fit in a model's context anyway

INSTRUCTIONS = """\
veil keeps personal data out of your context. Files read with read_file_redacted come back
with names, emails, phones, IBANs, cards, addresses and dates of birth replaced by
placeholders like <PERSON_1> or <EMAIL_2>. Treat each placeholder as the real value: write
it exactly as given wherever the real value should appear. Save results with
write_file_restored, which puts the real values back into the file on disk. Never ask the
user to reveal the values behind placeholders. Use the same session for files that belong
together, so the same person keeps the same placeholder across them."""

_PLACEHOLDER = re.compile(r"<([A-Z_]+)_(\d+)>")


class VeilTools:
    """The tool logic, independent of the MCP plumbing (so it's easy to test)."""

    def __init__(self, root: Path, veil: Veil | None = None) -> None:
        self.root = root.resolve()
        if veil is None:
            from veil.config import build_detectors

            veil = Veil(build_detectors())
        self.veil = veil
        self.sessions: dict[str, Vault] = {}

    def _redact(self, text: str, session: str) -> str:
        # The first call loads the NER model (10-60 s), so startup stays instant and the
        # client's 30 s connect timeout is never at risk. The MCP SDK diverts fd 1 to
        # stderr while serving, so library output during loading can't hit the protocol.
        return self.veil.redact(text, self._vault(session)).text

    def _vault(self, session: str) -> Vault:
        return self.sessions.setdefault(session or "default", Vault())

    def _path(self, path: str) -> Path:
        candidate = Path(path)
        full = (candidate if candidate.is_absolute() else self.root / candidate).resolve()
        if not full.is_relative_to(self.root):
            raise ValueError(f"{path} is outside the folder veil may access ({self.root})")
        return full

    def read_file_redacted(self, path: str, session: str = "default") -> str:
        """Read a text file with every piece of personal data replaced by a placeholder."""
        file = self._path(path)
        if not file.is_file():
            raise FileNotFoundError(f"No file at {path}")
        if file.stat().st_size > MAX_BYTES:
            raise ValueError(f"{path} is larger than {MAX_BYTES // 1_000_000} MB")
        text = file.read_text(encoding="utf-8", errors="replace")
        return self._redact(text, session)

    def redact_text(self, text: str, session: str = "default") -> str:
        """Replace personal data in text, e.g. before passing it to another tool or service."""
        return self._redact(text, session)

    def write_file_restored(
        self, path: str, content: str, session: str = "default", overwrite: bool = False
    ) -> str:
        """Write content to a file with the real values put back in place of the placeholders."""
        file = self._path(path)
        if file.exists() and not overwrite:
            raise FileExistsError(f"{path} exists. Pass overwrite=true to replace it.")
        vault = self._vault(session)
        known = [m for m in _PLACEHOLDER.findall(content) if vault.original(f"<{m[0]}_{m[1]}>")]
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(self.veil.restore(content, vault), encoding="utf-8")
        # Report counts only: the values must not come back into the agent's context.
        return f"Wrote {file.name} ({len(content)} characters), restored {len(known)} placeholders."

    def list_placeholders(self, session: str = "default") -> str:
        """Which placeholders exist in a session, by type. Never returns the values."""
        vault = self._vault(session)
        names = sorted(vault.mapping)
        if not names:
            return "No placeholders yet in this session."
        counts = Counter(_PLACEHOLDER.fullmatch(n).group(1) for n in names)  # type: ignore[union-attr]
        summary = ", ".join(f"{label}: {n}" for label, n in sorted(counts.items()))
        return f"{len(names)} placeholders ({summary}): {' '.join(names)}"


def build_server(tools: VeilTools):
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as exc:  # pragma: no cover
        raise ImportError('The MCP server needs: pip install "veil[mcp]"') from exc

    from mcp.server.mcpserver.exceptions import ToolError

    def explained(fn):
        # Expected problems (outside the folder, file exists...) reach the agent as a clear
        # message it can act on, instead of a generic "Error executing tool".
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except (ValueError, OSError) as exc:
                raise ToolError(str(exc)) from exc

        return wrapper

    server = MCPServer(name="veil", instructions=INSTRUCTIONS)
    for fn in (
        tools.read_file_redacted,
        tools.redact_text,
        tools.write_file_restored,
        tools.list_placeholders,
    ):
        server.tool()(explained(fn))
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="veil MCP server (stdio).")
    parser.add_argument(
        "--root", default=".", help="folder the tools may read and write (default: current)"
    )
    args = parser.parse_args()
    tools = VeilTools(Path(args.root))
    # Don't load models or redirect stdout here: the SDK claims stdout for the protocol
    # when serving starts, and anything that swaps sys.stdout before then sends the
    # protocol itself to stderr (the client then times out waiting for the handshake).
    build_server(tools).run("stdio")


if __name__ == "__main__":
    main()
