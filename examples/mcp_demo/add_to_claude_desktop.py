"""Add veil to Claude Desktop's MCP config (Windows, macOS). Run once:

    uv run python examples/mcp_demo/add_to_claude_desktop.py

Keeps any servers you already have, and saves a backup of the old config next to it.
"""

import json
import os
import shutil
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
demo = repo / "examples" / "mcp_demo"

NAME = "claude_desktop_config.json"
if sys.platform == "win32":
    # The Microsoft Store version keeps its config in its own package folder.
    packaged = Path(os.environ["LOCALAPPDATA"]) / "Packages"
    configs = sorted(packaged.glob(f"Claude_*/LocalCache/Roaming/Claude/{NAME}"))
    configs = configs or [Path(os.environ["APPDATA"]) / "Claude" / NAME]
else:
    configs = [Path.home() / "Library" / "Application Support" / "Claude" / NAME]

# This venv's Python, started directly: through `uv run` the stdio connection can
# stall on Windows until the client gives up after 30 s.
python = sys.executable

for config in configs:
    data = {}
    if config.exists() and config.read_text(encoding="utf-8").strip():
        data = json.loads(config.read_text(encoding="utf-8"))
        shutil.copy(config, config.with_suffix(".json.bak"))
        print(f"Backup saved: {config.with_suffix('.json.bak')}")
    # Only the "veil" entry is added: every other setting in the file is kept as is.
    data.setdefault("mcpServers", {})["veil"] = {
        "command": python,
        "args": ["-m", "veil.mcp_server", "--root", str(demo)],
        "env": {"VEIL_NER": "1", "VEIL_PHONE_REGIONS": "FR,US,GB,TN"},
    }
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"veil added to {config}")

print(f"It can read and write files in: {demo}")
print("Now fully quit Claude Desktop (also from the system tray) and reopen it.")
