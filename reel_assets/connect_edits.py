"""Add your Edits access token to the metapilot-native server in ~/.claude.json.

Run it yourself in a terminal. The token is typed hidden and is only written to
that config file on this Mac.
"""

import getpass
import json
import shutil
from pathlib import Path

NAME = "metapilot-native"
config_path = Path.home() / ".claude.json"
config = json.loads(config_path.read_text())

server = config.get("mcpServers", {}).get(NAME)
if server is None:
    raise SystemExit(f"{NAME} was not found in the user settings of {config_path}")

token = getpass.getpass("Paste the Edits access token (hidden), then press Enter: ").strip()
if not token:
    raise SystemExit("No token entered. Nothing changed.")

shutil.copy2(config_path, config_path.with_name(".claude.json.backup-edits"))
server.setdefault("headers", {})["Authorization"] = f"Bearer {token}"
config_path.write_text(json.dumps(config, indent=2))
print("Saved. Now reconnect metapilot-native in Claude, or start a new session.")
