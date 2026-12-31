"""HexaShell runtime shared by the host and its isolated Python worker."""

from pathlib import Path
import sys

VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "HexaShell"
sys.path.insert(0, str(VENDOR))
deps = Path(__file__).resolve().parent / ".venv" / "sdk-deps"
if deps.is_dir():
    sys.path.append(str(deps))

import hexashell

if Path(hexashell.__file__).resolve().parent != VENDOR / "hexashell":
    raise ImportError("Another hexashell package is already loaded. Start ALOHA in a fresh process.")
