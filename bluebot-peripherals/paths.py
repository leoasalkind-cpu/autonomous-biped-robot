"""Where Blue-Bot writes captures, events and agent records.

Default: captures/ in this repository. BLUEBOT_CAPTURES names another folder; the replay
test uses that so fixture runs never mix with the real event history.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAPTURES = Path(os.environ.get("BLUEBOT_CAPTURES") or ROOT / "captures").resolve()
