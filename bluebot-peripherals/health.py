"""Raspberry Pi health readings, servo-row placeholders and a small on-disk history.

The Pi 4 reports SoC temperature, core voltage and the firmware throttle flags.
It cannot measure its 5 V supply voltage or current; undervoltage is reported
only as a flag. History is kept in captures/health/pi.jsonl (rotated at 1 MB,
one previous file kept) so it survives browser and SSH disconnects.
"""
import ast
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from paths import CAPTURES  # noqa: E402
HISTORY = CAPTURES / "health" / "pi.jsonl"
HISTORY_EVERY_S = 30
ROTATE_BYTES = 1_000_000

NOW_FLAGS = {0: "undervoltage", 1: "frequency capped", 2: "throttled", 3: "soft temperature limit"}
SINCE_BOOT_FLAGS = {16: "undervoltage", 17: "frequency capped", 18: "throttled", 19: "soft temperature limit"}


def _vcgencmd(*args):
    try:
        out = subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=2).stdout.strip()
        return out.split("=", 1)[1] if "=" in out else None
    except (OSError, subprocess.SubprocessError):
        return None


def read_pi():
    now = time.time()
    row = {"ts": now, "device": "Raspberry Pi 4", "joint": None}
    try:
        row["temperature_c"] = round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000, 1)
    except (OSError, ValueError):
        row["temperature_c"] = None
    volts = _vcgencmd("measure_volts", "core")
    row["core_voltage_v"] = float(volts.rstrip("V")) if volts else None
    row["supply_voltage_v"] = None  # not measurable on a Pi 4
    row["current_a"] = None
    row["power_w"] = None
    raw = _vcgencmd("get_throttled")
    if raw is None:
        row.update(throttled_raw=None, active=[], since_boot=[], status="error",
                   detail="vcgencmd get_throttled unavailable")
    else:
        bits = int(raw, 16)
        row["throttled_raw"] = raw
        row["active"] = [name for bit, name in NOW_FLAGS.items() if bits >> bit & 1]
        row["since_boot"] = [name for bit, name in SINCE_BOOT_FLAGS.items() if bits >> bit & 1]
        if row["active"]:
            row["status"], row["detail"] = "alert", "Active now: " + ", ".join(row["active"])
        elif row["since_boot"]:
            row["status"], row["detail"] = "warning", "OK now. Occurred since boot: " + ", ".join(row["since_boot"])
        else:
            row["status"], row["detail"] = "ok", "No undervoltage or throttling since boot"
    row["load_1m"] = round(os.getloadavg()[0], 2)
    try:
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        row["mem_available_mb"] = int(info["MemAvailable"].split()[0]) // 1024
    except (OSError, KeyError, ValueError):
        row["mem_available_mb"] = None
    return row


def servo_rows(config_path):
    """One placeholder row per servo from the walking controller's verified mapping."""
    try:
        tree = ast.parse(Path(config_path).expanduser().read_text())
        servos = next(ast.literal_eval(node.value) for node in tree.body
                      if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SERVOS")
    except Exception as exc:
        return [{"device": "HTD-35H servos", "joint": None, "status": "error",
                 "detail": f"Could not read servo mapping {config_path}: {exc}"}]
    return [{"device": f"HTD-35H ID {sid}", "joint": spec[0], "temperature_c": None, "supply_voltage_v": None,
             "current_a": None, "power_w": None, "status": "awaiting",
             "detail": "Awaiting integration. Servo bus not opened (servos unpowered).", "ts": None}
            for sid, spec in sorted(servos.items())]


class History:
    def __init__(self):
        self.last_write = 0.0
        self.last_flags = None

    def record(self, row):
        flags = (row.get("throttled_raw"), row.get("status"))
        if time.time() - self.last_write < HISTORY_EVERY_S and flags == self.last_flags:
            return
        self.last_write, self.last_flags = time.time(), flags
        keep = {k: row.get(k) for k in ("ts", "temperature_c", "core_voltage_v", "throttled_raw", "status",
                                        "detail", "load_1m", "mem_available_mb")}
        try:
            HISTORY.parent.mkdir(parents=True, exist_ok=True)
            if HISTORY.exists() and HISTORY.stat().st_size > ROTATE_BYTES:
                HISTORY.replace(HISTORY.with_suffix(".jsonl.1"))
            with HISTORY.open("a") as handle:
                handle.write(json.dumps(keep, separators=(",", ":")) + "\n")
        except OSError:
            pass


def read_history(minutes=120):
    cutoff = time.time() - minutes * 60
    rows = []
    for path in (HISTORY.with_suffix(".jsonl.1"), HISTORY):
        try:
            for line in path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("ts", 0) >= cutoff:
                    rows.append(row)
        except OSError:
            pass
    return rows
