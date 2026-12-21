"""Link from the Pi agent to the operator-launched V19 session walker.

Commands go through the walker's existing command FIFO as 'Command #<id>' (one line per request).
A FIFO write only means "submitted": acceptance, acting, braking and standing are read back from the
walker's live status file (walker_bridge/agent_bridge.py). Without that bridge the link reports
dispatch as unavailable and nothing is sent.

The heartbeat file is touched while the agent loop runs and the operator's browser is connected; the
walker stops an agent-started walk on its own if it goes stale.
"""
import errno
import json
import os
import threading
import time
from pathlib import Path


class WalkerUnavailable(RuntimeError):
    pass


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


class WalkerLink:
    def __init__(self, cfg):
        self.cfg = cfg
        self.status_path = Path(os.path.expandvars(cfg["walker_status"])).expanduser()
        self.fifo = Path(os.path.expandvars(cfg["walker_fifo"])).expanduser()
        self.heartbeat_path = Path(os.path.expandvars(cfg["walker_heartbeat"])).expanduser()
        self.stale_s = float(cfg["walker_status_stale_s"])
        self.lock = threading.Lock()
        self.sent = []                                    # every line written, for audits and tests
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        self.heartbeat_path.parent.mkdir(parents=True, exist_ok=True)

    def status(self):
        """Newest walker status with `available` and `why`. Never raises."""
        try:
            raw = json.loads(self.status_path.read_text())
        except FileNotFoundError:
            return {"available": False, "bridge": False,
                    "why": f"No walker status at {self.status_path}. Launch the V19 walker with the agent bridge applied "
                           f"and BLUEBOT_AGENT_STATUS set (see AGENT.md); until then dispatch stays disabled."}
        except (OSError, ValueError) as exc:
            return {"available": False, "bridge": True, "why": f"Walker status unreadable: {exc}"}
        age = time.time() - float(raw.get("wall_ts") or 0)
        out = dict(raw, bridge=True, status_age_s=round(age, 2))
        alive = pid_alive(raw.get("pid"))
        if raw.get("state") == "ended":
            out.update(available=False, why=f"Walker session ended: {raw.get('end_reason')}")
        elif not alive:
            out.update(available=False, why=f"Walker process {raw.get('pid')} is not running (last status {age:.0f} s ago)")
        elif age > self.stale_s:
            out.update(available=False, why=f"Walker status is {age:.1f} s old (limit {self.stale_s:g} s)")
        elif raw.get("state") != "running":
            out.update(available=False, why=f"Walker state {raw.get('state')!r} (the PPO loop has not started; waiting for Enter 2)")
        elif raw.get("walker") != self.cfg["walker_bundle"]:
            out.update(available=False, why=f"Walker bundle {raw.get('walker')!r} differs from the configured {self.cfg['walker_bundle']!r}")
        elif self.cfg.get("walker_bundle_sha256") and raw.get("bundle_sha256") != self.cfg["walker_bundle_sha256"]:
            out.update(available=False, why=f"Walker {raw.get('walker')} bundle sha256 {str(raw.get('bundle_sha256'))[:12]}… differs "
                                            f"from the configured {self.cfg['walker_bundle_sha256'][:12]}…")
        else:
            out.update(available=True, why=None)
        if out.get("session_limit_s") is not None and out.get("session_t") is not None:
            out["session_remaining_s"] = round(out["session_limit_s"] - out["session_t"], 2)
        out["replay"] = bool(raw.get("mock"))
        return out

    def send(self, command, tag):
        """Write one command line. Returns the exact line. Raises WalkerUnavailable if no walker listens."""
        line = f"{command} #{tag}"
        with self.lock:
            try:
                fd = os.open(str(self.fifo), os.O_WRONLY | os.O_NONBLOCK)
            except OSError as exc:
                if exc.errno in (errno.ENXIO, errno.ENOENT):
                    raise WalkerUnavailable(f"No walker is listening on {self.fifo}") from None
                raise
            try:
                os.write(fd, (line + "\n").encode())
            finally:
                os.close(fd)
            self.sent.append({"ts": time.time(), "line": line})
        return line

    def touch_heartbeat(self):
        try:
            self.heartbeat_path.touch()
            os.utime(self.heartbeat_path)
        except OSError:
            pass

    @staticmethod
    def command_record(status, tag):
        for rec in reversed(status.get("commands") or []):
            if str(rec.get("source", "")).endswith("#" + tag):
                return rec
        return None
