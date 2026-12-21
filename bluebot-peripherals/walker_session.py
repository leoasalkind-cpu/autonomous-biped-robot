"""One hub-managed walker process for the dashboard-only trial (2026-12-09).

Start Task (with walker_launch "dashboard" and no walker already running) launches the existing walker,
    python3 ppo_suspended_test.py --walker <walker_bundle> --enable-motion --floor --floor-speed 0.025 --hold-for-lowering
        --cover both --mass-kg 1.839 --floor-seconds 150 --dashboard-session <task id>
in the walker folder, with the same bridge files the terminal command uses (status, heartbeat, FIFO). The hub owns
the walker's stdin: the operator's dashboard clicks become exact lines there ('HOME <id>', 'STAND <id>', 'END <id>'),
each written at most once per session, so they replace Enter 1, Enter 2 and Ctrl+C at a standing hold. Abort is the
same signal Ctrl+C sends (SIGTERM -> the walker's own handler: torque off at once). Nothing here homes, powers or
walks by itself: the walker refuses everything until those lines arrive, and runs all its own checks and watchdogs.

The walker writes its output to a file (captures/walker_sessions/<id>.log), so it never depends on the hub staying
alive; if the hub dies, the walker's stdin closes, which it treats as Abort during setup and End Session at a standing
hold (an agent walk also stops by the heartbeat lease).

Torque is reported only from the walker's own servo read-back (status `torque_readback`); if the walker is gone or
silent before that record, the state is "unknown".
"""
import json
import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

WALKER_SCRIPT = "ppo_suspended_test.py"
SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)", re.I)
SID_RE = re.compile(r"^[A-Za-z0-9_-]{1,48}$")


class SessionRefused(RuntimeError):
    pass


def find_walkers(exclude=()):
    """Running walker processes: a python whose script argument is ppo_suspended_test.py (not a shell mentioning it)."""
    out = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        if int(pid) in exclude:
            continue
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if argv and os.path.basename(argv[0]).startswith(b"python") and any(a.endswith(WALKER_SCRIPT.encode()) for a in argv[1:3]):
            out.append({"pid": int(pid), "cmd": b" ".join(a for a in argv if a).decode(errors="replace")[:240]})
    return out


TORQUE_TEXT = {"never enabled": "Torque never enabled", "on": "Torque ON", "off confirmed": "Torque off confirmed",
               "STILL ON": "TORQUE STILL ON (servo read-back)", "unknown": "Torque state unknown"}


class WalkerSession:
    """At most one walker process launched by this hub at a time."""

    def __init__(self, cfg, link, log_dir):
        self.cfg, self.link = cfg, link
        self.log_dir = Path(log_dir)
        self.lock = threading.RLock()
        self.cur = None

    # ------------------------------------------------------------------ launch
    def command(self, sid):
        c = self.cfg
        return [c["walker_python"], WALKER_SCRIPT, "--walker", c["walker_bundle"], "--enable-motion", "--floor",
                "--floor-speed", f"{float(c['walker_floor_speed']):g}", "--hold-for-lowering",
                "--cover", str(c["walker_cover"]), "--mass-kg", f"{float(c['walker_mass_kg']):g}",
                "--floor-seconds", f"{float(c['walker_session_s']):g}", "--dashboard-session", sid,
                *[str(a) for a in (c.get("walker_extra_args") or [])]]

    def refusal(self):
        """Why a new session cannot start now (None = it can)."""
        with self.lock:
            if self.cur and self.cur["proc"].poll() is None:
                return f"The walker session {self.cur['sid']} is still running (pid {self.cur['pid']}); end or abort it first."
        others = find_walkers()
        if others:
            return (f"A walker is already running (pid {others[0]['pid']}: {others[0]['cmd']}). Only one walker may run; "
                    "end it first (a terminal walker keeps the terminal workflow).")
        wdir = Path(os.path.expandvars(self.cfg["walker_dir"])).expanduser()
        if not (wdir / WALKER_SCRIPT).exists():
            return f"No {WALKER_SCRIPT} in the walker folder {wdir}"
        if not (wdir / "artifacts" / "walkers" / self.cfg["walker_bundle"]).is_dir():
            return f"Walker bundle {self.cfg['walker_bundle']!r} not found in {wdir}/artifacts/walkers"
        if not (wdir / "bluebot_deploy" / "dashboard_link.py").exists():
            return f"The walker at {wdir} has no dashboard session support (bluebot_deploy/dashboard_link.py missing)"
        return None

    def launch(self, sid, why):
        if not SID_RE.match(sid):
            raise ValueError(f"bad session id {sid!r}")
        with self.lock:
            refuse = self.refusal()
            if refuse:
                raise SessionRefused(refuse)
            wdir = Path(os.path.expandvars(self.cfg["walker_dir"])).expanduser()
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_path = self.log_dir / f"{sid}.log"
            sp = self.link.status_path
            if sp.exists():                                   # a previous walker's record must not look like this session's
                try:
                    os.replace(sp, sp.with_name(sp.stem + ".previous.json"))
                except OSError:
                    pass
            env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}   # the model key stays in the hub
            env.update(BLUEBOT_MOTION_ENABLE="I_ACCEPT_THE_RISK", PYTHONUNBUFFERED="1",
                       BLUEBOT_AGENT_STATUS=str(sp), BLUEBOT_AGENT_HEARTBEAT=str(self.link.heartbeat_path),
                       BLUEBOT_CMD_FIFO=str(self.link.fifo),
                       BLUEBOT_AGENT_MAX_WALK_S=f"{float(self.cfg['walker_max_walk_s']):g}",
                       BLUEBOT_AGENT_HEARTBEAT_S=f"{float(self.cfg['walker_heartbeat_s']):g}")
            cmd = self.command(sid)
            out = open(log_path, "ab")
            out.write(f"# hub-launched walker session {sid} at {time.strftime('%Y-%m-%d %H:%M:%S')} ({why})\n# cwd {wdir}\n"
                      f"# {' '.join(cmd)}\n".encode())
            out.flush()
            try:
                proc = subprocess.Popen(cmd, cwd=wdir, env=env, stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            finally:
                out.close()
            self.cur = {"sid": sid, "proc": proc, "pid": proc.pid, "cmd": cmd, "started_at": time.time(), "log_path": str(log_path),
                        "sent": {}, "abort": None, "killed": None, "exit_code": None, "exited_at": None, "last_status": None,
                        "status_seen": False}
            threading.Thread(target=self._reap, args=(self.cur,), name=f"walker-{sid}", daemon=True).start()
            return dict(self.cur_public())

    def _reap(self, cur):
        code = cur["proc"].wait()
        with self.lock:
            cur["exit_code"], cur["exited_at"] = code, time.time()
            try:
                cur["proc"].stdin.close()
            except OSError:
                pass

    # ------------------------------------------------------------------ operator lines and Abort
    def alive(self, sid=None):
        cur = self.cur
        return bool(cur and (sid is None or cur["sid"] == sid) and cur["proc"].poll() is None)

    def send(self, sid, word):
        """Write '<WORD> <sid>' to the walker once. Returns (sent_now, info)."""
        if word not in ("HOME", "STAND", "END"):
            raise ValueError(word)
        with self.lock:
            cur = self.cur
            if not cur or cur["sid"] != sid:
                raise LookupError("No such walker session")
            if word in cur["sent"]:
                return False, cur["sent"][word]
            if cur["proc"].poll() is not None:
                raise SessionRefused(f"The walker process has exited (code {cur['proc'].returncode})")
            try:
                cur["proc"].stdin.write(f"{word} {sid}\n".encode())
                cur["proc"].stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise SessionRefused(f"Could not reach the walker's input: {exc}") from None
            cur["sent"][word] = {"at": time.time()}
            return True, cur["sent"][word]

    def abort(self, sid, reason):
        """SIGTERM (what Ctrl+C does): the walker turns torque off at once, then shuts down. Repeat = no-op."""
        with self.lock:
            cur = self.cur
            if not cur or cur["sid"] != sid:
                raise LookupError("No such walker session")
            if cur["abort"]:
                return False
            cur["abort"] = {"at": time.time(), "reason": reason}
            if cur["proc"].poll() is None:
                try:
                    os.kill(cur["pid"], signal.SIGTERM)
                except ProcessLookupError:
                    pass
            return True

    def kill_if_stuck(self, sid):
        """After Abort, a walker still alive walker_abort_kill_s later is killed (its own handler already ran)."""
        with self.lock:
            cur = self.cur
            if not cur or cur["sid"] != sid or not cur["abort"] or cur["killed"] or cur["proc"].poll() is not None:
                return False
            if time.time() - cur["abort"]["at"] < float(self.cfg["walker_abort_kill_s"]):
                return False
            cur["killed"] = {"at": time.time()}
            try:
                os.kill(cur["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass
            return True

    # ------------------------------------------------------------------ state
    def status(self, sid):
        """The walker's status record if it belongs to this session (session id AND our child's pid), else None."""
        st = self.link.status()
        cur = self.cur
        if not cur or cur["sid"] != sid or st.get("session_id") != sid or st.get("pid") != cur["pid"]:
            return None
        cur["status_seen"] = True
        cur["last_status"] = {k: st.get(k) for k in ("state", "phase", "setup", "torque", "torque_readback", "end_reason",
                                                    "safety_stop", "exited", "exit_code", "log", "plot", "wall_ts")}
        return st

    def torque(self, sid, st=None):
        """(state, text) from the walker's servo read-back only."""
        cur = self.cur
        if not cur or cur["sid"] != sid:
            return "unknown", TORQUE_TEXT["unknown"]
        rec = st if st is not None else (cur.get("last_status") or {})
        rb = rec.get("torque_readback")
        alive = cur["proc"].poll() is None
        if rb:
            state = rb.get("state") or "unknown"
            text = TORQUE_TEXT.get(state, state)
            if state == "STILL ON" and rb.get("still_on"):
                text += f": servos {rb['still_on']}"
            return state, text
        last = rec.get("torque") or "never enabled"
        if last == "never enabled" and "HOME" not in cur["sent"]:
            return "never enabled", TORQUE_TEXT["never enabled"] + ("" if alive else " (the walker stopped before homing)")
        if not alive:
            return "unknown", TORQUE_TEXT["unknown"] + " (the walker exited without reporting a servo read-back)"
        age = time.time() - float(rec.get("wall_ts") or 0)
        if age > float(self.cfg["walker_status_stale_s"]):
            return "unknown", TORQUE_TEXT["unknown"] + f" (no walker status for {age:.1f} s)"
        return last, TORQUE_TEXT.get(last, last)

    def tail(self, sid, n=30):
        cur = self.cur
        if not cur or cur["sid"] != sid:
            return []
        try:
            with open(cur["log_path"], "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - 12000))
                lines = f.read().decode(errors="replace").splitlines()
        except OSError:
            return []
        return [ln[:220] for ln in lines[-n:]]

    def cur_public(self):
        cur = self.cur
        if not cur:
            return None
        return {"sid": cur["sid"], "pid": cur["pid"], "started_at": cur["started_at"], "log_path": cur["log_path"],
                "alive": cur["proc"].poll() is None, "exit_code": cur["proc"].returncode, "exited_at": cur["exited_at"],
                "sent": {k: v["at"] for k, v in cur["sent"].items()}, "abort": cur["abort"], "killed": cur["killed"],
                "command": " ".join(cur["cmd"])}

    def view(self, sid):
        """Everything the dashboard shows about this session."""
        cur = self.cur
        if not cur or cur["sid"] != sid:
            return None
        st = self.status(sid)
        rec = st or cur.get("last_status") or {}
        tq, tq_text = self.torque(sid, rec)
        return {**self.cur_public(), "walker_state": rec.get("state"), "phase": rec.get("phase"), "setup": rec.get("setup"),
                "end_reason": rec.get("end_reason"), "safety_stop": rec.get("safety_stop"), "walker_exit_code": rec.get("exit_code"),
                "walker_log": rec.get("log"), "plot": rec.get("plot"), "torque": tq, "torque_text": tq_text,
                "status_age_s": round(time.time() - float(rec["wall_ts"]), 2) if rec.get("wall_ts") else None,
                "tail": self.tail(sid)}


def describe_command(cfg):
    return " ".join(json.dumps(a) if " " in a else a for a in WalkerSession(cfg, None, ".").command("<task id>"))
