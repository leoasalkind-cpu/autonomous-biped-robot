#!/usr/bin/env python3
"""MOCK V19 session walker for replay tests. Moves nothing and opens no hardware.

It reads the same command FIFO lines and writes the same status file as a walker with the agent bridge,
using the real bridge module (walker_bridge/agent_bridge.py) for the status, the agent walk bound and
the heartbeat lease. Timing follows the V19 session semantics seen in the floor logs: Stop_and_Stand acts
no earlier than 3 s after a walk starts, braking to standing takes 1.44 s, a turn runs its profile, finishes
and stands by itself, new commands start only from the standing hold. Every status carries "mock": true.

    python3 tools/mock_walker.py --status S --fifo F --heartbeat H [--start walking|standing]
                                 [--turn-seconds 4] [--session-seconds 150] [--safety-on Turn_Left]
"""
import argparse
import math
import os
import select
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "walker_bridge"))
from agent_bridge import AgentBridge  # noqa: E402

DT = 0.02
MIN_WALK_S, SETTLE_S, FINISH_S = 3.0, 1.44, 1.0
# The text of the real safety stop in logs/ppo_floor_v19_sess_t17p50_20261207_132805.json (Turn_Left, 2026-12-07 13:28)
REAL_SAFETY = "SAFETY STOP: floor: heading off by 20 deg > 20.0 (slip / spin) [reference: planned turn trajectory]"


class Seg:
    def __init__(self, kind, turn_s):
        self.kind, self.t, self.phase, self.req, self.stand_t, self.turn_s = kind, 0.0, "walk" if kind == "walk" else "turn", None, None, turn_s

    @property
    def phase_name(self):
        return {"stopping": "braking"}.get(self.phase, self.phase)


class MockSession:
    def __init__(self, args):
        self.args = args
        self.T_off, self.segments, self.commands, self._pending, self.seg = 0.0, [], [], None, None
        self.yaw = math.radians(-10.0)
        self._open("walk", "session start (Enter 2)")
        if args.start == "standing":
            self.seg.phase, self.seg.t = "standing", MIN_WALK_S + SETTLE_S

    def _open(self, kind, why):
        self.seg = Seg(kind, self.args.turn_seconds)
        self.segments.append({"i": len(self.segments), "kind": kind, "why": why, "start_session_t": round(self.T_off, 4),
                              "heading_target_deg": round(math.degrees(self.yaw), 3)})

    @property
    def session_t(self):
        return self.T_off + self.seg.t

    @property
    def phase_name(self):
        return self.seg.phase_name

    def watchdog_heading(self):
        return self.yaw

    def tracking_error_deg(self):
        return 0.0

    def _log(self, name, source, ok, why=""):
        self.commands.append({"command": name, "source": source, "session_t": round(self.session_t, 4), "segment": len(self.segments) - 1,
                              "state": self.phase_name, "accepted": ok, "why": why, "responded_session_t": None})
        return ok

    def request_command(self, name, source):
        if name == "Stop_and_Stand":
            if self.seg.kind != "walk":
                return self._log(name, source, False, "a turn stops by itself (Ctrl+C aborts)")
            if self.seg.phase != "walk" or self.seg.req is not None:
                return self._log(name, source, False, "already stopping / standing")
            self.seg.req = (source, self.seg.t)
            return self._log(name, source, True)
        if name not in ("Walk_Forward", "Turn_Left", "Turn_Right"):
            return self._log(name, source, False, "unknown command")
        if self._pending:
            return self._log(name, source, False, f"{self._pending['command']} already pending")
        if self.seg.phase != "standing":
            return self._log(name, source, False, "not standing yet (a new command starts only from the standing hold)")
        self._log(name, source, True)
        self._pending = self.commands[-1]
        return True

    def tick(self):
        if self._pending:
            P, self._pending = self._pending, None
            self.T_off += self.seg.t + DT
            kind = {"Walk_Forward": "walk", "Turn_Left": "turn_left", "Turn_Right": "turn_right"}[P["command"]]
            self._open(kind, f"{P['command']} ({P['source']})")
            P["responded_session_t"] = round(self.T_off, 4)
            return
        s = self.seg
        s.t += DT
        if s.kind == "walk" and s.phase == "walk" and s.req and s.t >= max(MIN_WALK_S, s.req[1]):
            s.phase, s.stop_at = "stopping", s.t
            for c in reversed(self.commands):
                if c["command"] == "Stop_and_Stand" and c["accepted"] and c["responded_session_t"] is None:
                    c["responded_session_t"] = round(self.session_t, 4)
                    break
        elif s.kind != "walk" and s.phase == "turn":
            sign = 1 if s.kind == "turn_left" else -1
            self.yaw += sign * math.radians(90) * DT / s.turn_s
            if s.t >= s.turn_s:
                s.phase = "finish"
        elif s.phase == "finish" and s.t >= s.turn_s + FINISH_S:
            s.phase, s.stop_at = "stopping", s.t
        if s.phase == "stopping" and s.t >= s.stop_at + SETTLE_S:
            s.phase = "standing"


class Handler:
    def __init__(self, ctl):
        self.ctl = ctl

    def dispatch(self, line, source):
        cmd, _, tag = line.strip().partition(" #")
        tag = "".join(ch for ch in tag if ch.isalnum() or ch in "-_")[:48]
        return self.ctl.request_command(cmd.split("(")[0], f"{source}#{tag}" if tag else source)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", required=True)
    ap.add_argument("--fifo", required=True)
    ap.add_argument("--heartbeat", required=True)
    ap.add_argument("--walker", default="v19_sess_t17p50")
    ap.add_argument("--start", choices=("walking", "standing"), default="walking")
    ap.add_argument("--turn-seconds", type=float, default=4.0)
    ap.add_argument("--session-seconds", type=float, default=150.0)
    ap.add_argument("--max-walk-s", type=float, default=8.0)
    ap.add_argument("--safety-on", default=None, help="e.g. Turn_Left: end that segment after 1.5 s with the real safety-stop text")
    a = ap.parse_args()
    os.environ.update(BLUEBOT_AGENT_STATUS=a.status, BLUEBOT_AGENT_HEARTBEAT=a.heartbeat, BLUEBOT_AGENT_MAX_WALK_S=str(a.max_walk_s))
    fifo = Path(a.fifo)
    if not fifo.exists():
        os.mkfifo(fifo, 0o600)
    fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    ctl = MockSession(a)
    handler = Handler(ctl)
    bridge = AgentBridge.from_env(walker=a.walker, bundle_sha256="mock", session_limit_s=a.session_seconds, mode="MOCK walker (replay)",
                                  fake=True, motion_enabled=False, joint_names=[f"joint{i}" for i in range(1, 9)])
    bridge.base["mock"] = True
    print(f"MOCK walker: status {a.status}, FIFO {a.fifo}, start {a.start}", flush=True)
    buf, k, reason = b"", 0, None
    try:
        nxt = time.monotonic()
        while ctl.session_t < a.session_seconds:
            r, _, _ = select.select([fd], [], [], 0)
            if r:
                chunk = os.read(fd, 4096)
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    ok = handler.dispatch(line.decode(errors="ignore"), "agent")
                    print(f"  {line.decode()!r} -> {'accepted' if ok else 'ignored: ' + ctl.commands[-1]['why']}", flush=True)
            ctl.tick()
            if a.safety_on and ctl.segments[-1]["why"].startswith(a.safety_on) and ctl.seg.t >= 1.5:
                raise RuntimeError(REAL_SAFETY)
            imu = {"yaw": ctl.yaw, "stamp": time.monotonic(), "gravity_robot": [0.05, 0.0, -0.998], "gyro_robot": [0.0, 0.0, 0.0]}
            bridge.tick(k, ctl, handler, imu, [0.0] * 8, [0.001] * 8, [], None)
            k += 1
            nxt += DT
            time.sleep(max(0.0, nxt - time.monotonic()))
    except RuntimeError as exc:
        reason = exc
        print(f"MOCK walker: {exc}", flush=True)
    finally:
        bridge.ended(reason, ctl)
        os.close(fd)


if __name__ == "__main__":
    main()
