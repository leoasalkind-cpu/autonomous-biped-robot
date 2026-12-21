#!/usr/bin/env python3
"""Install the agent state bridge into a V19 walker checkout (anchored edits in 3 files + 1 new module).

    python3 walker_bridge/apply_bridge.py --check  /home/leo/bluebot_walk_v13_ism330   # show what would change, write nothing
    python3 walker_bridge/apply_bridge.py --apply  /home/leo/bluebot_walk_v13_ism330   # backup_<time>_pre_agent_bridge/ first
    python3 walker_bridge/apply_bridge.py --apply  <scratch copy>                        # what tests/test_walker_bridge.py does

Edits (the bridge is inert unless BLUEBOT_AGENT_STATUS is set, so normal launches behave as before):
  bluebot_deploy/agent_bridge.py   new: status file, agent walk bound, agent heartbeat lease (see that file)
  bluebot_deploy/commands.py       dispatch() accepts 'Command #<id>' and records the source as 'agent#<id>'
  ppo_suspended_test.py            create the bridge with the session's live commands; call it once per tick; report the end
                                   (including a SAFETY STOP) from the PPO loop's finally block
  bluebot_deploy/hardware_pi.py    (v2) ServoReader claims the servo-bus lock before opening a real port (the hub's
                                   read-only telemetry hands the port over); the sensors publish their own servo
                                   temperature / voltage / position samples to servo_status.json (5 Hz, read-only)
Upgrades: edits already present are skipped, so a v1 install gets only the v2 edits and the new module.
Refuses if an anchor is missing or appears more than once (a different walker version), or if fully applied.
"""
import argparse
import difflib
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

EDITS = {
    'bluebot_deploy/commands.py': [(
        "        cmd = line.strip().split('(')[0]\n",
        "        cmd, _, tag = line.strip().partition(' #')              # agent state bridge: 'Walk_Forward #<id>' -> source 'agent#<id>'\n"
        "        cmd = cmd.split('(')[0]\n"
        "        tag = ''.join(ch for ch in tag if ch.isalnum() or ch in '-_')[:48]\n"
        "        if tag:\n"
        "            source = f'{source}#{tag}'\n",
    )],
    'ppo_suspended_test.py': [
        ("            script = parse_script(self.args)\n",
         "            script = parse_script(self.args)\n"
         "            from bluebot_deploy.agent_bridge import AgentBridge   # agent state bridge (inert unless BLUEBOT_AGENT_STATUS is set)\n"
         "            self.agent_bridge = AgentBridge.from_env(walker=self.args.walker, bundle_sha256=self.actor_sha256, session_limit_s=seconds,\n"
         "                                                     mode='floor' if self.args.floor else 'rehearsal', fake=bool(self.args.fake),\n"
         "                                                     motion_enabled=not rehearse, joint_names=list(sm.names))\n"),
        ("                cmd_dist += float(ctl.cmd) * dt\n",
         "                cmd_dist += float(ctl.cmd) * dt\n"
         "                if getattr(self, 'agent_bridge', None) is not None:   # agent state bridge: status, walk bound, heartbeat lease\n"
         "                    self.agent_bridge.tick(k, ctl, self.cmd_handler, imu, state['q'], q_cmd, faults, cmd_dist)\n"),
        ("        finally:\n            if live is not None:\n                for L in live:\n                    L.__exit__(None, None, None)\n",
         "        finally:\n"
         "            if getattr(self, 'agent_bridge', None) is not None:      # agent state bridge: end reason (e.g. SAFETY STOP)\n"
         "                self.agent_bridge.ended(sys.exc_info()[1], ctl)\n"
         "            if live is not None:\n                for L in live:\n                    L.__exit__(None, None, None)\n"),
    ],
    'bluebot_deploy/hardware_pi.py': [
        ("            raw = serial.Serial(port, baud, timeout=timeout, exclusive=True)   # like the dashboard: one owner only\n",
         "            from .agent_bridge import claim_servo_bus    # agent state bridge v2: the hub's read-only telemetry hands the bus over\n"
         "            claim_servo_bus(port)\n"
         "            raw = serial.Serial(port, baud, timeout=timeout, exclusive=True)   # like the dashboard: one owner only\n"),
        ("        self.status_k, self.last_status = 0, 0.0\n",
         "        self.status_k, self.last_status = 0, 0.0\n"
         "        from .agent_bridge import publish_servo_health    # agent state bridge v2: servo health samples -> servo_status.json\n"
         "        publish_servo_health(self)\n"),
    ],
}


def plan(target):
    out = {}
    for rel, edits in EDITS.items():
        path = target / rel
        text = path.read_text()
        new = text
        for old, rep in edits:
            if rep in new:                           # already applied (upgrade from an earlier bridge version)
                continue
            n = new.count(old)
            if n != 1:
                raise SystemExit(f'{path}: anchor found {n} times (expected 1); walker version differs, nothing changed:\n{old}')
            new = new.replace(old, rep)
        if new != text:
            out[rel] = (text, new)
    module = (HERE / 'agent_bridge.py').read_text()
    installed = target / 'bluebot_deploy' / 'agent_bridge.py'
    current = installed.read_text() if installed.exists() else ''
    if module != current:
        out['bluebot_deploy/agent_bridge.py'] = (current, module)
    if not out:
        raise SystemExit(f'{target}: the agent state bridge is already applied and up to date (nothing to change)')
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', action='store_true')
    g.add_argument('--apply', action='store_true')
    ap.add_argument('--no-backup', action='store_true', help='for scratch copies only')
    ap.add_argument('target', type=Path)
    a = ap.parse_args()
    target = a.target.resolve()
    if not (target / 'ppo_suspended_test.py').is_file():
        raise SystemExit(f'{target}: not a walker checkout (no ppo_suspended_test.py)')
    changes = plan(target)
    for rel, (old, new) in changes.items():
        sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f'a/{rel}', f'b/{rel}', n=1))
    if a.check:
        print(f'\n--check: nothing written. Apply with --apply {target}')
        return
    if not a.no_backup:
        backup = target / f'backup_{time.strftime("%Y%m%d_%H%M%S")}_pre_agent_bridge'
        for rel, (old, _) in changes.items():
            if not (target / rel).exists():
                continue
            dest = backup / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target / rel, dest)
        print(f'backup: {backup}')
    for rel, (_, new) in changes.items():
        (target / rel).write_text(new)
    print(f'applied the agent state bridge to {target}')


if __name__ == '__main__':
    main()
