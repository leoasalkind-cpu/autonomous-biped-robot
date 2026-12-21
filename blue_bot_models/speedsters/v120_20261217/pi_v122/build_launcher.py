#!/usr/bin/env python3
"""MAC ONLY: builds pi/ppo_run_v122.py = the Pi's current launcher (experiments/heading_trim_20261210/to_pi_v2/ppo_suspended_test.py,
sha256 6b858d93..., installed 12-10) + the V122 table-walker changes below. Every change is an exact, asserted string replacement, so
the rest of the launcher (homing, hold-for-lowering, static check, logging, stale-data / temperature / watchdog stops, torque off) is
byte-for-byte the deployed code. The deployed ppo_suspended_test.py itself is NOT changed: ppo_run_v122.py is a separate, new file.
  1. walkers: ONLY folders with run_table.json (the V122 table walkers); every other walker keeps ppo_suspended_test.py
  2. controller: bluebot_deploy.table_ref.TableWalkController (teacher table reference + 0.7 s clock), start phase from the table,
     command input = the table's 0.05 m/s as a step (as trained); knees 85 deg in the controller, servo map and motion windows
  3. operator switches (user 12-17: "i dont care about any jyro or other safties"): --no-gyro-stop, --no-tilt-stop, --no-heading-stop,
     --no-jump-stop, --no-stall-stop, --no-motion-stops (all five). Default: all ON, as before. Logged and printed at the start."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / 'pi_snapshot_20261217' / 'ppo_suspended_test.py'        # 12-17 11:39: copied from the Pi (read only)
SRC_SHA = 'eb723fc94e1cb32f637223ffdf95b1a799f8b81a774707d473baa7c4a3ee7db7'
OUT = HERE / 'pi' / 'ppo_run_v122.py'

P = [
    ('"""walk_floor_compare_stage: the bus-stage launcher',
     '"""ppo_run_v122.py (2026-12-17): the V122 RUN walker launcher = the Pi\'s ppo_suspended_test.py (sha256 eb723fc9, as on the Pi 12-17) + teacher-table walkers\n'
     '(bluebot_deploy/table_ref.py: teacher A7 joint table as the reference, 0.7 s clock, knees to 85 deg) + operator switches for the motion\n'
     'stops (--no-gyro-stop --no-tilt-stop --no-heading-stop --no-jump-stop --no-stall-stop, or --no-motion-stops; default all ON). Runs ONLY\n'
     'table walkers (run_table.json); ppo_suspended_test.py and every other walker are unchanged. Built on the Mac by\n'
     'speedsters/v120_20261217/pi_v122/build_launcher.py (asserted string replacements).\n\n'
     'walk_floor_compare_stage: the bus-stage launcher'),
    ("WALKER_DIR = HERE / 'artifacts' / 'walkers'\n",
     "WALKER_DIR = HERE / 'artifacts' / 'walkers'\n"
     "# 2026-12-17 V122: this launcher runs ONLY the teacher-table walkers (artifacts/walkers/<name>/run_table.json)\n"
     "TABLE_WALKERS = tuple(sorted(p.name for p in WALKER_DIR.glob('*') if (p / 'run_table.json').exists()))\n"
     "WALKERS = TABLE_WALKERS\n"
     "MOTION_STOPS = ('gyro', 'tilt', 'heading', 'jump', 'stall')     # operator switches (default ON)\n"),
    ("        self.cfg, self.reference_record = effective_config(args.walker, self.walker_dir, self.cfg, self.actor_sha256)\n",
     "        self.cfg, self.reference_record = effective_config(args.walker, self.walker_dir, self.cfg, self.actor_sha256)\n"
     "        from bluebot_deploy.table_ref import is_table_bundle, load_table, widen_cfg, widen_hardware   # 2026-12-17 V122\n"
     "        if self.composite or not is_table_bundle(self.walker_dir):\n"
     "            raise SystemExit(f'{args.walker}: not a table walker (no run_table.json): use ppo_suspended_test.py')\n"
     "        self.table = load_table(self.walker_dir)                 # refuses unless run_table.json names this actor.npz (sha256)\n"
     "        self.cfg = widen_cfg(self.cfg, self.table)               # this walker's controller: knee upper limit 85 deg (as trained)\n"
     "        self.table_record = {'run_table_sha256': file_sha256(self.walker_dir / 'run_table.json'), 'period_s': self.table['period_s'],\n"
     "                             'lead_s': self.table['lead_s'], 'phase0': self.table['phase0'], 'command_mps': self.table['command_mps'],\n"
     "                             'command_step': bool(self.table.get('command_step')), 'knee_hi_deg': self.table['knee_hi_deg'],\n"
     "                             'knee_permitted_deg': self.table['knee_permitted_deg'],\n"
     "                             'hardware_this_run': widen_hardware(self.sm, self.win, self.table),   # in memory, this run only\n"
     "                             'motion_stops_off': [s for s in MOTION_STOPS if getattr(args, f'no_{s}_stop', False)]}\n"
     "        self.log['table_walker'] = self.table_record\n"),
    ("        else:\n            ctl = WalkController(cfg, NumpyActor(self.actor_path))\n",
     "        else:                                            # 2026-12-17 V122: teacher table reference + clock (bluebot_deploy/table_ref.py)\n"
     "            from bluebot_deploy.table_ref import TableWalkController\n"
     "            ctl = TableWalkController(cfg, NumpyActor(self.actor_path), self.table)\n"
     "            command = float(self.table['command_mps'])  # the command input it was trained with\n"),
    ("        scfg['safety']['servo_max_age_s'] = SERVO_MAX_AGE_S\n",
     "        scfg['safety']['servo_max_age_s'] = SERVO_MAX_AGE_S\n"
     "        off = set(self.table_record['motion_stops_off'])      # 2026-12-17 V122: operator-chosen motion stops OFF (this launcher only)\n"
     "        if 'tilt' in off:\n"
     "            scfg['safety']['max_tilt_deg'] = 180.0\n"
     "        if 'jump' in off:\n"
     "            scfg['safety']['max_target_step_rad'] = 1e9\n"),
    ("        accel = float(cfg.get('command_accel_mps2', 0.0))\n        v_cmd = 0.0 if accel > 0 else command\n"
     "        ctl.start(imu['gravity_robot'], imu['gyro_robot'], state['q'], state['qd'], imu['yaw'], v_cmd)\n",
     "        accel = 0.0 if self.table.get('command_step') else float(cfg.get('command_accel_mps2', 0.0))   # V122: trained with a step\n"
     "        v_cmd = 0.0 if accel > 0 else command\n"
     "        ctl.start(imu['gravity_robot'], imu['gyro_robot'], state['q'], state['qd'], imu['yaw'], v_cmd, phase0=float(self.table['phase0']))\n"),
    ("                    if tilt_fault:\n                        faults.append(tilt_fault)\n"
     "                    if gyro > FLOOR['max_gyro_rad_s']:\n",
     "                    if tilt_fault and 'tilt' not in off:\n                        faults.append(tilt_fault)\n"
     "                    if gyro > FLOOR['max_gyro_rad_s'] and 'gyro' not in off:\n"),
    ("                    if heading_fault:\n                        faults.append(heading_fault)\n",
     "                    if heading_fault and 'heading' not in off:\n                        faults.append(heading_fault)\n"),
    ("                if prev_q_cmd is not None and not rehearse:          # dashboard stall rule on the newest reads\n",
     "                if prev_q_cmd is not None and not rehearse and 'stall' not in off:   # dashboard stall rule on the newest reads\n"),
    ("    ap.add_argument('--walker', required=True, choices=WALKERS, help='policy bundle in artifacts/walkers/ (required)')\n",
     "    ap.add_argument('--walker', required=True, choices=WALKERS, help='V122 table walker in artifacts/walkers/ (required)')\n"
     "    for s_, what_ in (('gyro', f\"floor body-rotation stop (> {FLOOR['max_gyro_rad_s']} rad/s)\"),\n"
     "                      ('tilt', 'floor tilt rule AND the safety monitor tilt limit'),\n"
     "                      ('heading', f\"floor heading watchdog ({FLOOR['max_heading_error_deg']} deg)\"),\n"
     "                      ('jump', 'target jump stop (one-tick target step limit)'),\n"
     "                      ('stall', f\"stall stop (joint > {FLOOR['stall_lag_deg']} deg behind for {FLOOR['stall_time_s']} s)\")):\n"
     "        ap.add_argument(f'--no-{s_}-stop', action='store_true', help=f'2026-12-17 operator switch: OFF = no {what_}')\n"
     "    ap.add_argument('--no-motion-stops', action='store_true', help='all five motion stops above OFF')\n"),
    ("    args = ap.parse_args()\n",
     "    args = ap.parse_args()\n"
     "    if args.no_motion_stops:                         # 2026-12-17 V122\n"
     "        for s_ in MOTION_STOPS:\n"
     "            setattr(args, f'no_{s_}_stop', True)\n"),
    ("    args.speed_dps = min(args.speed_dps, 30.0)\n",
     "    args.speed_dps = min(args.speed_dps, 30.0)\n"
     "    args.command = float(json.loads((WALKER_DIR / args.walker / 'run_table.json').read_text())['command_mps'])   # 2026-12-17 V122: as trained\n"),
    ("    rr = r.reference_record\n    print(f\"stepping reference swing lift:",
     "    tr_ = r.table_record\n"
     "    kn_ = tr_['hardware_this_run']['knees']\n"
     "    print(f\"V122 TABLE WALKER: teacher joint table, {tr_['period_s']} s cycle (+{1000 * tr_['lead_s']:.0f} ms lead), start phase {tr_['phase0']}, \"\n"
     "          f\"command input {tr_['command_mps']} m/s (step, as trained); knees to {tr_['knee_hi_deg']} deg this run (servo windows: left \"\n"
     "          f\"{kn_['left']['after']['window_counts']}, right {kn_['right']['after']['window_counts']}; measured bend - 3 deg: \"\n"
     "          f\"{tr_['knee_permitted_deg']})\", flush=True)\n"
     "    print('MOTION STOPS OFF (operator choice): ' + (', '.join(tr_['motion_stops_off']) or 'none') + ' | still ON: stale IMU / servo data, '\n"
     "          'missing servo, temperature, non-finite output, watchdog, Ctrl+C, torque off at the end', flush=True)\n"
     "    rr = r.reference_record\n    print(f\"stepping reference (NOT used by the table walker) swing lift:"),
    ("                  f\"stale IMU/servo data, temperature, watchdog; then home, TORQUE OFF (robot settles into the support).\")\n",
     "                  f\"stale IMU/servo data, temperature, watchdog; then home, TORQUE OFF (robot settles into the support).\")\n"
     "            print(f\"V122 CORRECTION to the plan above: command input {args.command} m/s as a STEP (no ramp, as trained); motion stops OFF \"\n"
     "                  f\"this run: {', '.join(r.table_record['motion_stops_off']) or 'none'}\", flush=True)\n"),
]
P2 = [   # (old, new, expected count)
    ('print(f"walking: {args.seconds:.1f} s, command ramping to {args.command} m/s")',
     'print(f"walking: {args.seconds:.1f} s, command input {args.command} m/s (step, as trained)")', 2),
]


def main():
    s = SRC.read_text()
    assert hashlib.sha256(SRC.read_bytes()).hexdigest() == SRC_SHA, 'source launcher changed'
    for a, b in P:
        n = s.count(a)
        assert n == 1, (n, a[:80])
        s = s.replace(a, b)
    for a, b, k in P2:
        n = s.count(a)
        assert n == k, (n, a[:80])
        s = s.replace(a, b)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(s)
    print('wrote', OUT, hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
