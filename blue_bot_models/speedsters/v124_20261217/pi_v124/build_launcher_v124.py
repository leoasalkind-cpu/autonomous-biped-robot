#!/usr/bin/env python3
"""MAC ONLY: builds pi/ppo_run_v124.py = the Pi's current launcher (ppo_suspended_test.py as copied read-only from the Pi on 12-17 11:39,
sha256 eb723fc9) + the V124 family-walker changes below. Every change is an exact, asserted string replacement, so the rest of the
launcher (homing, hold-for-lowering, static check, logging, stale-data / temperature / watchdog stops, torque off) is byte-for-byte the
deployed code. ppo_suspended_test.py and ppo_run_v122.py are NOT changed: ppo_run_v124.py is a separate, new file.
  1. walkers: ONLY folders with run_family.json (the V124 family walkers)
  2. controller: bluebot_deploy.family_ref.FamilyWalkController (speed family + home fade-in + speed plan), start phase from the
     bundle; the plan owns the command input (--pace self|time, --accel for the timed ramp); knees 85 deg as V122
  3. operator switches as V122 (--no-gyro-stop --no-tilt-stop --no-heading-stop --no-jump-stop --no-stall-stop, --no-motion-stops);
     default all ON
  4. per-tick log: planned speed, leg-speed estimate, gait period (for the floor analysis)"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / 'v120_20261217' / 'pi_v122' / 'pi_snapshot_20261217' / 'ppo_suspended_test.py'
SRC_SHA = 'eb723fc94e1cb32f637223ffdf95b1a799f8b81a774707d473baa7c4a3ee7db7'
OUT = HERE / 'pi' / 'ppo_run_v124.py'

P = [
    ('"""walk_floor_compare_stage: the bus-stage launcher',
     '"""ppo_run_v124.py (2026-12-17): the V124 WALK -> JOG -> RUN family-walker launcher = the Pi\'s ppo_suspended_test.py (sha256 eb723fc9,\n'
     'as on the Pi 12-17) + family walkers (bluebot_deploy/family_ref.py: speed-blended teacher family as the reference, home fade-in,\n'
     'speed plan --pace self (the robot\'s own leg-speed estimate + 0.06 m/s, bluebot_deploy/speed_gov.py) or --pace time (timed ramp),\n'
     'knees to 85 deg) + operator switches for the motion stops (--no-gyro-stop --no-tilt-stop --no-heading-stop --no-jump-stop\n'
     '--no-stall-stop, or --no-motion-stops; default all ON). Runs ONLY family walkers (run_family.json); ppo_suspended_test.py,\n'
     'ppo_run_v122.py and every other walker are unchanged. Built on the Mac by speedsters/v124_20261217/pi_v124/build_launcher_v124.py.\n\n'
     'walk_floor_compare_stage: the bus-stage launcher'),
    ("WALKER_DIR = HERE / 'artifacts' / 'walkers'\n",
     "WALKER_DIR = HERE / 'artifacts' / 'walkers'\n"
     "# 2026-12-17 V124: this launcher runs ONLY the family walkers (artifacts/walkers/<name>/run_family.json)\n"
     "FAMILY_WALKERS = tuple(sorted(p.name for p in WALKER_DIR.glob('*') if (p / 'run_family.json').exists()))\n"
     "WALKERS = FAMILY_WALKERS\n"
     "MOTION_STOPS = ('gyro', 'tilt', 'heading', 'jump', 'stall')     # operator switches (default ON)\n"),
    ("        self.cfg, self.reference_record = effective_config(args.walker, self.walker_dir, self.cfg, self.actor_sha256)\n",
     "        self.cfg, self.reference_record = effective_config(args.walker, self.walker_dir, self.cfg, self.actor_sha256)\n"
     "        from bluebot_deploy.family_ref import is_family_bundle, load_family, widen_cfg, widen_hardware   # 2026-12-17 V124\n"
     "        if self.composite or not is_family_bundle(self.walker_dir):\n"
     "            raise SystemExit(f'{args.walker}: not a V124 family walker (no run_family.json): use ppo_suspended_test.py')\n"
     "        self.family = load_family(self.walker_dir)               # refuses unless run_family.json names this actor.npz (sha256)\n"
     "        self.cfg = widen_cfg(self.cfg, self.family)              # this walker's controller: knee upper limit 85 deg (as trained)\n"
     "        F_ = self.family\n"
     "        self.family_record = {'run_family_sha256': file_sha256(self.walker_dir / 'run_family.json'), 'source': F_['source'],\n"
     "                              'pace': getattr(args, 'pace', None) or F_['pace_default'], 'pace_trained': F_['pace_trained'],\n"
     "                              'accel_mps2': float(getattr(args, 'accel', None) or F_['accel_default_mps2']),\n"
     "                              'accel_trained_mps2': F_['accel_trained_mps2'], 'v_top_mps': F_['v_top_mps'], 'speeds': F_['v'],\n"
     "                              'periods_s': F_['T'], 'hold_s': F_['hold_s'], 'fade_in_s': F_['blend_s'], 'lead_s': F_['lead_s'],\n"
     "                              'cmd_div': F_['cmd_div'], 'phase0': F_['phase0'], 'knee_hi_deg': F_['knee_hi_deg'],\n"
     "                              'knee_permitted_deg': F_['knee_permitted_deg'],\n"
     "                              'hardware_this_run': widen_hardware(self.sm, self.win, F_),   # in memory, this run only\n"
     "                              'motion_stops_off': [s for s in MOTION_STOPS if getattr(args, f'no_{s}_stop', False)]}\n"
     "        self.log['family_walker'] = self.family_record\n"),
    ("        else:\n            ctl = WalkController(cfg, NumpyActor(self.actor_path))\n",
     "        else:                                            # 2026-12-17 V124: speed family + fade-in + speed plan (bluebot_deploy/family_ref.py)\n"
     "            from bluebot_deploy.family_ref import FamilyWalkController\n"
     "            ctl = FamilyWalkController(cfg, NumpyActor(self.actor_path), self.family, pace=self.family_record['pace'],\n"
     "                                       accel=self.family_record['accel_mps2'])\n"
     "            command = 0.0                                # the speed plan sets the command input\n"),
    ("        scfg['safety']['servo_max_age_s'] = SERVO_MAX_AGE_S\n",
     "        scfg['safety']['servo_max_age_s'] = SERVO_MAX_AGE_S\n"
     "        off = set(self.family_record['motion_stops_off'])     # 2026-12-17 V124: operator-chosen motion stops OFF (this launcher only)\n"
     "        if 'tilt' in off:\n"
     "            scfg['safety']['max_tilt_deg'] = 180.0\n"
     "        if 'jump' in off:\n"
     "            scfg['safety']['max_target_step_rad'] = 1e9\n"),
    ("        accel = float(cfg.get('command_accel_mps2', 0.0))\n        v_cmd = 0.0 if accel > 0 else command\n"
     "        ctl.start(imu['gravity_robot'], imu['gyro_robot'], state['q'], state['qd'], imu['yaw'], v_cmd)\n",
     "        accel = 0.0                                      # V124: the controller's speed plan owns the command input\n"
     "        v_cmd = 0.0\n"
     "        ctl.start(imu['gravity_robot'], imu['gyro_robot'], state['q'], state['qd'], imu['yaw'], v_cmd, phase0=float(self.family['phase0']))\n"),
    ("                    if tilt_fault:\n                        faults.append(tilt_fault)\n"
     "                    if gyro > FLOOR['max_gyro_rad_s']:\n",
     "                    if tilt_fault and 'tilt' not in off:\n                        faults.append(tilt_fault)\n"
     "                    if gyro > FLOOR['max_gyro_rad_s'] and 'gyro' not in off:\n"),
    ("                    if heading_fault:\n                        faults.append(heading_fault)\n",
     "                    if heading_fault and 'heading' not in off:\n                        faults.append(heading_fault)\n"),
    ("                if prev_q_cmd is not None and not rehearse:          # dashboard stall rule on the newest reads\n",
     "                if prev_q_cmd is not None and not rehearse and 'stall' not in off:   # dashboard stall rule on the newest reads\n"),
    ("                                   'q_ref': np.round(info['q_ref'], 4).tolist(),\n",
     "                                   'q_ref': np.round(info['q_ref'], 4).tolist(),\n"
     "                                   **({'v_plan_mps': round(float(info['v_plan']), 4), 'v_est_mps': round(float(info['v_est']), 4),\n"
     "                                       'period_s': round(float(info['period']), 4)} if 'v_plan' in info else {}),   # 2026-12-17 V124\n"),
    ("    ap.add_argument('--walker', required=True, choices=WALKERS, help='policy bundle in artifacts/walkers/ (required)')\n",
     "    ap.add_argument('--walker', required=True, choices=WALKERS, help='V124 family walker in artifacts/walkers/ (required)')\n"
     "    ap.add_argument('--pace', choices=('self', 'time'), default=None, help='2026-12-17 speed plan: self = follows the robot\\'s own '\n"
     "                    'leg-speed estimate (+0.06 m/s), time = timed ramp (--accel); default: as the walker was trained')\n"
     "    ap.add_argument('--accel', type=float, default=None, help='timed ramp, m/s^2 (0.02 .. 0.5; default 0.10)')\n"
     "    for s_, what_ in (('gyro', f\"floor body-rotation stop (> {FLOOR['max_gyro_rad_s']} rad/s)\"),\n"
     "                      ('tilt', 'floor tilt rule AND the safety monitor tilt limit'),\n"
     "                      ('heading', f\"floor heading watchdog ({FLOOR['max_heading_error_deg']} deg)\"),\n"
     "                      ('jump', 'target jump stop (one-tick target step limit)'),\n"
     "                      ('stall', f\"stall stop (joint > {FLOOR['stall_lag_deg']} deg behind for {FLOOR['stall_time_s']} s)\")):\n"
     "        ap.add_argument(f'--no-{s_}-stop', action='store_true', help=f'2026-12-17 operator switch: OFF = no {what_}')\n"
     "    ap.add_argument('--no-motion-stops', action='store_true', help='all five motion stops above OFF')\n"),
    ("    args = ap.parse_args()\n",
     "    args = ap.parse_args()\n"
     "    if args.no_motion_stops:                         # 2026-12-17 V124\n"
     "        for s_ in MOTION_STOPS:\n"
     "            setattr(args, f'no_{s_}_stop', True)\n"),
    ("    args.speed_dps = min(args.speed_dps, 30.0)\n",
     "    args.speed_dps = min(args.speed_dps, 30.0)\n"
     "    _F = json.loads((WALKER_DIR / args.walker / 'run_family.json').read_text())   # 2026-12-17 V124: top command input (top speed / cmd_div)\n"
     "    args.command = round(float(_F['v_top_mps']) / float(_F['cmd_div']), 5)\n"),
    ("    rr = r.reference_record\n    print(f\"stepping reference swing lift:",
     "    fr_ = r.family_record\n"
     "    kn_ = fr_['hardware_this_run']['knees']\n"
     "    print(f\"V124 FAMILY WALKER: walk -> jog -> run, teachers {', '.join(f'{v:.2f}' for v in fr_['speeds'])} m/s; top speed \"\n"
     "          f\"{fr_['v_top_mps']} m/s; speed plan '{fr_['pace']}' (trained: {fr_['pace_trained']})\"\n"
     "          + (f\", timed ramp {fr_['accel_mps2']} m/s^2 after {fr_['hold_s']} s\" if fr_['pace'] == 'time' else\n"
     "             ' = own leg-speed estimate + 0.06 m/s')\n"
     "          + f\"; reference fades in from home over {fr_['fade_in_s']} s; knees to {fr_['knee_hi_deg']} deg this run (servo windows: left \"\n"
     "          f\"{kn_['left']['after']['window_counts']}, right {kn_['right']['after']['window_counts']})\", flush=True)\n"
     "    print('MOTION STOPS OFF (operator choice): ' + (', '.join(fr_['motion_stops_off']) or 'none') + ' | still ON: stale IMU / servo data, '\n"
     "          'missing servo, temperature, non-finite output, watchdog, Ctrl+C, torque off at the end', flush=True)\n"
     "    rr = r.reference_record\n    print(f\"stepping reference (NOT used by the family walker) swing lift:"),
    ("                  f\"stale IMU/servo data, temperature, watchdog; then home, TORQUE OFF (robot settles into the support).\")\n",
     "                  f\"stale IMU/servo data, temperature, watchdog; then home, TORQUE OFF (robot settles into the support).\")\n"
     "            print(f\"V124 CORRECTION to the plan above: the speed plan '{r.family_record['pace']}' sets the speed (up to \"\n"
     "                  f\"{r.family_record['v_top_mps']} m/s; the 'command' shown is the command INPUT = speed / {r.family_record['cmd_div']:g}); \"\n"
     "                  f\"motion stops OFF this run: {', '.join(r.family_record['motion_stops_off']) or 'none'}\", flush=True)\n"),
]
P2 = [
    ('print(f"walking: {args.seconds:.1f} s, command ramping to {args.command} m/s")',
     'print(f"walking: {args.seconds:.1f} s, speed plan from standing (command input up to {args.command})")', 2),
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
