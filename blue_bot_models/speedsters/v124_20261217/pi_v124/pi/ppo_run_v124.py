#!/usr/bin/env python3
"""ppo_run_v124.py (2026-12-17): the V124 WALK -> JOG -> RUN family-walker launcher = the Pi's ppo_suspended_test.py (sha256 eb723fc9,
as on the Pi 12-17) + family walkers (bluebot_deploy/family_ref.py: speed-blended teacher family as the reference, home fade-in,
speed plan --pace self (the robot's own leg-speed estimate + 0.06 m/s, bluebot_deploy/speed_gov.py) or --pace time (timed ramp),
knees to 85 deg) + operator switches for the motion stops (--no-gyro-stop --no-tilt-stop --no-heading-stop --no-jump-stop
--no-stall-stop, or --no-motion-stops; default all ON). Runs ONLY family walkers (run_family.json); ppo_suspended_test.py,
ppo_run_v122.py and every other walker are unchanged. Built on the Mac by speedsters/v124_20261217/pi_v124/build_launcher_v124.py.

walk_floor_compare_stage: the bus-stage launcher with a REQUIRED --walker (goal_v2 | v05a_450k), per-walker gates and
per-tick comparison logging. Everything else (homing, hold-for-lowering, static check, floor limits, speed choices, IMU /
tilt / heading / rotation / servo / stall / temperature / voltage checks, watchdogs, torque off, operator checklist) is the
bus stage's code unchanged. Walker bundles: artifacts/walkers/<walker>/ (verified on the Mac: tests/mac_walkers.py).
Additions (logging only): first walking tick (monotonic + wall clock), Enter press time, per tick commanded distance
(integral of the commanded speed), torso pitch / roll; trial record (--cover, --mass-kg); stop reason; actor sha256.

SUSPENDED PPO MOTOR TEST: walk_v2_speed_control on the real servos, robot HANGING (feet clear), single bus.

50 Hz policy + ONE batched 8-servo write per tick; a dedicated bus thread keeps the single bus busy with round-robin
position reads between the writes, every sample timestamped (bluebot_deploy/single_bus.py; MuJoCo model:
tests/sim_single_bus_50hz.py). Never floor walking. Powered mode requires the latest rehearsal to PASS the gate:
reads/tick >= 2.5, no stale-feedback faults, no overruns, max feedback age <= 120 ms, no bus errors.

    python3 ppo_suspended_test.py                    # REHEARSAL (default, nothing moves): the full 50 Hz loop on the
                                                     #   real IMU and servos with the writes replaced by an equal wait;
                                                     #   reports reads/tick, feedback age, faults
    BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --enable-motion --seconds 5
    python3 ppo_suspended_test.py --fake --enable-motion          # simulated bus + IMU, no hardware

Powered floor with --hold-for-lowering (2026-12-05, run_floor_pickup): IMU calibrated at launch while Blue Bot rests still
("IMU calibrated - you can pick up Blue Bot now."), the same IMU reader keeps sampling; Enter 1 (suspended) -> fresh checks,
home, hold crouch; Enter 2 (lowered on the start line) -> static check -> walk. IMU loss / restart -> abort, recalibrate.
Authorization (2026-12-05): --floor and --home-only are authorized by the operator's command line alone (--enable-motion +
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK): the plan is printed and the run proceeds while the automatic checks pass. With
--hold-for-lowering the one operator action left is Enter after lowering (90 s timeout -> abort, torque off). The suspended
PPO test below still asks the checklist + typed code.
Powered suspended sequence (--enable-motion + env var + checklist + typed code):
  home crouch at <= 15 deg/s -> hold 1 s -> PPO for --seconds (<= 10; the policy's output blended in from home over
  1 s) -> back to home -> TORQUE OFF on all 8 with read-back. Joint angles between reads: newest read + speed x age
  (--estimator extrap, capped at 80 ms) or the newest read (hold). Safety stop (torque off) on: stale IMU/servo data,
  tilt, target jump (deploy_config limits; position staleness 120 ms, see SERVO_MAX_AGE_S), temperature (dashboard limits), a joint > 6 deg behind its command for 0.6 s, watchdog
  (no tick for 0.3 s), Ctrl+C. Torque off = limp: the robot must hang from its support.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.actor import NumpyActor  # noqa: E402
from bluebot_deploy.controller import WalkController  # noqa: E402
from bluebot_deploy.motor import Watchdog, install_stop_handlers  # noqa: E402
from bluebot_deploy.safety import SafetyMonitor  # noqa: E402
from bluebot_deploy.single_bus import SingleBusSensors  # noqa: E402
from motor_test import STALL_LAG_DEG, STALL_TIME_S, Run  # noqa: E402
from bluebot_deploy.homing import execute_home, hold, hold_until_enter, plan_home  # noqa: E402
from bluebot_deploy.heading_watchdog import heading_check  # noqa: E402

# 2026-12-13 TETHERED TEST MODE (operator request: robot held upright by a cord; watch the agent drive it). Opt-in per run only:
#   BLUEBOT_TETHERED_NO_STOPS=I_HOLD_THE_ROBOT
# Tilt, body rotation, heading, stall and stale-feedback stops become printed + logged WARNINGS instead of a TORQUE OFF.
# Still stopping in this mode: servo temperature limits (servo damage), a sensor dead for >= 1 s (stale servo / IMU
# >= 1000 ms, stale temperature), Ctrl+C, the servo-power switch, the 300 ms no-heartbeat hardware watchdog.
TETHERED = os.environ.get('BLUEBOT_TETHERED_NO_STOPS') == 'I_HOLD_THE_ROBOT'
TETHERED_DEAD_MS = 1000.0


def tethered_keeps(fault):
    """True = this fault still stops the run in tethered mode."""
    if ' C >= ' in fault or fault.startswith('stale temperature'):
        return True
    if fault.startswith('stale servo') or fault.startswith('stale IMU'):
        m = re.search(r'(\d+(?:\.\d+)?) ms', fault)
        return m is None or float(m.group(1)) >= TETHERED_DEAD_MS
    return False
HEADING_TRIM_MAX_DEG = 25.0                      # 2026-12-10 --heading-trim-deg bound (plain straight walkers)
HEADING_TRIM_RAMP_S = 5.0                        # 2026-12-10 default ramp: a -10 deg step at the start tripped the 20 deg watchdog at 1.2 s on the floor

MAX_SECONDS, MAX_COMMAND, MOVE_MS, BLEND_S, WATCHDOG_S = 10.0, 0.025, 20, 1.0, 0.3
TURN_DEG = {'left': 90.0, 'right': -90.0}         # + = left / CCW (launcher yaw convention)
# PROPOSAL (pending operator review): a 90 deg turn + K3 finish + stop + hold needs ~25-30 s (V18: command -> brake median 8.6 s, max
# 18.7 s; brake -> standing <= 4 s; hold 5 s). Turn walkers only may run up to TURN_MAX_SECONDS; every other walker keeps
# floor_limits.json max_seconds (15 s).
TURN_MAX_SECONDS = 30.0
SESSION_MAX_SECONDS = 150.0                       # V19 session walkers (walk -> STOP -> turn -> walk -> STOP -> turn: ~80-110 s)
SESSION_MIN_SECONDS = {'rehearsal': 5.0, 'powered': 15.0}     # rehearsal: the 5 s timing-gate run (3 s walk + timed STOP); powered: >= 15 s
FLOOR_SPEEDS = (0.025, 0.05)   # floor trial: only these two, both inside the trained command range [0, 0.05]
# Position staleness for THIS test only. deploy_config's 60 ms assumes a full 8-servo sweep every tick; on one bus
# with 50 Hz writes each joint is re-read every 2.7-4 ticks (53-80 ms, sim max 65 ms), so 60 ms would trip by
# design. 120 ms = two missed round-robin reads of the same joint. deploy_config.json is not changed.
SERVO_MAX_AGE_S = 0.12
FLOOR = json.loads((HERE / 'floor_limits.json').read_text())
# 2026-12-08: the floor tilt stop is ONE shared, direction-dependent rule (bluebot_deploy/tilt_rule.py): 15.5 deg pure forward
# pitch, 15 deg pure roll / backward, diagonal forward lean in between, total capped at 15.5 deg. Invalid limits refuse to start.
from bluebot_deploy.tilt_rule import TiltRule  # noqa: E402
TILT = TiltRule.from_limits(FLOOR)
# Optional SPLIT IMU freshness (candidate; absent file = the original single 50 ms rule): gyro <= 50 ms, trusted gravity
# <= 150 ms, <= 20 deg rotated since the trusted gravity; the orientation in between is gyro-propagated.
_IMU_SPLIT_PATH = HERE / 'imu_freshness.json'
IMU_SPLIT = json.loads(_IMU_SPLIT_PATH.read_text()) if _IMU_SPLIT_PATH.exists() else None
if __import__('os').environ.get('BLUEBOT_IMU_SPLIT') == 'off':     # can only select the ORIGINAL (stricter) rule
    IMU_SPLIT = None
if IMU_SPLIT is not None and (IMU_SPLIT.get('mode') != 'split' or IMU_SPLIT['gyro_max_age_s'] > 0.05
                              or IMU_SPLIT['gravity_max_age_s'] > 0.15 or IMU_SPLIT['max_rotation_since_gravity_deg'] > 20):
    raise SystemExit('imu_freshness.json outside the validated limits (gyro <= 50 ms, gravity <= 150 ms, rotation <= 20 deg)')     # floor-trial limits (also used by tests/sim_floor_trial.py)
FLOOR_CHECKLIST = [
    'Blue Bot stands on a FLAT, NON-SLIP floor, feet flat, area clear for 0.5 m ahead',
    'An OVERHEAD FALL-ARREST support is attached that catches the FULL weight by itself (it cannot let the robot reach '
    'the floor) - nobody needs to catch it by hand',
    'While Blue Bot STANDS, the support line is SLACK (visibly loose, carries no weight) and its anchor is directly above '
    'the robot or can travel forward with it (trolley / long line >= 1 m): it must not pull the robot back',
    'A tape measure lies on the floor beside the feet and a phone films from the SIDE (distance is measured from video)',
    'You can reach the PHYSICAL servo-power switch / plug and have tested that it cuts servo power',
    'People and cables are clear of the legs and of the walking path',
    'You understand: any fault = TORQUE OFF = the robot goes limp into the support',
]
EXTRAP_CAP_S = 0.08
WALKERS = ('goal_v2', 'v05a_450k')
# V8-stack composite walkers (V12 parents, V13 / V14+ descendants), one bundle per folder with controller.json
COMPOSITE_WALKERS = tuple(sorted(p.name for p in (Path(__file__).resolve().parent / 'artifacts' / 'walkers').glob('v1[2-9]_*')
                                 if (p / 'controller.json').exists()))
WALKERS = WALKERS + COMPOSITE_WALKERS
WALKER_DIR = HERE / 'artifacts' / 'walkers'
# 2026-12-17 V124: this launcher runs ONLY the family walkers (artifacts/walkers/<name>/run_family.json)
FAMILY_WALKERS = tuple(sorted(p.name for p in WALKER_DIR.glob('*') if (p / 'run_family.json').exists()))
WALKERS = FAMILY_WALKERS
MOTION_STOPS = ('gyro', 'tilt', 'heading', 'jump', 'stall')     # operator switches (default ON)


def file_sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pitch_roll_deg(g):
    """torso pitch (+ = leaning FORWARD / nose down) and roll (+ = right side down) from the unit gravity direction in the
    robot frame (x forward, y left, z up; upright = [0, 0, -1]); same convention as stop_and_stand_v1 pitch_roll."""
    g = np.asarray(g, float)
    return math.degrees(math.atan2(g[0], -g[2])), math.degrees(math.atan2(-g[1], -g[2]))


def to_state(smap, servos, prev):
    """Hold estimator (as in Juan's walker and dry_run.py): newest read per joint; speed from the joint's last two
    reads at THEIR timestamps; a joint without a new read keeps its value and speed."""
    q, st = prev['q'].copy(), prev['stamp'].copy()
    for i, s in enumerate(servos):
        if s is not None and s.get('counts') is not None:
            q[i] = smap.counts_to_rad(np.full(8, s['counts']))[i]
            st[i] = s['stamp']
    dt = st - prev['stamp']
    qd = np.where(dt > 1e-4, (q - prev['q']) / np.maximum(dt, 1e-4), prev['qd'])
    return {'q': q, 'qd': qd, 'stamp': st}


class PPORun(Run):
    def __init__(self, args):
        super().__init__(args)
        shared = self.cfg                                   # artifacts/deploy_config.json (servo map, windows, limits)
        self.walker_dir = WALKER_DIR / args.walker
        self.cfg = json.loads((self.walker_dir / 'deploy_config.json').read_text())
        same = [k for k in ('home_rad', 'training_limits_rad', 'controller_limits_rad', 'servos', 'safety', 'reference_params',
                            'ref_amp', 'residual_scale', 'residual_filter', 'command_range_mps', 'command_accel_mps2', 'dt',
                            'history', 'actor_obs_dim') if json.dumps(shared.get(k)) != json.dumps(self.cfg.get(k))]
        if same:
            raise SystemExit(f'walker {args.walker}: deploy_config differs from the shared one in {same} (refused)')
        self.composite = (self.walker_dir / 'controller.json').exists()
        from bluebot_deploy.stop import is_stop_bundle, load_actor
        self.stop_walker = self.composite and is_stop_bundle(self.walker_dir)   # 2026-12-05: Stop_and_Stand() bundle (v15_stop)
        from bluebot_deploy.turn import is_turn_bundle
        self.turn_walker = self.composite and is_turn_bundle(self.walker_dir)   # 2026-12-05: Turn(+-90) + K3 finish bundle (v17_turn)
        from bluebot_deploy.session import is_session_bundle
        self.session_walker = self.composite and is_session_bundle(self.walker_dir)   # 2026-12-06: V19 command-driven session (v19_session)
        if self.composite:                                   # V13 composite bundle: identity = hash over all its files
            self.actor_path = self.walker_dir / 'residual_actor.npz'
            self.actor_sha256 = load_actor(self.walker_dir).bundle_sha256
        else:
            self.actor_path = self.walker_dir / 'actor.npz'
            self.actor_sha256 = file_sha256(self.actor_path)
        # 2026-12-05: per-walker reference override (only the approved V18 L_ref13 bundle, lift_m 13 mm), applied AFTER the
        # shared-config check above; every other walker runs the shared reference (bluebot_deploy/ref_override.py)
        from bluebot_deploy.ref_override import effective_config
        self.cfg, self.reference_record = effective_config(args.walker, self.walker_dir, self.cfg, self.actor_sha256)
        from bluebot_deploy.family_ref import is_family_bundle, load_family, widen_cfg, widen_hardware   # 2026-12-17 V124
        if self.composite or not is_family_bundle(self.walker_dir):
            raise SystemExit(f'{args.walker}: not a V124 family walker (no run_family.json): use ppo_suspended_test.py')
        self.family = load_family(self.walker_dir)               # refuses unless run_family.json names this actor.npz (sha256)
        self.cfg = widen_cfg(self.cfg, self.family)              # this walker's controller: knee upper limit 85 deg (as trained)
        F_ = self.family
        self.family_record = {'run_family_sha256': file_sha256(self.walker_dir / 'run_family.json'), 'source': F_['source'],
                              'pace': getattr(args, 'pace', None) or F_['pace_default'], 'pace_trained': F_['pace_trained'],
                              'accel_mps2': float(getattr(args, 'accel', None) or F_['accel_default_mps2']),
                              'accel_trained_mps2': F_['accel_trained_mps2'], 'v_top_mps': F_['v_top_mps'], 'speeds': F_['v'],
                              'periods_s': F_['T'], 'hold_s': F_['hold_s'], 'fade_in_s': F_['blend_s'], 'lead_s': F_['lead_s'],
                              'cmd_div': F_['cmd_div'], 'phase0': F_['phase0'], 'knee_hi_deg': F_['knee_hi_deg'],
                              'knee_permitted_deg': F_['knee_permitted_deg'],
                              'hardware_this_run': widen_hardware(self.sm, self.win, F_),   # in memory, this run only
                              'motion_stops_off': [s for s in MOTION_STOPS if getattr(args, f'no_{s}_stop', False)]}
        self.log['family_walker'] = self.family_record
        imu = None
        if args.fake:
            from bluebot_deploy.fakes import FakeIMUReader
            imu = FakeIMUReader()
            self.fake_port.write_s = 0.0003           # a real batched write() returns in ~0.3 ms ...
            self.fake_port.model_wire = True          # ... and its bytes then occupy the wire
            self.fake_port.txn = args.fake_txn_ms / 1000
        self.sensors = SingleBusSensors(self.hw, self.sm, self.bus, imu=imu)
        self.sensors.yaw_source = self.cfg.get('yaw_source', 'bno055')
        self.ticks = []
        self.blend_s = 0.0 if args.floor else BLEND_S   # floor: exactly as trained (the reference ramps in over 1 s)

    def authorize(self):
        """--floor and --home-only (2026-12-05 operator decision): the operator's own command line (--enable-motion AND
        BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK) authorizes the run - no checklist questions, no random code; the plan is
        printed and the run proceeds while the automatic checks pass. The suspended PPO test keeps the interactive checklist."""
        if not (self.args.floor or self.args.home_only):
            return super().authorize()
        import os
        from bluebot_deploy.motor import ENV_KEY, command_line_authorized
        if self.args.fake:
            os.environ.setdefault(ENV_KEY, 'I_ACCEPT_THE_RISK')
        self.armed = command_line_authorized(self.args.enable_motion)
        self.log['authorization'] = {'method': 'command line (--enable-motion + env var), no interactive questions',
                                     'enable_motion': bool(self.args.enable_motion), 'env_ok': self.armed,
                                     'mode': 'floor' if self.args.floor else 'home_only',
                                     'wall_time': time.time(), 'iso': time.strftime('%Y-%m-%dT%H:%M:%S')}
        return self.armed

    def imu_now(self):
        imu, _ = self.sensors.read()
        if imu is None:
            raise RuntimeError('no valid IMU sample')
        g = np.asarray(imu['gravity_robot'])
        tilt = math.degrees(math.acos(float(np.clip(-g[2] / np.linalg.norm(g), -1, 1))))
        return tilt, float(np.linalg.norm(imu['gyro_robot']))

    def static_check(self):
        """Feet on the floor, holding the home crouch: weight-bearing and joint tracking."""
        self.stream(list(range(8)), lambda t: self.home, FLOOR['static_hold_s'])
        q, _ = self.q_now()
        err = np.degrees(np.abs(q - self.home))
        tilt, gyro = self.imu_now()
        # 2026-12-14 (operator request): the standing crouch leans FORWARD (pitch +4..+10 deg, roll ~1 deg; more on the rug),
        # so the start check uses the same direction-dependent shape as the walking tilt rule: forward pitch up to
        # static_max_forward_tilt_deg (15), roll / backward lean still static_max_tilt_deg (10), diagonals blended.
        imu, _ = self.sensors.read()
        st = TiltRule(FLOOR['static_max_tilt_deg'], FLOOR.get('static_max_forward_tilt_deg')).evaluate(imu['gravity_robot']) \
            if imu is not None else {'tilt_deg': tilt, 'boundary_deg': FLOOR['static_max_tilt_deg'], 'pitch_deg': float('nan'),
                                     'roll_deg': float('nan')}
        res = {'max_joint_error_deg': float(err.max()), 'worst_joint': self.sm.names[int(err.argmax())], 'tilt_deg': tilt,
               'gyro_rad_s': gyro, 'tilt_boundary_deg': st['boundary_deg'], 'pitch_deg': st['pitch_deg'],
               'roll_deg': st['roll_deg']}
        self.log['static_check'] = res
        print(f"static check: max joint error {res['max_joint_error_deg']:.1f} deg ({res['worst_joint']}), tilt {tilt:.1f} deg "
              f"(pitch {st['pitch_deg']:+.1f}, roll {st['roll_deg']:+.1f}; limit here {st['boundary_deg']:.1f}), "
              f"gyro {gyro:.2f} rad/s")
        bad = []
        if res['max_joint_error_deg'] > FLOOR['static_max_joint_error_deg']:
            bad.append(f"{res['worst_joint']} {res['max_joint_error_deg']:.1f} deg from home under load "
                       f"(> {FLOOR['static_max_joint_error_deg']})")
        if not tilt <= st['boundary_deg']:
            bad.append(f"standing tilt {tilt:.1f} deg (> {st['boundary_deg']:.1f}: pitch {st['pitch_deg']:+.1f}, roll "
                       f"{st['roll_deg']:+.1f}; forward lean up to {FLOOR.get('static_max_forward_tilt_deg', FLOOR['static_max_tilt_deg']):g}, "
                       f"roll / back {FLOOR['static_max_tilt_deg']:g})")
        if gyro > FLOOR['static_max_gyro_rad_s']:
            bad.append(f'not still: gyro {gyro:.2f} rad/s')
        if bad:
            raise RuntimeError('STATIC CHECK FAILED: ' + '; '.join(bad))

    def ppo_loop(self, seconds, command, rehearse):
        cfg, sm, sens = self.cfg, self.sm, self.sensors
        if self.session_walker:                          # V19 session: walk / live STOP / restart / turns from the hold (bluebot_deploy/session.py)
            from bluebot_deploy.session import SessionComposite, SessionController
            hold_first = bool(getattr(self.args, 'dashboard_session', None))   # 2026-12-09 dashboard: standing hold first, no walk
            ctl = SessionController(cfg, SessionComposite(self.walker_dir), hold_first=hold_first, home=self.home)
            self.stop_ctl = ctl
        elif self.turn_walker:                           # Turn(+-90) at --turn-at s, K3 finish, hybrid stop (bluebot_deploy/turn.py)
            from bluebot_deploy.turn import TurnComposite, TurnWalkController
            ctl = TurnWalkController(cfg, TurnComposite(self.walker_dir), TURN_DEG[self.args.turn], self.args.turn_at)
            self.stop_ctl = ctl
        elif self.stop_walker:                           # Stop_and_Stand() at --stop-at s of walking (bluebot_deploy/stop.py)
            from bluebot_deploy.stop import StopComposite, StopWalkController
            ctl = StopWalkController(cfg, StopComposite(self.walker_dir), self.args.stop_at)
            self.stop_ctl = ctl
        elif self.composite:
            from bluebot_deploy.composite import CompositeActor
            ctl = WalkController(cfg, CompositeActor(self.walker_dir))
        else:                                            # 2026-12-17 V124: speed family + fade-in + speed plan (bluebot_deploy/family_ref.py)
            from bluebot_deploy.family_ref import FamilyWalkController
            ctl = FamilyWalkController(cfg, NumpyActor(self.actor_path), self.family, pace=self.family_record['pace'],
                                       accel=self.family_record['accel_mps2'])
            command = 0.0                                # the speed plan sets the command input
        scfg = json.loads(json.dumps(cfg))
        scfg['safety']['servo_max_age_s'] = SERVO_MAX_AGE_S
        off = set(self.family_record['motion_stops_off'])     # 2026-12-17 V124: operator-chosen motion stops OFF (this launcher only)
        if 'tilt' in off:
            scfg['safety']['max_tilt_deg'] = 180.0
        if 'jump' in off:
            scfg['safety']['max_target_step_rad'] = 1e9
        if IMU_SPLIT:                                    # imu_freshness.json: gyro / gravity freshness checked separately
            scfg['safety']['imu_split'] = IMU_SPLIT
            sens.imu_split = IMU_SPLIT
        mode = (f"SPLIT (gyro <= {1000 * IMU_SPLIT['gyro_max_age_s']:.0f} ms, trusted gravity <= "
                f"{1000 * IMU_SPLIT['gravity_max_age_s']:.0f} ms, rotation <= {IMU_SPLIT['max_rotation_since_gravity_deg']:.0f} deg)"
                if IMU_SPLIT else f"ORIGINAL single rule ({1000 * cfg['safety']['imu_max_age_s']:.0f} ms)")
        print(f'IMU freshness: {mode}', flush=True)
        try:
            from imu_bus_check import bus_info
            b = getattr(getattr(sens, 'imu', None), 'bus_info', None)
            self.log['i2c_bus'] = dict(b) if b else bus_info()
            print(f"IMU bus {self.log['i2c_bus'].get('dev')}: {self.log['i2c_bus']['kind']} ({self.log['i2c_bus'].get('driver')}; "
                  f"{self.log['i2c_bus'].get('reason')})", flush=True)
        except Exception as e:   # noqa: BLE001 - diagnostics only
            self.log['i2c_bus'] = {'error': str(e)}
        self.log['imu_freshness'] = {'mode': 'split' if IMU_SPLIT else 'original', 'config': IMU_SPLIT,
                                     'imu_max_age_s': cfg['safety']['imu_max_age_s']}
        safety = SafetyMonitor(scfg, sm)
        extrap = self.args.estimator == 'extrap'
        obs_q = lambda st, now: st['q'] + (st['qd'] * np.minimum(now - st['stamp'], EXTRAP_CAP_S) if extrap else 0.0)
        sens.read_all_status()                  # fresh temperature + voltage of every servo (~16 reads)
        if self.wd is not None:
            self.wd.feed()
        # 2026-12-13 diagnostics: memory / swap / pressure / CPU frequency / temperature / throttling BEFORE the loop (~5 ms;
        # vcgencmd bounded at 0.2 s, well inside the 0.6 s watchdog). OUTSIDE the loop: no file read or process inside it.
        try:
            from bluebot_deploy.sys_snapshot import snapshot
            self.sys_before = snapshot('before loop')
        except Exception as e:   # noqa: BLE001 - diagnostics must never cost the run
            self.sys_before = {'error': f'{type(e).__name__}: {e}'}
        for sid in sens.ids:
            sens.read_position(sid)
        imu, servos = sens.read()
        if imu is None:
            raise RuntimeError('no valid IMU sample')
        state = to_state(sm, servos, {'q': self.home.copy(), 'qd': np.zeros(8), 'stamp': np.zeros(8)})
        state['qd'][:] = 0.0
        # Goal-trained policies saw the speed command ramp at command_accel_mps2 (goal controller), never a step:
        # start at 0 and ramp to `command` the same way (deploy_config; 0 = step command as before)
        accel = 0.0                                      # V124: the controller's speed plan owns the command input
        v_cmd = 0.0
        ctl.start(imu['gravity_robot'], imu['gyro_robot'], state['q'], state['qd'], imu['yaw'], v_cmd, phase0=float(self.family['phase0']))
        trim_deg = float(getattr(self.args, 'heading_trim_deg', 0.0) or 0.0)   # 2026-12-10 heading trim (plain straight walkers only)
        trim_ramp_s = max(0.0, float(getattr(self.args, 'heading_trim_ramp_s', HEADING_TRIM_RAMP_S)))
        first_yaw = float(ctl.heading_target)

        def trim_now(k_tick):                    # trim in effect at walking tick k: linear from 0 to trim_deg over trim_ramp_s (0 = all at once)
            return trim_deg if trim_ramp_s <= 0 else trim_deg * min(1.0, k_tick * float(cfg['dt']) / trim_ramp_s)
        if trim_deg:
            ctl.heading_target = first_yaw + math.radians(trim_now(0))   # aim: the policy steers its nose to first yaw + trim
            ctl.obs = ctl.observation()                              # the first action already sees this heading error
            self.log['heading_trim'] = {'trim_deg': trim_deg, 'ramp_s': trim_ramp_s, 'first_yaw_deg': math.degrees(first_yaw),
                                        'final_heading_target_deg': math.degrees(first_yaw + math.radians(trim_deg)),
                                        'note': 'heading_err_deg in ticks and the 20 deg heading watchdog are measured from the CURRENT trimmed target '
                                                '(first yaw + trim_now_deg, ramped); nose direction from the start = heading_err_deg + trim_now_deg'}
        self.log['reference'] = dict(self.reference_record, controller_lift_m=float(ctl.params.lift_m))   # value actually in use
        dt, n = float(cfg['dt']), int(round(seconds / cfg['dt']))
        lag_since, overruns, faults_seen = np.full(8, np.nan), 0, []
        prev_q_cmd = None
        cmd_dist = 0.0                           # commanded distance: integral of the commanded speed (m), NOT measured
        sens.start_bus()                         # from here on only the bus thread touches the serial port
        self.imu_window = [time.monotonic(), None]   # the IMU attempts of this window are logged AFTER torque off
        live = None
        script = []
        if self.session_walker:                          # always live: keys s / w / l / r and the agent FIFO, one handler; --script = timer source
            from bluebot_deploy.commands import CommandHandler, FifoListener, KeyboardListener, FIFO
            self.cmd_handler = CommandHandler(ctl)
            live = (KeyboardListener(self.cmd_handler), FifoListener(self.cmd_handler))
            for L in live:
                L.__enter__()
            script = parse_script(self.args)
            from bluebot_deploy.agent_bridge import AgentBridge   # agent state bridge (inert unless BLUEBOT_AGENT_STATUS is set)
            self.agent_bridge = AgentBridge.from_env(walker=self.args.walker, bundle_sha256=self.actor_sha256, session_limit_s=seconds,
                                                     mode='floor' if self.args.floor else 'rehearsal', fake=bool(self.args.fake),
                                                     motion_enabled=not rehearse, joint_names=list(sm.names))
            link = getattr(self, 'op_link', None)
            if link is not None:                         # dashboard End Session / link loss -> end at the next standing hold
                def _end(src, h=self.cmd_handler, c=ctl):
                    with h._lock:
                        c.request_end(src)
                    print(f'END SESSION requested ({src}) at session t = {c.session_t:.2f} s', flush=True)
                link.on_end(_end)
            print(f"LIVE COMMANDS armed (keys without Enter): s = Stop_and_Stand (while walking, from 3.0 s of walking), w = Walk_Forward, "
                  f"l = Turn_Left(90), r = Turn_Right(90) (w / l / r only from the standing hold). Agent: python3 bluebot_command.py <command> "
                  f"(FIFO {FIFO}; keyboard {'on' if live[0].active else 'OFF: stdin is not a terminal'})"
                  + (f"; scripted: {', '.join(f'{t:g} s {c}' for t, c in script)}" if script else ''), flush=True)
        elif getattr(self.args, 'live_stop', False) and self.stop_walker:
            from bluebot_deploy.commands import CommandHandler, FifoListener, KeyboardListener, FIFO
            self.cmd_handler = CommandHandler(ctl)
            live = (KeyboardListener(self.cmd_handler), FifoListener(self.cmd_handler))
            for L in live:
                L.__enter__()
            print(f"LIVE STOP armed: press 's' (no Enter), or from another terminal: python3 bluebot_command.py Stop_and_Stand  (FIFO {FIFO}; "
                  f"keyboard {'on' if live[0].active else 'OFF: stdin is not a terminal'})", flush=True)
        shown = None
        fired = []
        dead = (self.args.fake_dead_servo, self.args.fake_dead_at) if self.fake_port is not None and self.args.fake_dead_servo else None
        completed = False
        from bluebot_deploy.tick_timing import TickTiming, gc_hold
        timing = TickTiming(dt)                  # 2026-12-08: per-tick lateness / thread CPU / GC, reported after the loop
        gc_hold()                                # 2026-12-08: no automatic GC pass inside the timed loop (released after TORQUE OFF)
        try:
            t_start = next_t = time.perf_counter()
            for k in range(n):
                if self.wd is not None and self.wd.tripped:
                    raise RuntimeError(self.wd.reason)
                tick0 = time.perf_counter()
                timing.begin(k, tick0, next_t)
                next_t += dt
                if dead is not None and k * dt >= dead[1] - 1e-9 and dead[0] not in self.fake_port.dead:
                    self.fake_port.dead.add(dead[0])             # --fake-dead-servo (tests only): this simulated servo stops replying
                    self.log['fake_dead_servo'] = {'id': dead[0], 'k': k, 't': round(k * dt, 4), 'monotonic': round(time.monotonic(), 4)}
                if k > 0:                        # newest timestamped samples -> next observation
                    imu_new, servos = sens.read()
                    if imu_new is not None:
                        imu = imu_new
                    state = to_state(sm, servos, state)
                    if accel > 0:
                        v_cmd = min(command, v_cmd + accel * dt)
                        ctl.set_command(v_cmd)
                    if trim_deg:                         # 2026-12-10: ramped heading trim, set before this tick's observation and watchdog check
                        ctl.heading_target = first_yaw + math.radians(trim_now(k))
                    ctl.advance(imu['gravity_robot'], imu['gyro_robot'], obs_q(state, time.monotonic()), state['qd'], imu['yaw'])
                t_obs = time.perf_counter()
                now = time.monotonic()
                hold_first = bool(getattr(ctl, 'hold_first', False))
                if hold_first and 'first_walking_tick' not in self.log and ctl.seg_kind == 'walk':
                    wf = next((c for c in ctl.commands if c['command'] == 'Walk_Forward' and c['accepted']), None)
                    self.log['first_walking_tick'] = {'k': k, 'monotonic': round(now, 4), 'wall_time': time.time(),
                                                      'iso': time.strftime('%Y-%m-%dT%H:%M:%S'),
                                                      'since_enter_s': (round(now - self.log['enter_pressed']['monotonic'], 4)
                                                                        if 'enter_pressed' in self.log else None),
                                                      'session_t': round(ctl.session_t, 4), 'command': wf,
                                                      'note': 'dashboard session: the first walking targets, from the Walk_Forward above '
                                                              '(the standing hold before it sent the home targets only)'}
                if k == 0 and hold_first:
                    self.log['hold_start_tick'] = {'k': 0, 'monotonic': round(now, 4), 'wall_time': time.time(),
                                                   'since_enter_s': (round(now - self.log['enter_pressed']['monotonic'], 4)
                                                                     if 'enter_pressed' in self.log else None),
                                                   'note': 'dashboard session: loop starts in the standing hold (home targets, command 0)'}
                if k == 0 and not hold_first:
                    self.log['first_walking_tick'] = {'k': 0, 'monotonic': round(now, 4), 'wall_time': time.time(),
                                                      'iso': time.strftime('%Y-%m-%dT%H:%M:%S'),
                                                      'since_enter_s': (round(now - self.log['enter_pressed']['monotonic'], 4)
                                                                        if 'enter_pressed' in self.log else None),
                                                      'note': 'tick t = 0: the first walking targets are computed and sent'}
                if script and k > 0:                             # timer commands: fire at their time, or as soon as accepted after it
                    st_ = ctl.session_t
                    while script and st_ >= script[0][0] - 1e-9:
                        tt, cc = script[0]
                        ok_ = self.cmd_handler.dispatch(cc, source='timer') if self.session_walker else False
                        if ok_ or cc == 'Stop_and_Stand' and ctl.phase_name != 'walk':
                            fired.append((tt, cc, round(st_, 3), bool(ok_)))
                            script.pop(0)
                        else:
                            break
                target, info = ctl.act()
                t_act = time.perf_counter()
                if live is not None and self.session_walker:     # live display: segment / phase changes (printed on change only)
                    ph = (len(ctl.segments), ctl.phase_name)
                    if ph != shown:
                        sg = ctl.segments[-1]
                        extra = ''
                        if ph[1] == 'turn' and hasattr(ctl.seg, 'turn_log') and ctl.seg.turn_log.get('h_final_deg') is not None:
                            extra = f" (planned final heading {ctl.seg.turn_log['h_final_deg']:.1f} deg, profile {ctl.seg.turn_log['profile_T_s']} s)"
                        if ph[1] == 'braking':
                            extra = f" (request from {ctl.stop_log.get('source') or 'turn finish'})"
                        print(f"  [{sg['kind']}] {ph[1]} at session t = {ctl.session_t:.2f} s, yaw {math.degrees(ctl.yaw):.1f} deg{extra}", flush=True)
                        shown = ph
                elif live is not None:                           # live display: STOP received -> braking -> standing (printed on change only)
                    ph = ctl.phase_name
                    if ph != shown:
                        if ph != 'walk':
                            print(f"  {'braking' if ph == 'stopping' else ph} at t = {ctl.t:.2f} s (request from {ctl.stop_log.get('source')})", flush=True)
                        shown = ph
                blend = min(k * dt / self.blend_s, 1.0) if self.blend_s > 0 else 1.0
                counts, q_safe, events = sm.safe_targets(self.home + (target - self.home) * blend)
                win = np.array([np.clip(c, *self.win.by_id[int(sid)]) for c, sid in zip(counts, sm.ids)], int)
                if np.any(win != counts):
                    events.append('motion_window')
                q_cmd = sm.counts_to_rad(win)
                faults, warns = safety.tick(now, imu, servos, info['raw_action'], q_cmd, win, events)
                for i, sv in enumerate(servos):                     # dashboard temperature limits (stricter)
                    sid = int(sm.ids[i])
                    if sv is not None and sv.get('temp_c') is not None and sv['temp_c'] >= self.temp_lim[sid][1]:
                        faults.append(f'servo {sid} {sv["temp_c"]:.0f} C >= {self.temp_lim[sid][1]:.0f} C')
                tilt_e = None
                if self.args.floor:                                  # floor stop rules (IMU: tilt, fall/impact, slip/spin)
                    gyro = float(np.linalg.norm(imu['gyro_robot']))
                    yaw_err, heading_ref, heading_fault = heading_check(ctl, FLOOR['max_heading_error_deg'], FLOOR.get('max_heading_error_walk_deg'))   # reference: see heading_watchdog.py
                    tilt_e, tilt_fault = TILT.check(imu['gravity_robot'])   # shared direction-dependent tilt rule (tilt_rule.py)
                    if tilt_fault and 'tilt' not in off:
                        faults.append(tilt_fault)
                    if gyro > FLOOR['max_gyro_rad_s'] and 'gyro' not in off:
                        faults.append(f'floor: body rotation {gyro:.2f} rad/s > {FLOOR["max_gyro_rad_s"]} (fall / impact)')
                    if heading_fault and 'heading' not in off:
                        faults.append(heading_fault)
                if prev_q_cmd is not None and not rehearse and 'stall' not in off:   # dashboard stall rule on the newest reads
                    err = np.degrees(np.abs(state['q'] - prev_q_cmd))
                    for i in range(8):
                        if err[i] > STALL_LAG_DEG:
                            lag_since[i] = now if np.isnan(lag_since[i]) else lag_since[i]
                            if now - lag_since[i] >= STALL_TIME_S:
                                faults.append(f'servo {int(sm.ids[i])} ({sm.names[i]}) {err[i]:.1f} deg behind for {STALL_TIME_S} s')
                        else:
                            lag_since[i] = np.nan
                if faults and TETHERED:                     # tethered test mode: only the kept faults stop the run
                    ign = [f for f in faults if not tethered_keeps(f)]
                    faults = [f for f in faults if tethered_keeps(f)]
                    if ign:
                        tl = self.log.setdefault('tethered_ignored', {'count': 0, 'first': {}, 'note': 'BLUEBOT_TETHERED_NO_STOPS: '
                                                 'these faults did NOT stop the run (robot held by a cord)'})
                        tl['count'] += 1
                        for f in ign:
                            kind = re.sub(r'[-+]?\d+(?:\.\d+)?', '#', f)[:60]
                            if kind not in tl['first']:
                                tl['first'][kind] = {'t': round(tick0 - t_start, 3), 'fault': f}
                                print(f'  TETHERED (no stop): {f}', flush=True)
                if faults:
                    faults_seen.append({'k': k, 'faults': faults})
                    if 'fault_tick' not in self.log:       # the faulting tick is not in 'ticks' (the stop raises first)
                        self.log['fault_tick'] = {'k': k, 't': round(tick0 - t_start, 4), 'now': round(now, 4),
                                                  'imu_stamp': round(imu['stamp'], 4),
                                                  'imu_age_ms': round(1000 * (now - imu['stamp']), 1), 'faults': faults,
                                                  'phase': round(float(info['phase']), 4),
                                                  'grav': np.round(imu['gravity_robot'], 4).tolist(),
                                                  'gyro': np.round(imu['gyro_robot'], 4).tolist(),
                                                  **({'tilt_deg': round(tilt_e['tilt_deg'], 3),
                                                      'tilt_boundary_deg': round(tilt_e['boundary_deg'], 3)} if tilt_e else {})}
                    if not rehearse:
                        self.log['fault_tick']['decision_monotonic'] = round(time.monotonic(), 4)   # the stop is decided here
                        raise RuntimeError('SAFETY STOP: ' + '; '.join(faults[:3]))
                t_safe = time.perf_counter()
                sens.submit({int(sid): int(c) for sid, c in zip(sm.ids, win)}, MOVE_MS, rehearse=rehearse)
                if self.wd is not None:
                    self.wd.feed()
                ages = [None if sv is None or sv.get('stamp') is None else round(1000 * (now - sv['stamp']), 1) for sv in servos]
                self.ticks.append({'t': round(tick0 - t_start, 4), 'q_cmd': np.round(q_cmd, 4).tolist(),
                                   'q_meas': np.round(state['q'], 4).tolist(), 'meas_stamp': np.round(state['stamp'], 4).tolist(),
                                   'cmd_stamp': round(now, 4), 'age_ms': ages, 'events': events, 'cmd_mps': round(float(ctl.cmd), 5),
                                   'temp_c': [None if sv is None else sv.get('temp_c') for sv in servos],
                                   'vin_v': [None if sv is None else sv.get('vin_v') for sv in servos],
                                   'grav': np.round(imu['gravity_robot'], 4).tolist(), 'gyro': np.round(imu['gyro_robot'], 3).tolist(),
                                   'imu_stamp': round(imu['stamp'], 4), 'phase': round(float(info['phase']), 4),
                                   'yaw': round(float(imu['yaw']), 5), 'yaw_mag': round(float(imu.get('yaw_mag', imu['yaw'])), 5),
                                   'heading_err_deg': round(math.degrees((ctl.yaw - ctl.heading_target + math.pi) % (2 * math.pi) - math.pi), 2),
                                   'trim_now_deg': round(trim_now(k), 3),
                                   'q_ref': np.round(info['q_ref'], 4).tolist(),
                                   **({'v_plan_mps': round(float(info['v_plan']), 4), 'v_est_mps': round(float(info['v_est']), 4),
                                       'period_s': round(float(info['period']), 4)} if 'v_plan' in info else {}),   # 2026-12-17 V124
                                   'cpu_ms': {'obs': round(1000 * (t_obs - tick0), 2), 'infer': round(1000 * (t_act - t_obs), 2),
                                              'safety': round(1000 * (t_safe - t_act), 2),
                                              'log': round(1000 * (time.perf_counter() - t_safe), 2)},
                                   'faults': faults, 'warns': warns,
                                   'cmd_dist_m': round(cmd_dist + float(ctl.cmd) * dt, 6),
                                   'pitch_deg': round(pitch_roll_deg(imu['gravity_robot'])[0], 3),
                                   'roll_deg': round(pitch_roll_deg(imu['gravity_robot'])[1], 3),
                                   **({'tilt_deg': round(tilt_e['tilt_deg'], 3), 'tilt_boundary_deg': round(tilt_e['boundary_deg'], 3)}
                                      if tilt_e else {}),
                                   **({'stop': info['stop']} if 'stop' in info else {})})
                cmd_dist += float(ctl.cmd) * dt
                if getattr(self, 'agent_bridge', None) is not None:   # agent state bridge: status, walk bound, heartbeat lease
                    self.agent_bridge.tick(k, ctl, self.cmd_handler, imu, state['q'], q_cmd, faults, cmd_dist)
                if getattr(ctl, 'end_now', False):                 # dashboard End Session from a standing hold: normal end
                    self.log['session_end_request'] = dict(ctl.end_request, k=k, monotonic=round(time.monotonic(), 4))
                    break
                prev_q_cmd = q_cmd
                t_end = time.perf_counter()
                timing.end(t_end, next_t)
                spare = next_t - time.perf_counter()     # the deadline check itself is unchanged
                if spare > 0:
                    time.sleep(spare)
                    timing.wake(time.perf_counter() - next_t)
                else:
                    overruns += 1
                    if spare < -0.1:
                        next_t = time.perf_counter()
            completed = True
            self.log['ppo_end_monotonic'] = round(time.monotonic(), 4)   # normal completion: the loop's last tick is done
        finally:
            if getattr(self, 'agent_bridge', None) is not None:      # agent state bridge: end reason (e.g. SAFETY STOP)
                self.agent_bridge.ended(sys.exc_info()[1], ctl)
            if live is not None:
                for L in live:
                    L.__exit__(None, None, None)
                self.log['commands'] = list(self.cmd_handler.events)
                if fired:
                    self.log['script_fired'] = fired
            sens.stop_bus()
            self.imu_window[1] = time.monotonic()
            self.log['imu_window_monotonic'] = [round(self.imu_window[0], 4), round(self.imu_window[1], 4)]   # imu_attempts ref = [0]
            timing.close()
            self.log['tick_timing'] = timing.record(self.ticks)
            # 2026-12-08: the counters are kept on EVERY exit. 'ppo' below is still written only for a run that finished its
            # ticks ('ppo' in log = completed, used by the outcome texts); a safety-aborted run used to lose its counts
            # and print 'overruns None'. complete=False: counted only up to the abort (summarize() fails the gate on it).
            self.log['ppo_counters'] = {'ticks': len(self.ticks), 'overruns': overruns, 'fault_ticks': len(faults_seen),
                                        'stale_fault_ticks': sum(any('stale' in f for f in x['faults']) for x in faults_seen),
                                        'complete': completed}
        stale = sum(any('stale' in f for f in x['faults']) for x in faults_seen)
        self.log['ppo'] = {'ticks': len(self.ticks), 'overruns': overruns, 'faults': faults_seen[:50],
                           'fault_ticks': len(faults_seen), 'stale_fault_ticks': stale,
                           'seconds': time.perf_counter() - t_start}
        if self.stop_walker or self.turn_walker:
            self.log['stop'] = stop_record(self)
        if self.turn_walker:
            self.log['turn'] = dict(self.stop_ctl.turn_log)
        if self.session_walker:
            self.log['session'] = self.stop_ctl.record()
        return prev_q_cmd


def parse_script(args):
    """--script 'T:Command,...' (session walkers): timer-source commands at session time T (s), each fired at T or as soon as the controller
    accepts it after T (w / l / r wait for the standing hold). --stop-at S adds 'S:Stop_and_Stand'."""
    from bluebot_deploy.session import COMMANDS
    out = []
    for part in [x for x in (getattr(args, 'script', None) or '').split(',') if x.strip()]:
        t, c = part.split(':', 1)
        c = c.strip().split('(')[0]
        if c not in COMMANDS:
            raise SystemExit(f'--script: unknown command {c!r} (known: {", ".join(COMMANDS)})')
        out.append((float(t), c))
    if getattr(args, 'stop_at', None) is not None:
        out.append((float(args.stop_at), 'Stop_and_Stand'))
    return sorted(out)


STOP_SOURCE_TEXT = {'timer': 'timer (scripted --script / --stop-at)', 'keyboard': 'keyboard (operator)'}


def session_outcome(rec, ticks, completed, stop_reason=None):
    """per segment, Pi-measured: kind, how it started / ended, the stop request source and time, standing time; for turns the commanded final
    heading, the measured heading error at the end and over the standing hold (the +-5 deg turn score), brake timeout.
    2026-12-08: 'ended_by' tells a stop request (scripted timer / keyboard / agent), a turn finishing, the end of the run and a safety
    abort apart. The segment a safety stop interrupted used to read 'no stop'."""
    segs = []
    seg_list = rec.get('segments', [])
    for i, S in enumerate(seg_list):
        L = S.get('stop_log') or {}
        d = {'segment': i, 'kind': S['kind'], 'started_by': S.get('why'), 'start_session_t': S.get('start_session_t'), 'end_session_t': S.get('end_session_t'),
             'heading_target_deg': S.get('heading_target_deg'), 'stop_source': L.get('source') or ('turn finish' if S['kind'].startswith('turn') and L.get('request_t') is not None else None),
             'stop_request_t': L.get('request_t'), 'receipt_to_braking_s': L.get('receipt_to_braking_s'), 'standing_after_request_s': L.get('settle_s')}
        TL = S.get('turn_log')
        if TL:
            d.update({'h_final_deg': TL.get('h_final_deg'), 'profile_T_s': TL.get('profile_T_s'), 'brake_t': TL.get('brake_t'), 'brake_timeout': TL.get('brake_timeout'),
                      'err_at_brake_deg': TL.get('err_at_brake_deg')})
            hold = [t for t in ticks if (t.get('stop') or {}).get('segment') == i and (t.get('stop') or {}).get('state') == 'standing']
            if hold and TL.get('h_final_deg') is not None:
                errs = [abs((t['yaw'] * 180 / math.pi - TL['h_final_deg'] + 180) % 360 - 180) for t in hold]
                d.update({'hold_s': round(len(hold) * 0.02, 2), 'hold_heading_err_max_deg': round(max(errs), 2), 'turn_within_5deg_whole_hold': max(errs) <= 5.0})
        last = i == len(seg_list) - 1
        aborted = last and not completed
        src = str(d['stop_source'] or '')
        if aborted:
            d['ended_by'] = 'safety abort' if str(stop_reason or '').startswith('SAFETY STOP') else 'aborted'
            d['abort_reason'] = stop_reason
        elif d['stop_request_t'] is not None:
            d['ended_by'] = 'turn finish' if src == 'turn finish' else ('scripted stop' if src == 'timer' else 'stop request')
        else:
            d['ended_by'] = 'end of run' if last else 'next command'
        segs.append(d)

    def seg_text(d):
        if d['stop_request_t'] is not None:
            s = (f"stop by {STOP_SOURCE_TEXT.get(d['stop_source'], d['stop_source'])} at {d['stop_request_t']} s, "
                 f"standing +{d['standing_after_request_s']} s")
        else:
            s = {'end of run': 'no stop request (ran to the end of the run)', 'next command': 'no stop request (next command)'}.get(d['ended_by'], '')
        if d['ended_by'] in ('safety abort', 'aborted'):
            s = (s + ', then ' if s else '') + (f"ENDED BY {'SAFETY ABORT' if d['ended_by'] == 'safety abort' else 'ABORT'} at {d['end_session_t']} s: "
                                                 f"{d.get('abort_reason') or 'no reason recorded (e.g. Ctrl+C)'}")
        return s
    txt = '; '.join(f"#{d['segment']} {d['kind']} ({d['started_by']}): " + seg_text(d)
                    + (f", final heading err max over hold {d.get('hold_heading_err_max_deg')} deg" if 'hold_heading_err_max_deg' in d else '') for d in segs)
    return {'segments': segs, 'ran_to_end_without_safety_stop': completed, 'text': txt}


def stop_plan_text(r, args):
    from bluebot_deploy.stop import StopComposite
    sp = StopComposite(r.walker_dir).spec
    S, HO = sp['stop'], sp.get('handoff')
    ho = (f"; handoff {HO['delay_s']:g} s after the request: the learner's share fades over {HO['handoff_s']:g} s to {HO['k_post']:g} "
          f"(v1 stand controller does the rest)" if HO else '; no handoff (V15: the learner keeps full authority)')
    when = (f"walk until t = {args.stop_at:g} s, then STOP is commanded automatically" if args.stop_at is not None else
            "LIVE STOP: walk until YOU press 's' (no Enter) or an agent runs `python3 bluebot_command.py Stop_and_Stand`")
    if args.stop_at is not None and getattr(args, 'live_stop', False):
        when += " (or earlier: 's' key / agent Stop_and_Stand(); the first request wins)"
    return (f"STOP_AND_STAND: {when}: command brakes to 0 at "
            f"{S['brake_decel']:g} m/s^2, stepping reference fades out over {S['fade_s']:g} s, action cross-fades over {S['blend_s']:g} s to the "
            f"stand controller{ho}. 'Standing' = 0.5 s mean IMU rate < {S['settle_gyro']:g} rad/s and every joint < {S['settle_qd']:g} rad/s "
            f"for {S['settle_hold_s']:g} s; then hold until t = {args.seconds:g} s, home, TORQUE OFF. Every safety stop is unchanged.")


def turn_outcome(L, ticks, stop_outcome, stop_reason, completed):
    """Turn SUCCESS score (separate from the 20 deg protective watchdog): the turn was commanded and braked, standing was reached, the
    IMU heading stayed within +-5 deg of the commanded final heading for the WHOLE hold (standing -> end), and the quiet-hold checks
    of the stop pass (standing within 4 s, 0.5 s mean rotation <= 0.1 rad/s, tilt change <= 3 deg, no safety stop)."""
    fe = [t['stop'].get('err_final_deg') for t in ticks if (t.get('stop') or {}).get('state') == 'standing' and t['stop'].get('err_final_deg') is not None]
    tr = [t['stop'].get('track_err_deg') for t in ticks if (t.get('stop') or {}).get('track_err_deg') is not None]
    so = stop_outcome or {}
    checks = {'turn commanded': L.get('command_t') is not None,
              'braked after the turn (finish reached or timed out)': L.get('brake_t') is not None,
              'finish reached (not the timeout)': L.get('brake_t') is not None and not L.get('brake_timeout'),
              'standing reached and held to the end without a safety stop': bool(completed) and bool(fe),
              'heading within +-5 deg of the commanded final heading for the whole hold': bool(fe) and max(abs(x) for x in fe) <= 5.0,
              'quiet hold (Pi-measured stop checks)': bool(so.get('pi_part_pass'))}
    out = {'checks': checks, 'success': all(checks.values()), 'stop_reason': stop_reason,
           'hold_heading_err_deg': [round(min(fe), 2), round(max(fe), 2)] if fe else None,
           'max_abs_tracking_err_deg': round(max(abs(x) for x in tr), 2) if tr else None}
    out['text'] = (f"commanded {L.get('turn_deg', 0):+g} deg at t = {L.get('command_t')} s (yaw {L.get('h_cmd_deg')} -> final {L.get('h_final_deg')} deg); "
                   f"profile done {L.get('profile_done_t')} s; brake {L.get('brake_t')} s{' (finish TIMEOUT)' if L.get('brake_timeout') else ''}; "
                   f"max |tracking error| vs plan {out['max_abs_tracking_err_deg']} deg (limit 20); hold heading error "
                   f"{out['hold_heading_err_deg'] if fe else 'n/a'} deg (limit +-5); stop reason: {stop_reason}; TURN "
                   f"{'SUCCESS' if out['success'] else 'NOT SUCCESSFUL: ' + ', '.join(k for k, v in checks.items() if not v)}. "
                   f"From the video: no foot lift-off, soles slide <= 5 mm, torso drift <= 30 mm.")
    return out


def turn_plan_text(r, args):
    from bluebot_deploy.turn import TurnComposite
    sp = TurnComposite(r.walker_dir).spec
    T, F, HO = sp['turn'], sp['finish'], sp['handoff']
    return (f"TURN {args.turn.upper()} 90 deg: walk until t = {args.turn_at:g} s, then the turn is commanded automatically: the heading target "
            f"rotates {'LEFT (CCW, +)' if args.turn == 'left' else 'RIGHT (CW, -)'} by 90 deg from the yaw at the command on a minimum-jerk profile "
            f"({90 / T['turn_rate_dps']:.0f} s at {T['turn_rate_dps']:g} deg/s, <= {T['lead_deg']:g} deg ahead of the measured heading) while walking at "
            f"{args.command} m/s; then closed-loop heading correction (PI, <= {F['clamp_deg']:g} deg) until the 0.5 s mean error is within "
            f"{F['tol_deg']:g} deg and the yaw rate <= {F['rate_dps']:g} deg/s (timeout {90 / T['min_rate_dps'] + T['extra_s']:g} s after the command); "
            f"then STOP (brake, reference fade, stand controller, handoff after {HO['delay_s']:g} s) and hold until t = {args.seconds:g} s. "
            f"HEADING WATCHDOG (> 20 deg -> TORQUE OFF): starting yaw until the command, then the PLANNED turn (anchored at the command, advanced by "
            f"the clock, independent of the measured yaw), then the commanded final heading. Turn success = +-5 deg for the whole hold + quiet hold "
            f"(scored separately). Every other safety stop unchanged.")


def stop_record(r):
    """Stop_and_Stand() record (also written when a safety stop ends the run early: called from main's finally)."""
    from bluebot_deploy.stop import stop_outcome
    ctl = getattr(r, 'stop_ctl', None)
    if ctl is None:
        return {'note': 'stop controller never started'}
    return {'log': dict(ctl.stop_log), 'outcome': stop_outcome(r.ticks, ctl.stop_log, ctl.dt, completed='ppo' in r.log)}


def log_imu_attempts(r):
    """Every IMU read attempt from 1 s before the PPO loop to its end (t = 0 at PPO start), with its outcome
    ('ok', 'read_error:<Exception>', or the filter's reject reason) - the 2026-11-21 stale-IMU stop could not be
    explained because only a session-wide error COUNT was logged. Called after torque off."""
    w = getattr(r, 'imu_window', None)
    if w is None or not hasattr(r.sensors, 'imu_attempts'):
        return
    w1 = w[1] if w[1] is not None else time.monotonic()
    att = r.sensors.imu_attempts(w[0] - 1.0, w1, ref=w[0])
    r.log['imu_attempts'] = att
    inside = [a for a in att if a['t_start_ms'] >= 0]
    outc = {}
    for a in inside:
        outc[a['outcome']] = outc.get(a['outcome'], 0) + 1
    r.log['imu_attempt_summary'] = {'ppo_seconds': round(w1 - w[0], 3), 'attempts': len(inside), 'outcomes': outc,
                                    'read_ms_p50': float(np.median([a['read_ms'] for a in inside])) if inside else None,
                                    'read_ms_max': max((a['read_ms'] for a in inside), default=None)}


def latency_estimate(ticks, sm):
    """Per joint: the delay (ms) that best aligns the commanded series with the measured one (RMS), 0..200 ms."""
    if len(ticks) < 50:
        return None
    tc = np.array([t['cmd_stamp'] for t in ticks])
    qc = np.array([t['q_cmd'] for t in ticks])
    out = {}
    for i, name in enumerate(sm.names):
        tm = np.array([t['meas_stamp'][i] for t in ticks])
        qm = np.array([t['q_meas'][i] for t in ticks])
        tm, idx = np.unique(tm, return_index=True)
        qm = qm[idx]
        if np.ptp(qc[:, i]) < math.radians(2):
            continue
        best = min(range(0, 201, 5), key=lambda L: float(np.mean((np.interp(tm - L / 1000, tc, qc[:, i]) - qm) ** 2)))
        rms = math.degrees(math.sqrt(np.mean((np.interp(tm - best / 1000, tc, qc[:, i]) - qm) ** 2)))
        out[f'{name}(ID{int(sm.ids[i])})'] = {'delay_ms': best, 'rms_err_deg_at_delay': round(rms, 2)}
    return out


GATE = {'reads_per_tick_min': 2.5, 'stale_fault_ticks': 0, 'overruns': 0, 'max_age_ms': 1000 * SERVO_MAX_AGE_S}


def gate_counters(log):
    """2026-12-08: the gate's tick counters with their provenance, and how the PPO loop ended.
    counters[name] = {'value': int | None, 'status': ...}:
      'measured over the whole run'          - the loop finished its ticks ('ppo' in the log)
      'measured until the run ended early'   - the loop was aborted; counted up to the abort ('ppo_counters', complete False)
      'unavailable (not recorded)'           - no counter at all (value None; the gate check is False: fail closed)
    run_end: 'completed' | 'safety abort: <reason>' | 'aborted: <reason>'. Only 'completed' can pass the gate."""
    ppo, part = log.get('ppo'), log.get('ppo_counters')
    src, status = ((ppo, 'measured over the whole run') if ppo is not None else
                   (part, f"measured until the run ended early (tick {part.get('ticks')})") if part is not None else
                   (None, 'unavailable (not recorded)'))
    counters = {}
    for key in ('overruns', 'stale_fault_ticks'):
        v = None if src is None else src.get(key)
        counters[key] = {'value': None if v is None else int(v), 'status': status if v is not None else 'unavailable (not recorded)'}
    if ppo is not None and (part is None or part.get('complete', True)):
        run_end = 'completed'
    else:
        why = next((e.get('reason') for e in log.get('events', []) if e.get('event') == 'STOPPED'), None)
        if why and str(why).startswith('SAFETY STOP'):
            run_end = f'safety abort: {why}'
        else:
            run_end = f"aborted: {why or 'no reason recorded (e.g. Ctrl+C)'}"
    return counters, run_end


def counter_text(c):
    """'0', '3', '0 (counted until the run ended early (tick 129))', 'unavailable (not recorded)'"""
    if c['value'] is None:
        return c['status']
    return str(c['value']) if c['status'] == 'measured over the whole run' else f"{c['value']} ({c['status'].replace('measured ', 'counted ')})"


def summarize(r, rehearse):
    T = r.ticks
    if not T:
        return {}
    ages = np.array([a for t in T for a in t['age_ms'] if a is not None])
    per = np.diff([t['t'] for t in T])
    p = lambda v, q: float(np.percentile(v, q)) if len(v) else float('nan')
    cpu = {k: {'p50': p([t['cpu_ms'][k] for t in T], 50), 'p99': p([t['cpu_ms'][k] for t in T], 99)}
           for k in T[0]['cpu_ms']}
    bus = r.sensors.stats(ticks=len(T))
    max_age = max(float(ages.max()) if len(ages) else float('inf'), bus['same_joint_read_gap_ms']['max'])
    counters, run_end = gate_counters(r.log)
    checks = {f"reads/tick >= {GATE['reads_per_tick_min']}": (bus['reads_per_tick'] or 0) >= GATE['reads_per_tick_min'],
              'no stale-feedback fault ticks': counters['stale_fault_ticks']['value'] == 0,    # unavailable (None) -> False
              'no overruns': counters['overruns']['value'] == 0,                              # unavailable (None) -> False
              f"max feedback age / same-joint gap <= {GATE['max_age_ms']:.0f} ms": max_age <= GATE['max_age_ms'],
              'no bus errors': bus['bus_error'] is None,
              'run completed (counters cover the whole run)': run_end == 'completed'}
    out = {'achieved_hz': float(1 / per.mean()) if len(per) else None, 'period_ms_p99': p(per * 1000, 99),
           'cpu_ms_per_tick': cpu,
           'feedback_age_at_tick_ms': {'p50': p(ages, 50), 'p95': p(ages, 95), 'max': float(ages.max()) if len(ages) else None},
           'bus': bus, 'gate': {'checks': checks, 'pass': all(checks.values()), 'max_age_or_gap_ms': max_age,
                                'counters': counters, 'run_end': run_end}}
    if rehearse:
        out['servo_delay_estimate'] = 'not measurable in rehearsal (no motor commands are sent)'
    else:
        err = np.degrees(np.abs(np.array([t['q_meas'] for t in T]) - np.array([t['q_cmd'] for t in T])))
        out['cmd_minus_meas_deg (includes servo delay)'] = {'p50': p(err, 50), 'p95': p(err, 95)}
        out['servo_delay_estimate'] = latency_estimate(T, r.sm)
    return out


# 2026-12-13 IMU-gap fix: the gate facts of every log, parsed ONCE per process. json.loads runs in C and holds the GIL for
# the whole parse: one 52 s rehearsal log (7 MB) took ~300 ms on the Pi, during which the IMU thread could not run. The
# floor_prerequisites() re-check after Enter 1 (inside the IMU-continuity window) re-parsed every rehearsal log of the walker
# and tripped the 250 ms continuity limit (floor runs 20261213_140331 / 140349 / 140434: 288 / 280 / 284 ms). The launch
# check (before the IMU thread starts) fills this cache; the re-check then reads only file metadata. Keyed by path, mtime and
# size, so a new or rewritten log is parsed again. Only the few gate fields are kept (not the 7 MB of parsed objects).
_LOG_FACTS = {}


def _log_facts(f):
    """-> {'sha', 'fake', 'gate_pass', 'stopped', 'completed'} of one log, or None if it cannot be read / parsed"""
    try:
        st = f.stat()
    except OSError:
        return None
    key = (str(f.resolve()), st.st_mtime_ns, st.st_size)
    if key not in _LOG_FACTS:
        try:
            d = json.loads(f.read_text())
            ev = d.get('events') or []
            _LOG_FACTS[key] = {'sha': (d.get('policy') or {}).get('actor_sha256'), 'fake': d.get('fake'),
                               'gate_pass': bool(((d.get('summary') or {}).get('gate') or {}).get('pass')),
                               'stopped': any(e.get('event') == 'STOPPED' for e in ev),
                               'completed': any(e.get('reason') == 'test complete' for e in ev)}
        except (OSError, ValueError, AttributeError, TypeError):
            _LOG_FACTS[key] = None
    return _LOG_FACTS[key]


def _walker_logs(mode, walker, sha):
    """this walker's logs only (file name AND the actor sha256 recorded inside): a gate passed with one walker never
    opens the floor for another. 2026-12-06: --fake runs (simulated bus / IMU, e.g. written by the test suites) are not
    rehearsals of the robot and are skipped: they can neither open nor block the floor gate."""
    out = []
    for f in sorted((HERE / 'logs').glob(f'{mode}_{walker}_*.json')):
        d = _log_facts(f)
        if d is not None and d['sha'] == sha and d['fake'] is not True:
            out.append(f)
    return out


def last_suspended_passed(walker, sha):
    logs = _walker_logs('ppo_suspended', walker, sha)
    if not logs:
        return False, f'no suspended PPO test log for {walker} found'
    d = _log_facts(logs[-1]) or {}
    ok = bool(d.get('gate_pass')) and not d.get('stopped', True) and bool(d.get('completed'))
    return ok, f'{logs[-1].name}: {"completed, gate PASS" if ok else "did not complete cleanly"}'


def last_rehearsal_passed(walker, sha):
    logs = _walker_logs('ppo_rehearsal', walker, sha)
    if not logs:
        return False, f'no rehearsal log for {walker} found'
    ok = bool((_log_facts(logs[-1]) or {}).get('gate_pass'))
    return ok, f'{logs[-1].name}: gate {"PASS" if ok else "FAIL"}'


# 2026-12-04 (operator decision): a prior POWERED suspended run is no longer required for a floor trial. Required: this
# walker's latest motion-disabled rehearsal passed its gate (timing, overruns, feedback age, stale feedback, bus errors).
# The suspended test stays available; its latest result is reported and logged, not required. Logs are only read.
FLOOR_RULE = 'latest rehearsal of this walker (name + actor sha256) passed its gate; suspended run optional'


def floor_prerequisites(walker, sha):
    """-> (eligible, required [(ok, why)], informational text). Evaluated from the existing logs; nothing is written."""
    req = [last_rehearsal_passed(walker, sha)]
    s_ok, s_why = last_suspended_passed(walker, sha)
    info = f'suspended (optional): {s_why}' if 'no suspended' not in s_why else 'suspended (optional): none run'
    return all(ok for ok, _ in req), req, info


PICKUP_WAIT_S = 300.0      # first pause (pick up + suspend, nothing powered): abort after this


def run_floor_pickup(r, args):
    """Powered --floor --hold-for-lowering (2026-12-05): IMU calibrated at launch while resting, then EXACTLY two Enter pauses.
      launch : robot resting still, nothing powered: existing IMU start-up calibration (done when the reader was created),
               IMU thread started and kept sampling until the end -> "IMU calibrated - you can pick up Blue Bot now."
      Enter 1: (robot suspended, feet clear) fresh joint + IMU readings, existing pre-arm checks (plan_home refusals,
               rehearsal gate, IMU fresh), command-line authorization -> home (existing homing protections) -> hold crouch
      Enter 2: (lowered onto the start line; the existing --hold-for-lowering pause) -> 2 s static check -> walk only if it passes.
    The IMU reader / bias / thread established before pickup are used throughout; any loss or restart aborts with an
    instruction to set the robot down for a fresh calibration (bluebot_deploy/pickup.py)."""
    import os
    from bluebot_deploy.motor import ENV_KEY, ENV_VALUE
    from bluebot_deploy.pickup import RECAL, ImuContinuity, ImuStreamLost, wait_for_enter
    kb = not args.fake or args.fake_stdin                    # simulated hardware without --fake-stdin: pauses auto-continue
    if args.fake:
        os.environ.setdefault(ENV_KEY, ENV_VALUE)
    print(f"FLOOR TRIAL PLAN (pick up after IMU calibration): IMU calibration now, resting still, nothing powered -> pick up "
          f"and suspend, feet clear -> Enter 1: fresh joint + IMU checks, home, hold the crouch -> lower onto the start line -> "
          f"Enter 2: static check {FLOOR['static_hold_s']:.0f} s (tilt <= {FLOOR['static_max_tilt_deg']:g} deg, forward {FLOOR.get('static_max_forward_tilt_deg', FLOOR['static_max_tilt_deg']):g} deg, joints <= "
          f"{FLOOR['static_max_joint_error_deg']:g} deg) -> walk: PPO {args.seconds:.1f} s at {args.command} m/s (command ramped "
          f"at {r.cfg.get('command_accel_mps2', 0)} m/s^2 as in training); immediate TORQUE OFF on tilt > {TILT.forward:g} deg forward / {TILT.base:g} deg roll or back, "
          f"body rotation > {FLOOR['max_gyro_rad_s']} rad/s, heading error > {FLOOR['max_heading_error_deg']} deg, joint > "
          f"{FLOOR['stall_lag_deg']} deg behind for {FLOOR['stall_time_s']} s, stale IMU/servo data, temperature, watchdog; then "
          f"home, TORQUE OFF.", flush=True)
    # ---- launch checks that need no pose (fail before the operator picks the robot up) --------------------------------------
    if os.environ.get(ENV_KEY) != ENV_VALUE:
        r.log['authorization'] = {'method': 'command line', 'enable_motion': True, 'env_ok': False, 'mode': 'floor'}
        print(f'Refused: set {ENV_KEY}={ENV_VALUE} in this command to authorize powered motion.')
        return
    pre_ok, pre, info = floor_prerequisites(args.walker, r.actor_sha256) if not args.fake else (True, [(True, 'fake')], 'fake')
    r.log['floor_prerequisites'] = {'rule': FLOOR_RULE, 'required': [w for _, w in pre], 'informational': info, 'eligible': pre_ok}
    print(f'prerequisites ({FLOOR_RULE}): ' + '; '.join(w for _, w in pre) + f' | informational: {info}')
    if not pre_ok:
        raise RuntimeError('floor trial refused: prerequisites not met (' + '; '.join(w for _, w in pre) + ')')
    # ---- 1. IMU calibration (the reader ran its start-up calibration when it was created at launch) -------------------------
    ok, fails = r.sensors.warm_up()                           # starts the ONE IMU thread; servo reads only (nothing moves)
    if not ok:
        raise RuntimeError(f'no stable IMU stream / servo positions at launch ({fails} failed IMU reads)')
    cont = r.imu_cont = ImuContinuity(r.sensors)
    st = dict(getattr(r.sensors.imu, 'startup', None) or {})
    r.log['imu_calibration'] = {'monotonic': round(cont.t0, 4), 'iso': time.strftime('%Y-%m-%dT%H:%M:%S'), 'startup': st,
                                'reader': type(r.sensors.imu).__name__}
    print(f"IMU start-up calibration: {st.get('samples', '?')} samples, gyro bias {st.get('bias_dps', '?')} deg/s, "
          f"|a| {st.get('accel_norm_g', '?')} g (robot still)")
    print('IMU calibrated — you can pick up Blue Bot now.', flush=True)
    link = getattr(r, 'op_link', None)                       # 2026-12-09 dashboard session: clicks replace the two Enters
    if link is not None:
        from bluebot_deploy.agent_bridge import session_base, setup_status
    try:
        # ---- 2. first Enter: home ------------------------------------------------------------------------------------------
        if link is not None:
            link.wait('HOME', f'IMU calibrated. Suspend Blue Bot with its feet clear, then click Home joints in the dashboard. '
                      f'(nothing is powered; max {PICKUP_WAIT_S:.0f} s; Abort in the dashboard to cancel)', PICKUP_WAIT_S,
                      monitor=lambda: cont.check('waiting to home'),
                      status=lambda: setup_status('await_home', 'IMU calibrated. Feet suspended - home joints. (nothing is powered)',
                                                  imu_calibration=st, wait_limit_s=PICKUP_WAIT_S))
        else:
            wait_for_enter(f'Suspend Blue Bot with its feet clear, then press Enter to home. (nothing is powered; max '
                           f'{PICKUP_WAIT_S:.0f} s; Ctrl+C to cancel)', PICKUP_WAIT_S, monitor=lambda: cont.check('waiting to home'),
                           use_stdin=kb, auto_after_s=1.0)
        r.log['enter_home'] = {'monotonic': round(time.monotonic(), 4), 'wall_time': time.time(),
                               **({'source': 'dashboard Home joints'} if link is not None else {})}
        if link is not None:
            setup_status('homing', 'Home joints: fresh joint and IMU checks, then the gradual homing of all 8 joints')
        cont.check('after Enter 1')
        plan = plan_home(r, args.speed_dps, refuse=True)       # FRESH joint readings + the existing refusals (windows, temps)
        imu, _ = r.sensors.read()
        age = time.monotonic() - imu['stamp'] if imu is not None else float('inf')
        if age > r.cfg['safety']['imu_max_age_s']:
            raise ImuStreamLost(f'no fresh IMU sample after Enter 1 ({1000 * age:.0f} ms old): {RECAL}')
        g = np.asarray(imu['gravity_robot'])
        tilt = math.degrees(math.acos(float(np.clip(-g[2] / np.linalg.norm(g), -1, 1))))
        print(f"fresh IMU: tilt {tilt:.1f} deg, rotation {float(np.linalg.norm(imu['gyro_robot'])):.2f} rad/s, sample age "
              f"{1000 * age:.0f} ms (same reader and gyro bias as at calibration)")
        pre_ok, pre, info = floor_prerequisites(args.walker, r.actor_sha256) if not args.fake else (True, [(True, 'fake')], 'fake')
        if not pre_ok:
            raise RuntimeError('floor trial refused: prerequisites not met (' + '; '.join(w for _, w in pre) + ')')
        cont.check('after the pre-arm checks')                 # 2026-12-13: a lost stream refuses BEFORE torque, and is located
        if not r.authorize():
            return
        r.wd = Watchdog(lambda: r.stop(r.wd.reason or 'watchdog'), timeout_s=0.6)
        if link is not None:
            session_base(torque='on')
            setup_status('homing', 'Homing all 8 joints gradually (torque ON)')
        execute_home(r, plan)                                  # existing safe homing + read-back + IMU tilt / rotation checks
        cont.check('after homing')
        # ---- 3. second Enter: walk (the existing --hold-for-lowering pause) ------------------------------------------------
        if link is not None:
            hm = r.log.get('homing') or {}
            setup_status('await_stand', 'Homed and verified: all 8 joints at the crouch. Robot on floor - check stance.',
                         homing={'passed': hm.get('passed'), 'max_error_deg': hm.get('max_error_deg'), 'final': hm.get('final')},
                         wait_limit_s=90.0)
        hold_until_enter(r, fake=args.fake, monitor=lambda: cont.check('holding for lowering'), use_stdin=kb,
                         confirm=(lambda: link.poll('STAND', 'holding the crouch for lowering')) if link is not None else None)
        r.log['enter_pressed'] = {'monotonic': round(time.monotonic(), 4), 'wall_time': time.time(),
                                  **({'source': 'dashboard Check stance'} if link is not None else {})}
        cont.check('before the static check')
        if link is not None:
            setup_status('static_check', f"Static check: {FLOOR['static_hold_s']:.0f} s holding the crouch on the floor "
                                         f"(tilt <= {FLOOR['static_max_tilt_deg']:g} deg, joints <= {FLOOR['static_max_joint_error_deg']:g} deg, still)")
            if args.fake and args.fake_static_tilt_deg is not None:      # tests only: the simulated robot leans after Stand
                r.sensors.imu.tilt_target_deg = float(args.fake_static_tilt_deg)
        r.static_check()
        if link is not None:
            print(f"standing hold: up to {args.seconds:.0f} s session; no automatic walk - the first step is the agent's Walk_Forward; "
                  f"End Session from the dashboard ends it from a standing hold", flush=True)
        else:
            print(f"walking: {args.seconds:.1f} s, speed plan from standing (command input up to {args.command})")
        r.wd.timeout = WATCHDOG_S
        last = r.ppo_loop(args.seconds, args.command, rehearse=False)
        r.wd.timeout = 0.6
        r.stream(list(range(8)), lambda t: last + (r.home - last) * min(t / 1.5, 1.0), 2.0)
        req = getattr(getattr(r, 'stop_ctl', None), 'end_request', None)
        r.stop(f"session ended: {req['source']}" if req else 'test complete')
        ok, why = cont.status()
        print(f'FLOOR TRIAL complete ({args.seconds:.1f} s, command up to {args.command} m/s); IMU stream continuous since '
              f'calibration: {"yes" if ok else "NO - " + why} (longest gap {1000 * cont.max_seen_gap:.0f} ms)')
    except RuntimeError as e:
        if isinstance(e, ImuStreamLost):
            raise
        ok, why = cont.status()
        if not ok or 'imu' in str(e).lower():                  # a stale / missing IMU stop is a lost stream too
            raise ImuStreamLost(f'{e} | IMU stream {"lost: " + why if not ok else "interrupted"} after calibration: '
                                f'{RECAL}') from e
        raise


def torque_state(r):
    """dashboard: the torque state as the servos last READ IT BACK (never inferred from a command having been sent)."""
    offs = [e for e in r.log['events'] if e.get('event') == 'TORQUE OFF']
    if not offs:
        return {'state': 'never enabled' if not r.armed else 'unknown', 'per_servo': None, 'reason': None}
    st = offs[-1].get('torque_on') or {}
    on = [k for k, v in st.items() if v]
    unk = [k for k, v in st.items() if v is None]
    state = 'STILL ON' if on else 'unknown' if unk or len(st) < 8 else 'off confirmed'
    return {'state': state, 'per_servo': {str(k): v for k, v in st.items()}, 'reason': offs[-1].get('reason'),
            'readback_mono': (offs[-1].get('timing') or {}).get('readback_done'), 'still_on': on, 'not_reported': unk}


def dashboard_shutdown_status(r):
    from bluebot_deploy.agent_bridge import final_status, session_base
    tq = torque_state(r)
    session_base(torque=tq['state'])
    stops = [e.get('reason') for e in r.log['events'] if e.get('event') == 'STOPPED']
    try:
        cur = json.loads(Path(os.environ['BLUEBOT_AGENT_STATUS']).read_text())
    except (KeyError, OSError, ValueError):
        cur = {}
    extra = {'torque_readback': tq, 'phase': 'ended', 'standing': False}
    if cur.get('state') != 'ended':                      # stopped before the walking loop (setup step): this is the end record
        why = next((s for s in stops if s), None) or tq.get('reason') or (
            'operator stop (signal: dashboard Abort / Ctrl+C)' if stops else 'ended before the walking loop')
        extra.update(state='ended', end_reason=why, safety_stop='SAFETY STOP' in str(why), stopped_during=(cur.get('setup') or {}).get('step'))
    final_status(**extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--walker', required=True, choices=WALKERS, help='V124 family walker in artifacts/walkers/ (required)')
    ap.add_argument('--pace', choices=('self', 'time'), default=None, help='2026-12-17 speed plan: self = follows the robot\'s own '
                    'leg-speed estimate (+0.06 m/s), time = timed ramp (--accel); default: as the walker was trained')
    ap.add_argument('--accel', type=float, default=None, help='timed ramp, m/s^2 (0.02 .. 0.5; default 0.10)')
    for s_, what_ in (('gyro', f"floor body-rotation stop (> {FLOOR['max_gyro_rad_s']} rad/s)"),
                      ('tilt', 'floor tilt rule AND the safety monitor tilt limit'),
                      ('heading', f"floor heading watchdog ({FLOOR['max_heading_error_deg']} deg)"),
                      ('jump', 'target jump stop (one-tick target step limit)'),
                      ('stall', f"stall stop (joint > {FLOOR['stall_lag_deg']} deg behind for {FLOOR['stall_time_s']} s)")):
        ap.add_argument(f'--no-{s_}-stop', action='store_true', help=f'2026-12-17 operator switch: OFF = no {what_}')
    ap.add_argument('--no-motion-stops', action='store_true', help='all five motion stops above OFF')
    ap.add_argument('--cover', default=None, help='floor: actual cover configuration this trial, free text (required with --floor)')
    ap.add_argument('--mass-kg', type=float, default=None, help='floor: measured total mass this trial in kg (required with --floor)')
    ap.add_argument('--trial-note', default='', help='optional free-text note stored in the log')
    ap.add_argument('--seconds', type=float, default=2.0, help=f'PPO duration (suspended / rehearsal), max {MAX_SECONDS}')
    ap.add_argument('--floor-seconds', type=float, default=None, help=f"floor trial duration, default floor_limits.json "
                    f"default_seconds ({FLOOR['default_seconds']:.0f} s); above max_seconds ({FLOOR['max_seconds']:.0f} s) is refused")
    ap.add_argument('--command', type=float, default=0.0, help=f'forward speed m/s, 0..{MAX_COMMAND} (0 = step in place)')
    ap.add_argument('--stop-at', type=float, default=None, help='Stop_and_Stand() walkers only (required for them): walking time in s '
                    'at which the stop is commanded (>= 3 s; at least 4 s before the end of the run)')
    ap.add_argument('--script', default=None, help="V19 session walkers: timer commands 'T:Command,...' (session time s; Stop_and_Stand, "
                    "Walk_Forward, Turn_Left, Turn_Right), each at T or as soon as accepted after T. Used for rehearsals and Mac checks.")
    ap.add_argument('--live-stop', action='store_true', help="Stop_and_Stand() walkers: STOP when you press 's' (no Enter) or an agent runs "
                    "`python3 bluebot_command.py Stop_and_Stand`; --stop-at becomes optional (if both are given, the first request wins). "
                    "Requests in the first 3 s of walking wait until 3 s. Ctrl+C, safety stops and the timeout are unchanged.")
    ap.add_argument('--turn', choices=tuple(TURN_DEG), default=None, help='turn walkers only (required for them): 90 deg left or right')
    ap.add_argument('--turn-at', type=float, default=None, help='turn walkers: walking time in s at which the turn is commanded (default 3)')
    ap.add_argument('--heading-trim-deg', type=float, default=0.0, help='plain straight walkers only (2026-12-10): aim the walk this many degrees '
                    'from the starting direction, + = left (counter-clockwise), - = right, |trim| <= %g. The heading target becomes the yaw at the '
                    'first walking tick + trim (the policy steers its nose there, cancelling a steady sideways crab); the 20 deg heading watchdog '
                    'measures from that trimmed target. Default 0 = unchanged behaviour.' % HEADING_TRIM_MAX_DEG)
    ap.add_argument('--heading-trim-ramp-s', type=float, default=HEADING_TRIM_RAMP_S, help='with --heading-trim-deg: the trim is brought in '
                    'linearly over this many seconds from the first walking tick (default %g s; 0 = all at once), so the walk starts with no heading '
                    'error and the robot only follows a slow turn of the target' % HEADING_TRIM_RAMP_S)
    ap.add_argument('--enable-motion', action='store_true', help='powered test (otherwise rehearsal: nothing moves)')
    ap.add_argument('--floor', action='store_true', help=f'FLOOR TRIAL: {FLOOR["max_seconds"]:.0f} s max with fall-arrest '
                    'support (floor_limits.json)')
    ap.add_argument('--floor-speed', type=float, choices=FLOOR_SPEEDS, default=FLOOR['command_mps'],
                    help='floor trial command [m/s] (default from floor_limits.json); 0.05 validated in '
                         'tests/sim_speed_compare.py and tests/sim_floor_trial.py')
    ap.add_argument('--speed-dps', type=float, default=15.0, help='home transition speed')
    ap.add_argument('--recover', action='store_true', help='with --home-only: joints OUTSIDE their walking windows are brought '
                    'home through VALIDATED recovery envelopes (recovery_limits.json), one at a time, then normal homing '
                    'verifies all 8. Never with walking.')
    ap.add_argument('--estimator', choices=('extrap', 'hold'), default='extrap',
                    help='joint angle between reads: newest read + speed x age (default, better in sim) or newest read')
    ap.add_argument('--home-only', action='store_true', help='powered: safe homing + verification + 2 s hold, then torque '
                    'off (robot SUSPENDED); no PPO')
    ap.add_argument('--hold-for-lowering', action='store_true', help='floor: home while SUSPENDED, hold the verified crouch '
                    'while you lower the robot onto the floor, Enter -> static check -> PPO')
    ap.add_argument('--fake', action='store_true', help='simulated bus and IMU (no hardware)')
    ap.add_argument('--fake-blocked', type=int, nargs='*')
    ap.add_argument('--fake-txn-ms', type=float, default=4.0, help='fake: sleep per read reply (macOS sleep overshoots)')
    ap.add_argument('--fake-limp', action='store_true')
    ap.add_argument('--fake-dead-servo', type=int, default=None, help='tests only, with --fake: this simulated servo stops replying '
                    'from --fake-dead-at s of walking (deliberately stale feedback)')
    ap.add_argument('--fake-dead-at', type=float, default=3.0)
    ap.add_argument('--fake-stdin', action='store_true', help='tests only: with --fake, the Enter pauses read stdin instead of '
                    'continuing automatically')
    ap.add_argument('--dashboard-session', default=None, metavar='ID',
                    help='launched by the Blue-Bot hub (dashboard Start Task): Enter 1 / Enter 2 become the dashboard clicks Home joints / '
                         'Check stance (exact lines "HOME <ID>" / "STAND <ID>" on stdin); after the static check the session starts in '
                         'the standing hold (no automatic walk: the first step is the agent\'s Walk_Forward); "END <ID>" = End Session. '
                         'Needs --floor --hold-for-lowering --enable-motion and a V19 session walker; --script is refused')
    ap.add_argument('--fake-static-tilt-deg', type=float, default=None,
                    help='tests only, with --fake --dashboard-session: the simulated IMU tilts this much after the Stand click')
    args = ap.parse_args()
    if args.no_motion_stops:                         # 2026-12-17 V124
        for s_ in MOTION_STOPS:
            setattr(args, f'no_{s_}_stop', True)
    if args.dashboard_session is not None:
        sid = args.dashboard_session
        if not (1 <= len(sid) <= 48 and all(c.isalnum() or c in '-_' for c in sid)):
            raise SystemExit('--dashboard-session: 1-48 characters, letters / digits / - / _')
        if not (args.floor and args.hold_for_lowering and args.enable_motion):
            raise SystemExit('--dashboard-session needs --floor --hold-for-lowering --enable-motion (the dashboard floor session)')
        if args.script:
            raise SystemExit('--script refused with --dashboard-session: the dashboard session has no automatic walk')
    if args.fake_static_tilt_deg is not None and not (args.fake and args.dashboard_session):
        raise SystemExit('--fake-static-tilt-deg is a simulation option: it needs --fake and --dashboard-session')
    if args.fake_dead_servo is not None and not args.fake:
        raise SystemExit('--fake-dead-servo is a simulation option: it needs --fake')
    if args.floor and (not args.cover or args.mass_kg is None):
        raise SystemExit('--floor needs --cover "<actual cover configuration>" and --mass-kg <measured mass> (trial record)')
    if args.mass_kg is not None and not 0.5 <= args.mass_kg <= 5.0:
        raise SystemExit(f'--mass-kg {args.mass_kg}: expected the robot mass in kg (0.5 .. 5)')
    from bluebot_deploy.session import is_session_bundle
    _session = is_session_bundle(WALKER_DIR / args.walker)
    args.seconds = min(max(args.seconds, 0.5), SESSION_MAX_SECONDS if (_session and not args.enable_motion) else MAX_SECONDS)
    args.command = min(max(args.command, 0.0), MAX_COMMAND)
    if args.floor:                                   # fixed trial: floor_limits.json duration (default and max 15 s) at 0.025 m/s
        if args.floor_seconds is None:                       # 2026-12-04: default = floor_limits.json default_seconds
            args.floor_seconds = float(FLOOR['default_seconds'])
        from bluebot_deploy.turn import is_turn_bundle
        max_s = TURN_MAX_SECONDS if is_turn_bundle(WALKER_DIR / args.walker) else SESSION_MAX_SECONDS if _session else FLOOR['max_seconds']
        if args.floor_seconds > max_s:                        # refused (no longer silently capped)
            raise SystemExit(f"--floor-seconds {args.floor_seconds:g} refused: above the maximum {max_s:g} s"
                             + (' for this walker type' if max_s != FLOOR['max_seconds'] else ' (floor_limits.json max_seconds)'))
        args.seconds, args.command = max(args.floor_seconds, 0.5), args.floor_speed
    args.speed_dps = min(args.speed_dps, 30.0)
    _F = json.loads((WALKER_DIR / args.walker / 'run_family.json').read_text())   # 2026-12-17 V124: top command input (top speed / cmd_div)
    args.command = round(float(_F['v_top_mps']) / float(_F['cmd_div']), 5)
    link = None
    if args.dashboard_session:                       # 2026-12-09: setup steps go to the dashboard through the status file
        import os
        os.environ['BLUEBOT_DASHBOARD_SESSION'] = args.dashboard_session
        from bluebot_deploy.agent_bridge import session_base, setup_status
        from bluebot_deploy.dashboard_link import OperatorLink
        session_base(session_id=args.dashboard_session, walker=args.walker, mode='floor', fake=bool(args.fake), motion_enabled=True,
                     torque='never enabled', dashboard=True, cover=args.cover, mass_kg=args.mass_kg, session_limit_s=args.seconds)
        setup_status('calibrating', 'Keep Blue-Bot still - calibrating IMU (gyro bias). Torque off; nothing is powered.')
        link = OperatorLink(args.dashboard_session)
        import signal

        def _abort_before_run(signum, _frame):        # dashboard Abort during IMU calibration: torque is not enabled yet;
            raise KeyboardInterrupt(f'signal {signum} (dashboard Abort) during start-up')   # end record via dashboard_exit
        signal.signal(signal.SIGTERM, _abort_before_run)   # replaced by install_stop_handlers before anything is powered
    r = PPORun(args)
    r.op_link = link
    if link is not None:
        if not r.session_walker:
            raise SystemExit(f'--dashboard-session needs a V19 session walker ({args.walker} is not one)')
        session_base(bundle_sha256=r.actor_sha256)
        setup_status('calibrating', 'Keep Blue-Bot still - calibrating IMU (gyro bias measured; starting the IMU stream). Torque off.')
    if r.session_walker:
        if args.turn is not None or args.turn_at is not None or args.live_stop:
            raise SystemExit('V19 session walkers take commands live (keys s / w / l / r, bluebot_command.py) or by --script; '
                             '--turn / --turn-at / --live-stop are not used with them')
        smin = SESSION_MIN_SECONDS['powered' if args.enable_motion else 'rehearsal']
        if args.seconds < smin:
            raise SystemExit(f'session run {args.seconds:g} s refused: at least {smin:g} s ' + ('(3 s of walking before a STOP + settling + a hold)'
                                                                                             if args.enable_motion else '(3 s of walking + a timed STOP)'))
        if args.stop_at is not None and args.stop_at < 3.0:
            raise SystemExit(f'--stop-at {args.stop_at:g} refused: at least 3 s of walking first')
        parse_script(args)                                 # validates the script
    elif args.script:
        raise SystemExit(f'--script is only for V19 session walkers ({args.walker} is not one)')
    elif r.stop_walker:
        from bluebot_deploy.stop import MIN_STOP_AT_S
        if args.stop_at is None and not args.live_stop:
            raise SystemExit(f'{args.walker} is a Stop_and_Stand() walker: give --stop-at <seconds of walking> (e.g. 6) and/or --live-stop')
        margin = 4.0 if args.enable_motion else 1.5      # powered: time to reach standing and hold it; rehearsal (nothing moves):
        if args.live_stop and args.seconds < MIN_STOP_AT_S + margin:
            raise SystemExit(f'--live-stop refused: the run ({args.seconds:g} s) must leave {MIN_STOP_AT_S:g} s of walking + {margin:g} s after a stop')
        if args.stop_at is not None and not MIN_STOP_AT_S <= args.stop_at <= args.seconds - margin:  # request, brake, fade, blend and handoff all run
            raise SystemExit(f'--stop-at {args.stop_at:g} refused: needs {MIN_STOP_AT_S:g} s <= stop-at <= run length - {margin:g} s '
                             f'({args.seconds:g} - {margin:g} = {args.seconds - margin:g} s)' + (' so standing can be reached and held'
                                                                                               if args.enable_motion else ''))
        if args.command <= 0.0:
            raise SystemExit('Stop_and_Stand() walkers: give a walking command (e.g. --command 0.025) so there is a walk to stop')
    elif args.stop_at is not None or args.live_stop:
        raise SystemExit(f'--stop-at / --live-stop are only for Stop_and_Stand() walkers ({args.walker} is not one)')
    if args.live_stop and r.turn_walker:
        raise SystemExit('--live-stop is not available for turn walkers (their stop follows the turn automatically)')
    if r.turn_walker:
        if args.turn is None:
            raise SystemExit(f'{args.walker} is a turn walker: give --turn left or --turn right')
        args.turn_at = 3.0 if args.turn_at is None else args.turn_at
        from bluebot_deploy.turn import TurnComposite
        T_prof = 90.0 / float(TurnComposite(r.walker_dir).spec['turn']['turn_rate_dps'])
        need = 1.5 if not args.enable_motion else T_prof + 9.0   # powered: the profile + finish / standing (~4 s) + a 5 s hold after the command
        if not 3.0 <= args.turn_at <= args.seconds - need:
            raise SystemExit(f'--turn-at {args.turn_at:g} refused: needs 3 s <= turn-at <= run length - {need:g} s ({args.seconds:g} - {need:g})'
                             + (f' (profile {T_prof:g} s + finish, standing and a 5 s hold must fit; use --floor-seconds 30)' if args.enable_motion else ''))
        if args.command <= 0.0:
            raise SystemExit('turn walkers: give a walking command (e.g. --command 0.025)')
    elif args.turn is not None or args.turn_at is not None:
        raise SystemExit(f'--turn / --turn-at are only for turn walkers ({args.walker} is not one)')
    if args.heading_trim_deg:
        if not math.isfinite(args.heading_trim_deg) or abs(args.heading_trim_deg) > HEADING_TRIM_MAX_DEG:
            raise SystemExit(f'--heading-trim-deg {args.heading_trim_deg:g} refused: |trim| must be <= {HEADING_TRIM_MAX_DEG:g} deg')
        if not math.isfinite(args.heading_trim_ramp_s) or not 0.0 <= args.heading_trim_ramp_s <= 10.0:
            raise SystemExit(f'--heading-trim-ramp-s {args.heading_trim_ramp_s:g} refused: 0..10 s')
        if r.session_walker or r.turn_walker or r.stop_walker:
            raise SystemExit(f'--heading-trim-deg is only for plain straight walkers ({args.walker} is a '
                             f"{'V19 session' if r.session_walker else 'turn' if r.turn_walker else 'Stop_and_Stand()'} walker)")
    rehearse = not args.enable_motion
    r.log['mode'] = ('ppo_rehearsal' if rehearse else 'home_only' if args.home_only else 'ppo_floor' if args.floor
                     else 'ppo_suspended')
    r.log['args'] = vars(args)
    r.log['policy'] = {'walker': args.walker, 'source_run': r.cfg.get('source_run'), 'selection': r.cfg.get('selection'),
                       'model_sha256': r.cfg.get('model_sha256'), 'actor_sha256': r.actor_sha256,
                       'operating_mps': r.cfg.get('operating_mps'), 'trained_speeds': r.cfg.get('trained_speeds'),
                       'command_accel_mps2': r.cfg.get('command_accel_mps2'), 'yaw_source': r.cfg.get('yaw_source')}
    r.log['reference'] = dict(r.reference_record)
    r.log['trial'] = {'cover': args.cover, 'mass_kg': args.mass_kg, 'note': args.trial_note,
                      'command_mps': args.command, 'seconds': args.seconds, 'stop_at_s': args.stop_at, 'turn': args.turn, 'turn_at_s': args.turn_at,
                      'heading_trim_deg': float(args.heading_trim_deg), 'heading_trim_ramp_s': float(args.heading_trim_ramp_s)}
    r.log['tilt_rule'] = TILT.record()
    if args.heading_trim_deg:
        print(f"HEADING TRIM {args.heading_trim_deg:+g} deg over {args.heading_trim_ramp_s:g} s: heading target = yaw at the first walking tick, "
              f"turning steadily to {args.heading_trim_deg:+g} deg (nose aimed {abs(args.heading_trim_deg):g} deg "
              f"{'left' if args.heading_trim_deg > 0 else 'right'} of the start direction); the {FLOOR['max_heading_error_deg']:g} deg heading "
              f"watchdog measures from the current trimmed target", flush=True)
    if args.floor:
        print(f"FLOOR TILT RULE (active): {TILT.text()}", flush=True)
        if TETHERED:
            print("TETHERED TEST MODE (BLUEBOT_TETHERED_NO_STOPS): tilt / rotation / heading / stall / stale-feedback stops are "
                  "WARNINGS only - keep the robot on its cord. Still stopping: servo temperature, a sensor dead >= 1 s, Ctrl+C, "
                  "the power switch, the 300 ms heartbeat watchdog.", flush=True)
    print(f"WALKER {args.walker}: {r.cfg.get('source_run')} (actor sha256 {r.actor_sha256[:12]}), trained operating "
          f"{r.cfg.get('operating_mps')} m/s; this run: {args.command} m/s for {args.seconds:.1f} s, ramp "
          f"{r.cfg.get('command_accel_mps2')} m/s^2" + (f"; cover: {args.cover}; mass {args.mass_kg} kg" if args.floor else ''))
    if r.stop_walker:
        print(stop_plan_text(r, args), flush=True)
    if r.turn_walker:
        print(turn_plan_text(r, args), flush=True)
    if r.session_walker:
        sp = json.loads((r.walker_dir / 'controller.json').read_text())
        print(f"V19 SESSION {args.walker}: {sp.get('doc')}. Walk at {sp['walk_v_cmd']} m/s from Enter 2; STOP brakes to the standing hold "
              f"(fixed {sp['handoff']['delay_s']:g} s handoff); from the hold: Walk_Forward (current heading; after a turn the commanded final heading) or "
              f"Turn_Left / Turn_Right 90 deg ({sp['turn']['profile_name']} profile {sp['turn']['profile_T_s']:g} s, arc {sp['turn']['v_cmd']} m/s, K3 finish, "
              f"automatic stop). Heading watchdog {FLOOR['max_heading_error_deg']} deg (walk segments {FLOOR.get('max_heading_error_walk_deg', FLOOR['max_heading_error_deg'])} deg): walk = segment heading, turn = clock-anchored plan then final "
              f"heading. Session ends at {args.seconds:g} s (then home, TORQUE OFF); Ctrl+C / safety stops abort as always.", flush=True)
    fr_ = r.family_record
    kn_ = fr_['hardware_this_run']['knees']
    print(f"V124 FAMILY WALKER: walk -> jog -> run, teachers {', '.join(f'{v:.2f}' for v in fr_['speeds'])} m/s; top speed "
          f"{fr_['v_top_mps']} m/s; speed plan '{fr_['pace']}' (trained: {fr_['pace_trained']})"
          + (f", timed ramp {fr_['accel_mps2']} m/s^2 after {fr_['hold_s']} s" if fr_['pace'] == 'time' else
             ' = own leg-speed estimate + 0.06 m/s')
          + f"; reference fades in from home over {fr_['fade_in_s']} s; knees to {fr_['knee_hi_deg']} deg this run (servo windows: left "
          f"{kn_['left']['after']['window_counts']}, right {kn_['right']['after']['window_counts']})", flush=True)
    print('MOTION STOPS OFF (operator choice): ' + (', '.join(fr_['motion_stops_off']) or 'none') + ' | still ON: stale IMU / servo data, '
          'missing servo, temperature, non-finite output, watchdog, Ctrl+C, torque off at the end', flush=True)
    rr = r.reference_record
    print(f"stepping reference (NOT used by the family walker) swing lift: {1000 * rr['effective_lift_m']:.2f} mm" + (
        f" (APPROVED per-walker override of the shared {1000 * rr['shared_lift_m']:.2f} mm, bundle {rr['approved_bundle_sha256'][:12]})"
        if rr['override'] else ' (shared)'), flush=True)
    exit_code = 0
    try:
        install_stop_handlers(lambda why: r.stop(why) if r.armed else None)
        if not r.hw['imu']['frame_verified'] and not args.fake:
            raise RuntimeError('IMU frame not verified (hardware_config.json frame_verified=false): the policy needs '
                               'correct IMU signs')
        if args.recover and not args.home_only:
            raise RuntimeError('--recover is only allowed with --home-only (recovery never leads straight into walking)')
        if args.floor and args.hold_for_lowering and not rehearse:      # 2026-12-05: pick up after IMU calibration
            run_floor_pickup(r, args)
            return
        plan = plan_home(r, args.speed_dps, refuse=not rehearse, recover=args.recover)   # READ-ONLY: readings, corrections, limits, temps
        q0 = plan['q0']
        ok, fails = r.sensors.warm_up()
        if not ok:
            raise RuntimeError(f'no stable IMU stream / servo positions ({fails} failed IMU reads)')
        imu, _ = r.sensors.read()
        g = np.asarray(imu['gravity_robot'])
        tilt = math.degrees(math.acos(float(np.clip(-g[2] / np.linalg.norm(g), -1, 1))))
        print(f'IMU ok, tilt {tilt:.1f} deg; policy yaw source: {r.sensors.yaw_source}; policy {r.cfg["source_run"]}')
        if args.floor:
            far = [f'{n} {math.degrees(abs(q - h)):.0f} deg' for n, q, h in zip(r.sm.names, q0, r.home)
                   if math.degrees(abs(q - h)) > FLOOR['start_max_home_error_deg']]
            pre_ok, pre, info = floor_prerequisites(args.walker, r.actor_sha256) if not args.fake else (True, [(True, 'fake')], 'fake')
            r.log['floor_prerequisites'] = {'rule': FLOOR_RULE, 'required': [w for _, w in pre], 'informational': info, 'eligible': pre_ok}
            print(f'prerequisites ({FLOOR_RULE}): ' + '; '.join(w for _, w in pre) + f' | informational: {info}')
            steps = (f"home SUSPENDED (feet clear, read-back verified) -> lower onto the floor (hold the crouch; press Enter, "
                     f"max 90 s) -> static check {FLOOR['static_hold_s']:.0f} s (tilt <= {FLOOR['static_max_tilt_deg']:g} deg, "
                     f"joints <= {FLOOR['static_max_joint_error_deg']:g} deg) -> walk" if args.hold_for_lowering else
                     f"home crouch (feet on the floor) -> static check {FLOOR['static_hold_s']:.0f} s (tilt <= "
                     f"{FLOOR['static_max_tilt_deg']:g} deg, joints <= {FLOOR['static_max_joint_error_deg']:g} deg) -> walk")
            print(f"FLOOR TRIAL PLAN: {steps}: PPO {args.seconds:.1f} s at {args.command} m/s (command ramped at {r.cfg.get('command_accel_mps2', 0)} m/s^2 "
                  f"as in training); immediate TORQUE OFF on tilt > "
                  f"{TILT.forward:g} deg forward / {TILT.base:g} deg roll or back, body rotation > {FLOOR['max_gyro_rad_s']} rad/s, heading error > "
                  f"{FLOOR['max_heading_error_deg']} deg, joint > {FLOOR['stall_lag_deg']} deg behind for {FLOOR['stall_time_s']} s, "
                  f"stale IMU/servo data, temperature, watchdog; then home, TORQUE OFF (robot settles into the support).")
            print(f"V124 CORRECTION to the plan above: the speed plan '{r.family_record['pace']}' sets the speed (up to "
                  f"{r.family_record['v_top_mps']} m/s; the 'command' shown is the command INPUT = speed / {r.family_record['cmd_div']:g}); "
                  f"motion stops OFF this run: {', '.join(r.family_record['motion_stops_off']) or 'none'}", flush=True)
            if far and not args.hold_for_lowering:
                raise RuntimeError('floor start refused: not near the home crouch (' + ', '.join(far) + f'; limit '
                                   f'{FLOOR["start_max_home_error_deg"]} deg). Run motor_test.py --home while suspended, '
                                   'then lower Blue Bot onto the floor')
            if tilt > FLOOR['start_max_tilt_deg'] and not args.hold_for_lowering:
                raise RuntimeError(f'floor start refused: tilted {tilt:.1f} deg (limit {FLOOR["start_max_tilt_deg"]})')
            if not rehearse and not pre_ok:
                raise RuntimeError('floor trial refused: prerequisites not met (' + '; '.join(w for _, w in pre) + ')')
        if args.home_only and not rehearse:
            print('\nPLAN (robot SUSPENDED, feet clear): safe homing to the calibrated crouch, read-back verification, '
                  '2 s hold, TORQUE OFF. No walking.')
            if not r.authorize():
                return
            r.wd = Watchdog(lambda: r.stop(r.wd.reason or 'watchdog'), timeout_s=0.6)
            rp = plan.get('recovery')
            if rp is not None and rp['steps']:
                from bluebot_deploy.recovery import execute_recovery, plan_after_recovery
                execute_recovery(r, rp)
                plan = plan_after_recovery(r, args.speed_dps)     # fresh read: all 8 inside the walking windows
            execute_home(r, plan)                                  # normal homing + read-back of all 8 joints
            hold(r, 2.0)
            r.stop('test complete')
            print('HOMING TEST complete' + (' (after RECOVERY)' if rp is not None and rp['steps'] else ''))
            return
        if rehearse:
            print(f'\nREHEARSAL: {args.seconds:.0f} s of the 50 Hz PPO loop on live sensors, writes replaced by an equal '
                  'wait. NOTHING MOVES (the robot is not driven, so policy targets will drift from the measured pose).')
            r.ppo_loop(args.seconds, args.command, rehearse=True)
        else:
            ok, why = last_rehearsal_passed(args.walker, r.actor_sha256)
            if not ok and not args.fake:
                raise RuntimeError(f'powered PPO refused: the latest rehearsal did not pass the gate ({why})')
            T = plan['duration_s']
            if args.floor:
                if not r.authorize():
                    return
                r.wd = Watchdog(lambda: r.stop(r.wd.reason or 'watchdog'), timeout_s=0.6)
                allj = list(range(8))
                execute_home(r, plan)                  # shared safe homing + read-back verification
                if args.hold_for_lowering:
                    hold_until_enter(r, fake=args.fake)
                    r.log['enter_pressed'] = {'monotonic': round(time.monotonic(), 4), 'wall_time': time.time()}
                r.static_check()
                print(f"walking: {args.seconds:.1f} s, speed plan from standing (command input up to {args.command})")
                r.wd.timeout = WATCHDOG_S
                last = r.ppo_loop(args.seconds, args.command, rehearse=False)
                r.wd.timeout = 0.6
                r.stream(allj, lambda t: last + (r.home - last) * min(t / 1.5, 1.0), 2.0)
                r.stop('test complete')
                print(f'FLOOR TRIAL complete ({args.seconds:.1f} s, command up to {args.command} m/s)')
                return
            print(f'\nPLAN (robot SUSPENDED, feet clear): safe homing of all 8 servos ({plan["largest_correction_deg"]:.0f} deg max, {T:.1f} s, verified), '
                  f'hold 1 s, then the PPO policy for {args.seconds:.0f} s at command {args.command:.3f} m/s (legs step in '
                  'the air, both legs alike, mirror image), back to home, TORQUE OFF.')
            if not r.authorize():
                return
            r.wd = Watchdog(lambda: r.stop(r.wd.reason or 'watchdog'), timeout_s=0.6)
            allj = list(range(8))
            execute_home(r, plan)                      # shared safe homing + read-back verification
            hold(r, 1.0)
            r.wd.timeout = WATCHDOG_S
            last = r.ppo_loop(args.seconds, args.command, rehearse=False)
            r.wd.timeout = 0.6
            r.stream(allj, lambda t: last + (r.home - last) * min(t / 1.5, 1.0), 2.0)
            r.stop('test complete')
            print('PPO SUSPENDED TEST complete')
    except (RuntimeError, PermissionError, KeyboardInterrupt) as e:
        print(f'STOPPED: {e}')
        r.log['events'].append({'event': 'STOPPED', 'reason': str(e)})
        exit_code = 1
    finally:
        if r.armed:
            r.stop('end of run')
        if link is not None:                     # dashboard: torque state from the servos' read-back, before anything else
            try:
                dashboard_shutdown_status(r)
            except Exception as e:   # noqa: BLE001 - status only
                print(f'dashboard status write failed: {e}')
        if r.wd is not None and getattr(r.wd, 'tripped_at', None) is not None:   # the watchdog thread's own decision
            r.log['watchdog_trip'] = {'monotonic': round(r.wd.tripped_at, 4), 'reason': r.wd.reason}
        # 2026-12-08 floor plot: torque is already OFF; the existing IMU thread keeps sampling ~1 s of the passive robot
        # (nothing is commanded; Ctrl+C ends the wait). Then the held GC pass, the log and the plot.
        if r.log.get('mode') == 'ppo_floor' and getattr(r, 'imu_window', None) and r.imu_window[1] is not None:
            try:
                from bluebot_deploy.floor_plot import POST_STOP_S, retain_post_stop
                offs = [e for e in r.log['events'] if e.get('event') == 'TORQUE OFF' and e.get('t', 0) >= r.imu_window[0]]
                if offs:
                    t_off = (offs[0].get('timing') or {}).get('readback_done') or offs[0]['t']
                    print(f'torque is OFF; keeping {POST_STOP_S:g} s of passive IMU samples for the stop plot ...', flush=True)
                    r.log['imu_post_stop'] = retain_post_stop(r.sensors, r.imu_window[1], t_off, POST_STOP_S)
            except KeyboardInterrupt:
                r.log['imu_post_stop'] = {'status': 'interrupted before the wait', 'samples': []}
            except Exception as e:   # noqa: BLE001 - diagnostics must never cost the log itself
                r.log['imu_post_stop'] = {'status': f'error {type(e).__name__}: {e}', 'samples': []}
        if getattr(r, 'sys_before', None) is not None:   # 2026-12-13 diagnostics: the same snapshot AFTER torque off, and the change
            try:
                from bluebot_deploy.sys_snapshot import delta, snapshot
                after = snapshot('after torque off')
                r.log['system_snapshot'] = {'before': r.sys_before, 'after': after, 'delta': delta(r.sys_before, after),
                                            'note': 'diagnostics only; before = just before the 50 Hz loop, after = after TORQUE OFF; '
                                                    'vmstat / pressure / time_in_state are cumulative since boot, delta = change over the run'}
            except Exception as e:   # noqa: BLE001 - diagnostics must never cost the log itself
                r.log['system_snapshot'] = {'before': r.sys_before, 'error': f'{type(e).__name__}: {e}'}
        elif not args.fake and getattr(r, 'imu_cont', None) is not None:   # 2026-12-13: stopped BEFORE the PPO loop (no 'before')
            try:
                from bluebot_deploy.sys_snapshot import snapshot
                r.log['system_snapshot'] = {'before': None, 'after': snapshot('after stop, before walking'),
                                            'note': 'diagnostics only; the run ended before the 50 Hz loop, so there is no '
                                                    'before-loop snapshot; counters are cumulative since boot'}
            except Exception as e:   # noqa: BLE001 - diagnostics must never cost the log itself
                r.log['system_snapshot'] = {'before': None, 'error': f'{type(e).__name__}: {e}'}
        from bluebot_deploy.tick_timing import gc_release
        gc_done = gc_release()                   # after TORQUE OFF: the collection held during the PPO loop
        if gc_done is not None:
            r.log['gc_after_run'] = gc_done
        if r.wd:
            r.wd.close()
        r.sensors._run = False
        try:
            log_imu_attempts(r)
        except Exception as e:   # noqa: BLE001 - diagnostics must never cost the log itself
            r.log['imu_attempts_error'] = f'{type(e).__name__}: {e}'
        if (r.stop_walker or r.turn_walker) and 'stop' not in r.log:
            r.log['stop'] = stop_record(r)
        if r.turn_walker and 'turn' not in r.log and getattr(r, 'stop_ctl', None) is not None:
            r.log['turn'] = dict(r.stop_ctl.turn_log)
        r.log['summary'] = summarize(r, rehearse)
        stops = [e.get('reason') for e in r.log['events'] if e.get('event') == 'STOPPED']
        r.log['stop_reason'] = stops[0] if stops else next((e.get('reason') for e in r.log['events']
                                                            if e.get('event') == 'TORQUE OFF'), 'no torque-off event')
        if getattr(r, 'imu_cont', None) is not None:
            r.log['imu_continuity'] = r.imu_cont.record()
        r.log['ticks'] = r.ticks
        r.log['commands_sent'] = {'writes': len(r.bus.write_s), 'armed': r.armed}
        if r.fake_port is not None:
            r.log['fake_frames'] = len(r.fake_port.written)
        if r.session_walker and getattr(r, 'stop_ctl', None) is not None:
            if 'session' not in r.log:
                r.log['session'] = r.stop_ctl.record()
            r.log['session_outcome'] = session_outcome(r.log['session'], r.ticks, 'ppo' in r.log, r.log.get('stop_reason'))
        if r.turn_walker and isinstance(r.log.get('turn'), dict):
            r.log['turn_outcome'] = turn_outcome(r.log['turn'], r.ticks, (r.log.get('stop') or {}).get('outcome'), r.log.get('stop_reason'),
                                                 'ppo' in r.log)
        out = HERE / 'logs' / f'{r.log["mode"]}_{args.walker}_{time.strftime("%Y%m%d_%H%M%S")}.json'
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(r.log, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n')
        s = r.log['summary']
        if s and s.get('achieved_hz'):
            b, g = s['bus'], s['gate']
            print(f"\n{len(r.ticks)} ticks at {s['achieved_hz']:.1f} Hz, overruns {counter_text(g['counters']['overruns'])}; "
                  f"position reads/tick {b['reads_per_tick']:.2f}; measured per-joint feedback min "
                  f"{b['per_joint_feedback_hz_min']:.1f} Hz {b['per_joint_feedback_hz_measured']}; position read p50 "
                  f"{b['position_read_ms']['p50']:.1f} ms p90 {b['position_read_ms']['p90']:.1f} ms")
            print(f"bus time %: {b['bus_time_pct']}; write wait p99 {b['write_wait_ms (submit -> on the wire)']['p99']:.1f} ms; "
                  f"CPU per tick p99 (ms): " + ', '.join(f"{k} {v['p99']:.1f}" for k, v in s['cpu_ms_per_tick'].items()))
            print(f"feedback age at tick p95 {s['feedback_age_at_tick_ms']['p95']:.0f} ms, max age/gap {g['max_age_or_gap_ms']:.0f} ms; "
                  f"stale fault ticks {counter_text(g['counters']['stale_fault_ticks'])}")
            print('servo delay:', s['servo_delay_estimate'] if isinstance(s['servo_delay_estimate'], str)
                  else json.dumps(s['servo_delay_estimate']))
            print(f"PPO LOOP: {g['run_end']}")
            if isinstance(r.log.get('tick_timing'), dict):
                from bluebot_deploy.tick_timing import TickTiming
                print(TickTiming.summary_text(r.log['tick_timing']))
            if isinstance(r.log.get('system_snapshot'), dict):
                from bluebot_deploy.sys_snapshot import summary_text as sys_text
                t_ = sys_text(r.log['system_snapshot'])
                if t_:
                    print(t_)
            failed = [k for k, v in g['checks'].items() if not v]
            print(f"POWERED-PPO GATE: {'PASS' if g['pass'] else 'FAIL'} " + json.dumps(g['checks'])
                  + (f" | failed: {', '.join(failed)}" if failed else ''))
        if r.turn_walker and isinstance(r.log.get('turn_outcome'), dict):
            print('TURN: ' + r.log['turn_outcome']['text'])
        if r.session_walker and isinstance(r.log.get('session_outcome'), dict):
            print('SESSION: ' + r.log['session_outcome']['text'])
            print('SESSION COMMANDS: ' + '; '.join(f"{c['command']} ({c['source']}) at {c['session_t']} s {'accepted' if c['accepted'] else 'ignored: ' + c['why']}"
                                                   + (f", acted at {c['responded_session_t']} s" if c.get('responded_session_t') is not None else '')
                                                   for c in r.log['session']['commands']))
        if (r.stop_walker or r.turn_walker) and isinstance(r.log.get('stop'), dict) and 'outcome' in r.log['stop']:
            print('STOP_AND_STAND: ' + r.log['stop']['outcome']['text'])
        print(f'log: {out}')
        if r.log.get('mode') == 'ppo_floor':     # every powered floor walk, early stops included: plot after shutdown
            try:
                from bluebot_deploy.floor_plot import summary_line, write_plot
                svg, an = write_plot(out, r.log)
                print(summary_line(an))
                print(f'plot: {svg}')
            except Exception as e:   # noqa: BLE001 - the log is already written
                print(f'floor plot FAILED (the log is complete): {type(e).__name__}: {e}')
                svg = f'FAILED: {type(e).__name__}: {e}'
        if link is not None:
            from bluebot_deploy.agent_bridge import final_status
            final_status(exited=True, exit_code=exit_code, log=str(out), plot=str(locals().get('svg')) if locals().get('svg') else None,
                         operator_link=link.record())
        r.sensors.close()
    sys.exit(exit_code)


# 2026-12-06: interpreter thread switch interval 5 ms -> 0.5 ms. The bus thread (serial I/O) and the control loop share the
# GIL; at the default 5 ms a finished servo reply waited for the control tick's Python burst, so position reads took
# p90 7-9 ms instead of ~5 ms and the bus fell to 2.1-2.5 reads/tick (gate >= 2.5) with feedback age up to 131 ms.
# A/B on the Pi (v19_sess_v3late gate rehearsal, back to back): default 1/3 PASS (2.46-2.52 reads/tick, max age 106-131 ms);
# 0.5 ms 3/3 PASS (2.71-2.78, max age 87-94 ms), 0 overruns, tick period p99 +0.5 ms. No limit or check is changed.
SWITCH_INTERVAL_S = 0.0005

def dashboard_exit(exc):
    """dashboard session: an exit that main's own shutdown did not record (e.g. IMU start-up refused, bad arguments)."""
    if not os.environ.get('BLUEBOT_DASHBOARD_SESSION') or not os.environ.get('BLUEBOT_AGENT_STATUS'):
        return
    try:
        cur = json.loads(Path(os.environ['BLUEBOT_AGENT_STATUS']).read_text())
    except (OSError, ValueError):
        cur = {}
    if cur.get('exited') and cur.get('pid') == os.getpid():
        return
    from bluebot_deploy.agent_bridge import final_status
    code = exc.code if isinstance(exc, SystemExit) else 1
    why = str(exc.code) if isinstance(exc, SystemExit) and not isinstance(exc.code, int) else f'{type(exc).__name__}: {exc}'
    final_status(state='ended', phase='ended', standing=False, end_reason=f'walker start-up failed: {why}',
                 stopped_during=(cur.get('setup') or {}).get('step'), exited=True, exit_code=code if isinstance(code, int) else 1)


if __name__ == '__main__':
    sys.setswitchinterval(SWITCH_INTERVAL_S)
    try:
        main()
    except BaseException as e:   # noqa: BLE001 - re-raised: only the dashboard's record is added
        dashboard_exit(e)
        raise
