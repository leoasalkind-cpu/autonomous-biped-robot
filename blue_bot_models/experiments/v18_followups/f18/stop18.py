"""V18 follow-up 1 (SIMULATION ONLY): make the V17 hybrid stop's handoff trigger usable with Pi sensors.

TriggerStop = V17 HybridStop with a selectable handoff trigger:
  'load'   simulator truth: both feet >= accept_bw body weight for accept_s, >= min_after_req_s after the request (the V17 trigger)
  'delay'  fixed delay: handoff exactly delay_s after the request
  'sensor' Pi signals only, read from the policy's own raw observation (the V14 bus model: 2.4-3.1 round-robin position reads per
           50 Hz tick so each joint's reading is ~40-120 ms old, joint speeds from those readings, ISM330 gyro low-passed at 4 Hz with
           noise / bias and 5 % stale IMU samples): |gyro| < gyro_th AND every joint speed < qd_th continuously for quiet_s, at least
           min_after_req_s after the request; fallback handoff at t_max_s. The servos (position / voltage / temperature only) report no load.
  'never'  no handoff (= V15 alone); used to record the pre-handoff traces.
Every variant also records, in the shadow, when the simulator foot-load condition would have fired (t_load) and the true foot loads at
the handoff, so a handoff can be classed early (a foot below accept_bw at the handoff) or late (> late_s after t_load).
Per-foot sole slide during the hold is recorded (the frozen rule uses the max over both feet)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
N17 = PKG / 'experiments' / 'night_v17' / 'n17'
for p in (str(N17), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common17 as C17  # noqa: E402
import eval17 as E17  # noqa: E402
import eval15 as E15  # noqa: E402
from env_s15 import I_GYRO, I_QD, smooth  # noqa: E402
from env_s17 import HybridStop  # noqa: E402

CFG17 = str(PKG / 'experiments' / 'night_v17' / 'runs' / 'v17_20261205' / 'config_used.json')
ZIP = {'res3500': str(PKG / 'experiments' / 'night_v17' / 'runs' / 'v17_20261205' / 'S_hybrid_res' / 'checkpoints' / 'checkpoint_3500k.zip'),
       'untrained': str(PKG / C17.V15_STR_FINAL) + '.zip'}
ARM = {'res3500': 'S_hybrid_res', 'untrained': None}
LATE_S = 0.3


class TriggerStop(HybridStop):
    def __init__(self, cfg_d, trig, trace=False):
        self.trig = dict(trig)
        self.want_trace = trace
        super().__init__(cfg_d, mode='learner')

    def reset(self, *a, **k):
        obs, info = super().reset(*a, **k)
        self._q_acc, self._shadow_acc = 0.0, 0.0
        self.x18 = {'t_load_after_req': None, 'loads_at_handoff': None, 'foot_slide_mm': [0.0, 0.0], 'trace': []}
        return obs, info

    def _fire(self, ts):
        T, H, e = self.trig, self.h17, self.env
        kind = T['kind']
        if kind == 'never':
            return False
        if kind == 'load':
            return self._acc_t >= H['accept_s'] - 1e-9 and ts >= H['min_after_req_s'] - 1e-9
        if kind == 'delay':
            return ts >= T['delay_s'] - 1e-9
        raw = np.asarray(self._raw, float)                     # what the Pi controller sees this tick
        g = float(np.linalg.norm(raw[I_GYRO]))
        qd = float(np.abs(10.0 * raw[I_QD]).max())
        quiet = g < T['gyro_th'] and qd < T['qd_th']
        self._q_acc = self._q_acc + e.dt if quiet else 0.0
        if ts < T['min_after_req_s'] - 1e-9:
            return False
        return self._q_acc >= T['quiet_s'] - 1e-9 or ts >= T['t_max_s'] - 1e-9

    def _stop_step(self, action):
        e, H = self.env, self.h17
        t = float(e.episode.t)
        ts = t - self.req_t
        loads = np.asarray(e.tracker.loads, float) / e.weight
        # shadow simulator foot-load condition (never acts unless kind == 'load')
        self._acc_t = self._acc_t + e.dt if min(loads) >= H['accept_bw'] else 0.0
        if self.x18['t_load_after_req'] is None and self._acc_t >= H['accept_s'] - 1e-9 and ts >= H['min_after_req_s'] - 1e-9:
            self.x18['t_load_after_req'] = ts
        if self.want_trace and ts <= 3.0:
            raw = np.asarray(self._raw, float)
            self.x18['trace'].append((round(ts, 3), float(np.linalg.norm(raw[I_GYRO])), float(np.abs(10.0 * raw[I_QD]).max()), float(loads[0]), float(loads[1])))
        if self.m17['handoff_t'] is None and self._fire(ts):
            self.m17['handoff_t'] = t
            self.m17['handoff_after_req_s'] = ts
            self._steps_at_handoff = int(e.tracker.alt_steps)
            self._slide0 = self._sole_xy15()
            self.m17['pre']['v_max'] = max(self._vbuf[-15:] or [0.0])
            self.x18['loads_at_handoff'] = [float(loads[0]), float(loads[1])]
        # the parent's trigger block is bypassed: handoff_t is already set (or never set) here
        en = H.get('enabled', True)
        H['enabled'] = False
        try:
            return super()._stop_step(action)
        finally:
            H['enabled'] = en

    def _hold_tick(self, loads, gyro, vel, pitch, roll):
        super()._hold_tick(loads, gyro, vel, pitch, roll)
        d = np.linalg.norm(self._sole_xy15() - self._hold0['soles'], axis=1)
        fs = self.x18['foot_slide_mm']
        for f in range(2):
            fs[f] = max(fs[f], 1000.0 * float(d[f]))


_ENV = {}


def run(task):
    """task: eval15-style stop task + 'pol' ('res3500' | 'untrained'), 'trig' (dict), 'trace' (bool)."""
    import torch as th
    th.set_num_threads(1)
    key = (task['pol'], json.dumps(task['trig'], sort_keys=True), bool(task.get('trace')))
    if key not in _ENV:
        cfg = C17.load_config(CFG17)
        env = TriggerStop(C17.cfg_d_stop(cfg, ARM[task['pol']]), task['trig'], trace=bool(task.get('trace')))
        C17.push_state(env)
        _ENV[key] = env
    env = _ENV[key]
    arm = 'V18|' + '|'.join(map(str, key))
    E17._W[('stop', arm, CFG17)] = env
    t = {k: v for k, v in task.items() if k not in ('pol', 'trig', 'trace')}
    t.update({'zip': ZIP[task['pol']], 'parent_stem': C17.V13_STR, 'mode': 'hybrid', 'arm': arm, 'cfg17': CFG17})
    row = E17.run_stop(t)
    row.pop('pitch_trace', None)
    x = env.x18
    row['x18'] = {'t_load_after_req': x['t_load_after_req'], 'loads_at_handoff': x['loads_at_handoff'], 'foot_slide_mm': list(x['foot_slide_mm']),
                  'trace': x['trace'] if task.get('trace') else None}
    row['pol'], row['trig'] = task['pol'], task['trig']
    return row


def episodes(block_seed, n_seeds, set_name):
    """the V15 evaluation episodes (2 grips x n_seeds x 2 placements), stop requests only, at a new seed block."""
    c15 = C17.cfg15()
    c15d = dict(c15, eval=dict(c15['eval'], seeds={'B': block_seed}))
    F = c15['eval']['final']
    T = E15.tasks({'x': {}}, c15d, 'B', n_seeds, 0, F['t_stop_s'], F['hold_s'], cfg_path=str(C17.S15_ROOT / 'config_used.json'), set_name=set_name)
    return [{k: t[k] for k in ('placement', 'seed', 'grip', 'mu', 'stop', 'set', 'cfg')} for t in T]


def classify(r):
    h = r.get('handoff') or {}
    x = r['x18']
    ta, tl = h.get('after_req_s'), x['t_load_after_req']
    if ta is None:
        return 'none'
    la = x['loads_at_handoff'] or [0, 0]
    if min(la) < 0.25:
        return 'early'
    if tl is None or ta > tl + LATE_S:
        return 'late'
    return 'on_time'
