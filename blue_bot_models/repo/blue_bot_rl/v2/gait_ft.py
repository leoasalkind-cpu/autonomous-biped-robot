"""Gait fine-tuning pilot (slower, longer steps) on top of Goal V2. SIMULATION ONLY. Separate from Goal V3.1 (it imports
Goal V3.1's environment and selection rules read-only and changes none of them).

Evidence (scripts/gait_lab_eval.py, results/gait_lab/): the UNCHANGED Goal V2 policy tolerates up to ~10 % slower
stepping with 15 % more stride (1 m success, unsafe rate, clearance and joint limits as at the original gait) but NOT
20 % slower (preferred combination: 1 m success 0.58 -> 0.08 randomized, stance slip 66 % of forward travel). The
scripted reference alone stops unloading the feet at slower cadences, so the policy has to learn the slower weight
shift - a fine-tuning job, introduced gradually.

Design (Goal V3 post-mortem principles):
  * reward = Goal V2's own (Goal V3.1 environment at introduction level 0: no stop terms, no gait gate, no velocity
    sequences; bounded ankle-floor barrier only). NO new reward terms - only the reference / gait clock changes;
  * gait level g in [0, 1] interpolates the reference from Goal V2's gait (g = 0) to the target (default 20 % slower,
    15 % longer stride); it starts at 0.25 (5 % slower, 3.75 % longer), where the UNCHANGED policy passes the protected
    gate (level 0.5 already failed it: 1 m success 0.12 vs 0.62 on the gate seeds - a slower walk arrives late for the
    open-loop goal controller), and rises 0.125 only after a PASS; REHEARSAL: 30 % of episodes keep the original gait;
  * small PPO updates (lr 3e-5, clip 0.1, target KL 0.01, critic warm-up) - set by scripts/gait_ft_train.py;
  * protected gate every 100k steps: the checkpoint AT ITS GAIT LEVEL vs Goal V2 AT ITS ORIGINAL GAIT on identical
    seeds and physics; Goal V3.1's mandatory rules (selection.check: safety, real locomotion, zero joint-limit
    violations, complete metrics) with the alternating-step floors normalized by the scheduled step rate (a slower
    gait has fewer steps per second by design), plus gait rules: genuine stepping at 0.05 m/s (true stride, slip)
    and true stride not shorter than Goal V2's; 2 consecutive FAILs stop the run.
"""
import json
import math

import numpy as np

from blue_bot_rl.v2 import gait_lab as G
from blue_bot_rl.v2 import selection as S
from blue_bot_rl.v2.callbacks_goal31 import GoalV31Gate
from blue_bot_rl.v2.env_goal31 import BlueBotGoal31Env

GAIT_FT = dict(target_freq=0.8, target_stride=1.15, target_swing=None, gait_level=0.25, rehearsal=0.3)
QUICK_SEEDS = {'core_randomized_1.0': list(range(996000, 996008)), 'core_backfall_1.0': list(range(996500, 996504)),
               'speed_randomized': list(range(996800, 996804))}
FULL_SEEDS = {'core_randomized_1.0': list(range(997000, 997024)), 'core_backfall_1.0': list(range(998000, 998012)),
              'speed_randomized': list(range(999000, 999012)), 'speed_nominal': list(range(999500, 999504))}
# protected gate = PRESERVATION (no collapse); the selector demands the improvement (stride +10 %)
GAIT_RULES = dict(stride_vs_base=0.90, slip_abs=0.5, slip_vs_base=0.10)


def gait_spec(level, g=None):
    g = {**GAIT_FT, **(g or {})}
    lv = float(np.clip(level, 0.0, 1.0))
    spec = {'freq': 1.0 + lv * (g['target_freq'] - 1.0), 'stride': 1.0 + lv * (g['target_stride'] - 1.0)}
    if g.get('target_swing') is not None:
        b = _base_swing()
        spec['swing'] = b + lv * (g['target_swing'] - b)
    return spec


_SWING = []


def _base_swing():
    if not _SWING:
        _SWING.append(float(G.base_config().reference.swing_frac))
    return _SWING[0]


def make_gait_ft(cfg2, overrides=None):
    """Goal V3.1 config (level 0 = Goal V2 reward) + the gait fine-tuning settings."""
    from blue_bot_rl.v2.env_goal31 import make_goal31
    make_goal31(cfg2, overrides={'level': 0.0})
    cfg2.robust['gait_ft'] = {**GAIT_FT, **(overrides or {})}
    return cfg2


class BlueBotGaitFTEnv(BlueBotGoal31Env):
    def __init__(self, config=None):
        super().__init__(config)
        self.gft = {**GAIT_FT, **self.rb.get('gait_ft', {})}
        p = self.reference.p
        self._base = {'period': p.period, 'speed_gain': p.speed_gain, 'swing_frac': p.swing_frac}
        self.gait_level = float(self.gft['gait_level'])
        self.episode_gait_level = self.gait_level
        self.set_v31_level(0.0)                       # never introduce Goal V3.1's stop / velocity features here

    def set_v31_level(self, lam):
        return super().set_v31_level(0.0)

    def set_gait_level(self, level):
        self.gait_level = float(np.clip(level, 0.0, 1.0))
        return self.gait_level

    def _apply_gait(self, level):
        g, b = self.gft, self._base
        swing = b['swing_frac'] + level * ((g['target_swing'] if g['target_swing'] is not None else b['swing_frac']) - b['swing_frac'])
        G.set_gait_live(self, period=b['period'] / (1.0 + level * (g['target_freq'] - 1.0)),
                        speed_gain=b['speed_gain'] * (1.0 + level * (g['target_stride'] - 1.0)), swing_frac=swing)

    def _start_episode(self, options):
        lv = self.gait_level
        if self.eval_case is None and self.np_random.uniform() < self.gft['rehearsal']:
            lv = 0.0                                  # rehearsal: Goal V2's original gait
        self.episode_gait_level = lv
        self._apply_gait(lv)
        return super()._start_episode(options)

    def curriculum_state(self):
        st = super().curriculum_state()
        st['gait_level'] = float(self.gait_level)
        return st

    def set_curriculum_state(self, state):
        super().set_curriculum_state(state)
        if 'gait_level' in state:
            self.gait_level = float(state['gait_level'])
        self.set_v31_level(0.0)


# ---------------------------------------------------------------------- evaluation (identical seeds / physics)
def evaluate(pool, policy, spec, seeds):
    """policy: dir or (zip, vecnormalize); spec: gait_lab variant spec. Cells shaped for selection.check."""
    tasks, keys = [], []
    for cell, ss in seeds.items():
        mode, case = ('goal', cell.split('_')[1]) if cell.startswith('core_') else ('speed', cell.split('_')[1])
        for s in ss:
            tasks.append((spec, case, mode, s, 40.0 if mode == 'goal' else 20.0, policy, 0.05))
            keys.append(cell)
    rows = pool.map(G.run_episode, tasks, chunksize=1)
    out = {}
    for cell, ss in seeds.items():
        a = G.aggregate([r for k, r in zip(keys, rows) if k == cell])
        a.update({'n_expected': len(ss), 'success': a['reached'], 'alt_per_s_raw': a['alt_per_s']})
        out[cell] = a
    return out


def check_gait(res, base):
    """Mandatory rules for a gait candidate vs Goal V2 (each measured on the same cells / seeds)."""
    r, b = json.loads(json.dumps(res)), json.loads(json.dumps(base))
    for c in r:                                       # alternating steps relative to each policy's own schedule
        if c in b and math.isfinite(r[c].get('scheduled_steps_per_s', float('nan'))):
            r[c]['alt_per_s'] = r[c]['alt_per_s_raw'] * b[c]['scheduled_steps_per_s'] / r[c]['scheduled_steps_per_s']
    chk = S.check({c: r[c] for c in r if c.startswith('core_')}, {c: b[c] for c in b if c.startswith('core_')}, S.QUICK_TOL)
    fail = list(chk['failures'])
    for c in [c for c in r if c.startswith('speed_')]:
        x, y = r[c], b[c]
        if not math.isfinite(x['stride_mm']) or x['stride_mm'] < GAIT_RULES['stride_vs_base'] * y['stride_mm']:
            fail.append(f'{c}: true stride {x["stride_mm"]:.1f} mm < {GAIT_RULES["stride_vs_base"]:.2f} x Goal V2 {y["stride_mm"]:.1f} mm')
        lim = max(GAIT_RULES['slip_abs'], y['slip_per_forward'] + GAIT_RULES['slip_vs_base'])
        if not x['slip_per_forward'] <= lim:
            fail.append(f'{c}: stance slip {100 * x["slip_per_forward"]:.0f} % of forward travel > {100 * lim:.0f} % (feet sliding)')
        if x['unsafe'] > y['unsafe'] + S.QUICK_TOL['unsafe'] + 1e-9:
            fail.append(f'{c}: unsafe {x["unsafe"]:.2f} > Goal V2 {y["unsafe"]:.2f} + {S.QUICK_TOL["unsafe"]:.2f}')
        if x['lim_episodes'] > 0:
            fail.append(f'{c}: joint-limit violations in {100 * x["lim_episodes"]:.0f} % of episodes')
    return {'eligible': not fail, 'failures': fail}


class GaitFTGate(GoalV31Gate):
    """Goal V3.1's protected gate machinery (checkpoint naming, never-overwrite, level up/down, stop after
    consecutive FAILs) applied to the GAIT level; the candidate is evaluated at its current gait level, Goal V2 at its
    original gait. eval_cfg_d is unused (gait_lab builds the identical evaluation environment)."""

    def __init__(self, *a, gait_overrides=None, **k):
        k.setdefault('seeds', QUICK_SEEDS)
        super().__init__(*a, **k)
        self.gft = {**GAIT_FT, **(gait_overrides or {})}

    def _broadcast(self):
        self.training_env.env_method('set_gait_level', self.level)
        self.logger.record('protected/gait_level', self.level)

    def _eval(self, name, zp, vp):
        lv = 0.0 if name == 'baseline' else self.level
        pol = str(self.baseline) if name == 'baseline' else (str(zp), str(vp))
        return evaluate(self.pool, pol, gait_spec(lv, self.gft), self.seeds)

    def _checkpoint(self, mark):
        import csv
        from blue_bot_rl.training import aggregate_curriculum
        name = f'checkpoint_{mark // 1000}k'
        zp, vp = self.ckdir / f'{name}.zip', self.ckdir / f'{name}_vecnormalize.pkl'
        if zp.exists():
            print(f'[{name}] exists - not overwritten, skipped', flush=True)
            return
        self.model.save(zp)
        self.model.get_vec_normalize_env().save(str(vp))
        states = self.training_env.env_method('curriculum_state')
        (self.ckdir / f'{name}_curriculum.json').write_text(json.dumps(aggregate_curriculum(states), indent=1) + '\n')
        (self.ckdir / f'{name}_config.json').write_text(json.dumps(self.train_cfg_d, indent=1, default=str) + '\n')
        level_used = self.level
        r = self._eval(name, zp, vp)
        chk = check_gait(r, self.base)
        (self.ckdir / f'{name}_protected_eval.json').write_text(json.dumps({'results': r, **chk, 'gait_level': level_used,
                                                                            'gait_spec': gait_spec(level_used, self.gft)}, indent=1, default=float) + '\n')
        if chk['eligible']:
            self.fails, self.level = 0, min(self.level + self.step_, self.level_max)
        else:
            self.fails, self.level = self.fails + 1, max(self.level - self.step_, 0.0)
        self._broadcast()
        c, bc, sp, bs = r['core_randomized_1.0'], self.base['core_randomized_1.0'], r['speed_randomized'], self.base['speed_randomized']
        self.logger.record('protected/pass', float(chk['eligible']))
        for k in ('success', 'unsafe', 'forward_m', 'clear_mm'):
            self.logger.record(f'protected/core_{k}', c[k])
        self.logger.record('protected/stride_mm', sp['stride_mm'])
        row = {'checkpoint': name, 'new_steps': mark, 'total_steps': int(self.num_timesteps), 'path': str(zp),
               'gait_level_used': level_used, 'gait_level_next': self.level, 'protected_pass': chk['eligible'],
               'protected_score': c['success'] - 2 * c['unsafe'], 'failures': ' | '.join(chk['failures']),
               'core_success': c['success'], 'core_unsafe': c['unsafe'], 'core_forward_m': c['forward_m'], 'core_clear_mm': c['clear_mm'],
               'v2_core_success': bc['success'], 'v2_core_unsafe': bc['unsafe'], 'stride_mm': sp['stride_mm'], 'v2_stride_mm': bs['stride_mm'],
               'steps_per_s': sp['alt_per_s_raw'], 'v2_steps_per_s': bs['alt_per_s_raw'], 'slip_per_forward': sp['slip_per_forward'],
               'swing_s': sp['swing_s'], 'v2_swing_s': bs['swing_s']}
        new_file = not self.csv_path.exists()
        with open(self.csv_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                w.writeheader()
            w.writerow(row)
        print(f'[{name}] PROTECTED {"PASS" if chk["eligible"] else "FAIL"} (gait level {level_used:.3f} -> {self.level:.3f}): 1 m success '
              f'{c["success"]:.2f} (V2 {bc["success"]:.2f}), unsafe {c["unsafe"]:.2f} (V2 {bc["unsafe"]:.2f}); stride {sp["stride_mm"]:.1f} mm '
              f'(V2 {bs["stride_mm"]:.1f}), steps/s {sp["alt_per_s_raw"]:.2f} (V2 {bs["alt_per_s_raw"]:.2f})'
              + ('' if chk['eligible'] else '\n    failures: ' + '; '.join(chk['failures'])), flush=True)
        if self.fails >= self.max_fails:
            self.stop = True
            msg = f'{self.fails} consecutive protected-gate failures at {name}: the gait change is destroying Goal V2 - training STOPPED.'
            (self.run_dir / 'STOPPED.json').write_text(json.dumps({'checkpoint': name, 'reason': msg, 'failures': chk['failures']}, indent=1) + '\n')
            print('[protected gate] ' + msg, flush=True)
