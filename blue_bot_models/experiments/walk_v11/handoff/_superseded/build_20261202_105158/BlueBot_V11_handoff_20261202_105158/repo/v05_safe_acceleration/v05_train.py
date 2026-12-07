#!/usr/bin/env python3
"""V05 Safe Acceleration - one training arm (SIMULATION ONLY; the user runs it, never started automatically).

    .venv/bin/python v05_safe_acceleration/v05_train.py --arm A_cons --run-dir runs_v2/v05_A_cons
    .venv/bin/python v05_safe_acceleration/v05_train.py --arm A_cons --run-dir /tmp/x --dry-run   # builds, stops BEFORE learn

BOTH ARMS start from V04-A 500K (runs_v2/v04_A_v2/checkpoints/checkpoint_500k{.zip,_vecnormalize.pkl,_curriculum.json,
_config.json}) - its weights, its own VecNormalize statistics (updated during training, as in V04), its curriculum state
and its saved V04 config (Goal V2 gait, V04 objective, all randomization, all stops). Same PPO (V04's conservative
settings: lr 3e-5, clip 0.1, target KL 0.01, 5 epochs, 10 envs x 2048, batch 4096, the checkpoint's own std 0.08,
40,960-step critic warm-up), same 500k budget, checkpoints every 50k (+ VecNormalize, curriculum, config). The pace /
in-place terms ramp 0 -> 1 over the first 100k new steps in both arms. The arms differ ONLY in the speed curriculum and in
how tightly it is monitored:

  A_cons  CONSERVATIVE   cap 0.05 for 50k (V04-A's own walk while the critic adapts), then linear to 0.065 m/s at 300k,
                         held to 500k. Target 0.065 = +30 %: the speed V04-A already walks at by itself (cruise 0.055-0.067
                         m/s zero-shot, tracking ratio 1.03 at a 0.065 command, no safety change, results/diag_speed.json).
                         Guard: V04-style margins.
  B_fast  HIGHER SPEED   cap 0.05 for 50k, then toward 0.08 m/s (+60 %) over 300k ADVANCING steps: the cap only advances
                         while the last development checkpoint is HEALTHY (a WARN or BAD checkpoint freezes it until a
                         healthy one), so the transition is never pushed through a degradation. Target 0.08: zero-shot
                         V04-A loses speed tracking there (ratio 0.92) and late failures start to rise (+0.03, n.s.; Goal V2
                         +0.09, significant); 0.10 m/s degraded clearly (+0.09 unsafe, late 0.14 -> 0.23, ratio 0.83) and is
                         excluded. Guard: tighter margins, 8 seeds per cell instead of 6, actuator limits, PPO KL 0.04.

DEVELOPMENT EVALUATION at every checkpoint on V05_DEV seeds (new; V04's locked V04_FINAL seeds are never used): the
candidate at the ORIGINAL target (0.05, 13 cells) and at the arm's target (12 goal cells); V04-A 500K and Goal V2 at both
targets on the same seeds, evaluated once. A checkpoint is BAD when (A margin / B margin):
  unsafe at 0.05            > V04-A at 0.05 + 0.10 / 0.07
  unsafe at the target      > V04-A at 0.05 (goal cells) + 0.12 / 0.08      (the faster robot vs today's robot)
  stiff/slow servo cells    > V04-A at 0.05 + 0.20 / 0.15                   (stiff_slow + stiff_only + slow_only)
  hard landings / touchdown > V04-A at 0.05 + 0.020 / 0.010 (either target)
  3 BW stops / episode      > V04-A at 0.05 + 0.04 / 0.02 (either target)
  forward at 0.05           < 0.8 x V04-A                                   (decreased forward progress)
  cadence (either target)   < 0.7 x V04-A                                   (refusing to walk / shuffling)
  cruise speed at target    < 0.9 x V04-A's cruise at 0.05                  (speed regressed)
  actuators at the target   torque-clipped samples > 1.0 % / 0.5 %, or p99 peak joint speed > 92 % / 88 % of no-load
                            (V04-A: 0 % and 76 %)
  any NaN metric
B only: WARN when any safety / impact / actuator condition exceeds HALF its margin -> the speed cap freezes.
Two consecutive BAD checkpoints or a PPO-health failure stop the run. Selection and the gate: v05_post.py.
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PATHS = [str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'startup_stability_exp'), str(ROOT / 'ss10m_exp'),
         str(ROOT / 'v03_balance_juan'), str(ROOT / 'v04_impact_robust'), str(HERE)]
for p in PATHS:
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['PYTHONPATH'] = os.pathsep.join(PATHS + [os.environ.get('PYTHONPATH', '')])

import numpy as np  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

PARENT = ROOT / 'runs_v2' / 'v04_A_v2' / 'checkpoints' / 'checkpoint_500k'
BASE_V = 0.05
PACE_RAMP = 100_000
ARMS = {
    'A_cons': {'target': 0.065, 'hold': 50_000, 'ramp': 250_000, 'gated': False, 'dev_n': 6, 'kl_max': 0.08,
               'guard': dict(unsafe_base=0.10, unsafe_tgt=0.12, stiffslow=0.20, hard=0.020, broke=0.04, forward_frac=0.8, cadence_frac=0.7,
                             cruise_frac=0.9, sat=0.010, speed_p99=0.92)},
    'B_fast': {'target': 0.080, 'hold': 50_000, 'ramp': 300_000, 'gated': True, 'dev_n': 8, 'kl_max': 0.04,
               'guard': dict(unsafe_base=0.07, unsafe_tgt=0.08, stiffslow=0.15, hard=0.010, broke=0.02, forward_frac=0.8, cadence_frac=0.7,
                             cruise_frac=0.9, sat=0.005, speed_p99=0.88)},
}
PROTECTED = ('walk_v2_goal2_5m', 'juan_50m_measured', 'walk_ji_juan_ref_pilot', 'walk_ji_measured_pilot', 'ss10m_juan500k',
             'v03_att_j500_pilot', 'v03_att_v2_pilot', 'v03_base_j500_pilot', 'v04_A_v2', 'v04_B_j500')
KEY = ('unsafe_all', 'unsafe_goal', 'unsafe_stiff_slow', 'unsafe_early', 'unsafe_late', 'broke_rate', 'hard25_per_td', 'forward_m',
       'cadence_steps_s', 'cruise_mps', 'sat_frac', 'speed_ratio_p99')


def source_files():
    return (Path(str(PARENT) + '.zip'), Path(str(PARENT) + '_vecnormalize.pkl'), Path(str(PARENT) + '_curriculum.json'),
            Path(str(PARENT) + '_config.json'))


def v05_config(arm):
    from v05_env import make_v05
    cfg_d = json.loads(source_files()[3].read_text())
    return make_v05(cfg_d, ARMS[arm]['target'])


def stiffslow(s):
    return float(np.mean([s['unsafe_stiff_slow'], s['unsafe_stiff_only'], s['unsafe_slow_only']]))


def guard_decision(arm, cb, ct, pb, prev_bad):
    """cb / ct: candidate at 0.05 / at the target; pb: V04-A at 0.05 (same seeds). -> (bad, warn, why, stop)."""
    G = ARMS[arm]['guard']
    why, warn = [], []
    if any(not np.isfinite(x.get(k, float('nan'))) for x in (cb, ct) for k in KEY if not (x is ct and k == 'unsafe_all')):
        why.append('NaN metric')

    def lim(name, val, ref, margin, worse='above'):
        over = (val - ref) if worse == 'above' else (ref - val)
        if over > margin:
            why.append(f'{name} {val:.3f} vs V04-A {ref:.3f} (margin {margin})')
        elif over > 0.5 * margin:
            warn.append(f'{name} {val:.3f} vs V04-A {ref:.3f} (> half margin)')
    lim('unsafe@0.05', cb['unsafe_all'], pb['unsafe_all'], G['unsafe_base'])
    lim('unsafe@target', ct['unsafe_goal'], pb['unsafe_goal'], G['unsafe_tgt'])
    lim('stiff/slow@target', stiffslow(ct), stiffslow(pb), G['stiffslow'])
    lim('hard/td', max(cb['hard25_per_td'], ct['hard25_per_td']), pb['hard25_per_td'], G['hard'])
    lim('broke', max(cb['broke_rate'], ct['broke_rate']), pb['broke_rate'], G['broke'])
    # actuators: BAD above the absolute limit, WARN above half-way between V04-A's level and that limit
    lim('torque-clipped@target', ct['sat_frac'], pb['sat_frac'], max(G['sat'] - pb['sat_frac'], 1e-9))
    lim('joint speed p99@target', ct['speed_ratio_p99'], pb['speed_ratio_p99'], max(G['speed_p99'] - pb['speed_ratio_p99'], 1e-9))
    if cb['forward_m'] < G['forward_frac'] * pb['forward_m']:
        why.append(f"forward@0.05 {cb['forward_m']:.2f} < {G['forward_frac']} x V04-A {pb['forward_m']:.2f}")
    for nm, x in (('0.05', cb), ('target', ct)):
        if x['cadence_steps_s'] < G['cadence_frac'] * pb['cadence_steps_s']:
            why.append(f"cadence@{nm} {x['cadence_steps_s']:.2f} < {G['cadence_frac']} x V04-A {pb['cadence_steps_s']:.2f} (refusing to walk?)")
    if ct['cruise_mps'] < G['cruise_frac'] * pb['cruise_mps']:
        why.append(f"cruise@target {ct['cruise_mps']:.3f} < {G['cruise_frac']} x V04-A cruise {pb['cruise_mps']:.3f} m/s")
    bad = bool(why)
    return bad, bool(warn) and not bad, why, warn, bad and prev_bad


class V05Schedule(BaseCallback):
    def __init__(self, run_dir, cfg_d, arm, every=50_000, workers=8, guard=True, dev_n=None):
        super().__init__()
        A = ARMS[arm]
        self.dir, self.cfg_d, self.arm, self.every, self.workers, self.guard_on = Path(run_dir), cfg_d, arm, int(every), workers, guard
        self.dev_n = dev_n or A['dev_n']
        self.target, self.hold, self.ramp, self.gated = A['target'], A['hold'], A['ramp'], A['gated']
        self.health, self.stop, self.origin, self.next_ck, self.pool, self.base, self.prev_bad = None, None, None, None, None, None, False
        self.gate_open, self.adv, self.last_n = True, 0, 0
        self.state = {'arm': arm, 'target': self.target, 'checkpoints': [], 'guard': [], 'best_dev': None}
        self.cap = BASE_V
        self.pace = 0.0

    def new_steps(self):
        return int(self.num_timesteps) - self.origin

    def _push(self):
        n = self.new_steps()
        if n > self.hold and (self.gate_open or not self.gated):
            self.adv += n - max(self.last_n, self.hold)
        self.last_n = n
        self.cap = BASE_V + (self.target - BASE_V) * min(1.0, self.adv / self.ramp)
        self.pace = min(1.0, n / PACE_RAMP)
        self.training_env.env_method('set_ss_state', {'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': self.pace})
        self.training_env.env_method('set_v04_level', 1.0)
        self.training_env.env_method('set_speed_cap', self.cap)
        self.logger.record('v05/speed_cap', self.cap)
        self.logger.record('v05/pace_level', self.pace)
        self.logger.record('v05/gate_open', float(self.gate_open))

    def _on_training_start(self):
        self.origin = int(self.num_timesteps)
        self.next_ck = self.every
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        self._push()

    def _on_rollout_end(self):
        self._push()

    def _save(self):
        stem = self.dir / 'checkpoints' / f'checkpoint_{self.new_steps() // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_curriculum.json').write_text(json.dumps(self.training_env.env_method('curriculum_state')[0], indent=1))
        Path(str(stem) + '_config.json').write_text(json.dumps(self.cfg_d, indent=1))
        self.state['checkpoints'].append({'name': stem.name, 'new_steps': self.new_steps(), 'speed_cap': self.cap, 'pace_level': self.pace,
                                          'gate_open': self.gate_open, 'time': time.time()})
        return stem

    def _guard(self, stem):
        import v05_eval as V
        if self.pool is None:
            self.pool = mp.get_context('spawn').Pool(self.workers)
        tb, tt = V.tkey(BASE_V), V.tkey(self.target)
        pols = {'cand': ((str(stem) + '.zip', str(stem) + '_vecnormalize.pkl'), 'v2')}
        if self.base is None:
            pols.update({'v04a_500k': ((str(PARENT) + '.zip', str(PARENT) + '_vecnormalize.pkl'), 'v2'), 'goal_v2': V.W.BASELINES['goal_v2'][:2]})
        S = V.summarize(V.evaluate(pols, V.seed_set('V05_DEV', self.dev_n), self.pool, targets=(BASE_V, self.target)))
        if self.base is None:
            self.base = {t: {k: S[t][k] for k in ('v04a_500k', 'goal_v2')} for t in (tb, tt)}
            (self.dir / 'baselines_dev.json').write_text(json.dumps({t: {k: {x: y for x, y in v.items() if x != 'cells'} for k, v in d.items()}
                                                                      for t, d in self.base.items()}, indent=1, default=float))
        cb, ct, pb = S[tb]['cand'], S[tt]['cand'], self.base[tb]['v04a_500k']
        bad, warn, why, warns, stop = guard_decision(self.arm, cb, ct, pb, self.prev_bad)
        self.prev_bad = bad
        if self.gated:
            self.gate_open = not (bad or warn)
        score = V.v05_score(cb, ct)
        row = {'checkpoint': stem.name, 'new_steps': self.new_steps(), 'speed_cap': self.cap, 'pace_level': self.pace, 'score': score, 'bad': bad, 'warn': warn,
               'gate_open_next': self.gate_open, **{f'b_{k}': v for k, v in cb.items() if k != 'cells'}, **{f't_{k}': v for k, v in ct.items() if k != 'cells'}}
        path = self.dir / 'metrics.csv'
        new = not path.exists()
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.state['guard'].append({'checkpoint': stem.name, 'bad': bad, 'warn': warn, 'why': why, 'warnings': warns, 'speed_cap': self.cap})
        if not bad and (self.state['best_dev'] is None or score > self.state['best_dev']['score']):
            self.state['best_dev'] = {'checkpoint': stem.name, 'score': score, 'new_steps': self.new_steps()}
        p_t, g_b = self.base[tt]['v04a_500k'], self.base[tb]['goal_v2']
        print(f"[V05 dev] {self.arm} {stem.name} cap {self.cap:.3f}: @0.05 unsafe {cb['unsafe_all']:.3f} (V04-A {pb['unsafe_all']:.3f}, V2 {g_b['unsafe_all']:.3f}) "
              f"| @{tt} unsafe {ct['unsafe_goal']:.3f} (V04-A@{tt} {p_t['unsafe_goal']:.3f}, V04-A@0.05 {pb['unsafe_goal']:.3f}); stiff/slow {stiffslow(ct):.2f} "
              f"(V04-A {stiffslow(pb):.2f}); broke {max(cb['broke_rate'], ct['broke_rate']):.3f}; hard/td {ct['hard25_per_td']:.4f} (V04-A {pb['hard25_per_td']:.4f}); "
              f"cruise {ct['cruise_mps']:.3f} m/s (V04-A {pb['cruise_mps']:.3f}); 1 m {ct['reached_1m']:.2f} in {ct['time_to_1m_s']:.1f} s "
              f"(V04-A {pb['reached_1m']:.2f} in {pb['time_to_1m_s']:.1f} s); joint speed p99 {ct['speed_ratio_p99']:.2f}; score {score:.2f}"
              + (f"  BAD: {'; '.join(why)}" if bad else '') + (f"  WARN (cap frozen): {'; '.join(warns)}" if warn and self.gated else ''), flush=True)
        if stop:
            self.stop = 'guard (2 consecutive BAD): ' + '; '.join(why)

    def _write(self):
        self.state.update({'stopped': self.stop, 'new_steps': self.new_steps() if self.origin is not None else 0, 'speed_cap': self.cap,
                           'advancing_steps': self.adv, 'updated': time.time()})
        (self.dir / 'v05_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop = self.health.reason
        if not self.stop and self.new_steps() >= self.next_ck:
            self.next_ck += self.every
            stem = self._save()
            if self.guard_on:
                self._guard(stem)
            self._write()
        if self.stop:
            print(f'[V05] STOPPING: {self.stop}', flush=True)
            self._write()
            return False
        return True

    def _on_training_end(self):
        self._write()
        if self.pool is not None:
            self.pool.close(); self.pool.join(); self.pool = None


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        from v05_env import V05Env
        env = Monitor(V05Env(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def build(a, run_dir, n_envs, vec_cls):
    """-> (model, venv, cfg_d, info, v4). Shared by training, --dry-run and the preflight (identical construction)."""
    import importlib.util
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    cfg_d = v05_config(a.arm)
    mz, vz, cz, _ = source_files()
    for f in source_files():
        if not f.exists():
            raise SystemExit(f'missing {f}')
    ppo = {'learning_rate': a.lr, 'clip_range': a.clip_range, 'target_kl': a.target_kl, 'n_epochs': a.n_epochs,
           'n_steps': max(1, a.rollout // n_envs), 'batch_size': a.batch_size}
    venv_raw = vec_cls([make_env(cfg_d, i, a.seed) for i in range(n_envs)])
    venv = VecNormalize.load(str(vz), venv_raw)
    model = PPO.load(str(mz), env=venv, device='cpu', tensorboard_log=str(run_dir) if run_dir else None, custom_objects=ppo)
    venv.training = True
    std0 = np.exp(model.policy.log_std.detach().numpy())
    if a.init_std is not None:
        model.policy.log_std.data.fill_(math.log(a.init_std))
    cur = json.loads(cz.read_text())
    venv.env_method('set_curriculum_state', cur)
    venv.env_method('set_speed_cap', BASE_V)
    venv.env_method('set_ss_state', {'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 0.0})
    venv.env_method('set_v04_level', 1.0)
    spec = importlib.util.spec_from_file_location('v4_train', ROOT / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v4)
    A = ARMS[a.arm]
    info = {'experiment': 'V05 Safe Acceleration', 'version': 'V05-1', 'arm': a.arm, 'init': 'v04_a_500k', 'reference': 'v2', 'eval_ref': 'v2',
            'source': str(mz), 'source_vecnormalize': str(vz), 'source_curriculum': str(cz), 'source_config': str(source_files()[3]),
            'source_total_timesteps': int(model.num_timesteps), 'ppo': ppo, 'policy_std_source': [float(x) for x in std0],
            'init_std': a.init_std, 'critic_warmup': a.critic_warmup, 'timesteps': a.timesteps, 'ckpt_every': a.ckpt_every,
            'target_mps': A['target'], 'speed_hold': A['hold'], 'speed_ramp': A['ramp'], 'gated': A['gated'], 'dev_n': a.dev_n or A['dev_n'],
            'kl_max': A['kl_max'], 'pace_ramp': PACE_RAMP, 'guard': A['guard'], 'v05': cfg_d['robust']['v05'], 'v04': cfg_d['robust']['v04'],
            'obs_dim': int(model.observation_space.shape[0]), 'actor_obs_dim': int(model.policy_kwargs['actor_obs_dim']), 'simulation_only': True}
    return model, venv, cfg_d, info, v4


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=sorted(ARMS), required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--timesteps', type=int, default=500_000)
    p.add_argument('--ckpt-every', type=int, default=50_000)
    p.add_argument('--dev-n', type=int, default=None)
    p.add_argument('--n-envs', type=int, default=10)
    p.add_argument('--rollout', type=int, default=20480)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.01)
    p.add_argument('--n-epochs', type=int, default=5)
    p.add_argument('--init-std', type=float, default=None, help="default: keep the checkpoint's own std (0.08)")
    p.add_argument('--critic-warmup', type=int, default=40960)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dry-run', action='store_true', help='build everything, check, and stop BEFORE model.learn (no training)')
    return p


def check_args(a):
    if a.lr > 3e-5 or a.clip_range > 0.1 or a.target_kl > 0.01 or (a.init_std is not None and not 0 < a.init_std <= 0.10):
        raise SystemExit('conservative PPO only: lr <= 3e-5, clip <= 0.1, target KL <= 0.01, 0 < init std <= 0.10')
    if not 50_000 <= a.timesteps <= 1_000_000:
        raise SystemExit('V05 arms are limited to 50k .. 1,000,000 new steps')
    run_dir = Path(a.run_dir).resolve()
    if any(run_dir == ROOT / 'runs_v2' / n or (ROOT / 'runs_v2' / n) in run_dir.parents for n in PROTECTED):
        raise SystemExit(f'{run_dir} is a protected run directory')
    return run_dir


def dry_run(a):
    """no PPO update, nothing written: builds the real envs / policy / normalizer and checks them."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    model, venv, cfg_d, info, v4 = build(a, None, 2, DummyVecEnv)
    e = venv.envs[0].unwrapped
    mz = source_files()[0]
    parent = PPO.load(str(mz), device='cpu')
    venv.training = False
    obs = venv.reset()
    fin, max_diff, costs = True, 0.0, []
    for _ in range(120):
        act, _ = model.predict(obs, deterministic=True)
        pa, _ = parent.predict(obs, deterministic=True)
        max_diff = max(max_diff, float(np.abs(act - pa).max()))
        obs, _, _, infos = venv.step(act)
        fin &= bool(np.all(np.isfinite(obs)))
        costs += [i.get('v04/cost', float('nan')) for i in infos]
    v_at_base = e.ctrl.g['v_max'] if hasattr(e.ctrl, 'g') else None
    venv.env_method('set_speed_cap', ARMS[a.arm]['target'])
    vs = []
    for _ in range(40):
        e.reset()
        if e.mode == 'goal':
            vs.append(float(e.ctrl.g['v_max']))
    parent_cfg = json.loads(source_files()[3].read_text())
    checks = {'obs_space_match': model.observation_space.shape == venv.observation_space.shape == venv.obs_rms.mean.shape == (137,),
              'action_dim': int(model.action_space.shape[0]), 'env_class': type(e).__name__, 'reference': type(e.reference).__name__,
              'crouch_m': e.reference.p.crouch_m, 'actor_obs_dim': int(model.policy_kwargs['actor_obs_dim']),
              'deterministic_action_equals_parent': max_diff, 'v04_cost_finite': bool(np.all(np.isfinite(costs))),
              'v04_config_identical_to_parent': cfg_d['robust']['v04'] == parent_cfg['robust']['v04'],
              'config_identical_except_v05': {k: v for k, v in cfg_d['robust'].items() if k != 'v05'} == parent_cfg['robust']
                                             and {k: v for k, v in cfg_d.items() if k != 'robust'} == {k: v for k, v in parent_cfg.items() if k != 'robust'},
              'v_max_at_cap_0.05': v_at_base, 'v_ep_at_full_cap_min_max': [min(vs), max(vs)] if vs else None,
              'share_at_base_at_full_cap': float(np.mean([abs(v - BASE_V) < 1e-12 for v in vs])) if vs else None,
              'policy_std': info['policy_std_source'], 'finite_120_steps': fin}
    ok = (checks['obs_space_match'] and fin and checks['reference'] == 'SteppingReference' and checks['action_dim'] == 8 and checks['actor_obs_dim'] == 106
          and max_diff < 1e-6 and checks['v04_cost_finite'] and checks['v04_config_identical_to_parent'] and checks['config_identical_except_v05']
          and abs(checks['crouch_m'] - parent_cfg['robust']['v04']['v2_crouch_m']) < 1e-12
          and (v_at_base is None or abs(v_at_base - BASE_V) < 1e-12) and vs and BASE_V - 1e-12 <= min(vs) and max(vs) <= ARMS[a.arm]['target'] + 1e-12)
    venv.close()
    print('DRY RUN (no PPO update, nothing written):\n' + json.dumps({'info': info, 'checks': checks}, indent=1, default=str))
    print('DRY RUN OK' if ok else 'DRY RUN FAILED')
    return ok


def main():
    a = parser().parse_args()
    run_dir = check_args(a)
    if a.dry_run:
        sys.exit(0 if dry_run(a) else 1)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f'{run_dir} exists and is not empty (nothing is overwritten)')
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from blue_bot_rl.training import save_curriculum
    from blue_bot_rl.v2.callbacks_goal31 import CriticWarmup
    from blue_bot_rl.v2.callbacks_v2 import V2Stats
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    model, venv, cfg_d, info, v4 = build(a, run_dir, a.n_envs, SubprocVecEnv)
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'command_{stamp}.json').write_text(json.dumps({'argv': sys.argv, 'cwd': os.getcwd(), 'pid': os.getpid()}, indent=2))
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({**info, 'started': stamp, 'pid': os.getpid()}, indent=2, default=str) + '\n')
    sched = V05Schedule(run_dir, cfg_d, a.arm, every=a.ckpt_every, dev_n=a.dev_n)
    sched.health = v4.PPOHealth(model, run_dir, kl_max=ARMS[a.arm]['kl_max'])
    print(f"V05 {a.arm}: {info['source']} -> {run_dir}; {a.timesteps:,} new steps; target {info['target_mps']} m/s; gated {info['gated']}", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=a.timesteps, callback=[V2Stats(run_dir), CriticWarmup(a.critic_warmup), sched], reset_num_timesteps=False)
    finally:
        model.save(run_dir / 'final_model', exclude=['train'])
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        try:
            save_curriculum(venv, run_dir)
        except Exception as e:                   # noqa: BLE001
            print(f'WARNING: curriculum not saved ({e})', flush=True)
        try:
            venv.close()
        except Exception:                        # noqa: BLE001
            pass
        sched._write()
        done = {'stopped': sched.stop, 'new_steps': sched.new_steps() if sched.origin is not None else 0, 'hours': (time.time() - t0) / 3600,
                'final_speed_cap': sched.cap, 'best_dev': sched.state['best_dev']}
        (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
        print(f'saved {run_dir}; ' + (f'STOPPED: {sched.stop}' if sched.stop else 'budget finished') + f'; {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
