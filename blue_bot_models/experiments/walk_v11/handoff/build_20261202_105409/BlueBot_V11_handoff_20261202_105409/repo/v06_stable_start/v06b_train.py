#!/usr/bin/env python3
"""V06-B Progressive Speed (SIMULATION ONLY; PREPARED). Refuses to train unless V06-A passed its locked-final gate
(v06_stable_start/results/V06A_PASSED.json, written only by v06_post.py on PASS).

    .venv/bin/python v06_stable_start/v06b_train.py --run-dir runs_v2/v06_B_speed
    .venv/bin/python v06_stable_start/v06b_train.py --run-dir /tmp/x --dry-run [--module <correction .zip>]   # no training

Learner: the cruising policy, from V05-A 450K (weights, frozen VecNormalize statistics, curriculum); the promoted V06-A
startup correction is frozen inside the env (v06b_env). PPO = V05's conservative settings (lr 3e-5, clip 0.1, target KL
0.01, 5 epochs, 10 envs x 2048, batch 4096, the checkpoint's own std 0.08, 40,960-step critic warm-up).

STAGES (speed cap = the goal controller's v_max; stride grows with it at a fixed cadence, as in V05):
  0.065 hold 50k (V06-A's own walk while the critic adapts)
  -> 0.070 (ramp 50k, then >= 100k at the target) -> 0.075 (same) -> 0.080 ONLY with --allow-080 and after 0.075 passed.
A stage PASSES when a development checkpoint at the stage target, taken >= 100k steps after the ramp ended, is neither BAD
nor WARN; only then does the cap move on. While the latest checkpoint is WARN or BAD the cap is frozen. A stage that has
not passed within 250k steps of its start ends the run (the last passed stage is kept). Two consecutive BAD checkpoints
or PPO instability stop the run.
DEVELOPMENT EVALUATION (V06B_DEV seeds, new): robot protocol 8 s and legacy protocol 32 s at the CURRENT cap, vs V06-A at
0.065 (today's promoted robot) on the same seeds. BAD (margin; WARN at half):
  legacy / robot unsafe +0.07    stiff/slow +0.15     hard landings / td +0.010     3 BW stops +0.02    late failures +0.05
  startup surge +10 mm  forward pitch peak +1.5 deg   pitch-rate peak +10 dps   roll +1.0 deg   startup stops +0.04
  pitch / roll oscillations +0.5   first-step success -0.08   stall +0.05
  torque-clipped samples > 0.5 %, p99 joint speed > 88 % of no-load   cruise < 0.9 x the current cap   any NaN
Selection / locked final / gate: v06_post.py --mode B.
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
sys.path.insert(0, str(HERE))
import v06_train as TA  # noqa: E402  (paths, PARENT, push helpers)
import numpy as np  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402

ROOT = HERE.parent
PASSED = HERE / 'results' / 'V06A_PASSED.json'
STAGES = (0.070, 0.075, 0.080)
HOLD0, RAMP, MIN_AT, STAGE_MAX = 50_000, 50_000, 100_000, 250_000
GUARD = dict(unsafe=0.07, stiffslow=0.15, hard=0.010, broke=0.02, late=0.05, surge=10.0, pitch=1.5, rate=10.0, roll=1.0, stop2s=0.04,
             osc=0.5, first_step=0.08, stall=0.05, sat=0.005, speed_p99=0.88, cruise_frac=0.9)
KL_MAX = 0.04


def guard_b(st, lg, bs, bl, cap, prev_bad):
    G, why, warn = GUARD, [], []
    if any(not np.isfinite(x.get(k, np.nan)) for x in (st, lg) for k in ('unsafe_goal', 'hard25_per_td', 'forward_m', 'cruise_mps')):
        why.append('NaN metric')

    def lim(name, val, ref, margin, worse='above'):
        over = (val - ref) if worse == 'above' else (ref - val)
        if over > margin:
            why.append(f'{name} {val:.3f} vs V06-A {ref:.3f} (margin {margin})')
        elif over > 0.5 * margin:
            warn.append(f'{name} {val:.3f} vs V06-A {ref:.3f} (> half margin)')
    lim('legacy unsafe', lg['unsafe_goal'], bl['unsafe_goal'], G['unsafe'])
    lim('robot unsafe 8s', st['unsafe_goal'], bs['unsafe_goal'], G['unsafe'])
    lim('stiff/slow', lg['unsafe_stiffslow3'], bl['unsafe_stiffslow3'], G['stiffslow'])
    lim('hard/td', max(st['hard25_per_td'], lg['hard25_per_td']), max(bs['hard25_per_td'], bl['hard25_per_td']), G['hard'])
    lim('3BW stops', max(st['broke_rate'], lg['broke_rate']), max(bs['broke_rate'], bl['broke_rate']), G['broke'])
    lim('late failures', lg['unsafe_late'], bl['unsafe_late'], G['late'])
    lim('startup surge', st['st_surge_mm_06'], bs['st_surge_mm_06'], G['surge'])
    lim('startup pitch peak', st['st_pitch_max'], bs['st_pitch_max'], G['pitch'])
    lim('startup pitch rate', st['st_rate_p_peak'], bs['st_rate_p_peak'], G['rate'])
    lim('startup roll', st['st_roll_absmax'], bs['st_roll_absmax'], G['roll'])
    lim('startup stops', st['st_stop2s'], bs['st_stop2s'], G['stop2s'])
    lim('startup pitch oscillation', st['st_osc_p'], bs['st_osc_p'], G['osc'])
    lim('startup roll oscillation', st['st_osc_r'], bs['st_osc_r'], G['osc'])
    lim('first-step success', st['first_step_success'], bs['first_step_success'], G['first_step'], worse='below')
    lim('stall', st['stall'], bs['stall'], G['stall'])
    lim('torque-clipped', lg['sat_frac'], bl['sat_frac'], max(G['sat'] - bl['sat_frac'], 1e-9))
    lim('joint speed p99', lg['speed_ratio_p99'], bl['speed_ratio_p99'], max(G['speed_p99'] - bl['speed_ratio_p99'], 1e-9))
    if lg['cruise_mps'] < G['cruise_frac'] * cap:
        why.append(f"cruise {lg['cruise_mps']:.3f} < {G['cruise_frac']} x cap {cap:.3f}")
    bad = bool(why)
    return bad, bool(warn) and not bad, why, warn, bad and prev_bad


class V06BSchedule(BaseCallback):
    def __init__(self, run_dir, cfg_d, module_spec, allow_080=False, every=50_000, workers=8, dev=None):
        super().__init__()
        self.dir, self.cfg_d, self.spec, self.every, self.workers = Path(run_dir), cfg_d, module_spec, int(every), workers
        self.stages = [v for v in STAGES if v < 0.0799 or allow_080]
        self.dev = {**TA.DEV, **(dev or {})}
        self.health, self.stop, self.origin, self.next_ck, self.pool, self.base, self.prev_bad = None, None, None, None, None, None, False
        self.stage_i, self.stage_start, self.prev_v, self.cap, self.healthy = -1, 0, 0.065, 0.065, True
        self.state = {'checkpoints': [], 'guard': [], 'stages_passed': [], 'best_by_stage': {}}

    def new_steps(self):
        return int(self.num_timesteps) - self.origin

    def _target(self):
        return self.stages[self.stage_i] if self.stage_i >= 0 else 0.065

    def _push(self):
        n = self.new_steps()
        if self.stage_i < 0 and n >= HOLD0:
            self.stage_i, self.stage_start, self.prev_v = 0, n, 0.065
        if self.stage_i >= 0 and self.healthy:
            f = min(1.0, (n - self.stage_start) / RAMP)
            self.cap = self.prev_v + (self._target() - self.prev_v) * f
        self.training_env.env_method('set_speed_cap', self.cap)
        self.logger.record('v06b/speed_cap', self.cap)
        self.logger.record('v06b/stage_target', self._target())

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
        Path(str(stem) + '_config.json').write_text(json.dumps(self.cfg_d, indent=1))
        Path(str(stem) + '_curriculum.json').write_text(json.dumps(self.training_env.env_method('curriculum_state')[0], indent=1))
        Path(str(stem) + '_v06b.json').write_text(json.dumps({'stage_v': round(self.cap, 4), 'stage_target': self._target(), 'module': self.spec[1],
                                                              'new_steps': self.new_steps()}, indent=1))
        self.state['checkpoints'].append({'name': stem.name, 'new_steps': self.new_steps(), 'cap': self.cap, 'stage_target': self._target()})
        return stem

    def _guard(self, stem):
        import v06_eval as VV
        if self.pool is None:
            self.pool = mp.get_context('spawn').Pool(self.workers)
        sr = VV.seed_set('V06B_DEV', self.dev['robot_n'], VV.GOAL_CELLS)
        sl = VV.seed_set('V06B_DEV', self.dev['legacy_n'], VV.GOAL_CELLS, offset=500)
        cand = ('v06', self.spec[1], str(stem) + '.zip', str(stem) + '_vecnormalize.pkl') + tuple(self.spec[4:5])
        pols = {'cand': (cand, 'v2', self.cap)}
        if self.base is None:
            pols['v06a'] = (tuple(self.spec), 'v2', VV.OP_V)
        rr, _ = VV.standable_only(VV.evaluate(pols, sr, self.pool, start='robot', seconds_goal=self.dev['robot_s']))
        rl = VV.evaluate(pols, sl, self.pool, start='legacy')
        v_of = {n: p[2] for n, p in pols.items()}
        Sr, Sl = VV.summarize(rr, v_of), VV.summarize(rl, v_of)
        if self.base is None:
            self.base = {'robot': Sr['v06a'], 'legacy': Sl['v06a']}
            (self.dir / 'baselines_dev.json').write_text(json.dumps({k: {x: y for x, y in v.items() if x != 'cells'} for k, v in self.base.items()},
                                                                     indent=1, default=float))
        st, lg, bs, bl = Sr['cand'], Sl['cand'], self.base['robot'], self.base['legacy']
        bad, warn, why, warns, stop = guard_b(st, lg, bs, bl, self.cap, self.prev_bad)
        self.prev_bad, self.healthy = bad, not (bad or warn)
        n = self.new_steps()
        at_target = self.stage_i >= 0 and abs(self.cap - self._target()) < 1e-9 and n - self.stage_start >= RAMP + MIN_AT
        passed = at_target and self.healthy
        score = VV.dev_score(st, lg) + 3.0 * lg['cruise_mps'] / max(bl['cruise_mps'], 1e-6)
        key = f'{self._target():.3f}' if self.stage_i >= 0 else '0.065'
        if not bad and (key not in self.state['best_by_stage'] or score > self.state['best_by_stage'][key]['score']):
            self.state['best_by_stage'][key] = {'checkpoint': stem.name, 'score': score, 'cap': self.cap}
        row = {'checkpoint': stem.name, 'new_steps': n, 'cap': self.cap, 'stage_target': self._target(), 'score': score, 'bad': bad, 'warn': warn,
               'stage_passed': passed, **{f'r_{k}': v for k, v in st.items() if k != 'cells'}, **{f'l_{k}': v for k, v in lg.items() if k != 'cells'}}
        path = self.dir / 'metrics.csv'
        new = not path.exists()
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.state['guard'].append({'checkpoint': stem.name, 'bad': bad, 'warn': warn, 'why': why, 'warnings': warns, 'cap': self.cap})
        print(f"[V06B dev] {stem.name} cap {self.cap:.3f} (stage {self._target():.3f}): cruise {lg['cruise_mps']:.3f} (V06-A {bl['cruise_mps']:.3f}); "
              f"unsafe legacy {lg['unsafe_goal']:.3f} ({bl['unsafe_goal']:.3f}) robot {st['unsafe_goal']:.3f} ({bs['unsafe_goal']:.3f}); late {lg['unsafe_late']:.3f}; "
              f"hard/td {max(st['hard25_per_td'], lg['hard25_per_td']):.4f}; STARTUP surge {st['st_surge_mm_06']:.1f} ({bs['st_surge_mm_06']:.1f}) pitch "
              f"+{st['st_pitch_max']:.1f} ({bs['st_pitch_max']:.1f}) stops {st['st_stop2s']:.3f}; joint speed p99 {lg['speed_ratio_p99']:.2f}"
              + (f'  BAD: {"; ".join(why)}' if bad else '') + (f'  WARN (cap frozen): {"; ".join(warns)}' if warn else '')
              + ('  STAGE PASSED' if passed else ''), flush=True)
        if passed:
            self.state['stages_passed'].append({'v': self._target(), 'checkpoint': stem.name})
            if self.stage_i + 1 < len(self.stages):
                self.prev_v, self.stage_i, self.stage_start = self._target(), self.stage_i + 1, n
            else:
                self.stop = f'all stages passed (last {self._target():.3f} m/s)'
        elif self.stage_i >= 0 and n - self.stage_start > STAGE_MAX:
            self.stop = f'stage {self._target():.3f} m/s not passed within {STAGE_MAX // 1000}k steps (kept: {self.state["stages_passed"] or "none"})'
        if stop:
            self.stop = 'guard (2 consecutive BAD): ' + '; '.join(why)

    def _write(self):
        self.state.update({'stopped': self.stop, 'new_steps': self.new_steps() if self.origin is not None else 0, 'cap': self.cap, 'updated': time.time()})
        (self.dir / 'v06b_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop = self.health.reason
        if not self.stop and self.new_steps() >= self.next_ck:
            self.next_ck += self.every
            stem = self._save()
            self._guard(stem)
            self._write()
        if self.stop:
            print(f'[V06B] STOPPING: {self.stop}', flush=True)
            self._write()
            return False
        return True

    def _on_training_end(self):
        self._write()
        if self.pool is not None:
            self.pool.close(); self.pool.join(); self.pool = None


def make_env(cfg_d, module_zip, rank, seed, module_k=None):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        from v06b_env import V06BEnv
        env = Monitor(V06BEnv(cfg_d, module_zip, module_k=module_k))
        env.reset(seed=seed + rank)
        return env
    return _init


def build(a, run_dir, n_envs, vec_cls, module_zip, module_k=None):
    import importlib.util
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    mz, vz, cz, _ = TA.source_files()
    cfg_d = TA.v06_config()
    top = 0.080 if a.allow_080 else 0.075
    cfg_d['robust']['v05']['cap_max'] = top               # the V05 speed-cap ceiling (V05-A: 0.065); the schedule moves the cap
    cfg_d['robust']['v06b'] = {'stages': list(STAGES), 'allow_080': a.allow_080, 'module': str(module_zip), 'module_k': module_k, 'cap_max': top}
    venv_raw = vec_cls([make_env(cfg_d, str(module_zip), i, a.seed, module_k) for i in range(n_envs)])
    venv = VecNormalize.load(str(vz), venv_raw)
    venv.training = False                                 # frozen obs + reward statistics (the startup module needs them fixed)
    ppo = {'learning_rate': a.lr, 'clip_range': a.clip_range, 'target_kl': a.target_kl, 'n_epochs': a.n_epochs,
           'n_steps': max(1, a.rollout // n_envs), 'batch_size': a.batch_size}
    model = PPO.load(str(mz), env=venv, device='cpu', tensorboard_log=str(run_dir) if run_dir else None, custom_objects=ppo)
    TA.push_state(venv, 1.0)
    venv.env_method('set_speed_cap', 0.065)
    spec = importlib.util.spec_from_file_location('v4_train', ROOT / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v4)
    info = {'experiment': 'V06-B Progressive Speed', 'version': 'V06-B-1', 'learner': 'cruise policy from V05-A 450K', 'startup_module': str(module_zip),
            'ppo': ppo, 'stages': list(STAGES), 'allow_080': a.allow_080, 'hold0': HOLD0, 'ramp': RAMP, 'min_at_target': MIN_AT, 'stage_max': STAGE_MAX,
            'guard': GUARD, 'kl_max': KL_MAX, 'timesteps': a.timesteps, 'simulation_only': True}
    return model, venv, cfg_d, info, v4


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--timesteps', type=int, default=600_000)
    p.add_argument('--allow-080', action='store_true', help='also try 0.080 m/s after 0.070 and 0.075 passed')
    p.add_argument('--module', default=None, help='DRY RUN ONLY: a correction .zip to plumb in when V06-A has not passed')
    p.add_argument('--n-envs', type=int, default=10)
    p.add_argument('--rollout', type=int, default=20480)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.01)
    p.add_argument('--n-epochs', type=int, default=5)
    p.add_argument('--critic-warmup', type=int, default=40960)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dry-run', action='store_true')
    return p


def main():
    a = parser().parse_args()
    if a.lr > 3e-5 or a.clip_range > 0.1 or a.target_kl > 0.01:
        raise SystemExit('conservative PPO only: lr <= 3e-5, clip <= 0.1, target KL <= 0.01')
    if not 50_000 <= a.timesteps <= 1_000_000:
        raise SystemExit('V06-B is limited to 50k .. 1,000,000 steps')
    run_dir = Path(a.run_dir).resolve()
    if any(run_dir == ROOT / 'runs_v2' / n or (ROOT / 'runs_v2' / n) in run_dir.parents for n in TA.PROTECTED + ('v06_A_startup',)):
        raise SystemExit(f'{run_dir} is a protected run directory')
    if a.dry_run:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        mod = a.module or (json.loads(PASSED.read_text())['module_zip'] if PASSED.exists() else None)
        if not mod:
            raise SystemExit('dry run needs --module (V06-A has not passed yet)')
        model, venv, cfg_d, info, v4 = build(a, None, 2, DummyVecEnv, mod)
        parent = PPO.load(str(TA.source_files()[0]), device='cpu')
        obs = venv.reset()
        diff, fin = 0.0, True
        for _ in range(150):
            act, _ = model.predict(obs, deterministic=True)
            pa, _ = parent.predict(obs, deterministic=True)
            diff = max(diff, float(np.abs(act - pa).max()))
            obs, r, d, infos = venv.step(act)
            fin &= bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(r)))
        caps = venv.env_method('set_speed_cap', 0.075)
        checks = {'learner_equals_v05a': diff, 'finite': fin, 'obs_dim': int(model.observation_space.shape[0]), 'cap_settable_0.075': caps[0],
                  'obs_norm_frozen': not venv.training, 'v06a_passed_file': PASSED.exists()}
        ok = diff < 1e-6 and fin and checks['obs_dim'] == 137 and abs(caps[0] - 0.075) < 1e-9 and checks['obs_norm_frozen']
        venv.close()
        print('V06-B DRY RUN (no PPO update, nothing written):\n' + json.dumps({'info': info, 'checks': checks}, indent=1, default=str))
        print('DRY RUN OK' if ok else 'DRY RUN FAILED')
        sys.exit(0 if ok else 1)
    raise SystemExit('this first V06-B design (fine-tuning a copy of V05-A) is SUPERSEDED and was never trained: use '
                     'v06_stable_start/b/run_v06b2.sh (V06-B2: frozen V06-A2 + cruising residual). Nothing trained.')
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f'{run_dir} exists and is not empty (nothing is overwritten)')
    P = json.loads(PASSED.read_text())
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from blue_bot_rl.v2.callbacks_goal31 import CriticWarmup
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    model, venv, cfg_d, info, v4 = build(a, run_dir, a.n_envs, SubprocVecEnv, P['module_zip'], S.spec_k(P['spec']))
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({**info, 'v06a': P, 'started': stamp, 'pid': os.getpid()}, indent=2, default=str))
    sched = V06BSchedule(run_dir, cfg_d, P['spec'], allow_080=a.allow_080)
    sched.health = v4.PPOHealth(model, run_dir, kl_max=KL_MAX)
    t0 = time.time()
    try:
        model.learn(total_timesteps=a.timesteps, callback=[CriticWarmup(a.critic_warmup), sched], reset_num_timesteps=False)
    finally:
        model.save(run_dir / 'final_model', exclude=['train'])
        try:
            venv.close()
        except Exception:                        # noqa: BLE001
            pass
        sched._write()
        done = {'stopped': sched.stop, 'new_steps': sched.new_steps() if sched.origin is not None else 0, 'hours': (time.time() - t0) / 3600,
                'stages_passed': sched.state['stages_passed'], 'best_by_stage': sched.state['best_by_stage'], 'final_cap': sched.cap}
        (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
        print(f'saved {run_dir}; {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
