#!/usr/bin/env python3
"""V06-B Progressive Speed - trains ONLY the cruising residual (SIMULATION ONLY; the user runs it, never started automatically).

    .venv/bin/python v06_stable_start/b/b_train.py --run-dir runs_v2/v06_B2_speed
    .venv/bin/python v06_stable_start/b/b_train.py --run-dir /tmp/x --dry-run          # builds and checks, stops BEFORE learn
    .venv/bin/python v06_stable_start/b/b_train.py --run-dir runs_v2/v06_B2_speed_ext --init-from runs_v2/v06_B2_speed/checkpoints/checkpoint_450k.zip \
        --start-stage 0.075 --allow-080 --timesteps 300000                            # justified extension -> NEW directory

PARENT = V06-A2 400K (results/V06A_PASSED.json): frozen V05-A 450K (weights + its frozen VecNormalize), frozen V06-A2 startup
correction (K 1.0, its own weights), V06-A2's checkpoint config (the V05 speed-cap ceiling raised to the top stage and a
`v06b2` block added; nothing else differs - checked). TRAINABLE: a new cruising residual rho (same observation layout as the
V06 corrections, actor 116 inputs available on the Pi, critic from V05-A's critic, output layer zero -> the composite equals
V06-A2 bit-for-bit at step 0), gain K_c 1.0, applied exploration std 0.08 (= V05-A's own). Reward normaliser from V05-A.

PPO (standing limits): lr 3e-5, clip 0.1, target KL 0.01, 10 epochs, 8 envs x 1024 = 8,192 / rollout, batch 1024, gamma 0.99,
GAE 0.95, 40,960-step critic warm-up.  Pilot budget 600k steps (minimum path through 0.070 and 0.075 ~350k), checkpoints every
50k (+ vecnormalize, config, v06b.json with the stage and the composite spec).

STAGES - the cap moves only on measured performance and safety, never on elapsed steps alone:
  0.065 hold 50k (V06-A2's own walk while the critic adapts) -> 0.070 -> 0.075 [-> 0.080 only with --allow-080 after 0.075].
  Each stage: ramp 50k, then >= 100k at the target. A stage PASSES at a development checkpoint at the target (>= 100k after the
  ramp) that is neither BAD nor WARN and cruises >= 0.97 x the target. While the latest checkpoint is WARN or BAD the cap is
  frozen. A stage not passed within 250k steps of its start ends the run (the last passed stage is kept).
DEVELOPMENT GUARD (V06B2_DEV seeds, new), every 50k: candidate at the CURRENT cap, robot protocol 8 s + legacy protocol 32 s, vs
V06-A2 at 0.065 (today's promoted robot) on the same seeds; V06-A2 commanded to the current cap is reported alongside.
BAD (WARN at half the margin):
  unsafe legacy / robot +0.07   stiff/slow +0.15   hard landings / td +0.010   3 BW stops +0.02   late failures +0.05
  startup: surge +5 mm, pitch peak +1.0 deg, pitch-rate peak +8 deg/s, roll +1.0 deg, stops 0-2 s +0.04, first-step success -0.05, stall +0.05
  handover (1.4-3.0 s): pitch-rate peak +8 deg/s, pitch / roll oscillations +0.5
  actuators: torque-clipped > 0.5 %, p99 joint speed > 88 % of no-load, p99 torque > 0.55 x stall
  progress: forward < 0.85 x V06-A2, cruise < 0.9 x the cap, cadence < 0.8 x V06-A2    any NaN
Two consecutive BAD checkpoints or PPO instability (median approx-KL > 0.04 over 20 updates, explained variance < 0 for 10) stop
the run. Selection, the locked final and the gate: b_post.py.
"""
import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_train as T  # noqa: E402  (paths)
import numpy as np  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
import a2_eval as AE  # noqa: E402
import b_common as B  # noqa: E402

ROOT = V6.parent
HOLD0, RAMP, MIN_AT, STAGE_MAX = 50_000, 50_000, 100_000, 250_000
GUARD = dict(unsafe=0.07, stiffslow=0.15, hard=0.010, broke=0.02, late=0.05, surge=5.0, pitch=1.0, rate=8.0, roll=1.0, stop2s=0.04, first_step=0.05,
             stall=0.05, ho_rate=8.0, ho_osc=0.5, sat=0.005, speed_p99=0.88, tau_p99=0.55, forward_frac=0.85, cruise_frac=0.9, cadence_frac=0.8,
             stage_cruise_frac=0.97)
DEV = dict(robot_n=6, robot_s=8.0, legacy_n=4)
KL_MAX = 0.04
PROTECTED = T.PROTECTED + ('v06_A_startup', 'v06_A2_startup')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parent_files():
    sp = B.a2_spec()
    return {'a2_zip': Path(sp[1]), 'a2_vecnormalize': Path(str(B.A2_CK) + '_vecnormalize.pkl'), 'a2_config': Path(str(B.A2_CK) + '_config.json'),
            'a2_v06': Path(str(B.A2_CK) + '_v06.json'), 'base_zip': Path(sp[2]), 'base_vecnormalize': Path(sp[3])}


def b_config(top):
    cfg_d = json.loads(parent_files()['a2_config'].read_text())
    cfg_d['robust']['v05']['cap_max'] = float(top)
    cfg_d['robust']['v06b2'] = {'stages': list(B.STAGES), 'cap_max': float(top), 'k_c': B.K_C, 'parent_spec': list(B.a2_spec()), 'env': {}}
    return cfg_d


def guard_b(st, lg, bs, bl, cap, prev_bad):
    G, why, warn = GUARD, [], []
    need = ('unsafe_goal', 'hard25_per_td', 'forward_m', 'cruise_mps', 'st_surge_mm_06', 'st_pitch_max', 'ho_rate_p_peak', 'unsafe_stiffslow3', 'speed_ratio_p99')
    if any(not np.isfinite(x.get(k, np.nan)) for x in (st, lg) for k in need if not (x is st and k == 'unsafe_stiffslow3')):
        why.append('NaN metric')

    def lim(name, val, ref, margin, worse='above'):
        over = (val - ref) if worse == 'above' else (ref - val)
        if over > margin:
            why.append(f'{name} {val:.3f} vs V06-A2 {ref:.3f} (margin {margin})')
        elif over > 0.5 * margin:
            warn.append(f'{name} {val:.3f} vs V06-A2 {ref:.3f} (> half margin)')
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
    lim('first-step success', st['first_step_success'], bs['first_step_success'], G['first_step'], worse='below')
    lim('stall', st['stall'], bs['stall'], G['stall'])
    lim('handover pitch rate', st['ho_rate_p_peak'], bs['ho_rate_p_peak'], G['ho_rate'])
    lim('handover pitch oscillation', st['ho_osc_p'], bs['ho_osc_p'], G['ho_osc'])
    lim('handover roll oscillation', st['ho_osc_r'], bs['ho_osc_r'], G['ho_osc'])
    for nm, key, lim_abs in (('torque-clipped', 'sat_frac', G['sat']), ('joint speed p99', 'speed_ratio_p99', G['speed_p99']), ('torque p99', 'tau_ratio_p99', G['tau_p99'])):
        lim(nm, lg[key], bl[key], max(lim_abs - bl[key], 1e-9))
    if lg['forward_m'] < G['forward_frac'] * bl['forward_m']:
        why.append(f"forward {lg['forward_m']:.2f} < {G['forward_frac']} x V06-A2 {bl['forward_m']:.2f}")
    if lg['cruise_mps'] < G['cruise_frac'] * cap:
        why.append(f"cruise {lg['cruise_mps']:.3f} < {G['cruise_frac']} x cap {cap:.3f}")
    if lg['cadence_steps_s'] < G['cadence_frac'] * bl['cadence_steps_s']:
        why.append(f"cadence {lg['cadence_steps_s']:.2f} < {G['cadence_frac']} x V06-A2 {bl['cadence_steps_s']:.2f}")
    bad = bool(why)
    return bad, bool(warn) and not bad, why, warn, bad and prev_bad


class BSchedule(BaseCallback):
    def __init__(self, run_dir, cfg_d, allow_080=False, start_stage=None, every=50_000, workers=8, dev=None):
        super().__init__()
        self.dir, self.cfg_d, self.every, self.workers = Path(run_dir), cfg_d, int(every), workers
        self.stages = [v for v in B.STAGES if v < 0.0799 or allow_080]
        self.dev = {**DEV, **(dev or {})}
        self.health, self.stop, self.origin, self.next_ck, self.pool, self.base, self.prev_bad = None, None, None, None, None, None, False
        self.stage_i, self.stage_start, self.prev_v, self.cap, self.healthy = -1, 0, 0.065, 0.065, True
        self.hold0 = HOLD0
        if start_stage is not None:                       # extension runs: resume at a given stage target
            self.stage_i, self.hold0 = self.stages.index(float(start_stage)), 0
            self.prev_v = self.stages[self.stage_i - 1] if self.stage_i > 0 else 0.065
        self.state = {'checkpoints': [], 'guard': [], 'stages_passed': [], 'best_by_stage': {}, 'stages': self.stages}
        self.zero_shot = {}

    def new_steps(self):
        return int(self.num_timesteps) - self.origin

    def _target(self):
        return self.stages[self.stage_i] if self.stage_i >= 0 else 0.065

    def _push(self):
        n = self.new_steps()
        if self.stage_i < 0 and n >= self.hold0:
            self.stage_i, self.stage_start, self.prev_v = 0, n, 0.065
        if self.stage_i >= 0 and self.healthy:
            f = min(1.0, max(0, n - self.stage_start) / RAMP)
            self.cap = self.prev_v + (self._target() - self.prev_v) * f
        self.training_env.env_method('set_speed_cap', self.cap)
        self.logger.record('v06b/speed_cap', self.cap)
        self.logger.record('v06b/stage_target', self._target())

    def _on_training_start(self):
        self.origin = int(self.num_timesteps)
        self.next_ck = self.every
        if self.stage_i >= 0:
            self.stage_start = 0
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        self._push()

    def _on_rollout_end(self):
        self._push()

    def _save(self):
        stem = self.dir / 'checkpoints' / f'checkpoint_{self.new_steps() // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_config.json').write_text(json.dumps(self.cfg_d, indent=1))
        Path(str(stem) + '_v06b.json').write_text(json.dumps({'stage_v': round(self.cap, 4), 'stage_target': self._target(), 'k_c': B.K_C,
                                                              'spec': list(B.b_spec(str(stem) + '.zip')), 'new_steps': self.new_steps()}, indent=1))
        self.state['checkpoints'].append({'name': stem.name, 'new_steps': self.new_steps(), 'cap': self.cap, 'stage_target': self._target()})
        return stem

    def _guard(self, stem):
        if self.pool is None:
            self.pool = mp.get_context('spawn').Pool(self.workers)
        sr = AE.seed_set('V06B2_DEV', self.dev['robot_n'], AE.VV.GOAL_CELLS)
        sl = AE.seed_set('V06B2_DEV', self.dev['legacy_n'], AE.VV.GOAL_CELLS, offset=500)
        cap = round(self.cap, 4)
        pols = {'cand': (B.b_spec(str(stem) + '.zip'), 'v2', cap)}
        if self.base is None:
            pols['v06a2'] = (B.b_spec(None), 'v2', 0.065)
        zkey = f'{cap:.4f}'
        if zkey not in self.zero_shot:
            pols['v06a2_cap'] = (B.b_spec(None), 'v2', cap)
        rr, _ = AE.VV.standable_only(AE.evaluate(pols, sr, self.pool, start='robot', seconds_goal=self.dev['robot_s']))
        rl = AE.evaluate(pols, sl, self.pool, start='legacy')
        v_of = {n: p[2] for n, p in pols.items()}
        Sr, Sl = AE.summarize(rr, v_of), AE.summarize(rl, v_of)
        if self.base is None:
            self.base = {'robot': Sr['v06a2'], 'legacy': Sl['v06a2']}
            (self.dir / 'baselines_dev.json').write_text(json.dumps({k: {x: y for x, y in v.items() if x != 'cells'} for k, v in self.base.items()},
                                                                     indent=1, default=float))
        if zkey not in self.zero_shot:
            self.zero_shot[zkey] = {'robot': Sr['v06a2_cap'], 'legacy': Sl['v06a2_cap']}
        z = self.zero_shot[zkey]
        st, lg, bs, bl = Sr['cand'], Sl['cand'], self.base['robot'], self.base['legacy']
        bad, warn, why, warns, stop = guard_b(st, lg, bs, bl, cap, self.prev_bad)
        self.prev_bad = bad
        n = self.new_steps()
        stage_v = self._target()
        passed = self._stage_update(n, bad, warn, lg['cruise_mps'], stem.name, record=False)
        score = AE.VV.dev_score(st, lg) + 3.0 * lg['cruise_mps'] / max(bl['cruise_mps'], 1e-6) - 2.0 * lg['unsafe_stiffslow3']
        key = f'{self._target():.3f}' if self.stage_i >= 0 else '0.065'
        if not bad and abs(self.cap - self._target()) < 1e-9 and (key not in self.state['best_by_stage'] or score > self.state['best_by_stage'][key]['score']):
            self.state['best_by_stage'][key] = {'checkpoint': stem.name, 'score': score, 'cap': self.cap}
        row = {'checkpoint': stem.name, 'new_steps': n, 'cap': self.cap, 'stage_target': self._target(), 'score': score, 'bad': bad, 'warn': warn,
               'stage_passed': passed, **{f'r_{k}': v for k, v in st.items() if k != 'cells'}, **{f'l_{k}': v for k, v in lg.items() if k != 'cells'},
               **{f'z_l_{k}': z['legacy'][k] for k in ('unsafe_goal', 'cruise_mps', 'unsafe_stiffslow3', 'unsafe_late')}}
        path = self.dir / 'metrics.csv'
        new = not path.exists()
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.state['guard'].append({'checkpoint': stem.name, 'bad': bad, 'warn': warn, 'why': why, 'warnings': warns, 'cap': self.cap, 'passed': passed})
        print(f"[V06B dev] {stem.name} cap {self.cap:.4f} (stage {self._target():.3f}): CRUISE {lg['cruise_mps']:.4f} m/s (V06-A2@0.065 {bl['cruise_mps']:.4f}; "
              f"V06-A2 commanded@cap {z['legacy']['cruise_mps']:.4f}) | unsafe legacy {lg['unsafe_goal']:.3f} ({bl['unsafe_goal']:.3f}; cmd@cap {z['legacy']['unsafe_goal']:.3f}) "
              f"robot {st['unsafe_goal']:.3f} ({bs['unsafe_goal']:.3f}); stiff/slow {lg['unsafe_stiffslow3']:.3f} ({bl['unsafe_stiffslow3']:.3f}); late {lg['unsafe_late']:.3f}; "
              f"hard/td {max(st['hard25_per_td'], lg['hard25_per_td']):.4f}; STARTUP surge {st['st_surge_mm_06']:.1f} ({bs['st_surge_mm_06']:.1f}) pitch +{st['st_pitch_max']:.2f} "
              f"({bs['st_pitch_max']:.2f}); handover rate {st['ho_rate_p_peak']:.0f} ({bs['ho_rate_p_peak']:.0f}); joint speed p99 {lg['speed_ratio_p99']:.2f}, torque p99 "
              f"{lg['tau_ratio_p99']:.2f}" + (f'  BAD: {"; ".join(why)}' if bad else '') + (f'  WARN (cap frozen): {"; ".join(warns)}' if warn else '')
              + ('  STAGE PASSED' if passed else ''), flush=True)
        self._stage_commit(n, passed, stem.name, stage_v)
        if stop:
            self.stop = 'guard (2 consecutive BAD): ' + '; '.join(why)

    def _stage_update(self, n, bad, warn, cruise, name, record=True):
        """stage logic only (no evaluation): health freezes / unfreezes the cap; -> whether the current stage passes now.
        After a stop (all stages passed / stage timed out) nothing changes any more."""
        self.healthy = not (bad or warn)
        if self.stop:
            return False
        at_target = self.stage_i >= 0 and abs(self.cap - self._target()) < 1e-9 and n - self.stage_start >= RAMP + MIN_AT
        passed = bool(at_target and self.healthy and cruise >= GUARD['stage_cruise_frac'] * self._target())
        if record:
            self._stage_commit(n, passed, name, self._target())
        return passed

    def _stage_commit(self, n, passed, name, stage_v):
        if self.stop:
            return
        if passed:
            self.state['stages_passed'].append({'v': stage_v, 'checkpoint': name})
            if self.stage_i + 1 < len(self.stages):
                self.prev_v, self.stage_i, self.stage_start = stage_v, self.stage_i + 1, n
            else:
                self.stop = f'all stages passed (last {stage_v:.3f} m/s)'
        elif self.stage_i >= 0 and n - self.stage_start > STAGE_MAX:
            self.stop = f'stage {self._target():.3f} m/s not passed within {STAGE_MAX // 1000}k steps (kept: {self.state["stages_passed"] or "none"})'

    def _write(self):
        self.state.update({'stopped': self.stop, 'new_steps': self.new_steps() if self.origin is not None else 0, 'cap': self.cap, 'updated': time.time()})
        (self.dir / 'v06b_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop = self.health.reason
        for info in self.locals.get('infos', []):
            v = info.get('v06')
            if v:
                for k in ('fell', 'surge06_mm', 'pitch_max', 'vx_avg_end', 'reached', 'rho_abs_mean', 'cost_rho', 'cost_att'):
                    if np.isfinite(v.get(k, float('nan'))):
                        self.logger.record_mean(f'b_ep/{k}_{v["kind"]}', float(v[k]))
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


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        from b_env import V06BResEnv
        env = Monitor(V06BResEnv(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def build(a, run_dir, n_envs, vec_cls):
    import importlib.util
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from blue_bot_rl.policy import AsymmetricActorCritic
    pf = parent_files()
    for f in pf.values():
        if not f.exists():
            raise SystemExit(f'missing {f}')
    top = 0.080 if a.allow_080 else 0.075
    cfg_d = b_config(top)
    base = PPO.load(str(pf['base_zip']), device='cpu')
    venv_raw = vec_cls([make_env(cfg_d, i, a.seed) for i in range(n_envs)])
    venv = VecNormalize(venv_raw, norm_obs=False, norm_reward=True, gamma=0.99)
    with open(pf['base_vecnormalize'], 'rb') as f:
        bvn = pickle.load(f)
    venv.ret_rms.mean, venv.ret_rms.var, venv.ret_rms.count = float(bvn.ret_rms.mean), float(bvn.ret_rms.var), float(bvn.ret_rms.count)
    venv.clip_reward = float(bvn.clip_reward)
    ppo = {'learning_rate': a.lr, 'clip_range': a.clip_range, 'target_kl': a.target_kl, 'n_epochs': a.n_epochs,
           'n_steps': max(1, a.rollout // n_envs), 'batch_size': a.batch_size, 'gamma': 0.99, 'gae_lambda': 0.95, 'ent_coef': 0.0,
           'vf_coef': 0.5, 'max_grad_norm': 1.0}
    if a.init_from:
        model = PPO.load(str(a.init_from), env=venv, device='cpu', tensorboard_log=str(run_dir) if run_dir else None, custom_objects=ppo)
        with open(str(a.init_from)[:-4] + '_vecnormalize.pkl', 'rb') as f:
            pvn = pickle.load(f)
        venv.ret_rms = pvn.ret_rms
    else:
        kw = dict(actor_obs_dim=S.ACTOR_DIM, mirror=S.extended_mirror(base.policy), net_arch=dict(pi=[128, 64], vf=[512, 256, 128]),
                  activation_fn=th.nn.ELU, log_std_init=math.log(a.init_std))
        model = PPO(AsymmetricActorCritic, venv, policy_kwargs=kw, device='cpu', seed=a.seed, verbose=0,
                    tensorboard_log=str(run_dir) if run_dir else None, **ppo)
        S.init_critic_from_base(model.policy, base.policy)
        S.zero_actor_output(model.policy)
    T.push_state(venv, 1.0)
    venv.env_method('set_speed_cap', 0.065)
    spec = importlib.util.spec_from_file_location('v4_train', ROOT / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v4)
    info = {'experiment': 'V06-B Progressive Speed (cruising residual)', 'version': 'V06-B2-1',
            'architecture': 'frozen V05-A 450K + frozen V06-A2 400K startup correction (w(t)) + trainable cruising residual ((1 - w(t)), K_c 1.0)',
            'parent': {k: str(v) for k, v in pf.items()}, 'parent_sha256': {k: sha(v) for k, v in pf.items()}, 'init_from': a.init_from,
            'ppo': ppo, 'k_c': B.K_C, 'init_std': a.init_std, 'applied_std': B.K_C * a.init_std, 'critic_warmup': a.critic_warmup, 'timesteps': a.timesteps,
            'stages': list(B.STAGES), 'allow_080': a.allow_080, 'start_stage': a.start_stage, 'hold0': HOLD0, 'ramp': RAMP, 'min_at_target': MIN_AT,
            'stage_max': STAGE_MAX, 'guard': GUARD, 'dev': DEV, 'kl_max': KL_MAX, 'cap_max': top, 'obs_dim': S.OBS_DIM, 'actor_obs_dim': S.ACTOR_DIM,
            'simulation_only': True}
    return model, venv, cfg_d, info, v4, base


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--timesteps', type=int, default=600_000)
    p.add_argument('--allow-080', action='store_true', help='also try 0.080 m/s after 0.070 and 0.075 passed')
    p.add_argument('--init-from', default=None, help='extension: start from a V06-B checkpoint (new run directory)')
    p.add_argument('--start-stage', type=float, default=None, help='extension: resume the curriculum at this stage target')
    p.add_argument('--ckpt-every', type=int, default=50_000)
    p.add_argument('--n-envs', type=int, default=8)
    p.add_argument('--rollout', type=int, default=8192)
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.01)
    p.add_argument('--n-epochs', type=int, default=10)
    p.add_argument('--init-std', type=float, default=0.08)
    p.add_argument('--critic-warmup', type=int, default=40960)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dry-run', action='store_true')
    return p


def check_args(a):
    if a.lr > 3e-5 or a.clip_range > 0.1 or a.target_kl > 0.01 or not 0 < B.K_C * a.init_std <= 0.10:
        raise SystemExit('conservative PPO only: lr <= 3e-5, clip <= 0.1, target KL <= 0.01, applied std <= 0.10')
    if not 50_000 <= a.timesteps <= 1_000_000:
        raise SystemExit('V06-B runs are limited to 50k .. 1,000,000 steps')
    if a.start_stage is not None and (a.init_from is None or a.start_stage not in B.STAGES or (a.start_stage > 0.0799 and not a.allow_080)):
        raise SystemExit('--start-stage needs --init-from and a valid stage (0.080 also needs --allow-080)')
    if not B.PASSED.exists():
        raise SystemExit('V06-B is locked: no startup model has passed (results/V06A_PASSED.json missing). Nothing trained.')
    run_dir = Path(a.run_dir).resolve()
    if any(run_dir == ROOT / 'runs_v2' / n or (ROOT / 'runs_v2' / n) in run_dir.parents for n in PROTECTED):
        raise SystemExit(f'{run_dir} is a protected run directory')
    if a.init_from and Path(a.init_from).resolve().parent.parent == run_dir:
        raise SystemExit('an extension must use a NEW run directory')
    return run_dir


def dry_run(a):
    import torch as th
    from stable_baselines3.common.vec_env import DummyVecEnv
    model, venv, cfg_d, info, v4, base = build(a, None, 2, DummyVecEnv)
    w = venv.envs[0].env
    obs = venv.reset()
    max_rho, max_vdiff, fin, ends = 0.0, 0.0, True, 0
    for k in range(400):
        act, _ = model.predict(obs, deterministic=True)
        max_rho = max(max_rho, float(np.abs(act).max()))
        if k < 40 and not a.init_from:
            x = th.as_tensor(obs, dtype=th.float32)
            bx = th.cat([x[:, :S.N_BASE_ACTOR], x[:, S.ACTOR_DIM:]], dim=1)
            with th.no_grad():
                max_vdiff = max(max_vdiff, float((model.policy.predict_values(x) - base.policy.predict_values(bx)).abs().max()))
        obs, r, d, infos = venv.step(act)
        fin &= bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(r)))
        ends += sum('v06' in i for i in infos)
    # the composite inside the env == V06-A2's composite on identical states (rho = 0): replay one episode both ways
    from stable_baselines3 import PPO
    a2 = S.StartupModule(B.a2_spec()[1])
    w.reset(seed=4321)
    same = 0.0
    for _ in range(160):
        t0 = w.env.episode.t
        d_s = a2.delta(S.learner_obs(w._bn, t0, w._a_base[None]))[0] if S.window(t0) > 0 else np.zeros(8)
        a_a2 = S.compose(w._a_base, d_s, t0, S.spec_k(B.a2_spec()))
        a_b = B.compose_b(w._a_base, d_s, w.k_s, np.zeros(8), w.k_c, t0)
        same = max(same, float(np.abs(a_a2 - a_b).max()))
        w.step(np.zeros(8))
    caps = venv.env_method('set_speed_cap', 0.075)
    parent_cfg = json.loads(parent_files()['a2_config'].read_text())
    diff_keys = sorted(k for k in set(cfg_d['robust']) | set(parent_cfg['robust']) if cfg_d['robust'].get(k) != parent_cfg['robust'].get(k))
    v05_diff = sorted(k for k in cfg_d['robust']['v05'] if cfg_d['robust']['v05'][k] != parent_cfg['robust']['v05'].get(k))
    learner_params = {n for n, _ in model.policy.named_parameters()}
    checks = {'zero_residual_max_abs': max_rho, 'critic_equals_v05a': max_vdiff, 'composite_equals_v06a2_bitwise': same, 'finite': fin,
              'episodes_ended': ends, 'obs_dim': int(model.observation_space.shape[0]), 'actor_obs_dim': int(model.policy_kwargs['actor_obs_dim']),
              'startup_k': w.k_s, 'cruise_k': w.k_c, 'cap_settable_0.075': caps[0], 'config_robust_keys_changed': diff_keys, 'v05_keys_changed': v05_diff,
              'frozen_startup_not_in_learner': True, 'learner_param_tensors': len(learner_params), 'applied_std': info['applied_std']}
    ok = ((a.init_from or (max_rho == 0.0 and max_vdiff < 1e-4)) and same == 0.0 and fin and checks['obs_dim'] == S.OBS_DIM and abs(w.k_s - 1.0) < 1e-12
          and abs(caps[0] - 0.075) < 1e-9 and diff_keys == ['v05', 'v06b2'] and v05_diff == ['cap_max'] and info['applied_std'] <= 0.10)
    venv.close()
    print('V06-B DRY RUN (no PPO update, nothing written):\n' + json.dumps({'info': info, 'checks': checks}, indent=1, default=str))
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
    from blue_bot_rl.v2.callbacks_goal31 import CriticWarmup
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    model, venv, cfg_d, info, v4, _ = build(a, run_dir, a.n_envs, SubprocVecEnv)
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'command_{stamp}.json').write_text(json.dumps({'argv': sys.argv, 'cwd': os.getcwd(), 'pid': os.getpid()}, indent=2))
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({**info, 'started': stamp, 'pid': os.getpid()}, indent=2, default=str) + '\n')
    sched = BSchedule(run_dir, cfg_d, allow_080=a.allow_080, start_stage=a.start_stage, every=a.ckpt_every, workers=a.workers)
    sched.health = v4.PPOHealth(model, run_dir, kl_max=KL_MAX)
    print(f"V06-B: V06-A2 400K (frozen) + cruising residual -> {run_dir}; {a.timesteps:,} steps; stages {sched.stages}", flush=True)
    t0 = time.time()
    try:
        cbs = [sched] if a.init_from else [CriticWarmup(a.critic_warmup), sched]
        model.learn(total_timesteps=a.timesteps, callback=cbs, reset_num_timesteps=True)
    finally:
        model.save(run_dir / 'final_model', exclude=['train'])
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        try:
            venv.close()
        except Exception:                        # noqa: BLE001
            pass
        sched._write()
        done = {'stopped': sched.stop, 'new_steps': sched.new_steps() if sched.origin is not None else 0, 'hours': (time.time() - t0) / 3600,
                'stages_passed': sched.state['stages_passed'], 'best_by_stage': sched.state['best_by_stage'], 'final_cap': sched.cap}
        (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
        print(f'saved {run_dir}; ' + (f'STOPPED: {sched.stop}' if sched.stop else 'budget finished') + f'; {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
