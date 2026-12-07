#!/usr/bin/env python3
"""V06-A2 startup controller pilot (SIMULATION ONLY; the user runs it, never started automatically).

    .venv/bin/python v06_stable_start/a2/a2_train.py --run-dir runs_v2/v06_A2_startup
    .venv/bin/python v06_stable_start/a2/a2_train.py --run-dir /tmp/x --dry-run        # builds and checks, stops BEFORE learn

Architecture (as V06-A): frozen V05-A 450K + a learned correction active 0-2.5 s; after 2.5 s exactly V05-A.
What is new (results/diag_a2.md): the early-motion / weight-transfer objective of a2_env.py and a faster-learning setup
inside the standing PPO limits:
  * correction gain K 1.0 (V06-A 0.6) with correction std 0.09 -> applied exploration std 0.09 (V06-A 0.09): the same
    KL per applied change, 1.67x more applied change per optimizer step;
  * 10 epochs x batch 512 (V06-A 5 x 1024): 80 instead of 20 Adam steps per 4,096-sample rollout; V06-A ran at approx-KL
    0.002 against the 0.01 target, so the target-KL early stop, not the learning rate, now bounds each update;
  * lr 3e-5, clip 0.1, target KL 0.01 (unchanged limits).
INITIALISATION: the actor from V06-A 350K, its output layer rescaled by 0.6 / 1.0 so the applied correction is identical at
step 0 (V06-A's correction is small, safe and pitch-only: a starting point, not a constraint); the critic from V05-A 450K
(as V06-A: the 10 new inputs at zero weight); reward normaliser from V05-A. 40,960-step critic warm-up; the startup cost
level ramps 0 -> 1 over the first 100k steps.
BUDGET 400k learner steps (allowed 300k-500k), checkpoints every 50k.
EARLY DECISIONS on intermediate checkpoints (V06A2_DEV seeds, robot protocol), before the full budget is spent:
  at 150k: forward surge 0-0.6 s must be <= 0.85 x V05-A's (V06-A's final was 0.873 x)   else STOP: no meaningful progress
  at 300k: forward surge must be <= 0.70 x V05-A's                                        else STOP
GUARD at every checkpoint (BAD x2 in a row -> stop; PPO instability -> stop): V06-A's guard (v06_train.GUARD: unsafe,
stiff/slow, hard landings, 3 BW stops, startup stops, late failures, backward pitch, forward progress, first-step success,
stall, cadence) + HANDOVER: fade-out (1.4-3.0 s) pitch-rate peak > V05-A + 10 deg/s or pitch-rate oscillations > V05-A +
0.5 -> BAD. Selection / locked final / gate: a2_post.py.
"""
import argparse
import csv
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
sys.path.insert(0, str(V6))
sys.path.insert(0, str(HERE))
import v06_train as T  # noqa: E402  (paths, PARENT, push_state, guard)
import numpy as np  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
import a2_eval as AE  # noqa: E402

ROOT = V6.parent
V06A_350K = AE.V06A_350K
K_A2 = 1.0
LAM_RAMP = 100_000
PROGRESS = {150_000: 0.85, 300_000: 0.70}
HO_GUARD = dict(rate=10.0, osc=0.5)
KL_MAX = 0.04
PROTECTED = T.PROTECTED + ('v06_A_startup',)


def a2_config():
    from a2_env import A2
    cfg_d = T.v06_config()
    cfg_d['robust']['v06']['K'] = K_A2
    cfg_d['robust']['v06a2'] = {**A2, 'init_actor': str(V06A_350K), 'parent': str(T.PARENT)}
    return cfg_d


def guard_a2(st, lg, bs, bl, prev_bad):
    bad, warn, why, warns, _ = T.guard_decision(st, lg, bs, bl, False)
    for name, key, margin in (('handover pitch-rate peak', 'ho_rate_p_peak', HO_GUARD['rate']), ('handover pitch oscillation', 'ho_osc_p', HO_GUARD['osc'])):
        val, ref = st.get(key, float('nan')), bs.get(key, float('nan'))
        if not np.isfinite(val):
            why.append(f'{name} NaN')
        elif val - ref > margin:
            why.append(f'{name} {val:.2f} vs V05-A {ref:.2f} (margin {margin})')
        elif val - ref > 0.5 * margin:
            warns.append(f'{name} {val:.2f} vs V05-A {ref:.2f} (> half margin)')
    bad = bool(why)
    return bad, bool(warns) and not bad, why, warns, bad and prev_bad


class A2Schedule(BaseCallback):
    def __init__(self, run_dir, cfg_d, every=50_000, workers=8, dev=None, progress=True):
        super().__init__()
        self.dir, self.cfg_d, self.every, self.workers, self.progress_on = Path(run_dir), cfg_d, int(every), workers, progress
        self.dev = {**T.DEV, **(dev or {})}
        self.health, self.stop, self.origin, self.next_ck, self.pool, self.base, self.prev_bad = None, None, None, None, None, None, False
        self.lam = 0.0
        self.state = {'checkpoints': [], 'guard': [], 'progress': [], 'best_dev': None}

    def new_steps(self):
        return int(self.num_timesteps) - self.origin

    def _push(self):
        self.lam = min(1.0, self.new_steps() / LAM_RAMP)
        self.training_env.env_method('set_v06_level', self.lam)
        self.logger.record('v06/level', self.lam)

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
        Path(str(stem) + '_v06.json').write_text(json.dumps({'base_zip': str(T.source_files()[0]), 'base_vecnormalize': str(T.source_files()[1]),
                                                             'K': K_A2, 'w_full_s': S.W_FULL_S, 'w_end_s': S.W_END_S, 'actor_obs_dim': S.ACTOR_DIM,
                                                             'obs_dim': S.OBS_DIM, 'v06_level': self.lam, 'new_steps': self.new_steps(),
                                                             'spec': list(S.spec(str(stem) + '.zip', K_A2))}, indent=1))
        self.state['checkpoints'].append({'name': stem.name, 'new_steps': self.new_steps(), 'v06_level': self.lam, 'time': time.time()})
        return stem

    def _guard(self, stem):
        if self.pool is None:
            self.pool = mp.get_context('spawn').Pool(self.workers)
        sr = AE.seed_set('V06A2_DEV', self.dev['robot_n'], AE.VV.GOAL_CELLS)
        sl = AE.seed_set('V06A2_DEV', self.dev['legacy_n'], AE.VV.GOAL_CELLS, offset=500)
        pols = {'cand': (S.spec(str(stem) + '.zip', K_A2), 'v2', AE.VV.OP_V)}
        if self.base is None:
            pols['v05a_450k'] = ((str(T.PARENT) + '.zip', str(T.PARENT) + '_vecnormalize.pkl'), 'v2', AE.VV.OP_V)
            pols['v06a_350k'] = (S.spec(str(V06A_350K)), 'v2', AE.VV.OP_V)
        rr, _ = AE.VV.standable_only(AE.evaluate(pols, sr, self.pool, start='robot', seconds_goal=self.dev['robot_s']))
        rl = AE.evaluate(pols, sl, self.pool, start='legacy')
        v_of = {n: AE.VV.OP_V for n in pols}
        Sr, Sl = AE.summarize(rr, v_of), AE.summarize(rl, v_of)
        if self.base is None:
            self.base = {'robot': Sr['v05a_450k'], 'legacy': Sl['v05a_450k'], 'robot_v06a': Sr['v06a_350k'], 'legacy_v06a': Sl['v06a_350k']}
            (self.dir / 'baselines_dev.json').write_text(json.dumps({k: {x: y for x, y in v.items() if x != 'cells'} for k, v in self.base.items()},
                                                                     indent=1, default=float))
        st, lg, bs, bl, b6 = Sr['cand'], Sl['cand'], self.base['robot'], self.base['legacy'], self.base['robot_v06a']
        bad, warn, why, warns, stop = guard_a2(st, lg, bs, bl, self.prev_bad)
        self.prev_bad = bad
        score = AE.VV.dev_score(st, lg)
        ratio = st['st_surge_mm_06'] / max(bs['st_surge_mm_06'], 1e-6)
        n = self.new_steps()
        row = {'checkpoint': stem.name, 'new_steps': n, 'v06_level': self.lam, 'score': score, 'bad': bad, 'warn': warn, 'surge_ratio': ratio,
               **{f'r_{k}': v for k, v in st.items() if k != 'cells'}, **{f'l_{k}': v for k, v in lg.items() if k != 'cells'}}
        path = self.dir / 'metrics.csv'
        new = not path.exists()
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.state['guard'].append({'checkpoint': stem.name, 'bad': bad, 'warn': warn, 'why': why, 'warnings': warns, 'surge_ratio': ratio})
        if not bad and (self.state['best_dev'] is None or score > self.state['best_dev']['score']):
            self.state['best_dev'] = {'checkpoint': stem.name, 'score': score, 'new_steps': n, 'surge_ratio': ratio}
        print(f"[V06A2 dev] {stem.name} level {self.lam:.2f}: SURGE {st['st_surge_mm_06']:.1f} mm = {ratio:.2f} x V05-A ({bs['st_surge_mm_06']:.1f}; "
              f"V06-A350k {b6['st_surge_mm_06']:.1f}), peak vx {st['st_vx_peak_06']:.3f} ({bs['st_vx_peak_06']:.3f}), pitch +{st['st_pitch_max']:.2f}/"
              f"{st['st_pitch_min']:.2f} (V05-A +{bs['st_pitch_max']:.2f}; V06-A {b6['st_pitch_max']:.2f}), first lift {st['st_t_first_lift']:.2f} s, "
              f"first step {st['first_step_success']:.2f} ({bs['first_step_success']:.2f}), stall {st['stall']:.2f}, handover rate {st['ho_rate_p_peak']:.0f} "
              f"({bs['ho_rate_p_peak']:.0f}) | WALK legacy unsafe {lg['unsafe_goal']:.3f} ({bl['unsafe_goal']:.3f}), robot {st['unsafe_goal']:.3f} "
              f"({bs['unsafe_goal']:.3f}), hard/td {max(st['hard25_per_td'], lg['hard25_per_td']):.4f}, forward {lg['forward_m']:.2f} ({bl['forward_m']:.2f})"
              + (f"  BAD: {'; '.join(why)}" if bad else '') + (f"  WARN: {'; '.join(warns)}" if warn else ''), flush=True)
        if stop:
            self.stop = 'guard (2 consecutive BAD): ' + '; '.join(why)
        if self.progress_on:
            for at, need in PROGRESS.items():
                if n >= at and not any(p['at'] == at for p in self.state['progress']):
                    ok = ratio <= need
                    self.state['progress'].append({'at': at, 'need': need, 'ratio': ratio, 'ok': ok, 'checkpoint': stem.name})
                    print(f"[V06A2 progress] {at // 1000}k: surge {ratio:.2f} x V05-A (need <= {need}) -> {'continue' if ok else 'STOP'}", flush=True)
                    if not ok and not self.stop:
                        self.stop = f'no meaningful surge progress: {ratio:.2f} x V05-A at {stem.name} (needed <= {need} by {at // 1000}k)'

    def _write(self):
        self.state.update({'stopped': self.stop, 'new_steps': self.new_steps() if self.origin is not None else 0, 'v06_level': self.lam,
                           'updated': time.time()})
        (self.dir / 'a2_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop = self.health.reason
        for info in self.locals.get('infos', []):
            v = info.get('v06')
            if v:
                for k in ('surge06_mm', 'vx_peak06', 'pitch_max', 'pitch_min', 'lift_t', 'lift_vx', 'fell_window', 'cont_fell', 'cost_vel', 'cost_disp',
                          'cost_att', 'cost_lift', 'cost_stall', 'cost_effort'):
                    if np.isfinite(v.get(k, float('nan'))):
                        self.logger.record_mean(f'a2_ep/{k}_{v["kind"]}', float(v[k]))
        if not self.stop and self.new_steps() >= self.next_ck:
            self.next_ck += self.every
            stem = self._save()
            self._guard(stem)
            self._write()
        if self.stop:
            print(f'[V06A2] STOPPING: {self.stop}', flush=True)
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
        from a2_env import V06A2Env
        env = Monitor(V06A2Env(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def build(a, run_dir, n_envs, vec_cls):
    import importlib.util
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from blue_bot_rl.policy import AsymmetricActorCritic
    for f in list(T.source_files()) + [V06A_350K]:
        if not Path(f).exists():
            raise SystemExit(f'missing {f}')
    cfg_d = a2_config()
    mz, vz, _, _ = T.source_files()
    base = PPO.load(str(mz), device='cpu')
    init = PPO.load(str(V06A_350K), device='cpu')
    venv_raw = vec_cls([make_env(cfg_d, i, a.seed) for i in range(n_envs)])
    venv = VecNormalize(venv_raw, norm_obs=False, norm_reward=True, gamma=0.99)
    with open(vz, 'rb') as f:
        bvn = pickle.load(f)
    venv.ret_rms.mean, venv.ret_rms.var, venv.ret_rms.count = float(bvn.ret_rms.mean), float(bvn.ret_rms.var), float(bvn.ret_rms.count)
    venv.clip_reward = float(bvn.clip_reward)
    ppo = {'learning_rate': a.lr, 'clip_range': a.clip_range, 'target_kl': a.target_kl, 'n_epochs': a.n_epochs,
           'n_steps': max(1, a.rollout // n_envs), 'batch_size': a.batch_size, 'gamma': 0.99, 'gae_lambda': 0.95, 'ent_coef': 0.0,
           'vf_coef': 0.5, 'max_grad_norm': 1.0}
    kw = dict(actor_obs_dim=S.ACTOR_DIM, mirror=S.extended_mirror(base.policy), net_arch=dict(pi=[128, 64], vf=[512, 256, 128]),
              activation_fn=th.nn.ELU, log_std_init=math.log(a.init_std))
    model = PPO(AsymmetricActorCritic, venv, policy_kwargs=kw, device='cpu', seed=a.seed, verbose=0,
                tensorboard_log=str(run_dir) if run_dir else None, **ppo)
    S.init_critic_from_base(model.policy, base.policy)
    sd = init.policy.state_dict()
    with th.no_grad():
        for name, p in model.policy.named_parameters():
            if name.startswith('mlp_extractor.policy_net.') or name.startswith('action_net.'):
                p.copy_(sd[name] * (S.K / K_A2 if name.startswith('action_net.') else 1.0))
        model.policy.log_std.fill_(math.log(a.init_std))
    T.push_state(venv, 0.0)
    spec = importlib.util.spec_from_file_location('v4_train', ROOT / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v4)
    info = {'experiment': 'V06-A2 Startup Controller', 'version': 'V06-A2-1', 'architecture': 'frozen V05-A 450K + learned startup correction (0-2.5 s), new early-motion / weight-transfer objective',
            'parent': str(mz), 'init_actor': str(V06A_350K), 'init_critic': str(mz), 'ppo': ppo, 'K': K_A2, 'init_std': a.init_std,
            'applied_std': K_A2 * a.init_std, 'critic_warmup': a.critic_warmup, 'lam_ramp': LAM_RAMP, 'timesteps': a.timesteps,
            'ckpt_every': a.ckpt_every, 'guard': T.GUARD, 'handover_guard': HO_GUARD, 'progress': PROGRESS, 'kl_max': KL_MAX,
            'v06a2': cfg_d['robust']['v06a2'], 'obs_dim': S.OBS_DIM, 'actor_obs_dim': S.ACTOR_DIM, 'simulation_only': True}
    return model, venv, cfg_d, info, v4, base, init


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--timesteps', type=int, default=400_000)
    p.add_argument('--ckpt-every', type=int, default=50_000)
    p.add_argument('--n-envs', type=int, default=8)
    p.add_argument('--rollout', type=int, default=4096)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.01)
    p.add_argument('--n-epochs', type=int, default=10)
    p.add_argument('--init-std', type=float, default=0.09, help='correction std; applied std = K x this (must be <= 0.10)')
    p.add_argument('--critic-warmup', type=int, default=40960)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no-progress-gates', action='store_true', help='(not recommended) disable the 150k / 300k surge-progress stops')
    p.add_argument('--dry-run', action='store_true')
    return p


def check_args(a):
    if a.lr > 3e-5 or a.clip_range > 0.1 or a.target_kl > 0.01 or not 0 < K_A2 * a.init_std <= 0.10:
        raise SystemExit('conservative PPO only: lr <= 3e-5, clip <= 0.1, target KL <= 0.01, applied std K x init std <= 0.10')
    if not 50_000 <= a.timesteps <= 500_000:
        raise SystemExit('the V06-A2 pilot is limited to 50k .. 500,000 learner steps')
    run_dir = Path(a.run_dir).resolve()
    if any(run_dir == ROOT / 'runs_v2' / n or (ROOT / 'runs_v2' / n) in run_dir.parents for n in PROTECTED):
        raise SystemExit(f'{run_dir} is a protected run directory')
    return run_dir


def dry_run(a):
    import torch as th
    from stable_baselines3.common.vec_env import DummyVecEnv
    model, venv, cfg_d, info, v4, base, init = build(a, None, 2, DummyVecEnv)
    w = venv.envs[0].env
    obs = venv.reset()
    max_diff, max_vdiff, fin, ends = 0.0, 0.0, True, []
    for k in range(300):
        act, _ = model.predict(obs, deterministic=True)
        ref, _ = init.predict(obs, deterministic=True)                 # V06-A 350K's own correction
        max_diff = max(max_diff, float(np.abs(K_A2 * act - S.K * ref).max()))
        if k < 40:
            x = th.as_tensor(obs, dtype=th.float32)
            bx = th.cat([x[:, :S.N_BASE_ACTOR], x[:, S.ACTOR_DIM:]], dim=1)
            with th.no_grad():
                max_vdiff = max(max_vdiff, float((model.policy.predict_values(x) - base.policy.predict_values(bx)).abs().max()))
        obs, r, d, infos = venv.step(act)
        fin &= bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(r)))
        ends += [i['v06'] for i in infos if 'v06' in i]
    parent_cfg = json.loads(T.source_files()[3].read_text())
    checks = {'applied_correction_equals_v06a350k': max_diff, 'critic_equals_v05a': max_vdiff, 'finite': fin, 'episodes_ended': len(ends),
              'cost_terms_present': sorted(k for k in (ends[0] if ends else {}) if k.startswith('cost_')), 'obs_dim': int(model.observation_space.shape[0]),
              'actor_obs_dim': int(model.policy_kwargs['actor_obs_dim']), 'K': w.k, 'applied_std': info['applied_std'],
              'config_identical_except_v06_v06a2': {k: v for k, v in cfg_d['robust'].items() if k not in ('v06', 'v06a2')} == parent_cfg['robust']
                                                    and {k: v for k, v in cfg_d.items() if k != 'robust'} == {k: v for k, v in parent_cfg.items() if k != 'robust'}}
    ok = (max_diff < 1e-5 and max_vdiff < 1e-4 and fin and len(ends) >= 2 and checks['obs_dim'] == S.OBS_DIM and checks['actor_obs_dim'] == S.ACTOR_DIM
          and abs(w.k - K_A2) < 1e-12 and checks['applied_std'] <= 0.10 and checks['config_identical_except_v06_v06a2'])
    venv.close()
    print('V06-A2 DRY RUN (no PPO update, nothing written):\n' + json.dumps({'info': info, 'checks': checks}, indent=1, default=str))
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
    model, venv, cfg_d, info, v4, _, _ = build(a, run_dir, a.n_envs, SubprocVecEnv)
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'command_{stamp}.json').write_text(json.dumps({'argv': sys.argv, 'cwd': os.getcwd(), 'pid': os.getpid()}, indent=2))
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({**info, 'started': stamp, 'pid': os.getpid()}, indent=2, default=str) + '\n')
    sched = A2Schedule(run_dir, cfg_d, every=a.ckpt_every, workers=a.workers, progress=not a.no_progress_gates)
    sched.health = v4.PPOHealth(model, run_dir, kl_max=KL_MAX)
    print(f"V06-A2: frozen {info['parent']} + startup controller (init {V06A_350K.name}) -> {run_dir}; {a.timesteps:,} learner steps", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=a.timesteps, callback=[CriticWarmup(a.critic_warmup), sched], reset_num_timesteps=True)
    finally:
        model.save(run_dir / 'final_model', exclude=['train'])
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        try:
            venv.close()
        except Exception:                        # noqa: BLE001
            pass
        sched._write()
        done = {'stopped': sched.stop, 'new_steps': sched.new_steps() if sched.origin is not None else 0, 'hours': (time.time() - t0) / 3600,
                'best_dev': sched.state['best_dev'], 'progress': sched.state['progress']}
        (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
        print(f'saved {run_dir}; ' + (f'STOPPED: {sched.stop}' if sched.stop else 'budget finished') + f'; {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
