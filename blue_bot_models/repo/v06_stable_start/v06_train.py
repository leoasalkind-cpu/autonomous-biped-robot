#!/usr/bin/env python3
"""V06-A Stable Startup pilot - trains ONLY the startup correction on top of the frozen V05-A 450K (SIMULATION ONLY; the user
runs it, never started automatically).

    .venv/bin/python v06_stable_start/v06_train.py --run-dir runs_v2/v06_A_startup
    .venv/bin/python v06_stable_start/v06_train.py --run-dir /tmp/x --dry-run      # builds and checks, stops BEFORE learn

INITIALISATION from V05-A 450K (runs_v2/v05_A_cons/checkpoints/checkpoint_450k{.zip,_vecnormalize.pkl,_curriculum.json,
_config.json}): its weights are the FROZEN cruising policy inside the env (never updated), its VecNormalize statistics
normalize the observations (frozen), its config / curriculum define the env (cruise cap 0.065, pace / SU / V04 levels 1),
its critic initialises the learner's critic (same widths; the 10 new inputs start at zero weight), its return statistics
initialise the reward normalizer. The correction's output layer starts at zero -> the composite is bit-identical to V05-A
at step 0 (checked by --dry-run and the preflight).

PPO (conservative, the project's standing limits): lr 3e-5, clip 0.1, target KL 0.01, 5 epochs, 8 envs x 512 = 4096 per
rollout, batch 1024, gamma 0.99, GAE 0.95, correction std 0.15 (applied std K x 0.15 = 0.09 action units, below V05-A's own
0.08-0.10 training noise), 40,960-step critic warm-up (actor frozen), startup-cost level ramped 0 -> 1 over the first 100k
new steps. Budget 500k learner steps (= ~4,000 startups), checkpoints every 50k (+ vecnormalize, config, v06 meta).

DEVELOPMENT EVALUATION at every checkpoint on V06_DEV seeds (new; never used before, never used for selection):
  robot protocol (settled start, phase 0), 12 goal cells x 6 seeds, 8 s at 0.065 m/s: startup metrics + early walking
  legacy protocol (the old start), 12 goal cells x 4 seeds, full 32 s at 0.065 m/s: full-walk safety
V05-A on the same seeds once (baselines_dev.json). BAD when (vs V05-A, same seeds):
  legacy unsafe            > V05-A + 0.08        robot-protocol unsafe (8 s, standable starts) > V05-A + 0.08
  stiff/slow (legacy)      > V05-A + 0.15        hard landings / touchdown (either)            > V05-A + 0.010
  3 BW stops / episode     > V05-A + 0.03        startup stops 0-2 s (robot)                   > V05-A + 0.06
  late failures (legacy)   > V05-A + 0.06        backward startup pitch (robot)                < V05-A - 3 deg
  forward (legacy, 32 s)   < 0.85 x V05-A        forward at 8 s (robot)                        < 0.75 x V05-A
  first-step success       < V05-A - 0.10        no 2 alternating steps by 3 s ('stall')       > V05-A + 0.05
  cadence (legacy)         < 0.8 x V05-A         any NaN metric
Two consecutive BAD checkpoints, or PPO instability (median approx KL > 0.04 over 20 updates, or explained variance < 0 for
10 updates), stop the run. Selection, the locked final and the gate: v06_post.py.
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
ROOT = HERE.parent
PATHS = [str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'startup_stability_exp'), str(ROOT / 'ss10m_exp'), str(ROOT / 'v03_balance_juan'),
         str(ROOT / 'v04_impact_robust'), str(ROOT / 'v05_safe_acceleration'), str(HERE)]
for p in PATHS:
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['PYTHONPATH'] = os.pathsep.join(PATHS + [os.environ.get('PYTHONPATH', '')])

import numpy as np  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402

PARENT = C.V05A
LAM_RAMP = 100_000
GUARD = dict(unsafe_legacy=0.08, unsafe_robot=0.08, stiffslow=0.15, hard=0.010, broke=0.03, stop2s=0.06, late=0.06, back_pitch_deg=3.0,
             forward_legacy_frac=0.85, forward_robot_frac=0.75, first_step=0.10, stall=0.05, cadence_frac=0.8)
DEV = dict(robot_n=6, robot_s=8.0, legacy_n=4)
KL_MAX = 0.04
PROTECTED = ('walk_v2_goal2_5m', 'juan_50m_measured', 'walk_ji_juan_ref_pilot', 'walk_ji_measured_pilot', 'ss10m_juan500k',
             'v03_att_j500_pilot', 'v03_att_v2_pilot', 'v03_base_j500_pilot', 'v04_A_v2', 'v04_B_j500', 'v05_A_cons', 'v05_B_fast')


def source_files():
    return (Path(str(PARENT) + '.zip'), Path(str(PARENT) + '_vecnormalize.pkl'), Path(str(PARENT) + '_curriculum.json'),
            Path(str(PARENT) + '_config.json'))


def v06_config():
    from v06_env import V06
    cfg_d = json.loads(source_files()[3].read_text())
    if cfg_d['robust'].get('v05', {}).get('cap_max') != 0.065:
        raise SystemExit('V06-A expects V05-A (cap 0.065) as its parent config')
    cfg_d['robust']['v06'] = {**V06, 'K': S.K, 'w_full_s': S.W_FULL_S, 'w_end_s': S.W_END_S, 'parent': str(PARENT)}
    return cfg_d


def push_state(venv, lam):
    venv.env_method('set_curriculum_state', json.loads(source_files()[2].read_text()))
    venv.env_method('set_speed_cap', 0.065)
    venv.env_method('set_ss_state', {'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 1.0})
    venv.env_method('set_v04_level', 1.0)
    venv.env_method('set_v06_level', lam)


def guard_decision(st, lg, bs, bl, prev_bad):
    """st / lg: candidate robot / legacy summaries; bs / bl: V05-A's on the same seeds. -> (bad, warn, why, warns, stop)"""
    G = GUARD
    why, warn = [], []
    keys_s = ('unsafe_goal', 'st_stop2s', 'st_pitch_min', 'st_surge_mm_06', 'first_step_success', 'hard25_per_td', 'forward_m', 'stall')
    keys_l = ('unsafe_goal', 'unsafe_late', 'broke_rate', 'hard25_per_td', 'forward_m', 'cadence_steps_s', 'unsafe_stiffslow3')
    if any(not np.isfinite(st.get(k, np.nan)) for k in keys_s) or any(not np.isfinite(lg.get(k, np.nan)) for k in keys_l):
        why.append('NaN metric')

    def lim(name, val, ref, margin, worse='above'):
        over = (val - ref) if worse == 'above' else (ref - val)
        if over > margin:
            why.append(f'{name} {val:.3f} vs V05-A {ref:.3f} (margin {margin})')
        elif over > 0.5 * margin:
            warn.append(f'{name} {val:.3f} vs V05-A {ref:.3f} (> half margin)')
    lim('legacy unsafe', lg['unsafe_goal'], bl['unsafe_goal'], G['unsafe_legacy'])
    lim('robot unsafe 8s', st['unsafe_goal'], bs['unsafe_goal'], G['unsafe_robot'])
    lim('stiff/slow', lg['unsafe_stiffslow3'], bl['unsafe_stiffslow3'], G['stiffslow'])
    lim('hard/td', max(st['hard25_per_td'], lg['hard25_per_td']), max(bs['hard25_per_td'], bl['hard25_per_td']), G['hard'])
    lim('3BW stops', max(st['broke_rate'], lg['broke_rate']), max(bs['broke_rate'], bl['broke_rate']), G['broke'])
    lim('startup stops', st['st_stop2s'], bs['st_stop2s'], G['stop2s'])
    lim('late failures', lg['unsafe_late'], bl['unsafe_late'], G['late'])
    lim('back pitch', st['st_pitch_min'], bs['st_pitch_min'], G['back_pitch_deg'], worse='below')
    lim('first-step success', st['first_step_success'], bs['first_step_success'], G['first_step'], worse='below')
    lim('stall', st['stall'], bs['stall'], G['stall'])
    if lg['forward_m'] < G['forward_legacy_frac'] * bl['forward_m']:
        why.append(f"legacy forward {lg['forward_m']:.2f} < {G['forward_legacy_frac']} x V05-A {bl['forward_m']:.2f}")
    if st['forward_m'] < G['forward_robot_frac'] * bs['forward_m']:
        why.append(f"robot forward@8s {st['forward_m']:.3f} < {G['forward_robot_frac']} x V05-A {bs['forward_m']:.3f} (refusing / slow start?)")
    if lg['cadence_steps_s'] < G['cadence_frac'] * bl['cadence_steps_s']:
        why.append(f"cadence {lg['cadence_steps_s']:.2f} < {G['cadence_frac']} x V05-A {bl['cadence_steps_s']:.2f}")
    bad = bool(why)
    return bad, bool(warn) and not bad, why, warn, bad and prev_bad


class V06Schedule(BaseCallback):
    def __init__(self, run_dir, cfg_d, every=50_000, workers=8, guard=True, dev=None):
        super().__init__()
        self.dir, self.cfg_d, self.every, self.workers, self.guard_on = Path(run_dir), cfg_d, int(every), workers, guard
        self.dev = {**DEV, **(dev or {})}
        self.health, self.stop, self.origin, self.next_ck, self.pool, self.base, self.prev_bad = None, None, None, None, None, None, False
        self.lam = 0.0
        self.state = {'checkpoints': [], 'guard': [], 'best_dev': None}

    def new_steps(self):
        return int(self.num_timesteps) - self.origin

    def _push(self):
        self.lam = min(1.0, self.new_steps() / LAM_RAMP)
        self.training_env.env_method('set_v06_level', self.lam)
        self.logger.record('v06/level', self.lam)
        st = self.training_env.env_method('v06_stats')
        tot = {k: sum(s[k] for s in st) for k in st[0]}
        self.logger.record('v06/rejected_per_episode', tot['rejected'] / max(tot['episodes'], 1))
        self.logger.record('v06/robot_share', tot['robot'] / max(tot['episodes'], 1))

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
        Path(str(stem) + '_v06.json').write_text(json.dumps({'base_zip': str(source_files()[0]), 'base_vecnormalize': str(source_files()[1]),
                                                             'K': S.K, 'w_full_s': S.W_FULL_S, 'w_end_s': S.W_END_S, 'actor_obs_dim': S.ACTOR_DIM,
                                                             'obs_dim': S.OBS_DIM, 'v06_level': self.lam, 'new_steps': self.new_steps()}, indent=1))
        self.state['checkpoints'].append({'name': stem.name, 'new_steps': self.new_steps(), 'v06_level': self.lam, 'time': time.time()})
        return stem

    def _guard(self, stem):
        import v06_eval as VV
        if self.pool is None:
            self.pool = mp.get_context('spawn').Pool(self.workers)
        sr, sl = VV.seed_set('V06_DEV', self.dev['robot_n'], VV.GOAL_CELLS), VV.seed_set('V06_DEV', self.dev['legacy_n'], VV.GOAL_CELLS, offset=500)
        pols = {'cand': (S.spec(str(stem) + '.zip'), 'v2', VV.OP_V)}
        if self.base is None:
            pols['v05a_450k'] = ((str(PARENT) + '.zip', str(PARENT) + '_vecnormalize.pkl'), 'v2', VV.OP_V)
        rr, _ = VV.standable_only(VV.evaluate(pols, sr, self.pool, start='robot', seconds_goal=self.dev['robot_s']))
        rl = VV.evaluate(pols, sl, self.pool, start='legacy')
        v_of = {n: VV.OP_V for n in pols}
        Sr, Sl = VV.summarize(rr, v_of), VV.summarize(rl, v_of)
        if self.base is None:
            self.base = {'robot': Sr['v05a_450k'], 'legacy': Sl['v05a_450k']}
            (self.dir / 'baselines_dev.json').write_text(json.dumps({k: {x: y for x, y in v.items() if x != 'cells'} for k, v in self.base.items()},
                                                                     indent=1, default=float))
        st, lg, bs, bl = Sr['cand'], Sl['cand'], self.base['robot'], self.base['legacy']
        bad, warn, why, warns, stop = guard_decision(st, lg, bs, bl, self.prev_bad)
        self.prev_bad = bad
        score = VV.dev_score(st, lg)
        row = {'checkpoint': stem.name, 'new_steps': self.new_steps(), 'v06_level': self.lam, 'score': score, 'bad': bad, 'warn': warn,
               **{f'r_{k}': v for k, v in st.items() if k != 'cells'}, **{f'l_{k}': v for k, v in lg.items() if k != 'cells'}}
        path = self.dir / 'metrics.csv'
        new = not path.exists()
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.state['guard'].append({'checkpoint': stem.name, 'bad': bad, 'warn': warn, 'why': why, 'warnings': warns})
        if not bad and (self.state['best_dev'] is None or score > self.state['best_dev']['score']):
            self.state['best_dev'] = {'checkpoint': stem.name, 'score': score, 'new_steps': self.new_steps()}
        print(f"[V06 dev] {stem.name} level {self.lam:.2f}: STARTUP surge {st['st_surge_mm_06']:.1f} mm (V05-A {bs['st_surge_mm_06']:.1f}), "
              f"pitch +{st['st_pitch_max']:.1f}/{st['st_pitch_min']:.1f} deg (V05-A +{bs['st_pitch_max']:.1f}/{bs['st_pitch_min']:.1f}), "
              f"rate {st['st_rate_p_peak']:.0f} dps ({bs['st_rate_p_peak']:.0f}), roll {st['st_roll_absmax']:.1f} ({bs['st_roll_absmax']:.1f}), "
              f"stops2s {st['st_stop2s']:.3f} ({bs['st_stop2s']:.3f}), first step {st['first_step_success']:.2f} ({bs['first_step_success']:.2f}), "
              f"stall {st['stall']:.2f} | WALK legacy unsafe {lg['unsafe_goal']:.3f} ({bl['unsafe_goal']:.3f}), late {lg['unsafe_late']:.3f} "
              f"({bl['unsafe_late']:.3f}), hard/td {max(st['hard25_per_td'], lg['hard25_per_td']):.4f}, forward {lg['forward_m']:.2f} "
              f"({bl['forward_m']:.2f}); score {score:.2f}" + (f"  BAD: {'; '.join(why)}" if bad else '') + (f"  WARN: {'; '.join(warns)}" if warn else ''),
              flush=True)
        if stop:
            self.stop = 'guard (2 consecutive BAD): ' + '; '.join(why)

    def _write(self):
        self.state.update({'stopped': self.stop, 'new_steps': self.new_steps() if self.origin is not None else 0, 'v06_level': self.lam,
                           'updated': time.time()})
        (self.dir / 'v06_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop = self.health.reason
        for info in self.locals.get('infos', []):
            v = info.get('v06')
            if v:
                for k in ('surge_max_mm', 'pitch_max', 'pitch_min', 'fell_window', 'cont_fell', 'cost_surge', 'cost_att', 'cost_stall', 'cost_effort'):
                    self.logger.record_mean(f'v06_ep/{k}_{v["kind"]}', float(v[k]))
        if not self.stop and self.new_steps() >= self.next_ck:
            self.next_ck += self.every
            stem = self._save()
            if self.guard_on:
                self._guard(stem)
            self._write()
        if self.stop:
            print(f'[V06] STOPPING: {self.stop}', flush=True)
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
        from v06_env import V06StartupEnv
        env = Monitor(V06StartupEnv(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def build(a, run_dir, n_envs, vec_cls):
    """-> (model, venv, cfg_d, info, v4, base_model). Shared by training, --dry-run and the preflight."""
    import importlib.util
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from blue_bot_rl.policy import AsymmetricActorCritic
    for f in source_files():
        if not f.exists():
            raise SystemExit(f'missing {f}')
    cfg_d = v06_config()
    mz, vz, _, _ = source_files()
    base = PPO.load(str(mz), device='cpu')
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
    S.zero_actor_output(model.policy)
    push_state(venv, 0.0)
    spec = importlib.util.spec_from_file_location('v4_train', ROOT / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v4)
    info = {'experiment': 'V06-A Stable Startup', 'version': 'V06-A-1', 'architecture': 'frozen V05-A 450K + learned startup correction (residual, 0-2.5 s)',
            'parent': str(mz), 'parent_vecnormalize': str(vz), 'parent_curriculum': str(source_files()[2]), 'parent_config': str(source_files()[3]),
            'ppo': ppo, 'init_std': a.init_std, 'applied_std': S.K * a.init_std, 'K': S.K, 'window_s': [S.W_FULL_S, S.W_END_S],
            'critic_warmup': a.critic_warmup, 'lam_ramp': LAM_RAMP, 'timesteps': a.timesteps, 'ckpt_every': a.ckpt_every, 'guard': GUARD, 'dev': DEV,
            'kl_max': KL_MAX, 'v06': cfg_d['robust']['v06'], 'obs_dim': S.OBS_DIM, 'actor_obs_dim': S.ACTOR_DIM, 'simulation_only': True}
    return model, venv, cfg_d, info, v4, base


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--timesteps', type=int, default=500_000)
    p.add_argument('--ckpt-every', type=int, default=50_000)
    p.add_argument('--n-envs', type=int, default=8)
    p.add_argument('--rollout', type=int, default=4096)
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.01)
    p.add_argument('--n-epochs', type=int, default=5)
    p.add_argument('--init-std', type=float, default=0.15, help='correction std; applied std = K x this (must be <= 0.10)')
    p.add_argument('--critic-warmup', type=int, default=40960)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dry-run', action='store_true', help='build everything, check, and stop BEFORE model.learn (no training)')
    return p


def check_args(a):
    if a.lr > 3e-5 or a.clip_range > 0.1 or a.target_kl > 0.01 or not 0 < S.K * a.init_std <= 0.10:
        raise SystemExit('conservative PPO only: lr <= 3e-5, clip <= 0.1, target KL <= 0.01, applied std K x init std <= 0.10')
    if not 50_000 <= a.timesteps <= 1_000_000:
        raise SystemExit('the V06-A pilot is limited to 50k .. 1,000,000 learner steps')
    run_dir = Path(a.run_dir).resolve()
    if any(run_dir == ROOT / 'runs_v2' / n or (ROOT / 'runs_v2' / n) in run_dir.parents for n in PROTECTED):
        raise SystemExit(f'{run_dir} is a protected run directory')
    return run_dir


def dry_run(a):
    """no PPO update, nothing written: builds the real envs / policies / normalizer and checks them."""
    import torch as th
    from stable_baselines3.common.vec_env import DummyVecEnv
    model, venv, cfg_d, info, v4, base = build(a, None, 2, DummyVecEnv)
    w = venv.envs[0].env                                     # Monitor -> V06StartupEnv
    obs = venv.reset()
    max_delta, max_vdiff, fin, n_end, kinds = 0.0, 0.0, True, 0, []
    for k in range(300):
        act, _ = model.predict(obs, deterministic=True)
        max_delta = max(max_delta, float(np.abs(act).max()))
        if k < 40:                                           # the learner's critic == V05-A's critic on the base inputs
            x = th.as_tensor(obs, dtype=th.float32)
            bx = th.cat([x[:, :S.N_BASE_ACTOR], x[:, S.ACTOR_DIM:]], dim=1)
            with th.no_grad():
                max_vdiff = max(max_vdiff, float((model.policy.predict_values(x) - base.policy.predict_values(bx)).abs().max()))
        obs, r, d, infos = venv.step(act)
        fin &= bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(r)))
        for i in infos:
            if 'v06' in i:
                n_end += 1
                kinds.append(i['v06']['kind'])
    # composite == V05-A on the same state (zero correction): compare applied actions inside the wrapper
    w.reset(seed=123)
    same = 0.0
    for _ in range(60):
        bn = w._bn
        a_b = base.predict(bn[None], deterministic=True)[0][0]
        same = max(same, float(np.abs(a_b - w._a_base).max()))
        w.step(np.zeros(8))
    parent_cfg = json.loads(source_files()[3].read_text())
    perm, sign, ap, as_ = S.extended_mirror(base.policy)
    checks = {'obs_dim': int(model.observation_space.shape[0]), 'actor_obs_dim': int(model.policy_kwargs['actor_obs_dim']),
              'action_dim': int(model.action_space.shape[0]), 'zero_correction_max_abs': max_delta,
              'critic_equals_v05a_max_abs': max_vdiff, 'frozen_base_action_matches_v05a': same, 'finite_300_steps': fin,
              'episodes_ended': n_end, 'start_kinds': {k: kinds.count(k) for k in set(kinds)},
              'config_identical_except_v06': {k: v for k, v in cfg_d['robust'].items() if k != 'v06'} == parent_cfg['robust']
                                             and {k: v for k, v in cfg_d.items() if k != 'robust'} == {k: v for k, v in parent_cfg.items() if k != 'robust'},
              'mirror_perm_valid': sorted(perm.tolist()) == list(range(S.OBS_DIM)),
              'reward_norm_from_v05a': [float(venv.ret_rms.mean), float(venv.ret_rms.var)], 'applied_std': info['applied_std'],
              'learner_params': int(sum(p.numel() for p in model.policy.parameters())), 'base_trainable': False}
    ok = (checks['obs_dim'] == S.OBS_DIM and checks['actor_obs_dim'] == S.ACTOR_DIM and checks['action_dim'] == 8 and max_delta == 0.0
          and max_vdiff < 1e-4 and same < 1e-6 and fin and n_end >= 2 and checks['config_identical_except_v06'] and checks['mirror_perm_valid']
          and checks['applied_std'] <= 0.10)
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
    from blue_bot_rl.v2.callbacks_goal31 import CriticWarmup
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    model, venv, cfg_d, info, v4, _ = build(a, run_dir, a.n_envs, SubprocVecEnv)
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'command_{stamp}.json').write_text(json.dumps({'argv': sys.argv, 'cwd': os.getcwd(), 'pid': os.getpid()}, indent=2))
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({**info, 'started': stamp, 'pid': os.getpid()}, indent=2, default=str) + '\n')
    sched = V06Schedule(run_dir, cfg_d, every=a.ckpt_every, workers=a.workers)
    sched.health = v4.PPOHealth(model, run_dir, kl_max=KL_MAX)
    print(f"V06-A: frozen {info['parent']} + startup correction -> {run_dir}; {a.timesteps:,} learner steps", flush=True)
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
                'best_dev': sched.state['best_dev']}
        (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
        print(f'saved {run_dir}; ' + (f'STOPPED: {sched.stop}' if sched.stop else 'budget finished') + f'; {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
