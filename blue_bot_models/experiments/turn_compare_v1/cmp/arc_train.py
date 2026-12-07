#!/usr/bin/env python3
"""turn_compare_v1 Phase 1 PPO for the ARC candidates (SIMULATION ONLY). Prepared and preflighted here; launched by the user.

    .venv/bin/python experiments/turn_compare_v1/cmp/arc_train.py --branch B --run-dir experiments/turn_compare_v1/runs/B1 --steps 3000000
    .venv/bin/python experiments/turn_compare_v1/cmp/arc_train.py --branch C --run-dir experiments/turn_compare_v1/runs/C1 --steps 3000000
    .venv/bin/python experiments/turn_compare_v1/cmp/arc_train.py --branch B --preflight      # whole path, tiny budget, scratch dir

B and C are IDENTICAL except the radius (B 0.20 m, C 0.30 m): same frozen walker, same scripted arc parameters, same learner
architecture (arc_policy: 126 Pi inputs -> 8 joint residuals x 0.3 + 1 steering offset x 10 deg, mirror-symmetric, zero output
layer = the scripted arc at step 0), same observations, same reward formula, same PPO settings and budget as Pilot A.
FROZEN: the walker (verified NumPy export, read-only arrays, hash-checked in every worker) and stop_and_stand_v1's stand
controller (scripted). No VecNormalize.
HARD ASSERTIONS before learn() and at every checkpoint (any failure aborts):
  A1 the optimiser holds exactly this learner's parameters and nothing else;
  A2 the walker's normalisation and weights are read-only and hash-identical to portable/v06b3a_300k in every worker;
  A3 every protected file (integrity/protected_before.json: package, stop_and_stand_v1, turn_in_place_v1 incl. Pilot A) matches;
  A4 the run directory is new and outside every protected folder;
  A5 training (ARC_TRAIN) and gate (CMP_SELECT) seeds never touch CMP_FINAL (nor any turn_in_place_v1 / stop_and_stand_v1 block).
CURRICULUM: +-15 -> +-45 -> +-90 deg (target x U(0.8, 1.2), 30 % revisits). Every 50K: checkpoint, export, gate on the current
stage, left and right separately, matched CMP_SELECT pairs, frozen arc criteria. Two consecutive passes -> mastered/arc_<A>deg/,
advance. OUTPUT: <run>/checkpoints/arc_<branch>_<N>k.{zip,actor.npz,json}, gates.jsonl, train_log.csv, mastered/, config.json, DONE.json.
REWARD (one formula for both radii; tolerances scale with the branch's own arc exactly as the criteria do):
  + progress   2.0 per deg of heading progress toward the target                                 (Pilot A's term)
  - path       0.5 x min(max(arc deviation - 10 mm, 0) / 30 mm, 4)                                (Pilot A's distance term, measured from the arc)
  - slip, tilt, action size, time                                                                (Pilot A's terms)
  + HOLD_HOME  20 x exp(-(heading error / 2 deg)^2) x exp(-endpoint error / P2 limit)              (Pilot A's bonus with the endpoint)
  - hold drift 10 x min(drift / 5 mm, 4); unsafe -100; timeout -20
"""
import argparse
import csv
import hashlib
import importlib.util as _ilu
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402
import arc_policy as AP  # noqa: E402
import arc_criteria as AC  # noqa: E402
from arc_controller import ArcTurnV1  # noqa: E402
from sas_controller import WALKER_DIR  # noqa: E402
_spec = _ilu.spec_from_file_location('cmp_integrity', HERE / 'integrity.py')
INT = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(INT)

STAGES = [15.0, 45.0, 90.0]
N_PRIV = 16
PPO_CFG = dict(lr=1e-4, n_steps=1024, batch=1024, epochs=10, clip=0.2, target_kl=0.02, gamma=0.99, gae=0.95, log_std=math.log(0.15),
               pi=(128, 128), vf=(256, 256), ent=0.0)                                   # = Pilot A
PLAN = dict(pre_hold_s=0.5, angle_jitter=(0.8, 1.2), p_revisit=0.3, post_hold_s=2.0, timeout_pad_s=10.0)   # = Pilot A
REWARD = dict(progress=2.0, progress_scale_deg=1.0, path=0.5, path_free=0.010, path_scale=0.03, slip=0.3, slip_scale=0.02,
              tilt=0.3, tilt_scale=4.0, act=0.05, time=0.02, hold_bonus=20.0, hold_err_deg=2.0,
              hold_drift=10.0, hold_drift_scale=0.005, unsafe=-100.0, timeout=-20.0)
GATE = dict(n_per_cell=4, consecutive=2, workers=7)                                        # = Pilot A
FORCE_MASTERY = False
PROTECTED_DIRS = ('repo', 'portable', 'calibration', 'results', 'env', 'tools')


def walker_hash(walker):
    h = hashlib.sha256()
    for a in (walker.base, walker.startup, walker.cruise):
        for arr in (a.mean, a.var, *a.W, *a.b):
            h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def freeze_walker(walker):
    for a in (walker.base, walker.startup, walker.cruise):
        for arr in (a.mean, a.var, *a.W, *a.b):
            arr.flags.writeable = False


def reference_walker_hash():
    from bluebot_portable import Controller
    return walker_hash(Controller(WALKER_DIR))


class LearnerHook:
    def __call__(self, obs, feats, a_base):
        raise RuntimeError('training drives tick_prepare / tick_finish directly')


def make_env_cls():
    import gymnasium as gym
    from gymnasium import spaces

    class ArcEnv(gym.Env):
        def __init__(self, radius, worker=0, seed_offset=0):
            super().__init__()
            self.R = float(radius)
            self.observation_space = spaces.Box(-np.inf, np.inf, (AP.N_ACTOR + N_PRIV,), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (AP.N_ACT,), np.float32)
            self.rng = np.random.default_rng([CS.SEEDS['ARC_TRAIN'], worker, seed_offset, int(round(1000 * self.R))])
            self.worker, self.seed_offset, self.n_ep, self.stage = worker, seed_offset, 0, 0
            self.hook = LearnerHook()
            self.ctl, self.wh, self.pending = None, None, {}

        def walker_hash(self):
            return walker_hash(self.ctl.walker) if self.ctl is not None else self.wh

        def set_stage(self, s):
            self.stage = int(s)
            return self.stage

        def _new_controller(self):
            ctl = ArcTurnV1(self.R, turn_policy=self.hook)
            freeze_walker(ctl.walker)
            h = walker_hash(ctl.walker)
            if self.wh is not None and h != self.wh:
                raise RuntimeError('walker parameters / normalisation changed')
            self.wh = h
            return ctl

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            r = self.rng
            while True:
                self.n_ep += 1
                cell = CS.CELL_NAMES[int(r.integers(len(CS.CELL_NAMES)))]
                sd = CS.SEEDS['ARC_TRAIN'] + 50_000 * self.worker + 1_000_000 * self.seed_offset + self.n_ep
                assert sd < CS.SEEDS['ARC_TRAIN'] + CS.TRAIN_SPAN
                self.plant = CS.TurnPlant(cell, sd)
                if self.plant.standable:
                    break
            self.ctl = self._new_controller()
            self.ctl.begin(self.plant.obs, self.plant.yaw())
            st = self.stage if (self.stage == 0 or r.uniform() >= PLAN['p_revisit']) else int(r.integers(self.stage))
            A = STAGES[st] * float(r.uniform(*PLAN['angle_jitter']))
            self.target = math.radians(A) * (1.0 if r.uniform() < 0.5 else -1.0)
            self.cell, self.A = cell, A
            self.poly = CS.arc_polyline(self.R, self.target)
            self.end = CS.arc_point(self.R, self.target)
            self.end_tol = AC.limits(A, self.R)['P2'] / 1000.0
            for _ in range(int(round(PLAN['pre_hold_s'] / self.plant.dt))):
                self._full_tick()
                if self.plant.done:
                    return self.reset()
            S = self.plant.sim_state()
            self.yaw0, self.xy0 = S['yaw_u'], S['xy'].copy()
            self.p_ref, self.r_ref = S['pitch'], S['roll']
            self.rem_prev = abs(self.target)
            e = (self.ctl.turn_left if self.target > 0 else self.ctl.turn_right)(abs(math.degrees(self.target)), command_id='T')
            assert e['accepted'], e
            self.t_cmd = self.plant.env.episode.t
            self.t_max = PLAN['timeout_pad_s'] + 30.0 + 0.8 * A
            self._prepare()
            return self._obs(), {}

        def _full_tick(self):
            req = self.ctl.pre_tick(self.plant.dt)
            obs = self.plant.apply_reset(req)
            out = self.ctl.tick(obs, self.plant.yaw(), self.plant.dt)
            self.plant.step(out)

        def _prepare(self):
            req = self.ctl.pre_tick(self.plant.dt)
            obs = self.plant.apply_reset(req)
            self.pending = self.ctl.tick_prepare(obs, self.plant.yaw(), self.plant.dt)

        def _pos(self, S):
            return CS.to_start_frame(S['xy'], self.xy0, self.yaw0)

        def _obs(self):
            c, p = self.ctl, self.pending
            x = AP.features(c.walker, p['obs'], p['feats'], p['a']) if p.get('feats') is not None else np.zeros(AP.N_ACTOR, np.float32)
            S, e = self.plant.sim_state(), self.plant.env
            P = self._pos(S)
            rem = self.target - (S['yaw_u'] - self.yaw0)
            dev = CS.dist_to_polyline(P, self.poly)
            priv = np.array([rem, P[0] / 0.05, P[1] / 0.05, dev / 0.05, (self.end[0] - P[0]) / 0.05, (self.end[1] - P[1]) / 0.05,
                             *e.body_velocity_robot(), S['load_l'], S['load_r'], *np.asarray(e.tracker.slip_speed, float) / 0.05,
                             (S['pitch'] - self.p_ref) / 5, self.plant.friction, self.plant.kp_mean / 15.0], np.float32)
            assert len(priv) == N_PRIV
            return np.concatenate([x, priv]).astype(np.float32)

        def _post_hold(self):
            S0 = self.plant.sim_state()
            xy0, worst = S0['xy'].copy(), 0.0
            for _ in range(int(round(PLAN['post_hold_s'] / self.plant.dt))):
                self._full_tick()
                if self.plant.done:
                    return None
                worst = max(worst, float(np.linalg.norm(self.plant.sim_state()['xy'] - xy0)))
            return worst

        def _hold_reward(self, r, info):
            R = REWARD
            S = self.plant.sim_state()
            err = math.degrees(abs(self.target - (S['yaw_u'] - self.yaw0)))
            end_err = float(np.linalg.norm(self._pos(S) - self.end))
            drift = self._post_hold()
            if drift is None:
                return self._zero_obs(), float(r + R['unsafe']), True, False, {**info, 'unsafe': self.plant.reason}
            r += R['hold_bonus'] * math.exp(-(err / R['hold_err_deg']) ** 2) * math.exp(-end_err / self.end_tol)
            r -= R['hold_drift'] * min(drift / R['hold_drift_scale'], 4.0)
            info.update(err_deg=err, end_mm=1000 * end_err, hold=True)
            return self._zero_obs(), float(r), True, False, info

        def step(self, action):
            R = REWARD
            self.a = np.asarray(action, float)
            out = self.ctl.tick_finish(self.pending, AP.scale(self.a) if self.pending.get('feats') is not None else None)
            self.plant.step(out)
            info = {'A': self.A, 'cell': self.cell}
            if self.plant.done:
                return self._zero_obs(), R['unsafe'], True, False, {**info, 'unsafe': self.plant.reason}
            S = self.plant.sim_state()
            rem = abs(self.target - (S['yaw_u'] - self.yaw0))
            dev = CS.dist_to_polyline(self._pos(S), self.poly)
            tilt = math.hypot(S['pitch'] - self.p_ref, S['roll'] - self.r_ref)
            slip = float(np.mean(self.plant.env.tracker.slip_speed))
            r = R['progress'] * math.degrees(self.rem_prev - rem) / R['progress_scale_deg']
            r -= R['path'] * min(max(dev - R['path_free'], 0.0) / R['path_scale'], 4.0)
            r -= R['slip'] * min((slip / R['slip_scale']) ** 2, 4.0) + R['tilt'] * min((tilt / R['tilt_scale']) ** 2, 4.0)
            r -= R['act'] * float(np.sum(np.square(self.a))) + R['time']
            self.rem_prev = rem
            if self.ctl.status() == self.ctl.HOLD_HOME:
                return self._hold_reward(r, info)
            if self.plant.env.episode.t - self.t_cmd > self.t_max:
                return self._zero_obs(), float(r + R['timeout']), False, True, {**info, 'timeout': True}
            self._prepare()
            return self._obs(), float(r), False, False, info

        def _zero_obs(self):
            return np.zeros(AP.N_ACTOR + N_PRIV, np.float32)

    return ArcEnv


def make_policy_cls():
    import torch as th
    from stable_baselines3.common.policies import ActorCriticPolicy

    class SplitExtractor(th.nn.Module):
        """actor sees ONLY the first N_ACTOR (Pi-available) inputs; the critic also sees the privileged simulator features."""
        def __init__(self, n_in, n_actor, pi, vf):
            super().__init__()
            self.n_actor = n_actor
            L = lambda dims: th.nn.Sequential(*[m for a, b in zip(dims[:-1], dims[1:]) for m in (th.nn.Linear(a, b), th.nn.Tanh())])
            self.policy_net, self.value_net = L((n_actor, *pi)), L((n_in, *vf))
            self.latent_dim_pi, self.latent_dim_vf = pi[-1], vf[-1]

        def forward(self, f):
            return self.forward_actor(f), self.forward_critic(f)

        def forward_actor(self, f):
            return self.policy_net(f[:, :self.n_actor])

        def forward_critic(self, f):
            return self.value_net(f)

    class ArcPolicy(ActorCriticPolicy):
        """mean(x) = 1/2 [f(x) + M_a f(M_x x)]: exactly mirror-symmetric (left arc <-> right arc)."""
        ARC_TAG = 'turn_compare_v1 arc'

        def __init__(self, *args, mirror=None, **kw):
            super().__init__(*args, **kw)
            perm, sign, aperm, asign = mirror
            n_tot = self.observation_space.shape[0]
            perm = list(perm) + list(range(len(perm), n_tot))
            sign = list(sign) + [1.0] * (n_tot - len(sign))
            self.register_buffer('obs_perm', th.as_tensor(perm, dtype=th.long))
            self.register_buffer('obs_sign', th.as_tensor(sign, dtype=th.float32))
            self.register_buffer('act_perm', th.as_tensor(list(aperm), dtype=th.long))
            self.register_buffer('act_sign', th.as_tensor(list(asign), dtype=th.float32))

        def _build_mlp_extractor(self):
            self.mlp_extractor = SplitExtractor(self.features_dim, AP.N_ACTOR, PPO_CFG['pi'], PPO_CFG['vf'])

        def _mean(self, obs):
            f = self.extract_features(obs)
            f = f[0] if isinstance(f, tuple) else f
            return self.action_net(self.mlp_extractor.forward_actor(f))

        def _dist(self, obs):
            m = self._mean(obs)
            mm = self._mean(obs[:, self.obs_perm] * self.obs_sign)
            mean = 0.5 * (m + mm[:, self.act_perm] * self.act_sign)
            log_std = 0.5 * (self.log_std + self.log_std[self.act_perm])
            return self.action_dist.proba_distribution(mean, log_std)

        def forward(self, obs, deterministic=False):
            d = self._dist(obs)
            a = d.get_actions(deterministic=deterministic)
            return a.reshape((-1, *self.action_space.shape)), self.predict_values(obs), d.log_prob(a)

        def evaluate_actions(self, obs, actions):
            d = self._dist(obs)
            return self.predict_values(obs), d.log_prob(actions), d.entropy()

        def get_distribution(self, obs):
            return self._dist(obs)

    return ArcPolicy


def build(radius, workers, seed_offset=0):
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from bluebot_portable import Controller
    th.set_num_threads(1)
    Env = make_env_cls()
    venv = SubprocVecEnv([(lambda i=i: Env(radius, i, seed_offset)) for i in range(workers)], start_method='spawn')
    perm, sign, aperm, asign = AP.mirror_maps(Controller(WALKER_DIR))
    P = PPO_CFG
    model = PPO(make_policy_cls(), venv, learning_rate=P['lr'], n_steps=P['n_steps'], batch_size=P['batch'], n_epochs=P['epochs'],
                clip_range=P['clip'], target_kl=P['target_kl'], gamma=P['gamma'], gae_lambda=P['gae'], ent_coef=P['ent'],
                policy_kwargs=dict(log_std_init=P['log_std'], mirror=(perm.tolist(), sign.tolist(), aperm.tolist(), asign.tolist())),
                device='cpu', seed=CS.SEEDS['ARC_TRAIN'] + seed_offset, verbose=0)
    with th.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
    return model, venv


def assert_frozen(model, venv, ref_hash):
    pol = model.policy
    assert getattr(pol, 'ARC_TAG', None) == 'turn_compare_v1 arc', 'policy is not the arc learner'
    opt_ids = [id(p) for g in pol.optimizer.param_groups for p in g['params']]
    named = dict(pol.named_parameters())
    assert len(opt_ids) == len(set(opt_ids)), 'duplicate optimiser parameters'
    assert set(opt_ids) == {id(p) for p in named.values()}, 'optimiser parameters differ from the arc learner'
    allowed = ('mlp_extractor.policy_net.', 'mlp_extractor.value_net.', 'action_net.', 'value_net.', 'log_std')
    assert all(n.startswith(allowed) for n in named), f'unexpected parameters {[n for n in named if not n.startswith(allowed)]}'
    assert pol.mlp_extractor.policy_net[0].in_features == AP.N_ACTOR, 'actor input is not the Pi-available set'
    from stable_baselines3.common.vec_env import VecNormalize
    assert not isinstance(venv, VecNormalize), 'the learner must not use VecNormalize'
    hs = venv.env_method('walker_hash')
    assert all(h == ref_hash for h in hs if h is not None), f'walker normalisation / weights differ in a worker: {hs}'
    return {'optimizer_tensors': len(opt_ids), 'learner_parameters': int(sum(p.numel() for p in named.values())),
            'param_names': sorted(named), 'walker_hash': ref_hash, 'workers_checked': len(hs)}


def assert_seeds():
    """A5: ARC_TRAIN and CMP_SELECT never overlap CMP_FINAL, nor the earlier experiments' blocks (which all end below 104M)."""
    S = CS.SEEDS
    final = (S['CMP_FINAL'], S['CMP_FINAL'] + 6 * 1000 + 100_000)
    sel = (S['CMP_SELECT'], S['CMP_SELECT'] + 6 * 1000 + 100_000)
    train = (S['ARC_TRAIN'], S['ARC_TRAIN'] + CS.TRAIN_SPAN)
    older = (0, 104_000_000)
    for a, b in ((sel, final), (train, final), (train, sel), (train, older), (sel, older), (final, older)):
        assert a[1] <= b[0] or b[1] <= a[0], f'seed ranges overlap {a} {b}'
    return {'final': final, 'select': sel, 'train': train}


def gate(radius, npz, A, n, workers):
    import cmp_scenarios as SC
    cand = {'name': 'gate', 'kind': 'arc', 'radius': radius, 'policy': str(npz) if npz else None}
    rows = SC.run_many(SC.matched_tasks(cand, 'CMP_SELECT', n, A, post_hold_s=5.0, sweep=False), workers)
    res = AC.evaluate(rows, A, radius)
    brief = {d: {k: round(v['value'], 3) for k, v in res[d].items() if not k.startswith('_')} for d in ('left', 'right')}
    fails = {d: [k for k, v in res[d].items() if not k.startswith('_') and not v['pass']] for d in ('left', 'right')}
    if FORCE_MASTERY:
        res = {**res, 'mastered': True, 'left': {**res['left'], '_pass_gate': True}, 'right': {**res['right'], '_pass_gate': True}}
    return {'angle': A, 'mastered': res['mastered'], 'left_pass': res['left']['_pass_gate'], 'right_pass': res['right']['_pass_gate'],
            'fails': fails, 'values': brief, 'excluded_not_standable': res['excluded_not_standable'], 'errors': res['errors'],
            'n_left': res['left']['_n'], 'n_right': res['right']['_n']}


def train(a, ref, run, steps, every, gate_n):
    from stable_baselines3.common.callbacks import BaseCallback
    radius = CS.RADII[a.branch]
    tag = f'arc_{a.branch}'
    (run / 'checkpoints').mkdir(parents=True)
    (run / 'mastered').mkdir()
    model, venv = build(radius, a.workers, seed_offset=a.seed_offset)
    info = assert_frozen(model, venv, ref)
    seeds = assert_seeds()
    from arc_controller import DEFAULTS as ARC_DEFAULTS, K_STEER
    cfg = {'version': 'turn_compare_v1 Phase 1 arc PPO', 'branch': a.branch, 'radius_m': radius, 'ppo': PPO_CFG, 'plan': PLAN, 'reward': REWARD,
           'stages_deg': STAGES, 'gate': {**GATE, 'n_per_cell': gate_n}, 'k_learn': AP.K_LEARN, 'k_steer_rad': K_STEER,
           'arc_params': ARC_DEFAULTS, 'n_actor_inputs': AP.N_ACTOR, 'n_actions': AP.N_ACT, 'n_priv': N_PRIV, 'cells': CS.CELLS, 'steps': steps,
           'workers': a.workers, 'every': every, 'walker': str(WALKER_DIR), 'frozen_check': info, 'seed_ranges': seeds,
           'criteria_sha': AC.check_frozen()['sha256'], 'init_from': None, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    (run / 'config.json').write_text(json.dumps(cfg, indent=1, default=str))
    print(f"[{tag}] radius {radius:.2f} m. A1-A5 passed: optimiser holds only the {info['learner_parameters']} arc-learner parameters "
          f"({info['optimizer_tensors']} tensors); walker frozen in {info['workers_checked']} workers; protected files match; "
          f"CMP_FINAL seeds untouched", flush=True)
    bg = gate(radius, None, STAGES[0], gate_n, GATE['workers'])
    (run / 'gates.jsonl').open('a').write(json.dumps({'steps': 0, 'stage': 0, 'baseline': True, **bg}, default=float) + '\n')
    print(f"[{tag}] scripted arc on the {STAGES[0]:.0f} deg gate: left {'PASS' if bg['left_pass'] else 'fail'}, "
          f"right {'PASS' if bg['right_pass'] else 'fail'}; fails {bg['fails']}", flush=True)

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next, self.t0, self.cur = every, time.time(), np.zeros(a.workers)
            self.ep_r, self.ep_unsafe, self.ep_err, self.ep_end = [], [], [], []
            self.stage, self.streak, self.mastered = 0, 0, {}
            self.log = open(run / 'train_log.csv', 'w', newline='')
            self.w = csv.writer(self.log)
            self.w.writerow(['steps', 'elapsed_s', 'steps_per_s', 'stage_deg', 'episodes', 'mean_return', 'unsafe_rate', 'hold_err_deg',
                             'hold_end_err_mm', 'approx_kl', 'explained_var', 'gate_left', 'gate_right', 'streak'])

        def _on_step(self):
            self.cur += self.locals['rewards']
            for i, (d, inf) in enumerate(zip(self.locals['dones'], self.locals['infos'])):
                if d:
                    self.ep_r.append(float(self.cur[i]))
                    self.ep_unsafe.append(float('unsafe' in inf))
                    if 'err_deg' in inf:
                        self.ep_err.append(float(inf['err_deg']))
                        self.ep_end.append(float(inf['end_mm']))
                    self.cur[i] = 0.0
            if self.num_timesteps >= self.next:
                self._ckpt()
                self.next += every
            return True

        def _ckpt(self):
            k = self.num_timesteps // 1000
            stem = run / 'checkpoints' / f'{tag}_{k}k'
            self.model.save(str(stem) + '.zip')
            AP.export_sb3(str(stem) + '.zip', str(stem) + '.actor.npz')
            info2 = assert_frozen(self.model, self.training_env, ref)
            integ = INT.verify(write=False, quiet=True)
            assert integ['ok'], f"A3 protected files changed during training: {integ['mismatch']}"
            A = STAGES[self.stage]
            g = gate(radius, str(stem) + '.actor.npz', A, gate_n, GATE['workers'])
            self.streak = self.streak + 1 if g['mastered'] else 0
            el = time.time() - self.t0
            lg = self.model.logger.name_to_value
            num = lambda v: float(v) if isinstance(v, (int, float, np.floating, np.integer)) else ''
            mean = lambda x: round(float(np.mean(x[-200:])), 3) if x else ''
            row = [int(self.num_timesteps), round(el), round(self.num_timesteps / el, 1), A, len(self.ep_r), mean(self.ep_r), mean(self.ep_unsafe),
                   mean(self.ep_err), mean(self.ep_end), num(lg.get('train/approx_kl')), num(lg.get('train/explained_variance')),
                   int(g['left_pass']), int(g['right_pass']), self.streak]
            self.w.writerow(row)
            self.log.flush()
            with (run / 'gates.jsonl').open('a') as f:
                f.write(json.dumps({'steps': int(self.num_timesteps), 'stage': self.stage, 'checkpoint': stem.name, 'streak': self.streak, **g},
                                   default=float) + '\n')
            Path(str(stem) + '.json').write_text(json.dumps({'steps': int(self.num_timesteps), 'elapsed_s': float(el), 'stage_deg': float(A),
                                                             'walker_hash': info2['walker_hash'], 'protected_match': bool(integ['ok']),
                                                             'gate': g, 'log': row}, indent=1, default=float))
            vl, vr = g['values']['left'], g['values']['right']
            print(f"[{tag}] {stem.name}: stage {A:.0f} deg, gate L {'PASS' if g['left_pass'] else 'fail'} / R {'PASS' if g['right_pass'] else 'fail'}"
                  f" (streak {self.streak}/{GATE['consecutive']}), heading p95 L/R {vl['H1_p95_abs_err']}/{vr['H1_p95_abs_err']} deg, "
                  f"endpoint p95 {vl['P2_end_err_p95_mm']}/{vr['P2_end_err_p95_mm']} mm, unsafe {vl['T5_unsafe_rate']}/{vr['T5_unsafe_rate']}, "
                  f"{row[2]} steps/s", flush=True)
            if self.streak >= GATE['consecutive']:
                dst = run / 'mastered' / f'arc_{A:.0f}deg'
                dst.mkdir()
                for ext in ('.zip', '.actor.npz', '.json'):
                    shutil.copy2(str(stem) + ext, dst / (stem.name + ext))
                self.mastered[f'{A:.0f}'] = stem.name
                print(f"[{tag}] MASTERED +-{A:.0f} deg (both directions, {GATE['consecutive']} consecutive gates) -> {dst}", flush=True)
                if self.stage + 1 < len(STAGES):
                    self.stage += 1
                    self.streak = 0
                    self.training_env.env_method('set_stage', self.stage)
                    print(f"[{tag}] advancing to +-{STAGES[self.stage]:.0f} deg", flush=True)

    cb = CB()
    model.learn(total_timesteps=steps, callback=cb)
    if model.num_timesteps >= cb.next - every + 1000:
        cb._ckpt()
    end = INT.verify(write=False, quiet=True)
    final = assert_frozen(model, venv, ref)
    (run / 'DONE.json').write_text(json.dumps({'steps': int(model.num_timesteps), 'branch': a.branch, 'radius_m': radius,
                                               'protected_match': bool(end['ok']), 'walker_hash': final['walker_hash'], 'mastered': cb.mastered,
                                               'final_stage_deg': STAGES[cb.stage], 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    assert end['ok'], f"protected files changed during training: {end['mismatch']}"
    print(f"[{tag}] DONE; mastered {cb.mastered or 'none'}; protected files still match; walker unchanged", flush=True)
    venv.close()
    return cb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--branch', required=True, choices=sorted(CS.RADII))
    ap.add_argument('--run-dir', default=None)
    ap.add_argument('--steps', type=int, default=3_000_000)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--every', type=int, default=50_000)
    ap.add_argument('--gate-n', type=int, default=GATE['n_per_cell'])
    ap.add_argument('--seed-offset', type=int, default=0)
    ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    integ = INT.verify(write=False, quiet=True)
    assert integ['ok'], f"A3 protected files changed before training: {integ['mismatch']}"
    AC.check_frozen()
    ref = reference_walker_hash()
    if a.preflight:
        return preflight(a, ref)
    assert a.run_dir, '--run-dir is required'
    run = Path(a.run_dir).resolve()
    PKG = CS.PKG.resolve()
    assert not run.exists(), f'A4 {run} exists (new directory required; nothing is overwritten)'
    rel = run.relative_to(PKG) if str(run).startswith(str(PKG)) else None
    assert rel is None or (rel.parts[0] not in PROTECTED_DIRS and 'stop_and_stand_v1' not in rel.parts and 'turn_in_place_v1' not in rel.parts), \
        f'A4 {run} is inside a protected folder'
    train(a, ref, run, a.steps, a.every, a.gate_n)


def preflight(a, ref):
    import tempfile
    out = {'branch': a.branch, 'radius_m': CS.RADII[a.branch]}
    with tempfile.TemporaryDirectory(dir=str(EXP / 'results')) as td:
        run = Path(td) / 'preflight_run'
        a.workers = min(a.workers, 7)
        t0 = time.time()
        steps = 2 * PPO_CFG['n_steps'] * a.workers
        train(a, ref, run, steps=steps, every=PPO_CFG['n_steps'] * a.workers, gate_n=1)
        el = time.time() - t0
        ck = sorted((run / 'checkpoints').glob('*.zip'))
        gates = [json.loads(l) for l in (run / 'gates.jsonl').read_text().splitlines()]
        z0 = np.load(sorted((run / 'checkpoints').glob('*.actor.npz'))[0])
        out.update({'steps': steps, 'wall_s': el, 'steps_per_s_incl_updates_and_gates': steps / el, 'checkpoints': [p.name for p in ck],
                    'gates_logged': len(gates), 'baseline_gate': {k: gates[0][k] for k in ('left_pass', 'right_pass', 'fails')},
                    'done': json.loads((run / 'DONE.json').read_text()),
                    'output_layer_nonzero_after_training': float(np.abs(z0[f"W{int(z0['n_layers']) - 1}"]).max()) > 0,
                    'files': sorted(str(p.relative_to(run)) for p in run.rglob('*') if p.is_file())})
        from stable_baselines3 import PPO
        import torch as th
        m = PPO.load(str(ck[-1]), device='cpu')
        npol = AP.load_arc_policy(str(ck[-1].with_suffix('.actor.npz')))
        rng = np.random.default_rng(1)
        x = rng.normal(0, 1, (64, AP.N_ACTOR + N_PRIV)).astype(np.float32)
        with th.no_grad():
            mt = m.policy.get_distribution(th.as_tensor(x)).distribution.mean.numpy()
        mn = np.array([npol.mean(xi[:AP.N_ACTOR].astype(float)) for xi in x])
        out['torch_vs_numpy_max_abs'] = float(np.abs(mt - mn).max())
        assert out['torch_vs_numpy_max_abs'] < 1e-4, out['torch_vs_numpy_max_abs']
        global FORCE_MASTERY
        FORCE_MASTERY = True
        run2 = Path(td) / 'preflight_mastery'
        cb2 = train(a, ref, run2, steps=3 * PPO_CFG['n_steps'] * a.workers, every=PPO_CFG['n_steps'] * a.workers, gate_n=1)
        FORCE_MASTERY = False
        out['mastery_path'] = {'mastered': cb2.mastered, 'stage_after': STAGES[cb2.stage],
                               'mastered_files': sorted(str(p.relative_to(run2)) for p in (run2 / 'mastered').rglob('*') if p.is_file())}
        assert '15' in cb2.mastered and cb2.stage >= 1, out['mastery_path']
    end = INT.verify(write=False, quiet=True)
    out['A3_protected_match_after'] = bool(end['ok'])
    print(json.dumps(out, indent=1, default=str))
    (EXP / 'results' / f'ppo_preflight_{a.branch}.json').write_text(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main()
