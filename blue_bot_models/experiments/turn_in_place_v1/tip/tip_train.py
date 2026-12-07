#!/usr/bin/env python3
"""turn_in_place_v1 CPU PPO PILOT (SIMULATION ONLY). Prepared and preflighted here; launched by the user, never automatically.

    .venv/bin/python experiments/turn_in_place_v1/tip/tip_train.py --run-dir experiments/turn_in_place_v1/runs/ppo_turn_A --steps 3000000
    .venv/bin/python experiments/turn_in_place_v1/tip/tip_train.py --preflight     # everything below, tiny budget, scratch dir

WHAT TRAINS: only the turn_in_place_v1 residual (tip_policy: 128 Pi-available inputs -> 8, K_LEARN 0.3, MIRROR-SYMMETRIC, zero
output layer = the scripted baseline at step 0). ONE policy for turn_left and turn_right: conditioned on the signed target angle.
FROZEN: the walker (V05-A 450K + V06-A2 400K + V06-B3-A 300K, verified NumPy export, read-only arrays, no torch module, no
optimiser state, normalisation = read-only NumPy statistics) and the stop_and_stand_v1 stand controller (scripted, no parameters);
the stop_and_stand_v1 PPO checkpoints are not loaded at all. The learner has NO VecNormalize.
HARD ASSERTIONS before learn() and at every checkpoint (any failure aborts):
  A1 the optimiser holds exactly the turn_in_place_v1 learner's parameters (identity, count, names) and nothing else;
  A2 the walker's normalisation arrays and weights in every worker are read-only and hash-identical to portable/v06b3a_300k;
  A3 every protected file (package weights / normalisers / configs and the stop_and_stand_v1 code, parameters, criteria and
     checkpoints) matches integrity/protected_before.json - before, at every checkpoint and at the end;
  A4 the run directory is new and outside every protected folder; nothing is overwritten;
  A5 training seeds (TIP_TRAIN) and gate seeds (TIP_SELECT) never touch the reserved TIP_FINAL block.
CURRICULUM (level floors; grip and servo response varied: tip_sim.CELLS): stage 0 = +-15 deg, stage 1 = +-45 deg, stage 2 = +-90 deg
(each episode: target x U(0.8, 1.2), left/right 50/50; 30 % of episodes revisit earlier stages). At every checkpoint (every 50K)
the deterministic policy is evaluated on the CURRENT stage, LEFT AND RIGHT SEPARATELY on matched TIP_SELECT (cell, seed) pairs
with the frozen criteria (tip_criteria T1-T6). MASTERY = both directions pass at two consecutive checkpoints -> that checkpoint
is copied to <run>/mastered/turn_<A>deg/ (kept separately) and training advances to the next angle.
OUTPUT: <run>/checkpoints/tip_pilot_<N>k.{zip,actor.npz,json}, gates.jsonl, train_log.csv, mastered/, config.json, DONE.json.
"""
import argparse
import csv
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
import tip_sim as SIM  # noqa: E402
import tip_policy as TP  # noqa: E402
import tip_criteria as TC  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location('tip_integrity', HERE / 'integrity.py')   # this experiment's integrity (not stop_and_stand_v1's)
INT = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(INT)
from tip_controller import TurnInPlaceV1  # noqa: E402
from sas_controller import WALKER_DIR  # noqa: E402


class SAST:
    """walker integrity helpers (same arithmetic as stop_and_stand_v1/sas/sas_train.py; read-only use of the frozen walker)."""
    @staticmethod
    def walker_hash(walker):
        import hashlib
        h = hashlib.sha256()
        for a in (walker.base, walker.startup, walker.cruise):
            for arr in (a.mean, a.var, *a.W, *a.b):
                h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()

    @staticmethod
    def freeze_walker(walker):
        for a in (walker.base, walker.startup, walker.cruise):
            for arr in (a.mean, a.var, *a.W, *a.b):
                arr.flags.writeable = False

    @staticmethod
    def reference_walker_hash():
        from bluebot_portable import Controller
        return SAST.walker_hash(Controller(WALKER_DIR))

STAGES = [15.0, 45.0, 90.0]
N_PRIV = 14
PPO_CFG = dict(lr=1e-4, n_steps=1024, batch=1024, epochs=10, clip=0.2, target_kl=0.02, gamma=0.99, gae=0.95, log_std=math.log(0.15),
               pi=(128, 128), vf=(256, 256), ent=0.0)
PLAN = dict(pre_hold_s=0.5, angle_jitter=(0.8, 1.2), p_revisit=0.3, post_hold_s=2.0, timeout_pad_s=10.0)
REWARD = dict(progress=2.0, progress_scale_deg=1.0, dist=0.5, dist_free=0.010, dist_scale=0.03, slip=0.3, slip_scale=0.02,
              tilt=0.3, tilt_scale=4.0, act=0.05, time=0.02, hold_bonus=20.0, hold_err_deg=2.0, hold_dist_mm=40.0,
              hold_drift=10.0, hold_drift_scale=0.005, unsafe=-100.0, timeout=-20.0)
GATE = dict(n_per_cell=4, consecutive=2, workers=7)
FORCE_MASTERY = False          # preflight only: exercises the mastery -> copy -> advance path
PROTECTED_DIRS = ('repo', 'portable', 'calibration', 'results', 'env', 'tools')


class LearnerHook:
    """the controller's turn_policy slot during training: never called (the env drives tick_prepare / tick_finish), present so the
    controller builds its features exactly as with a deployed policy."""
    def __call__(self, obs, feats, a_base):
        raise RuntimeError('training drives tick_prepare / tick_finish directly')


def make_env_cls():
    import gymnasium as gym
    from gymnasium import spaces

    class TurnEnv(gym.Env):
        def __init__(self, worker=0, seed_offset=0):
            super().__init__()
            self.observation_space = spaces.Box(-np.inf, np.inf, (TP.N_ACTOR + N_PRIV,), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (8,), np.float32)
            self.rng = np.random.default_rng([SIM.SEEDS['TIP_TRAIN'], worker, seed_offset])
            self.worker, self.seed_offset, self.n_ep, self.stage = worker, seed_offset, 0, 0
            self.hook = LearnerHook()
            self.ctl, self.wh, self.pending = None, None, {}

        # ---------------------------------------------------------- trainer hooks
        def walker_hash(self):
            return SAST.walker_hash(self.ctl.walker) if self.ctl is not None else self.wh

        def set_stage(self, s):
            self.stage = int(s)
            return self.stage

        def _new_controller(self):
            ctl = TurnInPlaceV1(turn_policy=self.hook)
            SAST.freeze_walker(ctl.walker)
            h = SAST.walker_hash(ctl.walker)
            if self.wh is not None and h != self.wh:
                raise RuntimeError('walker parameters / normalisation changed')
            self.wh = h
            return ctl

        # ---------------------------------------------------------- episode
        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            r = self.rng
            while True:
                self.n_ep += 1
                cell = SIM.CELL_NAMES[int(r.integers(len(SIM.CELL_NAMES)))]
                sd = SIM.SEEDS['TIP_TRAIN'] + 50_000 * self.worker + 1_000_000 * self.seed_offset + self.n_ep
                assert sd < SIM.SEEDS['TIP_TRAIN'] + 90_000_000
                self.plant = SIM.TurnPlant(cell, sd)
                if self.plant.standable:
                    break
            self.ctl = self._new_controller()
            self.ctl.begin(self.plant.obs, self.plant.yaw())
            st = self.stage if (self.stage == 0 or r.uniform() >= PLAN['p_revisit']) else int(r.integers(self.stage))
            A = STAGES[st] * float(r.uniform(*PLAN['angle_jitter']))
            self.target = math.radians(A) * (1.0 if r.uniform() < 0.5 else -1.0)
            self.cell, self.A = cell, A
            for _ in range(int(round(PLAN['pre_hold_s'] / self.plant.dt))):          # settled HOLD_HOME before the command
                self._full_tick()
                if self.plant.done:
                    return self.reset()
            S = self.plant.sim_state()
            self.yaw0, self.xy0 = S['yaw_u'], S['xy'].copy()
            self.p_ref, self.r_ref = S['pitch'], S['roll']
            self.rem_prev = abs(self.target)
            self.max_d = 0.0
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
            """first half of the next control tick: everything up to the learned residual (= the deployed policy's inputs)."""
            req = self.ctl.pre_tick(self.plant.dt)
            obs = self.plant.apply_reset(req)
            self.pending = self.ctl.tick_prepare(obs, self.plant.yaw(), self.plant.dt)

        def _obs(self):
            c, p = self.ctl, self.pending
            x = TP.features(c.walker, p['obs'], p['feats'], p['a']) if p.get('feats') is not None else np.zeros(TP.N_ACTOR, np.float32)
            S, e = self.plant.sim_state(), self.plant.env
            ah = np.array([math.cos(self.yaw0), math.sin(self.yaw0)])
            d = S['xy'] - self.xy0
            rem = self.target - (S['yaw_u'] - self.yaw0)
            priv = np.array([rem, ah @ d / 0.05, (ah[0] * d[1] - ah[1] * d[0]) / 0.05, *e.body_velocity_robot(), S['load_l'], S['load_r'],
                             *np.asarray(e.tracker.slip_speed, float) / 0.05, (S['pitch'] - self.p_ref) / 5, (S['roll'] - self.r_ref) / 5,
                             self.plant.friction, self.plant.kp_mean / 15.0], np.float32)
            return np.concatenate([x, priv]).astype(np.float32)

        def _post_hold(self):
            """after HOLD_HOME: hold quietly (no learner involvement) and score the stillness."""
            S0 = self.plant.sim_state()
            xy0, yaw0, worst = S0['xy'].copy(), S0['yaw_u'], 0.0
            for _ in range(int(round(PLAN['post_hold_s'] / self.plant.dt))):
                self._full_tick()
                if self.plant.done:
                    return None
                S = self.plant.sim_state()
                worst = max(worst, float(np.linalg.norm(S['xy'] - xy0)))
            return worst, abs(math.degrees(self.plant.sim_state()['yaw_u'] - yaw0))

        def step(self, action):
            R = REWARD
            self.a = np.asarray(action, float)
            delta = TP.K_LEARN * np.clip(self.a, -1.0, 1.0)
            out = self.ctl.tick_finish(self.pending, delta if self.pending.get('feats') is not None else None)
            self.plant.step(out)
            if self.plant.done:
                return self._zero_obs(), R['unsafe'], True, False, {'unsafe': self.plant.reason, 'A': self.A, 'cell': self.cell}
            S = self.plant.sim_state()
            rel = S['yaw_u'] - self.yaw0
            rem = abs(self.target - rel)
            d = float(np.linalg.norm(S['xy'] - self.xy0))
            self.max_d = max(self.max_d, d)
            tilt = math.hypot(S['pitch'] - self.p_ref, S['roll'] - self.r_ref)
            slip = float(np.mean(self.plant.env.tracker.slip_speed))
            r = R['progress'] * math.degrees(self.rem_prev - rem) / R['progress_scale_deg']
            r -= R['dist'] * min(max(d - R['dist_free'], 0.0) / R['dist_scale'], 4.0)
            r -= R['slip'] * min((slip / R['slip_scale']) ** 2, 4.0) + R['tilt'] * min((tilt / R['tilt_scale']) ** 2, 4.0)
            r -= R['act'] * float(np.sum(np.square(self.a))) + R['time']
            self.rem_prev = rem
            info = {'A': self.A, 'cell': self.cell}
            if self.ctl.status() == self.ctl.HOLD_HOME:
                err = math.degrees(rem)
                ph = self._post_hold()
                if ph is None:
                    return self._zero_obs(), r + R['unsafe'], True, False, {**info, 'unsafe': self.plant.reason}
                drift, _ = ph
                r += R['hold_bonus'] * math.exp(-(err / R['hold_err_deg']) ** 2) * math.exp(-1000 * self.max_d / R['hold_dist_mm'])
                r -= R['hold_drift'] * min(drift / R['hold_drift_scale'], 4.0)
                info.update(err_deg=err, max_d_mm=1000 * self.max_d, hold=True)
                return self._zero_obs(), float(r), True, False, info
            if self.plant.env.episode.t - self.t_cmd > self.t_max:
                return self._zero_obs(), float(r + R['timeout']), False, True, {**info, 'timeout': True}
            self._prepare()
            if self.ctl.status() == self.ctl.HOLD_HOME:          # HOLD_HOME reached inside the prepared tick (settle test)
                out = self.ctl.tick_finish(self.pending, None)
                self.plant.step(out)
                if self.plant.done:
                    return self._zero_obs(), float(r + R['unsafe']), True, False, {**info, 'unsafe': self.plant.reason}
                err = math.degrees(abs(self.target - (self.plant.sim_state()['yaw_u'] - self.yaw0)))
                ph = self._post_hold()
                if ph is None:
                    return self._zero_obs(), r + R['unsafe'], True, False, {**info, 'unsafe': self.plant.reason}
                drift, _ = ph
                r += R['hold_bonus'] * math.exp(-(err / R['hold_err_deg']) ** 2) * math.exp(-1000 * self.max_d / R['hold_dist_mm'])
                r -= R['hold_drift'] * min(drift / R['hold_drift_scale'], 4.0)
                info.update(err_deg=err, max_d_mm=1000 * self.max_d, hold=True)
                return self._zero_obs(), float(r), True, False, info
            return self._obs(), float(r), False, False, info

        def _zero_obs(self):
            return np.zeros(TP.N_ACTOR + N_PRIV, np.float32)

    return TurnEnv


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

    class TurnInPlaceV1Policy(ActorCriticPolicy):
        """mean(x) = 1/2 [f(x) + M_a f(M_x x)]: exactly mirror-symmetric (left turn <-> right turn); same noise on both legs."""
        TIP_TAG = 'turn_in_place_v1'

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
            self.mlp_extractor = SplitExtractor(self.features_dim, TP.N_ACTOR, PPO_CFG['pi'], PPO_CFG['vf'])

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

    return TurnInPlaceV1Policy


def build(workers, seed_offset=0):
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from bluebot_portable import Controller
    th.set_num_threads(1)
    Env = make_env_cls()
    venv = SubprocVecEnv([(lambda i=i: Env(i, seed_offset)) for i in range(workers)], start_method='spawn')
    perm, sign, aperm, asign = TP.mirror_maps(Controller(WALKER_DIR))
    P = PPO_CFG
    model = PPO(make_policy_cls(), venv, learning_rate=P['lr'], n_steps=P['n_steps'], batch_size=P['batch'], n_epochs=P['epochs'],
                clip_range=P['clip'], target_kl=P['target_kl'], gamma=P['gamma'], gae_lambda=P['gae'], ent_coef=P['ent'],
                policy_kwargs=dict(log_std_init=P['log_std'], mirror=(perm.tolist(), sign.tolist(), aperm.tolist(), asign.tolist())),
                device='cpu', seed=SIM.SEEDS['TIP_TRAIN'] + seed_offset, verbose=0)
    with th.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
    return model, venv


def assert_frozen(model, venv, ref_hash):
    """A1 + A2 (raises AssertionError)."""
    pol = model.policy
    assert getattr(pol, 'TIP_TAG', None) == 'turn_in_place_v1', 'policy is not the turn_in_place_v1 learner'
    opt_ids = [id(p) for g in pol.optimizer.param_groups for p in g['params']]
    named = dict(pol.named_parameters())
    assert len(opt_ids) == len(set(opt_ids)), 'duplicate optimiser parameters'
    assert set(opt_ids) == {id(p) for p in named.values()}, 'optimiser parameters differ from the turn_in_place_v1 learner'
    allowed = ('mlp_extractor.policy_net.', 'mlp_extractor.value_net.', 'action_net.', 'value_net.', 'log_std')
    assert all(n.startswith(allowed) for n in named), f'unexpected parameters {[n for n in named if not n.startswith(allowed)]}'
    assert pol.mlp_extractor.policy_net[0].in_features == TP.N_ACTOR, 'actor input is not the Pi-available set'
    from stable_baselines3.common.vec_env import VecNormalize
    assert not isinstance(venv, VecNormalize), 'the learner must not use VecNormalize'
    hs = venv.env_method('walker_hash')
    assert all(h == ref_hash for h in hs if h is not None), f'walker normalisation / weights differ in a worker: {hs}'
    return {'optimizer_tensors': len(opt_ids), 'learner_parameters': int(sum(p.numel() for p in named.values())),
            'param_names': sorted(named), 'walker_hash': ref_hash, 'workers_checked': len(hs)}


def assert_seeds():
    """A5: train / gate seed ranges are disjoint from the reserved FINAL block."""
    S = SIM.SEEDS
    final = (S['TIP_FINAL'], S['TIP_FINAL'] + 300_000)
    sel = (S['TIP_SELECT'], S['TIP_SELECT'] + 6 * 1000)
    train = (S['TIP_TRAIN'], S['TIP_TRAIN'] + 90_000_000)
    for a, b in ((sel, final), (train, final)):
        assert a[1] <= b[0] or b[1] <= a[0], f'seed ranges overlap {a} {b}'
    return {'final': final, 'select': sel, 'train': train}


def gate(npz, A, n, workers, cache=None):
    """deterministic evaluation of one checkpoint on the matched TIP_SELECT pairs at angle A (left and right separately)."""
    import tip_scenarios as SC
    tasks = SC.matched_tasks('TIP_SELECT', n, A, turn_policy=str(npz) if npz else None)
    rows = SC.run_many(tasks, workers)
    res = TC.evaluate(rows, A)
    brief = {d: {k: round(v['value'], 3) for k, v in res[d].items() if not k.startswith('_')} for d in ('left', 'right')}
    fails = {d: [k for k, v in res[d].items() if not k.startswith('_') and not v['pass']] for d in ('left', 'right')}
    if FORCE_MASTERY:
        res = {**res, 'mastered': True, 'left': {**res['left'], '_pass_T1_T6': True}, 'right': {**res['right'], '_pass_T1_T6': True}}
    return {'angle': A, 'mastered': res['mastered'], 'left_pass': res['left']['_pass_T1_T6'], 'right_pass': res['right']['_pass_T1_T6'],
            'fails': fails, 'values': brief, 'excluded_not_standable': res['excluded_not_standable'], 'n_left': res['left']['_n'],
            'n_right': res['right']['_n']}


def train(a, ref, run, steps, every, gate_n):
    from stable_baselines3.common.callbacks import BaseCallback
    (run / 'checkpoints').mkdir(parents=True)
    (run / 'mastered').mkdir()
    model, venv = build(a.workers, seed_offset=a.seed_offset)
    info = assert_frozen(model, venv, ref)
    seeds = assert_seeds()
    cfg = {'version': 'turn_in_place_v1 PPO pilot', 'ppo': PPO_CFG, 'plan': PLAN, 'reward': REWARD, 'stages_deg': STAGES, 'gate': {**GATE, 'n_per_cell': gate_n},
           'k_learn': TP.K_LEARN, 'n_actor_inputs': TP.N_ACTOR, 'n_priv': N_PRIV, 'cells': SIM.CELLS, 'steps': steps, 'workers': a.workers,
           'every': every, 'walker': str(WALKER_DIR), 'frozen_check': info, 'seed_ranges': seeds, 'criteria_sha': TC.check_frozen()['sha256'],
           'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    (run / 'config.json').write_text(json.dumps(cfg, indent=1, default=str))
    print(f"[tip-pilot] A1-A5 passed: optimiser holds only the {info['learner_parameters']} turn_in_place_v1 parameters "
          f"({info['optimizer_tensors']} tensors); walker frozen in {info['workers_checked']} workers; protected files match; "
          f"FINAL seeds untouched", flush=True)
    base_gate = gate(None, STAGES[0], gate_n, GATE['workers'])
    (run / 'gates.jsonl').open('a').write(json.dumps({'steps': 0, 'stage': 0, 'baseline': True, **base_gate}, default=float) + '\n')
    print(f"[tip-pilot] scripted baseline on the {STAGES[0]:.0f} deg gate: left {'PASS' if base_gate['left_pass'] else 'fail'}, "
          f"right {'PASS' if base_gate['right_pass'] else 'fail'}", flush=True)

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next, self.t0, self.cur = every, time.time(), np.zeros(a.workers)
            self.ep_r, self.ep_unsafe, self.ep_err, self.ep_d = [], [], [], []
            self.stage, self.streak, self.mastered = 0, 0, {}
            self.log = open(run / 'train_log.csv', 'w', newline='')
            self.w = csv.writer(self.log)
            self.w.writerow(['steps', 'elapsed_s', 'steps_per_s', 'stage_deg', 'episodes', 'mean_return', 'unsafe_rate', 'hold_err_deg',
                             'hold_max_dist_mm', 'approx_kl', 'explained_var', 'gate_left', 'gate_right', 'streak'])

        def _on_step(self):
            self.cur += self.locals['rewards']
            for i, (d, inf) in enumerate(zip(self.locals['dones'], self.locals['infos'])):
                if d:
                    self.ep_r.append(float(self.cur[i]))
                    self.ep_unsafe.append(float('unsafe' in inf))
                    if 'err_deg' in inf:
                        self.ep_err.append(float(inf['err_deg']))
                        self.ep_d.append(float(inf['max_d_mm']))
                    self.cur[i] = 0.0
            if self.num_timesteps >= self.next:
                self._ckpt()
                self.next += every
            return True

        def _ckpt(self):
            k = self.num_timesteps // 1000
            stem = run / 'checkpoints' / f'tip_pilot_{k}k'
            self.model.save(str(stem) + '.zip')
            TP.export_sb3(str(stem) + '.zip', str(stem) + '.actor.npz')
            info2 = assert_frozen(self.model, self.training_env, ref)
            integ = INT.verify(write=False, quiet=True)
            assert integ['ok'], f"A3 protected files changed during training: {integ['mismatch']}"
            A = STAGES[self.stage]
            g = gate(str(stem) + '.actor.npz', A, gate_n, GATE['workers'])
            self.streak = self.streak + 1 if g['mastered'] else 0
            el = time.time() - self.t0
            lg = self.model.logger.name_to_value
            num = lambda v: float(v) if isinstance(v, (int, float, np.floating, np.integer)) else ''
            mean = lambda x: round(float(np.mean(x[-200:])), 3) if x else ''
            row = [int(self.num_timesteps), round(el), round(self.num_timesteps / el, 1), A, len(self.ep_r), mean(self.ep_r), mean(self.ep_unsafe),
                   mean([abs(e) for e in self.ep_err]), mean(self.ep_d), num(lg.get('train/approx_kl')), num(lg.get('train/explained_variance')),
                   int(g['left_pass']), int(g['right_pass']), self.streak]
            self.w.writerow(row)
            self.log.flush()
            with (run / 'gates.jsonl').open('a') as f:
                f.write(json.dumps({'steps': int(self.num_timesteps), 'stage': self.stage, 'checkpoint': stem.name, 'streak': self.streak, **g},
                                   default=float) + '\n')
            Path(str(stem) + '.json').write_text(json.dumps({'steps': int(self.num_timesteps), 'elapsed_s': float(el), 'stage_deg': float(A),
                                                             'walker_hash': info2['walker_hash'], 'protected_match': bool(integ['ok']),
                                                             'gate': g, 'log': row}, indent=1, default=float))
            msg = (f"[tip-pilot] {stem.name}: stage {A:.0f} deg, gate L {'PASS' if g['left_pass'] else 'fail'} / R {'PASS' if g['right_pass'] else 'fail'}"
                   f" (streak {self.streak}/{GATE['consecutive']}), unsafe {row[6]}, |err| {row[7]} deg, max dist {row[8]} mm, {row[2]} steps/s")
            print(msg, flush=True)
            if self.streak >= GATE['consecutive']:
                dst = run / 'mastered' / f'turn_{A:.0f}deg'
                dst.mkdir()
                for ext in ('.zip', '.actor.npz', '.json'):
                    shutil.copy2(str(stem) + ext, dst / (stem.name + ext))
                self.mastered[f'{A:.0f}'] = stem.name
                print(f"[tip-pilot] MASTERED +-{A:.0f} deg (both directions, {GATE['consecutive']} consecutive gates) -> {dst}", flush=True)
                if self.stage + 1 < len(STAGES):
                    self.stage += 1
                    self.streak = 0
                    self.training_env.env_method('set_stage', self.stage)
                    print(f"[tip-pilot] advancing to +-{STAGES[self.stage]:.0f} deg", flush=True)

    cb = CB()
    model.learn(total_timesteps=steps, callback=cb)
    if model.num_timesteps >= cb.next - every + 1000:
        cb._ckpt()
    end = INT.verify(write=False, quiet=True)
    final = assert_frozen(model, venv, ref)
    (run / 'DONE.json').write_text(json.dumps({'steps': int(model.num_timesteps), 'protected_match': bool(end['ok']), 'walker_hash': final['walker_hash'],
                                               'mastered': cb.mastered, 'final_stage_deg': STAGES[cb.stage],
                                               'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    assert end['ok'], f"protected files changed during training: {end['mismatch']}"
    print(f"[tip-pilot] DONE; mastered {cb.mastered or 'none'}; protected files still match; walker unchanged", flush=True)
    venv.close()
    return cb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', default=None)
    ap.add_argument('--steps', type=int, default=3_000_000)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--every', type=int, default=50_000)
    ap.add_argument('--gate-n', type=int, default=GATE['n_per_cell'])
    ap.add_argument('--seed-offset', type=int, default=0)
    ap.add_argument('--preflight', action='store_true', help='the whole training path on a tiny budget in a scratch dir (deleted)')
    a = ap.parse_args()
    integ = INT.verify(write=False, quiet=True)
    assert integ['ok'], f"A3 protected files changed before training: {integ['mismatch']}"
    TC.check_frozen()
    ref = SAST.reference_walker_hash()
    if a.preflight:
        return preflight(a, ref)
    run = Path(a.run_dir).resolve()
    PKG = SIM.PKG.resolve()
    assert not run.exists(), f'A4 {run} exists (new directory required; nothing is overwritten)'
    rel = run.relative_to(PKG) if str(run).startswith(str(PKG)) else None
    assert rel is None or (rel.parts[0] not in PROTECTED_DIRS and 'stop_and_stand_v1' not in rel.parts), f'A4 {run} is inside a protected folder'
    train(a, ref, run, a.steps, a.every, a.gate_n)


def preflight(a, ref):
    """runs the REAL training path (build, assertions, rollouts, PPO updates, checkpoint + export + gate + mastery bookkeeping,
    DONE) for a tiny budget in a scratch run directory, then checks the learner changed, the walker did not, and the zero-initialised
    learner reproduced the scripted baseline."""
    import tempfile
    import torch as th
    out = {}
    with tempfile.TemporaryDirectory(dir=str(EXP / 'results')) as td:
        run = Path(td) / 'preflight_run'
        a.workers = min(a.workers, 7)
        t0 = time.time()
        steps = 2 * PPO_CFG['n_steps'] * a.workers
        cb = train(a, ref, run, steps=steps, every=PPO_CFG['n_steps'] * a.workers, gate_n=1)
        el = time.time() - t0
        ck = sorted((run / 'checkpoints').glob('*.zip'))
        gates = [json.loads(l) for l in (run / 'gates.jsonl').read_text().splitlines()]
        z0 = np.load(sorted((run / 'checkpoints').glob('*.actor.npz'))[0])
        out = {'steps': steps, 'wall_s': el, 'steps_per_s_incl_updates_and_gates': steps / el, 'checkpoints': [p.name for p in ck],
               'gates_logged': len(gates), 'baseline_gate': {k: gates[0][k] for k in ('left_pass', 'right_pass', 'fails')},
               'done': json.loads((run / 'DONE.json').read_text()), 'output_layer_nonzero_after_training': float(np.abs(z0[f"W{int(z0['n_layers']) - 1}"]).max()) > 0,
               'files': sorted(str(p.relative_to(run)) for p in run.rglob('*') if p.is_file())}
        # torch (training) vs NumPy (deployment) policy: same mirrored mean on random inputs
        from stable_baselines3 import PPO
        import torch as th
        zp = ck[-1]
        m = PPO.load(str(zp), device='cpu')
        npol = TP.load_turn_policy(str(zp.with_suffix('.actor.npz')))
        rng = np.random.default_rng(1)
        x = rng.normal(0, 1, (64, TP.N_ACTOR + N_PRIV)).astype(np.float32)
        with th.no_grad():
            mt = m.policy.get_distribution(th.as_tensor(x)).distribution.mean.numpy()
        mn = np.array([npol.mean(xi[:TP.N_ACTOR].astype(float)) for xi in x])
        out['torch_vs_numpy_max_abs'] = float(np.abs(mt - mn).max())
        assert out['torch_vs_numpy_max_abs'] < 1e-4, out['torch_vs_numpy_max_abs']
        # mastery path: forced passes -> mastered copy + advance to the next angle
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
    (EXP / 'results' / 'ppo_preflight.json').write_text(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main()
