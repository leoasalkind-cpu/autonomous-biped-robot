#!/usr/bin/env python3
"""stop_and_stand_v1 CPU PPO PILOT (SIMULATION ONLY). Prepared and preflighted; launched by the user, never automatically.

    .venv/bin/python experiments/stop_and_stand_v1/sas/sas_train.py --run-dir experiments/stop_and_stand_v1/runs/ppo_pilot_A --steps 500000
    .venv/bin/python experiments/stop_and_stand_v1/sas/sas_train.py --preflight      # all assertions + throughput + one update in scratch

WHAT TRAINS: only the stop/stand residual (sas_policy: 125 Pi-available inputs -> 8, K_LEARN 0.3, zero-initialised output = the
baseline at step 0), added to the scripted stand action through the stand blend. The walker - V05-A 450K + V06-A2 400K startup
correction + V06-B3-A 300K cruising correction - runs as the verified NumPy export inside each environment: it is not a torch
module, has no optimiser state and its observation normalisation is a read-only NumPy array. The learner has NO VecNormalize
(its inputs are normalised with the frozen V05-A statistics), so no running statistics exist anywhere.
HARD ASSERTIONS before learn() (any failure aborts):
  A1 optimiser parameters == the stop_and_stand_v1 learner's parameters (identity, count, names) and nothing else;
  A2 the walker's normalisation arrays in every worker are read-only and hash-identical to portable/v06b3a_300k/*.npz, re-checked
     at every checkpoint and at the end (abort on change);
  A3 the protected package files (weights, VecNormalize pickles, configs) match integrity/protected_before.json (also at the end);
  A4 the run directory is new and outside every protected folder.
CHECKPOINTS every 50K steps -> <run-dir>/checkpoints/sas_pilot_<N>k.{zip,actor.npz,json}; never deleted.
EPISODES (SAS_TRAIN seeds 12.9M+, never used for evaluation): random stress cell (the 7 evaluation cells' physics), robot start,
move_forward; stop requested during startup / at a random cruising phase / by the goal's own braking; hold; 30 % explicit restart.
REWARD (simulator-only measurements, critic-only privileged inputs): see StopStandEnv._reward.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import sas_sim as SIM  # noqa: E402
import sas_policy as SP  # noqa: E402
import integrity as INT  # noqa: E402
from sas_controller import StopAndStandV1, WALKER_DIR  # noqa: E402

N_PRIV = 13
PPO_CFG = dict(lr=1e-4, n_steps=1024, batch=1024, epochs=10, clip=0.2, target_kl=0.02, gamma=0.99, gae=0.95, log_std=math.log(0.10),
               pi=(128, 128), vf=(256, 256), ent=0.0)
# targeted at the observed baseline failures (results/final_baseline): slow stance creep while standing (both feet sliding
# 16-21 mm per 60 s in every randomized cell -> C4 drift / foot slide). Long holds dominate the agent's experience.
PLAN = dict(p_startup=0.2, p_cruise=0.5, p_goal=0.3, hold=(8.0, 40.0), p_restart=0.15, settle_timeout=6.0)
REWARD = dict(alive=1.0, speed=1.0, speed_scale=0.02, tilt=0.5, tilt_scale=3.0, knee=0.5, knee_scale=2.0, feet=0.5, lift=2.0,
              act=0.1, standing_bonus=2.0, slow_settle=0.05, slow_after_s=1.5, unsafe=-100.0,
              slip=1.0, slip_scale=0.002, drift=1.0, drift_free=0.002, drift_scale=0.01)   # foot slip 2 mm/s; drift beyond 2 mm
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
    """the controller's stand_policy slot: returns K_LEARN x the agent's current action (Pi inputs are built by the controller)."""
    def __init__(self):
        self.a = np.zeros(8)
        self.last_x = None

    def __call__(self, obs, feats, a_walk, a_pd):
        self.last_x = (np.asarray(obs, float).copy(), np.asarray(feats, float).copy(), np.asarray(a_walk, float).copy(),
                       np.asarray(a_pd, float).copy())
        return SP.K_LEARN * np.clip(self.a, -1.0, 1.0)


def make_env_cls():
    import gymnasium as gym
    from gymnasium import spaces

    class StopStandEnv(gym.Env):
        def __init__(self, worker=0, seed_offset=0):
            super().__init__()
            self.observation_space = spaces.Box(-np.inf, np.inf, (SP.N_ACTOR + N_PRIV,), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (8,), np.float32)
            self.rng = np.random.default_rng([SIM.SEEDS['SAS_TRAIN'], worker, seed_offset])
            self.worker, self.n_ep = worker, 0
            self.hook = LearnerHook()
            self.ctl = None
            self.wh = None

        # ---------------------------------------------------------- integrity hooks (called by the trainer)
        def walker_hash(self):
            return walker_hash(self.ctl.walker) if self.ctl is not None else self.wh

        def _new_controller(self):
            ctl = StopAndStandV1(stand_policy=self.hook)
            freeze_walker(ctl.walker)
            h = walker_hash(ctl.walker)
            if self.wh is not None and h != self.wh:
                raise RuntimeError('walker parameters / normalisation changed')
            self.wh = h
            return ctl

        # ---------------------------------------------------------- episode
        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            r = self.rng
            self.n_ep += 1
            cell = SIM.CELLS[int(r.integers(len(SIM.CELLS)))]
            sd = SIM.SEEDS['SAS_TRAIN'] + 10_000 * self.worker + self.n_ep
            self.plant = SIM.SimPlant(cell, sd)
            self.ctl = self._new_controller()
            self.ctl.begin(self.plant.obs, self.plant.yaw())
            u = r.uniform()
            P = PLAN
            if u < P['p_startup']:
                self.kind, dist, self.t_stop = 'startup', 1.0, float(r.uniform(0.5, 2.0))
            elif u < P['p_startup'] + P['p_cruise']:
                self.kind, dist, self.t_stop = 'cruise', 1.0, float(r.uniform(4.0, 10.0))
            else:
                self.kind, dist, self.t_stop = 'goal', float(r.choice([0.25, 0.5])), 1e9
            self.hold = float(r.uniform(*P['hold']))
            self.restart = bool(r.uniform() < P['p_restart'])
            s0 = self.plant.sim_state()
            self.p_ref, self.r_ref = s0['pitch'], s0['roll']
            self.t_req = self.t_stand = self.restarted = None
            self.xy_req = self.xy_stand = None
            self.ctl.move_forward(dist, command_id='A')
            self.hook.a = np.zeros(8)
            ok = self._advance_to_agent()
            if not ok:                                   # walker failure before any stop: resample (not the learner's)
                return self.reset()
            return self._obs(), {}

        def _tick(self):
            req = self.ctl.pre_tick(self.plant.dt)
            obs = self.plant.apply_reset(req)
            t = self.plant.env.episode.t
            if self.ctl.mode == self.ctl.WALKING and t >= self.t_stop and self.t_req is None:
                self.ctl.stop_and_stand(command_id='S')
            self.out = self.ctl.tick(obs, self.plant.yaw(), self.plant.dt)
            if self.t_req is None and self.ctl.mode == self.ctl.STOPPING:
                self.t_req, self.xy_req = t, self.plant.sim_state()['xy'].copy()
            self.prev_xy = self.plant.sim_state()['xy'].copy()
            self.plant.step(self.out)

        def _agent_turn(self):
            return self.ctl.mode in (self.ctl.STOPPING, self.ctl.STANDING) and self.t_req is not None

        def _advance_to_agent(self):
            while not self._agent_turn():
                self._tick()
                if self.plant.done:
                    return False
                if self.plant.env.episode.t > 60.0:
                    return False
            return True

        def _obs(self):
            c = self.ctl
            o = self.plant.obs
            feats = c.stand_features()
            a_pd = c.stand_action(o) if c.stand_policy is None else c.last_pd if hasattr(c, 'last_pd') else np.zeros(8)
            a_w = self.hook.last_x[2] if self.hook.last_x is not None else np.zeros(8)
            x = SP.features(c.walker, o, feats, a_w, a_pd)
            S = self.plant.sim_state()
            e = self.plant.env
            v = e.body_velocity_robot()
            dxy = S['xy'] - (self.xy_req if self.xy_req is not None else S['xy'])
            t_since = e.episode.t - (self.t_req or e.episode.t)
            priv = np.array([*v, S['load_l'], S['load_r'], S['pitch'] - self.p_ref, S['roll'] - self.r_ref, *dxy, min(t_since, 10.0) / 10.0,
                             float(c.mode == c.STANDING), c.amp_walk, float(getattr(c, 'settle_t', 0.0))], np.float32)
            return np.concatenate([x, priv]).astype(np.float32)

        def _reward(self, standing_now, lift):
            R, S, e = REWARD, self.plant.sim_state(), self.plant.env
            v = float(np.linalg.norm((S['xy'] - self.prev_xy) / self.plant.dt))
            dp, dr = S['pitch'] - self.p_ref, S['roll'] - self.r_ref
            knee = abs(math.degrees(S['q'][2] - S['q'][6]))
            faded = self.ctl.amp_walk <= 1e-6
            both = float(S['load_l'] > S['loaded_thr'] and S['load_r'] > S['loaded_thr'])
            r = R['alive'] - R['speed'] * min((v / R['speed_scale']) ** 2, 4.0) - R['tilt'] * min((dp / R['tilt_scale']) ** 2 + (dr / R['tilt_scale']) ** 2, 4.0)
            r -= R['knee'] * min((knee / R['knee_scale']) ** 2, 4.0) + R['act'] * float(np.sum(np.square(self.hook.a)))
            r += R['feet'] * both * float(faded) - R['lift'] * float(lift and faded)
            if faded:                                    # creep: loaded-foot slip speed and torso drift from where it stood
                slip = float(np.mean(self.plant.env.tracker.slip_speed))
                r -= R['slip'] * min((slip / R['slip_scale']) ** 2, 4.0)
                if self.xy_stand is not None:
                    dd = float(np.linalg.norm(S['xy'] - self.xy_stand))
                    r -= R['drift'] * min(max(dd - R['drift_free'], 0.0) / R['drift_scale'], 4.0)
            if standing_now:
                r += R['standing_bonus']
            if self.ctl.mode == self.ctl.STOPPING and e.episode.t - self.t_req > R['slow_after_s']:
                r -= R['slow_settle']
            return float(r)

        def step(self, action):
            self.hook.a = np.asarray(action, float)
            was = self.ctl.mode
            self._tick()
            S = self.plant.sim_state()
            if self.plant.done:
                return self._obs(), REWARD['unsafe'], True, False, {'unsafe': self.plant.reason, 'kind': self.kind}
            standing_now = was == self.ctl.STOPPING and self.ctl.mode == self.ctl.STANDING
            if standing_now and self.t_stand is None:
                self.t_stand = self.plant.env.episode.t
                self.xy_stand = S['xy'].copy()
            r = self._reward(standing_now, S['new_step'])
            t = self.plant.env.episode.t
            done = False
            if self.t_stand is None and t - self.t_req > PLAN['settle_timeout']:
                done = True
            elif self.t_stand is not None and t - self.t_stand >= self.hold:
                if self.restart and self.restarted is None:
                    self.restarted = t
                    self.ctl.move_forward(0.25, command_id='B')
                    self.t_req = self.t_stand = self.xy_stand = None
                    self.t_stop = 1e9
                    if not self._advance_to_agent():
                        return self._obs(), REWARD['unsafe'], True, False, {'unsafe': self.plant.reason or 'restart', 'kind': 'restart'}
                else:
                    done = True
            return self._obs(), r, False, done, {'kind': self.kind}

    return StopStandEnv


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

    class StopAndStandV1Policy(ActorCriticPolicy):
        SAS_TAG = 'stop_and_stand_v1'

        def _build_mlp_extractor(self):
            self.mlp_extractor = SplitExtractor(self.features_dim, SP.N_ACTOR, PPO_CFG['pi'], PPO_CFG['vf'])

    return StopAndStandV1Policy


def build(run_dir, workers, seed_offset=0):
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    th.set_num_threads(1)
    Env = make_env_cls()
    venv = SubprocVecEnv([(lambda i=i: Env(i, seed_offset)) for i in range(workers)], start_method='spawn')
    P = PPO_CFG
    model = PPO(make_policy_cls(), venv, learning_rate=P['lr'], n_steps=P['n_steps'], batch_size=P['batch'], n_epochs=P['epochs'],
                clip_range=P['clip'], target_kl=P['target_kl'], gamma=P['gamma'], gae_lambda=P['gae'], ent_coef=P['ent'],
                policy_kwargs=dict(log_std_init=P['log_std']), device='cpu', seed=SIM.SEEDS['SAS_TRAIN'] + seed_offset, verbose=0)
    with th.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
    return model, venv


def assert_frozen(model, venv, ref_hash):
    """A1 + A2 (raises AssertionError)."""
    pol = model.policy
    assert getattr(pol, 'SAS_TAG', None) == 'stop_and_stand_v1', 'policy is not the stop_and_stand_v1 learner'
    opt_ids = [id(p) for g in pol.optimizer.param_groups for p in g['params']]
    pol_named = dict(pol.named_parameters())
    assert len(opt_ids) == len(set(opt_ids)), 'duplicate optimiser parameters'
    assert set(opt_ids) == {id(p) for p in pol_named.values()}, 'optimiser parameters differ from the stop_and_stand_v1 learner'
    allowed = ('mlp_extractor.policy_net.', 'mlp_extractor.value_net.', 'action_net.', 'value_net.', 'log_std')
    assert all(n.startswith(allowed) for n in pol_named), f'unexpected parameters {[n for n in pol_named if not n.startswith(allowed)]}'
    first = pol.mlp_extractor.policy_net[0]
    assert first.in_features == SP.N_ACTOR, 'actor input is not the Pi-available set'
    from stable_baselines3.common.vec_env import VecNormalize
    assert not isinstance(venv, VecNormalize), 'the learner must not use VecNormalize'
    hs = venv.env_method('walker_hash')
    assert all(h == ref_hash for h in hs if h is not None), f'walker normalisation / weights differ in a worker: {hs}'
    n = sum(p.numel() for p in pol_named.values())
    return {'optimizer_tensors': len(opt_ids), 'learner_parameters': int(n), 'param_names': sorted(pol_named), 'walker_hash': ref_hash,
            'workers_checked': len(hs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', default=None)
    ap.add_argument('--steps', type=int, default=500_000)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--every', type=int, default=50_000)
    ap.add_argument('--preflight', action='store_true', help='assertions + throughput + ONE update in a scratch dir (nothing kept)')
    ap.add_argument('--preflight-steps', type=int, default=3000)
    a = ap.parse_args()
    import torch as th
    integ = INT.verify(write=False)
    assert not integ['protected_mismatch'], f"A3 protected files changed before training: {integ['protected_mismatch']}"
    ref = reference_walker_hash()
    if a.preflight:
        return preflight(a, ref)
    run = Path(a.run_dir).resolve()
    PKG = SIM.PKG.resolve()
    assert not run.exists(), f'A4 {run} exists (new directory required; nothing is overwritten)'
    rel = run.relative_to(PKG) if str(run).startswith(str(PKG)) else None
    assert rel is None or rel.parts[0] not in PROTECTED_DIRS, f'A4 {run} is inside a protected folder'
    (run / 'checkpoints').mkdir(parents=True)
    model, venv = build(run, a.workers)
    info = assert_frozen(model, venv, ref)
    cfg = {'version': 'stop_and_stand_v1 PPO pilot', 'ppo': PPO_CFG, 'plan': PLAN, 'reward': REWARD, 'k_learn': SP.K_LEARN,
           'n_actor_inputs': SP.N_ACTOR, 'n_priv': N_PRIV, 'steps': a.steps, 'workers': a.workers, 'every': a.every,
           'walker': str(WALKER_DIR), 'frozen_check': info, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    (run / 'config.json').write_text(json.dumps(cfg, indent=1))
    print(f"[sas-pilot] A1-A4 passed: optimiser holds only the {info['learner_parameters']} stop_and_stand_v1 parameters "
          f"({info['optimizer_tensors']} tensors); walker frozen in {info['workers_checked']} workers; protected files match", flush=True)
    from stable_baselines3.common.callbacks import BaseCallback

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next, self.t0, self.ep_r, self.ep_unsafe, self.cur = a.every, time.time(), [], [], np.zeros(a.workers)
            self.log = open(run / 'train_log.csv', 'w', newline='')
            self.w = csv.writer(self.log)
            self.w.writerow(['steps', 'elapsed_s', 'steps_per_s', 'episodes', 'mean_return', 'unsafe_rate', 'approx_kl', 'explained_var'])

        def _on_step(self):
            self.cur += self.locals['rewards']
            for i, (d, inf) in enumerate(zip(self.locals['dones'], self.locals['infos'])):
                if d:
                    self.ep_r.append(float(self.cur[i])); self.ep_unsafe.append(float('unsafe' in inf)); self.cur[i] = 0.0
            if self.num_timesteps >= self.next:
                self._ckpt()
                self.next += a.every
            return True

        def _ckpt(self):
            k = self.num_timesteps // 1000
            stem = run / 'checkpoints' / f'sas_pilot_{k}k'
            self.model.save(str(stem) + '.zip')
            SP.export_sb3(str(stem) + '.zip', str(stem) + '.actor.npz')
            info2 = assert_frozen(self.model, self.training_env, ref)
            el = time.time() - self.t0
            lg = self.model.logger.name_to_value
            num = lambda v: float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v   # plain Python types for JSON
            row = [int(self.num_timesteps), round(el), round(self.num_timesteps / el, 1), len(self.ep_r),
                   round(float(np.mean(self.ep_r[-200:])), 2) if self.ep_r else '', round(float(np.mean(self.ep_unsafe[-200:])), 4) if self.ep_unsafe else '',
                   num(lg.get('train/approx_kl', '')), num(lg.get('train/explained_variance', ''))]
            self.w.writerow(row); self.log.flush()
            Path(str(stem) + '.json').write_text(json.dumps({'steps': int(self.num_timesteps), 'elapsed_s': float(el), 'frozen_check': info2['walker_hash'],
                                                             'log': row}, indent=1, default=float))
            print(f'[sas-pilot] checkpoint {stem.name}: {row}', flush=True)

    cb = CB()
    model.learn(total_timesteps=a.steps, callback=cb)
    if model.num_timesteps // 1000 * 1000 > (cb.next - a.every):
        cb._ckpt()
    end = INT.verify(write=False)
    final = assert_frozen(model, venv, ref)
    (run / 'DONE.json').write_text(json.dumps({'steps': int(model.num_timesteps), 'protected_match': not end['protected_mismatch'],
                                               'walker_hash': final['walker_hash'], 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    assert not end['protected_mismatch'], f"protected files changed during training: {end['protected_mismatch']}"
    print('[sas-pilot] DONE; protected files still match; walker unchanged', flush=True)
    venv.close()


def preflight(a, ref):
    import tempfile
    import torch as th
    out = {}
    with tempfile.TemporaryDirectory(dir=str(EXP / 'results')) as td:
        model, venv = build(Path(td), a.workers, seed_offset=777)
        info = assert_frozen(model, venv, ref)
        out['A1_A2'] = {k: v for k, v in info.items() if k != 'param_names'}
        before = {n: p.detach().clone() for n, p in model.policy.named_parameters()}
        model.n_steps = max(64, a.preflight_steps // a.workers)
        model.rollout_buffer.buffer_size = model.n_steps
        model.rollout_buffer.reset()
        t0 = time.time()
        model.learn(total_timesteps=model.n_steps * a.workers, reset_num_timesteps=True)
        el = time.time() - t0
        changed = sorted(n for n, p in model.policy.named_parameters() if not th.equal(p.detach(), before[n]))
        info2 = assert_frozen(model, venv, ref)
        out['one_update'] = {'steps': model.num_timesteps, 'seconds': el, 'steps_per_s_incl_update': model.num_timesteps / el,
                             'changed_tensors': changed, 'walker_hash_after': info2['walker_hash'], 'walker_unchanged': info2['walker_hash'] == ref}
        venv.close()
    end = INT.verify(write=False)
    out['A3_protected_match_after'] = not end['protected_mismatch']
    print(json.dumps(out, indent=1, default=str))
    (EXP / 'results' / 'ppo_preflight.json').write_text(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main()
