#!/usr/bin/env python3
"""V06-B3 - one 0.070 m/s mastery experiment (SIMULATION ONLY; the user runs it, never started automatically).

    .venv/bin/python v06_stable_start/b3/b3_train.py --exp A --run-dir runs_v2/v06_B3_A
    .venv/bin/python v06_stable_start/b3/b3_train.py --exp B --run-dir /tmp/x --dry-run          # builds and checks, stops BEFORE learn
    .venv/bin/python v06_stable_start/b3/b3_train.py --exp A --run-dir runs_v2/v06_B3_A_ext1 --continue-from runs_v2/v06_B3_A    # extension, NEW dir

Composite (unchanged from V06-B2): a = clip(a_V05A + 1.0 w(t) delta_V06A2 + 1.0 (1 - w(t)) rho). V05-A 450K and the V06-A2 400K startup
correction are FROZEN; only the cruising residual rho trains. Stage 1 = master a 0.070 m/s command (no automatic 0.075).

EXPERIMENTS (see EXPS; the launcher never changes them):
  A  init V06-B2 200K (actor, critic, reward normaliser)   fixed actuator corner p 0.30        hypothesis: B2-200K's faster gait is useful, it needs
                                                                                                 robustness training (the B3 curriculum) to keep it
  B  init V06-A2 400K = zero residual, critic from V05-A   fixed actuator corner p 0.30        hypothesis: a fresh start under the B3 conditions
                                                                                                 beats continuing B2
  C  init V06-B2 150K                                       ADAPTIVE (failure-prioritised) actuator corner 0.30-0.60   hypothesis: practising
                                                                                                 where failures concentrate beats fixed exposure
Same for A, B and C: PPO lr 3e-5, clip 0.1, target KL 0.01, 10 epochs, rollout 8 x 1024, batch 1024, applied std 0.08 (V06-B2's; the
postmortem found it stable: approx-KL 0.002, explained variance 0.92-0.97, no collapse); the target-focused speed distribution
(b3_env: 60 % exactly 0.070, 25 % 0.065-0.070, 15 % rehearsal 0.050-0.065); V06-A2's startup / hand-over costs; all randomization,
the V04 touchdown objective and every physical limit unchanged.

EVALUATION DURING TRAINING (new seed sets, never used for selection or the locked final):
  SCREEN every 50k   legacy 8 seeds x 12 goal cells (32 s) + robot 6 x 12 (8 s) at 0.070, the SAME seeds every time (so successive
                     checkpoints are compared on identical episodes); V06-A2 at 0.065 and at 0.070 cached on them.
  CONFIRM on WARN    the same checkpoint on an independent set (legacy 12 x 12 + robot 8 x 12); the decision uses screen + confirm pooled.
  MASTERY every 100k (and at the next checkpoint after a pass) on alternating independent blocks M1 / M2 (legacy 16 x 12 + robot
                     10 x 12, 32 s) - the full mastery criteria (b3_criteria.mastery).
DECISIONS (b3_criteria): SEVERE -> stop now; WARN -> confirm; confirmed BAD -> roll back to the best safe checkpoint (max 2 roll-backs,
the 3rd confirmed BAD stops); MASTERED = mastery passed on BOTH independent blocks at checkpoints >= 50k apart -> stop (success);
PLATEAU = no new best-safe score (> 0.10) for 300k steps after the initial budget -> stop; BUDGET = initial 500k, extended in 250k
chunks up to --max-steps (default 3M) only while the best-safe score improved in the last 250k or a mastery pass awaits confirmation,
and no confirmed BAD in the last 100k; PPO instability (median approx-KL > 0.04 over 20 updates, explained variance < 0 x10) -> stop.
The best safe checkpoint is recorded (best_safe.json) and never overwritten; no checkpoint is ever deleted.
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_train as T  # noqa: E402  (paths)
import numpy as np  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
import a2_eval as AE  # noqa: E402
import b_common as B  # noqa: E402
import b_train as BT  # noqa: E402
import b3_criteria as K  # noqa: E402

ROOT = V6.parent
B2 = ROOT / 'runs_v2' / 'v06_B2_speed' / 'checkpoints'
TARGET = 0.070
EXPS = {
    'A': dict(init='checkpoint', init_zip=str(B2 / 'checkpoint_200k.zip'), env=dict(corner='fixed', corner_p=0.30),
              hypothesis='V06-B2 200K already learned useful faster walking; the B3 curriculum (target-focused speeds, matched-command '
                         'safety screening with confirmation, mastery gate) lets it keep that safely.'),
    'B': dict(init='fresh', init_zip=None, env=dict(corner='fixed', corner_p=0.30),
              hypothesis='Starting from the best safe policy (V06-A2 400K, zero residual) under the same B3 conditions gives a more '
                         'robust 0.070 gait than continuing V06-B2.'),
    'C': dict(init='checkpoint', init_zip=str(B2 / 'checkpoint_150k.zip'), env=dict(corner='adaptive', corner_p=0.30, p_min=0.30, p_max=0.60),
              hypothesis='Failure-prioritised actuator randomisation: practising the correlated stiff-and-slow servo corner in proportion to '
                         'where failures occur (corner share 0.30 -> up to 0.60, same physical ranges) yields a better stability / speed '
                         'trade-off at 0.070 than fixed exposure (A, B). Start V06-B2 150K (postmortem: the healthiest checkpoint other '
                         'than A\'s 200K - +0.001 m/s cruise, no significant safety change - whereas the proposed 100K had significantly more '
                         'late failures than V06-A2 at the same command).'),
}
PPO = dict(lr=3e-5, clip=0.1, kl=0.01, epochs=10, rollout=8192, batch=1024, std=0.08)
SCREEN = dict(legacy_n=8, robot_n=6, robot_s=8.0)
CONFIRM = dict(legacy_n=12, robot_n=8, offset=100)
MASTERY = dict(legacy_n=16, robot_n=10, blocks=(200, 400), every=100_000)
BUDGET = dict(initial=500_000, chunk=250_000, max_default=3_000_000, plateau_window=300_000, plateau_eps=0.10, max_rollbacks=2)
KL_MAX = 0.04
PROTECTED = BT.PROTECTED + ('v06_B2_speed',)
C.SEEDS.update({'V06B3_DEV': 8_100_000, 'V06B3_SELECT': 8_300_000, 'V06B3_FINAL': 8_600_000})


def b3_config(exp):
    cfg_d = BT.b_config(TARGET)                                 # V06-A2's config, speed-cap ceiling 0.070, v06b2 block
    E = EXPS[exp]
    cfg_d['robust']['v06b3'] = {'exp': exp, 'target': TARGET, 'init': E['init'], 'init_zip': E['init_zip'], 'hypothesis': E['hypothesis'],
                                'env': {**E['env'], 'target': TARGET}, 'ppo': PPO, 'screen': SCREEN, 'confirm': CONFIRM, 'mastery': MASTERY,
                                'budget': BUDGET}
    return cfg_d


class B3Schedule(BaseCallback):
    def __init__(self, run_dir, cfg_d, exp, max_steps, every=50_000, workers=8, history=None, eval_overrides=None):
        super().__init__()
        self.dir, self.cfg_d, self.exp, self.every, self.workers, self.max_steps = Path(run_dir), cfg_d, exp, int(every), workers, int(max_steps)
        ov = eval_overrides or {}
        self.screen, self.confirm, self.mast = {**SCREEN, **ov.get('screen', {})}, {**CONFIRM, **ov.get('confirm', {})}, {**MASTERY, **ov.get('mastery', {})}
        self.health, self.stop, self.stop_kind, self.origin, self.next_ck, self.pool = None, None, None, None, None, None
        self.cache = {}                                          # seed-block -> baseline rows (V06-A2 @0.065 / @0.070)
        self.state = history or {'exp': exp, 'checkpoints': [], 'screens': [], 'mastery': [], 'rollbacks': [], 'best_safe': None,
                                 'best_score_hist': [], 'authorized': BUDGET['initial'], 'confirmed_bad': []}
        self.step_offset = int(self.state.get('steps_before', 0))
        self.pending_mastery = False

    # ------------------------------------------------------------------ helpers
    def new_steps(self):
        return int(self.num_timesteps) - self.origin + self.step_offset

    def _on_training_start(self):
        self.origin = int(self.num_timesteps)
        self.next_ck = self.every * (self.new_steps() // self.every + 1)
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        self.training_env.env_method('set_speed_cap', TARGET)
        self.training_env.env_method('set_stage_target', TARGET)

    def _save(self):
        stem = self.dir / 'checkpoints' / f'checkpoint_{self.new_steps() // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_config.json').write_text(json.dumps(self.cfg_d, indent=1))
        envs = self.training_env.env_method('b3_state')
        Path(str(stem) + '_b3.json').write_text(json.dumps({'exp': self.exp, 'target': TARGET, 'new_steps': self.new_steps(), 'k_c': B.K_C,
                                                            'spec': list(B.b_spec(str(stem) + '.zip')), 'corner_p_workers': [e['corner_p'] for e in envs]},
                                                           indent=1))
        self.state['checkpoints'].append({'name': stem.name, 'new_steps': self.new_steps(), 'time': time.time()})
        return stem

    def _eval(self, stem, block, n_leg, n_rob, rob_s, offset):
        """candidate (+ cached V06-A2 baselines) on one seed block -> (R {proto: {name: cells}}, Sm {proto: {name: summary}})."""
        if self.pool is None:
            self.pool = mp.get_context('spawn').Pool(self.workers)
        sl = AE.seed_set('V06B3_DEV', n_leg, AE.VV.GOAL_CELLS, offset=offset)
        sr = AE.seed_set('V06B3_DEV', n_rob, AE.VV.GOAL_CELLS, offset=offset + 50)
        pols = {'cand': (B.b_spec(str(stem) + '.zip'), 'v2', TARGET)}
        if block not in self.cache:
            pols.update({'a2_065': (B.b_spec(None), 'v2', 0.065), 'a2_070': (B.b_spec(None), 'v2', TARGET)})
        rr, _ = AE.VV.standable_only(AE.evaluate(pols, sr, self.pool, start='robot', seconds_goal=rob_s))
        rl = AE.evaluate(pols, sl, self.pool, start='legacy')
        K.add_late(rr); K.add_late(rl)
        if block not in self.cache:
            self.cache[block] = {'robot': {k: rr.pop(k) for k in ('a2_065', 'a2_070')}, 'legacy': {k: rl.pop(k) for k in ('a2_065', 'a2_070')}}
        R = {'robot': {**rr, **self.cache[block]['robot']}, 'legacy': {**rl, **self.cache[block]['legacy']}}
        common = {p: set.intersection(*[set(by) for by in R[p].values()]) for p in R}
        R = {p: {n: {c: rows for c, rows in by.items() if c in common[p]} for n, by in R[p].items()} for p in R}
        v_of = {'cand': TARGET, 'a2_065': 0.065, 'a2_070': TARGET}
        return R, {p: AE.summarize(R[p], v_of) for p in R}

    def _restore(self, ck_name):
        """roll back the trainable residual (actor + critic) to a saved checkpoint; optimizer state reset. Nothing is deleted."""
        from stable_baselines3 import PPO
        src = PPO.load(str(self.dir / 'checkpoints' / f'{ck_name}.zip'), device='cpu')
        self.model.policy.load_state_dict(src.policy.state_dict())
        self.model.policy.optimizer = self.model.policy.optimizer.__class__(self.model.policy.parameters(), lr=self.model.learning_rate
                                                                            if not callable(self.model.learning_rate) else self.model.learning_rate(1.0),
                                                                            **{k: v for k, v in self.model.policy.optimizer.defaults.items() if k != 'lr'})

    # ------------------------------------------------------------------ the decision at every checkpoint
    def _checkpoint(self):
        stem = self._save()
        n = self.new_steps()
        R, Sm = self._eval(stem, 'screen', self.screen['legacy_n'], self.screen['robot_n'], self.screen['robot_s'], 0)
        verdict, why = K.screen(R, Sm)
        rec = {'checkpoint': stem.name, 'new_steps': n, 'verdict': verdict, 'why': why, 'score': K.score(Sm), **K.brief(Sm)}
        if verdict == 'WARN':
            Rc, Smc = self._eval(stem, 'confirm', self.confirm['legacy_n'], self.confirm['robot_n'], self.screen['robot_s'], self.confirm['offset'])
            Rp = K.pool_results(R, Rc)
            cv, cwhy = K.confirm(Rp)
            rec.update({'confirm': cv, 'confirm_why': cwhy})
            verdict = 'BAD' if cv == 'BAD' else 'OK'
        rec['final'] = verdict
        self.state['screens'].append(rec)
        line = (f"[V06B3-{self.exp} screen] {stem.name}: {verdict} | cruise {rec['cruise_l']:.4f} (A2@.065 {rec['a2_065_cruise_l']:.4f}, A2@.070 "
                f"{rec['a2_070_cruise_l']:.4f}) | unsafe L {rec['unsafe_l']:.3f} ({rec['a2_065_unsafe_l']:.3f}/{rec['a2_070_unsafe_l']:.3f}) R {rec['unsafe_r']:.3f} | "
                f"stiff/slow {rec['ss_l']:.3f} ({rec['a2_065_ss_l']:.3f}/{rec['a2_070_ss_l']:.3f}) | 3BW {rec['broke_n']} | hard/td {rec['hard_td']:.4f} | "
                f"DS {rec['ds_med']:.0f} ms | surge {rec['surge']:.1f} ({rec['a2_065_surge']:.1f}) | score {rec['score']:.2f}"
                + (f" | {'; '.join(why)}" if why else '') + (f" | confirm: {rec['confirm']} {'; '.join(rec['confirm_why'])}" if 'confirm' in rec else ''))
        print(line, flush=True)
        if verdict == 'SEVERE':
            self.stop, self.stop_kind = 'severe safety degradation: ' + '; '.join(why), 'severe'
            return
        if verdict == 'BAD':
            self.state['confirmed_bad'].append({'checkpoint': stem.name, 'new_steps': n, 'why': rec.get('confirm_why', why)})
            best = self.state['best_safe']
            if best is None or len(self.state['rollbacks']) >= BUDGET['max_rollbacks']:
                self.stop, self.stop_kind = f"confirmed safety regression at {stem.name} ({'; '.join(rec.get('confirm_why', why))}); " + \
                    ('no safe checkpoint to roll back to' if best is None else f"{BUDGET['max_rollbacks']} roll-backs already used"), 'confirmed_bad'
                return
            self._restore(best['checkpoint'])
            self.state['rollbacks'].append({'at': stem.name, 'to': best['checkpoint'], 'new_steps': n})
            print(f"[V06B3-{self.exp}] ROLLBACK {len(self.state['rollbacks'])}/{BUDGET['max_rollbacks']}: confirmed regression at {stem.name} -> "
                  f"residual restored from {best['checkpoint']} (checkpoints kept)", flush=True)
            return
        # safe checkpoint: best-safe bookkeeping
        if self.state['best_safe'] is None or rec['score'] > self.state['best_safe']['score'] + 1e-9:
            improved = self.state['best_safe'] is None or rec['score'] > self.state['best_safe']['score'] + BUDGET['plateau_eps']
            self.state['best_safe'] = {'checkpoint': stem.name, 'score': rec['score'], 'new_steps': n}
            (self.dir / 'best_safe.json').write_text(json.dumps(self.state['best_safe'], indent=1))
            if improved:
                self.state['best_score_hist'].append({'new_steps': n, 'score': rec['score']})
        # mastery evaluation
        if n % self.mast['every'] == 0 or self.pending_mastery:
            done = [m for m in self.state['mastery'] if m['passed']]
            blk = self.mast['blocks'][len(self.state['mastery']) % 2]
            Rm, Smm = self._eval(stem, f'mastery_{blk}', self.mast['legacy_n'], self.mast['robot_n'], 32.0, blk)
            ok, cond = K.mastery(Rm, Smm)
            self.state['mastery'].append({'checkpoint': stem.name, 'new_steps': n, 'block': blk, 'passed': ok, 'failed': [c[0] for c in cond if not c[1]],
                                          'conditions': cond})
            print(f"[V06B3-{self.exp} mastery] {stem.name} block M{1 + self.mast['blocks'].index(blk)}: {'PASS' if ok else 'not yet'}"
                  + ('' if ok else f" (failing: {', '.join(c[0] for c in cond if not c[1])})"), flush=True)
            self.pending_mastery = ok
            if ok and any(m['block'] != blk and n - m['new_steps'] >= 50_000 for m in done):
                self.stop, self.stop_kind = f'0.070 MASTERED (passed independent blocks at {[m["checkpoint"] for m in done if m["block"] != blk][-1]} and {stem.name})', 'mastered'
                return
        # plateau: past the initial budget, no new best-safe score (> plateau_eps) for plateau_window steps -> stop (checked every checkpoint)
        hist = self.state['best_score_hist']
        last_imp = hist[-1]['new_steps'] if hist else 0
        if n >= BUDGET['initial'] and n - last_imp >= BUDGET['plateau_window'] and not self.pending_mastery:
            self.stop, self.stop_kind = f"plateau: no new best-safe score (> {BUDGET['plateau_eps']}) since {last_imp // 1000}k", 'plateau'
            return
        # budget
        if n >= self.state['authorized']:
            hist = self.state['best_score_hist']
            recent = any(h['new_steps'] > n - BUDGET['chunk'] for h in hist)
            bad_recent = any(b['new_steps'] > n - 100_000 for b in self.state['confirmed_bad'])
            if (recent or self.pending_mastery) and not bad_recent and n + BUDGET['chunk'] <= self.max_steps:
                self.state['authorized'] = n + BUDGET['chunk']
                print(f"[V06B3-{self.exp}] budget extended to {self.state['authorized'] // 1000}k (best-safe score still improving / mastery pending)", flush=True)
            else:
                last = hist[-1]['new_steps'] if hist else 0
                kind = 'plateau' if n - last >= BUDGET['plateau_window'] else 'budget'
                self.stop, self.stop_kind = (f"{kind}: no new best-safe score (> {BUDGET['plateau_eps']}) since {last // 1000}k" if kind == 'plateau' else
                                             f"authorized budget {self.state['authorized'] // 1000}k reached without productive learning or with a recent confirmed regression"
                                             if n + BUDGET['chunk'] <= self.max_steps else f"maximum budget {self.max_steps // 1000}k reached"), kind

    def _write(self):
        self.state.update({'stopped': self.stop, 'stop_kind': self.stop_kind, 'new_steps': self.new_steps() if self.origin is not None else self.step_offset,
                           'updated': time.time()})
        (self.dir / 'b3_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')
        if self.state['screens']:
            keys = list(self.state['screens'][-1])
            with open(self.dir / 'metrics.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=sorted({k for s in self.state['screens'] for k in s}))
                w.writeheader()
                for s in self.state['screens']:
                    w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in s.items()})

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop, self.stop_kind = self.health.reason, 'ppo'
        for info in self.locals.get('infos', []):
            v = info.get('v06')
            if v:
                for k in ('fell', 'surge06_mm', 'vx_avg_end', 'reached', 'rho_abs_mean', 'cost_rho', 'cost_att', 'corner_ep', 'corner_p', 'v_ep'):
                    if np.isfinite(v.get(k, float('nan'))):
                        self.logger.record_mean(f'b3_ep/{k}_{v["kind"]}', float(v[k]))
        if not self.stop and self.new_steps() >= self.next_ck:
            self.next_ck += self.every
            self._checkpoint()
            self._write()
        if not self.stop and self.new_steps() >= self.max_steps:
            self.stop, self.stop_kind = f'maximum budget {self.max_steps // 1000}k reached', 'budget'
        if self.stop:
            print(f'[V06B3-{self.exp}] STOPPING ({self.stop_kind}): {self.stop}', flush=True)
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
        from b3_env import V06B3Env
        env = Monitor(V06B3Env(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def build(a, run_dir, n_envs, vec_cls):
    import importlib.util
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from blue_bot_rl.policy import AsymmetricActorCritic
    pf = BT.parent_files()
    for f in pf.values():
        if not f.exists():
            raise SystemExit(f'missing {f}')
    E = EXPS[a.exp]
    cfg_d = b3_config(a.exp)
    base = PPO.load(str(pf['base_zip']), device='cpu')
    venv = VecNormalize(vec_cls([make_env(cfg_d, i, a.seed) for i in range(n_envs)]), norm_obs=False, norm_reward=True, gamma=0.99)
    ppo = {'learning_rate': PPO_['lr'], 'clip_range': PPO_['clip'], 'target_kl': PPO_['kl'], 'n_epochs': PPO_['epochs'], 'n_steps': max(1, PPO_['rollout'] // n_envs),
           'batch_size': PPO_['batch'], 'gamma': 0.99, 'gae_lambda': 0.95, 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    init_zip = getattr(a, 'continue_zip', None) or E['init_zip']
    if init_zip:
        model = PPO.load(str(init_zip), env=venv, device='cpu', tensorboard_log=str(run_dir) if run_dir else None, custom_objects=ppo)
        with open(str(init_zip)[:-4] + '_vecnormalize.pkl', 'rb') as f:
            venv.ret_rms = pickle.load(f).ret_rms
        if not getattr(a, 'continue_zip', None):
            with th.no_grad():
                model.policy.log_std.fill_(math.log(PPO_['std']))
    else:
        with open(pf['base_vecnormalize'], 'rb') as f:
            bvn = pickle.load(f)
        venv.ret_rms.mean, venv.ret_rms.var, venv.ret_rms.count = float(bvn.ret_rms.mean), float(bvn.ret_rms.var), float(bvn.ret_rms.count)
        kw = dict(actor_obs_dim=S.ACTOR_DIM, mirror=S.extended_mirror(base.policy), net_arch=dict(pi=[128, 64], vf=[512, 256, 128]),
                  activation_fn=th.nn.ELU, log_std_init=math.log(PPO_['std']))
        model = PPO(AsymmetricActorCritic, venv, policy_kwargs=kw, device='cpu', seed=a.seed, verbose=0, tensorboard_log=str(run_dir) if run_dir else None, **ppo)
        S.init_critic_from_base(model.policy, base.policy)
        S.zero_actor_output(model.policy)
    with open(pf['base_vecnormalize'], 'rb') as f:
        venv.clip_reward = float(pickle.load(f).clip_reward)
    T.push_state(venv, 1.0)
    venv.env_method('set_speed_cap', TARGET)
    spec = importlib.util.spec_from_file_location('v4_train', ROOT / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v4)
    info = {'experiment': f'V06-B3-{a.exp} (0.070 mastery)', 'version': 'V06-B3-1', 'exp': a.exp, 'hypothesis': E['hypothesis'],
            'init': E['init'], 'init_zip': init_zip, 'continue_from': a.continue_from, 'parent': {k: str(v) for k, v in pf.items()},
            'parent_sha256': {k: BT.sha(v) for k, v in pf.items()}, 'init_sha256': BT.sha(init_zip) if init_zip else None, 'ppo': ppo, 'env': cfg_d['robust']['v06b3']['env'],
            'screen': SCREEN, 'confirm': CONFIRM, 'mastery': MASTERY, 'budget': {**BUDGET, 'max': a.max_steps}, 'criteria': K.describe(),
            'obs_dim': S.OBS_DIM, 'actor_obs_dim': S.ACTOR_DIM, 'simulation_only': True}
    return model, venv, cfg_d, info, v4, base


PPO_ = PPO


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--exp', choices=sorted(EXPS), required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--max-steps', type=int, default=BUDGET['max_default'])
    p.add_argument('--continue-from', default=None, help='extension: an earlier B3 run directory of the SAME experiment (new --run-dir)')
    p.add_argument('--n-envs', type=int, default=8)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dry-run', action='store_true')
    return p


def check_args(a):
    if not 100_000 <= a.max_steps <= 3_000_000:
        raise SystemExit('B3 experiments are limited to 100k .. 3,000,000 steps')
    if not B.PASSED.exists():
        raise SystemExit('locked: no startup model has passed (results/V06A_PASSED.json missing). Nothing trained.')
    run_dir = Path(a.run_dir).resolve()
    if any(run_dir == ROOT / 'runs_v2' / n or (ROOT / 'runs_v2' / n) in run_dir.parents for n in PROTECTED):
        raise SystemExit(f'{run_dir} is a protected run directory')
    a.continue_zip = None
    if a.continue_from:
        src = Path(a.continue_from).resolve()
        if src == run_dir:
            raise SystemExit('an extension must use a NEW run directory')
        st = json.loads((src / 'b3_state.json').read_text())
        if st['exp'] != a.exp:
            raise SystemExit(f"--continue-from is experiment {st['exp']}, not {a.exp}: the hypothesis cannot change")
        best = st.get('best_safe') or {}
        last = st['checkpoints'][-1]['name'] if st['checkpoints'] else None
        ck = best.get('checkpoint') or last
        if not ck:
            raise SystemExit('the source run has no checkpoint')
        a.continue_zip = str(src / 'checkpoints' / f'{ck}.zip')
    return run_dir


def dry_run(a):
    from stable_baselines3.common.vec_env import DummyVecEnv
    model, venv, cfg_d, info, v4, base = build(a, None, 2, DummyVecEnv)
    w = venv.envs[0].env
    obs = venv.reset()
    fin, max_rho = True, 0.0
    for _ in range(300):
        act, _ = model.predict(obs, deterministic=True)
        max_rho = max(max_rho, float(np.abs(act).max()))
        obs, r, d, infos = venv.step(act)
        fin &= bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(r)))
    vs = []
    for k in range(120):
        w.reset(seed=900 + k)
        if w.env.mode == 'goal':
            vs.append(round(float(w.env.v_ep), 4))
    vs = np.array(vs)
    parent_cfg = json.loads(BT.parent_files()['a2_config'].read_text())
    diff = sorted(k for k in set(cfg_d['robust']) | set(parent_cfg['robust']) if cfg_d['robust'].get(k) != parent_cfg['robust'].get(k))
    E = EXPS[a.exp]
    checks = {'exp': a.exp, 'init': E['init'], 'init_zip': info['init_zip'], 'finite': fin, 'max_abs_residual_first_300_steps': max_rho,
              'speed_share_at_target': float(np.mean(np.abs(vs - TARGET) < 1e-9)), 'speed_share_0.065_0.070': float(np.mean((vs >= 0.065 - 1e-9) & (vs <= TARGET + 1e-9))),
              'speed_min_max': [float(vs.min()), float(vs.max())], 'corner_mode': w.b3['corner'], 'corner_p': w.env.v03['corner_p'],
              'config_keys_changed_vs_v06a2': diff, 'startup_k': w.k_s, 'cruise_k': w.k_c, 'policy_std': float(np.exp(model.policy.log_std.detach().numpy()).mean())}
    ok = (fin and 0.5 <= checks['speed_share_at_target'] <= 0.7 and checks['speed_min_max'][1] <= TARGET + 1e-9 and checks['speed_min_max'][0] >= 0.05 - 1e-9
          and diff == ['v05', 'v06b2', 'v06b3'] and w.k_s == 1.0 and abs(checks['policy_std'] - PPO['std']) < 1e-6 and (E['init'] != 'fresh' or max_rho == 0.0))
    venv.close()
    print('V06-B3 DRY RUN (no PPO update, nothing written):\n' + json.dumps({'info': info, 'checks': checks}, indent=1, default=str))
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
    history = None
    if a.continue_from:
        src = Path(a.continue_from).resolve()
        history = json.loads((src / 'b3_state.json').read_text())
        history.update({'continued_from': str(src), 'continued_checkpoint': a.continue_zip, 'steps_before': int(history['new_steps']),
                        'authorized': int(history['new_steps']) + BUDGET['chunk'], 'stopped': None, 'stop_kind': None})
        shutil.copy(src / 'b3_state.json', run_dir / 'parent_b3_state.json')
    sched = B3Schedule(run_dir, cfg_d, a.exp, a.max_steps, workers=a.workers, history=history)
    sched.health = v4.PPOHealth(model, run_dir, kl_max=KL_MAX)
    print(f"V06-B3-{a.exp}: init {info['init_zip'] or 'V06-A2 400K (zero residual)'} -> {run_dir}; initial budget {BUDGET['initial'] // 1000}k, max {a.max_steps // 1000}k\n"
          f"hypothesis: {info['hypothesis']}", flush=True)
    t0 = time.time()
    try:
        cbs = [CriticWarmup(40960), sched] if EXPS[a.exp]['init'] == 'fresh' and not a.continue_from else [sched]
        model.learn(total_timesteps=a.max_steps - sched.step_offset, callback=cbs, reset_num_timesteps=True)
    finally:
        model.save(run_dir / 'final_model', exclude=['train'])
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        try:
            venv.close()
        except Exception:                        # noqa: BLE001
            pass
        sched._write()
        done = {'exp': a.exp, 'stopped': sched.stop, 'stop_kind': sched.stop_kind, 'new_steps': sched.new_steps() if sched.origin is not None else sched.step_offset,
                'hours': (time.time() - t0) / 3600, 'best_safe': sched.state['best_safe'], 'mastered': sched.stop_kind == 'mastered',
                'mastery_passes': [m['checkpoint'] for m in sched.state['mastery'] if m['passed']], 'rollbacks': sched.state['rollbacks']}
        (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
        print(f'saved {run_dir}; {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
