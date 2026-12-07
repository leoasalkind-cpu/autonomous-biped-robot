#!/usr/bin/env python3
"""V06-C Progressive Acceleration - ONE unattended overnight run, 0.070 -> 0.075 -> 0.080 -> 0.085 -> 0.090 m/s (SIMULATION ONLY; the user runs it).

    .venv/bin/python v06_stable_start/c/c_train.py --run-dir runs_v2/v06_C_accel --hours 6.5
    .venv/bin/python v06_stable_start/c/c_train.py --run-dir /tmp/x --dry-run                 # builds and checks, stops BEFORE learn

PARENT: V06-B3-A checkpoint_300k (0.070 mastered; its residual actor + critic + reward normaliser), composite unchanged:
    a = clip(a_V05A + 1.0 w(t) delta_V06A2 + 1.0 (1 - w(t)) rho)      V05-A 450K and the V06-A2 startup correction FROZEN, rho trains.
PPO: V06-B3's settings unchanged (lr 3e-5, clip 0.1, target KL 0.01, 10 epochs, 8 x 1024 rollout, batch 1024, std 0.08).
ENVIRONMENT: c_env.V06CEnv - steady episodes at the stage speed, near-target, rehearsal at every mastered speed, and within-episode
transitions (hold a speed 4-8 s, ramp at 0.005-0.015 m/s^2, walk >= 6 s at the next speed; accelerations and decelerations).
STAGE MACHINE (one PPO model throughout):
  every 50k     checkpoint (+ vecnormalize, config, c.json with the composite spec) -> SCREEN at the stage speed (legacy 96 + robot 72 episodes)
                vs anchor (V06-A2 @0.065) / prev (last mastered model at its speed) / prev_v (last mastered model at the stage speed)
  WARN          -> CONFIRM on an independent 240-episode set; confirmed BAD -> roll back to the stage's best safe checkpoint (max 2 per stage;
                the 3rd stops the run); SEVERE -> stop the run
  every 100k    MASTERY (c_criteria C1-C12: steady blocks M1 / M2 alternating + 96 acceleration episodes prev speed -> stage speed), and at the
                next checkpoint after a pass
  MASTERED      passes on BOTH independent blocks at checkpoints >= 50k apart -> PERMANENT SNAPSHOT runs_v2/<run>/mastered/v0.0XX/ (zip,
                vecnormalize, config, composite spec, every evaluation record) -> next stage (the snapshot becomes `prev`, its speed joins the
                rehearsal set). A snapshot is never overwritten or deleted.
  stage budget  500k, extended by 250k while the stage's best-safe score improved in the last 250k or a mastery pass awaits confirmation, up
                to 2M per stage; PLATEAU (no new best-safe score > 0.10 for 300k after the first 500k of the stage) or an exhausted stage
                budget ENDS THE RUN at the last mastered speed (an unmastered stage is never skipped)
  run budget    --hours (wall clock, checked at every checkpoint: the run stops gracefully there) and --max-steps (total)
The final model of the night = the highest mastered snapshot; the post-run evaluation (c_post.py) confirms it on a locked final.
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
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(V6 / 'b3'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_train as T  # noqa: E402  (paths)
import numpy as np  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

import v06_startup as S  # noqa: E402
import b_common as B  # noqa: E402
import b_train as BT  # noqa: E402
import b3_criteria as K3  # noqa: E402
import c_criteria as K  # noqa: E402
import c_eval as CE  # noqa: E402

ROOT = V6.parent
PARENT = ROOT / 'runs_v2' / 'v06_B3_A' / 'checkpoints' / 'checkpoint_300k'
STAGES = (0.070, 0.075, 0.080, 0.085, 0.090)
PPO = dict(lr=3e-5, clip=0.1, kl=0.01, epochs=10, rollout=8192, batch=1024, std=0.08)
SCREEN = dict(legacy_n=8, robot_n=6, robot_s=8.0, off=0)
CONFIRM = dict(legacy_n=12, robot_n=8, off=100)
MASTERY = dict(legacy_n=16, robot_n=10, blocks=(200, 400), accel_n=8, accel_off=(600, 700), every=100_000, accel_hold=6.0, accel_rate=0.01)
STAGE_BUDGET = dict(initial=500_000, chunk=250_000, max=2_000_000, plateau_window=300_000, plateau_eps=0.10, max_rollbacks=2)
KL_MAX = 0.04
PROTECTED = BT.PROTECTED + ('v06_B2_speed', 'v06_B3_A', 'v06_B3_B', 'v06_B3_C')


def c_config():
    cfg_d = json.loads(Path(str(PARENT) + '_config.json').read_text())
    cfg_d['robust']['v05']['cap_max'] = max(STAGES)
    cfg_d['robust']['v06c'] = {'stages': list(STAGES), 'parent': str(PARENT), 'env': {}, 'ppo': PPO, 'screen': SCREEN, 'confirm': CONFIRM, 'mastery': MASTERY,
                               'stage_budget': STAGE_BUDGET}
    return cfg_d


def spec_of(zip_path):
    return B.b_spec(str(zip_path))


class CSchedule(BaseCallback):
    def __init__(self, run_dir, cfg_d, max_steps, hours, every=50_000, workers=8, eval_overrides=None):
        super().__init__()
        self.dir, self.cfg_d, self.every, self.workers, self.max_steps, self.hours = Path(run_dir), cfg_d, int(every), workers, int(max_steps), float(hours)
        ov = eval_overrides or {}
        self.scr, self.conf, self.mast = {**SCREEN, **ov.get('screen', {})}, {**CONFIRM, **ov.get('confirm', {})}, {**MASTERY, **ov.get('mastery', {})}
        self.health, self.stop, self.stop_kind, self.origin, self.next_ck, self.pool, self.t0 = None, None, None, None, None, None, time.time()
        self.cache = {}
        self.state = {'stages': list(STAGES), 'stage_i': 1, 'mastered': [], 'checkpoints': [], 'screens': [], 'mastery': [], 'rollbacks': [], 'confirmed_bad': [],
                      'stage': None}
        self.pending = False

    # ------------------------------------------------------------------ stage bookkeeping
    def v(self):
        return STAGES[self.state['stage_i']]

    def prev(self):
        return self.state['mastered'][-1]

    def _new_stage(self, n):
        self.state['stage'] = {'v': self.v(), 'start': n, 'authorized': n + STAGE_BUDGET['initial'], 'best_safe': None, 'best_hist': [], 'rollbacks': 0,
                               'mastery': []}
        self.pending = False
        self.training_env.env_method('set_speed_cap', self.v())
        self.training_env.env_method('set_stage', self.v(), [m['v'] for m in self.state['mastered']])
        print(f"[V06C] ===== stage {self.v():.3f} m/s from {n // 1000}k (prev mastered {self.prev()['v']:.3f}: {self.prev()['name']})", flush=True)

    def _snapshot(self, ck, n, records):
        v = self.v()
        d = self.dir / 'mastered' / f'v{v:.3f}'
        if d.exists():
            raise RuntimeError(f'{d} exists - a mastered snapshot is never overwritten')
        d.mkdir(parents=True)
        src = self.dir / 'checkpoints' / ck
        for suf in ('.zip', '_vecnormalize.pkl', '_config.json', '_c.json'):
            shutil.copy(str(src) + suf, d / f'model{suf}')
        meta = {'speed_mps': v, 'source_checkpoint': str(src) + '.zip', 'new_steps': n, 'spec': list(spec_of(d / 'model.zip')), 'prev': self.prev(),
                'mastery_records': records, 'created': time.strftime('%Y-%m-%d %H:%M:%S')}
        (d / 'MASTERED.json').write_text(json.dumps(meta, indent=1, default=float))
        entry = {'v': v, 'name': f'v{v:.3f}', 'zip': str(d / 'model.zip'), 'spec': meta['spec'], 'source': str(src) + '.zip', 'new_steps': n}
        self.state['mastered'].append(entry)
        (self.dir / 'mastered' / 'INDEX.json').write_text(json.dumps(self.state['mastered'], indent=1))
        print(f"[V06C] *** {v:.3f} m/s MASTERED at {ck} -> permanent snapshot {d}", flush=True)

    # ------------------------------------------------------------------ evaluation
    def _pool(self):
        if self.pool is None:
            self.pool = mp.get_context('spawn').Pool(self.workers)
        return self.pool

    def _eval(self, stem, block, n_leg, n_rob, rob_s, off):
        v, pv = self.v(), self.prev()
        sl = CE.AE.seed_set('V06C_DEV', n_leg, CE.AE.VV.GOAL_CELLS, offset=off)
        sr = CE.AE.seed_set('V06C_DEV', n_rob, CE.AE.VV.GOAL_CELLS, offset=off + 50)
        pols = {'cand': (spec_of(str(stem) + '.zip'), 'v2', v)}
        keys = {'anchor': (f'anchor|{block}', (B.b_spec(None), 'v2', 0.065)), 'prev': (f'prev|{pv["name"]}|{block}', (tuple(pv['spec']), 'v2', pv['v'])),
                'prev_v': (f'prev_v|{pv["name"]}|{v:.3f}|{block}', (tuple(pv['spec']), 'v2', v))}
        for nm, (ck, pol) in keys.items():
            if ck not in self.cache:
                pols[nm] = pol
        rr, _ = CE.AE.VV.standable_only(CE.evaluate(pols, sr, self._pool(), start='robot', seconds_goal=rob_s))
        rl = CE.evaluate(pols, sl, self._pool(), start='legacy')
        for nm, (ck, _) in keys.items():
            if nm in rr:
                self.cache[ck] = {'robot': rr.pop(nm), 'legacy': rl.pop(nm)}
        R = {'robot': {**rr, **{nm: self.cache[ck]['robot'] for nm, (ck, _) in keys.items()}},
             'legacy': {**rl, **{nm: self.cache[ck]['legacy'] for nm, (ck, _) in keys.items()}}}
        common = {p: set.intersection(*[set(by) for by in R[p].values()]) for p in R}
        R = {p: {n: {c: rows for c, rows in by.items() if c in common[p]} for n, by in R[p].items()} for p in R}
        v_of = {'cand': v, 'anchor': 0.065, 'prev': pv['v'], 'prev_v': v}
        return R, {p: CE.summarize(R[p], v_of) for p in R}

    def _eval_accel(self, stem, off):
        v, pv = self.v(), self.prev()
        sched = (pv['v'], self.mast['accel_hold'], self.mast['accel_rate'], v)
        seeds = CE.AE.seed_set('V06C_DEV', self.mast['accel_n'], CE.AE.VV.GOAL_CELLS, offset=off)
        pols = {'cand': (spec_of(str(stem) + '.zip'), 'v2', v)}
        ck = f'accel_prev|{pv["name"]}|{v:.3f}|{off}'
        if ck not in self.cache:
            pols['prev'] = (tuple(pv['spec']), 'v2', v)
        ra, _ = CE.AE.VV.standable_only(CE.evaluate(pols, seeds, self._pool(), start='robot', schedule=sched))
        if 'prev' in ra:
            self.cache[ck] = ra.pop('prev')
        RA = {**ra, 'prev': self.cache[ck]}
        common = set.intersection(*[set(by) for by in RA.values()])
        RA = {n: {c: rows for c, rows in by.items() if c in common} for n, by in RA.items()}
        return RA, CE.summarize(RA, {'cand': v, 'prev': v})

    # ------------------------------------------------------------------ checkpoint decision
    def _save(self):
        n = self.new_steps()
        stem = self.dir / 'checkpoints' / f'checkpoint_{n // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_config.json').write_text(json.dumps(self.cfg_d, indent=1))
        st = self.training_env.env_method('stage_state')[0]
        Path(str(stem) + '_c.json').write_text(json.dumps({'stage_v': self.v(), 'mastered': [m['v'] for m in self.state['mastered']], 'new_steps': n,
                                                           'spec': list(spec_of(str(stem) + '.zip')), 'env': st}, indent=1))
        self.state['checkpoints'].append({'name': stem.name, 'new_steps': n, 'stage_v': self.v(), 'time_h': (time.time() - self.t0) / 3600})
        return stem

    def new_steps(self):
        return int(self.num_timesteps) - self.origin

    def _checkpoint(self):
        stem = self._save()
        n, v, sg = self.new_steps(), self.v(), self.state['stage']
        R, Sm = self._eval(stem, 'screen', self.scr['legacy_n'], self.scr['robot_n'], self.scr['robot_s'], self.scr['off'])
        verdict, why = K.screen(R, Sm, v)
        rec = {'checkpoint': stem.name, 'new_steps': n, 'stage_v': v, 'verdict': verdict, 'why': why, 'score': K.score(Sm), **K.brief(Sm)}
        if verdict == 'WARN':
            Rc, _ = self._eval(stem, 'confirm', self.conf['legacy_n'], self.conf['robot_n'], self.scr['robot_s'], self.conf['off'])
            cv, cwhy = K.confirm(K3.pool_results(R, Rc))
            rec.update({'confirm': cv, 'confirm_why': cwhy})
            verdict = 'BAD' if cv == 'BAD' else 'OK'
        rec['final'] = verdict
        self.state['screens'].append(rec)
        print(f"[V06C screen] {stem.name} @ {v:.3f}: {verdict} | cruise {rec['cruise_l']:.4f} (prev {rec['prev_cruise_l']:.4f} @ {self.prev()['v']:.3f}) | unsafe L "
              f"{rec['unsafe_l']:.3f} (anchor {rec['a2_065_unsafe_l']:.3f}, prev@v {rec['a2_070_unsafe_l']:.3f}) R {rec['unsafe_r']:.3f} | stiff/slow {rec['ss_l']:.3f} "
              f"(anchor {rec['a2_065_ss_l']:.3f}) | 3BW {rec['broke_n']} | hard/td {rec['hard_td']:.4f} | joint speed p99 {rec['speed_p99']:.2f} | surge {rec['surge']:.1f} | "
              f"score {rec['score']:.2f}" + (f" | {'; '.join(why)}" if why else '') + (f" | confirm {rec['confirm']}" if 'confirm' in rec else ''), flush=True)
        if verdict == 'SEVERE':
            self.stop, self.stop_kind = f'severe safety degradation at {v:.3f}: ' + '; '.join(why), 'severe'
            return
        if verdict == 'BAD':
            self.state['confirmed_bad'].append({'checkpoint': stem.name, 'new_steps': n, 'stage_v': v, 'why': rec.get('confirm_why')})
            best = sg['best_safe']
            if best is None or sg['rollbacks'] >= STAGE_BUDGET['max_rollbacks']:
                self.stop, self.stop_kind = (f"confirmed regression at {v:.3f} ({'; '.join(rec.get('confirm_why', []))}); "
                                             + ('no safe checkpoint in this stage' if best is None else 'roll-backs exhausted')), 'confirmed_bad'
                return
            self._restore(best['zip'])
            sg['rollbacks'] += 1
            self.state['rollbacks'].append({'at': stem.name, 'to': best['name'], 'stage_v': v})
            print(f"[V06C] ROLLBACK {sg['rollbacks']}/{STAGE_BUDGET['max_rollbacks']} at {v:.3f}: residual restored from {best['name']}", flush=True)
            return
        if sg['best_safe'] is None or rec['score'] > sg['best_safe']['score'] + 1e-9:
            imp = sg['best_safe'] is None or rec['score'] > sg['best_safe']['score'] + STAGE_BUDGET['plateau_eps']
            sg['best_safe'] = {'name': stem.name, 'zip': str(stem) + '.zip', 'score': rec['score'], 'new_steps': n}
            if imp:
                sg['best_hist'].append({'new_steps': n, 'score': rec['score']})
        if (n - sg['start']) % self.mast['every'] == 0 or self.pending:
            k = len(sg['mastery'])
            blk = self.mast['blocks'][k % 2]
            Rm, Smm = self._eval(stem, f'mastery_{blk}', self.mast['legacy_n'], self.mast['robot_n'], 32.0, blk)
            RA, SA = self._eval_accel(stem, self.mast['accel_off'][k % 2])
            ok, cond = K.mastery(Rm, Smm, v, RA, SA)
            m = {'checkpoint': stem.name, 'new_steps': n, 'stage_v': v, 'block': blk, 'passed': ok, 'failed': [c[0] for c in cond if not c[1]], 'conditions': cond}
            sg['mastery'].append(m)
            self.state['mastery'].append(m)
            print(f"[V06C mastery] {stem.name} @ {v:.3f} block M{1 + self.mast['blocks'].index(blk)}: {'PASS' if ok else 'not yet'}"
                  + ('' if ok else f" (failing: {', '.join(m['failed'])})"), flush=True)
            self.pending = ok
            earlier = [x for x in sg['mastery'][:-1] if x['passed'] and x['block'] != blk and n - x['new_steps'] >= 50_000]
            if ok and earlier:
                self._snapshot(stem.name, n, [earlier[-1], m])
                if self.state['stage_i'] + 1 >= len(STAGES):
                    self.stop, self.stop_kind = f'all stages mastered (top {v:.3f} m/s)', 'complete'
                    return
                self.state['stage_i'] += 1
                self._new_stage(n)
                sg = self.state['stage']
                sg['best_safe'] = {'name': f"mastered v{v:.3f}", 'zip': self.state['mastered'][-1]['zip'], 'score': -1e9, 'new_steps': n}
                return
        hist = sg['best_hist']
        last = hist[-1]['new_steps'] if hist else sg['start']
        if n - sg['start'] >= STAGE_BUDGET['initial'] and n - last >= STAGE_BUDGET['plateau_window'] and not self.pending:
            self.stop, self.stop_kind = f"plateau at {v:.3f}: no new best-safe score since {last // 1000}k; last mastered {self.prev()['v']:.3f}", 'plateau'
            return
        if n >= sg['authorized']:
            recent = any(h['new_steps'] > n - STAGE_BUDGET['chunk'] for h in hist)
            bad_recent = any(b['new_steps'] > n - 100_000 and b['stage_v'] == v for b in self.state['confirmed_bad'])
            if (recent or self.pending) and not bad_recent and n + STAGE_BUDGET['chunk'] - sg['start'] <= STAGE_BUDGET['max']:
                sg['authorized'] = n + STAGE_BUDGET['chunk']
                print(f"[V06C] stage {v:.3f} budget extended to {(sg['authorized'] - sg['start']) // 1000}k", flush=True)
            else:
                self.stop, self.stop_kind = (f"stage {v:.3f} budget ended without mastery ({(n - sg['start']) // 1000}k); last mastered {self.prev()['v']:.3f}"), 'stage_budget'

    def _restore(self, zip_path):
        from stable_baselines3 import PPO as _P
        src = _P.load(str(zip_path), device='cpu')
        self.model.policy.load_state_dict(src.policy.state_dict())
        opt = self.model.policy.optimizer
        self.model.policy.optimizer = opt.__class__(self.model.policy.parameters(), **opt.defaults)

    # ------------------------------------------------------------------ SB3 hooks
    def _on_training_start(self):
        self.origin = int(self.num_timesteps)
        self.next_ck = self.every
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        (self.dir / 'mastered').mkdir(parents=True, exist_ok=True)
        self._seed_parent()
        self._new_stage(0)

    def _seed_parent(self):
        d = self.dir / 'mastered' / 'v0.070'
        if not d.exists():
            d.mkdir(parents=True)
            for suf in ('.zip', '_vecnormalize.pkl', '_config.json', '_b3.json'):
                if Path(str(PARENT) + suf).exists():
                    shutil.copy(str(PARENT) + suf, d / f'model{suf}')
            (d / 'MASTERED.json').write_text(json.dumps({'speed_mps': 0.070, 'source_checkpoint': str(PARENT) + '.zip', 'note': 'copy of V06-B3-A 300K (passed the V06-B3 locked final)',
                                                         'spec': list(spec_of(d / 'model.zip'))}, indent=1))
        self.state['mastered'] = [{'v': 0.070, 'name': 'v0.070 (B3-A 300K)', 'zip': str(d / 'model.zip'), 'spec': list(spec_of(d / 'model.zip')), 'source': str(PARENT) + '.zip',
                                   'new_steps': 0}]
        (self.dir / 'mastered' / 'INDEX.json').write_text(json.dumps(self.state['mastered'], indent=1))

    def _write(self):
        self.state.update({'stopped': self.stop, 'stop_kind': self.stop_kind, 'new_steps': self.new_steps() if self.origin is not None else 0,
                           'hours': (time.time() - self.t0) / 3600, 'top_mastered': self.state['mastered'][-1] if self.state['mastered'] else None, 'updated': time.time()})
        (self.dir / 'c_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')
        if self.state['screens']:
            with open(self.dir / 'metrics.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=sorted({k for s in self.state['screens'] for k in s}))
                w.writeheader()
                for s in self.state['screens']:
                    w.writerow({k: (json.dumps(x) if isinstance(x, (list, dict)) else x) for k, x in s.items()})

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop, self.stop_kind = self.health.reason, 'ppo'
        for info in self.locals.get('infos', []):
            x = info.get('v06')
            if x:
                for k in ('fell', 'surge06_mm', 'reached', 'rho_abs_mean', 'cost_att', 'v_ep'):
                    if np.isfinite(x.get(k, float('nan'))):
                        self.logger.record_mean(f'c_ep/{k}_{x.get("ep_kind", "?")}', float(x[k]))
        if not self.stop and self.new_steps() >= self.next_ck:
            self.next_ck += self.every
            self._checkpoint()
            if not self.stop and (time.time() - self.t0) / 3600 >= self.hours:
                self.stop, self.stop_kind = f"wall-clock budget {self.hours:.1f} h reached at {self.new_steps() // 1000}k (graceful stop at a checkpoint)", 'time'
            self._write()
        if not self.stop and self.new_steps() >= self.max_steps:
            self.stop, self.stop_kind = f'maximum training steps {self.max_steps // 1000}k reached', 'max_steps'
        if self.stop:
            print(f"[V06C] STOPPING ({self.stop_kind}): {self.stop}; top mastered speed {self.state['mastered'][-1]['v']:.3f} m/s", flush=True)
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
        from c_env import V06CEnv
        env = Monitor(V06CEnv(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def build(a, run_dir, n_envs, vec_cls):
    import importlib.util
    import torch as th
    from stable_baselines3 import PPO as _P
    from stable_baselines3.common.vec_env import VecNormalize
    for f in list(BT.parent_files().values()) + [Path(str(PARENT) + s) for s in ('.zip', '_vecnormalize.pkl', '_config.json')]:
        if not Path(f).exists():
            raise SystemExit(f'missing {f}')
    cfg_d = c_config()
    venv = VecNormalize(vec_cls([make_env(cfg_d, i, a.seed) for i in range(n_envs)]), norm_obs=False, norm_reward=True, gamma=0.99)
    ppo = {'learning_rate': PPO['lr'], 'clip_range': PPO['clip'], 'target_kl': PPO['kl'], 'n_epochs': PPO['epochs'], 'n_steps': max(1, PPO['rollout'] // n_envs),
           'batch_size': PPO['batch'], 'gamma': 0.99, 'gae_lambda': 0.95, 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    model = _P.load(str(PARENT) + '.zip', env=venv, device='cpu', tensorboard_log=str(run_dir) if run_dir else None, custom_objects=ppo)
    with open(str(PARENT) + '_vecnormalize.pkl', 'rb') as f:
        pvn = pickle.load(f)
    venv.ret_rms, venv.clip_reward = pvn.ret_rms, float(pvn.clip_reward)
    T.push_state(venv, 1.0)
    venv.env_method('set_speed_cap', STAGES[1])
    venv.env_method('set_stage', STAGES[1], [STAGES[0]])
    spec = importlib.util.spec_from_file_location('v4_train', ROOT / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v4)
    info = {'experiment': 'V06-C Progressive Acceleration (overnight)', 'version': 'V06-C-1', 'parent': str(PARENT) + '.zip', 'parent_sha256': BT.sha(str(PARENT) + '.zip'),
            'frozen': ['V05-A 450K + VecNormalize', 'V06-A2 400K startup correction'], 'stages': list(STAGES), 'ppo': ppo, 'screen': SCREEN, 'confirm': CONFIRM,
            'mastery': MASTERY, 'stage_budget': STAGE_BUDGET, 'hours': a.hours, 'max_steps': a.max_steps, 'criteria': K.describe(), 'simulation_only': True}
    return model, venv, cfg_d, info, v4


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--hours', type=float, default=6.5, help='wall-clock training budget (the run stops gracefully at the next checkpoint)')
    p.add_argument('--max-steps', type=int, default=6_000_000)
    p.add_argument('--n-envs', type=int, default=8)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dry-run', action='store_true')
    return p


def check_args(a):
    if not 0.25 <= a.hours <= 24 or not 100_000 <= a.max_steps <= 10_000_000:
        raise SystemExit('hours 0.25 .. 24, max steps 100k .. 10M')
    run_dir = Path(a.run_dir).resolve()
    if any(run_dir == ROOT / 'runs_v2' / n or (ROOT / 'runs_v2' / n) in run_dir.parents for n in PROTECTED):
        raise SystemExit(f'{run_dir} is a protected run directory')
    return run_dir


def dry_run(a):
    from stable_baselines3 import PPO as _P
    from stable_baselines3.common.vec_env import DummyVecEnv
    model, venv, cfg_d, info, v4 = build(a, None, 2, DummyVecEnv)
    w = venv.envs[0].env
    par = _P.load(str(PARENT) + '.zip', device='cpu')
    obs = venv.reset()
    diff, fin = 0.0, True
    for _ in range(300):
        act, _ = model.predict(obs, deterministic=True)
        pa, _ = par.predict(obs, deterministic=True)
        diff = max(diff, float(np.abs(act - pa).max()))
        obs, r, d, infos = venv.step(act)
        fin &= bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(r)))
    kinds, trans_ok = {}, True
    for k in range(200):
        w.reset(seed=3000 + k)
        if w.env.mode != 'goal':
            continue
        kinds[w.ep_kind] = kinds.get(w.ep_kind, 0) + 1
        if w.ep_kind == 'transition':
            c = w.env.ctrl
            trans_ok &= c.segments[0][0] in (0.065, 0.070) and c.segments[1][0] in (0.070, 0.075) and abs(w.env.goal['D'] - 2.0) < 1e-9
    w.reset(seed=4242)
    from c_env import ScheduleController, make_schedule
    sc = make_schedule(w.env.g, 2.0, 0.070, 0.075, 5.0, 0.01)
    vs = [sc.step(0.02) for _ in range(2000)]
    prof_ok = abs(max(vs) - 0.075) < 1e-9 and abs(vs[int(8.0 / 0.02)] - 0.070) < 1e-9 and sc.switch_t and abs(sc.est - 2.0) < 0.01 and vs[-1] == 0.0
    parent_cfg = json.loads(Path(str(PARENT) + '_config.json').read_text())
    diff_keys = sorted(k for k in set(cfg_d['robust']) | set(parent_cfg['robust']) if cfg_d['robust'].get(k) != parent_cfg['robust'].get(k))
    checks = {'action_equals_b3a_300k': diff, 'finite': fin, 'episode_kinds_200_resets': kinds, 'transitions_valid': trans_ok, 'schedule_profile_ok': bool(prof_ok),
              'config_keys_changed_vs_b3a': diff_keys, 'v05_cap_max': cfg_d['robust']['v05']['cap_max'], 'startup_k': w.k_s, 'cruise_k': w.k_c,
              'policy_std': float(np.exp(model.policy.log_std.detach().numpy()).mean())}
    ok = (diff < 1e-6 and fin and trans_ok and prof_ok and diff_keys == ['v05', 'v06c'] and kinds.get('transition', 0) > 20 and kinds.get('rehearsal', 0) > 10
          and w.k_s == 1.0)
    venv.close()
    print('V06-C DRY RUN (no PPO update, nothing written):\n' + json.dumps({'info': {k: v for k, v in info.items() if k != 'criteria'}, 'checks': checks}, indent=1, default=str))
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
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    model, venv, cfg_d, info, v4 = build(a, run_dir, a.n_envs, SubprocVecEnv)
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'command_{stamp}.json').write_text(json.dumps({'argv': sys.argv, 'cwd': os.getcwd(), 'pid': os.getpid()}, indent=2))
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({**info, 'started': stamp, 'pid': os.getpid()}, indent=2, default=str) + '\n')
    sched = CSchedule(run_dir, cfg_d, a.max_steps, a.hours, workers=a.workers)
    sched.health = v4.PPOHealth(model, run_dir, kl_max=KL_MAX)
    print(f"V06-C: parent {PARENT.name} (B3-A, 0.070 mastered) -> {run_dir}; stages {STAGES}; wall clock {a.hours} h; max {a.max_steps // 1000}k steps", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=a.max_steps, callback=[sched], reset_num_timesteps=True)
    finally:
        model.save(run_dir / 'final_model', exclude=['train'])
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        try:
            venv.close()
        except Exception:                        # noqa: BLE001
            pass
        sched._write()
        done = {'stopped': sched.stop, 'stop_kind': sched.stop_kind, 'new_steps': sched.new_steps() if sched.origin is not None else 0, 'hours': (time.time() - t0) / 3600,
                'mastered': [{k: m[k] for k in ('v', 'name', 'zip', 'source', 'new_steps')} for m in sched.state['mastered']],
                'top_mastered_mps': sched.state['mastered'][-1]['v'] if sched.state['mastered'] else None, 'rollbacks': sched.state['rollbacks']}
        (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
        print(f'saved {run_dir}; {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
