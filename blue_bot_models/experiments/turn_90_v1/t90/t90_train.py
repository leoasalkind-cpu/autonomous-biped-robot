#!/usr/bin/env python3
"""turn_90_v1 PPO: P90 (pivot, from A1) and C90 (arc R 0.30 m, from C2) - SIMULATION ONLY. Prepared and preflighted; launched by the user.

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v1/t90/t90_train.py --branch P90 --run-dir experiments/turn_90_v1/runs/P90
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v1/t90/t90_train.py --branch C90 --preflight      # whole path, tiny budget

WHAT TRAINS: an independent trainable copy of the parent's learned turn residual (parents/<branch>/: the parent's SB3 checkpoint = actor,
critic, log-std and optimiser state), the parent's learner architecture (Pi-only actor inputs, mirror-symmetric, K 0.3 / steering K),
the parent's PPO settings. FROZEN: the V06-B3-A walker (base + startup + cruise policies and their normalisation: read-only NumPy
arrays, hash-checked in every worker at every checkpoint) and stop_and_stand_v1's stand controller. No VecNormalize.
WHAT CHANGES (t90_settings.py): the branch's controller change(s); the angle mix from the FIRST rollout (shuffled per-worker deck: 60 %
90 deg, 25 % 45 deg, 15 % 15 deg, left = right at each angle; no curriculum); the post-hold scored for 5 s like the success check (foot-
slide penalty + success bonus, added to the parent's own reward); fresh T90_TRAIN episodes.
GATES every 100K steps (and at step 0 = the parent with the new controller): matched T90_SELECT pairs (offset 0), +-90 deg (n90 seeds x
6 cells x left/right) plus +-45 / +-15 deg regression (nreg seeds), the turn_90_v1 success metric, protective stops, clearance.
STOPPING: (1) the step budget; (2) success: +-90 success >= 95 % with no protective stop at 3 consecutive gates and no regression below
step 0 at 15 / 45 deg; (3) plateau: after half the budget, no new best +-90 gate success for 15 gates; (4) collapse: +-90 stop rate >=
step-0 rate + 15 points at 3 consecutive gates; (5) any failed assertion aborts (no DONE.json: the launcher then skips selection).
HARD ASSERTIONS before learn() and at every checkpoint: A1 the optimiser holds only the learner's parameters; A2 walker hash-identical and
read-only in every worker; A3 the 362 protected files, all of turn_compare_v1 (code, candidates, checkpoints, records), the parent
copies and the frozen turn_90_v1 code match (t90_integrity); A4 new run directory outside every protected folder; A5 training and gate
seeds disjoint from T90_FINAL and from every earlier block; A6 every gate episode was run by the turn_90_v1 controller.
OUTPUT <run>/checkpoints/<tag>_<N>k.{zip,actor.npz,json} (incl. <tag>_0k = step 0), gates.jsonl, train_log.csv, config.json, DONE.json.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t90_common as C  # noqa: E402
import t90_settings as S  # noqa: E402
import t90_dispatch  # noqa: E402,F401
import t90_controllers as TC  # noqa: E402
import t90_integrity as TI  # noqa: E402
import cmp_sim as CS  # noqa: E402
import arc_train as AT  # noqa: E402

PKG = C.PKG.resolve()
FORCE_STOP = None                 # preflight only: exercises the success-stop path


def integrity():
    v = TI.verify(quiet=True)
    assert v['ok'], f'A3 integrity failed: {json.dumps({k: x for k, x in v.items() if isinstance(x, dict) and not x["ok"]})}'
    return {k: (x['n'] if isinstance(x, dict) else x) for k, x in v.items()}


def deck(rng):
    d = []
    for A, share in S.MIX.items():
        k = int(round(S.DECK * share))
        assert k % 2 == 0, (A, k)
        d += [(A, +1.0)] * (k // 2) + [(A, -1.0)] * (k // 2)
    assert len(d) == S.DECK
    return [d[i] for i in rng.permutation(len(d))]


class Branch:
    def __init__(self, name):
        self.name, self.spec = name, S.SETTINGS[name]
        self.kind, self.tag, self.ctl_settings = self.spec['kind'], self.spec['tag'], self.spec['controller']
        self.parent_zip = TI.PARENTS / name / f"{self.spec['parent_ckpt']}.zip"
        self.parent_npz = TI.PARENTS / name / f"{self.spec['parent_ckpt']}.actor.npz"
        if self.kind == 'arc':
            import arc_policy as AP
            self.T, self.P, self.radius = AT, AP, float(self.spec['radius_m'])
            assert self.radius == CS.RADII['C'] == 0.30
        else:
            import tip_train as TT
            import tip_policy as TP
            self.T, self.P, self.radius = TT, TP, None

    def cand(self, npz, name='gate'):
        c = {'name': name, 'kind': self.kind, 'policy': str(npz), 't90': self.ctl_settings}
        if self.radius:
            c['radius'] = self.radius
        return c

    # ------------------------------------------------------------------ environment
    def env_cls(self):
        import gymnasium as gym
        Base, kind, cs, bid, R = self.T.make_env_cls(), self.kind, self.ctl_settings, self.spec['branch_id'], self.radius
        T, Tm = self.T, self

        class Env90(Base):
            def __init__(self, worker=0):
                if kind == 'arc':
                    super().__init__(R, worker, 0)
                else:
                    super().__init__(worker, 0)
                self.rng = np.random.default_rng([C.SEEDS['T90_TRAIN'], bid, worker])
                self.deck, self._hs, self.mix_count = [], None, {}

            def _new_controller(self):
                if kind == 'arc':
                    ctl = TC.ArcTurn90(self.R, cs['arc'], cs['sas'], cs['t90'], turn_policy=self.hook)
                    AT.freeze_walker(ctl.walker)
                    h = AT.walker_hash(ctl.walker)
                else:
                    ctl = TC.make_pivot90(cs['pivot'], cs['sas'], cs['t90'], turn_policy=self.hook)
                    T.SAST.freeze_walker(ctl.walker)
                    h = T.SAST.walker_hash(ctl.walker)
                if self.wh is not None and h != self.wh:
                    raise RuntimeError('walker parameters / normalisation changed')
                self.wh = h
                return ctl

            def angle_counts(self):
                return dict(self.mix_count)

            def _angle(self):
                if not self.deck:
                    self.deck = deck(self.rng)
                A, sg = self.deck.pop()
                key = f'{A:.0f}{"L" if sg > 0 else "R"}'
                self.mix_count[key] = self.mix_count.get(key, 0) + 1
                lo, hi = S.JITTER[A]
                return A * (float(self.rng.uniform(lo, hi)) if hi > lo else 1.0), sg

            def reset(self, *, seed=None, options=None):
                gym.Env.reset(self, seed=seed)
                r = self.rng
                while True:
                    self.n_ep += 1
                    cell = CS.CELL_NAMES[int(r.integers(len(CS.CELL_NAMES)))]
                    sd = C.SEEDS['T90_TRAIN'] + 40_000_000 * (bid - 1) + 1_000_000 * self.worker + self.n_ep
                    assert self.n_ep < 1_000_000 and self.worker < 40 and sd < C.SEEDS['T90_TRAIN'] + C.TRAIN_SPAN
                    self.plant = CS.TurnPlant(cell, sd)
                    if self.plant.standable:
                        break
                self.ctl = self._new_controller()
                self.ctl.begin(self.plant.obs, self.plant.yaw())
                A, sg = self._angle()
                self.target = math.radians(A) * sg
                self.cell, self.A = cell, A
                if kind == 'arc':
                    import arc_criteria as AC
                    self.poly = CS.arc_polyline(self.R, self.target)
                    self.end = CS.arc_point(self.R, self.target)
                    self.end_tol = AC.limits(A, self.R)['P2'] / 1000.0
                for _ in range(int(round(T.PLAN['pre_hold_s'] / self.plant.dt))):
                    self._full_tick()
                    if self.plant.done:
                        return self.reset()
                St = self.plant.sim_state()
                self.yaw0, self.xy0 = St['yaw_u'], St['xy'].copy()
                self.p_ref, self.r_ref = St['pitch'], St['roll']
                self.rem_prev = abs(self.target)
                self.max_d = 0.0
                e = (self.ctl.turn_left if self.target > 0 else self.ctl.turn_right)(abs(math.degrees(self.target)), command_id='T')
                assert e['accepted'], e
                self.t_cmd = self.plant.env.episode.t
                self.t_max = T.PLAN['timeout_pad_s'] + 30.0 + 0.8 * A
                self._prepare()
                return self._obs(), {}

            def _post_hold(self):
                """5 s in HOLD_HOME with no learner involvement, measured exactly like the success check (t90_common.hold_checks)."""
                S0 = self.plant.sim_state()
                xy0, yaw0, feet0 = S0['xy'].copy(), S0['yaw_u'], S0['feet_xy'].copy()
                st = {'drift': 0.0, 'slide': 0.0, 'nb': 0, 'n': 0, 'lift': 0, 'tilt': [], 'stayed': True}
                for _ in range(int(round(S.HOLD['post_hold_s'] / self.plant.dt))):
                    self._full_tick()
                    if self.plant.done:
                        self._hs = None
                        return None
                    Sx = self.plant.sim_state()
                    st['drift'] = max(st['drift'], 1000 * float(np.linalg.norm(Sx['xy'] - xy0)))
                    st['slide'] = max(st['slide'], 1000 * float(np.linalg.norm(Sx['feet_xy'] - feet0, axis=1).max()))
                    st['n'] += 1
                    st['nb'] += int(Sx['load_l'] > Sx['loaded_thr'] and Sx['load_r'] > Sx['loaded_thr'])
                    st['lift'] += int(Sx['new_step'])
                    st['tilt'].append(math.hypot(Sx['pitch'] - self.p_ref, Sx['roll'] - self.r_ref))
                    st['stayed'] &= self.ctl.status() == self.ctl.HOLD_HOME
                yd = math.degrees(self.plant.sim_state()['yaw_u'] - yaw0)
                self._hs = {'hold_yaw_drift_deg': yd, 'hold_drift_mm': st['drift'], 'hold_foot_slide_mm': st['slide'],
                            'hold_both_loaded': st['nb'] / max(st['n'], 1), 'hold_liftoffs': st['lift'],
                            'hold_tilt_deg': float(np.mean(st['tilt'])) if st['tilt'] else 0.0, 'stayed_hold': st['stayed'], 'motion_starts': 1}
                return (st['drift'] / 1000.0, abs(yd)) if kind == 'pivot' else st['drift'] / 1000.0

            def step(self, action):
                self._hs = None
                obs, r, term, trunc, info = super().step(action)
                if info.get('hold') and self._hs is not None:
                    hs = self._hs
                    ok = abs(info['err_deg']) <= C.HEAD_TOL_DEG and all(C.hold_checks(hs).values())
                    H = S.HOLD
                    r = float(r) - H['slide_w'] * min(hs['hold_foot_slide_mm'] / H['slide_scale_mm'], 4.0) + H['success_bonus'] * float(ok)
                    info.update(success=bool(ok), hold_slide_mm=hs['hold_foot_slide_mm'])
                return obs, r, term, trunc, info
        return Env90

    def build(self, workers):
        import torch as th
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import SubprocVecEnv
        from bluebot_portable import Controller
        from sas_controller import WALKER_DIR
        th.set_num_threads(1)
        Env = self.env_cls()
        venv = SubprocVecEnv([(lambda i=i: Env(i)) for i in range(workers)], start_method='spawn')
        perm, sign, aperm, asign = self.P.mirror_maps(Controller(WALKER_DIR))
        P = self.T.PPO_CFG
        model = PPO(self.T.make_policy_cls(), venv, learning_rate=P['lr'], n_steps=P['n_steps'], batch_size=P['batch'], n_epochs=P['epochs'],
                    clip_range=P['clip'], target_kl=P['target_kl'], gamma=P['gamma'], gae_lambda=P['gae'], ent_coef=P['ent'],
                    policy_kwargs=dict(log_std_init=P['log_std'], mirror=(perm.tolist(), sign.tolist(), aperm.tolist(), asign.tolist())),
                    device='cpu', seed=C.SEEDS['T90_TRAIN'] + self.spec['branch_id'], verbose=0)
        model.set_parameters(str(self.parent_zip), exact_match=True, device='cpu')     # weights + log-std + optimiser state
        return model, venv

    def actor_diff(self, model, npz, rng_seed=7):
        import torch as th
        load = self.P.load_arc_policy if self.kind == 'arc' else self.P.load_turn_policy
        npol = load(str(npz))
        x = np.random.default_rng(rng_seed).normal(0, 1, (64, model.policy.observation_space.shape[0])).astype(np.float32)
        with th.no_grad():
            mt = model.policy.get_distribution(th.as_tensor(x)).distribution.mean.numpy()
        mn = np.array([npol.mean(xi[:self.P.N_ACTOR].astype(float)) for xi in x])
        return float(np.abs(mt - mn).max())

    def check_init(self, model):
        d = self.actor_diff(model, self.parent_npz)
        assert d < 1e-4, f'warm start does not reproduce the parent actor {self.parent_npz.name}: max |diff| {d}'
        import torch as th
        import zipfile
        import io
        with zipfile.ZipFile(self.parent_zip) as z:
            ref = th.load(io.BytesIO(z.read('policy.pth')), map_location='cpu')
        cur = model.policy.state_dict()
        diff = max(float((cur[k] - ref[k]).abs().max()) for k in ref)
        assert diff == 0.0, f'policy state differs from the parent checkpoint by {diff}'
        n_train = int(sum(p.numel() for p in model.policy.parameters() if p.requires_grad))
        return {'init_actor_max_abs_diff_vs_parent_npz': d, 'policy_state_max_abs_diff_vs_parent_zip': diff, 'trainable_parameters': n_train,
                'log_std': model.policy.log_std.detach().numpy().round(4).tolist()}

    def seeds(self):
        b = C.assert_blocks()
        bid = self.spec['branch_id']
        lo = C.SEEDS['T90_TRAIN'] + 40_000_000 * (bid - 1)
        hi = lo + 40_000_000
        fin = b['T90_FINAL']
        assert hi <= C.SEEDS['T90_TRAIN'] + C.TRAIN_SPAN and (hi <= fin[0] or fin[1] <= lo), 'A5 training seeds overlap T90_FINAL'
        g = S.GATE
        assert g['block'] == 'T90_SELECT' and S.SELECT['block'] == 'T90_SELECT'
        assert g['offset'] + max(g['n90'], g['nreg']) <= S.SELECT['offset'], 'gate and selection seeds overlap'
        return {'train': (lo, hi), 'gate': ('T90_SELECT', g['offset'], g['n90'], g['nreg']), 'blocks': b}

    # ------------------------------------------------------------------ gate
    def gate(self, npz, n90, nreg, workers, offset=None, block=None):
        import cmp_scenarios as SC
        assert getattr(SC.make_controller, 't90', False), 'turn_90_v1 dispatch not installed'
        offset = S.GATE['offset'] if offset is None else offset
        block = block or S.GATE['block']
        assert block != 'T90_FINAL'
        cand = self.cand(npz)
        tasks = []
        for A, n in ((90.0, n90), (45.0, nreg), (15.0, nreg)):
            if n > 0:
                tasks += [dict(cand=cand, cell=cl, seed=s, angle_deg=sg * A, post_hold_s=C.HOLD_S, sweep=(A == 90.0))
                          for cl in CS.CELL_NAMES for s in C.seed_list(block, cl, n, offset) for sg in (+1, -1)]
        rows = SC.run_many(tasks, workers)
        ok = [r for r in rows if 'error' not in r]
        assert ok and all(r.get('controller') == TC.VERSION for r in ok), 'A6 a gate episode was not run by the turn_90_v1 controller'
        out = {'controller': TC.VERSION, 'errors': len(rows) - len(ok)}
        for A in (90.0, 45.0, 15.0):
            rr = [r for r in ok if abs(r['angle_deg']) == A]
            if not rr:
                continue
            sm = C.summarise(rr)
            keys = ('n', 'success', 'success_rate', 'stops', 'stop_rate', 'stop_reasons', 'heading_miss', 'hold_fail', 'no_hold',
                    'heading_abs_err_p95_deg', 'turn_s_median', 'turn_s_p95', 'time_to_qualified_s_median', 'time_to_qualified_s_p95',
                    'clearance_radius_p95_mm', 'swept_area_cm2_p95', 'end_err_mm_p95', 'excluded_not_standable')
            out[f'{A:.0f}'] = {d: {k: sm[d].get(k) for k in keys} for d in ('left', 'right', 'both')}
        return out


def score(g):
    b = g['90']['both']
    return (b['success_rate'], -b['stop_rate'])


def train(a, run, steps, every, n90, nreg):
    from stable_baselines3.common.callbacks import BaseCallback
    B = Branch(a.branch)
    T = B.T
    ref = AT.reference_walker_hash()
    (run / 'checkpoints').mkdir(parents=True)
    model, venv = B.build(a.workers)
    info = T.assert_frozen(model, venv, ref)
    init = B.check_init(model)
    seeds = B.seeds()
    code = integrity()
    cfg = {'version': 'turn_90_v1 PPO', 'branch': a.branch, 'kind': B.kind, 'radius_m': B.radius, 'parent': B.spec['parent'],
           'parent_checkpoint': str(B.parent_zip.relative_to(C.EXP)), 'parent_sha256': C.sha(B.parent_zip), 'init_check': init,
           'controller_version': TC.VERSION, 'controller_settings': B.ctl_settings, 'ppo': T.PPO_CFG, 'base_reward': T.REWARD,
           'hold_reward': S.HOLD, 'plan': {k: v for k, v in T.PLAN.items() if k in ('pre_hold_s', 'timeout_pad_s')}, 'mix': {str(k): v for k, v in S.MIX.items()},
           'deck': S.DECK, 'jitter': {str(k): v for k, v in S.JITTER.items()}, 'gate': {**S.GATE, 'every': every, 'n90': n90, 'nreg': nreg},
           'stop_rules': S.STOP, 'steps': steps, 'workers': a.workers, 'seed_ranges': seeds, 'frozen_check': info, 'integrity': code,
           'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    (run / 'config.json').write_text(json.dumps(cfg, indent=1, default=str))
    tag = B.tag
    print(f"[{tag}] {a.branch} warm start from {cfg['parent_checkpoint']} (policy state identical; actor max |diff| vs parent export "
          f"{init['init_actor_max_abs_diff_vs_parent_npz']:.1e}; {init['trainable_parameters']} trainable parameters); controller "
          f"{json.dumps(B.ctl_settings['t90'])}; walker frozen in {info['workers_checked']} workers; integrity {code}", flush=True)

    def save_ckpt(stem):
        model.save(str(stem) + '.zip')
        B.P.export_sb3(str(stem) + '.zip', str(stem) + '.actor.npz')

    stem0 = run / 'checkpoints' / f'{tag}_0k'
    save_ckpt(stem0)
    d0 = B.actor_diff(model, str(stem0) + '.actor.npz')
    assert d0 < 1e-4, d0
    g0 = B.gate(str(stem0) + '.actor.npz', n90, nreg, S.GATE['workers'])
    (run / 'gates.jsonl').open('a').write(json.dumps({'steps': 0, 'checkpoint': stem0.name, 'step0': True, **g0}, default=float) + '\n')
    Path(str(stem0) + '.json').write_text(json.dumps({'steps': 0, 'gate': g0, 'controller': TC.VERSION, 'controller_settings': B.ctl_settings},
                                                     indent=1, default=float))
    b0 = g0['90']['both']
    print(f"[{tag}] step 0 (parent policy + new controller) gate: +-90 success {b0['success']}/{b0['n']}, stops {b0['stops']}, "
          f"45: {g0['45']['both']['success']}/{g0['45']['both']['n']}, 15: {g0['15']['both']['success']}/{g0['15']['both']['n']}", flush=True)

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next, self.t0, self.cur = every, time.time(), np.zeros(a.workers)
            self.ep = {'r': [], 'unsafe': [], 'succ': [], 'A': []}
            self.best, self.best_at, self.n_gates = score(g0), 0, 0
            self.succ_streak, self.coll_streak, self.stop_reason = 0, 0, None
            self.log = open(run / 'train_log.csv', 'w', newline='')
            self.w = csv.writer(self.log)
            self.w.writerow(['steps', 'elapsed_s', 'steps_per_s', 'episodes', 'mean_return', 'unsafe_rate', 'train_success_90', 'approx_kl',
                             'explained_var', 'gate_success_90', 'gate_stops_90', 'gate_success_45', 'gate_success_15', 'best_success_90'])

        def _on_step(self):
            self.cur += self.locals['rewards']
            for i, (d, inf) in enumerate(zip(self.locals['dones'], self.locals['infos'])):
                if d:
                    self.ep['r'].append(float(self.cur[i]))
                    self.ep['unsafe'].append(float('unsafe' in inf))
                    self.ep['succ'].append(float(inf.get('success', False)))
                    self.ep['A'].append(float(inf.get('A', 0.0)))
                    self.cur[i] = 0.0
            if self.num_timesteps >= self.next:
                self._ckpt()
                self.next += every
            return self.stop_reason is None

        def _ckpt(self):
            k = self.num_timesteps // 1000
            stem = run / 'checkpoints' / f'{tag}_{k}k'
            save_ckpt(stem)
            info2 = T.assert_frozen(self.model, self.training_env, ref)
            integrity()
            g = B.gate(str(stem) + '.actor.npz', n90, nreg, S.GATE['workers'])
            self.n_gates += 1
            sc = score(g)
            if sc[0] > self.best[0] + 1e-9:
                self.best, self.best_at = sc, self.n_gates
            b90, s0 = g['90']['both'], g0
            reg_ok = all(g[A]['both']['success_rate'] >= s0[A]['both']['success_rate'] - 1e-9 for A in ('45', '15'))
            good = (b90['success_rate'] >= S.STOP['success_rate'] and b90['stops'] == 0 and reg_ok) or FORCE_STOP == 'success'
            self.succ_streak = self.succ_streak + 1 if good else 0
            bad = b90['stop_rate'] >= s0['90']['both']['stop_rate'] + S.STOP['collapse_margin']
            self.coll_streak = self.coll_streak + 1 if bad else 0
            if self.succ_streak >= S.STOP['success_consecutive']:
                self.stop_reason = 'success'
            elif self.coll_streak >= S.STOP['collapse_consecutive']:
                self.stop_reason = 'collapse'
            elif self.num_timesteps >= S.STOP['plateau_min_frac'] * steps and self.n_gates - self.best_at >= S.STOP['plateau_gates']:
                self.stop_reason = 'plateau'
            el = time.time() - self.t0
            lg = self.model.logger.name_to_value
            num = lambda v: float(v) if isinstance(v, (int, float, np.floating, np.integer)) else ''
            m = lambda x: round(float(np.mean(x[-300:])), 3) if x else ''
            s90 = [s for s, A in zip(self.ep['succ'], self.ep['A']) if A >= 89.0]
            row = [int(self.num_timesteps), round(el), round(self.num_timesteps / el, 1), len(self.ep['r']), m(self.ep['r']), m(self.ep['unsafe']),
                   m(s90), num(lg.get('train/approx_kl')), num(lg.get('train/explained_variance')), round(b90['success_rate'], 3), b90['stops'],
                   round(g['45']['both']['success_rate'], 3), round(g['15']['both']['success_rate'], 3), round(self.best[0], 3)]
            self.w.writerow(row)
            self.log.flush()
            mix = {}
            for c in self.training_env.env_method('angle_counts'):
                for kk, v in c.items():
                    mix[kk] = mix.get(kk, 0) + v
            rec = {'steps': int(self.num_timesteps), 'checkpoint': stem.name, **g, 'succ_streak': self.succ_streak, 'collapse_streak': self.coll_streak,
                   'best_success_90': self.best[0], 'best_at_gate': self.best_at, 'stop_reason': self.stop_reason, 'episode_mix': mix}
            with (run / 'gates.jsonl').open('a') as f:
                f.write(json.dumps(rec, default=float) + '\n')
            Path(str(stem) + '.json').write_text(json.dumps({'steps': int(self.num_timesteps), 'elapsed_s': el, 'walker_hash': info2['walker_hash'],
                                                             'integrity': 'match', 'gate': g, 'log': row, 'controller': TC.VERSION,
                                                             'controller_settings': B.ctl_settings}, indent=1, default=float))
            L, R = g['90']['left'], g['90']['right']
            print(f"[{tag}] {stem.name}: +-90 success L {L['success']}/{L['n']} R {R['success']}/{R['n']} (best {self.best[0]:.2f}), stops "
                  f"{b90['stops']}, 45 {g['45']['both']['success']}/{g['45']['both']['n']}, 15 {g['15']['both']['success']}/{g['15']['both']['n']}, "
                  f"turn median {b90['turn_s_median']:.1f} s, {row[2]} steps/s, mix {mix}"
                  + (f'  -> STOP ({self.stop_reason})' if self.stop_reason else ''), flush=True)

    cb = CB()
    model.learn(total_timesteps=steps, callback=cb, reset_num_timesteps=True)
    if cb.stop_reason is None and model.num_timesteps >= cb.next - every + 1000:
        cb._ckpt()
    integrity()
    final = T.assert_frozen(model, venv, ref)
    (run / 'DONE.json').write_text(json.dumps({'steps': int(model.num_timesteps), 'branch': a.branch, 'stop_reason': cb.stop_reason or 'budget',
                                               'best_gate_success_90': cb.best[0], 'walker_hash': final['walker_hash'], 'integrity': 'match',
                                               'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    print(f"[{tag}] DONE at {model.num_timesteps} steps ({cb.stop_reason or 'budget'}); integrity matches; walker unchanged", flush=True)
    venv.close()
    return cb


def check_run_dir(run):
    run = run.resolve()
    assert not run.exists(), f'A4 {run} exists (new directory required; nothing is overwritten)'
    if str(run).startswith(str(PKG)):
        rel = run.relative_to(PKG)
        bad = rel.parts[0] in AT.PROTECTED_DIRS or any(p in rel.parts for p in ('stop_and_stand_v1', 'turn_in_place_v1', 'turn_compare_v1',
                                                                                  'candidates', 'parents', 'integrity'))
        assert not bad, f'A4 {run} is inside a protected folder'
    return run


def preflight(a):
    import tempfile
    global FORCE_STOP
    out = {'branch': a.branch}
    B = Branch(a.branch)
    n_roll = B.T.PPO_CFG['n_steps'] * a.workers
    with tempfile.TemporaryDirectory(dir=str(C.RESULTS)) as td:
        run = Path(td) / 'preflight_run'
        t0 = time.time()
        train(a, run, steps=2 * n_roll, every=n_roll, n90=1, nreg=1)
        el = time.time() - t0
        ck = sorted((run / 'checkpoints').glob('*.zip'), key=lambda p: int(p.stem.rsplit('_', 1)[-1].rstrip('k')))
        gates = [json.loads(l) for l in (run / 'gates.jsonl').read_text().splitlines()]
        cfg = json.loads((run / 'config.json').read_text())
        out.update({'steps': 2 * n_roll, 'wall_s': el, 'checkpoints': [p.name for p in ck], 'gates_logged': len(gates),
                    'step0_gate': {k: gates[0][k] for k in ('90', '45', '15', 'controller')}, 'init_check': cfg['init_check'],
                    'controller_settings': cfg['controller_settings'], 'seed_ranges': cfg['seed_ranges'], 'integrity': cfg['integrity'],
                    'episode_mix_after_2_rollouts': gates[-1].get('episode_mix'), 'done': json.loads((run / 'DONE.json').read_text()),
                    'files': sorted(str(p.relative_to(run)) for p in run.rglob('*') if p.is_file())})
        from stable_baselines3 import PPO
        m = PPO.load(str(ck[-1]), device='cpu')
        out['reload_torch_vs_numpy_max_abs'] = B.actor_diff(m, str(ck[-1]).replace('.zip', '.actor.npz'), 1)
        assert out['reload_torch_vs_numpy_max_abs'] < 1e-4
        m0 = PPO.load(str(ck[0]), device='cpu')
        out['step0_reload_vs_parent_npz_max_abs'] = B.actor_diff(m0, B.parent_npz, 2)
        assert out['step0_reload_vs_parent_npz_max_abs'] < 1e-4
        out['policy_moved_from_parent'] = B.actor_diff(m, B.parent_npz, 3)
        assert out['policy_moved_from_parent'] > 0
        FORCE_STOP = 'success'
        run2 = Path(td) / 'preflight_stop'
        cb2 = train(a, run2, steps=5 * n_roll, every=n_roll, n90=1, nreg=1)
        FORCE_STOP = None
        d2 = json.loads((run2 / 'DONE.json').read_text())
        out['stop_rule_path'] = {'stop_reason': cb2.stop_reason, 'steps': d2['steps'], 'budget': 5 * n_roll}
        assert cb2.stop_reason == 'success' and d2['steps'] < 5 * n_roll
    out['integrity_after'] = integrity()
    (C.RESULTS / f't90_preflight_{a.branch}.json').write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != 'files'}, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--branch', choices=sorted(S.SETTINGS), required=True)
    ap.add_argument('--run-dir', default=None)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--every', type=int, default=S.GATE['every'])
    ap.add_argument('--n90', type=int, default=S.GATE['n90'])
    ap.add_argument('--nreg', type=int, default=S.GATE['nreg'])
    ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    integrity()
    if a.preflight:
        return preflight(a)
    assert a.run_dir, '--run-dir is required'
    train(a, check_run_dir(Path(a.run_dir)), a.steps or S.SETTINGS[a.branch]['steps'], a.every, a.n90, a.nreg)


if __name__ == '__main__':
    main()
