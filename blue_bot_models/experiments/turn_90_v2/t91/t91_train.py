#!/usr/bin/env python3
"""C91 PPO: one arc run (R 0.30 m) from c90_0k with the revised controller and the revised reward (SIMULATION ONLY). Launched by the user.

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/t91_train.py --run-dir experiments/turn_90_v2/runs/C91
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/t91_train.py --preflight
WARM START: an independent trainable copy of c90_0k (turn_90_v1/runs/C90/checkpoints/c90_0k.zip: actor, critic, log-std, optimiser
state; hash-checked against results/step0_hashes.json and against turn_90_v1's parent copy of C2). Only the learner trains; the
V06-B3-A walker and its normalisation are frozen and hash-checked in every worker at every checkpoint; the stand controller, every
protective rule and limit are unchanged. PPO settings = the parent's (arc_train.PPO_CFG, gamma 0.99).
ENVIRONMENT: t91_env.Env91 (revised controller t91_settings.CONTROLLER, revised reward t91_settings.REWARD, the 60 / 25 / 15 %
90 / 45 / 15 deg deck from the first rollout, left = right at each angle, fresh T91_TRAIN episodes).
GATES (t91_settings.GATE): step 0 (= c90_0k + the revised controller) and every `every` steps, on T91_SELECT offset 0.
STOPPING (t91_settings.STOP): budget; success; collapse; plateau = after plateau_min_frac of the budget, no gate has beaten the best
gate so far by >= the margin (one binomial standard error of the step-0 gate) for plateau_gates gates. Any failed assertion aborts
(no DONE.json -> the launcher skips selection).
OUTPUT <run>/checkpoints/c91_<N>k.{zip,actor.npz,json} (c91_0k = step 0), gates.jsonl, train_log.csv, config.json, DONE.json
"""
import argparse
import csv
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402
import t91_settings as S  # noqa: E402
import t91_sim as M  # noqa: E402
import t91_env as E  # noqa: E402
import t91_integrity as TI  # noqa: E402
import arc_train as AT  # noqa: E402
import arc_policy as AP  # noqa: E402

TAG = 'c91'
FORCE_STOP = None


def integrity():
    v = TI.verify(quiet=True)
    assert v['ok'], f'integrity failed: {json.dumps({k: x for k, x in v.items() if isinstance(x, dict) and not x.get("ok", True)}, default=str)[:2000]}'
    return {k: (x.get('n') if isinstance(x, dict) else x) for k, x in v.items()}


def spec(policy=None):
    s = M.spec_for('C90', S.CONTROLLER)
    s['name'] = 'C91'
    if policy is not None:
        s['policy'] = str(policy)
    return s


def check_step0_files():
    h = json.loads((C.RESULTS / 'step0_hashes.json').read_text())['C90']
    z = str(C.STEP0['C90'])
    assert C.sha(z + '.zip') == h['.zip'] and C.sha(z + '.actor.npz') == h['.actor.npz'], 'c90_0k files changed'
    import torch as th
    par = C.V1 / 'parents' / 'C90' / 'arc_C2_1500k.zip'
    with zipfile.ZipFile(z + '.zip') as a, zipfile.ZipFile(par) as b:
        sa = th.load(io.BytesIO(a.read('policy.pth')), map_location='cpu')
        sb = th.load(io.BytesIO(b.read('policy.pth')), map_location='cpu')
    d = max(float((sa[k] - sb[k]).abs().max()) for k in sb)
    assert d == 0.0, f'c90_0k policy differs from the C2 parent copy by {d}'
    return {'c90_0k_sha256': h, 'policy_state_diff_vs_C2_parent': d}


# ------------------------------------------------------------------------------------------------ gates / evaluation
def _gate_w(t):
    try:
        return M.run_plain(t['spec'], t['cell'], t['seed'], t['angle_deg'])
    except Exception as ex:
        import traceback
        return {'cell': t['cell'], 'seed': t['seed'], 'angle_deg': t['angle_deg'], 'error': repr(ex), 'tb': traceback.format_exc()}


def evaluate(npz, block, offset, n90, nreg, workers=7, pool=None):
    import multiprocessing as mp
    assert block in ('T91_SELECT', 'T91_CONFIRM', 'T91_DEV')
    sp = spec(npz)
    tasks = [dict(spec=sp, cell=cl, seed=s, angle_deg=sg * A) for A, n in ((90.0, n90), (45.0, nreg), (15.0, nreg)) if n > 0
             for cl in C.CS.CELL_NAMES for s in C.seed_list(block, cl, n, offset) for sg in (+1, -1)]
    if pool is None:
        with mp.get_context('spawn').Pool(workers) as p:
            rows = p.map(_gate_w, tasks, chunksize=1)
    else:
        rows = pool.map(_gate_w, tasks, chunksize=1)
    ok = [r for r in rows if 'error' not in r]
    assert ok and all(r.get('controller') == M.VERSION for r in ok), 'an evaluation episode was not run by the turn_90_v2 controller'
    out = {'controller': M.VERSION, 'errors': len(rows) - len(ok), 'block': block, 'offset': offset}
    keys = ('n', 'success', 'success_rate', 'stops', 'stop_rate', 'stop_reasons', 'heading_miss', 'hold_fail', 'no_hold',
            'heading_abs_err_p95_deg', 'turn_s_median', 'time_to_qualified_s_median', 'clearance_radius_p95_mm', 'end_err_mm_p95',
            'excluded_not_standable', 'overshoot_p95_deg')
    for A in (90.0, 45.0, 15.0):
        rr = [r for r in ok if abs(r['angle_deg']) == A]
        if rr:
            sm = C.summarise(rr)
            out[f'{A:.0f}'] = {d: {k: sm[d].get(k) for k in keys} for d in ('left', 'right', 'both')}
    out['rows'] = [{k: r.get(k) for k in ('cell', 'seed', 'angle_deg', 'outcome', 'unsafe_reason', 'heading_err_deg', 'turn_s')} for r in ok]
    return out


# ------------------------------------------------------------------------------------------------ build
def build(workers, W):
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from bluebot_portable import Controller
    from sas_controller import WALKER_DIR
    th.set_num_threads(1)
    Env = E.make_env_cls(spec(), W, block='T91_TRAIN')
    venv = SubprocVecEnv([(lambda i=i: Env(i)) for i in range(workers)], start_method='spawn')
    perm, sign, aperm, asign = AP.mirror_maps(Controller(WALKER_DIR))
    P = AT.PPO_CFG
    model = PPO(AT.make_policy_cls(), venv, learning_rate=P['lr'], n_steps=P['n_steps'], batch_size=P['batch'], n_epochs=P['epochs'],
                clip_range=P['clip'], target_kl=P['target_kl'], gamma=P['gamma'], gae_lambda=P['gae'], ent_coef=P['ent'],
                policy_kwargs=dict(log_std_init=P['log_std'], mirror=(perm.tolist(), sign.tolist(), aperm.tolist(), asign.tolist())),
                device='cpu', seed=C.SEEDS['T91_TRAIN'] + 91, verbose=0)
    model.set_parameters(str(C.STEP0['C90']) + '.zip', exact_match=True, device='cpu')
    return model, venv


def actor_diff(model, npz, rng_seed=7):
    import torch as th
    npol = AP.load_arc_policy(str(npz))
    x = np.random.default_rng(rng_seed).normal(0, 1, (64, model.policy.observation_space.shape[0])).astype(np.float32)
    with th.no_grad():
        mt = model.policy.get_distribution(th.as_tensor(x)).distribution.mean.numpy()
    mn = np.array([npol.mean(xi[:AP.N_ACTOR].astype(float)) for xi in x])
    return float(np.abs(mt - mn).max())


def check_init(model):
    import torch as th
    d = actor_diff(model, str(C.STEP0['C90']) + '.actor.npz')
    assert d < 1e-4, f'warm start does not reproduce c90_0k: {d}'
    with zipfile.ZipFile(str(C.STEP0['C90']) + '.zip') as z:
        ref = th.load(io.BytesIO(z.read('policy.pth')), map_location='cpu')
    cur = model.policy.state_dict()
    diff = max(float((cur[k] - ref[k]).abs().max()) for k in ref)
    assert diff == 0.0, f'policy state differs from c90_0k by {diff}'
    learner = {id(p) for p in model.policy.parameters()}
    opt = {id(p) for g in model.policy.optimizer.param_groups for p in g['params']}
    assert opt <= learner, 'the optimiser holds parameters outside the learner'
    return {'init_actor_max_abs_diff_vs_c90_0k_npz': d, 'policy_state_max_abs_diff_vs_c90_0k_zip': diff,
            'trainable_parameters': int(sum(p.numel() for p in model.policy.parameters() if p.requires_grad)),
            'log_std': model.policy.log_std.detach().numpy().round(4).tolist()}


def seeds():
    b = C.assert_blocks()
    assert S.GATE['block'] == 'T91_SELECT' and S.SELECT['block'] == 'T91_SELECT' and S.CONFIRM['block'] == 'T91_CONFIRM'
    assert S.GATE['offset'] + max(S.GATE['n90'], S.GATE['nreg']) <= S.SELECT['offset'], 'gate and selection seeds overlap'
    return {'train': b['T91_TRAIN'], 'gate': ('T91_SELECT', S.GATE['offset']), 'select': ('T91_SELECT', S.SELECT['offset']),
            'confirm': ('T91_CONFIRM', S.CONFIRM['offset']), 'reserved_untouched': C.RESERVED}


def margin(g0):
    b = g0['90']['both']
    p, n = max(min(b['success_rate'], 0.95), 0.05), max(b['n'], 1)
    return S.STOP['plateau_margin_se'] * math.sqrt(p * (1 - p) / n)


# ------------------------------------------------------------------------------------------------ train
def train(a, run, steps, every, n90, nreg):
    import multiprocessing as mp
    from stable_baselines3.common.callbacks import BaseCallback
    ref = AT.reference_walker_hash()
    (run / 'checkpoints').mkdir(parents=True)
    st0 = check_step0_files()
    code = integrity()
    model, venv = build(a.workers, S.REWARD)
    info = AT.assert_frozen(model, venv, ref)
    init = check_init(model)
    cfg = {'version': 'turn_90_v2 C91 PPO', 'warm_start': str(C.STEP0['C90'].relative_to(C.PKG)) + '.zip', 'step0_files': st0, 'init_check': init,
           'controller': S.CONTROLLER, 'controller_version': M.VERSION, 'reward': S.REWARD, 'reward_old': E.W_OLD, 'ppo': AT.PPO_CFG,
           'mix': {str(k): v for k, v in S.MIX.items()}, 'gate': {**S.GATE, 'every': every, 'n90': n90, 'nreg': nreg}, 'stop_rules': S.STOP,
           'steps': steps, 'workers': a.workers, 'seed_ranges': seeds(), 'frozen_check': info, 'integrity': code,
           'hardware_profile': C.assert_baseline_hardware(), 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    (run / 'config.json').write_text(json.dumps(cfg, indent=1, default=str))
    print(f"[{TAG}] warm start from c90_0k (policy state identical, actor diff {init['init_actor_max_abs_diff_vs_c90_0k_npz']:.1e}, "
          f"{init['trainable_parameters']} trainable); controller {json.dumps(S.CONTROLLER)}; reward {json.dumps(S.REWARD)}; integrity {code}", flush=True)
    pool = mp.get_context('spawn').Pool(S.GATE['workers'])

    def save_ckpt(stem):
        model.save(str(stem) + '.zip')
        AP.export_sb3(str(stem) + '.zip', str(stem) + '.actor.npz')

    stem0 = run / 'checkpoints' / f'{TAG}_0k'
    save_ckpt(stem0)
    assert actor_diff(model, str(stem0) + '.actor.npz') < 1e-4
    assert C.sha(str(stem0) + '.actor.npz') == C.sha(str(C.STEP0['C90']) + '.actor.npz') or \
        actor_diff(model, str(C.STEP0['C90']) + '.actor.npz') < 1e-4
    g0 = evaluate(str(stem0) + '.actor.npz', S.GATE['block'], S.GATE['offset'], n90, nreg, pool=pool)
    rows0 = g0.pop('rows')
    (run / 'gates.jsonl').open('a').write(json.dumps({'steps': 0, 'checkpoint': stem0.name, 'step0': True, **g0}, default=float) + '\n')
    (run / 'gate_rows_0k.json').write_text(json.dumps(rows0, default=float))
    Path(str(stem0) + '.json').write_text(json.dumps({'steps': 0, 'gate': g0, 'controller': S.CONTROLLER}, indent=1, default=float))
    mg = margin(g0)
    b0 = g0['90']['both']
    print(f"[{TAG}] step 0 gate: +-90 {b0['success']}/{b0['n']} (L {g0['90']['left']['success']} R {g0['90']['right']['success']}), stops {b0['stops']}, "
          f"45 {g0['45']['both']['success']}/{g0['45']['both']['n']}, 15 {g0['15']['both']['success']}/{g0['15']['both']['n']}; plateau margin {mg:.3f}", flush=True)

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next, self.t0, self.cur = every, time.time(), np.zeros(a.workers)
            self.ep = {'r': [], 'unsafe': [], 'succ': [], 'A': []}
            self.best, self.best_at, self.n_gates = b0['success_rate'], 0, 0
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
            stem = run / 'checkpoints' / f'{TAG}_{k}k'
            save_ckpt(stem)
            info2 = AT.assert_frozen(self.model, self.training_env, ref)
            integrity()
            g = evaluate(str(stem) + '.actor.npz', S.GATE['block'], S.GATE['offset'], n90, nreg, pool=pool)
            g.pop('rows')
            self.n_gates += 1
            b90 = g['90']['both']
            if b90['success_rate'] >= self.best + mg - 1e-12:
                self.best, self.best_at = b90['success_rate'], self.n_gates
            reg_ok = all(g[A]['both']['success_rate'] >= g0[A]['both']['success_rate'] - 1e-9 for A in ('45', '15'))
            good = (b90['success_rate'] >= S.STOP['success_rate'] and b90['stops'] == 0 and reg_ok) or FORCE_STOP == 'success'
            self.succ_streak = self.succ_streak + 1 if good else 0
            bad = b90['stop_rate'] >= g0['90']['both']['stop_rate'] + S.STOP['collapse_margin']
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
                   round(g['45']['both']['success_rate'], 3), round(g['15']['both']['success_rate'], 3), round(self.best, 3)]
            self.w.writerow(row)
            self.log.flush()
            mix = {}
            for c in self.training_env.env_method('angle_counts'):
                for kk, v in c.items():
                    mix[kk] = mix.get(kk, 0) + v
            rec = {'steps': int(self.num_timesteps), 'checkpoint': stem.name, **g, 'best_success_90': self.best, 'best_at_gate': self.best_at,
                   'plateau_margin': mg, 'succ_streak': self.succ_streak, 'collapse_streak': self.coll_streak, 'stop_reason': self.stop_reason,
                   'episode_mix': mix}
            with (run / 'gates.jsonl').open('a') as f:
                f.write(json.dumps(rec, default=float) + '\n')
            Path(str(stem) + '.json').write_text(json.dumps({'steps': int(self.num_timesteps), 'elapsed_s': el, 'walker_hash': info2['walker_hash'],
                                                             'gate': g, 'log': row, 'controller': S.CONTROLLER}, indent=1, default=float))
            L, R = g['90']['left'], g['90']['right']
            print(f"[{TAG}] {stem.name}: +-90 L {L['success']}/{L['n']} R {R['success']}/{R['n']} stops {b90['stops']}, 45 {g['45']['both']['success']}/"
                  f"{g['45']['both']['n']}, 15 {g['15']['both']['success']}/{g['15']['both']['n']} (best {self.best:.3f} at gate {self.best_at}), "
                  f"{row[2]} steps/s, return {row[4]}, mix {mix}" + (f'  -> STOP ({self.stop_reason})' if self.stop_reason else ''), flush=True)

    cb = CB()
    model.learn(total_timesteps=steps, callback=cb, reset_num_timesteps=True)
    if cb.stop_reason is None and model.num_timesteps >= cb.next - every + 1000:
        cb._ckpt()
    pool.close()
    integrity()
    final = AT.assert_frozen(model, venv, ref)
    (run / 'DONE.json').write_text(json.dumps({'steps': int(model.num_timesteps), 'stop_reason': cb.stop_reason or 'budget', 'best_gate_success_90': cb.best,
                                               'walker_hash': final['walker_hash'], 'integrity': 'match', 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    print(f"[{TAG}] DONE at {model.num_timesteps} steps ({cb.stop_reason or 'budget'}); integrity matches; walker unchanged", flush=True)
    venv.close()
    return cb


def check_run_dir(run):
    run = run.resolve()
    assert not run.exists(), f'{run} exists (a new directory is required; nothing is overwritten)'
    rel = run.relative_to(C.PKG) if str(run).startswith(str(C.PKG)) else None
    if rel is not None:
        bad = rel.parts[0] in AT.PROTECTED_DIRS or any(p in rel.parts for p in ('stop_and_stand_v1', 'turn_in_place_v1', 'turn_compare_v1',
                                                                                  'turn_90_v1', 'integrity', 'hardware_profiles'))
        assert not bad, f'{run} is inside a protected folder'
    return run


def preflight(a):
    import tempfile
    global FORCE_STOP
    out = {}
    n_roll = AT.PPO_CFG['n_steps'] * a.workers
    with tempfile.TemporaryDirectory(dir=str(C.RESULTS)) as td:
        run = Path(td) / 'preflight_run'
        t0 = time.time()
        train(a, run, steps=2 * n_roll, every=n_roll, n90=1, nreg=1)
        out['wall_s'] = time.time() - t0
        ck = sorted((run / 'checkpoints').glob('*.zip'), key=lambda p: int(p.stem.rsplit('_', 1)[-1].rstrip('k')))
        gates = [json.loads(l) for l in (run / 'gates.jsonl').read_text().splitlines()]
        cfg = json.loads((run / 'config.json').read_text())
        out.update({'steps': 2 * n_roll, 'checkpoints': [p.name for p in ck], 'gates_logged': len(gates), 'init_check': cfg['init_check'],
                    'step0_files': cfg['step0_files'], 'controller': cfg['controller'], 'reward': cfg['reward'], 'seed_ranges': cfg['seed_ranges'],
                    'integrity': cfg['integrity'], 'episode_mix_after_2_rollouts': gates[-1].get('episode_mix'),
                    'done': json.loads((run / 'DONE.json').read_text())})
        from stable_baselines3 import PPO
        m = PPO.load(str(ck[-1]), device='cpu')
        out['reload_torch_vs_numpy_max_abs'] = actor_diff(m, str(ck[-1]).replace('.zip', '.actor.npz'), 1)
        assert out['reload_torch_vs_numpy_max_abs'] < 1e-4
        m0 = PPO.load(str(ck[0]), device='cpu')
        out['step0_reload_vs_c90_0k_npz_max_abs'] = actor_diff(m0, str(C.STEP0['C90']) + '.actor.npz', 2)
        assert out['step0_reload_vs_c90_0k_npz_max_abs'] < 1e-4
        out['policy_moved_after_2_rollouts'] = actor_diff(m, str(C.STEP0['C90']) + '.actor.npz', 3)
        assert out['policy_moved_after_2_rollouts'] > 0
        FORCE_STOP = 'success'
        run2 = Path(td) / 'preflight_stop'
        cb2 = train(a, run2, steps=5 * n_roll, every=n_roll, n90=1, nreg=1)
        FORCE_STOP = None
        d2 = json.loads((run2 / 'DONE.json').read_text())
        out['stop_rule_path'] = {'stop_reason': cb2.stop_reason, 'steps': d2['steps'], 'budget': 5 * n_roll}
        assert cb2.stop_reason == 'success' and d2['steps'] < 5 * n_roll
    out['integrity_after'] = integrity()
    (C.RESULTS / 't91_train_preflight.json').write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', default=None)
    ap.add_argument('--steps', type=int, default=S.STEPS)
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
    train(a, check_run_dir(Path(a.run_dir)), a.steps, a.every, a.n90, a.nreg)


if __name__ == '__main__':
    main()
