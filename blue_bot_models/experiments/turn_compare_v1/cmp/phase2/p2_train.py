#!/usr/bin/env python3
"""turn_compare_v1 Phase 2 PPO: A2 / B2 / C2, each warm-started from its Phase 1 selection (SIMULATION ONLY). Launched by the user.

    PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/phase2/p2_train.py --cand A2 --run-dir experiments/turn_compare_v1/runs/A2
    PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/phase2/p2_train.py --cand B2 --preflight     # whole path, scratch dir
    PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/phase2/p2_train.py --freeze                  # hash the Phase 2 code

WHAT IS THE SAME AS PHASE 1 (per branch): the frozen walker, the learner (architecture, Pi-only inputs, mirror symmetry, K 0.3 / steering
K), the privileged critic inputs, the reward, PPO settings, curriculum (+-15 -> 45 -> 90, jitter, revisits), gate size (4 seeds x 6 cells
x left/right), the frozen criteria (arc criteria for B/C, turn_in_place_v1 T1-T6 for A), the mastery rule (both directions pass at two
consecutive 50K checkpoints -> mastered/, advance) and the 3M-step budget. All of it is imported from the Phase 1 trainers (arc_train.py,
turn_in_place_v1/tip/tip_train.py), read-only.
WHAT CHANGES: (1) the start: policy weights, log-std and optimiser state are loaded from the Phase 1 selected checkpoint
(p2_settings.SETTINGS[...]['init']; verified bit-identical actor at step 0); (2) the scripted controller: the Phase 2 controller with that
branch's single change (controllers_v2, p2_settings); (3) training episodes use seed offset 1 (Phase 1: 0), so they are new; (4) A2 gates
on CMP_SELECT like B/C (Pilot A gated on TIP_SELECT), so the three Phase 2 runs are gated on the same matched pairs.
HARD ASSERTIONS before learn() and at every checkpoint: A1 optimiser = learner only; A2 walker hash-identical and read-only in every worker;
A3 the 362 protected files match; A3b the 8 frozen Phase 1 training modules match integrity/training_code_frozen.json; A3c the Phase 2
code matches integrity/phase2_code_frozen.json (gate workers re-import it from disk); A3d the Phase 1 base checkpoint is unchanged;
A4 the run directory is new and outside every protected folder, candidates/ and the Phase 1 runs; A5 no training or gate seed touches
CMP_FINAL / TIP_FINAL (CMP_VALID is not used at all); A6 every gate episode was run by the Phase 2 controller.
OUTPUT <run>/checkpoints/<tag>_<N>k.{zip,actor.npz,json}, gates.jsonl, train_log.csv, mastered/, config.json, DONE.json.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CMP = HERE.parent
for _p in (str(CMP), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cmp_sim as CS  # noqa: E402
import arc_train as AT  # noqa: E402   (Phase 1 arc trainer: settings, policy class, checks; read-only)
import controllers_v2 as V2  # noqa: E402
import p2_settings as PS  # noqa: E402

EXP = CS.EXP
PKG = CS.PKG.resolve()
FROZEN_P1 = EXP / 'integrity' / 'training_code_frozen.json'
FROZEN_P2 = EXP / 'integrity' / 'phase2_code_frozen.json'
P2_CODE = ['cmp/phase2/turn_v2.py', 'cmp/phase2/controllers_v2.py', 'cmp/phase2/p2_settings.py', 'cmp/phase2/p2_train.py', 'cmp/cmp_candidates.py']
TAGS = {'A2': 'tip_A2', 'B2': 'arc_B2', 'C2': 'arc_C2'}
FORCE_MASTERY = False


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def freeze():
    rec = {'why': 'Phase 2 code imported by A2/B2/C2 training and by every gate worker (re-imported from disk): frozen before launch',
           'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'files': {f: sha(EXP / f) for f in P2_CODE},
           'settings': json.loads(json.dumps({k: {**v, 'init': str(Path(v['init']).relative_to(EXP))} for k, v in PS.SETTINGS.items()})),
           'base_checkpoints': {k: sha(v['init']) for k, v in PS.SETTINGS.items()}}
    FROZEN_P2.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def check_code():
    p1 = json.loads(FROZEN_P1.read_text())['files']
    bad1 = [f for f, h in p1.items() if sha(EXP / f) != h]
    assert not bad1, f'A3b frozen Phase 1 training modules changed: {bad1}'
    assert FROZEN_P2.exists(), 'run p2_train.py --freeze first'
    p2 = json.loads(FROZEN_P2.read_text())
    bad2 = [f for f, h in p2['files'].items() if sha(EXP / f) != h]
    assert not bad2, f'A3c Phase 2 code changed since the freeze: {bad2}'
    bad3 = [k for k, v in PS.SETTINGS.items() if sha(v['init']) != p2['base_checkpoints'][k]]
    assert not bad3, f'A3d Phase 1 base checkpoint changed: {bad3}'
    return {'phase1_modules': len(p1), 'phase2_files': len(p2['files']), 'base_checkpoints_ok': True}


class Branch:
    """the branch-specific pieces, all taken from the Phase 1 trainer of that branch."""
    def __init__(self, name):
        self.name, self.spec = name, PS.SETTINGS[name]
        self.kind = self.spec['kind']
        self.v2 = self.spec['v2']
        self.tag = TAGS[name]
        if self.kind == 'arc':
            import arc_policy as AP
            import arc_criteria as AC
            self.T, self.P, self.C = AT, AP, AC
            self.radius = CS.RADII[self.spec['branch']]
            self.train_seed_base = CS.SEEDS['ARC_TRAIN']
            self.mastered_dir = 'arc_{:.0f}deg'
            self.pass_key = '_pass_gate'
        else:
            import tip_train as TT
            import tip_policy as TP
            import tip_criteria as TC
            self.T, self.P, self.C = TT, TP, TC
            self.radius = None
            self.train_seed_base = TT.SIM.SEEDS['TIP_TRAIN']
            self.mastered_dir = 'turn_{:.0f}deg'
            self.pass_key = '_pass_T1_T6'

    def env_cls(self):
        Base, kind = self.T.make_env_cls(), self.kind
        if kind == 'arc':
            class ArcEnvP2(Base):
                def __init__(self, radius, worker=0, seed_offset=0, v2=None):
                    super().__init__(radius, worker, seed_offset)
                    self.v2 = v2

                def _new_controller(self):
                    ctl = V2.ArcTurnV2(self.R, self.v2.get('arc'), self.v2.get('sas'), turn_policy=self.hook)
                    AT.freeze_walker(ctl.walker)
                    h = AT.walker_hash(ctl.walker)
                    if self.wh is not None and h != self.wh:
                        raise RuntimeError('walker parameters / normalisation changed')
                    self.wh = h
                    return ctl
            return ArcEnvP2
        TT = self.T

        class TurnEnvP2(Base):
            def __init__(self, worker=0, seed_offset=0, v2=None):
                super().__init__(worker, seed_offset)
                self.v2 = v2

            def _new_controller(self):
                ctl = V2.make_pivot_v2(self.v2.get('pivot'), self.v2.get('sas'), turn_policy=self.hook)
                TT.SAST.freeze_walker(ctl.walker)
                h = TT.SAST.walker_hash(ctl.walker)
                if self.wh is not None and h != self.wh:
                    raise RuntimeError('walker parameters / normalisation changed')
                self.wh = h
                return ctl
        return TurnEnvP2

    def build(self, workers, seed_offset):
        import torch as th
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import SubprocVecEnv
        from bluebot_portable import Controller
        from sas_controller import WALKER_DIR
        th.set_num_threads(1)
        Env, v2 = self.env_cls(), self.v2
        if self.kind == 'arc':
            R = self.radius
            venv = SubprocVecEnv([(lambda i=i: Env(R, i, seed_offset, v2)) for i in range(workers)], start_method='spawn')
        else:
            venv = SubprocVecEnv([(lambda i=i: Env(i, seed_offset, v2)) for i in range(workers)], start_method='spawn')
        perm, sign, aperm, asign = self.P.mirror_maps(Controller(WALKER_DIR))
        P = self.T.PPO_CFG
        model = PPO(self.T.make_policy_cls(), venv, learning_rate=P['lr'], n_steps=P['n_steps'], batch_size=P['batch'], n_epochs=P['epochs'],
                    clip_range=P['clip'], target_kl=P['target_kl'], gamma=P['gamma'], gae_lambda=P['gae'], ent_coef=P['ent'],
                    policy_kwargs=dict(log_std_init=P['log_std'], mirror=(perm.tolist(), sign.tolist(), aperm.tolist(), asign.tolist())),
                    device='cpu', seed=self.train_seed_base + seed_offset, verbose=0)
        model.set_parameters(str(self.spec['init']), exact_match=True, device='cpu')    # weights + log-std + optimiser state
        return model, venv

    def check_init(self, model):
        """the warm-started actor reproduces the Phase 1 selected actor exactly (the registered .actor.npz)."""
        import torch as th
        npz = str(self.spec['init']).replace('.zip', '.actor.npz')
        load = self.P.load_arc_policy if self.kind == 'arc' else self.P.load_turn_policy
        npol = load(npz)
        n_in = model.policy.observation_space.shape[0]
        x = np.random.default_rng(7).normal(0, 1, (64, n_in)).astype(np.float32)
        with th.no_grad():
            mt = model.policy.get_distribution(th.as_tensor(x)).distribution.mean.numpy()
        mn = np.array([npol.mean(xi[:self.P.N_ACTOR].astype(float)) for xi in x])
        d = float(np.abs(mt - mn).max())
        assert d < 1e-4, f'warm start does not reproduce {npz}: max |diff| {d}'
        return {'init_actor_max_abs_diff': d, 'log_std': model.policy.log_std.detach().numpy().round(4).tolist()}

    def seeds(self, seed_offset):
        s = AT.assert_seeds()                                   # CMP_SELECT / ARC_TRAIN vs CMP_FINAL (and older blocks)
        if self.kind == 'pivot':
            s['tip'] = self.T.assert_seeds()                    # TIP_TRAIN vs TIP_FINAL
        final = (CS.SEEDS['CMP_FINAL'], CS.SEEDS['CMP_FINAL'] + 6 * 1000 + 100_000)
        lo = self.train_seed_base + 1_000_000 * seed_offset
        hi = lo + 50_000 * 8 + 1_000_000
        assert hi <= final[0] or final[1] <= lo, 'A5 training seeds overlap CMP_FINAL'
        s['phase2_train_range'] = (lo, hi)
        s['gate_block'] = PS.GATE_BLOCK
        return s

    def gate(self, npz, A, n, workers):
        import cmp_scenarios as SC
        assert getattr(SC.make_controller, 'phase2', False) and SC.run_many is V2.run_many_v2, 'Phase 2 dispatch not installed'
        cand = {'name': 'gate', 'kind': self.kind, 'policy': str(npz), 'v2': self.v2}
        if self.radius:
            cand['radius'] = self.radius
        rows = SC.run_many(SC.matched_tasks(cand, PS.GATE_BLOCK, n, A, post_hold_s=5.0, sweep=False), workers)
        ok = [r for r in rows if 'error' not in r]
        assert ok and all(r.get('controller') == V2.VERSION for r in ok), 'A6 a gate episode was not run by the Phase 2 controller'
        res = self.C.evaluate(rows, A, self.radius) if self.kind == 'arc' else self.C.evaluate(rows, A)
        k = self.pass_key
        brief = {d: {kk: round(v['value'], 3) for kk, v in res[d].items() if not kk.startswith('_')} for d in ('left', 'right')}
        fails = {d: [kk for kk, v in res[d].items() if not kk.startswith('_') and not v['pass']] for d in ('left', 'right')}
        if FORCE_MASTERY:
            res = {**res, 'mastered': True, 'left': {**res['left'], k: True}, 'right': {**res['right'], k: True}}
        return {'angle': A, 'mastered': res['mastered'], 'left_pass': res['left'][k], 'right_pass': res['right'][k], 'fails': fails,
                'values': brief, 'excluded_not_standable': res['excluded_not_standable'], 'errors': res['errors'],
                'n_left': res['left']['_n'], 'n_right': res['right']['_n'], 'controller': V2.VERSION}


def integrity():
    integ = AT.INT.verify(write=False, quiet=True)
    assert integ['ok'], f"A3 protected files changed: {integ['mismatch']}"
    return check_code()


def train(a, run, steps, every, gate_n):
    from stable_baselines3.common.callbacks import BaseCallback
    B = Branch(a.cand)
    T = B.T
    ref = AT.reference_walker_hash()
    (run / 'checkpoints').mkdir(parents=True)
    (run / 'mastered').mkdir()
    model, venv = B.build(a.workers, a.seed_offset)
    info = T.assert_frozen(model, venv, ref)
    init = B.check_init(model)
    seeds = B.seeds(a.seed_offset)
    code = integrity()
    stages = T.STAGES
    cfg = {'version': 'turn_compare_v1 Phase 2 PPO', 'cand': a.cand, 'kind': B.kind, 'radius_m': B.radius, 'branch': B.spec.get('branch'),
           'init_from': str(Path(B.spec['init']).relative_to(EXP)), 'init_sha256': sha(B.spec['init']), 'init_check': init,
           'controller': V2.VERSION, 'phase2_settings': B.v2, 'ppo': T.PPO_CFG, 'plan': T.PLAN, 'reward': T.REWARD, 'stages_deg': stages,
           'gate': {**T.GATE, 'n_per_cell': gate_n, 'block': PS.GATE_BLOCK}, 'steps': steps, 'workers': a.workers, 'every': every,
           'seed_offset': a.seed_offset, 'seed_ranges': seeds, 'frozen_check': info, 'code_check': code,
           'criteria_sha': (B.C.check_frozen()['sha256']), 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    (run / 'config.json').write_text(json.dumps(cfg, indent=1, default=str))
    tag = B.tag
    print(f"[{tag}] warm start from {cfg['init_from']} (actor identical, max |diff| {init['init_actor_max_abs_diff']:.1e}); Phase 2 controller "
          f"{json.dumps(B.v2)}; A1-A5 passed: optimiser holds only the {info['learner_parameters']} learner parameters; walker frozen in "
          f"{info['workers_checked']} workers; protected files, frozen Phase 1 modules and Phase 2 code match; FINAL seeds untouched", flush=True)
    init_npz = str(B.spec['init']).replace('.zip', '.actor.npz')
    bg = B.gate(init_npz, stages[0], gate_n, T.GATE['workers'])
    (run / 'gates.jsonl').open('a').write(json.dumps({'steps': 0, 'stage': 0, 'baseline': True, 'checkpoint': 'init:' + Path(init_npz).name, **bg},
                                                     default=float) + '\n')
    print(f"[{tag}] start (Phase 1 policy + Phase 2 controller) on the {stages[0]:.0f} deg gate: left {'PASS' if bg['left_pass'] else 'fail'}, "
          f"right {'PASS' if bg['right_pass'] else 'fail'}; fails {bg['fails']}", flush=True)

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next, self.t0, self.cur = every, time.time(), np.zeros(a.workers)
            self.ep_r, self.ep_unsafe, self.ep_err, self.ep_x = [], [], [], []
            self.stage, self.streak, self.mastered = 0, 0, {}
            self.log = open(run / 'train_log.csv', 'w', newline='')
            self.w = csv.writer(self.log)
            self.w.writerow(['steps', 'elapsed_s', 'steps_per_s', 'stage_deg', 'episodes', 'mean_return', 'unsafe_rate', 'hold_err_deg',
                             'hold_end_err_mm' if B.kind == 'arc' else 'hold_max_dist_mm', 'approx_kl', 'explained_var', 'gate_left',
                             'gate_right', 'streak'])

        def _on_step(self):
            self.cur += self.locals['rewards']
            for i, (d, inf) in enumerate(zip(self.locals['dones'], self.locals['infos'])):
                if d:
                    self.ep_r.append(float(self.cur[i]))
                    self.ep_unsafe.append(float('unsafe' in inf))
                    if 'err_deg' in inf:
                        self.ep_err.append(abs(float(inf['err_deg'])))
                        self.ep_x.append(float(inf.get('end_mm', inf.get('max_d_mm', np.nan))))
                    self.cur[i] = 0.0
            if self.num_timesteps >= self.next:
                self._ckpt()
                self.next += every
            return True

        def _ckpt(self):
            k = self.num_timesteps // 1000
            stem = run / 'checkpoints' / f'{tag}_{k}k'
            self.model.save(str(stem) + '.zip')
            B.P.export_sb3(str(stem) + '.zip', str(stem) + '.actor.npz')
            info2 = T.assert_frozen(self.model, self.training_env, ref)
            integrity()
            A = stages[self.stage]
            g = B.gate(str(stem) + '.actor.npz', A, gate_n, T.GATE['workers'])
            self.streak = self.streak + 1 if g['mastered'] else 0
            el = time.time() - self.t0
            lg = self.model.logger.name_to_value
            num = lambda v: float(v) if isinstance(v, (int, float, np.floating, np.integer)) else ''
            mean = lambda x: round(float(np.mean(x[-200:])), 3) if x else ''
            row = [int(self.num_timesteps), round(el), round(self.num_timesteps / el, 1), A, len(self.ep_r), mean(self.ep_r), mean(self.ep_unsafe),
                   mean(self.ep_err), mean(self.ep_x), num(lg.get('train/approx_kl')), num(lg.get('train/explained_variance')),
                   int(g['left_pass']), int(g['right_pass']), self.streak]
            self.w.writerow(row)
            self.log.flush()
            with (run / 'gates.jsonl').open('a') as f:
                f.write(json.dumps({'steps': int(self.num_timesteps), 'stage': self.stage, 'checkpoint': stem.name, 'streak': self.streak, **g},
                                   default=float) + '\n')
            Path(str(stem) + '.json').write_text(json.dumps({'steps': int(self.num_timesteps), 'elapsed_s': float(el), 'stage_deg': float(A),
                                                             'walker_hash': info2['walker_hash'], 'protected_match': True, 'gate': g, 'log': row,
                                                             'controller': V2.VERSION, 'phase2_settings': B.v2}, indent=1, default=float))
            vl, vr = g['values']['left'], g['values']['right']
            hk = 'H1_p95_abs_err' if B.kind == 'arc' else 'T1_p95_abs_err'
            print(f"[{tag}] {stem.name}: stage {A:.0f} deg, gate L {'PASS' if g['left_pass'] else 'fail'} / R {'PASS' if g['right_pass'] else 'fail'}"
                  f" (streak {self.streak}/{T.GATE['consecutive']}), heading p95 L/R {vl[hk]}/{vr[hk]} deg, unsafe {vl['T5_unsafe_rate']}/"
                  f"{vr['T5_unsafe_rate']}, hold rate {vl['T6_hold_rate']}/{vr['T6_hold_rate']}, foot slide p95 {vl['T6_foot_slide_p95_mm']}/"
                  f"{vr['T6_foot_slide_p95_mm']} mm, {row[2]} steps/s", flush=True)
            if self.streak >= T.GATE['consecutive']:
                dst = run / 'mastered' / B.mastered_dir.format(A)
                dst.mkdir()
                for ext in ('.zip', '.actor.npz', '.json'):
                    shutil.copy2(str(stem) + ext, dst / (stem.name + ext))
                self.mastered[f'{A:.0f}'] = stem.name
                print(f"[{tag}] MASTERED +-{A:.0f} deg (both directions, {T.GATE['consecutive']} consecutive gates) -> {dst}", flush=True)
                if self.stage + 1 < len(stages):
                    self.stage += 1
                    self.streak = 0
                    self.training_env.env_method('set_stage', self.stage)
                    print(f"[{tag}] advancing to +-{stages[self.stage]:.0f} deg", flush=True)

    cb = CB()
    model.learn(total_timesteps=steps, callback=cb, reset_num_timesteps=True)
    if model.num_timesteps >= cb.next - every + 1000:
        cb._ckpt()
    integrity()
    final = T.assert_frozen(model, venv, ref)
    (run / 'DONE.json').write_text(json.dumps({'steps': int(model.num_timesteps), 'cand': a.cand, 'radius_m': B.radius, 'init_from': cfg['init_from'],
                                               'protected_match': True, 'walker_hash': final['walker_hash'], 'mastered': cb.mastered,
                                               'final_stage_deg': stages[cb.stage], 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    print(f"[{tag}] DONE; mastered {cb.mastered or 'none'}; protected files still match; walker unchanged", flush=True)
    venv.close()
    return cb


def check_run_dir(run):
    run = run.resolve()
    assert not run.exists(), f'A4 {run} exists (new directory required; nothing is overwritten)'
    rel = run.relative_to(PKG) if str(run).startswith(str(PKG)) else None
    if rel is not None:
        bad = rel.parts[0] in AT.PROTECTED_DIRS or 'stop_and_stand_v1' in rel.parts or 'turn_in_place_v1' in rel.parts or 'candidates' in rel.parts \
            or any(p in rel.parts for p in ('A1', 'B1', 'C1'))
        assert not bad, f'A4 {run} is inside a protected folder, candidates/ or a Phase 1 run'
    return run


def preflight(a):
    import tempfile
    global FORCE_MASTERY
    out = {'cand': a.cand}
    with tempfile.TemporaryDirectory(dir=str(EXP / 'results')) as td:
        B = Branch(a.cand)
        run = Path(td) / 'preflight_run'
        t0 = time.time()
        n_steps = B.T.PPO_CFG['n_steps']
        steps = 2 * n_steps * a.workers
        train(a, run, steps=steps, every=n_steps * a.workers, gate_n=1)
        el = time.time() - t0
        ck = sorted((run / 'checkpoints').glob('*.zip'), key=lambda p: int(p.stem.rsplit('_', 1)[-1].rstrip('k')))   # by step, not by name
        gates = [json.loads(l) for l in (run / 'gates.jsonl').read_text().splitlines()]
        cfg = json.loads((run / 'config.json').read_text())
        out.update({'steps': steps, 'wall_s': el, 'steps_per_s_incl_updates_and_gates': steps / el, 'checkpoints': [p.name for p in ck],
                    'gates_logged': len(gates), 'start_gate': {k: gates[0][k] for k in ('left_pass', 'right_pass', 'fails', 'controller')},
                    'init_check': cfg['init_check'], 'phase2_settings': cfg['phase2_settings'], 'seed_ranges': cfg['seed_ranges'],
                    'done': json.loads((run / 'DONE.json').read_text()),
                    'files': sorted(str(p.relative_to(run)) for p in run.rglob('*') if p.is_file())})
        from stable_baselines3 import PPO
        import torch as th
        m = PPO.load(str(ck[-1]), device='cpu')
        load = B.P.load_arc_policy if B.kind == 'arc' else B.P.load_turn_policy
        npol = load(str(ck[-1]).replace('.zip', '.actor.npz'))
        x = np.random.default_rng(1).normal(0, 1, (64, m.policy.observation_space.shape[0])).astype(np.float32)
        with th.no_grad():
            mt = m.policy.get_distribution(th.as_tensor(x)).distribution.mean.numpy()
        mn = np.array([npol.mean(xi[:B.P.N_ACTOR].astype(float)) for xi in x])
        out['torch_vs_numpy_max_abs'] = float(np.abs(mt - mn).max())
        assert out['torch_vs_numpy_max_abs'] < 1e-4, out['torch_vs_numpy_max_abs']
        z0 = load(str(B.spec['init']).replace('.zip', '.actor.npz'))
        out['policy_moved_from_init'] = float(np.abs(np.array([npol.mean(xi[:B.P.N_ACTOR].astype(float)) for xi in x]) -
                                                     np.array([z0.mean(xi[:B.P.N_ACTOR].astype(float)) for xi in x])).max())
        FORCE_MASTERY = True
        run2 = Path(td) / 'preflight_mastery'
        cb2 = train(a, run2, steps=3 * n_steps * a.workers, every=n_steps * a.workers, gate_n=1)
        FORCE_MASTERY = False
        out['mastery_path'] = {'mastered': cb2.mastered, 'stage_after': B.T.STAGES[cb2.stage],
                               'mastered_files': sorted(str(p.relative_to(run2)) for p in (run2 / 'mastered').rglob('*') if p.is_file())}
        assert '15' in cb2.mastered and cb2.stage >= 1, out['mastery_path']
    out['protected_and_code_after'] = integrity()
    (CS.EXP / 'results' / 'phase2').mkdir(parents=True, exist_ok=True)
    (CS.EXP / 'results' / 'phase2' / f'p2_preflight_{a.cand}.json').write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cand', choices=sorted(PS.SETTINGS))
    ap.add_argument('--run-dir', default=None)
    ap.add_argument('--steps', type=int, default=3_000_000)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--every', type=int, default=50_000)
    ap.add_argument('--gate-n', type=int, default=AT.GATE['n_per_cell'])
    ap.add_argument('--seed-offset', type=int, default=PS.SEED_OFFSET)
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--freeze', action='store_true')
    a = ap.parse_args()
    if a.freeze:
        return freeze()
    assert a.cand, '--cand is required'
    assert a.seed_offset >= 1, 'Phase 2 training episodes must not reuse the Phase 1 offset 0'
    integrity()
    if a.preflight:
        return preflight(a)
    assert a.run_dir, '--run-dir is required'
    train(a, check_run_dir(Path(a.run_dir)), a.steps, a.every, a.gate_n)


if __name__ == '__main__':
    main()
