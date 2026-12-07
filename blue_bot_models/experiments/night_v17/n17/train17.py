#!/usr/bin/env python3
"""Night V17 training (SIMULATION ONLY), one run = one experiment arm.

    .venv/bin/python experiments/night_v17/n17/train17.py --run <RUN_ID> --exp turn|stop|lift --arm <ARM> [--until N] [--n-envs N] [--every N]

turn  (arm T_signed): the V13 v13_cl_str_4000k actor + critic + log-std copied into a policy with 9 command inputs at 116..124 (zero first-layer
      weights; fork parity on a plain walk = the parent exactly). Angle curriculum 30 -> 90 deg over turn.curriculum.full_at_steps.
stop  (arms S_hybrid, S_hybrid_res): v15_v13_straight final checkpoint_4000k loaded as is (same 152 inputs) into the hybrid environment.
lift  (arms L_orig, L_relax, L_wide, L_both): V14 Lane B checkpoint_13000k loaded as is (147 inputs) into the V17 lift environment.
All: VecNormalize norm_obs False (the parents' fixed in-env scaling), fresh reward normaliser, critic warm-up (actor frozen), checkpoints and a
DEV monitor every --every steps, best.json (DEV rule per experiment) and DONE.json (final), resume from the latest complete checkpoint."""
import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common17 as C17  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402


def ppo_kwargs(cfg, n_envs):
    P = cfg['train']['ppo']
    return {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': max(1, P['rollout'] // n_envs),
            'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}


def parent_zip(cfg, exp):
    return str(C17.PKG / cfg['parents'][{'turn': 'T', 'stop': 'S', 'lift': 'L'}[exp]]) + '.zip'


def env_fns(cfg, exp, arm, n_envs, seed):
    if exp == 'turn':
        from env_t17 import make_env
        d = C17.cfg_d_turn(cfg)
        return [make_env(d, i, seed, 'learner') for i in range(n_envs)]
    if exp == 'stop':
        from env_s17 import make_env
        d = C17.cfg_d_stop(cfg, arm)
        return [make_env(d, i, seed, 'learner') for i in range(n_envs)]
    from env_l17 import make_env
    d = C17.cfg_d_lift(cfg, arm, training=True, scorer=True)
    return [make_env(d, i, seed) for i in range(n_envs)]


def build(cfg, exp, arm, run_dir, n_envs, seed, resume_stem=None):
    import pickle
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    venv = VecNormalize(SubprocVecEnv(env_fns(cfg, exp, arm, n_envs, seed)), norm_obs=False, norm_reward=True, gamma=cfg['train']['ppo']['gamma'])
    kw = ppo_kwargs(cfg, n_envs)
    if resume_stem:
        model = PPO.load(str(resume_stem) + '.zip', env=venv, device='cpu', custom_objects=kw)
        with open(str(resume_stem) + '_vecnormalize.pkl', 'rb') as f:
            venv.ret_rms = pickle.load(f).ret_rms
        src = str(resume_stem) + '.zip'
    elif exp == 'turn':
        import policy17 as P17
        parent = PPO.load(parent_zip(cfg, exp), device='cpu')
        model = P17.child_from_parent(parent, venv, P17.TURN_SIGNS, **kw)
        src = parent_zip(cfg, exp) + ' (expanded: 9 command inputs at 116..124, zero weights)'
    else:
        model = PPO.load(parent_zip(cfg, exp), env=venv, device='cpu', custom_objects=kw)
        model.num_timesteps = 0                                # V17 step counter starts at 0 (the parent's own count is in run_info)
        src = parent_zip(cfg, exp)
    venv.clip_reward = 10.0
    model.set_random_seed(seed)
    C17.push_state(venv)
    return model, venv, kw, src


# ------------------------------------------------------------------ DEV monitors
def _slim(R):
    return [{k: v for k, v in r.items() if k not in ('pitch_trace', 'capture', 'tds', 'trace', 'track', 'swings16', 'trace16', 'pen')} for r in R]


class Monitor:
    def __init__(self, cfg, cfg_path, exp, arm, run_dir, workers, n_seeds):
        self.cfg, self.cfg_path, self.exp, self.arm, self.dir = cfg, str(cfg_path), exp, arm, Path(run_dir)
        self.workers, self.n_seeds = workers, n_seeds
        self.pool, self.base = None, None

    def _pool(self):
        if self.pool is None:
            import eval17 as E17
            self.pool = E17.pool(self.workers)
        return self.pool

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def baseline(self):
        bf = self.dir / 'monitor_baseline_rows.json'
        if self.base is None and bf.exists():
            self.base = json.loads(bf.read_text())
        if self.base is None:
            self.base = self._rows({'BASE': self._base_pol()})
            bf.write_text(json.dumps(self.base, default=float) + '\n')
        return self.base

    def _base_pol(self):
        if self.exp == 'turn':
            return {'zip': parent_zip(self.cfg, 'turn'), 'mode': 'parent', 'kind': 'baseline'}
        if self.exp == 'stop':
            return {'zip': parent_zip(self.cfg, 'stop'), 'mode': 'learner', 'kind': 'v15', 'parent_stem': C17.V13_STR}
        return {'zip': parent_zip(self.cfg, 'lift')}

    def _rows(self, pols):
        import eval17 as E17
        P = self._pool()
        if self.exp == 'turn':
            T = E17.turn_tasks(pols, self.cfg, 'DEV', self.n_seeds, n_walk=1, cfg_path=self.cfg_path)
            return _slim(P.map(E17.run_turn, T, chunksize=1))
        if self.exp == 'stop':
            import eval15 as E15
            c15 = C17.cfg15()
            M = c15['eval']['monitor']
            c15d = dict(c15)
            c15d['eval'] = dict(c15['eval'], seeds={'DEV': self.cfg['eval']['seeds']['DEV']})
            T = []
            for n, p in pols.items():
                for t in E15.tasks({n: {'zip': p['zip'], 'parent_stem': C17.V13_STR, 'mode': p['mode'], 'run': 'S17', 'kind': p['kind']}}, c15d, 'DEV', self.n_seeds,
                                   max(2, self.n_seeds // 3), M['t_stop_s'], 8.0, cfg_path=str(C17.S15_ROOT / 'config_used.json')):
                    if p['mode'] == 'hybrid':
                        t.update({'arm': self.arm, 'cfg17': self.cfg_path})
                    T.append(t)
            return _slim(P.map(E17.run_stop, T, chunksize=1))
        return _slim(P.map(lift_run, lift_tasks(self.cfg, self.cfg_path, self.arm, pols, 'LIFT_DEV', self.n_seeds), chunksize=1))

    def evaluate(self, stem):
        base = self.baseline()
        if self.exp == 'turn':
            cand = {'zip': f'{stem}.zip', 'mode': 'learner', 'kind': 'cand'}
        elif self.exp == 'stop':
            cand = {'zip': f'{stem}.zip', 'mode': 'hybrid', 'kind': 'cand'}
        else:
            cand = {'zip': f'{stem}.zip'}
        rows = list(base) + self._rows({'CAND': cand})
        return score(self.cfg, self.exp, rows)


def lift_tasks(cfg, cfg_path, arm, pols, block, n_seeds):
    import eval16 as E16
    c16 = C17.cfg16()
    s = [cfg['eval']['seeds'][block] + i for i in range(n_seeds)]
    tag = f'L17:{arm}:{cfg_path}'
    H = cfg['lift']['target_m']
    pp = {n: {'zip': p['zip'], 'who': 'B_4cm', 'target_m': H} for n, p in pols.items()}
    T = E16.tasks(pp, E16.GRIPS, s, c16, set_name='nominal', cfg_path=tag, cal='L17')
    T += E16.tasks(pp, ('normal',), s, c16, placements=[('v7_cad', C17.C16.eval_kg(c16))], pushes=E16.robust_conditions(c16, C17.cal16(), 'monitor'),
                   set_name='robust', cfg_path=tag, cal='L17')
    return T


def lift_run(task):
    """eval16.run with the V17 lift environment of the arm (evaluation scorer: nothing paid) in place of V16Env. task['orig_actuation'] = True
    replays with extra_rad 0 (the original +-1 action authority)."""
    import eval16 as E16
    arm, cfg_path = task['cfg'].split(':', 2)[1:]
    key = ('env', task['who'], task['cfg'], task['cal'])
    if key not in E16._W:
        import torch as th
        th.set_num_threads(1)
        from env_l17 import LiftEnv
        cfg = C17.load_config(cfg_path)
        env = LiftEnv(C17.cfg_d_lift(cfg, arm, training=False, scorer=False))
        C17.push_state(env)
        E16._W[key] = (env, C17.cfg16())
    env = E16._W[key][0]
    env.extra_rad = 0.0 if task.get('orig_actuation') else float(env.l17.get('extra_rad', 0.0))
    return E16.run(task)


def score(cfg, exp, rows):
    if exp == 'turn':
        import eval17 as E17
        c, b = E17.summarize_turn(rows, 'CAND'), E17.summarize_turn(rows, 'BASE')
        cb = c['both']
        sL, sR = c['left']['success']['rate'], c['right']['success']['rate']
        prog = float(np.nanmean([abs(r['max_abs_from_cmd_deg']) / 90.0 for r in rows if r['name'] == 'CAND' and r.get('turn_spec')]))
        sc = 0.45 * cb['success']['rate'] + 0.25 * min(sL, sR) + 0.15 * (1 - cb['protective']['rate']) + 0.15 * min(1.0, prog)
        why = []
        if c.get('walk') and b.get('walk') and c['walk']['completed'] < b['walk']['completed'] - 0.25 - 1e-9:
            why.append(f"plain-walk completion {c['walk']['completed']:.2f} < baseline {b['walk']['completed']:.2f} - 0.25")
        return {'score': sc, 'eligible': not why, 'why': why, 'cand': c, 'base': b, 'turned_frac': prog}
    if exp == 'stop':
        import eval15 as E15
        c, b = E15.summarize(rows, 'CAND'), E15.summarize(rows, 'BASE')
        walk = c['nostop']['moving_completion']['rate'] * min(1.0, c['nostop']['travel_m'] / max(b['nostop']['travel_m'], 1e-6))
        unsafe = (c['protective']['k'] + (c['n_nostop'] - c['nostop']['completed']['k'])) / max(c['n_stop'] + c['n_nostop'], 1)
        sc = 0.6 * c['success']['rate'] + 0.25 * walk + 0.15 * (1.0 - unsafe)
        why = []
        if c['nostop']['moving_completion']['rate'] < b['nostop']['moving_completion']['rate'] - 0.1 - 1e-9:
            why.append('no-stop moving completion below V15 - 0.10')
        if c['nostop']['travel_m'] < 0.8 * b['nostop']['travel_m'] - 1e-9:
            why.append('no-stop travel below 0.8 x V15')
        S = [r for r in rows if r['name'] == 'CAND' and r['stop_spec'] is not None]
        hold = {k: float(np.nanmedian([1000 * (r['hold'] or {}).get(k, np.nan) for r in S])) for k in ('slide_m', 'speed_avg_max')}
        return {'score': sc, 'eligible': not why, 'why': why, 'cand': c, 'base': b, 'hold_med_mm': hold}
    import eval16 as E16
    c, b = E16.summarize(rows, 'CAND', 'nominal'), E16.summarize(rows, 'BASE', 'nominal')
    cr, br = E16.summarize(rows, 'CAND', 'robust'), E16.summarize(rows, 'BASE', 'robust')
    lo = c['lift']['lift_lower']
    lo = lo if np.isfinite(lo) else 0.0
    bal = 1.0 - (0.4 * c['balance_fail']['rate'] + 0.6 * cr['balance_fail']['rate'])
    sc = 0.6 * min(1.0, lo / cfg['lift']['target_m']) + 0.25 * bal + 0.15 * c['moving_completion']['rate']
    why = []
    if c['balance_fail']['rate'] > b['balance_fail']['rate'] + 0.15 + 1e-9:
        why.append('nominal balance failures > parent + 0.15')
    if c['moving_completion']['rate'] < b['moving_completion']['rate'] - 0.2 - 1e-9:
        why.append('nominal moving completion < parent - 0.20')
    keep = ('n', 'travel_m', 'abs_xt_mean_m', 'head_absmean_deg', 'slip_rate', 'lift')
    pk = lambda s: {**{k: s.get(k) for k in keep}, **{k: s[k] for k in ('fall', 'balance_fail', 'moving_completion', 'stops_by_reason')}}  # noqa: E731
    return {'score': sc, 'eligible': not why, 'why': why, 'lift_lower_cm': 100 * lo, 'lift_cm_LR': [100 * c['lift']['lift_mean_L'], 100 * c['lift']['lift_mean_R']],
            'cand': pk(c), 'cand_robust': pk(cr), 'base': pk(b), 'base_robust': pk(br)}


def line(exp, rec):
    if exp == 'turn':
        c = rec['cand']
        return (f"turn success L {c['left']['success']['k']}/{c['left']['n']} R {c['right']['success']['k']}/{c['right']['n']} strict hold {c['both']['strict_hold']['k']} | "
                f"protective {c['both']['protective']['k']} {c['both']['protective_by_reason']} | turned {100 * rec['turned_frac']:.0f}% of 90 | final err med "
                f"{c['both']['final_err_deg']['median']:+.1f} | failed {c['both']['failed_checks']}")
    if exp == 'stop':
        c, b = rec['cand'], rec['base']
        return (f"stop success {c['success']['k']}/{c['n_stop']} (V15 {b['success']['k']}/{b['n_stop']}) | protective {c['protective']['k']} | hold slide med "
                f"{rec['hold_med_mm']['slide_m']:.1f} mm speed {rec['hold_med_mm']['speed_avg_max']:.1f} mm/s | failed {c['failed_checks']}")
    return (f"lift L/R {rec['lift_cm_LR'][0]:.2f}/{rec['lift_cm_LR'][1]:.2f} cm (parent {100 * rec['base']['lift']['lift_mean_L']:.2f}/"
            f"{100 * rec['base']['lift']['lift_mean_R']:.2f}) | balance fail nominal {rec['cand']['balance_fail']['k']} robust {rec['cand_robust']['balance_fail']['k']}")


class Schedule(BaseCallback):
    def __init__(self, cfg, cfg_path, exp, arm, run_dir, until, budget, every, workers, n_seeds, state=None):
        super().__init__()
        self.cfg, self.exp, self.arm, self.dir = cfg, exp, arm, Path(run_dir)
        self.until, self.budget, self.every = int(until), int(budget), int(every)
        self.mon = Monitor(cfg, cfg_path, exp, arm, run_dir, workers, n_seeds)
        self.health, self.stop, self.stop_kind = None, None, None
        self.state = state or {'checkpoints': [], 'best': None, 'milestones': {}, 'resumes': []}
        self.ep_f = None

    def _curriculum(self):
        if self.exp != 'turn':
            return
        C = self.cfg['turn']['curriculum']
        deg = C['start_deg'] + (90.0 - C['start_deg']) * min(1.0, int(self.num_timesteps) / C['full_at_steps'])
        self.training_env.env_method('set_curriculum', float(deg))
        self.state['curriculum_deg'] = deg

    def _on_training_start(self):
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        new = not (self.dir / 'episodes_train.csv').exists()
        self.ep_f = open(self.dir / 'episodes_train.csv', 'a', newline='')
        self.ep_w = csv.writer(self.ep_f)
        if new:
            self.ep_w.writerow(['steps', 'kind', 'success', 'stop', 'a', 'b', 'c'])
        self.next_ck = (int(self.num_timesteps) // self.every + 1) * self.every
        self._curriculum()
        self._next_curr = int(self.num_timesteps) + 50000
        if not self.state['checkpoints']:
            self._record(self.mon.evaluate(self._save()) | {'checkpoint': 'checkpoint_0k', 'steps': int(self.num_timesteps)})
            self._write()

    def _save(self):
        n = int(self.num_timesteps)
        stem = self.dir / 'checkpoints' / f'checkpoint_{n // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_v17.json').write_text(json.dumps({'exp': self.exp, 'arm': self.arm, 'steps': n, 'obs_dim': int(self.model.observation_space.shape[0]),
                                                             'curriculum_deg': self.state.get('curriculum_deg')}, indent=1) + '\n')
        self._last_stem = stem
        return stem

    def _record(self, rec):
        rec['verdict'] = 'ELIGIBLE' if rec['eligible'] else 'NOT_ELIGIBLE'
        self.state['checkpoints'].append(rec)
        print(f"[V17 {self.exp}/{self.arm} {rec['checkpoint']} {time.strftime('%H:%M:%S')}] {rec['verdict']} score {rec['score']:.3f} | {line(self.exp, rec)}"
              + (f" | {'; '.join(rec['why'])}" if rec['why'] else ''), flush=True)
        if rec['eligible'] and rec['steps'] > 0:
            b = self.state['best']
            if b is None or rec['score'] > b['score']:
                self.state['best'] = {'checkpoint': rec['checkpoint'], 'score': rec['score'], 'steps': rec['steps']}
                (self.dir / 'best.json').write_text(json.dumps(self.state['best'], indent=1) + '\n')
        if self.exp == 'lift':
            lo = rec['lift_cm_LR']
            for mk in self.cfg['lift']['milestones_m']:
                k = f'{int(round(100 * mk))}cm'
                if k not in self.state['milestones'] and min(lo) >= 100 * mk - 1e-9:
                    src = self.dir / 'checkpoints' / rec['checkpoint']
                    dst = self.dir / 'milestones' / f'{k}_{rec["checkpoint"]}'
                    dst.parent.mkdir(exist_ok=True)
                    for suf in ('.zip', '_vecnormalize.pkl', '_v17.json'):
                        if Path(str(src) + suf).exists():
                            shutil.copy2(str(src) + suf, str(dst) + suf)
                    self.state['milestones'][k] = {'checkpoint': rec['checkpoint'], 'steps': rec['steps'], 'lift_cm_LR': lo, 'eligible': rec['eligible']}
                    print(f'[V17 lift/{self.arm}] MILESTONE {k} both feet at {rec["checkpoint"]}: {lo[0]:.2f}/{lo[1]:.2f} cm', flush=True)

    def _write(self):
        self.state.update({'stopped': self.stop, 'stop_kind': self.stop_kind, 'steps': int(self.num_timesteps), 'updated': time.time(), 'until': self.until,
                           'budget': self.budget})
        (self.dir / 'v17_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')
        with open(self.dir / 'monitor.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['checkpoint', 'steps', 'verdict', 'score', 'summary'])
            for r in self.state['checkpoints']:
                w.writerow([r['checkpoint'], r['steps'], r['verdict'], round(r['score'], 4), line(self.exp, r)])

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop, self.stop_kind = self.health.reason, 'ppo'
        for info in self.locals.get('infos', []):
            v = info.get('v9')
            if v:
                if self.exp == 'turn':
                    T = v.get('t17') or {}
                    res = T.get('result') or {}
                    self.ep_w.writerow([int(self.num_timesteps), 'turn' if T.get('plan') else 'walk', int(bool(res.get('success'))), v.get('stop', ''),
                                        T.get('A_deg', ''), round(T.get('max_abs_from_cmd_deg') or 0.0, 1), round(T.get('reward_turn') or 0.0, 1)])
                elif self.exp == 'stop':
                    s = v.get('s15') or {}
                    res = s.get('result') or {}
                    H = s.get('hold') or {}
                    self.ep_w.writerow([int(self.num_timesteps), 'stop' if s.get('plan') else 'walk', int(bool(res.get('success'))), v.get('stop', ''),
                                        round(1000 * H.get('slide_m', 0.0), 2), round(1000 * H.get('speed_avg_max', 0.0), 2), round(s.get('reward_stop', 0.0), 1)])
                else:
                    L = v.get('v16') or {}
                    self.ep_w.writerow([int(self.num_timesteps), 'walk', '', v.get('stop', ''), round(100 * (L.get('ep_lift_mean_L') or 0.0), 3),
                                        round(100 * (L.get('ep_lift_mean_R') or 0.0), 3), round(float(v.get('travel_m', 0.0)), 3)])
        if self.exp == 'turn' and self.num_timesteps >= self._next_curr:
            self._next_curr += 50000
            self._curriculum()
        if not self.stop and self.num_timesteps >= self.next_ck:
            self.next_ck += self.every
            self.ep_f.flush()
            stem = self._save()
            self._record(self.mon.evaluate(stem) | {'checkpoint': stem.name, 'steps': int(self.num_timesteps)})
            self._write()
        if not self.stop and self.num_timesteps >= self.until:
            last = max([c['steps'] for c in self.state['checkpoints']] or [0])
            if int(self.num_timesteps) - last > 4096:
                self.ep_f.flush()
                stem = self._save()
                self._record(self.mon.evaluate(stem) | {'checkpoint': stem.name, 'steps': int(self.num_timesteps)})
            self.stop = f"{'budget' if self.until >= self.budget else 'chunk'} {self.until // 1000}k reached"
            self.stop_kind = 'budget' if self.until >= self.budget else 'chunk'
        if self.stop:
            print(f'[V17 {self.exp}/{self.arm}] STOPPING ({self.stop_kind}): {self.stop}', flush=True)
            self._write()
            return False
        return True

    def _on_training_end(self):
        self._write()
        if self.ep_f:
            self.ep_f.close()
        self.mon.close()


def latest_complete(run_dir):
    import zipfile
    cks = sorted((run_dir / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda p: int(re.findall(r'(\d+)k', p.name)[-1]))
    for z in reversed(cks):
        stem = Path(str(z)[:-4])
        try:
            with zipfile.ZipFile(z) as f:
                ok = 'policy.pth' in f.namelist() and f.testzip() is None
        except Exception:                                     # noqa: BLE001
            ok = False
        if ok and all(Path(str(stem) + s).exists() for s in ('_vecnormalize.pkl', '_v17.json')):
            return stem
    return None


def fork_parity_turn(model, cfg, ticks=300):
    from stable_baselines3 import PPO
    from env_t17 import TurnEnv
    par = PPO.load(parent_zip(cfg, 'turn'), device='cpu')
    d = C17.cfg_d_turn(cfg)
    eL, eP = TurnEnv(d, mode='learner'), TurnEnv(d, mode='parent')
    for e in (eL, eP):
        C17.push_state(e)
        e.set_eval('v7_cad', 1.76, 'pi', 0.62)
        e.set_turn({'t_cmd': 3.0, 'angle_deg': 90.0, 'hold': 3.0})
    oL, _ = eL.reset(seed=cfg['eval']['seeds']['CHECK'])
    oP, _ = eP.reset(seed=cfg['eval']['seeds']['CHECK'])
    da, n = 0.0, 0
    for _ in range(ticks):
        aL = model.predict(oL[None], deterministic=True)[0][0]
        aP = par.predict(oP[None], deterministic=True)[0][0]
        da = max(da, float(np.abs(aL - aP).max()))
        oL, _, t1, r1, _ = eL.step(aL)
        oP, _, t2, r2, _ = eP.step(aP)
        n += 1
        if t1 or r1 or t2 or r2:
            break
    return {'ticks': n, 'max_action_diff': da, 'ok': da == 0.0, 'note': 'turn command at 3 s; parent mode = scripted turn on the parent'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--exp', required=True, choices=('turn', 'stop', 'lift'))
    ap.add_argument('--arm', required=True)
    ap.add_argument('--until', type=int)
    ap.add_argument('--budget', type=int)
    ap.add_argument('--n-envs', type=int)
    ap.add_argument('--every', type=int)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--seeds', type=int)
    ap.add_argument('--bench', action='store_true', help='throughput benchmark: no monitors, writes BENCH.json')
    a = ap.parse_args()
    root = C17.RUNS / a.run
    cfg_path = root / 'config_used.json'
    cfg = C17.load_config(cfg_path)
    T = cfg['train']
    E = T[a.exp]
    budget = a.budget or E['budget']
    until = min(a.until or budget, budget)
    run_dir = root / ('bench_' if a.bench else '') / a.arm if a.bench else root / a.arm
    if (run_dir / 'DONE.json').exists() and not a.bench:
        print(f'[V17 {a.arm}] DONE.json present - skipped', flush=True)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    resume = None if a.bench else latest_complete(run_dir)
    state = None
    if resume:
        sf = run_dir / 'v17_state.json'
        state = json.loads(sf.read_text()) if sf.exists() else None
    n_resume = int(re.findall(r'(\d+)k', resume.name)[-1]) * 1000 if resume else 0
    if resume and n_resume >= until:
        if until >= budget:
            (run_dir / 'DONE.json').write_text(json.dumps({'arm': a.arm, 'steps': n_resume, 'best': (state or {}).get('best'), 'final': resume.name}, indent=1) + '\n')
        return
    seed = T['seed'] + (n_resume // 1000 if resume else 0) + {'turn': 0, 'stop': 100, 'lift': 200}[a.exp]
    n_envs = a.n_envs or E['n_envs']
    model, venv, kw, src = build(cfg, a.exp, a.arm, run_dir, n_envs, seed, resume_stem=resume)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    if resume and state:
        n_ck = int(model.num_timesteps)
        state['checkpoints'] = [c for c in state['checkpoints'] if c['steps'] <= n_ck]
        if state.get('best') and state['best']['steps'] > n_ck:
            state['best'] = None
        state.setdefault('resumes', []).append({'from': resume.name, 'steps': n_ck, 'at': stamp})
    if not resume and not a.bench and a.exp == 'turn':
        par = fork_parity_turn(model, cfg)
        print(f'[V17 turn] fork parity vs parent (scripted turn, 300 ticks): {json.dumps(par)}', flush=True)
        (run_dir / 'fork_parity.json').write_text(json.dumps(par, indent=1) + '\n')
        if not par['ok']:
            raise SystemExit('[V17 turn] FORK PARITY FAILED - nothing trained')
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({'exp': a.exp, 'arm': a.arm, 'loaded_from': src, 'resumed': bool(resume), 'ppo': kw, 'argv': sys.argv,
                                                                'pid': os.getpid(), 'until': until, 'budget': budget, 'n_envs': n_envs, 'seed': seed,
                                                                'simulation_only': True}, indent=1, default=str) + '\n')
    import importlib.util
    spec = importlib.util.spec_from_file_location('v4_train', C17.PKG / 'repo' / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v4)
    every = 10 ** 12 if a.bench else (a.every or T['monitor_every'])
    sched = Schedule(cfg, cfg_path, a.exp, a.arm, run_dir, until, budget, every, a.workers, a.seeds or E['monitor_seeds'], state=state)
    if a.bench:
        sched.state['checkpoints'] = [{'bench': True}]
        sched._write = lambda: None
        sched._record = lambda rec: None
    sched.health = v4.PPOHealth(model, run_dir, kl_max=T['ppo']['kl_stop'])

    class Warmup(BaseCallback):
        def __init__(self, steps):
            super().__init__()
            self.steps, self.frozen = int(steps), []

        def _on_training_start(self):
            if int(self.num_timesteps) < self.steps:
                p = self.model.policy
                self.frozen = [q for q in list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters()) + [p.log_std] if q.requires_grad]
                for q in self.frozen:
                    q.requires_grad_(False)

        def _on_step(self):
            if self.frozen and int(self.num_timesteps) >= self.steps:
                for q in self.frozen:
                    q.requires_grad_(True)
                self.frozen = []
                print(f'[critic warm-up] done at {int(self.num_timesteps):,} steps', flush=True)
            return True

    n0 = int(model.num_timesteps)
    print(f"[V17 {a.exp}/{a.arm}] {time.strftime('%Y-%m-%d %H:%M:%S')} {'RESUME ' + resume.name if resume else 'START from ' + src} | steps {n0:,} -> {until:,} "
          f"(budget {budget:,}) | n_envs {n_envs}", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=max(1, until - n0), callback=[Warmup(T['critic_warmup']), sched], reset_num_timesteps=False)
    finally:
        try:
            venv.close()
        except Exception:                                    # noqa: BLE001
            pass
        rate = (int(model.num_timesteps) - n0) / max(time.time() - t0, 1e-6)
        print(f'[V17 {a.exp}/{a.arm}] {int(model.num_timesteps):,} steps, {(time.time() - t0) / 3600:.2f} h, {rate:.0f} steps/s', flush=True)
        if a.bench:
            (run_dir / 'BENCH.json').write_text(json.dumps({'steps': int(model.num_timesteps) - n0, 'seconds': time.time() - t0, 'steps_per_s': rate, 'n_envs': n_envs}) + '\n')
        else:
            sched._write()
            if sched.stop_kind in ('budget', 'ppo') or int(model.num_timesteps) >= budget:
                fin = latest_complete(run_dir)
                done = {'arm': a.arm, 'stopped': sched.stop, 'stop_kind': sched.stop_kind, 'steps': int(model.num_timesteps), 'budget': budget,
                        'best': sched.state['best'], 'final': fin.name if fin else None, 'milestones': sched.state.get('milestones'),
                        'finished': time.strftime('%Y-%m-%dT%H:%M:%S')}
                (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
                print(f'[V17 {a.exp}/{a.arm}] DONE {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
