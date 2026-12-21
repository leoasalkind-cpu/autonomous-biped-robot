#!/usr/bin/env python3
"""BlueBot Walk V23 detached supervisor (SIMULATION ONLY, Mac). Resumable: rerun with the same --run continues after the last finished phase.

  P0 preflight   parents (V21 best by sha256; arm A = the V22 rerun's final + its curriculum level), arms, PRE-REGISTERED acceptance.
  P2 train       three train23.py processes in parallel (arms A, B, C; 3 envs each) until the common deadline; a crashed arm is resumed.
  P3 select      per arm, DEV seeds at the arm's primary command, every Pi protection: checkpoints at the highest curriculum level reached
                 (4 best by training completion at that level + the last 2) + final. Rule: passes acceptance, then worse-surface completion,
                 then lateral drift. -> <run>/best_<arm>/
  P4 FINAL       fresh held-out seeds, 160 starts per row (40 seeds x 2 surfaces x 2 cover placements), 0.025 and 0.02 m/s:
                 V13 own pattern, V21 original (R0), V22 rerun best, V23 A / B / C best.
                 Recommendation: passes acceptance at its primary command; best worse-surface completion (within 5 points), then lateral drift
                 (cm/m), then heading error. None -> keep v19_sess_t17p50 / V13.
  P5 clips       matched side-view and top-down (intended line) clips.
  P6 report      results/REPORT_V23.md.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common23 as C3  # noqa: E402

C22 = C3.C22
C22.RESULTS = C3.RESULTS                     # eval22 writes V23 results here (this process only)
C22.MIN_RETAINED = C3.MIN_RETAINED_V23       # eval22 'retains_gait' = the V23 acceptance
C22.SEEDS = dict(C22.SEEDS, **C3.SEEDS)
PY = str(C22.PKG / '.venv' / 'bin' / 'python')
WORKERS = 9
ARMS = ('A', 'B', 'C')


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


class Sup:
    def __init__(self, run, hours):
        self.run = Path(run)
        self.run.mkdir(parents=True, exist_ok=True)
        self.sp = self.run / 'status.json'
        self.st = json.loads(self.sp.read_text()) if self.sp.exists() else {'phases': {}, 'log': [], 'hours': hours, 'created': now()}
        self.st['pid'] = os.getpid()
        self.save()

    def save(self):
        self.st['updated'] = now()
        self.sp.write_text(C3.dumps(self.st))

    def say(self, m):
        print(f'{now()} {m}', flush=True)
        self.st['log'].append(f'{now()} {m}')
        self.save()

    def phase(self, name, fn):
        P = self.st['phases']
        if P.get(name, {}).get('done'):
            return P[name]['out']
        P[name] = {'started': now()}
        self.say(f'{name}: start')
        out = fn()
        P[name].update({'done': True, 'ended': now(), 'out': out})
        self.say(f'{name}: done')
        return out

    def prog(self, tag):
        def f(i, n):
            self.st.setdefault('eval_progress', {})[tag] = f'{i}/{n} at {now()}'
            self.save()
        return f

    # ------------------------------------------------------------------ phases
    def p0(self):
        if C22.sha(C22.PARENT) != C22.PARENT_SHA256:
            raise SystemExit('V21 parent hash mismatch')
        par = {}
        for a in ARMS:
            z, c0 = C3.resolve(a)
            par[a] = {'parent': z, 'sha256': C22.sha(z), 'cur0': c0}
        pre = {'plan': str(C3.ROOT / 'PLAN_V23.md'), 'parents': par, 'arms': C3.ARMS, 'acceptance (pre-registered before training)': C3.ACCEPT,
               'pi_protections': C22.PI, 'seeds': C3.SEEDS, 'cmds': C3.CMDS, 'kg': C22.KG, 'seconds': C22.SECONDS, 'written': now()}
        C3.RESULTS.mkdir(parents=True, exist_ok=True)
        (C3.RESULTS / 'preregistration.json').write_text(C3.dumps(pre))
        return pre

    def p2(self):
        hours = float(self.st['hours'])
        procs, logs = {}, {}
        dl = self.st.setdefault('train_deadline_unix', time.time() + 3600 * hours + 120)
        self.save()

        def start(a):
            logs[a] = open(self.run / f'train_{a}.log', 'a')
            left = max(0.01, (dl - time.time()) / 3600)
            st = self.run / f'train_{a}' / 'train_state.json'
            h = hours if not st.exists() else left                          # train23 keeps its own deadline after the first start
            procs[a] = subprocess.Popen([PY, str(HERE / 'train23.py'), '--run', str(self.run / f'train_{a}'), '--arm', a, '--hours', f'{h:.4f}'],
                                        stdout=logs[a], stderr=subprocess.STDOUT, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
            self.st.setdefault('train_pids', {})[a] = procs[a].pid
            self.save()
        for a in ARMS:
            start(a)
        restarts = {a: 0 for a in ARMS}
        while True:
            time.sleep(60)
            live = 0
            for a in ARMS:
                ts = self.run / f'train_{a}' / 'train_state.json'
                if ts.exists():
                    t = json.loads(ts.read_text())
                    h = (t.get('history') or [None])[-1]
                    self.st.setdefault('train_last', {})[a] = None if h is None else {k: h.get(k) for k in (
                        'steps', 'at', 'sps', 'cur', 'cur_next', 'completed', 'at_level_completed', 'at_level_apex_worse_foot_mm', 'lat_cm_per_m_med', 'stops')}
                if procs[a].poll() is None:
                    live += 1
                    continue
                t = json.loads(ts.read_text()) if ts.exists() else {}
                if not (t.get('done') or time.time() >= dl) and restarts[a] < 5:
                    restarts[a] += 1
                    self.say(f'arm {a}: trainer exited early (rc {procs[a].returncode}); resuming ({restarts[a]})')
                    time.sleep(20)
                    start(a)
                    live += 1
            self.save()
            if live == 0:
                break
        out = {}
        for a in ARMS:
            ts = self.run / f'train_{a}' / 'train_state.json'
            t = json.loads(ts.read_text()) if ts.exists() else {}
            if not t.get('final'):
                self.say(f'arm {a}: no trained policy - dropped from selection / FINAL')
                continue
            out[a] = {'final': t.get('final'), 'cur': t.get('cur'), 'n_checkpoints': len(t['checkpoints']), 'resumes': t.get('resumes')}
        return out

    def arms(self):
        return [a for a in ARMS if a in (self.st['phases'].get('P2_train', {}).get('out') or {})]

    def p3(self):
        import eval22
        res = {}
        conds, cand_all = [], {}
        for a in self.arms():
            t = json.loads((self.run / f'train_{a}' / 'train_state.json').read_text())
            cks = t['checkpoints']
            top = max((c.get('cur', 0.0) for c in cks), default=0.0)
            atl = [c for c in cks if abs(c.get('cur', 0.0) - top) < 1e-9]
            key = lambda c: -((c.get('recent') or {}).get('at_level_completed') or 0)     # noqa: E731
            pick = sorted(atl, key=key)[:4] + [c for c in atl[-2:]]
            cand = {f"V23{a}_{Path(c['stem']).name.split('_')[-1]}": c['stem'] + '.zip' for c in pick}
            cand[f"V23{a}_final"] = t['final']['stem'] + '.zip'
            cand_all[a] = {'cand': cand, 'top_level': top, 'final_level': t.get('cur')}
            conds += [(n, z, C3.ARMS[a]['target'], C3.ARMS[a]['primary_cmd']) for n, z in cand.items()]
        S = eval22.evaluate(conds, 'DEV', 10, WORKERS, 'p3_ckpt_dev', self.prog('p3'))
        self.say('P3 checkpoint selection (DEV, primary command, every Pi protection):\n' + eval22.line(S))
        for a in self.arms():
            cand, v = cand_all[a]['cand'], C3.ARMS[a]['primary_cmd']
            ok = [n for n in cand if S[f'{n}|{v}']['retains_gait']]
            pool = ok or list(cand)
            best = max(pool, key=lambda n: (S[f'{n}|{v}']['worse_surface_rate'], -(S[f'{n}|{v}']['completed_runs']['lat_cm_per_m_med'] or 99)))
            bd = self.run / f'best_{a}'
            bd.mkdir(exist_ok=True)
            src = Path(cand[best])
            for f in (src, Path(str(src)[:-4] + '_vecnormalize.pkl')):
                shutil.copy2(f, bd / f.name)
            res[a] = {'best': best, 'best_zip': str(bd / src.name), 'best_sha256': C22.sha(bd / src.name), 'accepted_on_dev': ok,
                      'top_level_reached': cand_all[a]['top_level'], 'final_level': cand_all[a]['final_level'],
                      'note': None if ok else 'no checkpoint met the acceptance on DEV; the best-completing one is carried to FINAL'}
        return res

    def v22_best(self):
        s = json.loads((C3.V22_RERUN / 'status.json').read_text())
        o = (s['phases'].get('P3_select') or {}).get('out')
        if o:
            return o['best_zip']
        return C3.v22_rerun_final()[0]

    def p4(self, o3):
        import eval22
        conds = []
        for v in C3.CMDS:
            conds += [('V13_own', str(C22.V13_ZIP), 'V13', v), ('V21_R0', str(C22.PARENT), 'R0', v), ('V22_rerun', self.v22_best(), 'R1', v)]
            conds += [(f'V23{a}', o3[a]['best_zip'], C3.ARMS[a]['target'], v) for a in o3]
        S = eval22.evaluate(conds, 'FINAL', 40, WORKERS, 'p4_final', self.prog('p4'))
        self.say('P4 FINAL:\n' + eval22.line(S))
        prim = {f'V23{a}': C3.ARMS[a]['primary_cmd'] for a in o3}
        prim['V22_rerun'] = 0.025
        ok = [f'{n}|{v}' for n, v in prim.items() if S[f'{n}|{v}']['retains_gait'] and S[f'{n}|{v}']['completed'] > 0]
        rec = None
        if ok:
            top = max(S[k]['worse_surface_rate'] for k in ok)
            near = [k for k in ok if S[k]['worse_surface_rate'] >= top - 0.05]
            rec = min(near, key=lambda k: (S[k]['completed_runs']['lat_cm_per_m_med'] or 99, S[k]['completed_runs']['head_end_abs_deg_med'] or 99))
        return {'recommended': rec, 'eligible': ok, 'primary_cmd': prim, 'v22_rerun_zip': self.v22_best(),
                'rule': 'acceptance at the primary command; best worse-surface completion (within 5 points), then lateral drift, then heading',
                'baseline_if_none': 'v19_sess_t17p50'}

    def p5(self, o3):
        import clips22
        conds = [('V13 own pattern', str(C22.V13_ZIP), 'V13'), ('V22 rerun', self.v22_best(), 'R1')]
        conds += [(f"V23 {a} ({C3.ARMS[a]['target']['period']:.2f} s, {1000 * C3.ARMS[a]['target']['lift_m']:.0f} mm)", o3[a]['best_zip'], C3.ARMS[a]['target'])
                  for a in o3]
        out = clips22.make(self.run / 'clips', conds, seeds=[C3.SEEDS['FINAL'], C3.SEEDS['FINAL'] + 1], cmd=0.025)
        out += clips22.make(self.run / 'clips_0p02', conds, seeds=[C3.SEEDS['FINAL'] + 2], cmd=0.02)
        return out

    def main(self):
        try:
            self.phase('P0_preflight', self.p0)
            self.phase('P2_train', self.p2)
            o3 = self.phase('P3_select', self.p3)
            self.phase('P4_final', lambda: self.p4(o3))
            self.phase('P5_clips', lambda: self.p5(o3))
            self.phase('P6_report', lambda: __import__('report23').build(self.run))
            self.say('ALL DONE')
        except Exception:                                          # noqa: BLE001
            self.say('ERROR ' + traceback.format_exc()[-2000:])
            raise


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--hours', type=float, default=9.0)
    a = ap.parse_args()
    Sup(a.run, a.hours).main()
