#!/usr/bin/env python3
"""BlueBot Walk V22 detached supervisor (SIMULATION ONLY, Mac). Resumable: rerun with the same --run continues after the last finished phase.

  P0 preflight     parent path + sha256, patterns, reference step sweep, ankle intervals, Pi protections, PRE-REGISTERED retention thresholds.
  P1 frozen retime V21 best frozen on R0 (original) and R1-R3 (reference <= 6 deg / tick) + V13 own pattern, DEV seeds, 0.025 and 0.05 m/s.
                   Training pattern (fixed rule): among R1-R3, the highest completion on the WORSE surface at 0.025 m/s, then at 0.05 m/s, then the
                   faster cadence. The same pattern with frozen V21 = the 'best frozen retiming' candidate.
  P2 train         train22.py (separate process, resumable) until its deadline.
  P3 select        DEV seeds: the last checkpoints + final at 0.025 / 0.05. Rule: must retain the gait (common22.MIN_RETAINED at 0.025);
                   then highest worse-surface completion at 0.025; then lowest lateral drift (cm/m); best -> best/, final stays in final/.
  P4 FINAL         fresh held-out seeds (FINAL block, never used for a choice): V13 own pattern, V21 original (R0), best frozen retiming,
                   V22 best, V22 final; 0.025 (primary) and 0.05 m/s (secondary); 40 seeds x 2 surfaces x 2 cover placements = 160 starts each.
  P5 clips         matched side-view and top-down (intended line drawn) clips, same seeds for every condition.
  P6 report        REPORT_V22.md + comparison table.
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
import common22 as C  # noqa: E402

PY = str(C.PKG / '.venv' / 'bin' / 'python')
WORKERS = 9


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
        self.sp.write_text(C.dumps(self.st))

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
        if C.sha(C.PARENT) != C.PARENT_SHA256:
            raise SystemExit('parent hash mismatch')
        iv, files = C.ankle_intervals()
        pre = {'parent': str(C.PARENT), 'parent_sha256': C.PARENT_SHA256, 'v13_zip': str(C.V13_ZIP), 'v13_sha256': C.sha(C.V13_ZIP),
               'patterns': C.PATTERNS, 'reference_sweep': str(C.RESULTS / 'retime_reference_sweep.json'),
               'ankle_files': files, 'ankle_interval_deg': {str(k): [round(x * 57.29577951308232, 3) for x in v] for k, v in iv.items()},
               'powered_ankle_window_deg': C.POWERED_ANKLE_WINDOW_DEG, 'pi_protections': C.PI, 'kg': C.KG, 'seconds': C.SECONDS, 'seeds': C.SEEDS,
               'reference_gait': C.REFERENCE_GAIT, 'min_retained (pre-registered before any V22 checkpoint exists)': C.MIN_RETAINED, 'retain_frac': C.RETAIN_FRAC,
               'written': now()}
        C.RESULTS.mkdir(parents=True, exist_ok=True)
        (C.RESULTS / 'preregistration.json').write_text(C.dumps(pre))
        return pre

    def p1(self):
        import eval22
        conds = [('V13_own', C.V13_ZIP, 'V13', v) for v in (0.025, 0.05)]
        conds += [(f'V21_{p}', C.PARENT, p, v) for p in ('R0', 'R1', 'R2', 'R3') for v in (0.025, 0.05)]
        S = eval22.evaluate(conds, 'DEV', 10, WORKERS, 'p1_frozen_retime_dev', self.prog('p1'))
        self.say('P1 frozen retime (DEV):\n' + eval22.line(S))

        def key(p):
            a, b = S[f'V21_{p}|0.025'], S[f'V21_{p}|0.05']
            return (a['worse_surface_rate'], b['worse_surface_rate'], C.PATTERNS[p]['cadence_steps_per_s'])
        pick = max(('R1', 'R2', 'R3'), key=key)
        return {'training_pattern': pick, 'best_frozen_retiming': f'V21_{pick}', 'rule': 'among R1-R3: worse-surface completion at 0.025, then 0.05, then faster cadence',
                'keys': {p: key(p) for p in ('R0', 'R1', 'R2', 'R3')}}

    def p2(self, pattern):
        log = open(self.run / 'train.log', 'a')
        hours = float(self.st['hours'])
        while True:
            p = subprocess.Popen([PY, str(HERE / 'train22.py'), '--run', str(self.run / 'train'), '--pattern', pattern, '--hours', str(hours)],
                                 stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
            self.st['train_pid'] = p.pid
            self.save()
            while p.poll() is None:
                time.sleep(60)
                ts = self.run / 'train' / 'train_state.json'
                if ts.exists():
                    t = json.loads(ts.read_text())
                    self.st['train_last'] = (t.get('history') or [None])[-1]
                    self.st['train_deadline'] = time.strftime('%Y-%m-%d %H:%M', time.localtime(t['deadline_unix']))
                    self.save()
            t = json.loads((self.run / 'train' / 'train_state.json').read_text())
            if t.get('done') or time.time() >= t['deadline_unix']:
                return {'final': t.get('final'), 'checkpoints': t['checkpoints'], 'pattern': pattern, 'resumes': t.get('resumes'), 'rc': p.returncode}
            self.say(f'trainer exited early (rc {p.returncode}); resuming from the newest checkpoint')
            time.sleep(30)

    def p3(self, pattern):
        import eval22
        t = json.loads((self.run / 'train' / 'train_state.json').read_text())
        cks = t['checkpoints']
        pick = cks[-5:] if len(cks) >= 5 else cks
        # amended 12-07 23:58 (before any DEV evaluation of V22): training completion peaked ~20M then collapsed into target-jump stops,
        # so the pool also gets the 5 checkpoints with the highest training-window completion
        top = max((c.get('cur', 1.0) for c in cks), default=1.0)                     # curriculum run: only checkpoints at the highest level reached
        atl = [c for c in cks if c.get('cur', 1.0) >= top - 1e-9]
        pick = [c for c in pick if c in atl] + [c for c in sorted(atl, key=lambda c: -((c.get('recent') or {}).get('at_level_completed') or (c.get('recent') or {}).get('completed') or 0))[:5]
                                                if c not in pick]
        cand = {f"V22_{Path(c['stem']).name}": c['stem'] + '.zip' for c in pick}
        cand[f"V22_{Path(t['final']['stem']).name}"] = t['final']['stem'] + '.zip'
        conds = [(n, z, pattern, v) for n, z in cand.items() for v in (0.025, 0.05)]
        S = eval22.evaluate(conds, 'DEV', 10, WORKERS, 'p3_ckpt_dev', self.prog('p3'))
        self.say('P3 checkpoint selection (DEV):\n' + eval22.line(S))
        ok = [n for n in cand if S[f'{n}|0.025']['retains_gait']]
        pool = ok or list(cand)
        best = max(pool, key=lambda n: (S[f'{n}|0.025']['worse_surface_rate'], -(S[f'{n}|0.025']['completed_runs']['lat_cm_per_m_med'] or 99),
                                        S[f'{n}|0.05']['worse_surface_rate']))
        bd = self.run / 'best'
        bd.mkdir(exist_ok=True)
        src = Path(cand[best])
        for f in (src, Path(str(src)[:-4] + '_vecnormalize.pkl')):
            shutil.copy2(f, bd / f.name)
        return {'best': best, 'best_zip': str(bd / src.name), 'best_sha256': C.sha(bd / src.name), 'final_zip': t['final']['stem'] + '.zip',
                'final_sha256': C.sha(t['final']['stem'] + '.zip'), 'retained_ok': ok,
                'note': None if ok else 'no checkpoint met the pre-registered retention thresholds on DEV; the best-completing one is carried to FINAL and reported as NOT meeting them'}

    def p4(self, frozen_pattern, best_zip, final_zip, pattern):
        import eval22
        conds = []
        for v in (0.025, 0.05):
            conds += [('V13_own', C.V13_ZIP, 'V13', v), ('V21_R0', C.PARENT, 'R0', v), (f'V21_{frozen_pattern}_frozen', C.PARENT, frozen_pattern, v),
                      ('V22_best', best_zip, pattern, v), ('V22_final', final_zip, pattern, v)]
        S = eval22.evaluate(conds, 'FINAL', 40, WORKERS, 'p4_final', self.prog('p4'))
        self.say('P4 FINAL:\n' + eval22.line(S))
        cands = [k for k in S if k.endswith('|0.025') and not k.startswith('V13') and not k.startswith('V21_R0')]
        ok = [k for k in cands if S[k]['retains_gait'] and S[k]['completed'] > 0]
        rec = None
        if ok:
            top = max(S[k]['worse_surface_rate'] for k in ok)
            near = [k for k in ok if S[k]['worse_surface_rate'] >= top - 0.05]           # within 5 points of the best worse-surface rate
            rec = min(near, key=lambda k: (S[k]['completed_runs']['lat_cm_per_m_med'] or 99, 0 if 'frozen' in k else 1))
            fr = [k for k in ok if 'frozen' in k]
            if fr and rec != fr[0] and S[fr[0]]['worse_surface_rate'] >= S[rec]['worse_surface_rate'] - 0.02 \
                    and (S[fr[0]]['completed_runs']['lat_cm_per_m_med'] or 99) <= (S[rec]['completed_runs']['lat_cm_per_m_med'] or 99) + 0.5:
                rec = fr[0]                                                               # frozen retiming performs as well: prefer it
        return {'recommended': rec, 'eligible': ok, 'rule': 'retains the gait and completes; best worse-surface completion at 0.025 (within 5 points) '
                'then straighter (lat cm/m); frozen retiming preferred if as good', 'baseline_if_none': 'v19_sess_t17p50'}

    def p5(self, frozen_pattern, best_zip, pattern):
        import clips22
        conds = [('V13 own pattern', str(C.V13_ZIP), 'V13'), ('V21 original (R0)', str(C.PARENT), 'R0'),
                 (f'V21 frozen {frozen_pattern}', str(C.PARENT), frozen_pattern), ('V22 best', best_zip, pattern)]
        return clips22.make(self.run / 'clips', conds, seeds=[C.SEEDS['FINAL'], C.SEEDS['FINAL'] + 1], cmd=0.025)

    def main(self):
        try:
            self.phase('P0_preflight', self.p0)
            o1 = self.phase('P1_frozen_retime', self.p1)
            pat = o1['training_pattern']
            self.phase('P2_train', lambda: self.p2(pat))
            o3 = self.phase('P3_select', lambda: self.p3(pat))
            o4 = self.phase('P4_final', lambda: self.p4(pat, o3['best_zip'], o3['final_zip'], pat))
            self.phase('P5_clips', lambda: self.p5(pat, o3['best_zip'], pat))
            self.phase('P6_report', lambda: __import__('report22').build(self.run))
            del o4
            self.say('ALL DONE')
        except Exception:                                          # noqa: BLE001
            self.say('ERROR ' + traceback.format_exc()[-2000:])
            raise


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--hours', type=float, default=8.0)
    a = ap.parse_args()
    Sup(a.run, a.hours).main()
