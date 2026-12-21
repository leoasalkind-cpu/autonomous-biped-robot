#!/usr/bin/env python3
"""Overnight campaign 2026-12-08 (SIMULATION ONLY, Mac). Resumable phases (status.json):
  P1 wait     until every V23 process has exited (V23 still improving at 21:03: curriculum 0.6 -> 0.65 at ~15.3M steps; queued behind it)
  P2 train    children in parallel, cores split (same total compute as sequential): v13.2_strait_improved (train132) and v19.2_straiter arm(s)
              (train192; arm B with the mild symmetry cost only if the parent analysis found an asymmetry that predicts drift)
  P3 select   DEV seeds (block 27100000, selection only): parent + every checkpoint + final per child, 10 seeds x parquet / mat x 2 placements,
              nominal; ranking per family (below); best copied with its normaliser to <run>/best/ (+ SHA256SUMS); latest resumable = newest
              checkpoint (+ final) left in place
  P4 final    FINAL seeds (block 27500000, never used for selection): parents + each child's DEV-chosen best: nominal 40 seeds x 2 x 2 = 160 walks;
              stress (grip x0.8, +20 ms action delay, IMU roll +-2 deg, IMU pitch +2 deg) 10 seeds x 2 x 2 = 40 walks each
  P5 report   REPORT_OVERNIGHT.md
2026-12-09 01:30 HARDWARE UPDATE: the measured walking configuration is 1.839 kg (simulator verified at 1.760 kg; +79 g converter block on the
  controller shelf, position estimated - evalc.CONV). P3 selects at 1.839 kg; P4 runs nominal at 1.839 kg (primary) AND 1.760 kg (paired, same
  seeds), stress at 1.839 kg; v19 sessions add a restart from the standing hold. Trainers already running keep their physics (1.76 kg family).
Ranking on DEV: (1) failures in the 10 s walk (any stop: Pi rule tilt, rotation, heading, joint lag, target step, sim fall); (2) forward-progress guard:
median distance >= 90 % of the parent's (else ranked after every guarded model); v19 also braking: standing + hold after the walk not worse than
the parent by more than 1; (3) v13: mean time with offset-adjusted pitch > 13 deg; v19: mean |cross-track| at gait-cycle ends; (4) |lateral at 10 s|."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
sys.path.insert(0, str(HERE))
import evalc as E  # noqa: E402

PY = str(PKG / '.venv' / 'bin' / 'python')
V132_RUN = PKG / 'experiments/walk_v13_2/runs/v132_strait_improved'
V192_RUNS = PKG / 'experiments/walk_v19_2/runs'
PARENTS = {'v13': ('v13_cl_str_4000k', str(PKG / 'experiments/walk_v13_2/parent/checkpoint_4000k.zip')),
           'v19': ('v19_sess_w6000k', str(PKG / 'experiments/night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip'))}
STATUS = HERE / 'status.json'
RES = HERE / 'results'


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


class Camp:
    def __init__(self, a):
        self.a = a
        self.st = json.loads(STATUS.read_text()) if STATUS.exists() else {'phases': {}, 'log': [], 'created': now()}
        self.st['pid'] = os.getpid()
        self.st['args'] = vars(a)
        self.save()

    def save(self):
        STATUS.write_text(E.dumps(self.st))

    def say(self, m):
        print(f'{now()} {m}', flush=True)
        self.st['log'].append(f'{now()} {m}')
        self.save()

    def phase(self, name, fn):
        P = self.st['phases']
        if P.get(name, {}).get('done'):
            return P[name].get('out')
        P[name] = {'started': now()}
        self.say(f'{name}: start')
        out = fn()
        P[name].update({'done': True, 'ended': now(), 'out': out})
        self.say(f'{name}: done')
        return out

    # ------------------------------------------------------------------ P1
    def p1(self):
        pat = 'walk_v23/v23/(train23|supervisor23)|finish_c_only'
        while subprocess.run(['pgrep', '-f', pat], capture_output=True).returncode == 0:
            time.sleep(60)
        return {'v23_exited': now()}

    # ------------------------------------------------------------------ P2
    def arms(self):
        A = {'v13.2_strait_improved': {'cmd': [PY, str(PKG / 'experiments/walk_v13_2/v132/train132.py'), '--run', str(V132_RUN)], 'run': V132_RUN, 'family': 'v13'}}
        for name, wsym in self.a.v192_arms:
            run = V192_RUNS / name
            A[f'v19.2_straiter{"" if name == "v192_straiter" else "_" + name.split("_")[-1]}'] = {
                'cmd': [PY, str(PKG / 'experiments/walk_v19_2/v192/train192.py'), '--run', str(run), '--w-sym', str(wsym)], 'run': run, 'family': 'v19', 'w_sym': wsym}
        return A

    def p2(self):
        A = self.arms()
        n_envs = self.a.n_envs_new
        procs = {}
        env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
        attached = {}
        for k, d in A.items():
            d['run'].mkdir(parents=True, exist_ok=True)
            ts = d['run'] / 'train_state.json'
            tsd = json.loads(ts.read_text()) if ts.exists() else {}
            pid = tsd.get('pid')
            if tsd.get('done'):                                     # finished trainer: never relaunch (its physics / results stay as they are)
                attached[k] = None
                self.say(f'{k}: trainer already finished (final {(tsd.get("final") or {}).get("stem")})')
                continue
            if pid and subprocess.run(['ps', '-p', str(pid)], capture_output=True).returncode == 0:
                attached[k] = pid                                   # already training with the agreed settings: continue it
                self.say(f'{k}: attached to running trainer pid {pid}')
                continue
            procs[k] = subprocess.Popen(d['cmd'] + ['--steps', str(self.a.steps), '--hours', str(self.a.hours), '--n-envs', str(n_envs), '--ckpt-every', '500000'],
                                        stdout=open(d['run'] / 'train.log', 'a'), stderr=subprocess.STDOUT, env=env)
            self.st.setdefault('train_pids', {})[k] = procs[k].pid
        self.save()
        restarts = {k: 0 for k in A}
        while True:
            time.sleep(60)
            live = 0
            for k, d in A.items():
                ts = d['run'] / 'train_state.json'
                t = json.loads(ts.read_text()) if ts.exists() else {}
                h = (t.get('history') or [None])[-1]
                self.st.setdefault('train_last', {})[k] = h
                if k in attached:
                    if attached[k] is None:
                        continue
                    if subprocess.run(['ps', '-p', str(attached[k])], capture_output=True).returncode == 0:
                        live += 1
                        continue
                    rc = 'n/a (attached)'
                elif procs[k].poll() is None:
                    live += 1
                    continue
                else:
                    rc = procs[k].returncode
                t = json.loads(ts.read_text()) if ts.exists() else {}
                if t.get('done'):
                    attached[k] = None
                    procs.pop(k, None)
                    continue
                tail = (d['run'] / 'train.log').read_text(errors='replace').splitlines()[-40:] if (d['run'] / 'train.log').exists() else []
                err = next((x for x in reversed(tail) if x.strip() and not x.startswith('{')), '')
                ev = RES / f'recovery_{k}_{restarts[k] + 1}_{time.strftime("%H%M%S")}.log'
                ev.write_text('\n'.join(tail) + '\n')                     # the failed attempt's evidence
                same = self.st.setdefault('last_err', {}).get(k) == err and err
                self.st['last_err'][k] = err
                self.st.setdefault('recoveries', []).append({'arm': k, 'at': now(), 'rc': rc, 'error': err, 'evidence': str(ev),
                                                            'latest_ckpt': (t.get('checkpoints') or [{}])[-1].get('stem')})
                attached.pop(k, None)
                if not same and restarts[k] < 3 and t.get('deadline_unix', 0) > time.time() + 300:
                    restarts[k] += 1
                    self.say(f'{k}: trainer exited early (rc {rc}: {err[:120]}); resuming from its latest checkpoint ({restarts[k]})')
                    procs[k] = subprocess.Popen(d['cmd'] + ['--n-envs', str(n_envs), '--ckpt-every', '500000'], stdout=open(d['run'] / 'train.log', 'a'),
                                                stderr=subprocess.STDOUT, env=env)
                    live += 1
                else:
                    attached[k] = None
                    self.say(f'{k}: trainer stopped and NOT resumed ({"same error twice" if same else "retry limit or deadline"}); '
                             f'its saved checkpoints are used as they are')
            self.save()
            if live == 0:
                break
        out = {}
        for k, d in A.items():
            t = json.loads((d['run'] / 'train_state.json').read_text())
            out[k] = {'run': str(d['run']), 'family': d['family'], 'final': t.get('final'), 'checkpoints': [c['stem'] for c in t['checkpoints']],
                      'n_envs': n_envs, 'w_sym': d.get('w_sym'), 'done': bool(t.get('done')), 'steps': (t.get('history') or [{}])[-1].get('steps'),
                      'train_mass': '1.755-1.855 kg (v7 placements, torso core)' if d['family'] == 'v13' else '1.71-1.81 kg (v7 placements, torso core)'}
        return out

    # ------------------------------------------------------------------ P3
    def rank_key(self, s, par, fam):
        guard = (s['dist_m_med_all'] or 0) >= 0.9 * (par['dist_m_med_all'] or 0)
        if fam == 'v19':
            b, pb = s['brake'], par['brake']
            guard = guard and (b['hold_ok'] >= pb['hold_ok'] - 1)
            third = s['cycle_lat_abs_mean'] if s['cycle_lat_abs_mean'] is not None else 9
        else:
            third = s['above_s_mean']['adj_13']
        return (s['failures'], 0 if guard else 1, round(third, 4), s['lat_end_abs_med'] if s['lat_end_abs_med'] is not None else 9)

    def p3(self):
        tr = self.st['phases']['P2_train']['out']
        out = {}
        for fam in ('v13', 'v19'):
            try:
                self._p3_fam(fam, tr, out)
            except Exception as ex:                                        # noqa: BLE001
                import traceback
                self.st.setdefault('errors', {})[f'P3_{fam}'] = traceback.format_exc()[-3000:]
                self.say(f'P3 {fam}: FAILED ({ex!r}); continuing with the other family')
        return out

    def _p3_fam(self, fam, tr, out):
        if True:
            kids = {k: v for k, v in tr.items() if v['family'] == fam}
            if not kids:
                return
            models = [PARENTS[fam]]
            owner = {}
            for k, v in kids.items():
                for stem in v['checkpoints'] + ([v['final']['stem']] if v.get('final') else []):
                    lbl = f"{k}@{Path(stem).name}"
                    models.append((lbl, stem + '.zip'))
                    owner[lbl] = (k, stem)
            self.say(f'P3 {fam}: {len(models)} models x {4 * self.a.dev_seeds} DEV walks')
            T = E.tasks(models, fam, 'DEV', self.a.dev_seeds, masses=(E.PRIMARY,))       # selection on the CURRENT robot (1.839 kg)
            rows = E.pool(T, self.a.workers, lambda i, n: self.say(f'P3 {fam} {i}/{n}') if i % 200 == 0 or i == n else None)
            (RES / f'dev_{fam}_rows.json').write_text(E.dumps(rows))
            S = E.summarize(rows)
            (RES / f'dev_{fam}_summary.json').write_text(E.dumps(S))
            NK = E.ckey('nominal', E.PRIMARY)
            par = S[f'{PARENTS[fam][0]}|{NK}|all']
            for k in kids:
                cand = [lbl for lbl in owner if owner[lbl][0] == k]
                ranked = sorted(cand, key=lambda lbl: self.rank_key(S[f'{lbl}|{NK}|all'], par, fam))
                best = ranked[0]
                src = Path(owner[best][1])
                bd = Path(kids[k]['run']) / 'best'
                bd.mkdir(exist_ok=True)
                name = {'v13': 'v13_2_strait_improved', 'v19': 'v19_2_straiter'}[fam] + ('' if k in ('v13.2_strait_improved', 'v19.2_straiter') else '_' + k.split('_')[-1]) + '_' + src.name.split('_')[-1]
                dst = bd / name
                for ext in ('.zip', '_vecnormalize.pkl'):
                    shutil.copy2(str(src) + ext, str(dst) + ext)
                sums = {Path(str(dst) + ext).name: E_sha(str(dst) + ext) for ext in ('.zip', '_vecnormalize.pkl')}
                (bd / 'SHA256SUMS.txt').write_text(''.join(f'{v}  {n}\n' for n, v in sums.items()))
                tsd = json.loads((Path(kids[k]['run']) / 'train_state.json').read_text())
                latest = tsd['checkpoints'][-1]['stem'] if tsd['checkpoints'] else None
                out[k] = {'family': fam, 'best_dev': best, 'best_path': str(dst) + '.zip', 'best_sha256': sums, 'from': str(src),
                          'latest_resumable': latest, 'final': tsd.get('final'), 'dev_ranking': ranked[:8],
                          'dev_best': S[f'{best}|{NK}|all'], 'dev_parent': par, 'selection_mass': E.PRIMARY}
                self.say(f'P3 {k}: best {best} -> {dst.name}')

    # ------------------------------------------------------------------ P4
    def p4(self):
        sel = self.st['phases']['P3_select']['out']
        out = {}
        for fam in ('v13', 'v19'):
            try:
                self._p4_fam(fam, sel, out)
            except Exception as ex:                                        # noqa: BLE001
                import traceback
                self.st.setdefault('errors', {})[f'P4_{fam}'] = traceback.format_exc()[-3000:]
                self.say(f'P4 {fam}: FAILED ({ex!r}); continuing with the other family')
        return out

    def _p4_fam(self, fam, sel, out):
        if True:
            kids = {k: v for k, v in sel.items() if v['family'] == fam}
            if not kids:
                return
            models = [PARENTS[fam]] + [(k, v['best_path']) for k, v in kids.items()]
            # nominal at BOTH masses on identical seeds (1.839 kg primary, 1.760 kg paired); stress at the current robot's 1.839 kg only
            T = (E.tasks(models, fam, 'FINAL', self.a.final_seeds, ('nominal',), masses=(E.PRIMARY, '1.760'))
                 + E.tasks(models, fam, 'FINAL', self.a.stress_seeds, tuple(c for c in E.STRESS if c != 'nominal'), offset=1000, masses=(E.PRIMARY,)))
            self.say(f'P4 {fam}: {len(T)} FINAL walks')
            rows = E.pool(T, self.a.workers, lambda i, n: self.say(f'P4 {fam} {i}/{n}') if i % 200 == 0 or i == n else None)
            (RES / f'final_{fam}_rows.json').write_text(E.dumps(rows))
            S = E.summarize(rows)
            (RES / f'final_{fam}_summary.json').write_text(E.dumps(S))
            (RES / f'final_{fam}_paired_mass.json').write_text(E.dumps(E.paired(rows)))
            out[fam] = {'models': models, 'summary_file': str(RES / f'final_{fam}_summary.json'), 'paired_file': str(RES / f'final_{fam}_paired_mass.json')}

    def main(self):
        RES.mkdir(exist_ok=True)
        self.phase('P1_wait', self.p1)
        self.phase('P2_train', self.p2)
        self.phase('P3_select', self.p3)
        self.phase('P4_final', self.p4)
        import report_c
        self.phase('P5_report', lambda: report_c.build(self.st))
        self.say('ALL DONE')


def E_sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=4.0)
    ap.add_argument('--steps', type=int, default=20_000_000)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--dev-seeds', type=int, default=10)
    ap.add_argument('--final-seeds', type=int, default=40)
    ap.add_argument('--stress-seeds', type=int, default=10)
    ap.add_argument('--n-envs-new', type=int, default=3)
    ap.add_argument('--v192-arm', action='append', default=None, help='run_name:w_sym (e.g. v192_straiter:0)')
    a = ap.parse_args()
    a.v192_arms = [(x.split(':')[0], float(x.split(':')[1])) for x in (a.v192_arm or ['v192_straiter:0'])]
    Camp(a).main()
