#!/usr/bin/env python3
"""startup_v20 detached supervisor (SIMULATION ONLY). One 3-hour elapsed budget from T0 (the user's request, 2026-12-06 18:16:33) including
preflight and final evaluation. Phases (each writes status.json; resumable by re-running with the same --run):

  P0 preflight   component hashes of both parents (training zips + deployed Pi bundles), environment check.
  P1 frozen DEV  start replay + stress on DEV seeds: parent (t17p50, current transition) vs blends B1 / B2 (frozen weights). Pick the best blend.
  P2 train       learned startup correction on top of the selected blend (frozen walk / stop / turn), checkpoints every ~150k learner steps,
                 until the training deadline (T0 + budget - reserve).
  P3 ckpt DEV    the last checkpoints on DEV seeds (separate from FINAL); best -> best/, final -> final/.
  P4 FINAL       FINAL seeds (never used for any choice): parent, best blend, learned (+ best blend), v3late parent, v3late + the recommended change.
  P5 clips       synchronized side-view clips of the first 3 s after each start, parent vs recommended, same attempts.
  P6 report      REPORT_V20.md + comparison table.

SELECTION RULE (fixed before any result): among candidates, fewest DEV sequences with an early balance failure (tilt / rotation / fall / broke
within 6 s of a start); a candidate must keep useful motion (median time to useful motion <= parent + 0.5 s, starts without useful motion <=
parent + 1, median walk progress at 3 s >= 0.8 x parent) and full-sequence completion >= parent - 2; an improvement smaller than
max(1, 10 % of the parent's count) is a tie; ties -> the simpler change (parent < B1 < B2 < learned).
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
import common20 as C20  # noqa: E402

T0 = time.mktime(time.strptime('2026-12-06 18:16:33', '%Y-%m-%d %H:%M:%S'))
BUDGET_S = 3 * 3600
DEADLINE = T0 + BUDGET_S
RESERVE_AFTER_TRAIN_S = 40 * 60          # ckpt DEV + FINAL + clips + report
WORKERS = 9
PY = str(C20.PKG / '.venv' / 'bin' / 'python')
SIMPLICITY = {'P0': 0, 'B1': 1, 'B2': 2}


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


class Sup:
    def __init__(self, run):
        self.run = Path(run)
        self.run.mkdir(parents=True, exist_ok=True)
        self.st_path = self.run / 'status.json'
        self.st = C20.load_json(self.st_path, {'phases': {}, 'log': [], 'T0': T0, 'deadline': DEADLINE, 'pid': os.getpid()})
        self.st['pid'] = os.getpid()
        self.save()

    def save(self):
        self.st['updated'] = now()
        self.st['remaining_min'] = round((DEADLINE - time.time()) / 60, 1)
        self.st_path.write_text(C20.dumps(self.st))

    def say(self, m):
        line = f'{now()} {m}'
        print(line, flush=True)
        self.st['log'].append(line)
        self.save()

    def phase(self, name, fn):
        P = self.st['phases']
        if P.get(name, {}).get('done'):
            return P[name].get('out')
        P[name] = {'started': now()}
        self.save()
        self.say(f'{name}: start')
        out = fn()
        P[name].update({'done': True, 'ended': now(), 'out': out})
        self.say(f'{name}: done')
        return out

    # ------------------------------------------------------------------ evaluation helper
    def evaluate(self, tag, cands, block, n_seeds, stresses=tuple(C20.STRESS), keep_rows=True):
        import run20
        T = run20.tasks(cands, block, n_seeds, stresses=stresses)
        self.st['phases'].setdefault('_eval', {})[tag] = {'n_tasks': len(T), 'started': now()}
        self.save()
        t0 = time.time()
        rows = []
        # run in chunks so counters advance in status.json
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(WORKERS, maxtasksperchild=40) as pool:
            for i, r in enumerate(pool.imap_unordered(run20.run_sequence, T, chunksize=1)):
                rows.append(r)
                if (i + 1) % 20 == 0 or i + 1 == len(T):
                    self.st['phases']['_eval'][tag].update({'done_tasks': i + 1, 'elapsed_min': round((time.time() - t0) / 60, 1)})
                    self.save()
        S = run20.summarize(rows)
        res = C20.RESULTS
        res.mkdir(parents=True, exist_ok=True)
        if keep_rows:
            (res / f'{tag}_rows.json').write_text(C20.dumps(rows))
        (res / f'{tag}_summary.json').write_text(C20.dumps({'summary': S, 'cands': cands, 'block': block, 'seeds': n_seeds, 'n_tasks': len(T),
                                                           'wall_min': round((time.time() - t0) / 60, 1), 'built': now()}))
        return S

    @staticmethod
    def walk_prog3(d):
        v = [d['by_start'][k]['prog3_med'] for k in ('initial', 'restart', 'walk_after_turn') if k in d['by_start'] and d['by_start'][k]['prog3_med'] is not None]
        return sum(v) / len(v) if v else 0.0

    @staticmethod
    def useful(d):
        v = [x['useful_t_med'] for x in d['by_start'].values() if x['useful_t_med'] is not None]
        return (sum(v) / len(v) if v else 99.0), sum(x['no_useful'] for x in d['by_start'].values())

    def select(self, S, parent, names, simplicity):
        p = S[parent]
        pu, pn = self.useful(p)
        pp = self.walk_prog3(p)
        tie = max(1, round(0.1 * p['seq_with_early_balance_fail']))
        ok, why = [], {}
        for n in names:
            d = S[n]
            u, nn = self.useful(d)
            checks = {'useful_t': u <= pu + 0.5, 'no_useful': nn <= pn + 1, 'prog3': self.walk_prog3(d) >= 0.8 * pp, 'completion': d['completed'] >= p['completed'] - 2}
            why[n] = {'checks': checks, 'seq_early_balance_fail': d['seq_with_early_balance_fail'], 'useful_t_mean_med': u, 'no_useful': nn,
                      'walk_prog3_mm': self.walk_prog3(d), 'completed': d['completed']}
            if all(checks.values()):
                ok.append(n)
        best = parent
        for n in sorted(ok, key=lambda n: (S[n]['seq_with_early_balance_fail'], simplicity.get(n, 9))):
            if p['seq_with_early_balance_fail'] - S[n]['seq_with_early_balance_fail'] >= tie:
                best = n
                break
        return best, {'parent': parent, 'parent_seq_early_balance_fail': p['seq_with_early_balance_fail'], 'tie_margin': tie, 'candidates': why,
                      'eligible': ok, 'selected': best}

    # ------------------------------------------------------------------ phases
    def p0(self):
        import common4 as C4
        got = C4.verify_parents()
        pi = {}
        sys.path.insert(0, str(C20.PKG / 'experiments' / 'walk_v13' / 'physical' / 'pi_controller_ism330'))
        from bluebot_deploy.stop import load_actor
        for k, P in C20.PARENTS.items():
            w = C20.PI_WALKERS / P['pi_bundle']
            files = {f.name: C20.sha(f) for f in sorted(w.iterdir()) if f.is_file()}
            pi[P['pi_bundle']] = {'bundle_sha256': load_actor(w).bundle_sha256, 'files': files,
                                  'turn_block': json.loads((w / 'controller.json').read_text()).get('turn')}
        return {'training_components_sha256': got, 'pi_bundles': pi, 'parents': C20.PARENTS, 'seeds': C20.SEEDS, 'stress': C20.STRESS,
                'blends': C20.BLENDS, 'corr': C20.CORR, 'mass_kg': C20.MASS_KG, 'v_cmd': C20.V}

    def p1(self):
        cands = {'P0': {'parent': 't17p50', 'blend': 'B0'}, 'B1': {'parent': 't17p50', 'blend': 'B1'}, 'B2': {'parent': 't17p50', 'blend': 'B2'}}
        S = self.evaluate('dev_frozen', cands, 'DEV', 2)
        best, sel = self.select(S, 'P0', ['B1', 'B2'], SIMPLICITY)
        blend = {'P0': 'B0', 'B1': 'B1', 'B2': 'B2'}[best]
        out = {'selected_name': best, 'selected_blend': blend, 'rule': sel, 'counts': {n: {k: S[n][k] for k in ('completed', 'n_sequences', 'early_balance_fail',
                                                                                                                    'seq_with_early_balance_fail')} for n in S}}
        (C20.RESULTS / 'dev_frozen_selection.json').write_text(C20.dumps(out))
        return out

    def p2(self, blend):
        minutes = (DEADLINE - RESERVE_AFTER_TRAIN_S - time.time()) / 60
        if minutes < 10:
            return {'skipped': f'only {minutes:.1f} min left for training'}
        log = open(self.run / 'train.log', 'a')
        p = subprocess.Popen([PY, str(HERE / 'train20.py'), '--run', str(self.run / 'train'), '--blend', blend, '--minutes', f'{minutes:.1f}', '--envs', '16', '--ckpt-every', '40000'],
                             stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        self.st['train_pid'] = p.pid
        self.save()
        while p.poll() is None:
            time.sleep(30)
            h = C20.load_json(self.run / 'train' / 'train_progress.json', [])
            if h:
                self.st['train_last'] = h[-1]
                self.save()
            if time.time() > DEADLINE - RESERVE_AFTER_TRAIN_S + 300:
                self.say('training over its deadline: terminating the trainer (by its PID)')
                p.terminate()
        rc = p.wait()
        return {'rc': rc, 'minutes_planned': round(minutes, 1), 'blend': blend, 'progress': C20.load_json(self.run / 'train' / 'train_progress.json', []),
                'done': C20.load_json(self.run / 'train' / 'train_done.json', {})}

    def p3(self, blend):
        ck = sorted((self.run / 'train' / 'ckpts').glob('corr_*k.zip'), key=lambda p: int(p.stem.split('_')[1][:-1]))
        fin = self.run / 'train' / 'ckpts' / 'corr_final.zip'
        if not ck and not fin.exists():
            return {'skipped': 'no checkpoints'}
        pick = ck[-3:] + ([fin] if fin.exists() else [])
        cands = {f'L_{p.stem}': {'parent': 't17p50', 'blend': blend, 'corr': str(p)} for p in pick}
        cands['REF'] = {'parent': 't17p50', 'blend': blend}
        S = self.evaluate('dev_ckpts', cands, 'DEV', 2)
        names = [n for n in cands if n != 'REF']
        best, sel = self.select(S, 'REF', names, {})
        if best == 'REF':                                       # no checkpoint beat the blend on DEV: still carry the best-scoring one to FINAL
            best = min(names, key=lambda n: (S[n]['seq_with_early_balance_fail'], -S[n]['completed']))
            sel['note'] = 'no checkpoint passed the rule against the selected blend on DEV; the lowest-count checkpoint is carried to FINAL for the comparison'
        bdir, fdir = self.run / 'best', self.run / 'final'
        bdir.mkdir(exist_ok=True)
        fdir.mkdir(exist_ok=True)
        bsrc = Path(cands[best]['corr'])
        shutil.copy2(bsrc, bdir / bsrc.name)
        fsrc = fin if fin.exists() else ck[-1]
        shutil.copy2(fsrc, fdir / fsrc.name)
        out = {'best': best, 'best_ckpt': str(bdir / bsrc.name), 'best_sha256': C20.sha(bdir / bsrc.name), 'final_ckpt': str(fdir / fsrc.name),
               'final_sha256': C20.sha(fdir / fsrc.name), 'rule': sel}
        (C20.RESULTS / 'dev_ckpt_selection.json').write_text(C20.dumps(out))
        return out

    def p4(self, blend_name, blend, learned):
        cands = {'P0_t17p50': {'parent': 't17p50', 'blend': 'B0'}}
        if blend != 'B0':
            cands[f'{blend_name}_t17p50'] = {'parent': 't17p50', 'blend': blend}
        if learned:
            cands['L_t17p50'] = {'parent': 't17p50', 'blend': blend, 'corr': learned}
        cands['P0_v3late'] = {'parent': 'v3late', 'blend': 'B0'}
        if blend != 'B0':
            cands[f'{blend_name}_v3late'] = {'parent': 'v3late', 'blend': blend}
        if learned:
            cands['L_v3late'] = {'parent': 'v3late', 'blend': blend, 'corr': learned}
        n_seeds = 3
        per = 4 * 2 * 2 * 2 * 2 * n_seeds
        left = DEADLINE - time.time() - 15 * 60
        est = len(cands) * per * 6.5 / WORKERS
        if est > left:
            n_seeds = 2
        S = self.evaluate('final', cands, 'FINAL', n_seeds)
        names = [n for n in cands if n.endswith('t17p50') and n != 'P0_t17p50']
        simp = {f'{blend_name}_t17p50': 1, 'L_t17p50': 3}
        best, sel = self.select(S, 'P0_t17p50', names, simp)
        out = {'recommended': best, 'rule': sel, 'cands': cands, 'seeds': n_seeds}
        (C20.RESULTS / 'final_selection.json').write_text(C20.dumps(out))
        return out

    def p5(self, rec_name, cands):
        import run20
        import clip20
        rows = json.loads((C20.RESULTS / 'final_rows.json').read_text())
        rec = rec_name if rec_name != 'P0_t17p50' else next((n for n in cands if n != 'P0_t17p50' and n.endswith('t17p50')), None)
        if rec is None:
            return {'skipped': 'no candidate'}
        par = {(r['seed'], r['surface'], r['placement'], r['stress'], r['family'], r['order']): r for r in rows if r['name'] == 'P0_t17p50'}
        cnd = {(r['seed'], r['surface'], r['placement'], r['stress'], r['family'], r['order']): r for r in rows if r['name'] == rec}
        keys = [k for k in par if k in cnd]
        # attempts where the parent had an early balance failure and the candidate not (first), then the reverse, then a nominal one
        pick = sorted(keys, key=lambda k: (-(any(C20.is_balance(s.get('stop')) for s in par[k]['starts']) and not any(C20.is_balance(s.get('stop')) for s in cnd[k]['starts'])),
                                           k[3] != 'nominal'))[:2]
        pick += [k for k in keys if k[3] == 'nominal' and k[4] == 'TT' and k not in pick][:1]
        outs = []
        cdir = self.run / 'clips'
        cdir.mkdir(exist_ok=True)
        for k in pick:
            cols = []
            for nm in ('P0_t17p50', rec):
                t = run20.tasks({nm: cands[nm]}, 'FINAL', 0)
                t = {'name': nm, 'parent': cands[nm]['parent'], 'blend': cands[nm].get('blend', 'B0'), 'corr': cands[nm].get('corr'),
                     'turn': C20.PARENTS[cands[nm]['parent']]['turn'], 'profile': C20.PARENTS[cands[nm]['parent']]['profile'],
                     'v_turn': C20.PARENTS[cands[nm]['parent']]['v_turn'], 'stop': 'S17', 'seed': k[0], 'placement': k[2],
                     'grip': dict(C20.SURFACES)[k[1]], 'surface': k[1], 'stress': k[3], 'family': k[4], 'order': k[5],
                     'seq': run20.family_seq(k[4], +1 if k[5] == 'LR' else -1, float(__import__('numpy').random.default_rng([k[0], 2020]).uniform(4.0, 7.0))),
                     'set': 'FINAL', 'capture': True, 'keep_trace': True}
                cols.append((nm, run20.run_sequence(t)))
            labels = ['initial', 'restart' if k[4] == 'PRES' else 'turn_L' if k[5] == 'LR' else 'turn_R',
                      ('turn_L' if k[5] == 'LR' else 'turn_R') if k[4] == 'PRES' else ('turn_R_after_turn' if k[5] == 'LR' else 'turn_L_after_turn'), 'walk_after_turn']
            name = f"start_{k[4]}_{k[5]}_{k[3]}_{k[1]}_{k[2]}_s{k[0]}.mp4"
            clip20.make_start_clip(cols, labels, cdir / name)
            outs.append({'clip': str(cdir / name), 'attempt': list(k), 'labels': labels,
                         'outcomes': {nm: {'completed': r['completed'], 'first_fail': r['first_fail'],
                                           'starts': [{x: s.get(x) for x in ('label', 'stop', 'stop_t', 'pitch_max', 'rate_max')} for s in r['starts']]} for nm, r in cols}})
        return {'clips': outs, 'candidate': rec}

    def main(self):
        try:
            out0 = self.phase('P0_preflight', self.p0)
            o1 = self.phase('P1_frozen_dev', self.p1)
            blend = o1['selected_blend']
            o2 = self.phase('P2_train', lambda: self.p2(blend))
            o3 = self.phase('P3_ckpt_dev', lambda: self.p3(blend))
            learned = o3.get('best_ckpt') if isinstance(o3, dict) else None
            o4 = self.phase('P4_final', lambda: self.p4(o1['selected_name'], blend, learned))
            self.phase('P5_clips', lambda: self.p5(o4['recommended'], o4['cands']))
            self.phase('P6_report', lambda: __import__('report20').build(self.run))
            self.say('ALL DONE')
            del out0, o2
        except Exception:                                      # noqa: BLE001
            self.say('ERROR: ' + traceback.format_exc()[-1500:])
            raise


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    a = ap.parse_args()
    Sup(a.run).main()
