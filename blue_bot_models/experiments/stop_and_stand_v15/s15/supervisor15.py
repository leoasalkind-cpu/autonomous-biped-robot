#!/usr/bin/env python3
"""Stop and Stand V15 detached supervisor (SIMULATION ONLY; reused from V13 / V14). Safe to run twice (PID lock).

    cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && bash experiments/stop_and_stand_v15/run_s15.sh <RUN_ID>

Stages: WAIT for V14 (both lanes DONE.json + their selected checkpoints written and loadable; a lane that ends flagged / without a
checkpoint is reported missing and its V15 run is skipped) -> parents (path + sha256 of all five recorded in parents.json) -> preflight
(smoke: parity + one stop episode per parent) -> benchmark (no monitor) -> budget (4M per run, chunks of 2M) -> training (five independent
runs, <= 3 at once, 2 while the V14 supervisor is still alive) -> held-out evaluation + videos + gallery -> summary. 08:00 status of V14 and
V15 -> <run>/STATUS_0800.md. Keeps the Mac awake (caffeinate -w), across the wait for V14.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common15 as C15  # noqa: E402
C13 = C15
C14 = C15.C14

PY = str(C13.PKG / '.venv' / 'bin' / 'python')
V15 = C15.HERE
STALL_MIN = 25
MAX_JOBS = 3
MAX_REPAIRS = 2
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')


def log(msg):
    print(f"[V15 supervisor {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


class Sup:
    def __init__(self, run, deadline_h, budget_max):
        self.run = run
        self.root = C13.RUNS / run
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / 'logs').mkdir(exist_ok=True)
        (self.root / 'failures').mkdir(exist_ok=True)
        self.sf = self.root / 'supervisor_state.json'
        self.st = json.loads(self.sf.read_text()) if self.sf.exists() else {'attempts': {}, 'flagged': {}, 'repairs': [], 'events': [], 'stage': 'start',
                                                                             'started': time.strftime('%Y-%m-%dT%H:%M:%S')}
        self.deadline_h, self.budget_max = deadline_h, budget_max
        self.jobs = {}

    def save(self):
        self.sf.write_text(json.dumps(self.st, indent=1, default=str) + '\n')
        self.status()

    def stage(self, s):
        self.st['stage'] = s
        self.st['events'].append({'t': time.strftime('%H:%M:%S'), 'stage': s})
        log(f'STAGE {s}')
        self.save()

    def event(self, msg):
        self.st['events'].append({'t': time.strftime('%H:%M:%S'), 'msg': msg})
        log(msg)
        self.save()

    # ------------------------------------------------------------------ stages
    def names(self):
        p = self.root / 'parents.json'
        if not p.exists():
            return []
        P = json.loads(p.read_text())
        return [n for n in C15.load_config()['order'] if n in P and not P[n].get('missing')]

    def v14_alive(self):
        f = C15.PKG / 'experiments' / 'walk_v14' / 'runs' / 'v14_20261204' / 'supervisor.pid'
        try:
            os.kill(int(f.read_text().strip()), 0)
            return True
        except Exception:                                   # noqa: BLE001
            return False

    def wait_v14(self):
        """until both V14 lanes are finished and their selected checkpoints are written and loadable (or V14 has ended without them)."""
        cfg = C15.load_config()
        if (self.root / 'parents.json').exists():
            return json.loads((self.root / 'parents.json').read_text())
        self.stage('waiting for V14 (both lanes finished + selected checkpoints written and loadable)')
        v14root = C15.PKG / 'experiments' / 'walk_v14' / 'runs' / 'v14_20261204'
        last = 0
        while True:
            res = {n: C15.resolve_parent(cfg, n) for n in cfg['order']}
            pending = [n for n, r in res.items() if r.get('missing') and 'no DONE.json' in r['missing']]
            alive = self.v14_alive()
            if not pending:
                bad = [n for n, r in res.items() if not r.get('missing') and not C15.loadable(r['stem'])]
                if not bad:
                    return res
                if time.time() - last > 600:
                    self.event(f'V14 checkpoints written but not yet loadable: {bad}; waiting')
                    last = time.time()
            elif not alive:
                st = json.loads((v14root / 'status.json').read_text()) if (v14root / 'status.json').exists() else {}
                if 'finished' in st.get('stage', '') or 'STOPPED' in st.get('stage', ''):
                    for n in pending:
                        res[n] = {'missing': res[n]['missing'] + ' and the V14 supervisor has ended: that V14 lane failed / is incomplete'}
                    return res
            if time.time() - last > 1800:
                st = json.loads((v14root / 'status.json').read_text()) if (v14root / 'status.json').exists() else {}
                self.event(f"waiting for V14: stage '{st.get('stage')}', {st.get('total_steps', 0):,} / {st.get('total_budget', 0):,} steps; V14 supervisor "
                           f"{'alive' if alive else 'NOT alive'}")
                last = time.time()
            self.status_0800()
            self.save()
            time.sleep(60)

    def parents(self, res):
        pf = self.root / 'parents.json'
        if pf.exists():
            return json.loads(pf.read_text())
        for n, r in res.items():
            if not r.get('missing'):
                r['verified_sha256'] = C15.sha(str(C15.PKG / r['stem']) + '.zip')
                r['verified_at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
                if r['verified_sha256'] != r['zip_sha256']:
                    r['missing'] = f"sha256 mismatch {r['verified_sha256']} != {r['zip_sha256']}"
        pf.write_text(json.dumps(res, indent=1, default=float) + '\n')
        miss = {n: r['missing'] for n, r in res.items() if r.get('missing')}
        self.event('parents recorded (path + sha256) in parents.json' + (f'; MISSING (runs skipped): {miss}' if miss else '; all five present'))
        return res

    def preflight(self):
        pf = self.root / 'preflight.json'
        if pf.exists() and json.loads(pf.read_text()).get('ok'):
            return True
        self.stage('preflight (parity + one stop episode per parent)')
        P = json.loads((self.root / 'parents.json').read_text())
        out = {'checks': {}}
        for n in self.names():
            r = subprocess.run([PY, str(C15.EXP / 'tests' / 'smoke_env.py'), P[n]['stem']], cwd=C13.PKG, env=ENV, capture_output=True, text=True, timeout=1800)
            lines = [json.loads(x) for x in r.stdout.splitlines() if x.startswith('{')]
            par = next((x['parity_no_stop'] for x in lines if 'parity_no_stop' in x), None)
            ok = bool(par and par['ok']) and len(lines) == 3
            out['checks'][n] = {'ok': ok, 'parity': par, 'stop_episodes': [x for x in lines if 'parity_no_stop' not in x], 'stderr_tail': r.stderr[-800:] if not ok else ''}
            self.event(f"preflight {n}: {'PASS' if ok else 'FAIL'} (parity {par})")
        out['ok'] = all(c['ok'] for c in out['checks'].values())
        pf.write_text(json.dumps(out, indent=1, default=float) + '\n')
        return out['ok']

    def status_0800(self):
        at = self.st.get('status_at')
        if not at or self.st.get('status_0800_done') or time.time() < at:
            return
        L = [f"# 08:00 status ({time.strftime('%Y-%m-%d %H:%M')})", '', '## V14']
        r = subprocess.run([PY, str(C15.PKG / 'experiments' / 'walk_v14' / 'v14' / 'progress14.py'), '--run', 'v14_20261204'], cwd=C13.PKG, env=ENV, capture_output=True, text=True)
        L += ['```', r.stdout.strip() or r.stderr.strip()[-1500:], '```', '', '## V15', f"stage: {self.st['stage']}"]
        for n in self.names():
            d = self.root / n
            st = json.loads((d / 's15_state.json').read_text()) if (d / 's15_state.json').exists() else {}
            L.append(f"- {n}: {st.get('steps', 0):,} steps, best {(st.get('best') or {}).get('checkpoint')}")
        if not self.names():
            L.append('- V15 has not started: it waits for both V14 lanes to finish (by design).')
        (self.root / 'STATUS_0800.md').write_text('\n'.join(L) + '\n')
        self.st['status_0800_done'] = True
        self.event(f"08:00 status written to {(self.root / 'STATUS_0800.md').relative_to(C13.PKG)}")

    def benchmark(self):
        bf = self.root / 'budget.json'
        if bf.exists():
            return json.loads(bf.read_text())
        self.stage('benchmark (3 runs in parallel, no monitor, ~4 min)')
        broot = C15.RUNS / f'_bench_{time.strftime("%Y%m%d_%H%M%S")}'
        broot.mkdir(parents=True)
        shutil.copy(C15.CONFIG, broot / 'config_used.json')
        shutil.copy(self.root / 'parents.json', broot / 'parents.json')
        (broot / 'budget.json').write_text(json.dumps({'steps': 65536}) + '\n')
        names = self.names()[:3]
        ps = [subprocess.Popen([PY, str(V15 / 'train15.py'), '--run', broot.name, '--name', n, '--no-monitor'], cwd=C13.PKG, env=ENV,
                               stdout=open(broot / f'{n}.log', 'w'), stderr=subprocess.STDOUT) for n in names]
        for p in ps:
            p.wait()
        rates = [json.loads((broot / n / 'BENCH.json').read_text())['steps_per_s'] for n in names if (broot / n / 'BENCH.json').exists()]
        cfg = C15.load_config()
        T = cfg['train']
        bench = float(min(rates)) if rates else 500.0
        plan = 0.85 * bench
        lanes = MAX_JOBS if bench >= 300 else 2
        steps, chunk = int(T['budget_steps']), int(T['chunk_steps'])
        n = len(self.names())
        waves = -(-n // lanes)
        B = {'steps': steps, 'chunk_steps': chunk, 'bench_steps_per_s_per_lane': rates, 'planning_steps_per_s_per_lane': plan, 'lanes': lanes, 'runs': n,
             'eta_training_h': waves * steps / plan / 3600, 'eta_training_end': time.strftime('%Y-%m-%d %H:%M', time.localtime(time.time() + waves * steps / plan)),
             'built': time.strftime('%Y-%m-%dT%H:%M:%S'), '_doc': '4M additional steps per model (first-pass comparison budget), identical for every run'}
        bf.write_text(json.dumps(B, indent=1) + '\n')
        self.max_jobs = lanes
        self.event(f"budget {steps:,} steps per run (chunks of {chunk:,}); benchmark {['%.0f' % r for r in rates]} steps/s per lane; {lanes} lanes; "
                   f"training ETA {B['eta_training_h']:.1f} h (~{B['eta_training_end']})")
        return B

    def freeze(self):
        if (self.root / 'config_used.json').exists():
            return
        shutil.copy(C13.CONFIG, self.root / 'config_used.json')
        self.event('frozen into the run: config15.json (success rules, reward, command distribution, budget)')

    # ------------------------------------------------------------------ queue
    def items(self):
        b = json.loads((self.root / 'budget.json').read_text())
        cs, S = int(b['chunk_steps']), int(b['steps'])
        ends = list(range(cs, S, cs)) + [S]
        return [(n, e) for e in ends for n in self.names()], S

    def complete(self, n, u, S):
        d = self.root / n
        return (d / 'DONE.json').exists() or (u < S and (d / f'CHUNK_{u // 1000}k.json').exists())

    def next_item(self):
        its, S = self.items()
        busy = {n for n, _ in self.jobs.values()}
        for n, u in its:
            if n in busy or n in self.st['flagged'] or self.complete(n, u, S):
                continue
            prev = [x for x in its if x[0] == n and x[1] < u]
            if prev and not self.complete(n, prev[-1][1], S):
                continue
            return n, u
        return None

    def launch(self, n, u):
        lf = self.root / 'logs' / f'{n}.log'
        fh = open(lf, 'a')
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} supervisor launch {n} -> {u} =====\n")
        fh.flush()
        p = subprocess.Popen([PY, str(V15 / 'train15.py'), '--run', self.run, '--name', n, '--until', str(u)], cwd=C13.PKG, env=ENV, stdout=fh, stderr=subprocess.STDOUT,
                             start_new_session=True)
        self.jobs[p.pid] = (n, u)
        self.st.setdefault('pids', {})[n] = p.pid
        self._p = getattr(self, '_p', {})
        self._p[p.pid] = (p, lf, time.time(), lf.stat().st_size)
        self.event(f'launch {n} -> {u:,} steps (pid {p.pid})')

    def tail(self, lf, k=60):
        try:
            return '\n'.join(lf.read_text(errors='ignore').splitlines()[-k:])
        except Exception:                                   # noqa: BLE001
            return ''

    def failed(self, n, u, why, lf):
        key = f'{n}@{u}'
        a = self.st['attempts'].get(key, 0) + 1
        self.st['attempts'][key] = a
        tb = self.tail(lf, 80)
        ff = self.root / 'failures' / f'{n}_{u // 1000}k_attempt{a}.txt'
        ff.write_text(f'{why}\n\n{tb}\n')
        self.event(f'FAILURE {n} -> {u:,} ({why}); attempt {a}; traceback + log tail -> {ff.relative_to(C13.PKG)}')
        if a == 1:
            self.event(f'{n}: one local retry from its latest valid checkpoint')
            return
        if a == 2 and len(self.st['repairs']) < MAX_REPAIRS and 'Traceback' in tb and shutil.which('claude'):
            if self.repair(n, u, tb):
                return
        self.st['flagged'][n] = {'at_chunk': u, 'why': why, 'attempts': a, 'failure_files': sorted(p.name for p in (self.root / 'failures').glob(f'{n}_*'))}
        self.event(f'{n} FLAGGED for the morning; queue continues')

    def repair(self, n, u, tb):
        k = len(self.st['repairs']) + 1
        self.stage(f'Claude repair session {k}/{MAX_REPAIRS} for {n}')
        prompt = (f'You are repairing the BlueBot Stop and Stand V15 SIMULATION training code (experiments/stop_and_stand_v15/s15/*.py) after run {n} crashed twice at its chunk ending {u} steps. '
                  'Rules: simulation only; edit ONLY files under experiments/stop_and_stand_v15/s15/; never edit or delete anything under experiments/walk_v14, walk_v13 or earlier, '
                  'never touch checkpoints, never change config15.json values, success rules, reward definitions, budgets, hardware limits or protective stops; make the smallest code fix. '
                  'Do not start training. When done, reply with one line: FIXED <what> or NOT FIXED <why>.\n\nTraceback / log tail:\n' + tb[-6000:])
        try:
            r = subprocess.run(['claude', '-p', prompt, '--permission-mode', 'acceptEdits'], cwd=C13.PKG, capture_output=True, text=True, timeout=1800)
            out = (r.stdout or '') + (r.stderr or '')
        except Exception as ex:                             # noqa: BLE001
            out = f'repair session failed to run: {ex}'
        rec = {'n': k, 'run': n, 'chunk': u, 'at': time.strftime('%H:%M:%S'), 'reply': out[-2000:]}
        ok = 'FIXED' in out and 'NOT FIXED' not in out
        if ok:
            sroot = C13.RUNS / f'_smoke_{n}_{time.strftime("%H%M%S")}'
            sroot.mkdir(parents=True)
            shutil.copy(self.root / 'config_used.json', sroot / 'config_used.json')
            shutil.copy(self.root / 'parents.json', sroot / 'parents.json')
            (sroot / 'budget.json').write_text(json.dumps({'steps': 8192}) + '\n')
            s = subprocess.run([PY, str(V15 / 'train15.py'), '--run', sroot.name, '--name', n, '--monitor-every', '8192', '--monitor-seeds', '1', '--n-envs', '4', '--workers', '2'],
                               cwd=C13.PKG, env=ENV, capture_output=True, text=True, timeout=1800)
            ok = (sroot / n / 'DONE.json').exists()
            rec['smoke'] = {'ok': ok, 'dir': sroot.name, 'tail': (s.stdout + s.stderr)[-1500:]}
        rec['ok'] = ok
        self.st['repairs'].append(rec)
        self.event(f"repair session {k}: {'fix smoke-tested OK -> requeued' if ok else 'unsuccessful'}")
        if ok:
            self.st['attempts'][f'{n}@{u}'] = 1                 # one more try after a verified fix
        self.stage('training')
        return ok

    def poll(self):
        _, S = self.items()
        for pid in list(self.jobs):
            p, lf, t_last, sz = self._p[pid]
            n, u = self.jobs[pid]
            rc = p.poll()
            now = time.time()
            size = lf.stat().st_size if lf.exists() else 0
            ef = self.root / n / 'episodes_train.csv'                 # training progress also counts as activity (monitors can be > STALL_MIN apart)
            size += ef.stat().st_size if ef.exists() else 0
            if size != sz:
                self._p[pid] = (p, lf, now, size)
                t_last = now
            if rc is None and now - t_last > STALL_MIN * 60:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                    time.sleep(20)
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:                           # noqa: BLE001
                    pass
                p.wait()
                del self.jobs[pid]
                self.failed(n, u, f'stalled: no log output for {STALL_MIN} min (killed)', lf)
                continue
            if rc is None:
                continue
            del self.jobs[pid]
            if self.complete(n, u, S):
                self.event(f'{n} -> {u:,} complete (exit {rc})')
            else:
                self.failed(n, u, f'exit code {rc} before the chunk completed', lf)

    def progress(self):
        out = {}
        for n in self.names():
            d = self.root / n
            st = json.loads((d / 's15_state.json').read_text()) if (d / 's15_state.json').exists() else {}
            steps = st.get('steps', 0)
            lf = self.root / 'logs' / f'{n}.log'
            if lf.exists():
                for x in reversed(lf.read_text(errors='ignore').splitlines()[-400:]):
                    if x.startswith('|') and 'total_timesteps' in x:
                        try:
                            steps = max(steps, int(x.split('|')[2].strip()))
                        except ValueError:
                            pass
                        break
            out[n] = {'steps': steps, 'done': (d / 'DONE.json').exists(), 'running': n in {m for m, _ in self.jobs.values()}, 'flagged': n in self.st['flagged'],
                      'best': (st.get('best') or {}).get('checkpoint'), 'last_monitor': (st.get('checkpoints') or [{}])[-1].get('checkpoint')}
        return out

    def status(self):
        try:
            b = json.loads((self.root / 'budget.json').read_text()) if (self.root / 'budget.json').exists() else None
            pr = self.progress() if b else {}
            tot = sum(v['steps'] for v in pr.values())
            s = {'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'supervisor_pid': os.getpid(), 'stage': self.st['stage'], 'budget_per_run': b and b['steps'],
                 'total_steps': tot, 'total_budget': b and b['steps'] * len(self.names()), 'running': {n: u for n, u in self.jobs.values()}, 'runs': pr,
                 'flagged': self.st['flagged'], 'repairs_used': len(self.st['repairs']), 'events_tail': self.st['events'][-12:]}
            if b and tot > 0 and self.st.get('train_t0'):
                el = time.time() - self.st['train_t0']
                done0 = self.st.get('train_steps0', 0)
                rate = max(tot - done0, 1) / max(el, 1)
                s['eta_training_end'] = time.strftime('%H:%M', time.localtime(time.time() + (s['total_budget'] - tot) / rate))
                s['eta_gallery'] = time.strftime('%H:%M', time.localtime(time.time() + (s['total_budget'] - tot) / rate + 0.5 * 3600))
                s['aggregate_steps_per_s'] = rate
            (self.root / 'status.json').write_text(json.dumps(s, indent=1, default=str) + '\n')
        except Exception as ex:                             # noqa: BLE001
            log(f'status error {ex}')

    def train(self):
        self.stage('training')
        if not self.st.get('train_t0'):
            self.st['train_t0'] = time.time()
            self.st['train_steps0'] = sum(v['steps'] for v in self.progress().values())
        last = 0
        while True:
            self.poll()
            cap = getattr(self, 'max_jobs', MAX_JOBS)
            cap = min(cap, json.loads((self.root / 'budget.json').read_text()).get('lanes', cap))
            if self.v14_alive():
                cap = min(cap, C15.load_config()['train']['lanes_while_v14_alive'])
            while len(self.jobs) < cap:
                it = self.next_item()
                if it is None:
                    break
                self.launch(*it)
                time.sleep(20)
            if not self.jobs and self.next_item() is None:
                break
            self.status_0800()
            self.gallery_tick()
            if time.time() - last > 30:
                self.save()
                last = time.time()
            time.sleep(10)
        self.event(f"training queue finished; flagged: {list(self.st['flagged']) or 'none'}")

    def gallery_tick(self):
        """build / refresh the local gallery in the background whenever another V15 run has finished (results as they become available)."""
        sp = getattr(self, '_gal', None)
        if sp is not None:
            if sp.poll() is None:
                return
            self._gal = None
            self.event(f"partial gallery {'built' if sp.returncode == 0 else 'FAILED (exit %d)' % sp.returncode} for {self.st.get('gallery_runs')}")
        done = sorted(n for n in self.names() if (self.root / n / 'DONE.json').exists())
        if not done or done == self.st.get('gallery_runs'):
            return
        self.st['gallery_runs'] = done
        lf = self.root / 'logs' / 'gallery_partial.log'
        self._gal = subprocess.Popen([PY, str(V15 / 'final15.py'), '--run', self.run, '--mode', 'partial'], cwd=C13.PKG, env=ENV, stdout=open(lf, 'a'),
                                     stderr=subprocess.STDOUT, start_new_session=True)
        self.event(f'partial gallery started for {done} (pid {self._gal.pid})')

    def final(self):
        if getattr(self, '_gal', None) is not None:
            self._gal.wait()
        self.stage('held-out final + videos + gallery')
        lf = self.root / 'logs' / 'final.log'
        for k in (1, 2):
            r = subprocess.run([PY, str(V15 / 'final15.py'), '--run', self.run, '--mode', 'final'], cwd=C13.PKG, env=ENV, stdout=open(lf, 'a'), stderr=subprocess.STDOUT)
            if r.returncode == 0:
                break
            self.event(f'final attempt {k} failed (exit {r.returncode}); log {lf.relative_to(C13.PKG)}')
        ok = (self.root / 'gallery' / 'index.html').exists()
        self.st['integrity_after'] = self.parents_intact()
        self.write_summary(ok)
        self.stage('finished' if ok else 'finished WITHOUT gallery (see logs/final.log)')

    def parents_intact(self):
        pf = self.root / 'parents.json'
        if not pf.exists():
            return 'parents not yet recorded'
        P = json.loads(pf.read_text())
        bad = [n for n, r in P.items() if not r.get('missing') and C15.sha(str(C15.PKG / r['stem']) + '.zip') != r['zip_sha256']]
        return 'all recorded parent checkpoints unchanged' if not bad else f'PARENT CHANGED: {bad}'

    def write_summary(self, gallery_ok):
        pr = self.progress()
        L = ['# Stop and Stand V15 batch summary', '', f"Run `{self.run}`; supervisor started {self.st['started']}; finished {time.strftime('%Y-%m-%d %H:%M')}.", '',
             f"Gallery: `{(self.root / 'gallery' / 'index.html')}`" + ('' if gallery_ok else ' (NOT BUILT - see logs/final.log)'), '',
             f"Open: `open {self.root / 'gallery' / 'index.html'}`", '', '## Runs', '']
        for n, v in pr.items():
            L.append(f"- {n}: {v['steps']:,} steps, {'done' if v['done'] else 'FLAGGED' if v['flagged'] else 'incomplete'}, DEV-best {v['best']}, last monitor {v['last_monitor']}")
        L += ['', '## Failures and repairs', '']
        fl = sorted(p.name for p in (self.root / 'failures').glob('*.txt'))
        L += [f'- failure record: failures/{f}' for f in fl] or ['- no failures']
        L += [f"- flagged {k}: {v}" for k, v in self.st['flagged'].items()]
        L += [f"- Claude repair session {r['n']} for {r['run']}: {'OK' if r.get('ok') else 'unsuccessful'}" for r in self.st['repairs']] or ['- no Claude repair sessions used']
        L += ['', f"Integrity after the batch: {self.st.get('integrity_after', '-')}"]
        (self.root / 'SUMMARY.md').write_text('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--deadline', default=None, help='YYYY-mm-dd HH:MM local time for the gallery (default: start + 8 h, kept across restarts)')
    ap.add_argument('--budget-max', type=int, default=4_000_000)
    ap.add_argument('--status-at', default=None, help='YYYY-mm-dd HH:MM local time for the V14 + V15 status file')
    a = ap.parse_args()
    root = C13.RUNS / a.run
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'supervisor.pid'
    if lock.exists():
        try:
            old = int(lock.read_text().strip())
            os.kill(old, 0)
            print(f'[V15 supervisor] already running as pid {old} - nothing started (safe to rerun)', flush=True)
            return
        except (ProcessLookupError, ValueError):
            pass
    lock.write_text(f'{os.getpid()}\n')
    caf = subprocess.Popen(['caffeinate', '-i', '-m', '-s', '-w', str(os.getpid())])
    s = Sup(a.run, None, a.budget_max)
    dl = s.st.get('deadline') or (time.mktime(time.strptime(a.deadline, '%Y-%m-%d %H:%M')) if a.deadline else time.time() + 24 * 3600)
    if a.status_at and not s.st.get('status_at'):
        s.st['status_at'] = time.mktime(time.strptime(a.status_at, '%Y-%m-%d %H:%M'))
    s.st['deadline'] = dl
    s.deadline = dl
    s.event(f"supervisor pid {os.getpid()} (caffeinate pid {caf.pid}); deadline {time.strftime('%Y-%m-%d %H:%M', time.localtime(dl))}")
    try:
        res = s.wait_v14()
        s.parents(res)
        if not s.names():
            s.stage('STOPPED: no V15 parent available')
            return
        s.freeze()
        if not s.preflight():
            s.stage('STOPPED: preflight did not pass (preflight.json)')
            return
        s.benchmark()
        s.train()
        s.final()
    finally:
        s.save()
        try:
            lock.unlink()
        except FileNotFoundError:
            pass
        caf.terminate()


if __name__ == '__main__':
    main()
