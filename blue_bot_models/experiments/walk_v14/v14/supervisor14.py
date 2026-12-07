#!/usr/bin/env python3
"""V14 detached supervisor (SIMULATION ONLY; reused from V13). Safe to run twice: a second copy sees the live PID lock and exits.

    cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && bash experiments/walk_v14/run_v14.sh <RUN_ID>

Stages: preflight (must have passed; rerun once if missing) -> benchmark (2 lanes, no monitor) -> budget (30M per lane, chunks of 5M; ETA from
the benchmark) -> freeze -> training (both lanes in parallel, <= 2 jobs) with the MORNING SNAPSHOT (--snapshot-at, run alongside training
from the best available checkpoints) -> held-out final + videos + gallery -> integrity check -> summary. Keeps the Mac awake (caffeinate -w).
Failures per job: crash or stall (no log growth for STALL_MIN minutes) -> traceback + log tail saved in failures/, latest valid checkpoint kept,
slot freed; ONE local retry from the latest valid checkpoint; a second failure -> on-demand Claude repair (at most 2 sessions for the whole
batch) + smoke test, then one more try; otherwise the run is flagged for the morning and the queue continues.
Status: runs/<RUN_ID>/status.json (updated every 30 s) and progress13.py.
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
import common14 as C14  # noqa: E402
C13 = C14

PY = str(C13.PKG / '.venv' / 'bin' / 'python')
V14 = C14.HERE
STALL_MIN = 25
MAX_JOBS = 2
MAX_REPAIRS = 2
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')


def log(msg):
    print(f"[V14 supervisor {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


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
    def preflight(self):
        pf = C13.RESULTS / 'preflight.json'
        if pf.exists() and json.loads(pf.read_text()).get('ok'):
            return True
        self.stage('preflight')
        r = subprocess.run([PY, str(V14 / 'preflight14.py')], cwd=C13.PKG, env=ENV, capture_output=True, text=True)
        (self.root / 'logs' / 'preflight.log').write_text(r.stdout + r.stderr)
        return pf.exists() and json.loads(pf.read_text()).get('ok')

    def benchmark(self):
        bf = C13.RESULTS / 'budget.json'
        if bf.exists():
            return json.loads(bf.read_text())
        self.stage('benchmark (2 lanes in parallel, no monitor, ~4 min)')
        broot = C13.RUNS / f'_bench_{time.strftime("%Y%m%d_%H%M%S")}'
        broot.mkdir(parents=True)
        shutil.copy(C13.CONFIG, broot / 'config_used.json')
        shutil.copy(C13.RESULTS / 'calibration.json', broot / 'calibration.json')
        (broot / 'budget.json').write_text(json.dumps({'steps': 98304}) + '\n')
        ps = [subprocess.Popen([PY, str(V14 / 'train14.py'), '--run', broot.name, '--name', n, '--no-monitor'], cwd=C13.PKG, env=ENV,
                               stdout=open(broot / f'{n}.log', 'w'), stderr=subprocess.STDOUT) for n in C14.LANES]
        for p in ps:
            p.wait()
        rates = [json.loads((broot / n / 'BENCH.json').read_text())['steps_per_s'] for n in C14.LANES if (broot / n / 'BENCH.json').exists()]
        cfg = C13.load_config()
        T = cfg['train']
        bench = float(min(rates)) if rates else 600.0
        plan = 0.90 * bench                                   # monitors (every 2M: ~80 DEV episodes) and start-up cost ~10 %
        steps, chunk = int(T['budget_steps']), int(T['chunk_steps'])
        B = {'steps': steps, 'chunk_steps': chunk, 'bench_steps_per_s_per_lane': rates, 'planning_steps_per_s_per_lane': plan, 'lanes': MAX_JOBS,
             'eta_training_h': steps / plan / 3600, 'eta_training_end': time.strftime('%Y-%m-%d %H:%M', time.localtime(time.time() + steps / plan)),
             'built': time.strftime('%Y-%m-%dT%H:%M:%S'), '_doc': '30M steps per lane (7.5x the V13 per-walker budget), both lanes in parallel; training may run past the morning'}
        bf.write_text(json.dumps(B, indent=1) + '\n')
        self.event(f"budget {steps:,} steps per lane (chunks of {chunk:,}); benchmark {['%.0f' % r for r in rates]} steps/s per lane; planning {plan:.0f}; "
                   f"training ETA {B['eta_training_h']:.1f} h (~{B['eta_training_end']})")
        return B

    def freeze(self):
        if (self.root / 'config_used.json').exists():
            return
        for f in ('calibration.json', 'push_probe.json', 'servo_delay.json', 'feasibility75.json', 'preflight.json', 'budget.json'):
            shutil.copy(C13.RESULTS / f, self.root / f)
        shutil.copy(C13.CONFIG, self.root / 'config_used.json')
        self.event('frozen into the run: config, calibration (parents, reference clearance, disturbance sizes), servo delay check, preflight, budget')

    # ------------------------------------------------------------------ queue
    def items(self):
        b = json.loads((self.root / 'budget.json').read_text())
        cs, S = int(b['chunk_steps']), int(b['steps'])
        ends = list(range(cs, S, cs)) + [S]
        return [(n, e) for e in ends for n in C14.LANES], S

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
        p = subprocess.Popen([PY, str(V14 / 'train14.py'), '--run', self.run, '--name', n, '--until', str(u)], cwd=C13.PKG, env=ENV, stdout=fh, stderr=subprocess.STDOUT,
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
        prompt = (f'You are repairing the BlueBot Walk V14 SIMULATION training code (experiments/walk_v14/v14/*.py) after lane {n} crashed twice at its chunk ending {u} steps. '
                  'Rules: simulation only; edit ONLY files under experiments/walk_v14/v14/; never edit or delete anything under experiments/walk_v13 or earlier, '
                  'never touch checkpoints, never change config14.json values, reward definitions, budgets, hardware limits or stop conditions; make the smallest code fix. '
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
            shutil.copy(self.root / 'calibration.json', sroot / 'calibration.json')
            (sroot / 'budget.json').write_text(json.dumps({'steps': 8192}) + '\n')
            s = subprocess.run([PY, str(V14 / 'train14.py'), '--run', sroot.name, '--name', n, '--monitor-every', '8192', '--monitor-seeds', '1', '--n-envs', '4', '--workers', '2'],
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
        for n in C14.LANES:
            d = self.root / n
            st = json.loads((d / 'v14_state.json').read_text()) if (d / 'v14_state.json').exists() else {}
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
                 'total_steps': tot, 'total_budget': b and b['steps'] * len(C14.LANES), 'running': {n: u for n, u in self.jobs.values()}, 'runs': pr,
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
            while len(self.jobs) < MAX_JOBS:
                it = self.next_item()
                if it is None:
                    break
                self.launch(*it)
                time.sleep(20)
            if not self.jobs and self.next_item() is None:
                break
            self.snapshot_tick()
            if time.time() - last > 30:
                self.save()
                last = time.time()
            time.sleep(10)
        self.event(f"training queue finished; flagged: {list(self.st['flagged']) or 'none'}")

    def snapshot_tick(self):
        """the morning snapshot: once, at --snapshot-at, from the best available checkpoints, alongside training (not a training job)."""
        at = self.st.get('snapshot_at')
        sp = getattr(self, '_snap', None)
        if sp is not None:
            if sp.poll() is not None:
                self._snap = None
                ok = sp.returncode == 0
                self.st['snapshot_done'] = True
                self.event(f"morning snapshot {'built' if ok else 'FAILED (exit %d)' % sp.returncode}: {self.st.get('snapshot_dir')}")
            return
        if self.st.get('snapshot_done') or not at or time.time() < at:
            return
        lf = self.root / 'logs' / 'snapshot.log'
        self._snap = subprocess.Popen([PY, str(V14 / 'final14.py'), '--run', self.run, '--mode', 'snapshot'], cwd=C13.PKG, env=ENV, stdout=open(lf, 'a'),
                                      stderr=subprocess.STDOUT, start_new_session=True)
        self.st['snapshot_dir'] = str((self.root / 'snapshot').relative_to(C13.PKG))
        self.event(f'morning snapshot started (pid {self._snap.pid}; log {lf.relative_to(C13.PKG)})')

    def final(self):
        self.stage('held-out final + videos + gallery')
        lf = self.root / 'logs' / 'final.log'
        for k in (1, 2):
            r = subprocess.run([PY, str(V14 / 'final14.py'), '--run', self.run, '--mode', 'final'], cwd=C13.PKG, env=ENV, stdout=open(lf, 'a'), stderr=subprocess.STDOUT)
            if r.returncode == 0:
                break
            self.event(f'final attempt {k} failed (exit {r.returncode}); log {lf.relative_to(C13.PKG)}')
        ok = (self.root / 'gallery' / 'index.html').exists()
        self.st['integrity_after'] = self.parents_intact()
        self.write_summary(ok)
        self.stage('finished' if ok else 'finished WITHOUT gallery (see logs/final.log)')

    def parents_intact(self):
        f = self.root / 'config_used.json'
        cfg = C13.load_config(f if f.exists() else None)
        bad = [ln for ln in C14.LANES if C14.sha(str(C14.parent_stem(cfg, ln)) + '.zip') != cfg['lanes'][ln]['zip_sha256']]
        return 'V13 parent checkpoints unchanged' if not bad else f'PARENT CHANGED: {bad}'

    def write_summary(self, gallery_ok):
        pr = self.progress()
        L = ['# V14 batch summary', '', f"Run `{self.run}`; supervisor started {self.st['started']}; finished {time.strftime('%Y-%m-%d %H:%M')}.", '',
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
    ap.add_argument('--budget-max', type=int, default=30_000_000)
    ap.add_argument('--snapshot-at', default=None, help='YYYY-mm-dd HH:MM local time for the morning snapshot')
    a = ap.parse_args()
    root = C13.RUNS / a.run
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'supervisor.pid'
    if lock.exists():
        try:
            old = int(lock.read_text().strip())
            os.kill(old, 0)
            print(f'[V14 supervisor] already running as pid {old} - nothing started (safe to rerun)', flush=True)
            return
        except (ProcessLookupError, ValueError):
            pass
    lock.write_text(f'{os.getpid()}\n')
    caf = subprocess.Popen(['caffeinate', '-i', '-m', '-s', '-w', str(os.getpid())])
    s = Sup(a.run, None, a.budget_max)
    dl = s.st.get('deadline') or (time.mktime(time.strptime(a.deadline, '%Y-%m-%d %H:%M')) if a.deadline else time.time() + 24 * 3600)
    if a.snapshot_at and not s.st.get('snapshot_at'):
        s.st['snapshot_at'] = time.mktime(time.strptime(a.snapshot_at, '%Y-%m-%d %H:%M'))
    s.st['deadline'] = dl
    s.deadline = dl
    s.event(f"supervisor pid {os.getpid()} (caffeinate pid {caf.pid}); deadline {time.strftime('%Y-%m-%d %H:%M', time.localtime(dl))}")
    try:
        r = subprocess.run([PY, str(C14.PKG / 'experiments' / 'walk_v13' / 'v13' / 'integrity13.py'), 'verify'], cwd=C13.PKG, env=ENV, capture_output=True, text=True)
        s.event(f'pre-run integrity (V12 and earlier): {r.stdout.strip()} | {s.parents_intact()}')
        if r.returncode != 0 or 'CHANGED' in s.parents_intact():
            s.stage('STOPPED: protected-file integrity mismatch before training')
            return
        if not s.preflight():
            s.stage('STOPPED: preflight did not pass (results/preflight.json)')
            return
        s.benchmark()
        s.freeze()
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
