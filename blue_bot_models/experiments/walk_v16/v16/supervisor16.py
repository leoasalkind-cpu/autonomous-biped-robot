#!/usr/bin/env python3
"""V16 detached supervisor (SIMULATION ONLY). Safe to run twice: a second copy sees the live PID lock and exits.

    cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && bash experiments/walk_v16/run_v16.sh <RUN_ID>

Stages: wait for V15 (its supervisor finished with stage 'finished' = training + evaluations + gallery done; any other ending HOLDS V16 until
runs/<RUN_ID>/RELEASE exists) -> preflight (results/preflight.json must pass; run once if missing) -> benchmark (2, 3, 4 lanes in parallel, no monitor:
the lane count with the best aggregate throughput, fewer lanes unless >= 5 % faster) -> freeze -> training: every active lane trains its FIRST 5M block
(identical budget), then lanes are extended in 5M blocks while their best eligible DEV score keeps improving (>= extend_min_gain in the last block), cap
20M per lane; never more jobs than the benchmarked lane count -> held-out final + videos + gallery -> integrity check -> summary.
Keeps the Mac awake (caffeinate -w). Failures per job: crash or stall (no log / training-episode growth for STALL_MIN minutes) -> traceback + log tail in
failures/, latest valid checkpoint kept, slot freed; ONE local retry from the latest valid checkpoint; a second failure -> on-demand Claude repair (at most
2 sessions for the whole batch) + smoke test, then one more try; otherwise the lane is flagged and the queue continues.
Status: runs/<RUN_ID>/status.json (every 30 s) and progress16.py."""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common16 as C16  # noqa: E402

PY = str(C16.PKG / '.venv' / 'bin' / 'python')
V16 = C16.HERE
STALL_MIN = 25
MAX_REPAIRS = 2
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
V15ROOT = C16.PKG / 'experiments' / 'stop_and_stand_v15' / 'runs' / 's15_20261204'


def log(msg):
    print(f"[V16 supervisor {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True


class Sup:
    def __init__(self, run):
        self.run = run
        self.root = C16.RUNS / run
        self.root.mkdir(parents=True, exist_ok=True)
        for d in ('logs', 'failures'):
            (self.root / d).mkdir(exist_ok=True)
        self.sf = self.root / 'supervisor_state.json'
        self.st = json.loads(self.sf.read_text()) if self.sf.exists() else {'attempts': {}, 'flagged': {}, 'repairs': [], 'events': [], 'stage': 'start',
                                                                             'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'lanes': {}}
        self.jobs, self._p = {}, {}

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

    # ------------------------------------------------------------------ V15 handoff
    def v15_state(self):
        st = json.loads((V15ROOT / 'status.json').read_text()) if (V15ROOT / 'status.json').exists() else {}
        lock = V15ROOT / 'supervisor.pid'
        pid = lock.read_text().strip() if lock.exists() else None
        return st, (pid is not None and alive(pid))

    def wait_v15(self):
        if self.st.get('v15_released'):
            return True
        self.stage('waiting for V15 to finish (training + evaluations + gallery)')
        last, held = 0, False
        while True:
            st, live = self.v15_state()
            stage = st.get('stage', '')
            if stage == 'finished' and not live:
                self.st['v15_released'] = {'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'v15_stage': stage}
                self.event('V15 finished successfully (stage finished, supervisor exited) -> V16 starts')
                return True
            if (self.root / 'RELEASE').exists():
                self.st['v15_released'] = {'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'v15_stage': stage, 'manual_release': True}
                self.event(f"manual RELEASE file found (V15 stage '{stage}') -> V16 starts")
                return True
            if not live and stage != 'finished' and not held:
                held = True
                self.stage(f"HOLDING: V15 ended without finishing successfully (stage '{stage}'); create {self.root / 'RELEASE'} to start V16 anyway")
            if time.time() - last > 1800:
                runs = st.get('runs', {})
                self.event(f"waiting for V15: stage '{stage}', {sum(v.get('steps', 0) for v in runs.values()):,} steps; V15 supervisor {'alive' if live else 'NOT alive'}")
                last = time.time()
            self.status()
            time.sleep(60)

    # ------------------------------------------------------------------ preflight / benchmark / freeze
    def preflight(self):
        pf = C16.RESULTS / 'preflight.json'
        if pf.exists() and json.loads(pf.read_text()).get('ok'):
            return True
        self.stage('preflight')
        r = subprocess.run([PY, str(V16 / 'preflight16.py'), '--workers', '6'], cwd=C16.PKG, env=ENV, capture_output=True, text=True)
        (self.root / 'logs' / 'preflight.log').write_text(r.stdout + r.stderr)
        return pf.exists() and json.loads(pf.read_text()).get('ok')

    def benchmark(self):
        bf = self.root / 'budget.json'
        if bf.exists():
            return json.loads(bf.read_text())
        cal = C16.calib()
        cfg = C16.load_config()
        lanes = C16.active_lanes(cfg, cal)
        res = {}
        for k in (2, 3, 4):
            if k > len(lanes):
                break
            self.stage(f'benchmark: {k} lanes in parallel, no monitor (~3 min)')
            broot = C16.RUNS / f'_bench{k}_{time.strftime("%Y%m%d_%H%M%S")}'
            broot.mkdir(parents=True)
            shutil.copy(C16.CONFIG, broot / 'config_used.json')
            shutil.copy(C16.RESULTS / 'calibration.json', broot / 'calibration.json')
            ps = [subprocess.Popen([PY, str(V16 / 'train16.py'), '--run', broot.name, '--name', n, '--until', '81920', '--no-monitor'], cwd=C16.PKG, env=ENV,
                                   stdout=open(broot / f'{n}.log', 'w'), stderr=subprocess.STDOUT) for n in lanes[:k]]
            for p in ps:
                p.wait()
            rates = [json.loads((broot / n / 'BENCH.json').read_text())['steps_per_s'] for n in lanes[:k] if (broot / n / 'BENCH.json').exists()]
            res[k] = {'per_lane': rates, 'aggregate': float(sum(rates)) if len(rates) == k else 0.0}
            self.event(f"benchmark {k} lanes: {['%.0f' % r for r in rates]} steps/s per lane, aggregate {res[k]['aggregate']:.0f}")
            if k > 2 and res[k]['aggregate'] < 1.05 * res[k - 1]['aggregate']:
                break
        best = 2
        for k in sorted(res):
            if res[k]['aggregate'] >= 1.05 * res[best]['aggregate']:
                best = k
        agg = 0.85 * res[best]['aggregate']                         # monitors every 500k (64 DEV episodes) + start-up ~15 %
        T = cfg['train']
        first = len(lanes) * T['first_block_steps']
        B = {'lanes_parallel': best, 'benchmark': res, 'planning_aggregate_steps_per_s': agg, 'active_lanes': lanes, 'first_block_steps': T['first_block_steps'],
             'block_steps': T['block_steps'], 'max_steps_per_lane': T['max_steps_per_lane'],
             'eta_first_blocks_h': first / agg / 3600, 'eta_first_blocks_end': time.strftime('%Y-%m-%d %H:%M', time.localtime(time.time() + first / agg)),
             'eta_worst_case_h': len(lanes) * T['max_steps_per_lane'] / agg / 3600, 'built': time.strftime('%Y-%m-%dT%H:%M:%S')}
        bf.write_text(json.dumps(B, indent=1) + '\n')
        self.event(f"capacity: {best} lanes in parallel ({res[best]['aggregate']:.0f} steps/s aggregate); first 5M blocks for {lanes} ETA {B['eta_first_blocks_h']:.1f} h "
                   f"(~{B['eta_first_blocks_end']}); worst case with every extension {B['eta_worst_case_h']:.1f} h")
        return B

    def freeze(self):
        if (self.root / 'config_used.json').exists():
            return
        for f in ('calibration.json', 'feasibility.json', 'parents_lift.json', 'preflight.json'):
            shutil.copy(C16.RESULTS / f, self.root / f)
        shutil.copy(C16.CONFIG, self.root / 'config_used.json')
        self.event('frozen into the run: config16, calibration (parents measured with the V16 ankle-lift definition), feasibility, preflight, budget')

    # ------------------------------------------------------------------ queue
    def cfg(self):
        return C16.load_config(self.root / 'config_used.json')

    def lanes(self):
        return json.loads((self.root / 'budget.json').read_text())['active_lanes']

    def block_done(self, n, u):
        return (self.root / n / f'BLOCK_{u // 1000}k.json').exists()

    def lane_target(self, n):
        """the step count this lane is currently cleared to train to (first block, then extensions decided here)."""
        L = self.st['lanes'].setdefault(n, {'until': int(self.cfg()['train']['first_block_steps']), 'done': False, 'decisions': []})
        return L

    def decide(self, n):
        """called when a lane completed its current block: extend by one block if its best eligible DEV score improved by >= extend_min_gain."""
        T = self.cfg()['train']
        L = self.lane_target(n)
        u = L['until']
        sf = self.root / n / 'v16_state.json'
        st = json.loads(sf.read_text()) if sf.exists() else {'checkpoints': []}
        E = [c for c in st['checkpoints'] if c['verdict'] == 'ELIGIBLE']
        prev_start = u - T['block_steps'] if u > T['first_block_steps'] else 0
        before = [c['score'] for c in st['checkpoints'] if c['steps'] <= prev_start and (c['verdict'] == 'ELIGIBLE' or c['steps'] == 0)]
        inside = [c['score'] for c in E if prev_start < c['steps'] <= u]
        b0 = max(before) if before else float('-inf')
        b1 = max(inside) if inside else float('-inf')
        gain = b1 - b0
        ppo_stop = (self.root / n / 'PPO_STOP.json').exists()
        ext = (not ppo_stop) and inside and gain >= T['extend_min_gain'] and u + T['block_steps'] <= T['max_steps_per_lane']
        d = {'at': time.strftime('%H:%M:%S'), 'block_end': u, 'best_before': b0 if before else None, 'best_in_block': b1 if inside else None,
             'gain': gain if inside and before else None, 'extend': bool(ext), 'ppo_stop': ppo_stop}
        L['decisions'].append(d)
        if ext:
            L['until'] = u + T['block_steps']
            self.event(f"{n}: block to {u:,} done; best DEV score {b1:.3f} vs {b0:.3f} before (gain {gain:+.3f}) -> EXTEND to {L['until']:,}")
        else:
            L['done'] = True
            from train16 import latest_complete
            fin = latest_complete(self.root / n)
            best = json.loads((self.root / n / 'best.json').read_text()) if (self.root / n / 'best.json').exists() else None
            why = ('PPO health stop' if ppo_stop else 'cap reached' if u + T['block_steps'] > T['max_steps_per_lane'] else
                   'no eligible checkpoint in the block' if not inside else f'gain {gain:+.3f} < {T["extend_min_gain"]}')
            (self.root / n / 'DONE.json').write_text(json.dumps({'lane': n, 'steps': u, 'best': best, 'final': fin.name if fin else None, 'why_stopped': why,
                                                                 'decisions': L['decisions'], 'finished': time.strftime('%Y-%m-%dT%H:%M:%S')}, indent=1, default=float) + '\n')
            self.event(f'{n}: block to {u:,} done -> STOP ({why}); best {best and best["checkpoint"]}, final {fin.name if fin else None}')
        self.save()

    def next_item(self):
        busy = {n for n, _ in self.jobs.values()}
        cands = []
        for n in self.lanes():
            if n in busy or n in self.st['flagged']:
                continue
            L = self.lane_target(n)
            if L['done']:
                continue
            u = L['until']
            if self.block_done(n, u):
                continue
            cands.append((u, self.lanes().index(n), n))
        if not cands:
            return None
        u, _, n = min(cands)                                       # first blocks of every lane before any extension
        return n, u

    def launch(self, n, u):
        lf = self.root / 'logs' / f'{n}.log'
        fh = open(lf, 'a')
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} supervisor launch {n} -> {u} =====\n")
        fh.flush()
        p = subprocess.Popen([PY, str(V16 / 'train16.py'), '--run', self.run, '--name', n, '--until', str(u)], cwd=C16.PKG, env=ENV, stdout=fh, stderr=subprocess.STDOUT,
                             start_new_session=True)
        self.jobs[p.pid] = (n, u)
        ef = self.root / n / 'episodes_train.csv'
        self._p[p.pid] = (p, lf, time.time(), lf.stat().st_size + (ef.stat().st_size if ef.exists() else 0))
        self.event(f'launch {n} -> {u:,} steps (pid {p.pid})')

    def tail(self, lf, k=80):
        try:
            return '\n'.join(lf.read_text(errors='ignore').splitlines()[-k:])
        except Exception:                                   # noqa: BLE001
            return ''

    def failed(self, n, u, why, lf):
        key = f'{n}@{u}'
        a = self.st['attempts'].get(key, 0) + 1
        self.st['attempts'][key] = a
        tb = self.tail(lf)
        ff = self.root / 'failures' / f'{n}_{u // 1000}k_attempt{a}.txt'
        ff.write_text(f'{why}\n\n{tb}\n')
        self.event(f'FAILURE {n} -> {u:,} ({why}); attempt {a}; traceback + log tail -> {ff.relative_to(C16.PKG)}')
        if a == 1:
            self.event(f'{n}: one local retry from its latest valid checkpoint')
            return
        if a == 2 and len(self.st['repairs']) < MAX_REPAIRS and 'Traceback' in tb and shutil.which('claude'):
            if self.repair(n, u, tb):
                return
        self.st['flagged'][n] = {'at_block': u, 'why': why, 'attempts': a, 'failure_files': sorted(p.name for p in (self.root / 'failures').glob(f'{n}_*'))}
        self.event(f'{n} FLAGGED; queue continues')

    def repair(self, n, u, tb):
        k = len(self.st['repairs']) + 1
        self.stage(f'Claude repair session {k}/{MAX_REPAIRS} for {n}')
        prompt = (f'You are repairing the BlueBot Walk V16 SIMULATION training code (experiments/walk_v16/v16/*.py) after lane {n} crashed twice in its block ending {u} steps. '
                  'Rules: simulation only; edit ONLY files under experiments/walk_v16/v16/; never edit or delete anything under experiments/walk_v15, walk_v14 or earlier, '
                  'never touch checkpoints, never change config16.json values, reward definitions, the ankle-lift metric, budgets, hardware limits or stop conditions; '
                  'make the smallest code fix. Do not start training. When done, reply with one line: FIXED <what> or NOT FIXED <why>.\n\nTraceback / log tail:\n' + tb[-6000:])
        try:
            r = subprocess.run(['claude', '-p', prompt, '--permission-mode', 'acceptEdits'], cwd=C16.PKG, capture_output=True, text=True, timeout=1800)
            out = (r.stdout or '') + (r.stderr or '')
        except Exception as ex:                             # noqa: BLE001
            out = f'repair session failed to run: {ex}'
        rec = {'n': k, 'run': n, 'block': u, 'at': time.strftime('%H:%M:%S'), 'reply': out[-2000:]}
        ok = 'FIXED' in out and 'NOT FIXED' not in out
        if ok:
            sroot = C16.RUNS / f'_smoke_{n}_{time.strftime("%H%M%S")}'
            sroot.mkdir(parents=True)
            shutil.copy(self.root / 'config_used.json', sroot / 'config_used.json')
            shutil.copy(self.root / 'calibration.json', sroot / 'calibration.json')
            s = subprocess.run([PY, str(V16 / 'train16.py'), '--run', sroot.name, '--name', n, '--until', '8192', '--monitor-every', '8192', '--monitor-seeds', '1',
                                '--n-envs', '4', '--workers', '2'], cwd=C16.PKG, env=ENV, capture_output=True, text=True, timeout=1800)
            ok = (sroot / n / 'BLOCK_8k.json').exists()
            rec['smoke'] = {'ok': ok, 'dir': sroot.name, 'tail': (s.stdout + s.stderr)[-1500:]}
        rec['ok'] = ok
        self.st['repairs'].append(rec)
        self.event(f"repair session {k}: {'fix smoke-tested OK -> requeued' if ok else 'unsuccessful'}")
        if ok:
            self.st['attempts'][f'{n}@{u}'] = 1
        self.stage('training')
        return ok

    def poll(self):
        for pid in list(self.jobs):
            p, lf, t_last, sz = self._p[pid]
            n, u = self.jobs[pid]
            rc = p.poll()
            now = time.time()
            ef = self.root / n / 'episodes_train.csv'
            size = (lf.stat().st_size if lf.exists() else 0) + (ef.stat().st_size if ef.exists() else 0)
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
                self.failed(n, u, f'stalled: no log or training progress for {STALL_MIN} min (killed)', lf)
                continue
            if rc is None:
                continue
            del self.jobs[pid]
            if self.block_done(n, u) or (self.root / n / 'PPO_STOP.json').exists():
                self.event(f'{n} -> {u:,} block complete (exit {rc})')
                self.decide(n)
            else:
                self.failed(n, u, f'exit code {rc} before the block completed', lf)

    def progress(self):
        out = {}
        for n in (self.lanes() if (self.root / 'budget.json').exists() else []):
            d = self.root / n
            st = json.loads((d / 'v16_state.json').read_text()) if (d / 'v16_state.json').exists() else {}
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
            last = (st.get('checkpoints') or [{}])[-1]
            L = self.st['lanes'].get(n, {})
            out[n] = {'steps': steps, 'cleared_to': L.get('until'), 'done': (d / 'DONE.json').exists(), 'running': n in {m for m, _ in self.jobs.values()},
                      'flagged': n in self.st['flagged'], 'best': (st.get('best') or {}).get('checkpoint'), 'last_monitor': last.get('checkpoint'),
                      'last_lift_cm_L_R': [round(100 * last['nominal']['lift']['lift_mean_L'], 2), round(100 * last['nominal']['lift']['lift_mean_R'], 2)]
                      if last.get('nominal') else None, 'last_score': last.get('score'), 'last_verdict': last.get('verdict')}
        return out

    def status(self):
        try:
            b = json.loads((self.root / 'budget.json').read_text()) if (self.root / 'budget.json').exists() else None
            pr = self.progress() if b else {}
            tot = sum(v['steps'] for v in pr.values())
            cleared = sum((v['cleared_to'] or 0) for v in pr.values() if not v['done']) + sum(v['steps'] for v in pr.values() if v['done'])
            s = {'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'supervisor_pid': os.getpid(), 'stage': self.st['stage'], 'lanes_parallel': b and b['lanes_parallel'],
                 'total_steps': tot, 'cleared_steps': cleared, 'running': {n: u for n, u in self.jobs.values()}, 'runs': pr, 'flagged': self.st['flagged'],
                 'repairs_used': len(self.st['repairs']), 'events_tail': self.st['events'][-12:]}
            if b and tot > 0 and self.st.get('train_t0'):
                el = time.time() - self.st['train_t0']
                rate = max(tot - self.st.get('train_steps0', 0), 1) / max(el, 1)
                s['aggregate_steps_per_s'] = rate
                s['eta_cleared_work'] = time.strftime('%H:%M', time.localtime(time.time() + max(cleared - tot, 0) / rate))
            (self.root / 'status.json').write_text(json.dumps(s, indent=1, default=str) + '\n')
        except Exception as ex:                             # noqa: BLE001
            log(f'status error {ex}')

    def train(self):
        self.stage('training')
        if not self.st.get('train_t0'):
            self.st['train_t0'] = time.time()
            self.st['train_steps0'] = sum(v['steps'] for v in self.progress().values())
        for n in self.lanes():                                    # restart safety: a lane whose block completed while the supervisor was away
            L = self.lane_target(n)
            if not L['done'] and self.block_done(n, L['until']):
                self.decide(n)
        cap = json.loads((self.root / 'budget.json').read_text())['lanes_parallel']
        last = 0
        while True:
            self.poll()
            while len(self.jobs) < cap:
                it = self.next_item()
                if it is None:
                    break
                self.launch(*it)
                time.sleep(20)
            if not self.jobs and self.next_item() is None:
                break
            if time.time() - last > 30:
                self.save()
                last = time.time()
            time.sleep(10)
        self.event(f"training queue finished; flagged: {list(self.st['flagged']) or 'none'}")

    def final(self):
        self.stage('held-out final + videos + gallery')
        lf = self.root / 'logs' / 'final.log'
        for k in (1, 2):
            r = subprocess.run([PY, str(V16 / 'final16.py'), '--run', self.run], cwd=C16.PKG, env=ENV, stdout=open(lf, 'a'), stderr=subprocess.STDOUT)
            if r.returncode == 0:
                break
            self.event(f'final attempt {k} failed (exit {r.returncode}); log {lf.relative_to(C16.PKG)}')
        ok = (self.root / 'gallery' / 'index.html').exists()
        self.st['integrity_after'] = self.parents_intact()
        self.write_summary(ok)
        self.stage('finished' if ok else 'finished WITHOUT gallery (see logs/final.log)')

    def parents_intact(self):
        f = self.root / 'config_used.json'
        cfg = C16.load_config(f if f.exists() else None)
        bad = [k for k in C16.PARENTS if C16.sha(str(C16.parent_stem(cfg, k)) + '.zip') != cfg['parents'][k]['zip_sha256']]
        return 'V14 parent checkpoints unchanged' if not bad else f'PARENT CHANGED: {bad}'

    def write_summary(self, gallery_ok):
        pr = self.progress()
        L = ['# V16 batch summary', '', f"Run `{self.run}`; supervisor started {self.st['started']}; finished {time.strftime('%Y-%m-%d %H:%M')}.", '',
             f"Gallery: `{self.root / 'gallery' / 'index.html'}`" + ('' if gallery_ok else ' (NOT BUILT - see logs/final.log)'), '', '## Lanes', '']
        for n, v in pr.items():
            dn = json.loads((self.root / n / 'DONE.json').read_text()) if (self.root / n / 'DONE.json').exists() else {}
            L.append(f"- {n}: {v['steps']:,} steps, {'done' if v['done'] else 'FLAGGED' if v['flagged'] else 'incomplete'}; DEV-best {v['best']}; final {dn.get('final')}; "
                     f"stopped because: {dn.get('why_stopped', '-')}")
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
    a = ap.parse_args()
    root = C16.RUNS / a.run
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'supervisor.pid'
    if lock.exists():
        try:
            old = int(lock.read_text().strip())
            if alive(old):
                print(f'[V16 supervisor] already running as pid {old} - nothing started (safe to rerun)', flush=True)
                return
        except ValueError:
            pass
    lock.write_text(f'{os.getpid()}\n')
    caf = subprocess.Popen(['caffeinate', '-i', '-m', '-s', '-w', str(os.getpid())])
    s = Sup(a.run)
    s.event(f'supervisor pid {os.getpid()} (caffeinate pid {caf.pid})')
    try:
        if s.parents_intact() != 'V14 parent checkpoints unchanged':
            s.stage('STOPPED: V14 parent checkpoint changed before training')
            return
        s.wait_v15()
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
