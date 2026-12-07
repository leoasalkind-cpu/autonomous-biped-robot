#!/usr/bin/env python3
"""Night V17 supervisor (SIMULATION ONLY; detached, under caffeinate). Duplicate-safe: exits if another supervisor of the run is alive.

  1 freeze config17.json -> <run>/config_used.json
  2 preflight17 (turn watchdog + scripted baseline, 3-way stop comparison on the original 96, lift constraint listing)
  3 throughput benchmark: all three experiments together for bench_s seconds at the configured env counts -> steps/s each; env counts rescaled
    toward the 60 / 30 / 10 compute split (budget.json)
  4 training, three lanes in parallel, each in chunks (train17 --until), resumable:
      turn  T_signed
      stop  S_hybrid and S_hybrid_res (the stop share split between them)
      lift  pilots L_orig / L_relax / L_wide (pilot_steps each, in sequence) -> choice rule -> the exploratory arm until the deadline
    every lane stops at its budget or at the training deadline; a crashed chunk is retried twice, then the lane is flagged
  5 final17 (held-out evaluation + gallery) -> SUMMARY.md, stage 'finished'"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common17 as C17  # noqa: E402

PY = str(C17.PKG / '.venv' / 'bin' / 'python')
N17 = Path(__file__).resolve().parent


class Sup:
    def __init__(self, run, deadline, bench_s):
        self.run, self.root = run, C17.RUNS / run
        self.root.mkdir(parents=True, exist_ok=True)
        self.deadline, self.bench_s = deadline, bench_s
        self.sf = self.root / 'supervisor_state.json'
        self.st = json.loads(self.sf.read_text()) if self.sf.exists() else {'events': [], 'lanes': {}, 'retries': {}}
        self.procs = {}

    def ev(self, msg, **k):
        e = {'t': time.strftime('%H:%M:%S'), 'msg': msg, **k}
        self.st['events'].append(e)
        print(f"[{e['t']}] {msg}", flush=True)
        self.save()

    def save(self):
        self.st['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        self.st['supervisor_pid'] = os.getpid()
        self.st['deadline'] = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.deadline))
        self.sf.write_text(json.dumps(self.st, indent=1, default=float) + '\n')
        self.status()

    def stage(self, s):
        self.st['stage'] = s
        self.ev(f'stage: {s}')

    def status(self):
        lanes = {}
        for arm, L in self.st['lanes'].items():
            d = self.root / arm
            sf = d / 'v17_state.json'
            s = json.loads(sf.read_text()) if sf.exists() else {}
            ck = (s.get('checkpoints') or [{}])[-1]
            lanes[arm] = {'exp': L['exp'], 'steps': s.get('steps', 0), 'until': L.get('until'), 'running': arm in self.procs, 'done': L.get('done', False),
                          'flagged': L.get('flagged', False), 'best': (s.get('best') or {}).get('checkpoint'), 'last': ck.get('checkpoint'), 'last_score': ck.get('score'),
                          'milestones': list((s.get('milestones') or {}).keys()), 'n_envs': L.get('n_envs')}
            if L['exp'] == 'lift' and ck.get('lift_cm_LR'):
                lanes[arm]['lift_cm_LR'] = ck['lift_cm_LR']
            if L['exp'] == 'turn' and ck.get('cand'):
                c = ck['cand']
                lanes[arm]['turn_LR'] = [c['left']['success']['k'], c['left']['n'], c['right']['success']['k'], c['right']['n']]
                lanes[arm]['turned_frac'] = ck.get('turned_frac')
            if L['exp'] == 'stop' and ck.get('cand'):
                lanes[arm]['stop_success'] = [ck['cand']['success']['k'], ck['cand']['n_stop']]
        (self.root / 'status.json').write_text(json.dumps({'run': self.run, 'stage': self.st.get('stage'), 'updated': time.strftime('%Y-%m-%d %H:%M:%S'),
                                                           'supervisor_pid': os.getpid(), 'deadline': self.st.get('deadline'), 'lanes': lanes,
                                                           'budget': self.st.get('budget'), 'lift_choice': self.st.get('lift_choice'),
                                                           'events_tail': self.st['events'][-8:]}, indent=1, default=float) + '\n')

    # ------------------------------------------------------------------ processes
    def launch(self, arm, exp, until, n_envs, every=None, workers=2, seeds=None, budget=None):
        log = self.root / 'logs' / f'{arm}.log'
        log.parent.mkdir(exist_ok=True)
        cmd = [PY, str(N17 / 'train17.py'), '--run', self.run, '--exp', exp, '--arm', arm, '--until', str(int(until)), '--n-envs', str(n_envs), '--workers', str(workers)]
        if every:
            cmd += ['--every', str(int(every))]
        if seeds:
            cmd += ['--seeds', str(seeds)]
        if budget:
            cmd += ['--budget', str(int(budget))]
        f = open(log, 'a')
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(C17.PKG), env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, start_new_session=True)
        self.procs[arm] = p
        L = self.st['lanes'].setdefault(arm, {'exp': exp})
        L.update({'until': int(until), 'n_envs': n_envs, 'pid': p.pid})
        self.ev(f'launch {arm} ({exp}) -> {int(until):,} steps, {n_envs} envs (pid {p.pid})')
        return p

    def steps(self, arm):
        sf = self.root / arm / 'v17_state.json'
        return int(json.loads(sf.read_text()).get('steps', 0)) if sf.exists() else 0

    def time_left(self):
        return self.deadline - time.time()

    # ------------------------------------------------------------------ stages
    def preflight(self):
        if (self.root / 'preflight' / 'PASSED').exists():
            return
        self.stage('preflight')
        r = subprocess.run([PY, str(N17 / 'preflight17.py'), self.run, '8'], cwd=str(C17.PKG), env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                           stdout=open(self.root / 'logs' / 'preflight.log', 'a'), stderr=subprocess.STDOUT)
        if r.returncode != 0:
            self.ev(f'PREFLIGHT FAILED (exit {r.returncode}) - see logs/preflight.log')
            raise SystemExit(1)
        self.ev('preflight passed: ' + (self.root / 'logs' / 'preflight.log').read_text().strip().replace('\n', ' || ')[-1500:])

    def benchmark(self):
        bf = self.root / 'budget.json'
        if bf.exists():
            self.st['budget'] = json.loads(bf.read_text())
            return self.st['budget']
        self.stage('benchmark')
        cfg = C17.load_config(self.root / 'config_used.json')
        T = cfg['train']
        plan = {'T_signed': ('turn', T['turn']['n_envs']), 'S_hybrid': ('stop', T['stop']['n_envs'] // 2), 'S_hybrid_res': ('stop', T['stop']['n_envs'] - T['stop']['n_envs'] // 2),
                'L_orig': ('lift', T['lift']['n_envs'])}
        ps = {}
        for arm, (exp, n) in plan.items():
            log = open(self.root / 'logs' / f'bench_{arm}.log', 'w')
            ps[arm] = subprocess.Popen([PY, str(N17 / 'train17.py'), '--run', self.run, '--exp', exp, '--arm', arm, '--bench', '--n-envs', str(n), '--until', '100000000'],
                                       stdout=log, stderr=subprocess.STDOUT, cwd=str(C17.PKG), env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, start_new_session=True)
        t_start = time.time()
        time.sleep(self.bench_s)
        t_end = time.time()
        rate = {}
        for arm in plan:                                       # simulation steps actually completed (PPO health log: one row per rollout)
            f = self.root / 'bench_' / arm / 'ppo_health.csv'
            n = 0
            if f.exists():
                lines = [ln for ln in f.read_text().splitlines()[1:] if ln.strip()]
                n = int(lines[-1].split(',')[0]) if lines else 0
            rate[arm] = n / max(t_end - t_start, 1e-6)
        for p in ps.values():
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for p in ps.values():
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        share = {'turn': rate['T_signed'], 'stop': rate['S_hybrid'] + rate['S_hybrid_res'], 'lift': rate['L_orig']}
        tot = max(sum(share.values()), 1e-9)
        b = {'bench_seconds': self.bench_s, 'env_counts': {a: n for a, (e, n) in plan.items()}, 'steps_per_s': rate, 'aggregate_steps_per_s': tot,
             'share': {k: v / tot for k, v in share.items()}, 'target_share': {'turn': 0.6, 'stop': 0.3, 'lift': 0.1},
             'note': 'steps/s = simulation steps completed during the benchmark window (incl. start-up and PPO updates) / window; share = share of aggregate simulation steps'}
        # rescale env counts toward the target split (total envs unchanged)
        n_tot = sum(n for _, n in plan.values())
        per_env = {k: share[k] / max(sum(n for a, (e, n) in plan.items() if e == k), 1) for k in share}
        want = {k: 0.6 if k == 'turn' else 0.3 if k == 'stop' else 0.1 for k in share}
        raw = {k: want[k] * tot / max(per_env[k], 1e-9) for k in share}
        sc = n_tot / max(sum(raw.values()), 1e-9)
        n_new = {k: max(2, int(round(raw[k] * sc))) for k in share}
        n_new['stop'] = max(4, n_new['stop'] + (n_new['stop'] % 2))
        b['n_envs'] = {'turn': n_new['turn'], 'stop_each': n_new['stop'] // 2, 'lift': n_new['lift']}
        bf.write_text(json.dumps(b, indent=1) + '\n')
        self.st['budget'] = b
        self.ev(f"benchmark: {tot:.0f} steps/s aggregate; measured share turn {b['share']['turn']:.2f} stop {b['share']['stop']:.2f} lift {b['share']['lift']:.2f} -> "
                f"env counts {b['n_envs']}")
        return b

    def lift_choice(self, cfg):
        c = self.st.get('lift_choice')
        if c:
            return c
        def last(arm):                                                     # noqa: E306
            s = json.loads((self.root / arm / 'v17_state.json').read_text())
            ck = s['checkpoints'][-1]
            return {'checkpoint': ck['checkpoint'], 'lift_cm_LR': ck['lift_cm_LR'], 'lower_cm': min(ck['lift_cm_LR']), 'eligible': ck['eligible'], 'why': ck['why'],
                    'balance_fail_nominal': ck['cand']['balance_fail']['k'], 'balance_fail_robust': ck['cand_robust']['balance_fail']['k']}
        R = {a: last(a) for a in ('L_orig', 'L_relax', 'L_wide')}
        g = {a: R[a]['lower_cm'] - R['L_orig']['lower_cm'] for a in ('L_relax', 'L_wide')}
        sup = {a: g[a] >= 0.05 and R[a]['eligible'] for a in g}
        if sup['L_relax'] and sup['L_wide']:
            arm = 'L_both'
        elif sup['L_relax'] or sup['L_wide']:
            arm = 'L_relax' if sup['L_relax'] and (not sup['L_wide'] or g['L_relax'] >= g['L_wide']) else 'L_wide'
        else:
            arm = max(('L_orig', 'L_relax', 'L_wide'), key=lambda a: R[a]['lower_cm'])
            arm = {'L_orig': 'L_both', 'L_relax': 'L_relax', 'L_wide': 'L_wide'}[arm] if arm != 'L_orig' else 'L_both'
        c = {'pilots': R, 'gain_vs_orig_cm': g, 'supported': sup, 'arm': arm, 'explore_arm': 'L_explore',
             'rule': ('a change is SUPPORTED if, at the same pilot steps on the same DEV seeds, the lower foot mean ankle lift is >= 0.05 cm above L_orig '
                      'without losing eligibility (balance / moving completion vs the parent); both supported -> both combined; one -> that one; none -> both '
                      'combined anyway (exploration; recorded as not supported)')}
        self.st['lift_choice'] = c
        cu = self.root / 'config_used.json'
        cj = json.loads(cu.read_text())
        cj['lift']['arms']['L_explore'] = {**cj['lift']['arms'][arm], '_doc': f"exploratory run = {arm} (chosen by the pilot rule, {time.strftime('%H:%M')})"}
        cu.write_text(json.dumps(cj, indent=1) + '\n')
        self.ev(f"lift pilots: lower-foot lift {', '.join(f'{a} {R[a]['lower_cm']:.2f} cm' for a in R)} -> exploratory arm = {arm}")
        return c

    def main(self):
        lk = self.root / 'supervisor.pid'
        if lk.exists():
            try:
                os.kill(int(lk.read_text()), 0)
                print(f'another supervisor (pid {lk.read_text().strip()}) is alive - exiting', flush=True)
                return
            except (ProcessLookupError, ValueError):
                pass
        lk.write_text(str(os.getpid()))
        (self.root / 'logs').mkdir(exist_ok=True)
        cu = self.root / 'config_used.json'
        if not cu.exists():
            cu.write_text(C17.CONFIG.read_text())
        cfg = C17.load_config(cu)
        self.ev(f'supervisor start (pid {os.getpid()}); training deadline {time.strftime("%H:%M", time.localtime(self.deadline))}')
        self.preflight()
        b = self.benchmark()
        self.stage('training')
        T = cfg['train']
        CH = 1000000
        nT, nS, nL = b['n_envs']['turn'], b['n_envs']['stop_each'], b['n_envs']['lift']
        L = self.st['lanes']
        for arm, exp in (('T_signed', 'turn'), ('S_hybrid', 'stop'), ('S_hybrid_res', 'stop')):
            L.setdefault(arm, {'exp': exp})
        lift_queue = ['L_orig', 'L_relax', 'L_wide', 'EXPLORE']
        for a in ('L_orig', 'L_relax', 'L_wide'):
            if (self.root / a / 'DONE.json').exists():
                lift_queue.remove(a)
        budgets = {'T_signed': T['turn']['budget'], 'S_hybrid': T['stop']['budget'], 'S_hybrid_res': T['stop']['budget']}
        envs = {'T_signed': nT, 'S_hybrid': nS, 'S_hybrid_res': nS}
        lift_arm = None
        while True:
            # retire finished processes
            for arm, p in list(self.procs.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del self.procs[arm]
                Ln = L[arm]
                if rc != 0:
                    k = self.st['retries'].get(arm, 0) + 1
                    self.st['retries'][arm] = k
                    self.ev(f'{arm} exited {rc} (retry {k}/2) - see logs/{arm}.log')
                    if k > 2:
                        Ln['flagged'] = True
                        Ln['done'] = True
                        self.ev(f'{arm} FLAGGED after 2 retries')
                    continue
                if (self.root / arm / 'DONE.json').exists():
                    Ln['done'] = True
                    self.ev(f'{arm} DONE at {self.steps(arm):,} steps')
            left = self.time_left()
            # turn / stop lanes
            for arm in ('T_signed', 'S_hybrid', 'S_hybrid_res'):
                Ln = L[arm]
                if Ln.get('done') or arm in self.procs:
                    continue
                s = self.steps(arm)
                if left < 15 * 60:
                    Ln['done'] = True
                    Ln['deadline_stop'] = True
                    self.ev(f'{arm} stopped at the training deadline ({s:,} steps)')
                    continue
                self.launch(arm, Ln['exp'], min(budgets[arm], (s // CH + 1) * CH), envs[arm], budget=budgets[arm],
                            seeds=T[Ln['exp']]['monitor_seeds'], workers=3 if arm == 'T_signed' else 2)
            # lift lane
            if 'LIFT' not in [a for a in self.procs if a.startswith('L_')] and not any(a.startswith('L_') for a in self.procs):
                if lift_queue:
                    nxt = lift_queue[0]
                    if nxt in ('L_orig', 'L_relax', 'L_wide'):
                        if (self.root / nxt / 'DONE.json').exists() or (L.get(nxt, {}).get('flagged')):
                            lift_queue.pop(0)
                        else:
                            ps = cfg['lift']['pilot_steps']
                            L.setdefault(nxt, {'exp': 'lift'})
                            self.launch(nxt, 'lift', ps, nL, every=ps // 2, budget=ps, seeds=T['lift']['monitor_seeds'], workers=2)
                    else:
                        c = self.lift_choice(cfg)
                        lift_arm = 'L_explore'
                        Ln = L.setdefault(lift_arm, {'exp': 'lift', 'arm_spec': c['arm']})
                        if not Ln.get('done'):
                            s = self.steps(lift_arm)
                            if left < 15 * 60:
                                Ln['done'] = True
                                Ln['deadline_stop'] = True
                                self.ev(f'{lift_arm} stopped at the training deadline ({s:,} steps)')
                                lift_queue.pop(0)
                            else:
                                self.launch(lift_arm, 'lift', min(T['lift']['budget'], (s // CH + 1) * CH), nL, budget=T['lift']['budget'],
                                            seeds=T['lift']['monitor_seeds'], workers=2)
                        else:
                            lift_queue.pop(0)
            all_done = all(L[a].get('done') for a in ('T_signed', 'S_hybrid', 'S_hybrid_res')) and not lift_queue and not self.procs
            if all_done:
                break
            # hard deadline: stop running chunks 5 min past the deadline (latest checkpoint kept)
            if self.time_left() < -5 * 60:
                for arm, p in list(self.procs.items()):
                    try:
                        os.killpg(p.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
            self.save()
            time.sleep(30)
        self.stage('held-out final + videos + gallery')
        r = 1
        for attempt in range(3):
            if not (N17 / 'final17.py').exists():
                self.ev('final17.py not present yet - waiting 5 min')
                time.sleep(300)
                continue
            r = subprocess.run([PY, str(N17 / 'final17.py'), '--run', self.run], cwd=str(C17.PKG), env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                               stdout=open(self.root / 'logs' / 'final.log', 'a'), stderr=subprocess.STDOUT).returncode
            if r == 0:
                break
            self.ev(f'final17 exited {r} (attempt {attempt + 1}/3)')
        self.stage('finished' if r == 0 else 'FINAL FAILED')
        lk.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--deadline', required=True, help='training deadline HH:MM (next occurrence)')
    ap.add_argument('--bench-s', type=int, default=150)
    a = ap.parse_args()
    hh, mm = (int(x) for x in a.deadline.split(':'))
    now = time.localtime()
    dl = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, hh, mm, 0, 0, 0, -1))
    if dl < time.time():
        dl += 86400
    Sup(a.run, dl, a.bench_s).main()


if __name__ == '__main__':
    main()
