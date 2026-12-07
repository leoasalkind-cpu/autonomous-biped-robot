#!/usr/bin/env python3
"""Night V19 presentation campaign supervisor (SIMULATION ONLY, Mac). Detached, resumable, one instance (lock), runs under caffeinate.

    cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && bash experiments/night_v19/run_v19.sh

JOB QUEUE  runs/<run>/jobs.json: {name: {cmd: [...], after: [names], log, kind, cpu}}; a job starts when all its 'after' jobs are DONE; exit 0 = DONE;
           a failure is retried ONCE (training scripts resume from their latest valid checkpoint), then FAILED (error recorded, other lanes continue).
           New jobs (pilots, evaluations) may be appended while it runs.
CONTROLLERS
  turn      turn_90_v4 main lane: every new checkpoint -> DEV transition test (dev4.py, 1 worker); at the end of each block (BLOCK_DONE) the lane is
            extended by 60 min of active training if its DEV weaker-direction strict success improved during the block (or the newest
            checkpoint ties the best and the protective count fell) and the cutoff allows another full block.
  walk      night_v19 walking lane: trained in step chunks; extended by a chunk while its DEV monitor score improves and the cutoff allows.
  cutoff    at CUTOFF every active training lane checkpoints (CHECKPOINT_NOW) and stops; then the queued final jobs run (held-out
            evaluation, clips, gallery), which depend on 'cutoff'.
Status: runs/<run>/status.json; log runs/<run>/supervisor.log.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
PY = str(PKG / '.venv' / 'bin' / 'python')
T4 = PKG / 'experiments' / 'turn_models' / 'turn_90_v4'


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


class Sup:
    def __init__(self, run):
        self.dir = EXP / 'runs' / run
        self.dir.mkdir(parents=True, exist_ok=True)
        self.logf = self.dir / 'supervisor.log'
        self.sf = self.dir / 'status.json'
        self.cfg = json.loads((self.dir / 'campaign.json').read_text())
        self.st = json.loads(self.sf.read_text()) if self.sf.exists() else {'jobs': {}, 'turn': {'evaluated': {}, 'blocks': []}, 'walk': {'chunks': []},
                                                                            'started': now(), 'events': []}
        self.st['supervisor_pid'] = os.getpid()
        self.st.setdefault('turn', {}).setdefault('evaluated', {})
        self.st['turn'].setdefault('blocks', [])

    def log(self, m):
        line = f'[{now()}] {m}'
        print(line, flush=True)
        with open(self.logf, 'a') as f:
            f.write(line + '\n')

    def save(self):
        self.st['updated'] = now()
        tmp = self.sf.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.st, indent=1, default=str))
        tmp.replace(self.sf)

    def event(self, m):
        self.log(m)
        self.st['events'].append(f'{now()} {m}')

    # ------------------------------------------------------------------ queue
    def jobs(self):
        jf = self.dir / 'jobs.json'
        return json.loads(jf.read_text()) if jf.exists() else {}

    def add_job(self, name, spec):
        jf = self.dir / 'jobs.json'
        J = self.jobs()
        if name not in J:
            J[name] = spec
            jf.write_text(json.dumps(J, indent=1))

    def start(self, name, spec):
        log = PKG / spec['log']
        log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        with open(log, 'a') as lf:
            lf.write(f'\n===== {now()} start {name}: {" ".join(spec["cmd"])}\n')
            p = subprocess.Popen(spec['cmd'], cwd=str(PKG), stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                 start_new_session=True)
        J = self.st['jobs'].setdefault(name, {'tries': 0})
        J.update({'state': 'RUNNING', 'pid': p.pid, 'started': now(), 'log': spec['log']})
        J['tries'] += 1
        self._procs[name] = p
        self.event(f'start {name} pid {p.pid} (try {J["tries"]})')

    def poll_jobs(self):
        J = self.jobs()
        for name, spec in J.items():
            s = self.st['jobs'].get(name, {})
            if s.get('state') == 'RUNNING':
                p = self._procs.get(name)
                if p is not None:
                    rc = p.poll()
                    if rc is None:
                        continue
                elif alive(s.get('pid')):
                    continue                                   # a job from a previous supervisor instance, still running
                else:
                    rc = s.get('rc_guess', 1) if not (PKG / spec.get('done_file', '/nonexistent')).exists() else 0
                s['rc'] = rc
                s['ended'] = now()
                if rc == 0:
                    s['state'] = 'DONE'
                    self.event(f'{name} DONE')
                elif s.get('tries', 0) < 2 and not spec.get('no_retry'):
                    s['state'] = 'RETRY'
                    self.event(f'{name} exited {rc}; retrying once (resumes from its latest valid checkpoint)')
                else:
                    s['state'] = 'FAILED'
                    tail = ''
                    try:
                        tail = ''.join((PKG / spec['log']).read_text().splitlines(True)[-15:])
                    except Exception:                          # noqa: BLE001
                        pass
                    s['error_tail'] = tail[-3000:]
                    self.event(f'{name} FAILED (exit {rc}); error recorded for morning review')
                self.st['jobs'][name] = s
        for name, spec in J.items():
            s = self.st['jobs'].get(name, {})
            if s.get('state') in ('RUNNING', 'DONE', 'FAILED', 'SKIPPED'):
                continue
            if spec.get('hold'):
                continue
            deps = spec.get('after', [])
            if any(self.st['jobs'].get(d, {}).get('state') == 'FAILED' for d in deps) and not spec.get('run_if_deps_fail'):
                self.st['jobs'][name] = {'state': 'SKIPPED', 'why': 'dependency failed', 'tries': 0}
                self.event(f'{name} SKIPPED (dependency failed)')
                continue
            if all(self.st['jobs'].get(d, {}).get('state') in ('DONE',) or (spec.get('run_if_deps_fail') and self.st['jobs'].get(d, {}).get('state') in ('FAILED', 'SKIPPED'))
                   for d in deps):
                self.start(name, spec)

    def running(self, prefix):
        return [n for n, s in self.st['jobs'].items() if n.startswith(prefix) and s.get('state') == 'RUNNING']

    # ------------------------------------------------------------------ turn controller
    def turn_ctl(self):
        C = self.cfg['turn']
        run = T4 / 'runs' / C['run']
        stj = run / 'state.json'
        if not stj.exists():
            return
        state = json.loads(stj.read_text())
        T = self.st['turn']
        for ck in state.get('checkpoints', []):
            stem = ck['stem']
            if stem in T['evaluated'] or f'dev_{stem}' in self.jobs():
                continue
            out = T4 / 'results' / 'dev' / f"{C['run']}_{stem}.json"
            self.add_job(f'dev_{stem}', {'cmd': [PY, 'experiments/turn_models/turn_90_v4/t4/dev4.py', '--zip', str(run / 'checkpoints' / f'{stem}.zip'), '--name', stem,
                                                 '--profile', C['profile'], '--v-turn', str(C['v_turn']), '--workers', '1', '--out', str(out)],
                                         'log': f"experiments/turn_models/turn_90_v4/logs/dev_{C['run']}.log", 'kind': 'eval', 'cpu': 1,
                                         'after': [], 'no_retry': False})
            T['evaluated'][stem] = {'pending': True, 'out': str(out), 'steps': ck['steps'], 'active_min': ck['active_min']}
        for stem, v in T['evaluated'].items():
            if v.get('pending') and Path(v['out']).exists():
                d = json.loads(Path(v['out']).read_text())
                v.update({'pending': False, 'left': d['left']['strict'], 'right': d['right']['strict'], 'n_dir': d['left']['n'], 'weaker': d['weaker_rate'],
                          'protective': d['protective'], 'completed': d['completed'], 'walkaway': d['left']['walkaway_ok'] + d['right']['walkaway_ok']})
                self.event(f"turn DEV {stem}: L {v['left']}/{v['n_dir']} R {v['right']}/{v['n_dir']} weaker {v['weaker']:.3f} protective {v['protective']} "
                           f"walk-away {v['walkaway']} completed {v['completed']}")
                self.update_best_turn()
        # block end -> extension decision
        bd = run / 'BLOCK_DONE.json'
        if bd.exists() and not self.running('turn_train'):
            b = json.loads(bd.read_text())
            key = f"{b['budget_h']}"
            if key not in [x['budget_h_key'] for x in T['blocks']]:
                pend = [s for s, v in T['evaluated'].items() if v.get('pending')]
                if pend:
                    return                                         # wait for the block's evaluations
                dec = self.turn_decide(b)
                T['blocks'].append({'budget_h_key': key, 'decision': dec, 'at': now()})
                self.event(f"turn block {key} h done: {dec['why']}")
                if dec['extend']:
                    nb = float(b['budget_h']) + 1.0
                    bd.unlink()
                    self.add_job(f'turn_train_b{nb:g}', {'cmd': [PY, 'experiments/turn_models/turn_90_v4/t4/train4.py', '--run', C['run'], '--hours', str(nb),
                                                                 '--n-envs', str(C['n_envs']), '--ckpt-min', '30'],
                                                         'log': f"experiments/turn_models/turn_90_v4/logs/train_{C['run']}.log", 'kind': 'train', 'after': []})
                else:
                    T['plateau'] = now()

    def turn_decide(self, b):
        """extend only while the lane is STILL improving: the best of its two newest DEV results must reach the best result so far (ties
        count) and beat the frozen parent; otherwise plateau (the best checkpoint is kept in best/)."""
        T = self.st['turn']
        if self.cfg['turn'].get('no_extend'):
            return {'extend': False, 'why': 'lane closed: ' + str(self.cfg['turn'].get('no_extend'))}
        ev = sorted([(v['steps'], s, v) for s, v in T['evaluated'].items() if not v.get('pending')])
        if self.past_cutoff(margin_min=60):
            return {'extend': False, 'why': 'cutoff does not allow another 60-min block'}
        if len(ev) < 2:
            return {'extend': True, 'why': 'too few evaluated checkpoints - one more block'}
        best = max(v['weaker'] for _, _, v in ev)
        recent = max(v['weaker'] for _, _, v in ev[-2:])
        parent = self.cfg['turn'].get('parent_dev', {}).get('weaker', 0.0)
        hist = ', '.join(f"{s} {v['weaker']:.3f}" for _, s, v in ev)
        if recent >= best - 1e-9 and recent > parent + 1e-9:
            return {'extend': True, 'why': f'still improving (newest {recent:.3f} = best {best:.3f}; {hist}); +60 min'}
        return {'extend': False, 'why': f'plateau / decline: newest two best {recent:.3f} < best {best:.3f} (parent {parent:.3f}; {hist})'}

    def pilot_ctl(self):
        """turn pilots (campaign.json turn_pilots: [{run, profile, v_turn}]): DEV transition test of every checkpoint, best/ kept per pilot."""
        P = self.st.setdefault('pilots', {})
        for pc in self.cfg.get('turn_pilots', []):
            run = T4 / 'runs' / pc['run']
            stj = run / 'state.json'
            if not stj.exists():
                continue
            E = P.setdefault(pc['run'], {'evaluated': {}})
            for ck in json.loads(stj.read_text()).get('checkpoints', []):
                stem = ck['stem']
                if stem in E['evaluated']:
                    continue
                out = T4 / 'results' / 'dev' / f"{pc['run']}_{stem}{pc.get('tag', '')}.json"
                self.add_job(f"dev_{pc['run']}_{stem}", {'cmd': [PY, 'experiments/turn_models/turn_90_v4/t4/dev4.py', '--zip', str(run / 'checkpoints' / f'{stem}.zip'),
                                                             '--name', f"{pc['run']}_{stem}", '--profile', pc['profile'], '--v-turn', str(pc['v_turn']),
                                                             '--workers', str(pc.get('workers', 2)), '--seeds', str(pc.get('seeds', 8)), '--offset', str(pc.get('offset', 0)),
                                                             '--out', str(out)],
                                                     'log': f"experiments/turn_models/turn_90_v4/logs/dev_{pc['run']}.log", 'kind': 'eval', 'after': []})
                E['evaluated'][stem] = {'pending': True, 'out': str(out), 'steps': ck['steps'], 'active_min': ck['active_min']}
            for stem, v in E['evaluated'].items():
                if v.get('pending') and Path(v['out']).exists():
                    d = json.loads(Path(v['out']).read_text())
                    v.update({'pending': False, 'left': d['left']['strict'], 'right': d['right']['strict'], 'n_dir': d['left']['n'], 'weaker': d['weaker_rate'],
                              'protective': d['protective'], 'completed': d['completed'], 'walkaway': d['left']['walkaway_ok'] + d['right']['walkaway_ok'],
                              'sole_slide': d['left']['fails'].get('sole_slide', 0) + d['right']['fails'].get('sole_slide', 0)})
                    self.event(f"pilot {pc['run']} DEV {stem}: L {v['left']}/{v['n_dir']} R {v['right']}/{v['n_dir']} weaker {v['weaker']:.3f} protective {v['protective']} "
                               f"sole_slide {v['sole_slide']} completed {v['completed']}")
                    ev = [(x['weaker'], -x['protective'], x['steps'], s) for s, x in E['evaluated'].items() if not x.get('pending')]
                    bst = max(ev)[-1]
                    if E.get('best') != bst:
                        E['best'] = bst
                        bdir = run / 'best'
                        bdir.mkdir(exist_ok=True)
                        for f in bdir.glob('*'):
                            f.unlink()
                        for suf in ('.zip', '_vecnormalize.pkl'):
                            src = run / 'checkpoints' / f'{bst}{suf}'
                            (bdir / src.name).write_bytes(src.read_bytes())
                        (bdir / 'BEST.json').write_text(json.dumps({'stem': bst, **E['evaluated'][bst]}, indent=1))

    def update_best_turn(self):
        T = self.st['turn']
        ev = [(v['weaker'], -v['protective'], v['completed'], v['steps'], s) for s, v in T['evaluated'].items() if not v.get('pending')]
        if not ev:
            return
        best = max(ev)
        stem = best[-1]
        if T.get('best') != stem:
            T['best'] = stem
            run = T4 / 'runs' / self.cfg['turn']['run']
            bdir = run / 'best'
            bdir.mkdir(exist_ok=True)
            for f in bdir.glob('*'):
                f.unlink()
            for suf in ('.zip', '_vecnormalize.pkl'):
                src = run / 'checkpoints' / f'{stem}{suf}'
                (bdir / src.name).write_bytes(src.read_bytes())
            (bdir / 'BEST.json').write_text(json.dumps({'stem': stem, **T['evaluated'][stem], 'rule': 'DEV weaker-direction strict turn success, then fewer protective, '
                                                        'then more completed transitions, then later'}, indent=1))
            self.event(f'turn best -> {stem} (weaker {best[0]:.3f})')

    # ------------------------------------------------------------------ walk controller
    def walk_ctl(self):
        C = self.cfg['walk']
        lane = EXP / 'runs' / C['run'] / C['lane']
        W = self.st['walk']
        recs = self.walk_records(lane)
        if recs:
            W['monitor'] = recs[-6:]
            try:
                W['best'] = json.loads((lane / 'v16_state.json').read_text()).get('best')
            except Exception:                                  # noqa: BLE001
                pass
        if self.running('walk_train') or self.running('walk_setup') or self.running('walk_base'):
            return
        last = [n for n in self.st['jobs'] if n.startswith('walk_train')]
        if not last:
            return
        lastn = sorted(last, key=lambda n: self.st['jobs'][n].get('started', ''))[-1]
        if self.st['jobs'][lastn].get('state') != 'DONE' or W.get('decided_' + lastn):
            return
        W['decided_' + lastn] = True
        until = int(self.jobs()[lastn]['cmd'][self.jobs()[lastn]['cmd'].index('--until') + 1])
        dec = self.walk_decide(lane, until)
        W['chunks'].append({'job': lastn, 'until': until, 'decision': dec, 'at': now()})
        self.event(f'walk chunk to {until:,} done: {dec["why"]}')
        if dec['extend']:
            nu = until + int(C['chunk'])
            self.add_job(f'walk_train_{nu // 1000}k', {'cmd': [PY, 'experiments/night_v19/n19/walk19.py', 'train', '--run', C['run'], '--until', str(nu),
                                                              '--n-envs', str(C['n_envs']), '--workers', '1', '--monitor-seeds', '4'],
                                                      'log': f"experiments/night_v19/logs/walk_train_{C['run']}.log", 'kind': 'train', 'after': []})
        else:
            W['plateau'] = now()

    def walk_decide(self, lane, until):
        if self.past_cutoff(margin_min=int(self.cfg['walk'].get('chunk_min', 50))):
            return {'extend': False, 'why': 'cutoff does not allow another chunk'}
        recs = self.walk_records(lane)
        sc = [(r['steps'], r['score']) for r in recs if r.get('verdict') == 'ELIGIBLE']
        if len(sc) < 2:
            return {'extend': True, 'why': 'too few monitored checkpoints'}
        sc.sort()
        allr = sorted((r['steps'], r['score']) for r in recs)
        best = max(s for _, s in sc)
        recent = max(s for _, s in allr[-2:])
        hist = ', '.join(f'{k // 1000}k {s:.3f}' for k, s in allr[-5:])
        if recent >= best - 1e-9:
            return {'extend': True, 'why': f'still improving: newest {recent:.3f} = best {best:.3f} ({hist})'}
        return {'extend': False, 'why': f'plateau: newest two best {recent:.3f} < best eligible {best:.3f} ({hist})'}

    @staticmethod
    def walk_records(lane):
        import csv
        f = lane / 'monitor.csv'
        if not f.exists():
            return []
        out = []
        for r in csv.DictReader(open(f)):
            try:
                out.append({'checkpoint': r['checkpoint'], 'steps': int(r['steps']), 'verdict': r['verdict'], 'score': float(r['score']),
                            'lift_L_cm': float(r['lift_mean_L_cm']), 'lift_R_cm': float(r['lift_mean_R_cm']), 'travel_m': float(r['nom_travel_m']),
                            'abs_xt_mm': float(r['abs_xt_mm']), 'rob_bal_fail': r['rob_balance_fail']})
            except (KeyError, ValueError):
                pass
        return out

    # ------------------------------------------------------------------ cutoff
    def cutoff_epoch(self):
        return time.mktime(time.strptime(self.cfg['cutoff'], '%Y-%m-%d %H:%M'))

    def past_cutoff(self, margin_min=0):
        return time.time() + margin_min * 60 >= self.cutoff_epoch()

    def cutoff_ctl(self):
        if self.st.get('cutoff_done'):
            return
        if not self.past_cutoff():
            return
        if not self.st.get('cutoff_signalled'):
            self.st['cutoff_signalled'] = now()
            self.event('TRAINING CUTOFF: checkpointing every active training lane')
            for d in self.cfg.get('checkpoint_now_dirs', []):
                p = PKG / d
                if p.exists():
                    (p / 'CHECKPOINT_NOW').write_text(now())
        train = [n for n, s in self.st['jobs'].items() if s.get('state') == 'RUNNING' and self.jobs().get(n, {}).get('kind') == 'train']
        if train:
            waited = time.time() - time.mktime(time.strptime(self.st['cutoff_signalled'], '%Y-%m-%d %H:%M:%S'))
            if waited < 30 * 60:
                return
            for n in train:                                    # walk chunks save every 500k; stop the rest by their own verified PIDs
                pid = self.st['jobs'][n]['pid']
                self.event(f'cutoff: stopping {n} (pid {pid}) after waiting {waited / 60:.0f} min')
                try:
                    os.killpg(int(pid), signal.SIGTERM)
                except OSError:
                    pass
            return
        for name, spec in self.jobs().items():                 # training not yet started at the cutoff: never start it
            s = self.st['jobs'].get(name, {})
            if spec.get('kind') == 'train' and s.get('state') not in ('DONE', 'FAILED', 'RUNNING'):
                self.st['jobs'][name] = {'state': 'SKIPPED', 'why': 'after cutoff', 'tries': 0}
        self.st['jobs']['cutoff'] = {'state': 'DONE', 'ended': now(), 'tries': 1}
        self.st['cutoff_done'] = now()
        self.event('cutoff complete: final evaluation jobs may start')

    def loop(self):
        self._procs = {}
        self.log(f'supervisor start pid {os.getpid()} cutoff {self.cfg["cutoff"]} deadline {self.cfg["deadline"]}')
        while True:
            try:
                self.cfg = json.loads((self.dir / 'campaign.json').read_text())     # re-read: the cutoff / lanes may be adjusted while running
                self.cutoff_ctl()
                self.poll_jobs()
                self.turn_ctl()
                self.pilot_ctl()
                self.walk_ctl()
                self.save()
                J = self.jobs()
                states = [self.st['jobs'].get(n, {}).get('state') for n in J]
                if J and all(s in ('DONE', 'FAILED', 'SKIPPED') for s in states) and self.st.get('cutoff_done') and (self.dir / 'FINAL_QUEUED').exists():
                    self.event('all jobs finished - supervisor exits')
                    self.save()
                    return
            except Exception as ex:                            # noqa: BLE001
                import traceback
                self.log('supervisor error: ' + repr(ex) + '\n' + traceback.format_exc())
            time.sleep(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='n19_20261206')
    a = ap.parse_args()
    d = EXP / 'runs' / a.run
    lock = d / 'supervisor.pid'
    if lock.exists() and alive(lock.read_text().strip()):
        print(f'supervisor already running (pid {lock.read_text().strip()}) - not starting a second one')
        return
    lock.write_text(str(os.getpid()))
    Sup(a.run).loop()


if __name__ == '__main__':
    main()
