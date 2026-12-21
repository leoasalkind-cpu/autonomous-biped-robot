#!/usr/bin/env python3
"""V67 queue (SIMULATION + EXPORT ONLY; never touches the Pi): V67.1 (stop) -> V67.2 (turn) -> V67.3 (combined, from the V67.1 / V67.2 bests)
-> final shared-seed comparison (final_v67.py) -> bundles / command sheets / Desktop zip (prep_v67.py), one after the other.
Waits first for any other training on the Mac (train_*.py / orchestrate_*.py / loop_*.py processes) to finish. Log: queue.log.
    queue_v67.py [--from K]"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PY = str(EXP.parent / '.venv/bin/python')
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(HERE / 'queue.log', 'a') as f:
        f.write(line + '\n')


def other_training():
    me = {os.getpid(), os.getppid()}
    out = subprocess.run(['ps', '-axo', 'pid=,command='], capture_output=True, text=True).stdout
    busy = []
    for ln in out.splitlines():
        pid, _, cmd = ln.strip().partition(' ')
        if int(pid) in me or 'transition_v67' in cmd:
            continue
        if any(k in cmd for k in ('train_v', 'orchestrate_v', 'loop_v6', 'train4.py', 'final_eval_v')) and 'python' in cmd:
            busy.append(pid)
    return busy


def run(args, name):
    t0 = time.time()
    with open(HERE / f'logs_{name}.out', 'a') as fh:
        r = subprocess.run([PY] + args, cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, env=ENV)
    log(f'{name}: exit {r.returncode} after {(time.time() - t0) / 60:.1f} min')
    return r.returncode


def spec3():
    """V67.3 from the V67.1 best stop (or its parent) and the V67.2 best turn"""
    b1 = json.loads((HERE / 'results' / 'v67_1.json').read_text())
    b2 = json.loads((HERE / 'results' / 'v67_2.json').read_text())
    s1 = max(b1['best'].values(), key=lambda b: b['score'])
    s2 = max(b2['best'].values(), key=lambda b: b['score'])
    t1 = next(t for t, b in b1['best'].items() if b is s1 or b == s1)
    t2 = next(t for t, b in b2['best'].items() if b is s2 or b == s2)
    c1 = b1['spec']['tracks'][t1]['config']
    c2 = b2['spec']['tracks'][t2]['config']
    stop_zip, turn_zip, kp = s1['zip'], s2['zip'], float(s1['k_post'])
    S = dict(c1, tag='V67.3S', parent_zip=stop_zip, frozen_turn=turn_zip, k_post=kp, seed=6721, r_seq=100.0,
             stop_spec={'t_stop': [8.0, 15.0], 'hold': [0.5, 6.0], 'p_restart': 0.35, 'p_turn': 0.6, 't_stop2': [3.0, 8.0], 'max_extra': 3, 'p_stop_after_turn': 0.7})
    T = dict(c2, tag='V67.3T', parent_zip=turn_zip, prefix_stop=stop_zip, k_post=kp, seed=6722, r_seq=100.0,
             turn_spec=dict(c2.get('turn_spec') or {}, p_second_turn=0.6, t_walk=[8.0, 15.0]))
    sp = {'experiment': 3, 'hours': 1.0, 'ckpt_min': 10.0, 'profile': b1['spec']['profile'], 'v_turn': b1['spec']['v_turn'], 'walker': b1['spec']['walker'],
          'base_stop': stop_zip, 'base_turn': turn_zip, 'score_kind': 'combined',
          'idea': f"combined transitions: stop from V67.1 {t1} {s1['name']} (k_post {kp:g}) and turn from V67.2 {t2} {s2['name']} trained together on long "
                  f"sequences (walk 8-15 s, stops, turns both ways, restarts, consecutive turns), each with the other frozen; sequence bonus 100",
          'from': {'stop': {'track': t1, 'name': s1['name'], 'zip': stop_zip, 'k_post': kp}, 'turn': {'track': t2, 'name': s2['name'], 'zip': turn_zip}},
          'eval': {'tests': ['FULL', 'SL', 'SR', 'SW'], 'seed0': 67300000},
          'tracks': {'S3': {'run': 'v67_3_stop_combined', 'n_envs': 4, 'idea': 'stop network, long sequences, turn frozen at the V67.2 best',
                            'config': S, 'eval_turn': turn_zip},
                     'T3': {'run': 'v67_3_turn_combined', 'n_envs': 5, 'idea': 'turn network, consecutive turns from the previous turn\'s standing state, stop frozen at the V67.1 best',
                            'config': T, 'eval_stop': stop_zip}}}
    return sp


def main():
    a = sys.argv[1:]
    start = int(a[a.index('--from') + 1]) if '--from' in a else 1
    log(f'queue start (from V67.{start}); pid {os.getpid()}')
    while True:
        b = other_training()
        if not b:
            break
        log(f'waiting for other training processes {b[:6]}')
        time.sleep(60)
    for k in (1, 2, 3):
        if k < start:
            continue
        if k == 3:
            p = HERE / 'cycles' / 'v67_3.json'
            if not p.exists():
                try:
                    p.write_text(json.dumps(spec3(), indent=1))
                    log('V67.3 spec written from the V67.1 / V67.2 bests')
                except Exception as ex:                                   # noqa: BLE001
                    log(f'V67.3 spec FAILED: {ex!r}')
                    break
        log(f'V67.{k}: start')
        rc = run([str(HERE / 'loop_v67.py'), str(k)], f'v67_{k}')
        if rc != 0 or not (HERE / 'results' / f'v67_{k}.json').exists():
            log(f'V67.{k}: failed (exit {rc}); later experiments depend on it -> stopping the training queue, running final / prep on what exists')
            break
    for script in ('final_v67.py', 'prep_v67.py'):
        if (HERE / script).exists():
            run([str(HERE / script)], script[:-3])
        else:
            log(f'{script} missing: skipped')
    log('queue done')


if __name__ == '__main__':
    main()
