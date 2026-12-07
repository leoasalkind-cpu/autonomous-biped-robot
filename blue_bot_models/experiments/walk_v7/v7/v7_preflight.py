#!/usr/bin/env python3
"""V7 preflight (SIMULATION ONLY; no PPO update). PREFLIGHT OK only if every check passes.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v7/v7/v7_preflight.py [--out <dir>]

 1 parents        V06-B3-A 300K, V06-A2 400K, V05-A 450K files present with the expected SHA-256
 2 integrity      1,122 protected files (walkers, turning models, deploy packages, portable) + BOTH's 10 files unchanged
 3 juan stub      V06's env chain needs juan_imitation/out/juan_cycle.json at construction (absent from this package); two DIFFERENT stub
                  cycles give bit-identical episodes -> its content has no effect (V04Env replaces it by Goal V2's reference)
 4 V06 parity     on identical observations, the action V7Env applies with e = 0 equals V06-B3-A's composite computed by V06's OWN evaluator
                  code (b_common.CompositeB) to float32 rounding (< 1e-6), and the deployable portable controller to < 1e-5
 5 V7 at init     the initial V7 learner (V06-B3-A learner, output layer zeroed) outputs exactly 0 on every observation of 8 episodes, and
                  complete V7-init episodes are bit-identical to V06 episodes (both profiles, both 1.806 kg placements), run in a worker pool
                  in arbitrary order (also proves evaluation episodes do not depend on what a worker ran before)
 6 dry run        the full training setup (v7_train.dry_run): finite, e = 0, target-focused speeds, 1.806 kg mass sampling, config differs
                  from V06-B3-A only in the mass model + v7 block, applied std 0.08
 7 monitor        the training-time monitor (V7Schedule.evaluate_checkpoint) runs on the initial model: verdict SAFE, every paired delta 0
 8 throughput     8 SubprocVecEnv workers, env steps / s (time estimate for the budget); ffmpeg present
-> experiments/walk_v7/results/preflight/preflight.json (or --out)
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
import v7_eval as VE  # noqa: E402

OUT = CM.RESULTS / 'preflight'
R = {}


def check(name, ok, detail):
    R[name] = {'pass': bool(ok), **detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(detail, default=float)[:900]}", flush=True)


def c1_parents():
    got = {k: CM.sha(CM.PARENT_FILES[k])[:16] for k in CM.PARENT_SHA256}
    check('1_parents', got == CM.PARENT_SHA256, {'sha256_prefix': got})


def c2_integrity():
    r = subprocess.run([sys.executable, str(CM.HERE / 'integrity.py'), 'verify'], capture_output=True, text=True)
    check('2_integrity', r.returncode == 0, {'out': r.stdout.strip()})


STUB_SNIPPET = r'''
import sys, json, hashlib, numpy as np
sys.path.insert(0, sys.argv[1])
import v7_eval as VE
h = hashlib.sha256()
for prof in ("native", "pi"):
    for pl in ("v7_shell", "v7_cad"):
        r = VE.run(dict(policy="V06", profile=prof, placement=pl, kg=1.806, seed=9_050_000, trace=True))
        for k in sorted(r["trace"]):
            h.update(np.asarray(r["trace"][k], np.float64).tobytes())
print("HASH", h.hexdigest())
'''


def c3_stub():
    hs = {}
    for v in ('a', 'b'):
        env = {**os.environ, 'V7_STUB_CYCLE': v, 'PYTHONDONTWRITEBYTECODE': '1'}
        r = subprocess.run([sys.executable, '-c', STUB_SNIPPET, str(CM.HERE)], capture_output=True, text=True, env=env)
        hs[v] = next((ln.split()[1] for ln in r.stdout.splitlines() if ln.startswith('HASH')), 'ERROR: ' + r.stderr[-300:])
    check('3_juan_stub_has_no_effect', hs['a'] == hs['b'] and not hs['a'].startswith('ERROR'), {'trace_sha256': hs})


def c4_parity():
    import b_common as B
    from blue_bot_rl.v2 import gait_lab as G
    sys.path.insert(0, str(CM.PKG / 'portable'))
    from bluebot_portable import Controller
    from env_v7 import V7Env

    class Rec(V7Env):
        def _learner_obs(self, raw):
            self._raw = np.asarray(raw, float).copy()
            return super()._learner_obs(raw)

    env = Rec(CM.v7_config())
    CM.push_state(env)
    clock = {'t': 0.0}
    v05cfg = json.loads((Path(str(CM.V05A) + '_config.json')).read_text())
    spec = ('v06b', str(CM.PARENT_FILES['v05a_zip']), str(CM.PARENT_FILES['v05a_vecnormalize']), str(CM.PARENT_FILES['a2_zip']), 1.0,
            str(CM.PARENT_FILES['b3a_zip']), 1.0)
    comp, vn = B.load_b(spec, lambda p, c: G.load_policy(p, c), v05cfg, lambda: clock['t'])
    port = Controller(CM.PKG / 'portable' / 'v06b3a_300k')
    worst = {'vs_v06_code': 0.0, 'vs_portable': 0.0}
    n = 0
    for prof, pl, seed in (('native', 'v7_shell', 9_050_001), ('native', 'v7_cad', 9_050_002), ('pi', 'v7_shell', 9_050_003), ('pi', 'v7_cad', 9_050_004)):
        P = VE.PROFILES[prof]
        env.set_eval(pl, CM.EVAL_KG, P['v'], P['accel'], P['seconds'])
        env.reset(seed=seed)
        while True:
            raw, t = env._raw.copy(), env.env.episode.t
            clock['t'] = t
            a_ref = comp.predict(vn.normalize_obs(raw[None]))[0][0]
            a_port = port.act(raw, t)
            _, _, term, trunc, _ = env.step(np.zeros(8))
            a = env.last_parts['a']
            worst['vs_v06_code'] = max(worst['vs_v06_code'], float(np.abs(a - a_ref).max()))
            worst['vs_portable'] = max(worst['vs_portable'], float(np.abs(a - a_port).max()))
            n += 1
            if term or trunc:
                break
    check('4_v06_parity_identical_inputs', worst['vs_v06_code'] < 1e-6 and worst['vs_portable'] < 1e-5,
          {'ticks': n, 'max_abs_action_diff': worst, 'note': 'float32 network arithmetic: < 1e-6 = rounding only (V7Env uses V06-B3-A training-env arithmetic)'})


def init_model_zip():
    from stable_baselines3 import PPO
    import torch as th
    import v06_startup as S
    import v7_train as T
    OUT.mkdir(parents=True, exist_ok=True)
    m = PPO.load(str(CM.PARENT_FILES['b3a_zip']), device='cpu')
    S.zero_actor_output(m.policy)
    with th.no_grad():
        m.policy.log_std.fill_(np.log(T.learner_std()))
    p = OUT / 'v7_init'
    m.save(str(p) + '.zip', exclude=['train'])
    return p, m


def c5_init(P):
    stem, m = init_model_zip()
    from env_v7 import V7Env
    env = V7Env(CM.v7_config())
    CM.push_state(env)
    mx, nobs = 0.0, 0
    for k in range(8):
        prof = ('native', 'pi')[k % 2]
        Pp = VE.PROFILES[prof]
        env.set_eval(('v7_shell', 'v7_cad')[k // 2 % 2], CM.EVAL_KG, Pp['v'], Pp['accel'], Pp['seconds'])
        obs, _ = env.reset(seed=9_050_100 + k)
        while True:
            a = m.predict(obs[None], deterministic=True)[0][0]
            mx = max(mx, float(np.abs(a).max()))
            nobs += 1
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
    tasks = [dict(policy=pol, profile=prof, placement=pl, kg=CM.EVAL_KG, seed=s, trace=True)
             for pol in ('V06', f'V7:{stem}.zip') for prof in VE.PROFILES for pl in ('v7_shell', 'v7_cad') for s in (9_050_200, 9_050_201, 9_050_202)]
    rows = P.map(VE.run, tasks, chunksize=1)
    key = lambda r: (r['profile'], r['placement'], r['seed'])
    A = {key(r): r for r in rows if r['policy'] == 'V06'}
    same, n = True, 0
    for r in rows:
        if r['policy'] == 'V06':
            continue
        b = A[key(r)]
        for k in r['trace']:
            if k == 'e_abs':
                continue
            if not np.array_equal(np.asarray(r['trace'][k]), np.asarray(b['trace'][k])):
                same = False
        n += 1
    check('5_v7_init_reproduces_v06', mx == 0.0 and same, {'observations': nobs, 'max_abs_e': mx, 'episode_pairs_bit_identical': n if same else 'NO',
                                                          'init_zip': str(stem) + '.zip'})
    return stem


def c6_dry():
    import v7_train as T
    ok, rep = T.dry_run()
    check('6_training_dry_run', ok, rep['checks'])


def c7_monitor(stem):
    import v7_train as T
    sch = T.V7Schedule(OUT / 'monitor_test', CM.v7_config(), 100_000, workers=8)
    sch.model = None
    rec = sch.evaluate_checkpoint(str(stem))
    if sch.pool is not None:
        sch.pool.close()
        sch.pool.join()
    zero = all(abs(rec[p]['paired'][k]['mean']) < 1e-12 for p in VE.PROFILES for k in rec[p]['paired'] if np.isfinite(rec[p]['paired'][k]['mean']))
    check('7_monitor_on_initial_model', rec['verdict'] == 'SAFE' and zero,
          {'verdict': rec['verdict'], 'score': rec['score'], 'score_v06': rec['score_v06'], 'all_paired_deltas_zero': zero,
           'episodes_per_policy': {p: rec[p]['cand']['n'] for p in VE.PROFILES}})
    (OUT / 'monitor_initial.json').write_text(json.dumps(rec, indent=1, default=float) + '\n')


def c8_throughput():
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from env_v7 import make_env
    venv = SubprocVecEnv([make_env(CM.v7_config(), i, 0) for i in range(8)])
    CM.push_state(venv)
    venv.reset()
    t0 = time.time()
    n = 300
    for _ in range(n):
        venv.step(np.zeros((8, 8), np.float32))
    sps = 8 * n / (time.time() - t0)
    venv.close()
    import v7_train as T
    hours = T.MAX_DEFAULT / sps / 3600
    check('8_throughput_ffmpeg', sps > 200 and shutil.which('ffmpeg') is not None,
          {'env_steps_per_s_8_workers': sps, 'collection_hours_for_default_budget': hours,
           'note': 'excludes PPO updates and monitor evaluations (V06-B3-A: 500k steps in 0.53 h end to end)', 'ffmpeg': shutil.which('ffmpeg'),
           'cpus': os.cpu_count()})


def main():
    global OUT
    if '--out' in sys.argv:
        OUT = Path(sys.argv[sys.argv.index('--out') + 1]).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    c1_parents()
    c2_integrity()
    c3_stub()
    c4_parity()
    with VE.pool(8) as P:
        stem = c5_init(P)
    c6_dry()
    c7_monitor(stem)
    c8_throughput()
    ok = all(r['pass'] for r in R.values())
    R['summary'] = {'ok': ok, 'minutes': (time.time() - t0) / 60, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
    (OUT / 'preflight.json').write_text(json.dumps(R, indent=1, default=float) + '\n')
    print('PREFLIGHT OK' if ok else 'PREFLIGHT FAILED', f"({R['summary']['minutes']:.1f} min)")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
