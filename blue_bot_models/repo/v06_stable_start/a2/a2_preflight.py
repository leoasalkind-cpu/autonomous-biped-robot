#!/usr/bin/env python3
"""V06-A2 preflight (NO TRAINING: no PPO update anywhere; builds, evaluates and checks only). ~1 min.

    .venv/bin/python v06_stable_start/a2/a2_preflight.py --out runs_v2/v06a2_preflight_<stamp>
Exit code 0 only if every check passes. Writes <out>/preflight.json.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import a2_train as A  # noqa: E402  (paths)
import v06_train as T  # noqa: E402
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
import a2_eval as AE  # noqa: E402

ROOT = V6.parent
RES = []


def check(name, ok, detail=''):
    RES.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def existing_a2_runs(rv):
    """runs_v2 paths that would mean an A2 run already happened; the preflight's own output folders
    (directories named v06a2_preflight_*) are ignored."""
    rv = Path(rv)
    found = {str(p) for p in rv.glob('v06_A2*')} | {str(p) for p in rv.glob('v06a2_*') if not (p.is_dir() and p.name.startswith('v06a2_preflight_'))}
    found = {f for f in found if not Path(f).name.startswith('v06a2_sequence')}           # the launcher's own log
    return sorted(found)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    reg = json.loads((ROOT / 'model_registry' / 'V06_stable_start.json').read_text())
    bad = [k for k, f in reg['parent']['files'].items() if not Path(f).exists() or sha(f) != reg['parent']['sha256'][k]]
    check('V05-A 450K parent files present and sha256 unchanged', not bad, f'mismatch {bad}' if bad else 'all 4 match')
    ia = reg['stages']['V06-A2']['init_actor']
    check('V06-A 350K (actor initialisation) present and sha256 unchanged', Path(ROOT / ia['path']).exists() and sha(ROOT / ia['path']) == ia['sha256'], ia['path'])
    # seeds
    earlier = [(1_700_000, 1_999_999), (2_100_000, 2_719_999), (3_100_000, 3_699_999), (4_000_000, 4_699_999), (5_000_000, 5_999_999)]
    a2s = {k: v for k, v in C.SEEDS.items() if k.startswith('V06A2')}
    spans = {k: (b, b + 13 * 1000 + 999) for k, b in a2s.items()}
    ov = [k for k, (lo, hi) in spans.items() if any(lo <= h and hi >= l_ for l_, h in earlier)]
    mut = [(x, y) for x in spans for y in spans if x < y and spans[x][0] <= spans[y][1] and spans[y][0] <= spans[x][1]]
    check('V06-A2 seed sets disjoint from every earlier set (incl. V06-A locked final 5.6M) and from each other', not ov and not mut, str(a2s))
    check('V06-A2 diagnosis present (diag_a2.json, summary, traces, plots)',
          all((V6 / 'results' / f).exists() for f in ('diag_a2.json', 'diag_a2_summary.json', 'diag_a2_traces.json', 'diag_a2.md', 'diag_a2_com.png')))
    # limits / protection
    rej = []
    for argv in (['--lr', '1e-4'], ['--clip-range', '0.2'], ['--target-kl', '0.02'], ['--init-std', '0.2'], ['--timesteps', '600000']):
        try:
            A.check_args(A.parser().parse_args(['--run-dir', '/tmp/a2_x'] + argv)); rej.append(False)
        except SystemExit:
            rej.append(True)
    prot = []
    for d in ('v06_A_startup/x', 'v05_A_cons'):
        try:
            A.check_args(A.parser().parse_args(['--run-dir', str(ROOT / 'runs_v2' / d)])); prot.append(False)
        except SystemExit:
            prot.append(True)
    check('PPO limits, 500k budget cap and protected runs (incl. V06-A) enforced', all(rej) and all(prot), f'rejected {rej}, protected {prot}')
    ex = existing_a2_runs(ROOT / 'runs_v2')
    check('no V06-A2 run exists yet (nothing overwritten; preflight folders ignored)', not ex, str(ex))
    check('V06-A run preserved', (ROOT / 'runs_v2' / 'v06_A_startup' / 'DONE.json').exists() and (V6 / 'results' / 'FINAL_LOCK.json').exists())
    # dry run
    ok = A.dry_run(A.parser().parse_args(['--run-dir', str(out / 'dry'), '--dry-run']))
    check('A2 dry run (applied correction == V06-A 350K at step 0, critic == V05-A, config identical except v06 / v06a2)', ok)
    # objective replay: V05-A (zero correction) vs the demonstrated fix (V05-A's sagittal residual cancelled for 0.6 s)
    from a2_env import V06A2Env
    cfg_d = A.a2_config()
    env = V06A2Env(cfg_d)
    env.set_curriculum_state(json.loads(T.source_files()[2].read_text())); env.set_speed_cap(0.065)
    env.set_ss_state({'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 1.0}); env.set_v04_level(1.0); env.set_v06_level(1.0)
    stats = {'zero': [], 'cancel': []}
    for mode in ('zero', 'cancel'):
        for k in range(12):
            env.reset(seed=7000 + k)
            while True:
                d = np.zeros(8)
                if mode == 'cancel' and env.env.episode.t < env.a2['early_s']:      # the demonstrated fix, held over the whole early window
                    d[C.SAG] = -env._a_base[C.SAG] / env.k
                _, r, te, tr, info = env.step(d)
                if te or tr:
                    break
            v = info['v06']
            if v['kind'] == 'robot':
                stats[mode].append(v)
    z, c = stats['zero'], stats['cancel']
    m = lambda L, k: float(np.mean([x[k] for x in L]))
    early_z, early_c = m(z, 'cost_vel') + m(z, 'cost_disp'), m(c, 'cost_vel') + m(c, 'cost_disp')
    check('objective: early-motion cost dominates attitude for V05-A and drops >= 80 % when the lunge is removed over the early window',
          early_z >= 2.0 * m(z, 'cost_att') and early_c <= 0.2 * early_z and m(c, 'surge06_mm') < 0.3 * m(z, 'surge06_mm'),
          f"V05-A: vel {m(z, 'cost_vel'):.1f} + disp {m(z, 'cost_disp'):.1f} vs att {m(z, 'cost_att'):.1f}, lift {m(z, 'cost_lift'):.1f}, surge {m(z, 'surge06_mm'):.1f} mm; "
          f"cancelled: early {early_c:.1f}, surge {m(c, 'surge06_mm'):.1f} mm ({len(z)} / {len(c)} robot starts)")
    # composite compatibility in the official evaluator: zero (V06-A, 4-tuple) == V05-A; untrained A2 (5-tuple, K 1.0) == V06-A 350K
    from stable_baselines3.common.vec_env import DummyVecEnv
    m6, v6, *_ = T.build(T.parser().parse_args(['--run-dir', '/tmp/x']), None, 1, DummyVecEnv)
    z6 = out / 'zero_v06a.zip'; m6.save(str(z6), exclude=['train']); v6.close()
    m2, v2, *_ = A.build(A.parser().parse_args(['--run-dir', '/tmp/x']), None, 1, DummyVecEnv)
    u2 = out / 'untrained_a2.zip'; m2.save(str(u2), exclude=['train']); v2.close()
    pool = mp.get_context('spawn').Pool(a.workers)
    pols = {'v05a': ((str(C.V05A) + '.zip', str(C.V05A) + '_vecnormalize.pkl'), 'v2', 0.065), 'v06zero': (S.spec(str(z6)), 'v2', 0.065),
            'v06a350': (S.spec(str(AE.V06A_350K)), 'v2', 0.065), 'a2untrained': (S.spec(str(u2), A.K_A2), 'v2', 0.065)}
    mism1 = mism2 = n = 0
    hofin = True
    for start, secs in (('robot', 6.0), ('legacy', 6.0)):
        res = AE.evaluate(pols, AE.seed_set('V06A2_DEV', 1, AE.VV.GOAL_CELLS, offset=490), pool, start=start, seconds_goal=secs)
        for cl in res['v05a']:
            for r0, r1, r2, r3 in zip(res['v05a'][cl], res['v06zero'][cl], res['v06a350'][cl], res['a2untrained'][cl]):
                n += 1
                eq = lambda x, y: x == y or (isinstance(x, float) and math.isnan(x) and math.isnan(y))
                for k_ in ('unsafe', 'forward_m', 'td', 'st_pitch_max', 'st_surge_mm_06'):
                    mism1 += not eq(r0[k_], r1[k_])                                    # same 4-tuple code path: bit-exact
                # K-rescaled weights differ from V06-A's by float32 rounding (~1e-8 in the action, dry run); a chaotic 6 s
                # rollout amplifies that, so: same outcome, startup metrics within 1e-3, final distance within 1 cm
                mism2 += int(r2['unsafe'] != r3['unsafe'])
                mism2 += sum(not (eq(r2[k_], r3[k_]) or abs(r2[k_] - r3[k_]) <= 1e-3 * max(1.0, abs(r2[k_]))) for k_ in ('st_pitch_max', 'st_surge_mm_06', 'st_vx_peak_06'))
                mism2 += int(not abs(r2['forward_m'] - r3['forward_m']) <= 0.01)
                hofin &= all(np.isfinite(r3[k_]) for k_ in AE.HO_KEYS) or r3['unsafe'] > 0
    check('evaluator: V06-A zero correction == V05-A (exact); untrained A2 (K 1.0) == V06-A 350K (K 0.6) up to float32 rounding, both protocols', mism1 == 0 and mism2 == 0,
          f'{n} paired episodes; mismatches {mism1} / {mism2}')
    check('handover metrics recorded', hofin)
    # guard + progress logic
    base = {'unsafe_goal': 0.15, 'st_stop2s': 0.05, 'st_pitch_min': -0.3, 'st_surge_mm_06': 40.0, 'first_step_success': 0.85, 'hard25_per_td': 0.001,
            'forward_m': 0.30, 'stall': 0.1, 'broke_rate': 0.0, 'unsafe_late': 0.08, 'cadence_steps_s': 3.2, 'unsafe_stiffslow3': 0.2, 'ho_rate_p_peak': 35.0, 'ho_osc_p': 4.8}
    bl = dict(base, forward_m=1.06)
    g_ok = A.guard_a2(dict(base, st_surge_mm_06=15.0), bl, base, bl, False)
    g_ho = A.guard_a2(dict(base, ho_rate_p_peak=50.0), bl, base, bl, False)
    g_osc = A.guard_a2(dict(base, ho_osc_p=5.5), bl, base, bl, False)
    check('guard: healthy passes; handover pitch-rate / oscillation regressions are BAD', (not g_ok[0]) and g_ho[0] and g_osc[0], f'{g_ho[2]}; {g_osc[2]}')
    from stable_baselines3.common.logger import configure
    model, venv, cfg_d, info, v4, _, _ = A.build(A.parser().parse_args(['--run-dir', '/tmp/x']), None, 1, DummyVecEnv)
    model.set_logger(configure(None, []))
    sdir = out / 'sched'
    (sdir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    sch = A.A2Schedule(sdir, cfg_d, workers=a.workers, dev={'robot_n': 1, 'legacy_n': 1, 'robot_s': 4.0})
    sch.init_callback(model)
    sch.origin, sch.num_timesteps = 0, 150_000
    stem = sch._save()
    sch.pool = pool
    sch._guard(stem)
    sch._write()
    sch.pool = None
    venv.close()
    need = [Path(str(stem) + s_) for s_ in ('.zip', '_vecnormalize.pkl', '_config.json', '_v06.json')] + [sdir / f for f in ('metrics.csv', 'baselines_dev.json', 'a2_state.json')]
    st = json.loads((sdir / 'a2_state.json').read_text())
    pr = st['progress'][0] if st['progress'] else {}
    check('checkpoint files, development guard with V05-A + V06-A 350K baselines, 150k progress decision recorded',
          all(p_.exists() for p_ in need) and pr.get('at') == 150_000 and (pr.get('ok') or bool(st['stopped'])),
          f"progress {pr}; stopped {st['stopped']}")
    pool.close(); pool.join()
    # V06-B still locked, compatible with a K 1.0 module
    py = str(ROOT / '.venv' / 'bin' / 'python')
    r1 = subprocess.run([py, str(V6 / 'v06b_train.py'), '--run-dir', str(out / 'v06b_should_not_exist')], capture_output=True, text=True)
    locked = not (V6 / 'results' / 'V06A_PASSED.json').exists() and r1.returncode != 0 and 'locked' in (r1.stdout + r1.stderr)
    check('V06-B speed training still locked (no startup model has passed)', locked and not (out / 'v06b_should_not_exist').exists(),
          (r1.stdout + r1.stderr).strip().splitlines()[-1] if (r1.stdout + r1.stderr).strip() else '')
    check('registry: V06-A2 stage prepared, V06-A result kept', reg['stages'].get('V06-A2', {}).get('status', '').startswith('prepared')
          and 'V06-A' in reg.get('results', {}), reg['status'])
    ok = all(r['ok'] for r in RES)
    (out / 'preflight.json').write_text(json.dumps({'ok': ok, 'checks': RES, 'seconds': time.time() - t0}, indent=1, default=str))
    print(f"PREFLIGHT {'OK' if ok else 'FAILED'}: {sum(r['ok'] for r in RES)}/{len(RES)} checks in {time.time() - t0:.0f} s -> {out / 'preflight.json'}")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
