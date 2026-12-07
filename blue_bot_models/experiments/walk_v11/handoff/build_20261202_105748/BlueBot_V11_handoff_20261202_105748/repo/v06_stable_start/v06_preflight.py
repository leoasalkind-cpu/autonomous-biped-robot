#!/usr/bin/env python3
"""V06 preflight (NO TRAINING: no PPO update anywhere; builds, evaluates and checks only). ~2-3 min.

    .venv/bin/python v06_stable_start/v06_preflight.py --out /tmp/v06_preflight
Exit code 0 only if every check passes. Writes <out>/preflight.json.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import v06_train as T  # noqa: E402  (sets paths)
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402

RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return ok


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def existing_v06_runs(rv):
    """Every runs_v2/v06_* path counts as an existing V06 run EXCEPT the preflight's own diagnostic output folders
    (directories named v06_preflight_<stamp>, written by run_v06a.sh before this check runs). The real run directories
    and their logs are additionally named explicitly. -> (existing runs, ignored preflight folders)"""
    rv = Path(rv)
    exist = {str(p) for p in rv.glob('v06_*') if not (p.is_dir() and p.name.startswith('v06_preflight_'))}
    exist |= {str(rv / n) for n in ('v06_A_startup', 'v06_B_speed', 'v06_A_startup.log', 'v06_B_speed.log') if (rv / n).exists()}
    return sorted(exist), sorted(p.name for p in rv.glob('v06_preflight_*') if p.is_dir())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    reg = json.loads((ROOT / 'model_registry' / 'V06_stable_start.json').read_text())
    # 1-2 parent integrity
    files = reg['parent']['files']
    check('parent files exist (V05-A 450K zip, vecnormalize, curriculum, config)', all(Path(f).exists() for f in files.values()), str(T.PARENT))
    bad = [k for k, f in files.items() if sha(f) != reg['parent']['sha256'][k]]
    check('parent sha256 unchanged vs registry', not bad, f'mismatch: {bad}' if bad else 'all 4 match')
    # 3 seeds
    earlier = [(1_700_000, 1_999_999), (2_100_000, 2_719_999), (3_100_000, 3_699_999), (4_000_000, 4_699_999)]
    import v06_post as P  # noqa: F401  (registers V06B seed sets)
    sets = {k: v for k, v in C.SEEDS.items()}
    spans = {k: (b, b + 13 * 1000 + 999) for k, b in sets.items()}
    overlap_old = [k for k, (lo, hi) in spans.items() if any(lo <= e_hi and hi >= e_lo for e_lo, e_hi in earlier)]
    overlap_new = [(x, y) for x in spans for y in spans if x < y and spans[x][0] <= spans[y][1] and spans[y][0] <= spans[x][1]]
    check('V06 seed sets disjoint from every earlier set and from each other', not overlap_old and not overlap_new,
          f'{ {k: v for k, v in sets.items()} }; old overlaps {overlap_old}, mutual {overlap_new}')
    # 4 diagnosis artefacts
    d1, d2 = HERE / 'results' / 'diag_startup.json', HERE / 'results' / 'diag_standability.json'
    check('diagnosis results present', d1.exists() and d2.exists(), f'{d1.name}, {d2.name}')
    # 5 window / composition
    w = [S.window(x) for x in (0.0, 1.5, 2.0, 2.5, 3.0)]
    a_ = np.linspace(-0.9, 0.9, 8)
    check('startup window 1 -> cosine -> 0 and zero correction = base action', np.allclose(w, [1, 1, 0.5, 0, 0]) and np.array_equal(S.compose(a_, np.zeros(8), 0.3), a_),
          f'w = {w}')
    # 6 PPO / std / protection limits
    rej = []
    for argv in (['--lr', '1e-4'], ['--clip-range', '0.2'], ['--target-kl', '0.02'], ['--init-std', '0.2']):
        try:
            T.check_args(T.parser().parse_args(['--run-dir', '/tmp/v06_x'] + argv))
            rej.append(False)
        except SystemExit:
            rej.append(True)
    try:
        T.check_args(T.parser().parse_args(['--run-dir', str(ROOT / 'runs_v2' / 'v05_A_cons' / 'x')]))
        prot = False
    except SystemExit:
        prot = True
    check('conservative PPO limits and protected run directories enforced', all(rej) and prot, f'rejected {rej}, protected {prot}')
    exist, skipped = existing_v06_runs(ROOT / 'runs_v2')
    check('no V06 run directory exists yet (nothing overwritten)', not exist,
          f"{exist or 'none'}; preflight output folders ignored: {skipped or 'none'}")
    # 7 dry run (real envs, policies, normalizer)
    ok_dry = T.dry_run(T.parser().parse_args(['--run-dir', str(out / 'dry'), '--dry-run']))
    check('trainer dry run (zero correction, critic = V05-A, frozen base = V05-A, config identical except v06)', ok_dry)
    # 8 env costs: level 0 -> no startup cost; level 1 + zero correction -> the lunge costs; resampling happens
    from v06_env import V06StartupEnv
    cfg_d = T.v06_config()
    rows = {}
    for lam in (0.0, 1.0):
        e = V06StartupEnv(cfg_d)
        e.set_curriculum_state(json.loads(T.source_files()[2].read_text())); e.set_speed_cap(0.065)
        e.set_ss_state({'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 1.0}); e.set_v04_level(1.0); e.set_v06_level(lam)
        R, costs, kinds = [], [], []
        for k in range(10):
            e.reset(seed=900 + k)
            tot = 0.0
            while True:
                _, r, te, tr, info = e.step(np.zeros(8))
                tot += r
                if te or tr:
                    break
            R.append(tot); kinds.append(info['v06']['kind'])
            costs.append(sum(v for kk, v in info['v06'].items() if kk.startswith('cost_')))
        rows[lam] = {'returns': R, 'costs': costs, 'kinds': kinds, 'stats': e.v06_stats()}
    dR = np.array(rows[0.0]['returns']) - np.array(rows[1.0]['returns'])
    check('startup costs enter only through the level (identical episodes; difference = level x cost)',
          np.allclose(dR, rows[1.0]['costs'], atol=1e-6) and max(rows[1.0]['costs']) > 1.0,
          f"V05-A's own lunge costs {np.mean(rows[1.0]['costs']):.1f} per startup at level 1; starts {rows[1.0]['stats']}")
    # 9-10 composite == V05-A in the official evaluator; unstandable marking identical
    import v06_eval as VV
    from stable_baselines3.common.vec_env import DummyVecEnv
    model, venv, *_ = T.build(T.parser().parse_args(['--run-dir', '/tmp/x']), None, 1, DummyVecEnv)
    zero = out / 'zero_correction.zip'
    model.save(str(zero), exclude=['train'])
    venv.close()
    pool = mp.get_context('spawn').Pool(a.workers)
    pols = {'v05a': ((str(C.V05A) + '.zip', str(C.V05A) + '_vecnormalize.pkl'), 'v2', 0.065), 'v06zero': (S.spec(str(zero)), 'v2', 0.065)}
    mism, n, same_unst = 0, 0, True
    for start, secs in (('robot', 6.0), ('legacy', 10.0)):
        res = VV.evaluate(pols, VV.seed_set('V06_DEV', 1, VV.GOAL_CELLS, offset=490), pool, start=start, seconds_goal=secs)
        for c in res['v05a']:
            for ra, rb in zip(res['v05a'][c], res['v06zero'][c]):
                n += 1
                mism += sum(not (ra[k] == rb[k] or (isinstance(ra[k], float) and math.isnan(ra[k]) and math.isnan(rb[k])))
                            for k in ('unsafe', 'forward_m', 'td', 'hard25', 'st_pitch_max', 'st_surge_mm_06', 'standable'))
        u = [{(c, r['seed']) for c, rows_ in by.items() for r in rows_ if r['standable'] < 0.5} for by in res.values()]
        same_unst &= u[0] == u[1]
    check('composite with zero correction == V05-A in the official evaluator (both start protocols)', mism == 0, f'{n} paired episodes, {mism} mismatching values')
    check('unstandable robot starts flagged identically for every policy', same_unst)
    # 11 guard logic
    base = {'unsafe_goal': 0.15, 'st_stop2s': 0.05, 'st_pitch_min': -0.3, 'st_surge_mm_06': 33.0, 'first_step_success': 0.85, 'hard25_per_td': 0.001,
            'forward_m': 0.30, 'stall': 0.1, 'broke_rate': 0.0, 'unsafe_late': 0.08, 'cadence_steps_s': 3.2, 'unsafe_stiffslow3': 0.2}
    bl = dict(base, forward_m=1.06)
    good = T.guard_decision(dict(base, st_surge_mm_06=5.0), dict(bl), base, bl, False)
    badu = T.guard_decision(base, dict(bl, unsafe_goal=0.25), base, bl, False)
    stop = T.guard_decision(base, dict(bl, unsafe_goal=0.25), base, bl, True)
    stall = T.guard_decision(dict(base, stall=0.2, forward_m=0.1), bl, base, bl, False)
    nan = T.guard_decision(dict(base, st_pitch_min=float('nan')), bl, base, bl, False)
    check('guard: healthy passes, unsafe / stall / refusing-to-walk / NaN are BAD, two BAD in a row stop',
          (not good[0]) and badu[0] and stop[4] and stall[0] and nan[0], f'stall reasons: {stall[2]}')
    # 12 schedule save + development guard on the real stack (tiny dev set)
    from stable_baselines3.common.logger import configure
    model, venv, cfg_d, info, v4, _ = T.build(T.parser().parse_args(['--run-dir', '/tmp/x']), None, 1, DummyVecEnv)
    model.set_logger(configure(None, []))
    sdir = out / 'sched'
    sch = T.V06Schedule(sdir, cfg_d, every=50_000, workers=a.workers, dev={'robot_n': 1, 'legacy_n': 1, 'robot_s': 4.0})
    sch.init_callback(model)
    sch.origin, sch.num_timesteps = 0, 50_000
    (sdir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    stem = sch._save()
    sch.pool = pool
    sch._guard(stem)
    sch._write()
    sch.pool = None
    venv.close()
    need = [Path(str(stem) + s) for s in ('.zip', '_vecnormalize.pkl', '_config.json', '_v06.json')] + [sdir / 'metrics.csv', sdir / 'baselines_dev.json', sdir / 'v06_state.json']
    check('checkpoint files + development guard on the real evaluator', all(p.exists() for p in need), f"{[p.name for p in need if not p.exists()] or 'all written'}")
    pool.close(); pool.join()
    # 13 V06-B prepared and locked
    import subprocess
    py = str(ROOT / '.venv' / 'bin' / 'python')
    r1 = subprocess.run([py, str(HERE / 'v06b_train.py'), '--run-dir', str(out / 'v06b_should_not_exist')], capture_output=True, text=True)
    r2 = subprocess.run([py, str(HERE / 'v06b_train.py'), '--run-dir', str(out / 'v06b_dry'), '--dry-run', '--module', str(zero)], capture_output=True, text=True)
    locked = (HERE / 'results' / 'V06A_PASSED.json').exists() or ('locked' in (r1.stdout + r1.stderr) and r1.returncode != 0)
    check('V06-B launcher refuses until V06-A passes; V06-B dry run OK', locked and 'DRY RUN OK' in r2.stdout and not (out / 'v06b_should_not_exist').exists(),
          (r1.stdout + r1.stderr).strip().splitlines()[-1] if (r1.stdout + r1.stderr).strip() else '')
    # 14 registry
    check('registry entry V06 present, status prepared', 'V06-A' in reg['stages'] and reg['status'].startswith('prepared'), reg['status'])
    ok = all(r['ok'] for r in RESULTS)
    (out / 'preflight.json').write_text(json.dumps({'ok': ok, 'checks': RESULTS, 'seconds': time.time() - t0}, indent=1, default=str))
    shutil.rmtree(out / 'dry', ignore_errors=True)
    print(f"PREFLIGHT {'OK' if ok else 'FAILED'}: {sum(r['ok'] for r in RESULTS)}/{len(RESULTS)} checks in {time.time() - t0:.0f} s -> {out / 'preflight.json'}")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
