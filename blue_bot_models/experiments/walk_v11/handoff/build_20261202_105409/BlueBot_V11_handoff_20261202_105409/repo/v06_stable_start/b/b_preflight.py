#!/usr/bin/env python3
"""V06-B2 preflight (NO TRAINING: no PPO update anywhere; builds, evaluates and checks only). ~1-2 min.

    .venv/bin/python v06_stable_start/b/b_preflight.py --out runs_v2/v06b2_preflight_<stamp>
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
for p in (str(V6), str(V6 / 'a2'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import b_train as BT  # noqa: E402
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
import a2_eval as AE  # noqa: E402
import b_common as B  # noqa: E402

ROOT = V6.parent
RES = []


def check(name, ok, detail=''):
    RES.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def existing_b2_runs(rv):
    """runs_v2 paths meaning a V06-B2 run already happened; the preflight's own folders (v06b2_preflight_*) and the launcher's
    log (v06b2_sequence_*) are ignored."""
    rv = Path(rv)
    found = {str(p) for p in rv.glob('v06_B2*')} | {str(p) for p in rv.glob('v06b2_*')
                                                     if not (p.is_dir() and p.name.startswith('v06b2_preflight_')) and not p.name.startswith('v06b2_sequence')}
    return sorted(found)


class _Stub:
    def __init__(self):
        self.calls = []

    def env_method(self, name, *args):
        self.calls.append((name, args))
        return [args[0] if args else None]

    def record(self, *a, **k):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    reg = json.loads((ROOT / 'model_registry' / 'V06_stable_start.json').read_text())
    st = reg['stages']['V06-B2']
    bad = [k for k, f in st['parent']['files'].items() if not (ROOT / f).exists() or sha(ROOT / f) != st['parent']['sha256'][k]]
    check('V06-A2 400K files (zip, vecnormalize, config, v06.json), V05-A base and V06A_PASSED.json unchanged (sha256 vs registry)', not bad,
          f'mismatch {bad}' if bad else f"{len(st['parent']['files'])} files match")
    P = json.loads(B.PASSED.read_text())
    rv = json.loads((Path(P['review']) / 'review.json').read_text())
    sp = B.a2_spec()
    check('parent = V06-A2 checkpoint_400k, promoted (its review passed), startup gain 1.0', rv['passed'] and P['stage'] == 'V06-A2'
          and Path(sp[1]).name == 'checkpoint_400k.zip' and 'v06_A2_startup' in sp[1] and S.spec_k(sp) == 1.0, f"{sp[1]} K {S.spec_k(sp)}")
    bs = B.b_spec(None)
    check('V06-B composite uses the V06-A2 controller, never V06-A 350K', bs[3] == sp[1] and 'v06_A_startup' not in json.dumps(bs) and bs[4] == 1.0, str(bs[3]))
    earlier = [(1_700_000, 1_999_999), (2_100_000, 2_719_999), (3_100_000, 3_699_999), (4_000_000, 4_699_999), (5_000_000, 5_999_999), (6_000_000, 6_619_999)]
    bsets = {k: v for k, v in C.SEEDS.items() if k.startswith('V06B2') or k == 'V06B_PROBE'}
    spans = {k: (b, b + 13 * 1000 + 999) for k, b in bsets.items()}
    ov = [k for k, (lo, hi) in spans.items() if any(lo <= h and hi >= l_ for l_, h in earlier)]
    mut = [(x, y) for x in spans for y in spans if x < y and spans[x][0] <= spans[y][1] and spans[y][0] <= spans[x][1]]
    check('V06-B2 seed sets disjoint from every earlier set (incl. all earlier locked finals) and from each other', not ov and not mut, str(bsets))
    check('speed probe present (V06-A2 commanded at 0.065-0.080)', (V6 / 'results' / 'diag_b_speed.json').exists())
    rej = []
    for argv in (['--lr', '1e-4'], ['--clip-range', '0.2'], ['--target-kl', '0.02'], ['--init-std', '0.2'], ['--timesteps', '2000000'],
                 ['--start-stage', '0.075']):
        try:
            BT.check_args(BT.parser().parse_args(['--run-dir', '/tmp/b_x'] + argv)); rej.append(False)
        except SystemExit:
            rej.append(True)
    prot = []
    for d in ('v06_A2_startup/x', 'v06_A_startup', 'v05_A_cons'):
        try:
            BT.check_args(BT.parser().parse_args(['--run-dir', str(ROOT / 'runs_v2' / d)])); prot.append(False)
        except SystemExit:
            prot.append(True)
    try:
        BT.check_args(BT.parser().parse_args(['--run-dir', str(ROOT / 'runs_v2' / 'v06_B2_speed'), '--init-from', str(ROOT / 'runs_v2' / 'v06_B2_speed' / 'checkpoints' / 'checkpoint_50k.zip')]))
        same_dir = False
    except SystemExit:
        same_dir = True
    check('PPO limits, budget cap, extension rules and protected runs (V06-A2, V06-A, V05-A) enforced', all(rej) and all(prot) and same_dir,
          f'rejected {rej}, protected {prot}, extension into the same directory refused {same_dir}')
    ex = existing_b2_runs(ROOT / 'runs_v2')
    check('no V06-B2 run exists yet (nothing overwritten; preflight folders / launcher log ignored)', not ex, str(ex))
    ok = BT.dry_run(BT.parser().parse_args(['--run-dir', str(out / 'dry'), '--dry-run']))
    check('dry run: residual 0, composite == V06-A2 bit-for-bit, critic == V05-A, config == V06-A2 except v05.cap_max + v06b2', ok)
    # startup window preserved whatever the residual does: a random (nonzero) cruise module
    class RandMod:
        def delta(self, x):
            return np.random.default_rng(int(abs(x[0, 0]) * 1e6) % 2**31).uniform(-1, 1, (x.shape[0], 8))
    rng = np.random.default_rng(0)
    a_b, d_s, rho = rng.uniform(-0.6, 0.6, 8), rng.uniform(-0.3, 0.3, 8), rng.uniform(-1, 1, 8)
    early = max(float(np.abs(B.compose_b(a_b, d_s, 1.0, rho, 1.0, t) - S.compose(a_b, d_s, t, 1.0)).max()) for t in np.arange(0.0, 1.5001, 0.02))
    late = max(float(np.abs(B.compose_b(a_b, d_s, 1.0, rho, 1.0, t) - np.clip(a_b + rho, -1, 1)).max()) for t in np.arange(2.5, 4.0, 0.02))
    ts = np.arange(0.0, 3.0, 0.02)
    seq = np.array([B.compose_b(a_b, d_s, 1.0, rho, 1.0, t) for t in ts])
    jump = float(np.abs(np.diff(seq, axis=0)).max())
    check('startup window: 0-1.5 s identical to V06-A2 even with a nonzero residual; after 2.5 s base + residual only; cross-fade continuous',
          early == 0.0 and late < 1e-12 and jump < 0.1, f'max diff 0-1.5 s {early}, after 2.5 s {late:.1e}, largest 20 ms step during the fade {jump:.3f}')
    # evaluator: untrained V06-B == V06-A2 at matched commands, both protocols (bit-exact)
    from stable_baselines3.common.vec_env import DummyVecEnv
    m, v, *_ = BT.build(BT.parser().parse_args(['--run-dir', '/tmp/x']), None, 1, DummyVecEnv)
    zb = out / 'untrained_v06b.zip'; m.save(str(zb), exclude=['train']); v.close()
    pool = mp.get_context('spawn').Pool(a.workers)
    mism, n, keys = 0, 0, ('unsafe', 'forward_m', 'td', 'hard25', 'cruise_mps', 'st_pitch_max', 'st_surge_mm_06', 'ho_rate_p_peak', 'standable')
    for vcmd in (0.065, 0.075):
        pols = {'a2': (sp, 'v2', vcmd), 'b0': (B.b_spec(zb), 'v2', vcmd)}
        for start, secs in (('robot', 8.0), ('legacy', 12.0)):
            res = AE.evaluate(pols, AE.seed_set('V06B2_DEV', 1, AE.VV.GOAL_CELLS, offset=490), pool, start=start, seconds_goal=secs)
            for cl in res['a2']:
                for r0, r1 in zip(res['a2'][cl], res['b0'][cl]):
                    n += 1
                    mism += sum(not (r0[k] == r1[k] or (isinstance(r0[k], float) and math.isnan(r0[k]) and math.isnan(r1[k]))) for k in keys)
    check('evaluator: untrained V06-B == V06-A2 bit-for-bit at 0.065 and 0.075, robot + legacy start', mism == 0, f'{n} paired episodes, {mism} mismatching values')
    # guard
    base = {'unsafe_goal': 0.12, 'st_stop2s': 0.01, 'st_pitch_min': -0.8, 'st_surge_mm_06': 19.0, 'st_pitch_max': 5.5, 'st_rate_p_peak': 35.0, 'st_roll_absmax': 5.0,
            'first_step_success': 0.93, 'hard25_per_td': 0.001, 'forward_m': 1.08, 'stall': 0.04, 'broke_rate': 0.0, 'unsafe_late': 0.07, 'cadence_steps_s': 3.2,
            'unsafe_stiffslow3': 0.14, 'ho_rate_p_peak': 31.0, 'ho_osc_p': 3.8, 'ho_osc_r': 8.7, 'sat_frac': 0.0, 'speed_ratio_p99': 0.72, 'tau_ratio_p99': 0.42,
            'cruise_mps': 0.069}
    cases = {'healthy faster': (dict(base, cruise_mps=0.074), False), 'surge +6 mm': (dict(base, st_surge_mm_06=25.0), True),
             'pitch +1.2': (dict(base, st_pitch_max=6.7), True), 'unsafe +0.08': (dict(base, unsafe_goal=0.20), True),
             'stiff/slow +0.16': (dict(base, unsafe_stiffslow3=0.30), True), 'hard landings': (dict(base, hard25_per_td=0.012), True),
             'late +0.06': (dict(base, unsafe_late=0.13), True), 'hand-over rate +9': (dict(base, ho_rate_p_peak=40.0), True),
             'joint speed 0.9': (dict(base, speed_ratio_p99=0.90), True), 'torque 0.6': (dict(base, tau_ratio_p99=0.60), True),
             'stall +0.06': (dict(base, stall=0.10), True), 'slow cruise': (dict(base, cruise_mps=0.06), True), 'progress': (dict(base, forward_m=0.8), True)}
    res_g = {}
    for nm, (x, want_bad) in cases.items():
        badg = BT.guard_b(x, x, base, base, 0.070, False)[0]
        res_g[nm] = badg == want_bad
    stop2 = BT.guard_b(dict(base, unsafe_goal=0.2), dict(base, unsafe_goal=0.2), base, base, 0.07, True)[4]
    check('guard: each safeguard trips on its own (startup surge / pitch, unsafe, stiff/slow, hard landings, late, hand-over, actuators, stall, progress), '
          'healthy faster walking passes, two BAD in a row stop', all(res_g.values()) and stop2, str({k: v for k, v in res_g.items() if not v}) or 'all as expected')
    # curriculum: performance-gated stages (no evaluation; stage logic only)
    def sim_curriculum(allow_080, events):
        s = BT.BSchedule(out / 'cur', {}, allow_080=allow_080)
        s.origin, s.num_timesteps = 0, 0
        stub = _Stub()
        type(s).training_env = property(lambda self: stub)
        type(s).logger = property(lambda self: stub)
        log = []
        for n_, bad_, warn_, cr in events:
            s.num_timesteps = n_
            s._push()
            s._stage_update(n_, bad_, warn_, cr, f'ck{n_ // 1000}k')
            s._push()
            log.append((n_, round(s.cap, 4), s._target(), [x['v'] for x in s.state['stages_passed']], s.stop))
        return log
    healthy = [(n_, False, False, 0.080) for n_ in range(50_000, 700_001, 50_000)]
    L1 = sim_curriculum(False, healthy)
    warn = [(n_, False, n_ in (200_000, 250_000), 0.080) for n_ in range(50_000, 700_001, 50_000)]
    L2 = sim_curriculum(False, warn)
    L3 = sim_curriculum(True, healthy)
    slow = [(n_, False, False, 0.060) for n_ in range(50_000, 700_001, 50_000)]
    L4 = sim_curriculum(False, slow)
    first_070 = next(x for x in L1 if x[3] == [0.07])
    ok_cur = (L1[0][1] == 0.065 and first_070[0] >= 50_000 + 50_000 + 100_000 and L1[-1][3] == [0.07, 0.075] and 'all stages passed' in (L1[-1][4] or '')
              and 0.08 not in L1[-1][3] and L3[-1][3] == [0.07, 0.075, 0.08]
              and any(x[1] == L2[i - 1][1] for i, x in enumerate(L2) if x[0] == 250_000)
              and L4[-1][3] == [] and 'not passed' in (L4[-1][4] or ''))
    check('curriculum: 0.065 hold -> 0.070 -> 0.075 only on healthy checkpoints that reach the speed; WARN freezes the cap; 0.080 only with --allow-080; '
          'a stage that never reaches its speed ends the run', ok_cur,
          f"healthy: 0.070 passed at {first_070[0] // 1000}k, end {L1[-1][3]} ({L1[-1][4]}); with 0.080: {L3[-1][3]}; never fast enough: {L4[-1][4]}")
    # schedule save + development guard on the real stack (tiny development set)
    from stable_baselines3.common.logger import configure
    del BT.BSchedule.training_env, BT.BSchedule.logger
    model, venv, cfg_d, info, v4, _ = BT.build(BT.parser().parse_args(['--run-dir', '/tmp/x']), None, 1, DummyVecEnv)
    model.set_logger(configure(None, []))
    sdir = out / 'sched'
    (sdir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    sch = BT.BSchedule(sdir, cfg_d, workers=a.workers, dev={'robot_n': 1, 'legacy_n': 1, 'robot_s': 4.0})
    sch.init_callback(model)
    sch.origin, sch.num_timesteps = 0, 50_000
    sch.stage_i, sch.stage_start, sch.cap = 0, 0, 0.070
    stem = sch._save()
    sch.pool = pool
    sch._guard(stem)
    sch._write()
    sch.pool = None
    venv.close()
    need = [Path(str(stem) + s_) for s_ in ('.zip', '_vecnormalize.pkl', '_config.json', '_v06b.json')] + [sdir / f for f in ('metrics.csv', 'baselines_dev.json', 'v06b_state.json')]
    meta = json.loads(Path(str(stem) + '_v06b.json').read_text())
    check('checkpoint files (+ vecnormalize, config, stage + composite spec) and the development guard (V06-A2@0.065 + V06-A2 commanded to the cap)',
          all(p_.exists() for p_ in need) and meta['spec'][0] == 'v06b' and meta['spec'][3] == sp[1], f"stage_v {meta['stage_v']}")
    pool.close(); pool.join()
    py = str(ROOT / '.venv' / 'bin' / 'python')
    r1 = subprocess.run([py, str(V6 / 'v06b_train.py'), '--run-dir', str(out / 'old_v06b')], capture_output=True, text=True)
    check('superseded first V06-B launcher refuses to train', r1.returncode != 0 and 'SUPERSEDED' in (r1.stdout + r1.stderr) and not (out / 'old_v06b').exists())
    check('registry: V06-B2 prepared, V06-A2 promoted record kept', st['status'].startswith('prepared') and reg['results'].get('V06-A2', {}).get('status') == 'promoted', reg['status'])
    ok = all(r['ok'] for r in RES)
    (out / 'preflight.json').write_text(json.dumps({'ok': ok, 'checks': RES, 'seconds': time.time() - t0}, indent=1, default=str))
    print(f"PREFLIGHT {'OK' if ok else 'FAILED'}: {sum(r['ok'] for r in RES)}/{len(RES)} checks in {time.time() - t0:.0f} s -> {out / 'preflight.json'}")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
