#!/usr/bin/env python3
"""V06-C preflight (NO TRAINING: no PPO update anywhere). ~2-3 min.
    .venv/bin/python v06_stable_start/c/c_preflight.py --out runs_v2/v06c_preflight_<stamp>
Exit code 0 only if every check passes. Writes <out>/preflight.json.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(V6 / 'b3'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import c_train as CT  # noqa: E402
import c_criteria as K  # noqa: E402
import c_eval as CE  # noqa: E402
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
import b_common as B  # noqa: E402

ROOT = V6.parent
RES = []


def check(name, ok, detail=''):
    RES.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def existing_c_runs(rv):
    rv = Path(rv)
    found = {str(p) for p in rv.glob('v06_C*')}
    found |= {str(p) for p in rv.glob('v06c_*') if not ((p.is_dir() and p.name.startswith('v06c_preflight_')) or p.name.startswith('v06c_sequence')
                                                         or p.name.startswith('v06c_dry'))}
    return sorted(found)


class _Stub:
    def env_method(self, name, *args):
        return [{'target': 0.07, 'mastered': [0.07], 'corner_p': 0.3}] if name == 'stage_state' else [args[0] if args else None]

    def save(self, path):
        Path(path).write_text('stub')

    def record(self, *a, **k):
        pass

    def record_mean(self, *a, **k):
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
    st = reg['stages']['V06-C']
    bad = [k for k, f in st['files'].items() if not (ROOT / f).exists() or sha(ROOT / f) != st['sha256'][k]]
    check('parent V06-B3-A 300K (+ vecnormalize, config), V06-A2 400K, V05-A and V06A_PASSED.json unchanged (sha256 vs registry)', not bad,
          f'mismatch {bad}' if bad else f"{len(st['files'])} files match")
    b3 = json.loads((Path((V6 / 'results' / 'LATEST_REVIEW_B3.txt').read_text().strip()) / 'review.json').read_text())
    check('parent = the V06-B3 locked-final winner (A, checkpoint_300k, all 10 criteria)', b3['strongest'] == 'A' and b3['lock']['selected']['A'] == 'checkpoint_300k'
          and b3['final_mastery']['A']['passed_mastery'], f"strongest {b3['strongest']}, selected {b3['lock']['selected'].get('A')}")
    sp = CT.spec_of(str(CT.PARENT) + '.zip')
    check('frozen parts: V06-A2 400K startup correction (K 1.0) + V05-A 450K base in the composite', sp[3] == B.a2_spec()[1] and sp[4] == 1.0 and 'v05_A_cons' in sp[1], str(sp[3]))
    earlier = [(1_700_000, 1_999_999), (2_100_000, 2_719_999), (3_100_000, 3_699_999), (4_000_000, 4_699_999), (5_000_000, 5_999_999), (6_000_000, 6_619_999),
               (7_000_000, 7_619_999), (8_000_000, 8_619_999)]
    cs = {k: v for k, v in C.SEEDS.items() if k.startswith('V06C_')}
    spans = {k: (b, b + 13 * 1000 + 999) for k, b in cs.items()}
    ov = [k for k, (lo, hi) in spans.items() if any(lo <= h and hi >= l_ for l_, h in earlier)]
    mut = [(x, y) for x in spans for y in spans if x < y and spans[x][0] <= spans[y][1] and spans[y][0] <= spans[x][1]]
    M = CT.MASTERY
    blocks = [(CT.SCREEN['off'], CT.SCREEN['off'] + CT.SCREEN['legacy_n']), (CT.SCREEN['off'] + 50, CT.SCREEN['off'] + 50 + CT.SCREEN['robot_n']),
              (CT.CONFIRM['off'], CT.CONFIRM['off'] + CT.CONFIRM['legacy_n']), (CT.CONFIRM['off'] + 50, CT.CONFIRM['off'] + 50 + CT.CONFIRM['robot_n'])]
    for b_ in M['blocks']:
        blocks += [(b_, b_ + M['legacy_n']), (b_ + 50, b_ + 50 + M['robot_n'])]
    blocks += [(o, o + M['accel_n']) for o in M['accel_off']]
    blocks.sort()
    dis = all(blocks[i][1] <= blocks[i + 1][0] for i in range(len(blocks) - 1)) and blocks[-1][1] <= 800
    check('seeds: V06-C probe / dev / select / final disjoint from every earlier set (incl. V06-B3 8.0-8.6M) and each other; screen / confirm / '
          'mastery / acceleration blocks disjoint within dev', not ov and not mut and dis, f'{cs}; blocks {blocks}')
    prot = []
    for d in ('v06_B3_A/x', 'v06_A2_startup', 'v05_A_cons', 'v06_B2_speed'):
        try:
            CT.check_args(CT.parser().parse_args(['--run-dir', str(ROOT / 'runs_v2' / d)])); prot.append(False)
        except SystemExit:
            prot.append(True)
    lim = []
    for argv in (['--hours', '30'], ['--max-steps', '20000000']):
        try:
            CT.check_args(CT.parser().parse_args(['--run-dir', '/tmp/cx'] + argv)); lim.append(False)
        except SystemExit:
            lim.append(True)
    check('protected runs (B3-A, V06-A2, V05-A, V06-B2) and wall-clock / step limits enforced', all(prot) and all(lim), f'protected {prot}, limits {lim}')
    ex = existing_c_runs(ROOT / 'runs_v2')
    check('no V06-C run exists yet (preflight folders, launcher log ignored)', not ex, str(ex))
    check('dry run (exact B3-A behaviour before training, episode mix, transitions, schedule profile, config)', CT.dry_run(CT.parser().parse_args(['--run-dir', str(out / 'dry'), '--dry-run'])))
    # evaluator identity: the starting composite == B3-A 300K (steady both protocols + an acceleration episode)
    from stable_baselines3.common.vec_env import DummyVecEnv
    m, v, *_ = CT.build(CT.parser().parse_args(['--run-dir', '/tmp/x']), None, 1, DummyVecEnv)
    z = out / 'start.zip'; m.save(str(z), exclude=['train']); v.close()
    pool = mp.get_context('spawn').Pool(a.workers)
    pols = {'b3a': (sp, 'v2', 0.075), 'start': (CT.spec_of(z), 'v2', 0.075)}
    mism, n = 0, 0
    keys = ('unsafe', 'forward_m', 'td', 'st_pitch_max', 'st_surge_mm_06', 'cruise_mps')
    for start, sched in (('robot', None), ('legacy', None), ('robot', (0.070, 6.0, 0.01, 0.075))):
        res = CE.evaluate(pols, CE.AE.seed_set('V06C_PROBE', 1, CE.AE.VV.GOAL_CELLS, offset=990), pool, start=start, seconds_goal=12.0 if not sched else 20.0, schedule=sched)
        for cl in res['b3a']:
            for r0, r1 in zip(res['b3a'][cl], res['start'][cl]):
                n += 1
                mism += sum(not (r0[k] == r1[k] or (isinstance(r0[k], float) and math.isnan(r0[k]) and math.isnan(r1[k]))) for k in keys + (('tr_overshoot',) if sched else ()))
    check('evaluator: the V06-C starting controller == V06-B3-A 300K bit-for-bit (robot + legacy steady at 0.075, and a 0.070 -> 0.075 acceleration episode)',
          mism == 0, f'{n} paired episodes, {mism} mismatching values')
    # stage machine on stubs: advance on mastery, permanent snapshots, no overwrite, plateau, time and severe stops
    orig = {k: getattr(K, k) for k in ('screen', 'mastery', 'score', 'brief')}
    plan = {}
    K.brief = lambda Sm: {k: 0.0 for k in ('cruise_l', 'prev_cruise_l', 'unsafe_l', 'a2_065_unsafe_l', 'a2_070_unsafe_l', 'unsafe_r', 'ss_l', 'a2_065_ss_l', 'hard_td', 'speed_p99', 'surge')} | {'broke_n': 0}
    K.screen = lambda R, Sm, v: plan['screen'](plan['sch'].new_steps(), v)
    K.score = lambda Sm: plan['score'](plan['sch'].new_steps())
    K.mastery = lambda R, Sm, v, RA=None, SA=None: (plan['mastery'](plan['sch'].new_steps(), v), [('C1', True, '')])
    stub = _Stub()
    CT.CSchedule.training_env = property(lambda self: stub)
    CT.CSchedule.logger = property(lambda self: stub)

    def run(screen_f, score_f, mastery_f, steps=6_000_000, hours=99.0, tag='x'):
        d = out / f'sm_{tag}'
        sch = CT.CSchedule(d, CT.c_config(), steps, hours)
        plan.update(sch=sch, screen=screen_f, score=score_f, mastery=mastery_f)
        sch.num_timesteps = 0
        sch._eval = lambda stem, block, *x: (block, {})
        sch._eval_accel = lambda stem, off: ({}, {})

        def save():
            n_ = sch.new_steps()
            stem = d / 'checkpoints' / f'checkpoint_{n_ // 1000}k'
            for suf in ('.zip', '_vecnormalize.pkl', '_config.json', '_c.json'):
                Path(str(stem) + suf).write_text('stub')
            return stem
        sch._save = save
        sch.model = type('M', (), {'save': lambda *x, **k: None})()
        CT.CSchedule.__dict__['_on_training_start'](sch) if False else None
        sch.origin = 0
        (d / 'checkpoints').mkdir(parents=True, exist_ok=True)
        (d / 'mastered').mkdir(parents=True, exist_ok=True)
        sch._seed_parent = lambda: sch.state.__setitem__('mastered', [{'v': 0.070, 'name': 'v0.070', 'zip': 'b3a.zip', 'spec': [], 'new_steps': 0}])
        sch._write_orig = sch._write
        sch._seed_parent()
        sch._new_stage(0)
        for n_ in range(50_000, steps + 1, 50_000):
            sch.num_timesteps = n_
            sch._checkpoint()
            if sch.stop:
                break
        return sch
    try:
        # A: masters each stage 150k after it starts (two blocks 50k apart) -> all 4 stages in order, snapshots for each
        sA = run(lambda n, v: ('OK', []), lambda n: n / 1e5, lambda n, v: (n - plan['sch'].state['stage']['start']) >= 100_000, tag='A')
        snapsA = sorted(p.name for p in (out / 'sm_A' / 'mastered').iterdir() if p.is_dir())
        # B: masters 0.075, then plateaus at 0.080 -> stops at the last mastered speed 0.075, 0.080 never snapshotted
        sB = run(lambda n, v: ('OK', []), lambda n: min(n, 400_000) / 1e5, lambda n, v: v <= 0.0755 and (n - plan['sch'].state['stage']['start']) >= 100_000, tag='B')
        snapsB = sorted(p.name for p in (out / 'sm_B' / 'mastered').iterdir() if p.is_dir())
        # C: severe at 0.080 -> stop, 0.075 kept
        sC = run(lambda n, v: ('SEVERE', ['x']) if v >= 0.0795 else ('OK', []), lambda n: n / 1e5, lambda n, v: (n - plan['sch'].state['stage']['start']) >= 100_000, tag='C')
        # D: wall clock reached -> graceful stop right after a checkpoint, through the real SB3 hook (_on_step)
        sD = run(lambda n, v: ('OK', []), lambda n: n / 1e5, lambda n, v: False, steps=50_000, tag='D')
        sD.stop, sD.stop_kind, sD.hours, sD.health = None, None, 0.0, None
        sD.locals, sD.num_timesteps, sD.next_ck = {'infos': []}, 100_000, 100_000
        cont = sD._on_step()
        time_ok = (not cont) and sD.stop_kind == 'time' and (out / 'sm_D' / 'checkpoints' / 'checkpoint_100k.zip').exists() and (out / 'sm_D' / 'c_state.json').exists()
        # E: snapshot overwrite refused
        try:
            sA.state['stage_i'] = 1
            sA._snapshot('checkpoint_50k', 50_000, [])
            no_over = False
        except RuntimeError:
            no_over = True
    finally:
        for k, f in orig.items():
            setattr(K, k, f)
        del CT.CSchedule.training_env, CT.CSchedule.logger
    okA = sA.stop_kind == 'complete' and snapsA == ['v0.075', 'v0.080', 'v0.085', 'v0.090'] and [m['v'] for m in sA.state['mastered']] == [0.070, 0.075, 0.080, 0.085, 0.090]
    okB = sB.stop_kind in ('plateau', 'stage_budget') and snapsB == ['v0.075'] and sB.state['mastered'][-1]['v'] == 0.075
    okC = sC.stop_kind == 'severe' and sC.state['mastered'][-1]['v'] == 0.075
    check('stage machine: advances only on mastery (2 blocks >= 50k apart) with a permanent snapshot per speed; a plateau / severe stop keeps the last '
          'mastered speed; wall-clock stop at a checkpoint; snapshots are never overwritten', okA and okB and okC and time_ok and no_over,
          f"A {sA.stop_kind} {snapsA}; B {sB.stop_kind} {snapsB}; C {sC.stop_kind} top {sC.state['mastered'][-1]['v']}; D {sD.stop_kind}; overwrite refused {no_over}")
    # real stack: one screen + one mastery block + acceleration episodes (tiny), roll-back
    from stable_baselines3.common.logger import configure
    model, venv, cfg_d, info, v4 = CT.build(CT.parser().parse_args(['--run-dir', '/tmp/x']), None, 1, DummyVecEnv)
    model.set_logger(configure(None, []))
    sdir = out / 'sched'
    sch = CT.CSchedule(sdir, cfg_d, 6_000_000, 99.0, workers=a.workers, eval_overrides={'screen': {'legacy_n': 1, 'robot_n': 1, 'robot_s': 4.0},
                                                                                        'confirm': {'legacy_n': 1, 'robot_n': 1}, 'mastery': {'legacy_n': 1, 'robot_n': 1, 'accel_n': 1}})
    sch.init_callback(model)
    sch.num_timesteps = 0
    sch._on_training_start()
    sch.pool = pool
    sch.num_timesteps = 100_000
    sch._checkpoint()
    sch._write()
    before = [p_.detach().clone() for p_ in model.policy.parameters()]
    import torch
    with torch.no_grad():
        for p_ in model.policy.parameters():
            p_.add_(0.01)
    sch._restore(str(sdir / 'checkpoints' / 'checkpoint_100k.zip'))
    restored = all(bool((p_ == b_).all()) for p_, b_ in zip(model.policy.parameters(), before))
    sch.pool = None
    venv.close()
    S_ = json.loads((sdir / 'c_state.json').read_text())
    need = [sdir / 'checkpoints' / f'checkpoint_100k{s_}' for s_ in ('.zip', '_vecnormalize.pkl', '_config.json', '_c.json')] + [sdir / 'mastered' / 'v0.070' / 'model.zip', sdir / 'c_state.json']
    check('real screen + mastery block with acceleration episodes on the stack, files, parent snapshot v0.070, roll-back exact',
          all(p_.exists() for p_ in need) and len(S_['screens']) == 1 and len(S_['mastery']) == 1 and restored,
          f"screen {S_['screens'][0]['final']}, mastery {'PASS' if S_['mastery'][0]['passed'] else 'not yet'} (tiny set; failing {S_['mastery'][0]['failed'][:3]}), roll-back {restored}")
    pool.close(); pool.join()
    check('registry: V06-C prepared; earlier results kept', st['status'].startswith('prepared') and 'V06-B3' in reg['results'], reg['status'])
    ok = all(r['ok'] for r in RES)
    (out / 'preflight.json').write_text(json.dumps({'ok': ok, 'checks': RES, 'seconds': time.time() - t0}, indent=1, default=str))
    print(f"PREFLIGHT {'OK' if ok else 'FAILED'}: {sum(r['ok'] for r in RES)}/{len(RES)} checks in {time.time() - t0:.0f} s -> {out / 'preflight.json'}")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
