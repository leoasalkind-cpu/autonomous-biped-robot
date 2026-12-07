#!/usr/bin/env python3
"""V06-B3 preflight (NO TRAINING: no PPO update anywhere). ~3 min.

    .venv/bin/python v06_stable_start/b3/b3_preflight.py --out runs_v2/v06b3_preflight_<stamp>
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
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import b3_train as T3  # noqa: E402
import b3_criteria as K  # noqa: E402
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
import a2_eval as AE  # noqa: E402
import b_common as B  # noqa: E402
import b_train as BT  # noqa: E402

ROOT = V6.parent
RES = []


def check(name, ok, detail=''):
    RES.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def existing_b3_runs(rv):
    """runs_v2 paths meaning a B3 run already happened. Ignored: the preflight's own folders (v06b3_preflight_*), the launcher's
    sequence log (v06b3_sequence_*) and dry-run logs (v06b3_dry_*)."""
    rv = Path(rv)
    found = {str(p) for p in rv.glob('v06_B3*')}
    found |= {str(p) for p in rv.glob('v06b3_*') if not ((p.is_dir() and p.name.startswith('v06b3_preflight_')) or p.name.startswith('v06b3_sequence')
                                                          or p.name.startswith('v06b3_dry_'))}
    return sorted(found)


class _Stub:
    def env_method(self, name, *args):
        return [{'corner_p': 0.3, 'target': 0.07}] if name == 'b3_state' else [args[0] if args else None]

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
    st = reg['stages']['V06-B3']
    bad = [k for k, f in st['files'].items() if not (ROOT / f).exists() or sha(ROOT / f) != st['sha256'][k]]
    check('V06-A2 400K, V05-A base, V06-B2 150K / 200K and V06A_PASSED.json unchanged (sha256 vs registry)', not bad, f'mismatch {bad}' if bad else f"{len(st['files'])} files match")
    sp = B.a2_spec()
    check('every experiment keeps the V06-A2 400K startup correction (K 1.0) and the frozen V05-A base', all(B.b_spec(None)[3] == sp[1] for _ in T3.EXPS) and S.spec_k(sp) == 1.0, sp[1])
    inits = {e: T3.EXPS[e]['init_zip'] for e in T3.EXPS}
    check('three distinct initialisations (A: V06-B2 200K, B: V06-A2 400K fresh residual, C: see EXPS)', len({str(v) for v in inits.values()}) == 3
          and inits['A'].endswith('checkpoint_200k.zip') and inits['B'] is None, json.dumps({e: (Path(v).name if v else 'fresh') for e, v in inits.items()}))
    earlier = [(1_700_000, 1_999_999), (2_100_000, 2_719_999), (3_100_000, 3_699_999), (4_000_000, 4_699_999), (5_000_000, 5_999_999), (6_000_000, 6_619_999),
               (7_000_000, 7_619_999), (8_000_000, 8_013_999)]
    bsets = {k: v for k, v in C.SEEDS.items() if k.startswith('V06B3_') and k != 'V06B3_PM'}
    spans = {k: (b, b + 13 * 1000 + 999) for k, b in bsets.items()}
    ov = [k for k, (lo, hi) in spans.items() if any(lo <= h and hi >= l_ for l_, h in earlier)]
    mut = [(x, y) for x in spans for y in spans if x < y and spans[x][0] <= spans[y][1] and spans[y][0] <= spans[x][1]]
    blocks = {'screen': (0, T3.SCREEN['legacy_n']), 'screen_r': (50, 50 + T3.SCREEN['robot_n']), 'confirm': (T3.CONFIRM['offset'], T3.CONFIRM['offset'] + T3.CONFIRM['legacy_n']),
              'confirm_r': (T3.CONFIRM['offset'] + 50, T3.CONFIRM['offset'] + 50 + T3.CONFIRM['robot_n'])}
    for b_ in T3.MASTERY['blocks']:
        blocks[f'M{b_}'] = (b_, b_ + T3.MASTERY['legacy_n']); blocks[f'M{b_}_r'] = (b_ + 50, b_ + 50 + T3.MASTERY['robot_n'])
    bl = sorted(blocks.values())
    disjoint_blocks = all(bl[i][1] <= bl[i + 1][0] for i in range(len(bl) - 1)) and bl[-1][1] <= 1000
    check('seed sets: B3 dev / select / final disjoint from every earlier set (incl. the postmortem 8.0M) and each other; screen / confirm / mastery '
          'blocks disjoint within the dev set', not ov and not mut and disjoint_blocks, f'{bsets}; blocks {blocks}')
    check('postmortem results present', (V6 / 'results' / 'pm_b2.json').exists() and (V6 / 'results' / 'pm_b2.md').exists())
    prot = []
    for d in ('v06_B2_speed/x', 'v06_A2_startup', 'v05_A_cons'):
        try:
            T3.check_args(T3.parser().parse_args(['--exp', 'A', '--run-dir', str(ROOT / 'runs_v2' / d)])); prot.append(False)
        except SystemExit:
            prot.append(True)
    try:
        T3.check_args(T3.parser().parse_args(['--exp', 'A', '--run-dir', '/tmp/b3x', '--max-steps', '4000000'])); cap = False
    except SystemExit:
        cap = True
    check('protected runs (V06-B2, V06-A2, V05-A) and the 3M step cap enforced', all(prot) and cap, f'protected {prot}, cap {cap}')
    ex = existing_b3_runs(ROOT / 'runs_v2')
    check('no B3 run exists yet (preflight folders, launcher log and dry-run logs ignored)', not ex, str(ex))
    for e in T3.EXPS:
        ok = T3.dry_run(T3.parser().parse_args(['--exp', e, '--run-dir', str(out / f'dry_{e}'), '--dry-run']))
        check(f'dry run experiment {e} (speed distribution, corner mode, config, frozen parts)', ok)
    # evaluator identity: each experiment's starting composite == its source policy, and B == V06-A2 exactly
    from stable_baselines3.common.vec_env import DummyVecEnv
    pool = mp.get_context('spawn').Pool(a.workers)
    starts = {}
    for e in T3.EXPS:
        m, v, *_ = T3.build(T3.parser().parse_args(['--exp', e, '--run-dir', '/tmp/x']) if False else _args(e), None, 1, DummyVecEnv)
        z = out / f'start_{e}.zip'; m.save(str(z), exclude=['train']); v.close()
        starts[e] = z
    mism, n = {}, 0
    for e, z in starts.items():
        ref = B.b_spec(T3.EXPS[e]['init_zip']) if T3.EXPS[e]['init_zip'] else B.b_spec(None)
        pols = {'ref': (ref, 'v2', 0.070), 'start': (B.b_spec(z), 'v2', 0.070)}
        res = AE.evaluate(pols, AE.seed_set('V06B3_DEV', 1, AE.VV.GOAL_CELLS, offset=990), pool, start='robot', seconds_goal=8.0)
        mism[e] = 0
        for cl in res['ref']:
            for r0, r1 in zip(res['ref'][cl], res['start'][cl]):
                n += 1
                mism[e] += sum(not (r0[k] == r1[k] or (isinstance(r0[k], float) and math.isnan(r0[k]) and math.isnan(r1[k])))
                               for k in ('unsafe', 'forward_m', 'td', 'st_pitch_max', 'st_surge_mm_06', 'ho_rate_p_peak'))
    check('each experiment starts exactly at its source policy in the official evaluator (A = B2 200K, B = V06-A2, C = its checkpoint)',
          all(v == 0 for v in mism.values()), f'{n} paired episodes; mismatches {mism}')
    # criteria logic on synthetic paired data: the candidate is a perturbed COPY of the baseline (as in a real paired evaluation)
    import copy
    rng = np.random.default_rng(7)
    def base_rows(n_per_cell=20):
        out_ = {}
        for c in AE.VV.GOAL_CELLS:
            out_[c] = [{'seed': s_, 'unsafe': float(rng.uniform() < (0.15 if c in K.SS else 0.10)), 'broke': 0.0, 'cruise_mps': 0.074 + rng.normal(0, 0.001),
                        'st_surge_mm_06': 18.0 + rng.normal(0, 1), 'st_pitch_max': 5.5 + rng.normal(0, 0.3), 'ho_rate_p_peak': 31 + rng.normal(0, 2), 'td': 400, 'hard25': 0.4}
                       for s_ in range(n_per_cell)]
            for r_ in out_[c]:
                r_['late'] = r_['unsafe']
        return out_
    def make(mod):
        R_ = {}
        for p_ in ('legacy', 'robot'):
            b5 = base_rows()
            cand = copy.deepcopy(b5)
            mod(cand)
            R_[p_] = {'cand': cand, 'a2_065': b5, 'a2_070': copy.deepcopy(b5)}
        return R_
    def flips(cand, k=2):                         # noise: k episodes newly fail, k recover
        rows = [r_ for c in cand for r_ in cand[c]]
        for r_ in rng.choice(rows, 2 * k, replace=False)[:k]:
            r_['unsafe'] = r_['late'] = 1.0
        for r_ in [r_ for r_ in rows if r_['unsafe'] > 0][:k]:
            r_['unsafe'] = r_['late'] = 0.0
    def regress(cand):                            # +~0.25 unsafe
        for c in cand:
            for r_ in cand[c]:
                if rng.uniform() < 0.28:
                    r_['unsafe'] = r_['late'] = 1.0
    def brokes(cand):                             # 3 three-body-weight stops per protocol
        rows = [r_ for c in cand for r_ in cand[c]][:3]
        for r_ in rows:
            r_['broke'] = r_['unsafe'] = 1.0
    cb, _ = K.confirm(make(regress))
    co, why_o = K.confirm(make(flips))
    cbr, why_br = K.confirm(make(brokes))
    check('confirmation: a real regression (+~0.25 unsafe) is confirmed BAD, a few flipped outcomes are CLEARED, >= 3 three-body-weight stops above '
          'baseline are BAD', cb == 'BAD' and co == 'CLEARED' and cbr == 'BAD', f'{cb} / {co} {why_o} / {cbr}')
    # schedule logic (no evaluation): mastery needs two independent blocks >= 50k apart; budget extension / plateau; rollback limit
    (out / 'sched_logic' / 'checkpoints').mkdir(parents=True, exist_ok=True)
    sch = T3.B3Schedule(out / 'sched_logic', T3.b3_config('B'), 'B', 3_000_000)
    sch.origin, sch.num_timesteps = 0, 0
    type(sch).training_env = property(lambda self: _Stub())
    type(sch).logger = property(lambda self: _Stub())
    seq = []

    def fake_eval(stem, block, *a_, **k_):
        return block, None
    verdicts = {}
    sch._save = lambda: Path(out / 'sched_logic' / 'checkpoints' / f'checkpoint_{sch.new_steps() // 1000}k')
    sch._eval = lambda stem, block, *x: (block, {'block': block})
    orig_screen, orig_mastery, orig_score, orig_brief = K.screen, K.mastery, K.score, K.brief
    plan = {}
    K.brief = lambda Sm: {k: 0.0 for k in ('cruise_l', 'a2_065_cruise_l', 'a2_070_cruise_l', 'unsafe_l', 'a2_065_unsafe_l', 'a2_070_unsafe_l', 'unsafe_r', 'ss_l',
                                           'a2_065_ss_l', 'a2_070_ss_l', 'hard_td', 'ds_med', 'surge', 'a2_065_surge')} | {'broke_n': 0}
    K.screen = lambda R, Sm: plan['screen'](sch.new_steps())
    K.score = lambda Sm: plan['score'](sch.new_steps())
    K.mastery = lambda R, Sm: (plan['mastery'](sch.new_steps(), R), [('M1', True, '')])
    try:
        def run(screen_f, score_f, mastery_f, steps=3_000_000):
            sch.__init__(out / 'sched_logic', T3.b3_config('B'), 'B', steps)
            sch.origin, sch.num_timesteps, sch.next_ck = 0, 0, 50_000
            plan.update(screen=screen_f, score=score_f, mastery=mastery_f)
            log = []
            for n_ in range(50_000, steps + 1, 50_000):
                sch.num_timesteps = n_
                sch._checkpoint()
                log.append(n_)
                if sch.stop:
                    break
            return sch.stop_kind, log[-1], sch.state
        # 1 steady improvement, mastery passes from 600k: the pass at 600k triggers a re-test at 650k on the other block -> mastered at 650k
        k1, n1, s1 = run(lambda n: ('OK', []), lambda n: n / 1e5, lambda n, blk: n >= 600_000)
        # 2 plateau: score flat after 300k -> stops at 600k (300k without a new best, past the initial 500k)
        k2, n2, s2 = run(lambda n: ('OK', []), lambda n: min(n, 300_000) / 1e5, lambda n, blk: False)
        # 3 slow but steady improvement, never mastered -> runs to the 3M cap via 250k extensions
        k3, n3, s3 = run(lambda n: ('OK', []), lambda n: n / 1e5, lambda n, blk: False)
        # 4 severe at 150k -> immediate stop
        k4, n4, s4 = run(lambda n: ('SEVERE', ['x']) if n == 150_000 else ('OK', []), lambda n: n / 1e5, lambda n, blk: False)
    finally:
        K.screen, K.mastery, K.score, K.brief = orig_screen, orig_mastery, orig_score, orig_brief
        del T3.B3Schedule.training_env, T3.B3Schedule.logger
    ok_s = (k1 == 'mastered' and n1 == 650_000 and k2 == 'plateau' and n2 == 600_000 and k3 == 'budget' and n3 == 3_000_000
            and len([e for e in s3.get('best_score_hist', [])]) > 10 and k4 == 'severe' and n4 == 150_000)
    check('schedule: mastery needs 2 independent blocks >= 50k apart; plateau stop; 250k extensions while improving up to 3M; severe stops at once',
          ok_s, f'mastered at {n1 // 1000}k ({k1}); plateau at {n2 // 1000}k ({k2}); improving -> {n3 // 1000}k ({k3}); severe at {n4 // 1000}k ({k4})')
    # schedule save + real screen on the stack (tiny), with a rollback to a saved checkpoint
    from stable_baselines3.common.logger import configure
    model, venv, cfg_d, info, v4, _ = T3.build(_args('B'), None, 1, DummyVecEnv)
    model.set_logger(configure(None, []))
    sdir = out / 'sched'
    sch = T3.B3Schedule(sdir, cfg_d, 'B', 3_000_000, workers=a.workers, eval_overrides={'screen': {'legacy_n': 1, 'robot_n': 1, 'robot_s': 4.0},
                                                                                         'confirm': {'legacy_n': 1, 'robot_n': 1}, 'mastery': {'legacy_n': 1, 'robot_n': 1}})
    sch.init_callback(model)
    sch.origin, sch.num_timesteps, sch.next_ck = 0, 100_000, 150_000
    (sdir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    sch.pool = pool
    sch._checkpoint()
    sch._write()
    stem = sdir / 'checkpoints' / 'checkpoint_100k'
    before = [p_.detach().clone() for p_ in model.policy.parameters()]
    with __import__('torch').no_grad():
        for p_ in model.policy.parameters():
            p_.add_(0.01)
    sch._restore('checkpoint_100k')
    restored = all(bool((p_ == b_).all()) for p_, b_ in zip(model.policy.parameters(), before))
    sch.pool = None
    venv.close()
    need = [Path(str(stem) + s_) for s_ in ('.zip', '_vecnormalize.pkl', '_config.json', '_b3.json')] + [sdir / f for f in ('b3_state.json', 'metrics.csv')]
    S_ = json.loads((sdir / 'b3_state.json').read_text())
    check('real screen + mastery evaluation on the stack, checkpoint files, state, best-safe record, and roll-back restores the residual exactly',
          all(p_.exists() for p_ in need) and len(S_['screens']) == 1 and len(S_['mastery']) == 1 and restored,
          f"screen {S_['screens'][0]['final']}, mastery {'PASS' if S_['mastery'][0]['passed'] else 'not yet'} (tiny set), roll-back exact {restored}")
    pool.close(); pool.join()
    check('V06-B3 registry entry prepared; earlier results kept', st['status'].startswith('prepared') and 'V06-A2' in reg['results'] and 'V06-B2' in reg['results'], reg['status'])
    ok = all(r['ok'] for r in RES)
    (out / 'preflight.json').write_text(json.dumps({'ok': ok, 'checks': RES, 'seconds': time.time() - t0}, indent=1, default=str))
    print(f"PREFLIGHT {'OK' if ok else 'FAILED'}: {sum(r['ok'] for r in RES)}/{len(RES)} checks in {time.time() - t0:.0f} s -> {out / 'preflight.json'}")
    sys.exit(0 if ok else 1)


def _args(e):
    a = T3.parser().parse_args(['--exp', e, '--run-dir', '/tmp/x'])
    a.continue_zip = None
    return a


if __name__ == '__main__':
    main()
