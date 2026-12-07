#!/usr/bin/env python3
"""V06-C post-run evaluation (EVALUATION ONLY): per-stage selection -> ONE locked final -> stage confirmation -> report -> registry -> videos.
Works on a complete or a partial run (wall-clock stop, plateau, safety stop): it evaluates every speed that was mastered.

    .venv/bin/python v06_stable_start/c/c_post.py runs_v2/v06_C_accel [--video]
    .venv/bin/python v06_stable_start/c/c_post.py <run> --selftest           # tiny development-seed pipeline check, no lock / registry

SELECTION (V06C_SELECT, new; never used in training): for each mastered stage, the two checkpoints that passed its mastery blocks are
compared at the stage speed (legacy 12 x 12 + robot 8 x 12 steady, 6 x 12 acceleration episodes) with the c_criteria references; the one
passing more criteria (then the higher score) is the stage model. If it is not the snapshot already in mastered/v0.0XX/, it is copied there
as model_selected.* (nothing is overwritten). FINAL_LOCK_C.json is written before the locked final; a rerun needs --allow-final-reuse.
LOCKED FINAL (V06C_FINAL, new, --final-n seeds / goal cell, both start protocols + acceleration episodes, used once): per stage v with
previous stage u: stage model @v, V06-A2 @0.065 (anchor), previous stage model @u and @v, V06-B3-A 300K @0.070, V06-A2 @v; acceleration
u -> v for the stage model and the previous model. Each stage is CONFIRMED if it meets all mastery criteria C1-C12 on the locked data.
THE MODEL OF THE NIGHT = the fastest stage whose own and all lower stages' locked-final mastery is confirmed (an unconfirmed stage breaks
the chain; faster snapshots stay on disk but are not recommended).
"""
import argparse
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(V6 / 'b3'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_common as C  # noqa: E402
import v06_post as P  # noqa: E402
import b_common as B  # noqa: E402
import c_criteria as K  # noqa: E402
import c_eval as CE  # noqa: E402
import c_train as CT  # noqa: E402

ROOT = V6.parent
B3A = str(CT.PARENT) + '.zip'


def tk(v):
    return f'{v:.3f}'


def ev(pols, sl, sr, pool, rob_s=32.0):
    rr, unst = CE.AE.VV.standable_only(CE.evaluate(pols, sr, pool, start='robot', seconds_goal=rob_s))
    rl = CE.evaluate(pols, sl, pool, start='legacy')
    v_of = {n: p[2] for n, p in pols.items()}
    return {'robot': rr, 'legacy': rl}, {'robot': CE.summarize(rr, v_of), 'legacy': CE.summarize(rl, v_of)}, unst


def ev_acc(pols, seeds, pool, sched):
    ra, _ = CE.AE.VV.standable_only(CE.evaluate(pols, seeds, pool, start='robot', schedule=sched))
    return ra, CE.summarize(ra, {n: p[2] for n, p in pols.items()})


def sub(R, Sm, names):
    """{role: key} -> R / Sm restricted and renamed to the criteria's roles."""
    Rr = {p: {role: R[p][k] for role, k in names.items()} for p in R}
    common = {p: set.intersection(*[set(by) for by in Rr[p].values()]) for p in Rr}
    Rr = {p: {n: {c: rows for c, rows in by.items() if c in common[p]} for n, by in Rr[p].items()} for p in Rr}
    return Rr, {p: {role: Sm[p][k] for role, k in names.items()} for p in Sm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--final-n', type=int, default=24)
    ap.add_argument('--video', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--allow-final-reuse', action='store_true')
    a = ap.parse_args()
    run = Path(a.run).resolve()
    st = json.loads((run / 'c_state.json').read_text())
    mastered = st['mastered']
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = V6 / 'results' / (f'selftest_c_{stamp}' if a.selftest else f'review_C_{stamp}')
    out.mkdir(parents=True, exist_ok=True)
    stages = [m for m in mastered[1:]]
    head = [f"# V06-C progressive acceleration review{' (SELFTEST - development seeds, not a result)' if a.selftest else ''}\n",
            f"Run `{run}`: stopped `{st.get('stop_kind')}` - {st.get('stopped')}; {st.get('new_steps', 0) // 1000}k steps in {st.get('hours', 0):.2f} h; "
            f"roll-backs {len(st.get('rollbacks', []))}; confirmed regressions {len(st.get('confirmed_bad', []))}.\n",
            '| mastered during training | snapshot | at steps |', '|---|---|---|'] + [f"| {m['v']:.3f} | {m['zip']} | {m.get('new_steps', 0) // 1000}k |" for m in mastered]
    reg = ROOT / 'model_registry' / 'V06_stable_start.json'
    if not stages:
        msg = 'No speed above 0.070 was mastered: V06-B3-A 300K (0.070) remains the best model.'
        (out / 'REVIEW.md').write_text('\n'.join(head) + f'\n\n**{msg}**\n')
        print('[V06C review]', msg)
        if not a.selftest:
            (V6 / 'results' / 'LATEST_REVIEW_C.txt').write_text(str(out) + '\n')
            R0 = json.loads(reg.read_text())
            R0.setdefault('results', {})['V06-C'] = {'review': str(out), 'evaluated': stamp, 'best': {'v': 0.070, 'zip': B3A}, 'confirmed': []}
            reg.write_text(json.dumps(R0, indent=1) + '\n')
        return
    pool = mp.get_context('spawn').Pool(a.workers)
    t0 = time.time()
    anchor = (B.b_spec(None), 'v2', 0.065)
    # ---------------- selection per stage
    sel = {}
    for i, m in enumerate(stages):
        v, pv = m['v'], mastered[i]
        recs = json.loads((Path(m['zip']).parent / 'MASTERED.json').read_text())['mastery_records']
        cands = list(dict.fromkeys(r['checkpoint'] for r in recs))
        sl = CE.AE.seed_set('V06C_DEV', 2, CE.AE.VV.GOAL_CELLS, offset=800) if a.selftest else CE.AE.seed_set('V06C_SELECT', 12, CE.AE.VV.GOAL_CELLS, offset=100 * i)
        sr = CE.AE.seed_set('V06C_DEV', 2, CE.AE.VV.GOAL_CELLS, offset=850) if a.selftest else CE.AE.seed_set('V06C_SELECT', 8, CE.AE.VV.GOAL_CELLS, offset=500 + 100 * i)
        sa = CE.AE.seed_set('V06C_DEV', 2, CE.AE.VV.GOAL_CELLS, offset=900) if a.selftest else CE.AE.seed_set('V06C_SELECT', 6, CE.AE.VV.GOAL_CELLS, offset=50 + 100 * i)
        pols = {f'c:{c}': (CT.spec_of(run / 'checkpoints' / f'{c}.zip'), 'v2', v) for c in cands}
        pols.update({'anchor': anchor, 'prev': (tuple(pv['spec']), 'v2', pv['v']), 'prev_v': (tuple(pv['spec']), 'v2', v)})
        R, Sm, _ = ev(pols, sl, sr, pool)
        RA, SA = ev_acc({**{k: x for k, x in pols.items() if k.startswith('c:')}, 'prev': (tuple(pv['spec']), 'v2', v)}, sa, pool, (pv['v'], 6.0, 0.01, v))
        scores = {}
        for c in cands:
            Rs, Ss = sub(R, Sm, {'cand': f'c:{c}', 'anchor': 'anchor', 'prev': 'prev', 'prev_v': 'prev_v'})
            ra = {'cand': RA[f'c:{c}'], 'prev': RA['prev']}
            ok, cond = K.mastery(Rs, Ss, v, ra, {'cand': SA[f'c:{c}'], 'prev': SA['prev']})
            scores[c] = {'n_pass': sum(x[1] for x in cond), 'passed': ok, 'score': K.score(Ss), 'failing': [x[0] for x in cond if not x[1]]}
        best = max(cands, key=lambda c: (scores[c]['n_pass'], scores[c]['score']))
        d = Path(m['zip']).parent
        model_zip = Path(m['zip'])
        src_ck = Path(json.loads((d / 'MASTERED.json').read_text())['source_checkpoint']).stem
        if best != src_ck and not a.selftest:
            for suf in ('.zip', '_vecnormalize.pkl', '_config.json', '_c.json'):
                dst = d / f'model_selected{suf}'
                if not dst.exists():
                    shutil.copy(str(run / 'checkpoints' / best) + suf, dst)
            model_zip = d / 'model_selected.zip'
        sel[tk(v)] = {'candidates': scores, 'selected': best, 'model_zip': str(model_zip), 'spec': list(CT.spec_of(model_zip))}
        print(f"[V06C select] {v:.3f}: {best} {scores[best]} ({time.time() - t0:.0f}s)", flush=True)
    lock = {'run': str(run), 'selected': sel, 'locked_at': stamp, 'final_seed_set': 'V06C_DEV (SELFTEST - not the locked set)' if a.selftest else 'V06C_FINAL',
            'final_n': 2 if a.selftest else a.final_n}
    lock_path = V6 / 'results' / 'FINAL_LOCK_C.json'
    if not a.selftest:
        if lock_path.exists() and not a.allow_final_reuse:
            raise SystemExit(f'{lock_path} exists: the V06-C locked final seeds were already used (rerun only with --allow-final-reuse)')
        lock_path.write_text(json.dumps(lock, indent=1, default=float))
    # ---------------- locked final
    fl = CE.AE.seed_set('V06C_DEV', 2, CE.AE.VV.GOAL_CELLS, offset=920) if a.selftest else CE.AE.seed_set('V06C_FINAL', a.final_n, CE.AE.VV.GOAL_CELLS)
    fr = CE.AE.seed_set('V06C_DEV', 2, CE.AE.VV.GOAL_CELLS, offset=940) if a.selftest else CE.AE.seed_set('V06C_FINAL', a.final_n, CE.AE.VV.GOAL_CELLS, offset=500)
    fa = CE.AE.seed_set('V06C_DEV', 2, CE.AE.VV.GOAL_CELLS, offset=960) if a.selftest else CE.AE.seed_set('V06C_FINAL', max(6, a.final_n // 2), CE.AE.VV.GOAL_CELLS, offset=250)
    fpols = {'anchor@0.065': anchor, 'b3a@0.070': (CT.spec_of(B3A), 'v2', 0.070)}
    chain = [{'v': 0.070, 'spec': list(CT.spec_of(B3A)), 'name': 'b3a'}] + [{'v': m['v'], 'spec': sel[tk(m['v'])]['spec'], 'name': f"s{tk(m['v'])}"} for m in stages]
    for i in range(1, len(chain)):
        cur, prv = chain[i], chain[i - 1]
        fpols[f"{cur['name']}@{tk(cur['v'])}"] = (tuple(cur['spec']), 'v2', cur['v'])
        fpols[f"{prv['name']}@{tk(prv['v'])}"] = (tuple(prv['spec']), 'v2', prv['v'])
        fpols[f"{prv['name']}@{tk(cur['v'])}"] = (tuple(prv['spec']), 'v2', cur['v'])
        fpols[f"a2@{tk(cur['v'])}"] = (B.b_spec(None), 'v2', cur['v'])
    R, Sm, unst = ev(fpols, fl, fr, pool)
    accel = {}
    for i in range(1, len(chain)):
        cur, prv = chain[i], chain[i - 1]
        accel[cur['name']] = ev_acc({'cand': (tuple(cur['spec']), 'v2', cur['v']), 'prev': (tuple(prv['spec']), 'v2', cur['v'])}, fa, pool, (prv['v'], 6.0, 0.01, cur['v']))
    pool.close(); pool.join()
    final, confirmed, best = {}, [], {'v': 0.070, 'zip': B3A, 'name': 'V06-B3-A 300K'}
    broken = False
    for i in range(1, len(chain)):
        cur, prv = chain[i], chain[i - 1]
        Rs, Ss = sub(R, Sm, {'cand': f"{cur['name']}@{tk(cur['v'])}", 'anchor': 'anchor@0.065', 'prev': f"{prv['name']}@{tk(prv['v'])}", 'prev_v': f"{prv['name']}@{tk(cur['v'])}"})
        RA, SA = accel[cur['name']]
        ok, cond = K.mastery(Rs, Ss, cur['v'], RA, SA)
        final[tk(cur['v'])] = {'confirmed': ok, 'conditions': [list(c) for c in cond], 'score': K.score(Ss)}
        if ok and not broken:
            confirmed.append(cur['v'])
            best = {'v': cur['v'], 'zip': sel[tk(cur['v'])]['model_zip'], 'name': f"V06-C {cur['v']:.3f}"}
        else:
            broken = True
    secs = time.time() - t0
    show = ['cruise_mps', 'cruise_ratio', 'unsafe_goal', 'unsafe_stiffslow3', 'unsafe_early', 'unsafe_late', 'broke_rate', 'hard25_per_td', 'peak_p99_bw', 'ds_med_ms',
            'ds_lt30_frac', 'st_surge_mm_06', 'st_pitch_max', 'st_roll_absmax', 'ho_rate_p_peak', 'ho_osc_p', 'step_len_mm', 'cadence_steps_s', 'forward_m', 'reached_1m',
            'time_to_1m_s', 'speed_ratio_p99', 'tau_ratio_p99', 'sat_frac']
    L = head + [f"\nLocked final on {lock['final_seed_set']} ({lock['final_n']} seeds / goal cell, both start protocols, acceleration episodes); {secs / 60:.1f} min. "
                f"Robot start excludes {len(unst)} starts that cannot stand.\n",
                f"## **Fastest safely mastered model: {best['v']:.3f} m/s - `{best['zip']}`**\n",
                f"Confirmed on the locked final: {', '.join(f'{v:.3f}' for v in confirmed) or 'none above 0.070'}.\n"]
    for i in range(1, len(chain)):
        cur, prv = chain[i], chain[i - 1]
        f = final[tk(cur['v'])]
        L += [f"\n## Stage {cur['v']:.3f} m/s - {'CONFIRMED' if f['confirmed'] else 'NOT confirmed'} (model {sel[tk(cur['v'])]['model_zip']})\n",
              '| criterion | ok | detail |', '|---|---|---|'] + [f'| {n} | {"yes" if o else "**NO**"} | {d} |' for n, o, d in f['conditions']]
        names = [f"{cur['name']}@{tk(cur['v'])}", f"{prv['name']}@{tk(prv['v'])}", f"{prv['name']}@{tk(cur['v'])}", f"a2@{tk(cur['v'])}", 'b3a@0.070', 'anchor@0.065']
        names = list(dict.fromkeys(names))
        for p in ('legacy', 'robot'):
            L += [f"\n### {p} start\n", P.table(Sm[p], names, show)]
        RA, SA = accel[cur['name']]
        L += [f"\n### acceleration {prv['v']:.3f} -> {cur['v']:.3f} (robot start)\n", P.table(SA, ['cand', 'prev'], ['unsafe_goal'] + CE.TR_KEYS + ['tr_overshoot_p90', 'tr_settle_med', 'tr_ratio_med'],
                                                                                         [f"{cur['name']}", f"{prv['name']}"])]
    (out / 'REVIEW.md').write_text('\n'.join(L) + '\n')
    review = {'selftest': a.selftest, 'run': str(run), 'state': {k: st.get(k) for k in ('stopped', 'stop_kind', 'new_steps', 'hours', 'rollbacks', 'confirmed_bad')},
              'mastered_training': mastered, 'selection': sel, 'lock': lock, 'final': final, 'confirmed': confirmed, 'best': best,
              'summary': {p: {n: {k: x for k, x in s.items() if k != 'cells'} for n, s in Sm[p].items()} for p in Sm},
              'accel': {k: v[1] for k, v in accel.items()}, 'specs': {n: list(x[0]) for n, x in fpols.items()}, 'seconds': secs}
    (out / 'review.json').write_text(json.dumps(review, indent=1, default=float))
    (run / 'BEST_MODEL.json').write_text(json.dumps({'best': best, 'confirmed': confirmed, 'review': str(out), 'selftest': a.selftest}, indent=1)) if not a.selftest else None
    print(f"[V06C review] fastest safely mastered: {best['v']:.3f} m/s ({best['zip']}) -> {out / 'REVIEW.md'}", flush=True)
    if not a.selftest:
        (V6 / 'results' / 'LATEST_REVIEW_C.txt').write_text(str(out) + '\n')
        R0 = json.loads(reg.read_text())
        R0.setdefault('results', {})['V06-C'] = {'review': str(out), 'evaluated': stamp, 'best': best, 'confirmed': confirmed,
                                                 'stages': {k: {'model': sel[k]['model_zip'], 'confirmed': final[k]['confirmed']} for k in sel}}
        R0['status'] = f"V06-C evaluated: fastest safely mastered {best['v']:.3f} m/s"
        reg.write_text(json.dumps(R0, indent=1) + '\n')
    if a.video:
        py = str(ROOT / '.venv' / 'bin' / 'python')
        for mode in ('steady_robot', 'steady_legacy', 'accel'):
            subprocess.run([py, str(HERE / 'c_video.py'), str(out), '--mode', mode] + (['--selftest-frames'] if a.selftest else []), check=False)


if __name__ == '__main__':
    main()
