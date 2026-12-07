#!/usr/bin/env python3
"""V8 preflight (no training; nothing outside experiments/walk_v8 is written). -> <out>/preflight.json, <out>/v8_init.zip

  1 parent files: hashes; portable/v06a2_400k byte-identical to the components the Pi logged (2026-11-29 V06-A2 floor trials)
  2 protected-file integrity (existing walkers, turning experiments, deploy packages, BOTH, Walk V7)
  3 Juan stub independence: two different stub cycles -> bit-identical episodes
  4 STEP-ZERO PARITY: V8Env with e = 0 vs the DEPLOYED controller (portable/v06a2_400k via bluebot_portable.Controller, the Pi's own
    arithmetic) on identical observations over whole Pi-profile episodes at grips A and N  (max |action difference|)
  5 V8 at initialisation (A2 learner, action_net zeroed, saved as v8_init.zip): e == 0 on every observation and episodes bit-identical
    to PARENT (all 3 grips + native)
  6 dry runs of the three branches (friction treatment realised, config differs from V06-A2 only in juan + v8, std 0.09, e = 0)
  7 EARLY STOP CANNOT PAY: on the parent's own dev episodes (Pi profile, grips A / B / N), for every completed episode and every tick t,
    the discounted (gamma 0.99) and undiscounted continuation sum_{k>=t} r_k (incl. the return outcome) must exceed what stopping
    at t pays instead (the parent's -10 + the return-failure -10 + the forfeited V8 allowance >= 0) - checked as
    min_t continuation > -20; also: mean return of stopped episodes < mean return of completed ones
  8 monitor on v8_init.zip (SAFE, paired deltas 0) + its wall time; training throughput (short run) -> recommended per-branch budget
    for 6-8 h total; ffmpeg present
"""
import argparse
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
import v8_eval as VE  # noqa: E402

RESULTS = {}


def check(name, ok, detail):
    RESULTS[name] = {'pass': bool(ok), 'detail': detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(detail, default=float)[:600]}", flush=True)
    return ok


def c1():
    got = {k: CM.sha(v)[:16] for k, v in CM.PARENT_FILES.items() if k in CM.PARENT_SHA256}
    port = {f: CM.sha(CM.PORTABLE / f) for f in CM.PI_COMPONENTS}
    py = CM.sha(CM.PKG / 'portable' / CM.PI_PORTABLE_PY[0])
    ok = got == CM.PARENT_SHA256 and port == CM.PI_COMPONENTS and py == CM.PI_PORTABLE_PY[1]
    return check('1 parent files', ok, {'parent': got, 'portable_equals_pi_logged': port == CM.PI_COMPONENTS, 'bluebot_portable_py': py == CM.PI_PORTABLE_PY[1]})


def c2():
    r = subprocess.run([sys.executable, str(CM.HERE / 'integrity.py'), 'verify'], capture_output=True, text=True)
    return check('2 integrity', r.returncode == 0, r.stdout.strip()[-300:])


def c3():
    code = ("import sys,json,numpy as np;sys.path.insert(0,%r);import common as CM,env_v8 as E;"
            "env=E.V8Env(CM.v8_config('eval',{'kind':'parent'}));CM.push_state(env);env.set_eval('v7_shell',1.806,'pi',0.6);"
            "o,_=env.reset(seed=%d);q=[]\nwhile True:\n o,r,t,tr,i=env.step(np.zeros(8));q.append(env.env.data.qpos.copy())\n if t or tr: break\n"
            "print(json.dumps(np.array(q).tolist()))") % (str(CM.HERE), CM.SEEDS['V8_DEV'] + 777)
    outs = []
    for v in ('a', 'b'):
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env={**os.environ, 'V8_STUB_CYCLE': v})
        outs.append(np.array(json.loads(r.stdout.strip().splitlines()[-1])))
    ok = outs[0].shape == outs[1].shape and np.array_equal(outs[0], outs[1])
    return check('3 Juan stub independence', ok, {'ticks': len(outs[0]), 'max_abs_diff': float(np.abs(outs[0] - outs[1]).max()) if ok or outs[0].shape == outs[1].shape else 'shape'})


def c4():
    sys.path.insert(0, str(CM.PKG / 'portable'))
    from bluebot_portable import Controller
    from env_v8 import V8Env
    ctl = Controller(str(CM.PORTABLE))
    fr = CM.frozen_friction()
    env = V8Env(CM.v8_config('eval', {'kind': 'parent'}))
    CM.push_state(env)
    worst, n = 0.0, 0
    for grip, seed in (('A', CM.SEEDS['V8_DEV'] + 11), ('N', CM.SEEDS['V8_DEV'] + 12), ('A', CM.SEEDS['V8_DEV'] + 13)):
        env.set_eval('v7_shell', CM.EVAL_KG, 'pi', VE.grip_mu(grip, seed, fr))
        env.reset(seed=seed)
        while True:
            raw = env._raw
            t = env.env.episode.t
            a_pi = ctl.act(np.asarray(raw, float), t)
            _, _, term, trunc, _ = env.step(np.zeros(8))
            worst = max(worst, float(np.abs(np.asarray(env.last_parts['a']) - a_pi).max()))
            n += 1
            if term or trunc:
                break
    return check('4 step-zero parity vs deployed controller', worst < 1e-5, {'observations': n, 'max_abs_action_diff': worst})


def c5(out):
    import math
    import torch as th
    from stable_baselines3 import PPO
    import v06_startup as S
    m = PPO.load(str(CM.PARENT_FILES['a2_zip']), device='cpu')
    S.zero_actor_output(m.policy)
    with th.no_grad():
        m.policy.log_std.fill_(math.log(CM.PPO_STD_APPLIED / CM.K8))
    m.num_timesteps = 0
    init = out / 'v8_init.zip'
    m.save(str(init))
    fr = CM.frozen_friction()
    s = VE.seeds('V8_DEV', 3, offset=500)
    with VE.pool(9) as P:
        rows = []
        for prof, grip in (('pi', 'A'), ('pi', 'B'), ('pi', 'N'), ('native', 'N')):
            rows += VE.evaluate(['PARENT', f'V8:{init}'], prof, grip, s, P, fr)
    cand = f'V8:{init}'
    keys = ['travel_m', 'slide_mm', 'steps', 'stopped', 'ret_success', 'pitch_fwd_15', 'clear_mm']
    same = True
    for r in rows:
        if r['policy'] != cand:
            continue
        p = next(x for x in rows if x['policy'] == 'PARENT' and x['seed'] == r['seed'] and x['placement'] == r['placement']
                 and x['grip'] == r['grip'] and x['profile'] == r['profile'])
        same &= all((np.isnan(r[k]) and np.isnan(p[k])) or r[k] == p[k] for k in keys) and r['e_abs_mean'] == 0.0
    return check('5 V8 at initialisation = parent', same, {'episodes_compared': sum(1 for r in rows if r['policy'] == cand), 'init': str(init)})


def c6():
    import v8_train as T
    rep = {}
    ok = True
    for b in CM.BRANCHES:
        okb, r = T.dry_run(b)
        rep[b] = {'ok': okb, **{k: r['checks'][k] for k in ('mu_eff_min_mean_max', 'bands', 'applied_std', 'config_robust_keys_changed_vs_v06a2', 'pi_share', 'max_abs_e_300_steps')}}
        ok &= okb
    return check('6 dry runs A / B / C', ok, rep)


def c7():
    """per-step rewards of the parent (as PPO receives them before normalisation)."""
    from env_v8 import V8Env
    fr = CM.frozen_friction()
    env = V8Env(CM.v8_config('eval', {'kind': 'parent'}))
    CM.push_state(env)
    g = 0.99
    stop_pay = -20.0
    worst_disc, worst_und, completed, stopped = np.inf, np.inf, [], []
    seeds = VE.seeds('V8_DEV', 10, offset=600)
    for grip in ('A', 'B', 'N'):
        for s in seeds:
            env.set_eval('v7_shell', CM.EVAL_KG, 'pi', VE.grip_mu(grip, s, fr))
            env.reset(seed=s)
            rs = []
            while True:
                _, r, term, trunc, info = env.step(np.zeros(8))
                rs.append(float(r))
                if term or trunc:
                    break
            v = info['v8']
            if v['completed']:
                rs = np.array(rs)
                und = np.cumsum(rs[::-1])[::-1]
                disc = np.zeros_like(rs)
                acc = 0.0
                for k in range(len(rs) - 1, -1, -1):
                    acc = rs[k] + g * acc
                    disc[k] = acc
                worst_disc, worst_und = min(worst_disc, float(disc.min())), min(worst_und, float(und.min()))
                completed.append(float(rs.sum()))
            else:
                stopped.append(float(np.sum(rs)))
    ok = worst_disc > stop_pay and worst_und > stop_pay and (not stopped or np.mean(stopped) < np.mean(completed))
    return check('7 early stop cannot pay', ok, {'min_discounted_continuation': worst_disc, 'min_undiscounted_continuation': worst_und,
                                                 'stop_pays': stop_pay, 'completed_mean_return': float(np.mean(completed)) if completed else None,
                                                 'stopped_mean_return': float(np.mean(stopped)) if stopped else None,
                                                 'n_completed': len(completed), 'n_stopped': len(stopped)})


def c8(out):
    import v8_train as T
    sch = T.V8Schedule(out / 'monitor_check', {}, 1, workers=9)
    sch.model = None
    t0 = time.time()
    rec = sch.evaluate_checkpoint(str(out / 'v8_init'))
    t_mon = time.time() - t0
    if sch.pool is not None:
        sch.pool.close()
        sch.pool.join()
    deltas = {f'{p}_{g}': rec[f'{p}_{g}']['paired']['walk_score']['mean'] for p, g in T.CONDS}
    ok_mon = rec['verdict'] == 'SAFE' and all(abs(d) < 1e-12 for d in deltas.values())
    bench = out / 'bench'
    if bench.exists():
        shutil.rmtree(bench)
    t0 = time.time()
    r = subprocess.run([sys.executable, str(CM.HERE / 'v8_train.py'), '--branch', 'C', '--run-dir', str(bench), '--max-steps', '61440', '--no-monitor'],
                       capture_output=True, text=True)
    b = json.loads((bench / 'BENCH.json').read_text()) if (bench / 'BENCH.json').exists() else {'steps_per_s': float('nan')}
    rate = float(b['steps_per_s'])
    n_ck = lambda steps: steps // T.MON['every']
    fixed_h = 0.35                                     # preflight + final evaluation + videos + integrity (measured components)
    budget = None
    for steps in range(12_000_000, 1_000_000, -250_000):
        hours = 3 * (steps / (0.85 * rate) + n_ck(steps) * (t_mon * 0.7)) / 3600 + fixed_h
        if hours <= 7.0:
            budget = {'steps_per_branch': steps, 'est_hours_total': hours, 'assumed_rate': 0.85 * rate, 'monitor_s': t_mon * 0.7}
            break
    ff = shutil.which('ffmpeg')
    ok = ok_mon and np.isfinite(rate) and budget is not None and ff is not None
    (out / 'budget.json').write_text(json.dumps(budget, indent=1) + '\n')
    return check('8 monitor + throughput + budget', ok, {'monitor_verdict': rec['verdict'], 'paired_walk_score_deltas': deltas,
                                                          'monitor_seconds_first_incl_parent': t_mon, 'train_steps_per_s': rate,
                                                          'budget': budget, 'ffmpeg': ff, 'bench_stderr_tail': r.stderr[-200:] if r.returncode else ''})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(CM.RESULTS / 'preflight'))
    ap.add_argument('--quick', action='store_true', help='skip the throughput benchmark (launch-time re-check)')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    CM.frozen_friction()
    ok = c1() & c2() & c3() & c4() & c5(out) & c6() & c7()
    if not a.quick:
        ok &= c8(out)
    rep = {'pass': bool(ok), 'minutes': (time.time() - t0) / 60, 'checks': RESULTS, 'time': time.strftime('%Y-%m-%dT%H:%M:%S')}
    (out / 'preflight.json').write_text(json.dumps(rep, indent=1, default=float) + '\n')
    print(f"V8 PREFLIGHT {'PASS' if ok else 'FAIL'} ({rep['minutes']:.1f} min) -> {out / 'preflight.json'}")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
