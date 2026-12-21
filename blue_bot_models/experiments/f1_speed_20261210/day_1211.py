#!/usr/bin/env python3
"""12-11 8 h run (SIMULATION ONLY, until 16:30), user 08:25:
  "take v41.2, and use it to train v41.4; increase the penalty for crossing 12 tilt forward angle so we can teach it to walk more stable.
   when v41.4 improves and reduces time over 13 degrees to almost 0 (while maintaining all the performance of the current v41.2!), we can
   restart the F1 trainings as F1.10, 11, 12 each increasing the speed by an additional top speed of 5 percent. if the model is able to
   maintain its straightness / closeness to the green line, keep its tilt from crossing 13, and has mastered the new speed you can move on
   to the next. if all F1.11, 12, 13 are a success you can continue to [F1.]14, 15."

Phase A  v41.4 (= v41.2 40.8M + fixed tilt cost 10 e + 20 e^2 above 12 deg; started 08:35 by hand, arm_run until 16:30) alone on the Mac.
         Check every 2M (DEV x32 per robot, normal + weak-right, Pi command 0.025). SUCCESS when on both robots time above 13 deg <= 0.3 s
         per walk AND vs v41.2's night result (DEV x64): mean drift <= +1.0 cm/m, stops per 64 walks <= +4, mean |foot + torso direction|
         <= +1.0 deg; a passing check is confirmed on DEV x64 (seeds 0-63) before it counts.
Phase B  F1.10 ... F1.15 from the previous success: command 0.025 x (1 + 0.05 n), speed reward toward the measured v41.4 speed x
         (1 + 0.05 n) (line.py F1.*). Same checks at the stage's command, the reference = v41.4's success (x64), plus speed: steady speed
         on each robot >= 0.98 x (its v41.4 speed) x (1 + 0.05 n). Stage success (confirmed x64) -> next stage from that checkpoint.
         A stage that has not succeeded keeps training until the deadline.
Phase C  16:30: all training stops; final table (DEV x64) of v41.2, v41.4's best and every F1 stage's best at its own command;
         report DAY_1211_REPORT.md; if v41.4 succeeded: agent session bundle for it (agent_check_v40.py <K> v41.4 v41p4).
Log day_1211.log, state day_1211_state.json, every check day_1211_checks.json."""
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
END_S = '2026-12-11 16:30'
END = time.mktime(time.strptime(END_S, '%Y-%m-%d %H:%M'))
sys.argv = ['queue_v35.py', END_S]
sys.path.insert(0, str(HERE))
import queue_v35 as Q  # noqa: E402
F = Q.CV.F
Q.LOG = HERE / 'day_1211.log'
ROOT, RUNS = Q.ROOT, Q.RUNS
PY = str(ROOT / '.venv/bin/python')
STF = HERE / 'day_1211_state.json'
CHK = HERE / 'day_1211_checks.json'
EVERY = 2000
BASE_CMD = 0.025
STAGES = [f'F1.{i}' for i in range(10, 16)]


def log(m):
    Q.log(m)


def stl():
    return json.loads(STF.read_text()) if STF.exists() else {'phase': 'A', 'stages_done': []}


def sts(st):
    STF.write_text(json.dumps(st, indent=1, default=float))


def fnum(v, fb):
    return fb if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def comps(S):
    rbs = ('nominal', 'weakR')
    n = sum(S[rb]['n'] for rb in rbs)
    return {'drift': sum(fnum(S[rb]['drift_cm_per_m_med'], 50.0) for rb in rbs) / 2,
            'stops64': 64.0 * sum(S[rb]['n'] - S[rb]['completed'] for rb in rbs) / max(n, 1),
            'angles': sum(fnum(S[rb].get('foot_yaw_abs_mean'), 10.0) + fnum(S[rb].get('nose_abs_mean'), 10.0) for rb in rbs) / 2,
            'above13': {rb: fnum(S[rb]['above13_mean_s'], 10.0) for rb in rbs}, 'v_ss': {rb: fnum(S[rb]['v_ss_med'], 0.0) for rb in rbs}}


def verdict(c, ref, speed=None):
    why = [f'{rb} above 13 deg {c["above13"][rb]:.2f} s > 0.3' for rb in ('nominal', 'weakR') if c['above13'][rb] > 0.3]
    if c['drift'] > ref['drift'] + 1.0:
        why.append(f"drift {c['drift']:.1f} > {ref['drift'] + 1.0:.1f}")
    if c['stops64'] > ref['stops64'] + 4.0:
        why.append(f"stops {c['stops64']:.0f}/64 > {ref['stops64'] + 4.0:.0f}")
    if c['angles'] > ref['angles'] + 1.0:
        why.append(f"angles {c['angles']:.1f} > {ref['angles'] + 1.0:.1f}")
    if speed:
        for rb in ('nominal', 'weakR'):
            if c['v_ss'][rb] < 0.98 * speed[rb]:
                why.append(f"{rb} speed {c['v_ss'][rb]:.4f} < {0.98 * speed[rb]:.4f}")
    return not why, why


def evaluate(arm, k, cmd, n):
    z = RUNS / arm / 'checkpoints' / f'ln_{k}k.zip'
    S = F.summarize(F.run([(f'{arm}@{k}', str(z))], ['nominal', 'weakR'], cmd, 0.01, n=n, workers=10))
    rec = json.loads(CHK.read_text()) if CHK.exists() else []
    rec.append({'arm': arm, 'k': k, 'cmd': cmd, 'n': n, 'at': time.strftime('%H:%M'), 'S': S, 'c': comps(S)})
    CHK.write_text(json.dumps(rec, indent=1, default=float))
    return S, comps(S)


def start(arm):
    if Q.runner_pid(arm) or Q.trainer_pid(arm):
        return
    out = open(HERE / f'arm_run_{arm}.out', 'a')
    p = subprocess.Popen([PY, str(HERE / 'arm_run.py'), arm, END_S], cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', F1_N_ENVS='10'), start_new_session=True)
    log(f'start {arm}: runner {p.pid} until {END_S}')


def grid(arm):
    return sorted(int(p.stem.split('_')[1][:-1]) for p in (RUNS / arm / 'checkpoints').glob('ln_*k.zip')
                  if int(p.stem.split('_')[1][:-1]) % 400 == 0 and Path(str(p)[:-4] + '_vecnormalize.pkl').exists())


def run_phase(arm, cmd, ref, speed, k0):
    """check every EVERY from k0 until success (confirmed x64) or the deadline. Returns (k, S64, c64) or None."""
    start(arm)
    k = k0 + EVERY
    while time.time() < END - 60:
        if k in grid(arm):
            time.sleep(20)
            S, c = evaluate(arm, k, cmd, 32)
            ok, why = verdict(c, ref, speed)
            log(f"{arm} check {k / 1000:.1f}M (cmd {cmd:.5f}): above13 {c['above13']}, drift {c['drift']:.2f}, stops {c['stops64']:.0f}/64, angles {c['angles']:.2f}, "
                f"speed {c['v_ss']} -> {'PASS' if ok else 'no: ' + '; '.join(why)}")
            if ok:
                S64, c64 = evaluate(arm, k, cmd, 64)
                ok64, why64 = verdict(c64, ref, speed)
                log(f"{arm} {k / 1000:.1f}M confirmation x64: above13 {c64['above13']}, drift {c64['drift']:.2f}, stops {c64['stops64']:.0f}/64, "
                    f"angles {c64['angles']:.2f}, speed {c64['v_ss']} -> {'SUCCESS' if ok64 else 'not confirmed: ' + '; '.join(why64)}")
                if ok64:
                    return k, S64, c64
            k += EVERY
        else:
            time.sleep(30)
    return None


def fork(src, dst, k, override):
    import fork_v35
    fork_v35.fork(src, dst, f'ln_{k}k')
    f = RUNS / dst / 'train_state.json'
    st = json.loads(f.read_text())
    D = st['dir']
    recent = [u['completed'] for u in D['updates'][-6:] if 'completed' in u]
    if recent:
        D['ref'] = {'completed': sum(recent) / len(recent), 'speed': D['ref']['speed'], 'steps': k * 1000, 'reset': time.strftime('%Y-%m-%d %H:%M:%S')}
    f.write_text(json.dumps(st, indent=1, default=float))
    (RUNS / dst / 'arm_override.json').write_text(json.dumps(override, indent=1))
    log(f'fork {src} {k}k -> {dst}, override {override}')


def final(st):
    rec = json.loads(CHK.read_text()) if CHK.exists() else []

    def best(arm):
        R = [r for r in rec if r['arm'] == arm and r['n'] == 32]
        if not R:
            return None
        return min(R, key=lambda r: r['c']['drift'] + 0.25 * r['c']['stops64'] + 2.0 * sum(r['c']['above13'].values()) / 2 + 0.5 * r['c']['angles'])
    cands = [('v41.2', 40800, BASE_CMD)]
    b = st.get('A_success') or (best('v41.4') and {'k': best('v41.4')['k']})
    if b:
        cands.append(('v41.4', b['k'], BASE_CMD))
    for i, s in enumerate(STAGES):
        r = next((x for x in st.get('stages_done', []) if x['arm'] == s), None) or (best(s) and {'k': best(s)['k'], 'cmd': best(s)['cmd']})
        if r:
            cands.append((s, r['k'], r.get('cmd', BASE_CMD * (1 + 0.05 * (i + 1)))))
    rows = []
    for arm, k, cmd in cands:
        S, c = evaluate(arm, k, cmd, 64)
        rows.append((arm, k, cmd, S, c))
        log(f"final {arm} {k / 1000:.1f}M cmd {cmd:.5f}: {c}")
    L = ['# 12-11 day run: v41.4 (tilt) and the F1.10+ speed ladder (SIMULATION ONLY)', '', f'Written {time.strftime("%Y-%m-%d %H:%M")}. Each row: DEV x64 '
         'per robot (normal + weak-right hip roll x0.45), 30 s walks, Pi rules, 1.839 kg, at the model\'s own walking command.', '',
         f"v41.4 success: {st.get('A_success', {}).get('k', 'not reached')}; stages succeeded: {[x['arm'] for x in st.get('stages_done', [])]}", '',
         '| model | steps | command | time above 13 deg s/walk (normal / weak-right) | drift cm per m (normal / weak-right) | completed of 64 | steady speed m/s | foot + torso direction deg |',
         '|---|---|---|---|---|---|---|---|']
    for arm, k, cmd, S, c in rows:
        n, w = S['nominal'], S['weakR']
        L.append(f"| {arm} | {k / 1000:.1f}M | {cmd:.5f} | {n['above13_mean_s']:.2f} / {w['above13_mean_s']:.2f} | {n['drift_cm_per_m_med']:.1f} / {w['drift_cm_per_m_med']:.1f} | "
                 f"{n['completed']} / {w['completed']} | {n['v_ss_med']:.3f} / {w['v_ss_med']:.3f} | {c['angles']:.1f} |")
    L += ['', 'Every check: day_1211_checks.json; log day_1211.log.']
    (HERE / 'DAY_1211_REPORT.md').write_text('\n'.join(L) + '\n')
    if st.get('A_success'):
        subprocess.run([PY, str(HERE / 'agent_check_v40.py'), str(st['A_success']['k']), 'v41.4', 'v41p4'], cwd=str(ROOT),
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        log('agent bundle for v41.4 built (AGENT_V41P4.md)')


def main():
    st = stl()
    log(f"day start, phase {st['phase']}, end {END_S}")
    ref = None
    for r in json.loads((HERE / 'final_ranking_1211.json').read_text()):
        if r['arm'] == 'v41.2':
            ref = comps(r['S'])
    st['ref_v41.2'] = ref
    sts(st)
    log(f'reference v41.2 40.8M (x64): {ref}')
    if st['phase'] == 'A':
        res = run_phase('v41.4', BASE_CMD, ref, None, 40800 if not st.get('A_last') else st['A_last'])
        if res:
            k, S64, c64 = res
            st['A_success'] = {'k': k, 'c': c64}
            st['speed_base'] = c64['v_ss']
            st['phase'] = 'B'
            Q.stop('v41.4')
        else:
            st['phase'] = 'C'
        sts(st)
    if st['phase'] == 'B':
        parent, pk = 'v41.4', st['A_success']['k']
        ref_b = st['A_success']['c']
        for i, name in enumerate(STAGES):
            if any(x['arm'] == name for x in st['stages_done']):
                parent, pk = name, next(x['k'] for x in st['stages_done'] if x['arm'] == name)
                continue                                       # the reference stays v41.4's success (straightness / tilt / stops)
            if time.time() > END - 45 * 60:
                log(f'{name}: not started, less than 45 min left')
                break
            f = 1 + 0.05 * (i + 1)
            cmd = round(BASE_CMD * f, 6)
            speed = {rb: st['speed_base'][rb] * f for rb in ('nominal', 'weakR')}
            ov = {'cmd_v': cmd, 'cmd_accel': 0.01, 'spd_target': round(sum(speed.values()) / 2, 5), 'spd_w': 50.0, 'spd_band': 0.01}
            if not (RUNS / name).exists():
                fork(parent, name, pk, ov)
            res = run_phase(name, cmd, ref_b, speed, pk)
            Q.stop(name)
            if not res:
                log(f'{name}: no success before the deadline')
                break
            k, S64, c64 = res
            st['stages_done'].append({'arm': name, 'k': k, 'cmd': cmd, 'speed_target': speed, 'c': c64})
            sts(st)
            log(f'{name} SUCCESS at {k / 1000:.1f}M: command {cmd}, speed {c64["v_ss"]} (target {speed})')
            parent, pk = name, k
        st['phase'] = 'C'
        sts(st)
    if st['phase'] == 'C':
        while time.time() < END - 60 and any(Q.runner_pid(a) or Q.trainer_pid(a) for a in ['v41.4'] + STAGES):
            time.sleep(30)
        for a in ['v41.4'] + STAGES:
            if Q.runner_pid(a) or Q.trainer_pid(a):
                Q.stop(a)
        final(st)
        st['phase'] = 'done'
        sts(st)
        log('day done')


if __name__ == '__main__':
    main()
