#!/usr/bin/env python3
"""Overnight 2026-12-10 pipeline (SIMULATION ONLY, Mac; nothing is sent to the Pi). User 01:50-02:05:
  v13 (the tilt-fix walker v13_line_tilt_6258k) is TRAINED INTO v31_strait_feet: each foot's footprints on a line parallel to the
  green line, <= 13 cm sideways after 30 s walks (or the best possible); then F1.1_15 (v31 -> 15 cm/s) -> F1.2_20 -> F1.3_25, each
  from the previous, straight path and forward tilt < 13 deg kept, learning to accelerate (command ramp) instead of jumping;
  F1.4_30 / F1.5_35 only with time left before the deadline and every model performing well. Stage times adapt (chunks of
  CHUNK_H; a stage that passes early hands its time on).
Training: v13_line_20261209/train_line.py (mode 'foot': footprint-line cost, auto-tuned weight; speed curriculum + pitch tuner for
the F stages; hip-roll stiffness randomisation 'hw'), one arm per stage on all 10 cores (v31's first chunk: two arms, then the
better). Evaluation after each chunk: f1_eval (DEV starts, 8 per robot, 30 s walks, Pi rules; robots nominal + weakR [+ weakL]).
State: f1_speed_20261210/orchestrator_state.json; log orchestrator.log; report REPORT_F1.md.
    nohup .venv/bin/python experiments/f1_speed_20261210/orchestrate_f1.py > experiments/f1_speed_20261210/orchestrator.out 2>&1 &"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
LINE = PKG / 'experiments' / 'v13_line_20261209'
sys.path.insert(0, str(LINE))
sys.path.insert(0, str(HERE))
import line as L  # noqa: E402
import f1_eval as F  # noqa: E402

DEADLINE = time.mktime(time.strptime('2026-12-10 11:45:00', '%Y-%m-%d %H:%M:%S'))
S_UNTIL = time.mktime(time.strptime('2026-12-10 05:45:00', '%Y-%m-%d %H:%M:%S'))   # v31 stage cap (unless it passes earlier)
CHUNK_H = 1.0
PY = str(PKG / '.venv' / 'bin' / 'python')
STF = HERE / 'orchestrator_state.json'
LOG = HERE / 'orchestrator.log'
SPEEDS = [('F1.1_15', 0.15), ('F1.2_20', 0.20), ('F1.3_25', 0.25), ('F1.4_30', 0.30), ('F1.5_35', 0.35)]
MANDATORY = 3                                     # F1.1..F1.3; F1.4 / F1.5 only with time and good models
HW = {'rweak': {'L': [0.85, 1.0], 'R': [0.35, 0.6]}, 'rand': {'L': [0.4, 1.0], 'R': [0.4, 1.0]}}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def load():
    return json.loads(STF.read_text()) if STF.exists() else {'stages': {}, 'order': [], 'started': time.strftime('%Y-%m-%d %H:%M:%S')}


def save(S):
    STF.write_text(json.dumps(S, indent=1, default=float))


def latest_ckpt(run):
    ck = sorted((run / 'checkpoints').glob('ln_*k.zip'), key=lambda p: int(p.stem.split('_')[1][:-1]))
    return ck[-1] if ck else None


def train_chunk(arms, hours):
    """arms: list of (arm_name, run_dir, override dict or None). Runs them in parallel, n_envs split over 10 cores."""
    procs = []
    n_envs = int(os.environ.get('F1_N_ENVS', 10 // len(arms)))   # 14:45: compute split between parallel runners (v32 / v33 A/B)
    for arm, run, ov in arms:
        run.mkdir(parents=True, exist_ok=True)
        if ov is not None and not (run / 'arm_override.json').exists():
            (run / 'arm_override.json').write_text(json.dumps(ov, indent=1))
        cmd = [PY, str(LINE / 'train_line.py'), '--arm', arm, '--run', str(run), '--hours', str(hours), '--hours-from-now', str(hours),
               '--steps', '100000000', '--n-envs', str(n_envs)]
        f = open(run.parent / f'runs_{run.name}.log', 'a')
        procs.append((arm, subprocess.Popen(cmd, cwd=str(PKG), stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))))
        log(f'train {arm} -> {run.name}: pid {procs[-1][1].pid}, {hours:.2f} h, {n_envs} envs')
    for arm, p in procs:
        rc = p.wait()
        log(f'train {arm} exited {rc}')


def robots_for(hw_name):
    return ['nominal', 'weakR'] + (['weakL'] if hw_name == 'rand' else [])


def evaluate(models, robots, v, accel):
    try:
        rows = F.run(models, robots, v, accel, n=8, workers=10)
    except Exception as e:                                     # noqa: BLE001  (training goes on even if an evaluation fails)
        log(f'EVAL FAILED: {e!r}')
        return {lab: {} for lab, _ in models}
    out = {}
    for lab, _ in models:
        out[lab] = F.summarize([r for r in rows if r['label'] == lab])
    return out


def score(Sm, target_v=None):
    """lower = better: mean over robots of |footprint line| + |sideways at 30 s| / 13 cm (+ speed shortfall in cm/s x 1.0) +
    5 x completion deficit below 75 % + 5 x time above 13 deg (s/walk)."""
    if not Sm:
        return 1e6
    tot = 0.0
    for rb, s in Sm.items():
        x = (s['foot_line_abs_med'] if s['foot_line_abs_med'] == s['foot_line_abs_med'] else 30.0)
        x += (s['lat_end_abs_med_cm'] if s['lat_end_abs_med_cm'] == s['lat_end_abs_med_cm'] else 100.0) / 13.0
        if target_v is not None:
            vs = s['v_ss_med'] if s['v_ss_med'] == s['v_ss_med'] else 0.0
            x += max(0.0, target_v - vs) * 100.0
        x += 5.0 * max(0.0, 0.75 - s['completed'] / max(s['n'], 1)) * 4
        x += 5.0 * s['above13_mean_s']
        tot += x
    return tot / max(len(Sm), 1)


def v31_stage(S):
    st = S['stages'].setdefault('v31_strait_feet', {'chunks': [], 'status': 'running'})
    R = L.RUNS
    if 'arm' not in st:                                   # first chunk: continue BOTH first-hour arms (new cost shape), then pick
        cand = []
        for name, hwn in (('v13_foot_rweak', 'rweak'), ('v13_foot_rand', 'rand')):
            fin = sorted((R / name / 'final').glob('ln_final_*k.zip'))
            cand.append((hwn, str(fin[-1])[:-4] if fin else L.TILT_FINAL))
        base_models = [('start v13_line_tilt_6258k', L.TILT_FINAL + '.zip')]
        st['base_eval'] = evaluate(base_models, ['nominal', 'weakR', 'weakL'], 0.025, 0.01)['start v13_line_tilt_6258k'] or \
            {'nominal': {'above13_mean_s': 0.4, 'foot_line_abs_med': float('nan'), 'lat_end_abs_med_cm': float('nan'), 'completed': None}}
        log(f"v31: start model eval {json.dumps({k: (round(v['foot_line_abs_med'], 1), round(v['lat_end_abs_med_cm'], 1), v['completed']) for k, v in st['base_eval'].items()})}")
        save(S)
        arms = []
        for hwn, init in cand:
            arm = 'v31_strait_feet' if hwn == 'rweak' else 'v31_strait_feet_r'
            arms.append((arm, R / arm, {'init': init, 'hw': HW[hwn], 'w0': L.FOOT['w0']}))
        hours = min(CHUNK_H * 1.25, max(0.25, (S_UNTIL - time.time()) / 3600))
        train_chunk(arms, hours)
        models = []
        for arm, run, _ in arms:
            c = latest_ckpt(run)
            if c:
                models.append((arm, str(c)))
        ev = evaluate(models, ['nominal', 'weakR', 'weakL'], 0.025, 0.01)
        best = None
        for arm, z in models:
            sc = score(ev[arm])
            ok, why = F.accept(ev[arm], above13_s=max(0.1, st['base_eval']['nominal']['above13_mean_s'] * 1.0)) if ev[arm] else (False, ['eval failed'])
            st['chunks'].append({'arm': arm, 'ckpt': z, 'eval': ev[arm], 'score': sc, 'accepted': ok, 'why': why, 'at': time.strftime('%H:%M:%S')})
            log(f'v31 chunk 1 {arm}: score {sc:.2f} accepted {ok} {why}')
            if best is None or (ok, -sc) > (best[2], -best[1]):
                best = (arm, sc, ok, z)
        st['arm'] = best[0]
        st['hw'] = 'rweak' if best[0] == 'v31_strait_feet' else 'rand'
        st['best'] = {'ckpt': best[3], 'score': best[1], 'accepted': best[2]}
        save(S)
        if best[2]:
            st['status'] = 'accepted'
            save(S)
            return
    while time.time() < S_UNTIL - 600 and st['status'] == 'running':
        arm = st['arm']
        hours = min(CHUNK_H, (S_UNTIL - time.time()) / 3600)
        if hours < 0.25:
            break
        train_chunk([(arm, L.RUNS / arm, None)], hours)
        z = str(latest_ckpt(L.RUNS / arm))
        ev = evaluate([(arm, z)], robots_for(st['hw']), 0.025, 0.01)[arm]
        sc = score(ev)
        ok, why = F.accept(ev, above13_s=max(0.1, st['base_eval']['nominal']['above13_mean_s'])) if ev else (False, ['eval failed'])
        st['chunks'].append({'arm': arm, 'ckpt': z, 'eval': ev, 'score': sc, 'accepted': ok, 'why': why, 'at': time.strftime('%H:%M:%S')})
        log(f'v31 chunk {len(st["chunks"])} {arm}: score {sc:.2f} accepted {ok} {why}')
        if (ok, -sc) > (st['best']['accepted'], -st['best']['score']):
            st['best'] = {'ckpt': z, 'score': sc, 'accepted': ok}
        save(S)
        if ok:
            st['status'] = 'accepted'
    if st['status'] == 'running':
        st['status'] = 'time cap (best kept)'
    save(S)


def speed_stage(S, name, target, parent_ckpt, hw_name, v0, pitch_k0, stage_hours):
    st = S['stages'].setdefault(name, {'chunks': [], 'status': 'running', 'target': target, 'parent': parent_ckpt, 'hw': hw_name, 'v0': v0})
    run = L.RUNS / name
    ov = {'init': parent_ckpt[:-4] if parent_ckpt.endswith('.zip') else parent_ckpt, 'hw': HW[hw_name], 'w0': L.FOOT['w0'],
          'speed': {'v0': v0, 'target': target, 'accel0': L.SPD['accel0']}, 'pitch_k0': pitch_k0}
    t_end = time.time() + stage_hours * 3600
    st.setdefault('best', {'ckpt': None, 'score': 1e9, 'accepted': False})
    log(f'{name}: start, target {target} m/s from v0 {v0}, parent {Path(parent_ckpt).name}, {stage_hours:.2f} h budget, hw {hw_name}')
    save(S)
    while st['status'] == 'running':
        hours = min(CHUNK_H, (min(t_end, DEADLINE) - time.time()) / 3600)
        if hours < 0.25:
            break
        train_chunk([(name, run, ov)], hours)
        z = str(latest_ckpt(run))
        tsf = json.loads((run / 'train_state.json').read_text())
        sp = tsf.get('spd') or {}
        accel = float(sp.get('accel', L.SPD['accel0']))
        ev = evaluate([(name, z)], robots_for(hw_name), target, accel)[name]
        sc = score(ev, target)
        ok, why = F.accept(ev, target_v=target) if ev else (False, ['eval failed'])
        st['chunks'].append({'ckpt': z, 'eval': ev, 'score': sc, 'accepted': ok, 'why': why, 'v_now': sp.get('v'), 'accel': accel,
                             'pitch_k': (tsf.get('pk') or {}).get('k'), 'at': time.strftime('%H:%M:%S')})
        log(f'{name} chunk {len(st["chunks"])}: curriculum v {sp.get("v")} accel {accel:.3f}; eval at {target}: '
            f'{json.dumps({k: (round(v["v_ss_med"], 3), round(v["foot_line_abs_med"], 1), v["completed"], round(v["above13_mean_s"], 2)) for k, v in ev.items()})}; '
            f'score {sc:.2f} accepted {ok} {why}')
        if (ok, -sc) > (st['best']['accepted'], -st['best']['score']):
            st['best'] = {'ckpt': z, 'score': sc, 'accepted': ok, 'eval': ev, 'accel': accel}
        save(S)
        if ok:
            st['status'] = 'accepted'
    if st['status'] == 'running':
        st['status'] = 'time cap (best kept)'
    save(S)


def publish_best(S, name):
    st = S['stages'][name]
    b = st.get('best', {}).get('ckpt')
    if not b:
        return None
    dst = L.RUNS / name / 'best'
    dst.mkdir(parents=True, exist_ok=True)
    stem = b[:-4]
    out = dst / f"{name}_{Path(stem).name.replace('ln_', '')}"
    for suf in ('.zip', '_vecnormalize.pkl'):
        shutil.copy2(stem + suf, str(out) + suf)
    st['best_published'] = str(out) + '.zip'
    save(S)
    log(f'{name}: best -> {out}.zip (accepted {st["best"].get("accepted")})')
    return str(out) + '.zip'


def report(S):
    lines = ['# Overnight 12-10: v13 -> v31_strait_feet -> F1 speed ladder (SIMULATION ONLY)', '', f'Updated {time.strftime("%Y-%m-%d %H:%M")}. '
             'Robots: nominal, weakR (right hip-roll servo x0.45, the sim robot that crabs like the real one)' +
             ', weakL. DEV starts, 30 s walks, Pi rules, 1.839 kg. Footprint line = angle of each foot\'s touchdown line vs the green line.', '']
    for name in S['order']:
        st = S['stages'][name]
        b = st.get('best') or {}
        lines += [f"## {name}: {st['status']}", '', f"best: {st.get('best_published') or b.get('ckpt')} (score {b.get('score', float('nan')):.2f})", '',
                  '| chunk | at | ckpt | v_now | robot | completed | early stops | steady speed m/s | footprint line deg (abs med) | sideways 30 s cm (abs med) | crab deg | >13 deg s/walk | accepted |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for i, c in enumerate(st['chunks']):
            for rb, s in c['eval'].items():
                lines.append(f"| {i + 1} | {c['at']} | {Path(c['ckpt']).name} | {c.get('v_now', '')} | {rb} | {s['completed']}/{s['n']} | {s['early_stops']} | "
                             f"{s['v_ss_med']:.3f} | {s['foot_line_abs_med']:.1f} | {s['lat_end_abs_med_cm']:.1f} | {s['crab_med']:+.1f} | {s['above13_mean_s']:.2f} | "
                             f"{'yes' if c['accepted'] else 'no: ' + '; '.join(c['why'])[:120]} |")
        lines.append('')
    (HERE / 'REPORT_F1.md').write_text('\n'.join(lines) + '\n')


def main():
    S = load()
    log('orchestrator start (pid %d); waiting for the first-hour footprint run to finish' % os.getpid())
    ev_log = LINE / 'events.log'
    while 'foot supervisor exit' not in ev_log.read_text():
        time.sleep(30)
    log('first-hour run finished')
    if 'v31_strait_feet' not in S['order']:
        S['order'].append('v31_strait_feet')
    if S['stages'].get('v31_strait_feet', {}).get('status', 'running') == 'running':
        try:
            v31_stage(S)
        except Exception as e:                                 # noqa: BLE001
            log(f'v31 stage error: {e!r}')
            S['stages'].setdefault('v31_strait_feet', {})['status'] = f'error {e!r}'
            save(S)
    parent = publish_best(S, 'v31_strait_feet') or (L.TILT_FINAL + '.zip')
    report(S)
    hw_name = S['stages'].get('v31_strait_feet', {}).get('hw', 'rweak')
    pitch_k0 = L.PITCH['k']
    v0 = 0.05
    for i, (name, target) in enumerate(SPEEDS):
        left = DEADLINE - time.time()
        remaining_mandatory = max(1, MANDATORY - i)
        if i >= MANDATORY:
            prev = S['stages'].get(SPEEDS[i - 1][0], {})
            if left < 1.5 * 3600 or not prev.get('best', {}).get('accepted'):
                log(f'{name}: skipped ({left / 3600:.1f} h left, previous accepted {prev.get("best", {}).get("accepted")})')
                break
        if left < 0.5 * 3600:
            log(f'{name}: skipped, {left / 3600:.2f} h left')
            break
        stage_hours = left / 3600 / remaining_mandatory if i < MANDATORY else left / 3600
        if name not in S['order']:
            S['order'].append(name)
        if S['stages'].get(name, {}).get('status', 'running') == 'running':
            try:
                speed_stage(S, name, target, parent, hw_name, v0, pitch_k0, stage_hours)
            except Exception as e:                             # noqa: BLE001
                log(f'{name} error: {e!r}')
                S['stages'].setdefault(name, {})['status'] = f'error {e!r}'
                save(S)
        nb = publish_best(S, name)
        report(S)
        if nb:
            parent = nb
            b = S['stages'][name]['best']
            ach = [s['v_ss_med'] for s in (b.get('eval') or {}).values() if s['v_ss_med'] == s['v_ss_med']]
            v0 = max(0.05, round(min(ach) - 0.02, 2)) if ach else target - 0.05
            tsf = json.loads((L.RUNS / name / 'train_state.json').read_text())
            pitch_k0 = float((tsf.get('pk') or {}).get('k', pitch_k0))
    report(S)
    log('orchestrator done')


if __name__ == '__main__':
    main()
