#!/usr/bin/env python3
"""Unattended night 12-11 (SIMULATION ONLY), user 02:15: "give v40 all the compute until it plateaus ... then v41.1, 2, 3 in this order
... v40 can spend the entire night if it keeps improving [stops early less, walks straighter, keeps its feet and torso more parallel to the
green line on average] ... end it tomorrow at 8 am, then make the evals and videos, then a zip of the 5 best models to airdrop, best to worst".

  1. v36 and v38 stop (final checkpoints kept). v40 trains alone (10 envs, the whole Mac), checked every 4M steps (DEV x32 per robot).
     Score per check (lower = better): mean drift cm per m (normal, weak-right) + 0.25 x stops per 64 walks + mean s/walk above 13 deg
     + 0.5 x (mean |foot direction| + mean |torso direction|, deg; the user's "sum of the angles at each step", per step).
     Plateau: >= 5 checks and the mean of the last 3 is not 0.5 better than the mean of the 3 before (single checks are +-1 noisy).
  1b. (user 02:50) BEFORE v41: v40 as the AGENT's walker: agent_check_v40.py at v40's best checkpoint (simulated agent sequence walk ->
     Stop_and_Stand -> hold -> Walk_Forward -> Stop_and_Stand vs the agent's v19_sess_w6000k; session bundle v19_sess_v40_<K>k + add-only Pi
     install folder) and the Pi controller's closed-loop session parity test (tests/session_vs_sim.py) on that bundle.
  2. Time left -> v41.1, v41.2, v41.3 one after another (equal shares of the time left, each forked from v40's best-scoring checkpoint,
     tuner reference reset to v40's level), checked every 2M.
  3. 08:00 everything stops. Final ranking: the best-scoring checkpoint of every candidate (v34 v36 v37 v38 v40 v41.x) on DEV x64 per robot
     (twice the checks), same score. Videos of the top 3 (all walks + one start, normal + weak-right). Report REPORT_NIGHT_1211.md.
  4. ~/Desktop/BlueBot_best5_20261211.zip: the top 5 (model .zip + VecNormalize .pkl, rank in the name), README (ranking, what each is,
     numbers), the report and the videos. Log overnight_1211.log, state overnight_1211_state.json."""
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
END_S = '2026-12-11 08:00'
END = time.mktime(time.strptime(END_S, '%Y-%m-%d %H:%M'))
sys.argv = ['queue_v35.py', END_S]
sys.path.insert(0, str(HERE))
import queue_v35 as Q  # noqa: E402
CV = Q.CV
F = CV.F
Q.LOG = HERE / 'overnight_1211.log'
ROOT = Q.ROOT
PY = str(ROOT / '.venv/bin/python')
RUNS = Q.RUNS
VID = HERE.parent / 'videos_20261209'
STF = HERE / 'overnight_1211_state.json'
V41 = ['v41.1', 'v41.2', 'v41.3']
POOL = ['v34', 'v36', 'v37', 'v38', 'v40'] + V41
ROLE = {'v34': 'v33 + hip roll at home (before the foot / torso direction terms)', 'v36': 'v35 + foot / torso direction terms x weight',
        'v37': 'v36 + distance 3d + 0.2d^2 (feet + torso)', 'v38': 'v37 + stronger foot / torso direction',
        'v40': 'v36 + stop charge (capped), launch limits (first 10 cm: tilt, spin, heading), torso twist > 1 rad/s',
        'v41.1': 'v40 + stay-on-the-line distance costs STRONGER (feet 0.6 d^2, torso 0.3 d^2, x weight)',
        'v41.2': 'v40 + distance costs felt from the FIRST CM (feet 1.5 d + 0.2 d^2, torso 1.5 d + 0.1 d^2, x weight)',
        'v41.3': 'v40 + BOTH (feet 3 d + 0.6 d^2, torso 3 d + 0.3 d^2, x weight)'}


def log(m):
    Q.log(m)


def st_load():
    return json.loads(STF.read_text()) if STF.exists() else {'phase': 'start', 'v41_done': [], 'v41_base': None}


def st_save(st):
    STF.write_text(json.dumps(st, indent=1, default=float))


def fnum(v, fallback):
    return fallback if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def score(S):
    """lower = better; components for the log."""
    rbs = [rb for rb in ('nominal', 'weakR') if rb in S]
    drift = sum(fnum(S[rb].get('drift_cm_per_m_med'), 50.0) for rb in rbs) / len(rbs)
    n = sum(S[rb]['n'] for rb in rbs)
    stops64 = 64.0 * sum(S[rb]['n'] - S[rb]['completed'] for rb in rbs) / max(n, 1)
    lean = sum(fnum(S[rb].get('above13_mean_s'), 10.0) for rb in rbs) / len(rbs)
    ang = sum(fnum(S[rb].get('foot_yaw_abs_mean'), fnum(S[rb].get('foot_yaw_abs_med'), 10.0))
              + fnum(S[rb].get('nose_abs_mean'), abs(fnum(S[rb].get('nose_med'), 10.0))) for rb in rbs) / len(rbs)
    return drift + 0.25 * stops64 + lean + 0.5 * ang, {'drift': round(drift, 2), 'stops64': round(stops64, 1), 'lean': round(lean, 2), 'angles': round(ang, 2)}


def checks(arm):
    res = json.loads(CV.OUT.read_text())['points']
    out = []
    for k, P in res.items():
        if arm in P and int(k) > 11600 and (RUNS / arm / 'checkpoints' / f'ln_{k}k.zip').exists():
            out.append((int(k), score(P[arm])[0]))
    return sorted(out)


def best_k(arm):
    c = checks(arm)
    return min(c, key=lambda t: t[1])[0] if c else None


def start(arm, deadline_s):
    if Q.runner_pid(arm) or Q.trainer_pid(arm):
        return
    out = open(HERE / f'arm_run_{arm}.out', 'a')
    p = subprocess.Popen([PY, str(HERE / 'arm_run.py'), arm, deadline_s], cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', F1_N_ENVS='10'), start_new_session=True)
    log(f'start {arm}: runner {p.pid} until {deadline_s} (steps {Q.steps(arm)})')


def check(arm, k):
    CV.evaluate([k])
    P = json.loads(CV.OUT.read_text())['points'][str(k)][arm]
    sc, comp = score(P)
    log(f"{arm} check {k / 1000:.1f}M: score {sc:.2f} {comp} | drift {P['nominal']['drift_cm_per_m_med']:.1f} / {P['weakR']['drift_cm_per_m_med']:.1f}, "
        f"completed {P['nominal']['completed']} / {P['weakR']['completed']}, stops {P['nominal'].get('stops_by')} / {P['weakR'].get('stops_by')}, "
        f"first 10 cm {sum((P['nominal'].get('launch_stops_by') or {}).values()) + sum((P['weakR'].get('launch_stops_by') or {}).values())}")
    return sc


def up400(k):
    return -(-int(k) // 400) * 400


def train(arm, deadline, every, plateau):
    ds = time.strftime('%Y-%m-%d %H:%M', time.localtime(deadline))
    start(arm, ds)
    hist = [s for _, s in checks(arm)]
    done = {k for k, _ in checks(arm)}
    grid = sorted(int(p.stem.split('_')[1][:-1]) for p in (RUNS / arm / 'checkpoints').glob('ln_*k.zip') if int(p.stem.split('_')[1][:-1]) % 400 == 0)
    nxt = (max(done) + every) if done else (grid[-1] + every if grid else up400((Q.steps(arm) or 0) // 1000 + every))   # forks: from the fork checkpoint
    while time.time() < deadline - 60:
        z = RUNS / arm / 'checkpoints' / f'ln_{nxt}k'
        if Path(str(z) + '.zip').exists() and Path(str(z) + '_vecnormalize.pkl').exists():
            time.sleep(20)
            hist.append(check(arm, nxt))
            nxt += every
            if plateau and len(hist) >= 5 and sum(hist[-3:]) / 3 > sum(hist[-6:-3]) / len(hist[-6:-3]) - 0.5:   # averages: one check is +-1 noisy
                log(f'{arm} PLATEAU: scores {[round(h, 2) for h in hist]}')
                break
        else:
            time.sleep(30)
    Q.stop(arm)
    ks = sorted(int(p.stem.split('_')[1][:-1]) for p in (RUNS / arm / 'checkpoints').glob('ln_*k.zip') if int(p.stem.split('_')[1][:-1]) % 400 == 0)
    if ks and ks[-1] not in {k for k, _ in checks(arm)}:                     # the last grid checkpoint is checked too
        check(arm, ks[-1])


def fork(src, dst, k):
    import fork_v35
    fork_v35.fork(src, dst, f'ln_{k}k')
    f = RUNS / dst / 'train_state.json'
    st = json.loads(f.read_text())
    D = st['dir']
    recent = [u['completed'] for u in D['updates'][-6:] if 'completed' in u]
    if recent:
        old = dict(D['ref'])
        D['ref'] = {'completed': sum(recent) / len(recent), 'speed': old['speed'], 'steps': k * 1000, 'reset': time.strftime('%Y-%m-%d %H:%M:%S'), 'previous': old}
    f.write_text(json.dumps(st, indent=1, default=float))
    log(f"fork {src} {k}k -> {dst}; tuner ref completed {D['ref']['completed']:.3f}, wd {D['wd']:.2f}")


def final():
    cands = [(a, best_k(a)) for a in POOL if (RUNS / a).exists() and best_k(a)]
    log(f'final ranking candidates: {cands}')
    models = [(f'{a}@{k}', str(RUNS / a / 'checkpoints' / f'ln_{k}k.zip')) for a, k in cands]
    rows = F.run(models, ['nominal', 'weakR'], 0.025, 0.01, n=64, workers=10)
    res = []
    for (a, k), (lab, _) in zip(cands, models):
        S = F.summarize([r for r in rows if r['label'] == lab])
        sc, comp = score(S)
        res.append({'arm': a, 'k': k, 'score': sc, 'comp': comp, 'S': S})
    res.sort(key=lambda r: r['score'])
    (HERE / 'final_ranking_1211.json').write_text(json.dumps(res, indent=1, default=float))
    for i, r in enumerate(res):
        log(f"rank {i + 1}: {r['arm']} {r['k'] / 1000:.1f}M score {r['score']:.2f} {r['comp']}")
    return res


def videos(res):
    top = res[:3]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([PY, str(VID / 'path_overlay.py'), 'night_top3_all_walks'] + [f"{r['arm']} {r['k'] / 1000:.1f}M={RUNS / r['arm'] / 'checkpoints' / ('ln_%dk.zip' % r['k'])}" for r in top],
                   cwd=str(ROOT), env=env)
    subprocess.run([PY, str(HERE / 'top_videos_1211.py'), 'night_top3'] + [f"{r['arm']}:{r['k']}" for r in top], cwd=str(ROOT), env=env)
    return [VID / 'out' / n for n in ('night_top3_all_walks.mp4', 'night_top3_nominal_parquet.mp4', 'night_top3_weakR_parquet.mp4')]


def report(res, vids, st):
    L = ['# Night 12-11: final ranking (SIMULATION ONLY)', '', f'Written {time.strftime("%Y-%m-%d %H:%M")}. Each model: its best-scoring checkpoint from the night\'s checks, '
         're-tested on 64 starts per robot (normal robot + weak-right robot = right hip roll x0.45, like the real robot), 30 s walks, Pi command 0.025 m/s, '
         'Pi protections on.', '', 'Score (lower = better) = mean drift cm per m + 0.25 x stops per 64 walks + mean s per walk above 13 deg + '
         '0.5 x mean |foot + torso direction| deg.', '',
         '| rank | model | steps | score | drift cm per m (normal / weak-right) | completed of 64 (normal / weak-right) | stops (normal / weak-right) | '
         '>13 deg s per walk | foot / torso direction deg | sideways 30 s cm |', '|---|---|---|---|---|---|---|---|---|---|']
    for i, r in enumerate(res):
        S = r['S']
        n, w = S['nominal'], S['weakR']
        L.append(f"| {i + 1} | {r['arm']} | {r['k'] / 1000:.1f}M | {r['score']:.1f} | {n['drift_cm_per_m_med']:.1f} / {w['drift_cm_per_m_med']:.1f} | "
                 f"{n['completed']} / {w['completed']} | {n.get('stops_by')} / {w.get('stops_by')} | {n['above13_mean_s']:.2f} / {w['above13_mean_s']:.2f} | "
                 f"{(n['foot_yaw_abs_mean'] + w['foot_yaw_abs_mean']) / 2:.1f} / {(n['nose_abs_mean'] + w['nose_abs_mean']) / 2:.1f} | "
                 f"{n['lat_end_abs_med_cm']:.1f} / {w['lat_end_abs_med_cm']:.1f} |")
    L += ['', '## What each model is', ''] + [f"- **{a}**: {ROLE[a]}" for a in POOL if any(r['arm'] == a for r in res)]
    L += ['', '## The night', '', f"- v40 trained alone from 02:15; {st.get('v40_end', '')}", f"- v41 variants trained: {st.get('v41_done')}, each from v40 {st.get('v41_base')}",
          '- every check: experiments/f1_speed_20261210/COMPARE_V35.md, log overnight_1211.log']
    ag = st.get('agent') or {}
    if ag.get('sim'):
        L += ['', f"## v40 as the agent's walker: {ag['bundle']} (sha256 {str(ag['bundle_sha256'])[:12]})", '',
              'Simulated agent sequence, whole sequence ok (walk 10 s -> Stop_and_Stand -> hold -> Walk_Forward -> Stop_and_Stand -> hold):']
        for lab, R in ag['sim'].items():
            L.append(f"- {lab}: " + ', '.join(f"{rb} {v['sequence_ok']}/{v['n']}" for rb, v in R.items()))
        L += [f"- Pi session parity test (tests/session_vs_sim.py) exit {ag.get('session_vs_sim_exit')} (0 = pass); details AGENT_V40.md"]
    L += ['', '## Videos (top 3)', ''] + [f'- {v.name}' for v in vids if v.exists()]
    (HERE / 'REPORT_NIGHT_1211.md').write_text('\n'.join(L) + '\n')


def pack(res, vids):
    dst = Path.home() / 'Desktop' / 'BlueBot_best5_20261211'
    if dst.exists():
        dst = Path(str(dst) + time.strftime('_%H%M'))
    dst.mkdir(parents=True)
    lines = ['# BlueBot - the 5 best walking models of 12-10 / 12-11 (SIMULATION ONLY)', '',
             'Training checkpoints (Stable-Baselines3 PPO .zip + VecNormalize .pkl, 1.839 kg V13 line family). Rank 1 = best. They are NOT Pi export packages '
             '(the Pi needs an export; the user deploys). Score and test: see REPORT_NIGHT_1211.md.', '',
             '| rank | file | model | steps | score | drift cm/m normal / weak-right | completed of 64 normal / weak-right | >13 deg s/walk normal / weak-right |', '|---|---|---|---|---|---|---|---|']
    for i, r in enumerate(res[:5]):
        stem = f"{i + 1}_{r['arm']}_{r['k']}k"
        src = RUNS / r['arm'] / 'checkpoints' / f"ln_{r['k']}k"
        shutil.copy2(str(src) + '.zip', dst / f'{stem}.zip')
        shutil.copy2(str(src) + '_vecnormalize.pkl', dst / f'{stem}_vecnormalize.pkl')
        n, w = r['S']['nominal'], r['S']['weakR']
        lines.append(f"| {i + 1} | {stem}.zip | {r['arm']}: {ROLE[r['arm']]} | {r['k'] / 1000:.1f}M | {r['score']:.1f} | {n['drift_cm_per_m_med']:.1f} / "
                     f"{w['drift_cm_per_m_med']:.1f} | {n['completed']} / {w['completed']} | {n['above13_mean_s']:.2f} / {w['above13_mean_s']:.2f} |")
    (dst / 'README.md').write_text('\n'.join(lines) + '\n')
    ag = st_load().get('agent') or {}
    if ag.get('pi_install') and Path(ag['pi_install']).exists():           # v40 as the agent's walker: add-only Pi install folder
        shutil.copytree(ag['pi_install'], dst / Path(ag['pi_install']).name)
        lines += ['', f"## v40 for the agent: {ag['bundle']}", '', f"Folder {Path(ag['pi_install']).name}/: copy it to the Pi, `bash install_on_pi.sh` "
                  f"(add-only), then set walker_bundle to {ag['bundle']} in the agent's agent.local.json (see its README.md / AGENT_V40.md)."]
        (dst / 'README.md').write_text('\n'.join(lines) + '\n')
    for f in [HERE / 'REPORT_NIGHT_1211.md', HERE / 'COMPARE_V35.md', HERE / 'final_ranking_1211.json', HERE / 'AGENT_V40.md'] + [v for v in vids if v.exists()]:
        if f.exists():
            shutil.copy2(f, dst / f.name)
    z = shutil.make_archive(str(dst), 'zip', root_dir=str(dst.parent), base_dir=dst.name)
    log(f'packed {z} ({Path(z).stat().st_size / 1e6:.1f} MB)')
    return z


def main():
    st = st_load()
    log(f'overnight start, phase {st["phase"]}, end {END_S}')
    if st['phase'] == 'start':
        for a in ('v36', 'v38', 'v40'):
            Q.stop(a)
        st['phase'] = 'v40'
        st_save(st)
    if st['phase'] == 'v40':
        train('v40', END, 4000, plateau=True)
        st['v40_end'] = f"stopped {time.strftime('%H:%M')} at {Q.steps('v40')} steps; checks {[(k, round(s, 2)) for k, s in checks('v40')]}"
        st['phase'] = 'agent'
        st_save(st)
    if st['phase'] == 'agent':
        K = best_k('v40')
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        log(f'agent check: v40 {K}k as the agent walker (simulated agent sequence + session bundle + Pi install folder)')
        r = subprocess.run([PY, str(HERE / 'agent_check_v40.py'), str(K)], cwd=str(ROOT), env=env)
        a = json.loads((HERE / 'agent_check_v40.json').read_text()) if (HERE / 'agent_check_v40.json').exists() else {}
        if a.get('K') == K:
            out = HERE / f"session_vs_sim_{a['bundle']}.out"
            pv = subprocess.run([PY, str(ROOT / 'experiments/walk_v13/physical/pi_controller_ism330/tests/session_vs_sim.py'), '--walker', a['bundle']],
                                cwd=str(ROOT), env=env, capture_output=True, text=True)
            out.write_text(pv.stdout + pv.stderr)
            a['session_vs_sim_exit'] = pv.returncode
            st['agent'] = {k: a.get(k) for k in ('K', 'bundle', 'bundle_sha256', 'sim', 'pi_install', 'session_vs_sim_exit')}
            log(f"agent check done: {a['bundle']} sha {str(a['bundle_sha256'])[:12]}, session parity exit {pv.returncode}, "
                f"sequences ok {[(lab, {rb: (s['sequence_ok'], s['n']) for rb, s in R.items()}) for lab, R in a['sim'].items()]}")
        else:
            log(f'agent check FAILED (exit {r.returncode}); continuing with v41')
            st['agent'] = {'failed': r.returncode}
        st['phase'] = 'v41'
        st_save(st)
    if st['phase'] == 'v41':
        todo = [a for a in V41 if a not in st['v41_done']]
        if todo and END - time.time() > 45 * 60:
            base = st['v41_base'] or best_k('v40')
            st['v41_base'] = base
            st_save(st)
            for i, a in enumerate(todo):
                share = (END - time.time()) / (len(todo) - i)
                if share < 25 * 60:
                    log(f'{a}: skipped, only {share / 60:.0f} min left')
                    break
                if not (RUNS / a).exists():
                    fork('v40', a, base)
                train(a, time.time() + share, 2000, plateau=False)
                st['v41_done'].append(a)
                st_save(st)
        st['phase'] = 'final'
        st_save(st)
    if st['phase'] == 'final':
        while time.time() < END - 60 and any(Q.runner_pid(a) or Q.trainer_pid(a) for a in POOL):
            time.sleep(30)
        res = final()
        vids = videos(res)
        report(res, vids, st)
        z = pack(res, vids)
        st['phase'] = 'done'
        st['zip'] = z
        st['ranking'] = [(r['arm'], r['k'], round(r['score'], 2)) for r in res]
        st_save(st)
        log('overnight done')


if __name__ == '__main__':
    main()
