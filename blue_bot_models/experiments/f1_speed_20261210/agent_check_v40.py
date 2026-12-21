#!/usr/bin/env python3
"""12-11 user: "before starting v41.1,2,3 make sure the agent walker can use v40 and the stop and stand command also works with it ... so i
can test it on the agent tomorrow" (agent repo bluebot-peripherals: the agent drives the operator-launched V19 SESSION walker
`ppo_suspended_test.py --walker <bundle> ... --floor-seconds 150` through its FIFO with Walk_Forward / Stop_and_Stand, standing hold first).
SIMULATION + EXPORT ONLY (nothing touches the Pi):
  1. agent sequence in the V19 session simulator (overnight_20261208/evalc.run19 = walk 10 s -> Stop_and_Stand -> hold 3 s -> Walk_Forward
     from the standing hold 5 s -> Stop_and_Stand -> hold 2 s), 1.839 kg, parquet, DEV x32 starts per robot (normal + weak-right hip roll
     x0.45), for the v40 walk policy and for the walker the agent uses today (v19_sess_w6000k's walk policy); same stop / stand policy.
  2. session bundle v19_sess_v40_<K>k (physical_campaign/export_session_walker.py: v40 walk residual + the deployed V17 hybrid stop +
     the V3 turn, LATE profile, exactly the v19_sess_w6000k recipe with only the walk policy replaced) incl. its open-loop parity check,
     into the Mac mirror artifacts/walkers/, plus a Pi install folder (add-only) with instructions.
    agent_check_v40.py K [ARM [TAG]]   (default ARM v40)  -> AGENT_<TAG>.md, agent_check_<tag>.json, pi_install_v19_sess_<tag>_<K>k/
    12-11 08:15: also used for the night's #1 model: agent_check_v40.py 40800 v41.2 v41p2"""
import hashlib
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
EXP = PKG / 'experiments'
RUNS = EXP / 'v13_line_20261209' / 'runs'
W6000 = EXP / 'night_v19' / 'runs' / 'w19_20261206' / 'C_L125' / 'checkpoints' / 'checkpoint_6000k.zip'
MIRROR = EXP / 'walk_v13' / 'physical' / 'pi_controller_ism330'
SNAP = EXP / 'heading_trim_20261210' / 'pi_snapshot_20261210_0040'          # read-only copy of the Pi walker dir, 12-10 00:40
N = 32
KP = {'nominal': {}, 'weakR': {4: 0.45}}


def seq_task(task):
    sys.path.insert(0, str(EXP / 'overnight_20261208'))
    import evalc as E
    env = E._env19()
    base = env.env
    if not getattr(env, '_kp_wrapped', False):
        orig = env.reset

        def reset(*a, **k):
            o, i = orig(*a, **k)
            for j, f in env._kp.items():
                base.servo.kp[j] = base.servo.kp[j] * f
            return o, i
        env.reset = reset
        env._kp_wrapped = True
    env._kp = KP[task['robot']]
    t = {k: v for k, v in task.items() if k != 'robot'}
    r = E.run19(t)
    b, rs = r.get('brake') or {}, r.get('restart') or {}
    out = {'label': task['label'], 'robot': task['robot'], 'seed': task['seed'], 'walk_ok': bool(r['completed']), 'walk_stop': r.get('stop'),
           'stop_standing': bool(b.get('standing')), 'hold1_ok': bool(b.get('hold_ok')), 'restart_ok': bool(rs.get('ok')),
           'stop2_standing': bool(rs.get('standing')), 'hold2_ok': bool(rs.get('hold_ok')), 'settle_s': b.get('settle_s'), 'stop_dist_m': b.get('stop_dist_m')}
    out['sequence_ok'] = all(out[k] for k in ('walk_ok', 'stop_standing', 'hold1_ok', 'restart_ok', 'stop2_standing', 'hold2_ok'))
    return out


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sim(models):
    sys.path.insert(0, str(EXP / 'v13_line_20261209'))
    import line as L
    T = [{'label': lab, 'zip': str(z), 'family': 'v19', 'seed': L.SEEDS['DEV'] + i, 'surface': 'parquet', 'placement': 'v7_cad', 'cond': 'nominal',
          'set': 'X', 'mass': '1.839', 'robot': rb} for lab, z in models for rb in KP for i in range(N)]
    with mp.get_context('spawn').Pool(10, maxtasksperchild=20) as p:
        rows = list(p.imap_unordered(seq_task, T, chunksize=1))
    S = {}
    for lab, _ in models:
        for rb in KP:
            R = [r for r in rows if r['label'] == lab and r['robot'] == rb]
            S.setdefault(lab, {})[rb] = {k: sum(r[k] for r in R) for k in ('walk_ok', 'stop_standing', 'hold1_ok', 'restart_ok', 'stop2_standing', 'hold2_ok', 'sequence_ok')}
            S[lab][rb]['n'] = len(R)
            st = [r['settle_s'] for r in R if r['settle_s'] is not None]
            S[lab][rb]['settle_s_med'] = sorted(st)[len(st) // 2] if st else None
    return S, rows


def export(K, arm='v40', tag='v40'):
    sys.path.insert(0, str(EXP / 'physical_campaign'))
    import export_session_walker as X
    name = f'v19_sess_{tag}_{K}k'
    z = RUNS / arm / 'checkpoints' / f'ln_{K}k.zip'
    X.BUNDLES[name] = (z, X.V3_ZIP, X.LATE, f'12-11 {arm} {K / 1000:.1f}M walk residual (V13 line family: straight stepping, foot / torso direction, '
                                             f'stop charge, launch limits, twist limit) with the v19_sess_w6000k recipe: V17 hybrid stop + V3 turn, LATE')
    dst = X.WALKERS / name
    if dst.exists():
        return name, dst, json.loads((X.V13P / 'work' / f'{name}.verify.json').read_text())
    ver = X.build(name)
    return name, dst, ver


def pi_package(name, dst, ver, S, arm='v40'):
    out = HERE / f'pi_install_{name}'
    if out.exists():
        shutil.rmtree(out)
    (out / name).mkdir(parents=True)
    for f in sorted(dst.iterdir()):
        shutil.copy2(f, out / name / f.name)
    files = {f.name: sha(f) for f in sorted((out / name).iterdir())}
    (out / 'SHA256.json').write_text(json.dumps(files, indent=1) + '\n')
    snap_same = {f: (sha(MIRROR / 'bluebot_deploy' / f) == sha(SNAP / 'bluebot_deploy' / f)) for f in ('session.py', 'stop.py', 'turn.py', 'composite.py')
                 if (MIRROR / 'bluebot_deploy' / f).exists() and (SNAP / 'bluebot_deploy' / f).exists()}
    (out / 'install_on_pi.sh').write_text(f'''#!/bin/bash
# ADD-ONLY install of the walker bundle {name} (12-11). Run ON THE PI from this folder: bash install_on_pi.sh
# Copies the bundle into ~/bluebot_walk_v13_ism330/artifacts/walkers/{name}/ (refuses if it exists), checks every file's sha256.
# Changes nothing else: no other bundle, no code, no agent setting, no homing, power or motion.
set -euo pipefail
D=~/bluebot_walk_v13_ism330/artifacts/walkers/{name}
if [ -e "$D" ]; then echo "$D exists - nothing changed"; exit 1; fi
cp -r "{name}" "$D"
python3 - "$D" <<'EOF'
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1]); want = json.loads(Path('SHA256.json').read_text())
bad = [f for f, h in want.items() if hashlib.sha256((d / f).read_bytes()).hexdigest() != h]
print('sha256 check:', 'OK' if not bad else f'MISMATCH {{bad}}')
sys.exit(1 if bad else 0)
EOF
echo "installed {name}. Agent: set \\"walker_bundle\\": \\"{name}\\" in agent.local.json (optional \\"walker_bundle_sha256\\": \\"{ver['bundle_sha256']}\\"), then ./launce_blue_bot_agent_server --restart"
''')
    (out / 'README.md').write_text(f'''# {name}: {arm} as the agent's walker (SIMULATION-CHECKED, not yet walked on the robot)

Same recipe as the agent's current walker v19_sess_w6000k (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart from
the hold, V3 turn LATE 14 s), with ONLY the walk policy replaced by {arm} {int(name.split('_')[-1][:-1]) / 1000:.1f}M. Bundle sha256 {ver['bundle_sha256']}.

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Pi: in the agent's `agent.local.json` set `"walker_bundle": "{name}"` (optionally `"walker_bundle_sha256": "{ver['bundle_sha256']}"`),
   then `~/bluebot-peripherals/launce_blue_bot_agent_server --restart`. The launcher prints the walker command for the configured bundle
   (`ppo_suspended_test.py --walker {name} ... --script 3:Stop_and_Stand`). To go back: set walker_bundle to v19_sess_w6000k again.
3. A first powered session with a short rehearsal is recommended (Enter 1 / Enter 2 stay with you).

Simulated agent sequence (walk 10 s -> Stop_and_Stand -> hold 3 s -> Walk_Forward 5 s -> Stop_and_Stand -> hold 2 s), 1.839 kg, parquet,
{N} starts per robot, same stop / stand policy:

| walker | robot | walk 10 s ok | stopped and standing | hold ok | restart ok | 2nd stop standing | 2nd hold ok | whole sequence ok |
|---|---|---|---|---|---|---|---|---|
''' + '\n'.join(f"| {lab} | {rb} | {s['walk_ok']}/{s['n']} | {s['stop_standing']} | {s['hold1_ok']} | {s['restart_ok']} | {s['stop2_standing']} | {s['hold2_ok']} | "
                f"**{s['sequence_ok']}/{s['n']}** |" for lab, R in S.items() for rb, s in R.items()) + f'''

Export check: the exported walk / stop / turn networks reproduce the checkpoints on a simulated presentation sequence (max action
difference {max(ver['open_loop_max_action_diff'].values()):.1e}); Pi session code used for the export = Mac mirror, same files as the 12-10
Pi snapshot: {snap_same}.
''')
    return out, snap_same


def main():
    K = int(sys.argv[1])
    arm = sys.argv[2] if len(sys.argv) > 2 else 'v40'
    tag = sys.argv[3] if len(sys.argv) > 3 else arm.replace('.', 'p')
    t0 = time.time()
    zk = RUNS / arm / 'checkpoints' / f'ln_{K}k.zip'
    S, rows = sim([(f'{arm} {K / 1000:.1f}M', zk), ('v19_sess_w6000k (agent today)', W6000)])
    name, dst, ver = export(K, arm, tag)
    out, snap_same = pi_package(name, dst, ver, S, arm)
    res = {'K': K, 'bundle': name, 'bundle_sha256': ver['bundle_sha256'], 'open_loop': ver['open_loop_max_action_diff'], 'sim': S,
           'export_sim_sequence': ver.get('sim_sequence'), 'pi_code_same_as_snapshot': snap_same, 'pi_install': str(out), 'minutes': round((time.time() - t0) / 60, 1)}
    (HERE / f'agent_check_{tag}.json').write_text(json.dumps(res, indent=1, default=float))
    shutil.copy2(out / 'README.md', HERE / f'AGENT_{tag.upper()}.md')
    print(json.dumps({k: res[k] for k in ('bundle', 'bundle_sha256', 'open_loop', 'sim', 'pi_code_same_as_snapshot', 'minutes')}, default=float), flush=True)


if __name__ == '__main__':
    main()
