#!/usr/bin/env python3
"""V19 physical campaign: deploy + verify + motion-disabled rehearsals on the Pi, RESUMABLE (Mac side; run it again after any interruption).

    cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/physical_campaign/deploy_v19.py

Steps (each recorded in experiments/physical_campaign/v19_deploy_state.json; a finished step is skipped on the next run):
  1 wait for the Pi (up to --wait-min minutes) and an IDLE window: no launcher / motor test running and no log written for 120 s
    (checked by a script on the Pi before EVERY remote action; a busy Pi is waited for, never interrupted)
  2 stage the batch in ~/stage_v19; compare the hashes of EVERY mirrored launcher file: files outside the install list that differ between the
    Mac and the Pi stop the deployment (nothing is overwritten that this batch did not change)
  3 back up the files about to be replaced to ~/bluebot_walk_v13_ism330/backup_<time>_pre_v19 and install atomically (walker bundles that
    already exist must be byte-identical; never overwritten)
  4 verify every installed file by sha256 against the Mac; confirm every walker of the command sheet and the flags --script / --live-stop
  5 run the Pi test suites (fake bus, nothing moves)
  6 motion-disabled rehearsals: per walker the transition rehearsals first (command pipeline on the real IMU / bus), the 5 s timing-gate
    rehearsal LAST (the floor gate reads the latest rehearsal); logs copied to experiments/physical_campaign/v19_rehearsal_logs/
  7 regenerate COMMAND_SHEET_V19.md with the results and copy it to the Pi
Nothing moves: every launcher run here is a rehearsal (no --enable-motion). The operator launches every powered trial.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
PC = PKG / 'experiments' / 'physical_campaign'
LOCAL = PKG / 'experiments' / 'walk_v13' / 'physical' / 'pi_controller_ism330'
STATE = PC / 'v19_deploy_state.json'
LOGS = PC / 'v19_rehearsal_logs'
KEY = str(Path.home() / '.ssh' / 'id_ed25519_bluebot')
HOST = 'leo@192.168.1.21'
REMOTE = 'bluebot_walk_v13_ism330'
STAGE = 'stage_v19'
INSTALL = ['ppo_suspended_test.py', 'bluebot_command.py', 'bluebot_deploy/turn.py', 'bluebot_deploy/stop.py', 'bluebot_deploy/heading_watchdog.py',
           'bluebot_deploy/commands.py', 'bluebot_deploy/session.py', 'tests/test_session.py', 'tests/test_live_stop.py', 'tests/test_heading_watchdog.py',
           'tests/test_stop_adapter.py', 'tests/turn_vs_sim.py', 'tests/session_vs_sim.py', 'tests/test_floor_gate.py']
SESSION_WALKERS = ['v19_sess_v3late', 'v19_sess_t17p50', 'v19_sess_v4m1049k', 'v19_sess_v4m4693k', 'v19_sess_v4m7341k', 'v19_sess_p1508k', 'v19_sess_p6338k',
                   'v19_sess_w4000k', 'v19_sess_w6000k', 'v19_sess_wp1000k']
NEW_WALKERS = SESSION_WALKERS + ['v17_turn_k3_2500k', 'v17_turn_k3_2500k_p50']
REQUIRED_WALKERS = ['v13_cl_clr_3500k', 'v17_stop_hres_3500k'] + NEW_WALKERS
GATE_TRIES, GATE_REST_S = 3, 20
PI_TESTS = ['test_session', 'test_live_stop', 'test_stop_adapter', 'test_heading_watchdog', 'test_floor_gate', 'test_ref_override', 'test_cmdline_auth',
            'test_pickup_flow']


def rehearsals():
    """(id, walker, args, kind, agent) in run order; the gate rehearsal of each walker comes LAST for that walker."""
    R = [('clr_gate', 'v13_cl_clr_3500k', '--seconds 5 --command 0.025', 'gate', None)]
    w = 'v19_sess_v3late'
    R += [(f'{w}_restart', w, '--seconds 20 --command 0.025 --script 4:Stop_and_Stand,8:Walk_Forward,13:Stop_and_Stand', 'transition', None),
          (f'{w}_left', w, '--seconds 26 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Left', 'transition', None),
          (f'{w}_right', w, '--seconds 26 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Right', 'transition', None),
          (f'{w}_agent', w, '--seconds 16 --command 0.025', 'transition', [(5.5, 'Stop_and_Stand'), (11.0, 'Walk_Forward')]),
          (f'{w}_gate', w, '--seconds 5 --command 0.025 --script 3:Stop_and_Stand', 'gate', None)]
    for c in SESSION_WALKERS[1:]:
        R += [(f'{c}_left', c, '--seconds 20 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Left', 'transition', None),
              (f'{c}_gate', c, '--seconds 5 --command 0.025 --script 3:Stop_and_Stand', 'gate', None)]
    return R


GUARD = r'''#!/bin/bash
# V19 idle guard: exit 0 only when no launcher / motor test runs and no foreign log was written in the last 120 s
cd ~/bluebot_walk_v13_ism330 || exit 9
if pgrep -f "ppo_suspended_test" >/dev/null || pgrep -f "motor_test" >/dev/null; then echo "BUSY: a launcher or motor test is running"; exit 3; fi
touch ~/v19_own_logs.txt
last=$(ls -t logs/*.json 2>/dev/null | grep -v -x -F -f ~/v19_own_logs.txt | head -1)
if [ -n "$last" ]; then age=$(( $(date +%s) - $(stat -c %Y "$last") )); if [ "$age" -lt 120 ]; then echo "RECENT ACTIVITY: $last ${age}s ago"; exit 4; fi; fi
echo IDLE
'''
INSTALL_SH = r'''#!/bin/bash
# V19 install (run only after guard.sh said IDLE): backup, atomic copies, existing walker bundles must be identical
set -e
cd ~/bluebot_walk_v13_ism330
bash ~/v19_guard.sh >/dev/null
B=backup_$(date +%Y%m%d_%H%M%S)_pre_v19; mkdir -p $B/bluebot_deploy $B/tests
while read f; do [ -e "$f" ] && cp -p "$f" "$B/$f" || echo "$f" >> $B/NEW_FILES.txt; done < ~/stage_v19/install_list.txt
ls artifacts/walkers > $B/walkers_before.txt
while read f; do mkdir -p "$(dirname "$f")"; cp ~/stage_v19/files/"$f" "$f.v19tmp" && mv "$f.v19tmp" "$f"; done < ~/stage_v19/install_list.txt
for w in $(cat ~/stage_v19/walker_list.txt); do
  if [ -e artifacts/walkers/$w ]; then
    if ! diff -rq ~/stage_v19/walkers/$w artifacts/walkers/$w >/dev/null; then echo "WALKER $w EXISTS AND DIFFERS - not overwritten"; exit 5; fi
  else cp -r ~/stage_v19/walkers/$w artifacts/walkers/.${w}_tmp && mv artifacts/walkers/.${w}_tmp artifacts/walkers/$w; fi
done
echo "INSTALLED backup $B"
'''
REHEARSE_SH = r'''#!/bin/bash
# V19 rehearsal (nothing moves): guard, then the launcher without --enable-motion; optional agent commands "T:Command;T:Command"
cd ~/bluebot_walk_v13_ism330
bash ~/v19_guard.sh || exit $?
export PYTHONDONTWRITEBYTECODE=1
W="$1"; shift; AGENT="$1"; shift
if [ -z "$AGENT" ]; then exec python3 ppo_suspended_test.py --walker "$W" "$@" < /dev/null; fi
python3 ppo_suspended_test.py --walker "$W" "$@" < /dev/null > ~/stage_v19/agent_run.out 2>&1 &
PID=$!
for i in $(seq 1 600); do grep -q "LIVE COMMANDS armed" ~/stage_v19/agent_run.out && break; sleep 0.1; done
python3 - "$AGENT" <<'PY'
import subprocess, sys, time
t0 = time.time()
for c in sys.argv[1].split(';'):
    t, cmd = c.split(':', 1)
    while time.time() - t0 < float(t):
        time.sleep(0.05)
    subprocess.run(['python3', 'bluebot_command.py', cmd])
PY
wait $PID; rc=$?
cat ~/stage_v19/agent_run.out; exit $rc
'''


def sh(cmd, timeout=600, check=False):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f'{cmd}: {r.stdout[-500:]} {r.stderr[-500:]}')
    return r


def ssh(cmd, timeout=600):
    return sh(['ssh', '-i', KEY, '-o', 'ConnectTimeout=8', '-o', 'BatchMode=yes', HOST, cmd], timeout=timeout)


def scp(src, dst, recursive=False):
    return sh(['scp', '-q'] + (['-r'] if recursive else []) + ['-i', KEY, str(src), f'{HOST}:{dst}'], timeout=900, check=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {'steps': {}, 'rehearsals': {}, 'history': []}


def save(st):
    STATE.write_text(json.dumps(st, indent=1) + '\n')


def say(st, m):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}"
    print(line, flush=True)
    st['history'].append(line)
    save(st)


def wait_idle(st, wait_min):
    t0 = time.time()
    while True:
        if sh('ping -c 1 -t 3 192.168.1.21').returncode == 0:
            try:
                put_guard()
                r = ssh('bash ~/v19_guard.sh', timeout=30)
                out = (r.stdout or '').strip()
            except Exception as ex:                        # noqa: BLE001
                out = f'ssh error {ex}'
            if out.endswith('IDLE'):
                return out
            say(st, f'Pi busy: {out[:120]} - waiting')
        if time.time() - t0 > wait_min * 60:
            say(st, f'Pi not reachable / not idle for {wait_min} min - stopping here; run the same command again later (resumes)')
            sys.exit(2)
        time.sleep(30)


def put_guard():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        g = Path(td) / 'v19_guard.sh'
        g.write_text(GUARD)
        scp(g, 'v19_guard.sh')


def own_log(name):
    ssh(f'echo "logs/{name}" >> ~/v19_own_logs.txt', timeout=30)


def mirror_files():
    out = []
    for p in sorted(LOCAL.rglob('*.py')):
        rel = p.relative_to(LOCAL).as_posix()
        if rel.startswith(('artifacts/', 'logs/', 'work/')) or '/__pycache__/' in rel or rel.startswith('backup_'):
            continue
        out.append(rel)
    return out


def step_stage(st):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        (t / 'guard.sh').write_text(GUARD)
        (t / 'install.sh').write_text(INSTALL_SH)
        (t / 'rehearse.sh').write_text(REHEARSE_SH)
        (t / 'install_list.txt').write_text('\n'.join(INSTALL) + '\n')
        (t / 'walker_list.txt').write_text('\n'.join(NEW_WALKERS) + '\n')
        r = ssh(f'rm -rf ~/{STAGE} && mkdir -p ~/{STAGE}/files/bluebot_deploy ~/{STAGE}/files/tests ~/{STAGE}/walkers', timeout=60)
        if r.returncode:
            raise RuntimeError(r.stderr)
        for f in ('guard.sh', 'install.sh', 'rehearse.sh', 'install_list.txt', 'walker_list.txt'):
            scp(t / f, f'{STAGE}/{f}')
    for f in INSTALL:
        scp(LOCAL / f, f'{STAGE}/files/{f}')
    for w in NEW_WALKERS:
        scp(LOCAL / 'artifacts' / 'walkers' / w, f'{STAGE}/walkers/', recursive=True)
    say(st, f'staged {len(INSTALL)} files + {len(NEW_WALKERS)} walker bundles in ~/{STAGE}')


def remote_hashes(paths, base):
    r = ssh(f'cd {base} && for f in {" ".join(paths)}; do if [ -e "$f" ]; then sha256sum "$f"; else echo "MISSING  $f"; fi; done', timeout=120)
    out = {}
    for ln in r.stdout.splitlines():
        h, f = ln.split(None, 1)
        out[f.strip()] = h
    return out


def step_preflight(st):
    files = mirror_files()
    rh = remote_hashes(files, f'~/{REMOTE}')
    differ = [f for f in files if f not in INSTALL and rh.get(f) not in (None, 'MISSING') and rh[f] != sha(LOCAL / f)]
    missing_dep = [f for f in ('bluebot_deploy/composite.py', 'bluebot_deploy/controller.py', 'bluebot_deploy/reference.py', 'bluebot_deploy/ref_override.py')
                   if rh.get(f) in (None, 'MISSING')]
    st['steps']['preflight_compare'] = {'compared': len(files), 'differ_outside_install': differ, 'missing_deps': missing_dep,
                                        'install_files_changed': [f for f in INSTALL if rh.get(f) != sha(LOCAL / f)]}
    if differ or missing_dep:
        say(st, f'STOP: files outside this batch differ between the Mac and the Pi: {differ} / missing {missing_dep} - nothing installed. '
                'Reconcile them first (they may hold Pi-only edits).')
        sys.exit(3)
    say(st, f"preflight: {len(files)} mirrored files compared; only the {len(st['steps']['preflight_compare']['install_files_changed'])} batch files differ")


def step_install(st):
    wait_idle(st, 240)
    r = ssh(f'bash ~/{STAGE}/install.sh', timeout=300)
    if 'INSTALLED' not in r.stdout:
        say(st, f'INSTALL REFUSED: {r.stdout[-400:]} {r.stderr[-400:]}')
        sys.exit(4)
    st['steps']['install'] = {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'backup': r.stdout.strip().split('backup ')[-1]}
    say(st, f"installed; backup ~/{REMOTE}/{st['steps']['install']['backup']}")


def step_verify(st):
    files = list(INSTALL)
    for w in NEW_WALKERS:
        files += [f'artifacts/walkers/{w}/{p.name}' for p in sorted((LOCAL / 'artifacts' / 'walkers' / w).iterdir()) if p.is_file()]
    rh = remote_hashes(files, f'~/{REMOTE}')
    bad = [f for f in files if rh.get(f) != sha(LOCAL / f)]
    r = ssh(f'cd ~/{REMOTE} && python3 ppo_suspended_test.py --help', timeout=120)
    hl = r.stdout
    missing_w = [w for w in REQUIRED_WALKERS if w not in hl]
    flags = {f: (f in hl) for f in ('--script', '--live-stop', '--hold-for-lowering', '--floor-seconds')}
    st['steps']['verify'] = {'files_checked': len(files), 'mismatch': bad, 'walkers_missing_in_help': missing_w, 'flags': flags,
                             'bundle_sha256': {w: _bundle(w) for w in SESSION_WALKERS}}
    if bad or missing_w or not all(flags.values()):
        say(st, f'VERIFY FAILED: hash mismatch {bad[:5]} walkers missing {missing_w} flags {flags}')
        sys.exit(5)
    say(st, f'verified: {len(files)} files byte-identical; {len(REQUIRED_WALKERS)} walkers and the flags present on the Pi')


def _bundle(w):
    sys.path.insert(0, str(LOCAL))
    from bluebot_deploy.stop import load_actor
    return load_actor(LOCAL / 'artifacts' / 'walkers' / w).bundle_sha256


def step_tests(st):
    res = st['steps'].setdefault('pi_tests', {})
    for t in PI_TESTS:
        if res.get(t, {}).get('pass'):
            continue
        wait_idle(st, 240)
        r = ssh(f'cd ~/{REMOTE} && PYTHONDONTWRITEBYTECODE=1 python3 tests/{t}.py 2>&1 | tail -3', timeout=1200)
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]
        ok = 'PASS' in last.upper() and 'FAIL' not in last.upper().replace('FAILURES', 'FAIL')
        res[t] = {'pass': ok, 'last_line': last[:200], 'at': time.strftime('%H:%M:%S')}
        say(st, f"Pi test {t}: {'PASS' if ok else 'FAIL'} - {last[:120]}")
    if not all(v['pass'] for v in res.values()):
        say(st, 'Pi tests not all passing - rehearsals not started (see v19_deploy_state.json)')
        sys.exit(6)


def parse_out(txt):
    log = next((ln.split('log: ', 1)[1].strip() for ln in txt.splitlines() if ln.startswith('log: ')), None)
    gate = next((ln for ln in txt.splitlines() if ln.startswith('POWERED-PPO GATE')), '')
    sess = next((ln for ln in txt.splitlines() if ln.startswith('SESSION: ')), '')
    cmds = next((ln for ln in txt.splitlines() if ln.startswith('SESSION COMMANDS: ')), '')
    return log, gate, sess, cmds


def step_rehearsals(st):
    LOGS.mkdir(exist_ok=True)
    R = st['rehearsals']
    for _pass in range(GATE_TRIES):                         # later passes only retry gate rehearsals that failed
      for rid, w, args, kind, agent in rehearsals():
          if R.get(rid, {}).get('done') and (kind != 'gate' or R[rid].get('gate_pass') or len(R[rid].get('attempts', [])) >= GATE_TRIES):
              continue
          if kind == 'gate':
              # 2026-12-06: back-to-back rehearsals left the bus marginal (reads/tick 2.2-2.5 vs >= 2.5); after ~75 s idle the same
              # gate passed 3/3 (2.55-2.63). Rest before each gate run; up to GATE_TRIES attempts, every attempt kept and reported.
              prev = R.get(rid, {})
              attempts = prev.get('attempts', ([{k: prev.get(k) for k in ('at', 'gate_pass', 'pi_log', 'gate_line')}] if prev.get('done') else []))
              if len(attempts) >= GATE_TRIES:
                  continue
              wait_idle(st, 240)
              time.sleep(GATE_REST_S)
          wait_idle(st, 240)
          ag = ';'.join(f'{t}:{c}' for t, c in agent) if agent else ''
          r = ssh(f"bash ~/{STAGE}/rehearse.sh {w} '{ag}' {args}", timeout=900)
          txt = (r.stdout or '') + (r.stderr or '')
          if 'BUSY' in txt or 'RECENT ACTIVITY' in txt:
              say(st, f'{rid}: Pi became busy - will retry')
              continue
          log, gate, sess, cmds = parse_out(txt)
          rec = {'walker': w, 'kind': kind, 'args': args, 'agent': agent, 'exit': r.returncode, 'gate_line': gate, 'gate_pass': gate.startswith('POWERED-PPO GATE: PASS'),
                 'session': sess, 'commands': cmds, 'pi_log': log, 'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'done': log is not None}
          if log:
              sh(['scp', '-q', '-i', KEY, f'{HOST}:{log}', str(LOGS / Path(log).name)], timeout=300)
              own_log(Path(log).name)
              rec['mac_log'] = str((LOGS / Path(log).name).relative_to(PKG))
              try:
                  d = json.loads((LOGS / Path(log).name).read_text())
                  rec['actor_sha256'] = d.get('policy', {}).get('actor_sha256')
                  rec['stop_reason'] = d.get('stop_reason')
              except Exception:                                  # noqa: BLE001
                  pass
          if kind == 'gate':
              rec['attempts'] = attempts + [{k: rec.get(k) for k in ('at', 'gate_pass', 'pi_log', 'gate_line')}]
              if not rec['gate_pass'] and len(rec['attempts']) < GATE_TRIES:
                  R[rid] = {**rec, 'done': False}
                  say(st, f"rehearsal {rid} ({w}, gate) attempt {len(rec['attempts'])}: gate FAIL ({gate[:140]}) - rest {GATE_REST_S} s and retry | log {log}")
                  save(st)
                  continue
          R[rid] = rec
          say(st, f"rehearsal {rid} ({w}, {kind}): {'GATE PASS' if rec['gate_pass'] else 'gate FAIL'}"
                  + (f" (attempt {len(rec['attempts'])}/{GATE_TRIES})" if kind == 'gate' else '') + f"; {sess[:160]} | log {log}")
    st['steps']['rehearsals_done'] = all(R.get(rid, {}).get('done') for rid, *_ in rehearsals())
    st['steps']['gates_passed'] = {rid: R.get(rid, {}).get('gate_pass') for rid, _, _, kind, _ in rehearsals() if kind == 'gate'}
    save(st)


def step_sheet(st):
    sh([sys.executable, str(PC / 'make_sheet_v19.py')], timeout=120, check=True)
    scp(PC / 'COMMAND_SHEET_V19.md', f'{REMOTE}/COMMAND_SHEET_V19.md')
    r = ssh(f'sha256sum ~/{REMOTE}/COMMAND_SHEET_V19.md', timeout=30)
    ok = r.stdout.split()[0] == sha(PC / 'COMMAND_SHEET_V19.md') if r.stdout else False
    st['steps']['sheet_on_pi'] = {'path': f'~/{REMOTE}/COMMAND_SHEET_V19.md', 'verified': ok, 'at': time.strftime('%H:%M:%S')}
    say(st, f"command sheet copied to the Pi: ~/{REMOTE}/COMMAND_SHEET_V19.md ({'hash verified' if ok else 'HASH MISMATCH'})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wait-min', type=float, default=240)
    a = ap.parse_args()
    import os
    lock = PC / 'v19_deploy.pid'
    if lock.exists():
        try:
            os.kill(int(lock.read_text().strip()), 0)
            print(f'deploy_v19 already running (pid {lock.read_text().strip()}) - not starting a second one; progress in {STATE}')
            return
        except (OSError, ValueError):
            pass
    lock.write_text(str(os.getpid()))
    st = load()
    say(st, 'deploy_v19 start (resumable)')
    wait_idle(st, a.wait_min)
    if not st['steps'].get('install'):
        step_stage(st)
        step_preflight(st)
        step_install(st)
    if not st['steps'].get('verify'):
        step_verify(st)
    step_tests(st)
    step_rehearsals(st)
    step_sheet(st)
    say(st, 'deploy_v19 DONE' if st['steps'].get('rehearsals_done') else 'deploy_v19 stopped with rehearsals pending - run again')


if __name__ == '__main__':
    main()
