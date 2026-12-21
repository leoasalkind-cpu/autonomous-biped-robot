#!/usr/bin/env python3
"""--heading-trim-deg (2026-12-10) checks on the SIMULATED bus and IMU (--fake; nothing moves, no hardware is opened).

    cd ~/bluebot_walk_v13_ism330 && python3 tests/test_heading_trim.py [--walker v13_line_tilt_6258k]

  1. trim 0 (option absent): the run log has trial.heading_trim_deg 0 and no 'heading_trim' record; first tick heading_err_deg = 0
  2. trim -10 (default 5 s ramp): printed HEADING TRIM line; log heading_trim (trim -10, ramp 5, final target = first yaw - 10);
     first tick trim_now 0 and heading_err 0; trim_now -2 at 1 s and -10 from 5 s; the run completes
  2b. trim -10 with --heading-trim-ramp-s 0: first tick heading_err_deg = +10 (all at once, the 12-10 00:50 floor behaviour)
  3. trim +30 -> refused (|trim| <= 25); ramp 20 s -> refused (0..10 s)
  4. a V19 session / turn / Stop_and_Stand() walker with a trim -> refused (only if such a bundle is installed)
Prints PASS / FAIL per check and exits 1 on any failure.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(args):
    p = subprocess.run([PY, 'ppo_suspended_test.py', '--fake', '--seconds', '5', '--command', '0.025'] + args, cwd=HERE,
                       capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    out = p.stdout + p.stderr
    log = next((ln.split('log: ', 1)[1].strip() for ln in out.splitlines() if ln.startswith('log: ')), None)
    return p.returncode, out, (json.loads(Path(log).read_text()) if log else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--walker', default='v13_line_tilt_6258k')
    a = ap.parse_args()
    res = []

    def check(name, ok, detail=''):
        res.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f'  ({detail})' if detail else ''), flush=True)

    rc, out, L = run(['--walker', a.walker])
    t0 = (L or {}).get('ticks', [{}])[0] if L else {}
    check('trim 0: run completes, trial.heading_trim_deg 0, no heading_trim record, first heading error 0',
          rc == 0 and L is not None and L['trial'].get('heading_trim_deg') == 0.0 and 'heading_trim' not in L
          and abs(t0.get('heading_err_deg', 99)) < 0.5, f"rc {rc}, first heading_err_deg {t0.get('heading_err_deg')}")
    rc, out, L = run(['--walker', a.walker, '--heading-trim-deg', '-10'])
    ht = (L or {}).get('heading_trim') or {}
    T = (L or {}).get('ticks') or [{}]
    check('trim -10: printed HEADING TRIM line', 'HEADING TRIM -10 deg over 5 s' in out and 'nose aimed 10 deg right' in out)
    check('trim -10: log heading_trim (ramp 5 s, final target = first yaw - 10 deg)',
          bool(ht) and ht.get('trim_deg') == -10.0 and ht.get('ramp_s') == 5.0
          and abs(ht['final_heading_target_deg'] - (ht['first_yaw_deg'] - 10.0)) < 1e-6 and L['trial'].get('heading_trim_deg') == -10.0,
          json.dumps(ht)[:160])
    check('trim -10: ramp starts at 0 (first tick trim_now 0, heading error 0)',
          T[0].get('trim_now_deg') == 0.0 and abs(T[0].get('heading_err_deg', 99)) < 0.5, f"{T[0].get('trim_now_deg')} / {T[0].get('heading_err_deg')}")
    check('trim -10: trim_now -2 at 1 s, -9.96 at the last tick of 5 s',
          len(T) >= 250 and abs(T[50]['trim_now_deg'] + 2.0) < 1e-6 and abs(T[249]['trim_now_deg'] + 9.96) < 1e-6,
          f"{T[50].get('trim_now_deg') if len(T) > 50 else None} / {T[-1].get('trim_now_deg')}")
    check('trim -10: run completes', rc == 0 and '250 ticks at 50.0 Hz' in out, f'rc {rc}')
    rc, out, L = run(['--walker', a.walker, '--heading-trim-deg', '-10', '--heading-trim-ramp-s', '0'])
    t0 = (L or {}).get('ticks', [{}])[0] if L else {}
    check('trim -10 ramp 0: first tick heading_err_deg = +10 (all at once)', rc == 0 and abs(t0.get('heading_err_deg', 99) - 10.0) < 0.5,
          f"first heading_err_deg {t0.get('heading_err_deg')}")
    rc, out, L = run(['--walker', a.walker, '--heading-trim-deg', '30'])
    check('trim +30: refused', rc != 0 and 'refused' in out and L is None, out.strip().splitlines()[-1][:120] if out.strip() else '')
    rc, out, L = run(['--walker', a.walker, '--heading-trim-deg', '-10', '--heading-trim-ramp-s', '20'])
    check('ramp 20 s: refused', rc != 0 and 'refused' in out and L is None, out.strip().splitlines()[-1][:120] if out.strip() else '')
    W = HERE / 'artifacts' / 'walkers'
    for kind, name, extra in (('session', 'v19_sess_w6000k', []), ('turn', 'v17_turn_k3_2500k_p50', ['--turn', 'left']),
                              ('Stop_and_Stand()', 'v17_stop_hres_3500k', ['--stop-at', '3'])):   # each with its own required options
        if not (W / name).is_dir():
            print(f'skip  {kind} walker {name} not installed')
            continue
        rc, out, L = run(['--walker', name, '--heading-trim-deg', '-5'] + extra)
        check(f'{kind} walker {name} with a trim: refused', rc != 0 and 'only for plain straight walkers' in out and L is None,
              out.strip().splitlines()[-1][:120] if out.strip() else '')
    print(f"{sum(res)}/{len(res)} checks passed", flush=True)
    sys.exit(0 if all(res) else 1)


if __name__ == '__main__':
    main()
