#!/usr/bin/env python3
"""REAL -> SIM IMITATION reference (READ-ONLY on a log copied from the Pi; nothing touches the robot), 12-15. User: "take the exact signals
from the good walk I had of V101 w1 and make the simulator learn to copy that motion exactly (the motion I supported with the wire to hold
11 degrees)". Source: experiments/physical_campaign/floor_logs_20261214/ppo_floor_v19_sess_v101_w1_g0_48800k_20261214_200448.json
(20.2 s on the rug, rated "very good: walked the full 2 m with a slight constant pull up so it does not swing"; IMU pitch median 11.5).
Steady window t 3.0-17.5 s (after the launch, before the last-seconds drop to ~8 deg and the 4.36 rad/s impact stop).
Per gait-phase bin (26 bins over the Pi's own phase = the sim's command.phase): circular means + sd of
  q_meas  measured joint angles (rad), each joint's phase corrected for its bus read age (age_ms / gait period)
  q_cmd   commanded joint targets (rad)
  pitch / roll  the Pi's IMU reading (deg; = the training's IMU-frame robot-equivalent pitch)
    build_imit_ref.py -> imit_20261215/results/imit_ref_v101w1.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / 'experiments' / 'physical_campaign' / 'floor_logs_20261214' / 'ppo_floor_v19_sess_v101_w1_g0_48800k_20261214_200448.json'
T0, T1, NB = 3.0, 17.5, 26                                       # 26 bins ~ one 50 Hz tick per bin per stride


def main():
    d = json.loads(SRC.read_text())
    T = [x for x in d['ticks'] if T0 <= x['t'] <= T1 and x.get('phase') is not None]
    t = np.array([x['t'] for x in T])
    ph = np.array([x['phase'] for x in T]) % 1.0
    dph = np.diff(np.unwrap(ph * 2 * np.pi)) / (2 * np.pi)
    period = float(np.median(np.diff(t)) / np.median(dph[dph > 0]))
    qm = np.array([x['q_meas'] for x in T], float)
    age = np.array([x['age_ms'] for x in T], float) / 1000.0
    qc = np.array([x['q_cmd'] for x in T], float)
    qr = np.array([x['q_ref'] for x in T], float)
    p = np.array([x['pitch_deg'] for x in T], float)
    r = np.array([x['roll_deg'] for x in T], float)
    edges = np.linspace(0, 1, NB + 1)

    def binned(val, phs):
        b = np.minimum((phs * NB).astype(int), NB - 1)
        mu = np.array([np.mean(val[b == k]) if np.any(b == k) else np.nan for k in range(NB)])
        sd = np.array([np.std(val[b == k]) if np.any(b == k) else np.nan for k in range(NB)])
        n = np.array([int(np.sum(b == k)) for k in range(NB)])
        for arr in (mu, sd):                                              # empty bins: circular linear interpolation
            ok = ~np.isnan(arr)
            if not ok.all():
                xs = np.arange(NB)
                arr[~ok] = np.interp(xs[~ok], np.concatenate([xs[ok] - NB, xs[ok], xs[ok] + NB]), np.tile(arr[ok], 3))
        return mu, sd, n
    Q, QS, C, CS, R0 = [], [], [], [], []
    for j in range(qm.shape[1]):
        mu, sd, n = binned(qm[:, j], (ph - age[:, j] / period) % 1.0)
        Q.append(mu); QS.append(sd)
        mu, sd, _ = binned(qc[:, j], ph); C.append(mu); CS.append(sd)
        mu, _, _ = binned(qr[:, j], ph); R0.append(mu)
    P, PS, nP = binned(p, ph)
    RR, RS, _ = binned(r, ph)
    out = {'source': str(SRC.relative_to(HERE.parent.parent)), 'window_s': [T0, T1], 'n_ticks': len(T), 'n_cycles': float((t[-1] - t[0]) / period),
           'period_s': period, 'bins': NB, 'phase_centres': list((edges[:-1] + edges[1:]) / 2),
           'q_meas': np.array(Q).T.tolist(), 'q_meas_sd': np.array(QS).T.tolist(), 'q_cmd': np.array(C).T.tolist(), 'q_cmd_sd': np.array(CS).T.tolist(),
           'q_ref_pi': np.array(R0).T.tolist(), 'pitch': P.tolist(), 'pitch_sd': PS.tolist(), 'roll': RR.tolist(), 'roll_sd': RS.tolist(),
           'pitch_mean': float(np.mean(p)), 'pitch_median': float(np.median(p)), 'roll_mean': float(np.mean(r)),
           'q_meas_mean': qm.mean(0).tolist(), 'q_cmd_mean': qc.mean(0).tolist(), 'bin_counts_min': int(nP.min()), 'bin_counts_max': int(nP.max()),
           'resid_cmd_minus_ref_rms_rad': float(np.sqrt(np.mean((qc - qr) ** 2))),
           'meas_minus_cmd_rms_rad': float(np.sqrt(np.mean((qm - qc) ** 2)))}
    (HERE / 'results' / 'imit_ref_v101w1.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list) or len(v) <= 8}, indent=1))


if __name__ == '__main__':
    main()
