#!/usr/bin/env python3
"""V124 teacher FAMILY (SIMULATION ONLY, kinematic), 12-17 ~12:50: walk -> fast walk -> run at the REAL servo speed.
User 12-17: "take v122 and teach it first to walk, then to walk fast, then to run all while keeping balance ... the top speed can now
go up as much as possible, eg 50+ cm/s ... see image of proper ankle motion during a real run" (example_images/Screenshot 12.20.03:
the ankle path of a running leg = a teardrop loop: flat along the floor in stance, the heel rising behind at push-off, a high
back-swing, landing ahead).
Floor runs of V122 12:10-12:11 (floor_logs_v122): the real hip / knee servos reach only ~4.0-4.5 rad/s under load (p99) and lag
105-130 ms; A7 was designed for 5.85 rad/s. So every teacher here is built for V_MAX 4.2 rad/s.
Same whole-cycle optimisation as teacher_run_opt_v120.py (A7), per speed, with:
  * walking speeds: double support (FLIGHT_S < 0 -> duty > 0.5); running speeds: a short flight;
  * TOE PUSH-OFF: the flat-sole constraint fades out over the last 30 % of stance (the toe stays on the floor - lowest point - while
    the heel rises), as in the image;
  * knee <= 85 deg (measured by hand 104 / 113 deg), clearance >= 10 mm, closest to the photo's form (A3).
Writes results/family_v124.json: every speed's best cadence (feasible or not, flagged) with q (400 x 8), duty, period, speed.
    teacher_family_v124.py [--iters 8000]"""
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V120 = HERE.parent / 'v120_20261217'
sys.path.insert(0, str(V120))
CLEAR = 0.010
KNEE_HI = math.radians(85.0)
V_MAX = float(sys.argv[sys.argv.index('--vmax') + 1]) if '--vmax' in sys.argv else 4.2
W_SPEED = float(sys.argv[sys.argv.index('--wspeed') + 1]) if '--wspeed' in sys.argv else 5.0
TOE_OFF = 0.30
W_POSE = 0.2
PLAN = [  # (speed m/s, flight s per step (< 0 = double support), periods)
    (0.10, -0.10, (0.8, 0.9, 1.0)),
    (0.18, -0.07, (0.6, 0.7, 0.8, 0.9)),
    (0.26, -0.04, (0.6, 0.7, 0.8)),
    (0.34, 0.03, (0.55, 0.6, 0.7)),
    (0.42, 0.04, (0.5, 0.55, 0.6, 0.7)),
    (0.50, 0.05, (0.45, 0.5, 0.55, 0.6, 0.7)),
    (0.58, 0.05, (0.45, 0.5, 0.55, 0.6)),
]


def optimise(job):
    v, flight_s, T, iters = job
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    import expert_v120 as X
    import teacher_opt_v120 as TO
    env = X.make_env()
    rows, C, lean, g0 = X.human_cycle()
    ik = X.LegIK(env, lean)
    M = TO.planar_model(env, ik)
    A3 = json.loads((V120 / 'results' / 'expert_v120_A3_exact_form.json').read_text())
    p0 = ik.sole_pitch(np.zeros(8))
    g = 9.81
    nb = X.NB
    duty = 0.5 - flight_s / T
    ph = (np.arange(nb) + 0.5) / nb
    st = ph < duty
    n_st = int(st.sum())
    t = ph * T
    Q3 = np.asarray(A3['q'], float)[:, 1:4]
    d3 = float(A3['duty'])
    pw = np.where(ph < duty, ph / duty * d3, d3 + (ph - duty) / (1 - duty) * (1 - d3))
    grid = (np.arange(Q3.shape[0]) + 0.5) / Q3.shape[0]
    tgt = np.stack([np.interp(pw, grid, Q3[:, j], period=1.0) for j in range(3)], 1)
    KF = 14
    cols, dcols = [np.ones(nb)], [np.zeros(nb)]
    for k in range(1, KF + 1):
        w = 2 * math.pi * k
        cols += [np.cos(w * ph), np.sin(w * ph)]
        dcols += [-w * np.sin(w * ph), w * np.cos(w * ph)]
    Bm, dBm = np.stack(cols, 1), np.stack(dcols, 1)
    c0 = np.linalg.lstsq(Bm, tgt, rcond=None)[0]
    tt = lambda a: torch.tensor(a)                          # noqa: E731
    B_t, dB_t, tgt_t = tt(Bm), tt(dBm), tt(tgt)
    cvar = torch.tensor(c0, requires_grad=True)
    H0, t0, s0, cf, sg = tt(M['H0']), tt(M['t0']), tt(M['s0']), tt(M['cf']), M['sign']
    Kz = TO.fk_np(M, tgt[:, 0], tgt[:, 1], tgt[:, 2])[2][:, :, 1].min(1)
    zf = torch.tensor(float(np.median(Kz[st])), requires_grad=True)
    x_mid = torch.tensor(0.0, requires_grad=True)
    lo = tt(np.r_[env.joint_lo[1] + 0.03, env.joint_lo[2] + 0.02, env.joint_lo[3] + 0.02])
    hi = tt(np.r_[env.joint_hi[1] - 0.03, KNEE_HI, env.joint_hi[3] - 0.02])
    st_t = tt(st.astype(float))
    s_frac = np.where(st, ph / duty, 0.0)
    flat_w = tt(np.where(st, np.clip((1.0 - s_frac) / TOE_OFF, 0.0, 1.0), 0.0))      # toe push-off: flat constraint fades out
    t_st = duty * T
    xs_ref = tt(np.where(st, v * (t_st / 2 - t), 0.0))
    tf_ = np.full(nb, np.nan)
    if flight_s > 0:
        for i in range(nb):
            for start in (duty, 0.5 + duty):
                u = (ph[i] - start) * T
                if 0 <= u <= flight_s:
                    tf_[i] = u
    vz0 = g * max(flight_s, 0.0) / 2
    rise = np.where(np.isfinite(tf_), vz0 * np.nan_to_num(tf_) - 0.5 * g * np.nan_to_num(tf_) ** 2, 0.0)
    rise_t = tt(rise)
    sw_tau = np.where(st, -1.0, (ph - duty) / (1 - duty))
    w_clear = tt(np.clip(np.minimum((sw_tau - 0.06) / 0.06, (0.97 - sw_tau) / 0.05), 0.0, 1.0) * (~st))
    land = tt(((sw_tau > 0.97) | ((sw_tau >= 0) & (sw_tau < 0.06))).astype(float))

    def rot_t(vv, a):
        c, s = torch.cos(a), torch.sin(a)
        return torch.stack([vv[..., 0] * c - vv[..., 1] * s, vv[..., 0] * s + vv[..., 1] * c], -1)

    def terms(cv):
        q = B_t @ cv
        qd = (dB_t @ cv) / T
        hp, kn, an = q[:, 0], q[:, 1], q[:, 2]
        Kp = H0 + rot_t(t0.expand(len(hp), 2), sg * hp)
        Ap = Kp + rot_t(s0.expand(len(hp), 2), sg * (hp + kn))
        Cp = Ap[:, None, :] + rot_t(cf.expand(len(hp), cf.shape[0], 2), sg * (hp + kn + an)[:, None])
        low = Cp[:, :, 1].min(1).values
        sole = p0 + sg * (hp + kn + an)
        e_floor = ((low - zf) ** 2 * st_t).sum()
        e_flat = ((sole * 0.06) ** 2 * flat_w).sum()
        e_heel = (torch.relu(sole * 0.06) ** 2 * st_t).sum()             # stance: the heel may rise (sole < 0), the toes never lift (sole + = toes up)
        e_x = (((Ap[:, 0] - x_mid) - xs_ref) ** 2 * st_t).sum()
        hgt = low - (zf - rise_t)
        e_clear = (torch.relu(CLEAR - hgt) ** 2 * w_clear).sum() + (torch.relu(-hgt) ** 2 * land).sum()
        e_speed = (torch.relu(qd.abs() - V_MAX) ** 2).sum()
        e_lim = (torch.relu(q - hi) ** 2 + torch.relu(lo - q) ** 2).sum()
        e_pose = ((q - tgt_t) ** 2).mean()
        return e_pose, e_floor, e_flat, e_heel, e_x, e_clear, e_speed, e_lim, q, qd, hgt, low, sole
    opt = torch.optim.Adam([cvar, zf, x_mid], lr=0.01)
    for it in range(iters):
        opt.zero_grad()
        e_pose, e_floor, e_flat, e_heel, e_x, e_clear, e_speed, e_lim, *_ = terms(cvar)
        L = W_POSE * e_pose + 2e5 * e_floor + 2e5 * e_flat + 2e5 * e_heel + 1e5 * e_x + 5e5 * e_clear + W_SPEED * e_speed + 1e3 * e_lim
        L.backward()
        opt.step()
        if it == iters // 2:
            for gp in opt.param_groups:
                gp['lr'] = 0.003
    with torch.no_grad():
        e_pose, e_floor, e_flat, e_heel, e_x, e_clear, e_speed, e_lim, q, qd, hgt, low, sole = terms(cvar)
    flat_n = max(float(flat_w.sum()), 1.0)
    info = {'v': v, 'T': T, 'flight_s': flight_s, 'duty': duty, 'pose_rms_deg': math.degrees(math.sqrt(float(e_pose))),
            'stance_floor_rms_mm': 1000 * math.sqrt(float(e_floor) / n_st), 'stance_flat_rms_mm': 1000 * math.sqrt(float(e_flat) / flat_n),
            'stance_x_rms_mm': 1000 * math.sqrt(float(e_x) / n_st), 'clear_min_mm': float(1000 * hgt[torch.tensor(w_clear.numpy() > 0.99)].min()),
            'peak_speed': float(qd.abs().max()), 'knee_max_deg': float(np.degrees(q[:, 1].numpy().max())),
            'heel_rise_max_deg': float(np.degrees(np.maximum(-sole.numpy()[st], 0).max())) if st.any() else 0.0, 'pitch_rad': float(ik.pitch)}
    info['ok'] = bool(info['peak_speed'] <= V_MAX + 0.2 and info['clear_min_mm'] >= 7.0 and info['stance_floor_rms_mm'] < 3.0
                      and info['stance_flat_rms_mm'] < 3.5 and info['stance_x_rms_mm'] < 2.0)
    info['q_left'] = q.numpy().tolist()                    # hip pitch, knee, ankle of the LEFT leg over the cycle (phase 0 = left touchdown)
    info['sole_h'] = np.maximum(hgt.numpy(), 0.0).tolist()
    return info


def main():
    iters = int(sys.argv[sys.argv.index('--iters') + 1]) if '--iters' in sys.argv else 8000
    jobs = [(v, f, T, iters) for v, f, Ts in PLAN for T in Ts]
    t0 = time.time()
    with mp.get_context('spawn').Pool(min(10, len(jobs))) as p:
        R = p.map(optimise, jobs)
    fam = []
    for v, f, Ts in PLAN:
        rr = [r for r in R if r['v'] == v]
        ok = [r for r in rr if r['ok']]
        viol = lambda r: (max(0, r['peak_speed'] - V_MAX - 0.2) * 10 + max(0, 7 - r['clear_min_mm']) + max(0, r['stance_floor_rms_mm'] - 3)   # noqa: E731
                          + max(0, r['stance_flat_rms_mm'] - 3.5) + max(0, r['stance_x_rms_mm'] - 2))
        best = min(ok, key=lambda r: r['pose_rms_deg']) if ok else min(rr, key=viol)
        for r in rr:
            print(f"v {v:.2f} T {r['T']:.2f} duty {r['duty']:.3f}: {'OK ' if r['ok'] else 'bad'} pose {r['pose_rms_deg']:.1f} deg | floor {r['stance_floor_rms_mm']:.1f} "
                  f"flat {r['stance_flat_rms_mm']:.1f} x {r['stance_x_rms_mm']:.1f} mm | clear {r['clear_min_mm']:.1f} mm | peak {r['peak_speed']:.2f} rad/s | "
                  f"knee {r['knee_max_deg']:.0f} | heel rise {r['heel_rise_max_deg']:.0f} deg" + ('   <- chosen' if r is best else ''), flush=True)
        fam.append(best)
    out = {'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'v_max_rad_s': V_MAX, 'w_speed': W_SPEED, 'iters': iters, 'knee_hi_deg': 85.0, 'toe_off_frac': TOE_OFF, 'clear_m': CLEAR,
           'source': 'teacher_family_v124.py (A7 method at the measured real servo speed + toe push-off)', 'teachers': fam,
           'minutes': (time.time() - t0) / 60}
    (HERE / 'results' / 'family_v124.json').write_text(json.dumps(out))
    print('feasible speeds:', [t['v'] for t in fam if t['ok']], f"({out['minutes']:.1f} min)")


if __name__ == '__main__':
    main()
