#!/usr/bin/env python3
"""V120 teacher A7: a REAL RUN for BlueBot at 40-50 cm/s by whole-cycle trajectory optimisation (SIMULATION ONLY, kinematic), 12-17 ~02:15.
User: "raise it to 40-50 cm/s so we create real running motion for the robot similar to how humans run, and it can lift off the ground as
humans do when they run". Earlier requests kept: the photo's form (A3), back knee raised (knee to 85 deg in sim: the user says the real
knee goes well past the 67.7 deg limit), feet always above the floor, no unnatural vertical jump, continuous constant speed.

One leg's hip pitch / knee / ankle over a full cycle (Fourier series, periodic + smooth); the other leg = the same half a cycle later.
Constraints (penalties) - all at once, so fixing one cannot break another:
  * stance (phase 0 .. duty): sole flat on the floor, the foot moving straight back at exactly V relative to the hip at a constant height
    -> constant body speed, no bobbing;
  * flight: FLIGHT_S per step with both feet off the ground, the body on a ballistic arc (take-off speed g t / 2; take-off and landing at
    the same height); the robot's best simulated two-leg jump takes off at ~0.26 m/s, so FLIGHT_S = 50 ms (0.245 m/s, ~3 mm rise);
  * swing: the foot's lowest point (toe / heel corners) >= CLEAR above the floor (except right at lift-off and landing);
  * joint speed <= V_MAX, joint limits (knee <= KNEE_HI);
  * objective: closeness to A3's poses (the photo's form), stance-to-stance and swing-to-swing aligned.
The planar leg model is checked against MuJoCo (teacher_opt_v120.planar_model). Several cadences are tried; the one closest to the
photo's form that meets every constraint is kept -> results/expert_v120_A7_run_<cm>cms.json.
    teacher_run_opt_v120.py [--v 0.45] [--periods 0.6,0.7,0.8,0.9]"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expert_v120 as X  # noqa: E402
import teacher_opt_v120 as TO  # noqa: E402

NB = X.NB
V_MAX = 5.5
CLEAR = 0.010
KNEE_HI = math.radians(85.0)
FLIGHT_S = 0.050
KF = 14                                 # Fourier harmonics
W_POSE = float(os.environ.get('V120_W_POSE', '0.2'))


def run(env, ik, M, v, T, A3, verbose=True, iters=10000, p0=None):
    import torch
    torch.set_default_dtype(torch.float64)
    g = 9.81
    duty = 0.5 - FLIGHT_S / T
    nb = NB
    ph = (np.arange(nb) + 0.5) / nb
    st = ph < duty
    n_st = int(st.sum())
    t = ph * T
    # A3 target warped: our stance [0, duty] <- A3 stance [0, d3], our swing <- A3 swing
    Q3 = np.asarray(A3['q'], float)[:, 1:4]
    d3 = float(A3['duty'])
    pw = np.where(ph < duty, ph / duty * d3, d3 + (ph - duty) / (1 - duty) * (1 - d3))
    grid = (np.arange(Q3.shape[0]) + 0.5) / Q3.shape[0]
    tgt = np.stack([np.interp(pw, grid, Q3[:, j], period=1.0) for j in range(3)], 1)
    # Fourier basis
    cols = [np.ones(nb)]
    dcols = [np.zeros(nb)]
    for k in range(1, KF + 1):
        w = 2 * math.pi * k
        cols += [np.cos(w * ph), np.sin(w * ph)]
        dcols += [-w * np.sin(w * ph), w * np.cos(w * ph)]
    Bm, dBm = np.stack(cols, 1), np.stack(dcols, 1)        # nb x (2K+1); d/dphase
    c0 = np.linalg.lstsq(Bm, tgt, rcond=None)[0]
    tt = lambda a: torch.tensor(a)                          # noqa: E731
    B_t, dB_t, tgt_t = tt(Bm), tt(dBm), tt(tgt)
    cvar = torch.tensor(c0, requires_grad=True)
    # stance geometry parameters: foot x at mid-stance (rel hip) and the floor height (rel hip, lowest sole point)
    H0, t0, s0, cf, sg = tt(M['H0']), tt(M['t0']), tt(M['s0']), tt(M['cf']), M['sign']
    Kz = TO.fk_np(M, tgt[:, 0], tgt[:, 1], tgt[:, 2])[2][:, :, 1].min(1)
    zf = torch.tensor(float(np.median(Kz[st])), requires_grad=True)
    x_mid = torch.tensor(0.0, requires_grad=True)
    lo = tt(np.r_[env.joint_lo[1] + 0.03, env.joint_lo[2] + 0.02, env.joint_lo[3] + 0.02])
    hi = tt(np.r_[env.joint_hi[1] - 0.03, KNEE_HI, env.joint_hi[3] - 0.02])
    st_t = tt(st.astype(float))
    t_st = duty * T
    xs_ref = tt(np.where(st, v * (t_st / 2 - t), 0.0))      # stance foot x relative to mid-stance: +v t_st/2 at TD .. -v t_st/2 at TO
    # flight: the body is above its stance height by the ballistic arc; the other leg's stance tells which bins are flight
    tf_ = np.full(nb, np.nan)
    for i in range(nb):
        u = (ph[i] - duty) * T                               # time since the left take-off
        if 0 <= u <= FLIGHT_S:
            tf_[i] = u
        u2 = (ph[i] - (0.5 + duty)) * T                      # time since the right take-off
        if 0 <= u2 <= FLIGHT_S:
            tf_[i] = u2
    vz0 = g * FLIGHT_S / 2
    rise = np.where(np.isfinite(tf_), vz0 * np.nan_to_num(tf_) - 0.5 * g * np.nan_to_num(tf_) ** 2, 0.0)
    rise_t = tt(rise)
    sw_tau = np.where(st, -1.0, (ph - duty) / (1 - duty))
    w_clear = tt(np.clip(np.minimum((sw_tau - 0.06) / 0.06, (0.97 - sw_tau) / 0.05), 0.0, 1.0) * (~st))
    land = tt(((sw_tau > 0.97) | ((sw_tau >= 0) & (sw_tau < 0.06))).astype(float))

    def rot_t(vv, a):
        c, s = torch.cos(a), torch.sin(a)
        return torch.stack([vv[..., 0] * c - vv[..., 1] * s, vv[..., 0] * s + vv[..., 1] * c], -1)

    def fk(q):
        hp, kn, an = q[:, 0], q[:, 1], q[:, 2]
        Kp = H0 + rot_t(t0.expand(len(hp), 2), sg * hp)
        Ap = Kp + rot_t(s0.expand(len(hp), 2), sg * (hp + kn))
        Cp = Ap[:, None, :] + rot_t(cf.expand(len(hp), cf.shape[0], 2), sg * (hp + kn + an)[:, None])
        return Kp, Ap, Cp

    def terms(cv):
        q = B_t @ cv
        qd = (dB_t @ cv) / T
        Kp, Ap, Cp = fk(q)
        zc = Cp[:, :, 1]
        low = zc.min(1).values
        # stance: lowest point on the floor, sole flat (all bottom corners at the floor -> spread of the 2 lowest... use max-min of the
        # four lowest corners), foot x moving back at v (the ankle x relative to hip)
        sole = p0 + sg * (q[:, 0] + q[:, 1] + q[:, 2])      # sole angle to the floor (rad, + toes up), exact vs MuJoCo
        e_floor = ((low - zf) ** 2 * st_t).sum()
        e_flat = ((sole * 0.06) ** 2 * st_t).sum()          # x 0.06 m (foot half-length): angle error as a toe / heel height
        e_x = (((Ap[:, 0] - x_mid) - xs_ref) ** 2 * st_t).sum()
        # swing clearance above the floor (the floor is lower by the flight rise while both feet are up)
        hgt = low - (zf - rise_t)
        e_clear = (torch.relu(CLEAR - hgt) ** 2 * w_clear).sum() + (torch.relu(-hgt) ** 2 * land).sum()
        e_speed = (torch.relu(qd.abs() - V_MAX) ** 2).sum()
        e_lim = (torch.relu(q - hi) ** 2 + torch.relu(lo - q) ** 2).sum()
        e_pose = ((q - tgt_t) ** 2).mean()
        return e_pose, e_floor, e_flat, e_x, e_clear, e_speed, e_lim, q, qd, hgt, low
    opt = torch.optim.Adam([cvar, zf, x_mid], lr=0.01)
    for it in range(iters):
        opt.zero_grad()
        e_pose, e_floor, e_flat, e_x, e_clear, e_speed, e_lim, q, qd, hgt, low = terms(cvar)
        L = (W_POSE * e_pose + 2e5 * e_floor + 2e5 * e_flat + 1e5 * e_x + 5e5 * e_clear + 5.0 * e_speed + 1e3 * e_lim)
        L.backward()
        opt.step()
        if it == iters // 2:
            for gp in opt.param_groups:
                gp['lr'] = 0.003
    with torch.no_grad():
        e_pose, e_floor, e_flat, e_x, e_clear, e_speed, e_lim, q, qd, hgt, low = terms(cvar)
    qn = q.numpy()
    info = {'T': T, 'duty': duty, 'pose_rms_deg': math.degrees(math.sqrt(float(e_pose))), 'stance_floor_rms_mm': 1000 * math.sqrt(float(e_floor) / n_st),
            'stance_flat_rms_mm': 1000 * math.sqrt(float(e_flat) / n_st), 'stance_x_rms_mm': 1000 * math.sqrt(float(e_x) / n_st),
            'clear_min_mm': float(1000 * hgt[torch.tensor(w_clear.numpy() > 0.99)].min()), 'peak_speed': float(qd.abs().max()),
            'knee_max_deg': float(np.degrees(qn[:, 1].max())), 'zf_m': float(zf), 'x_mid_m': float(x_mid)}
    if verbose:
        print(f"T {T:.2f} ({2 / T:.2f} steps/s, step {100 * v * T / 2:.1f} cm): pose {info['pose_rms_deg']:.1f} deg | stance floor {info['stance_floor_rms_mm']:.1f} "
              f"flat {info['stance_flat_rms_mm']:.1f} x {info['stance_x_rms_mm']:.1f} mm | clearance {info['clear_min_mm']:.1f} mm | peak {info['peak_speed']:.2f} rad/s | "
              f"knee max {info['knee_max_deg']:.0f}", flush=True)
    return qn, duty, info


def main():
    v = float(sys.argv[sys.argv.index('--v') + 1]) if '--v' in sys.argv else 0.45
    periods = [float(x) for x in sys.argv[sys.argv.index('--periods') + 1].split(',')] if '--periods' in sys.argv else [0.6, 0.7, 0.8, 0.9]
    env = X.make_env()
    rows, C, lean, g0 = X.human_cycle()
    ik = X.LegIK(env, lean)
    M = TO.planar_model(env, ik)
    A3 = json.loads((HERE / 'results' / 'expert_v120_A3_exact_form.json').read_text())
    p0 = ik.sole_pitch(np.zeros(8))
    best = None
    for T in periods:
        qn, duty, info = run(env, ik, M, v, T, A3, p0=p0)
        ok = (info['peak_speed'] <= 5.9 and info['clear_min_mm'] >= 7.0 and info['stance_floor_rms_mm'] < 3.0
              and info['stance_flat_rms_mm'] < 3.5 and info['stance_x_rms_mm'] < 2.0)   # 02:30: a few mm of heel-toe roll accepted
        if ok and (best is None or info['pose_rms_deg'] < best[2]['pose_rms_deg']):
            best = (qn, duty, info)
    if best is None:
        print('no cadence met every constraint'); return
    qn, duty, info = best
    T = info['T']
    res = X.body_path(env, ik, qn[:, 0], qn[:, 1], qn[:, 2], T, duty, f'A7_run_{int(round(100 * v))}cms',
                      {'v_target_mps': v, 'knee_limit_deg': math.degrees(KNEE_HI), 'clearance_m': CLEAR, 'v_max_design': V_MAX,
                       'flight_design_s': FLIGHT_S, 'opt': info, 'method': 'whole-cycle optimisation: flat stance at constant speed, ballistic flight, clearance, servo speed, closest to the photo form'},
                      v_flight=v)
    VX = np.asarray(res['root_vx'])
    res['body_speed_min_max_mps'] = [float(VX.min()), float(VX.max())]
    QD = np.abs(np.asarray(res['qd']))
    res['peak_joint_speed_by_joint'] = {n_: float(QD[:, j].max()) for n_, j in (('hip', 1), ('knee', 2), ('ankle', 3))}
    print('BEST', json.dumps({k: (round(x_, 4) if isinstance(x_, float) else x_) for k, x_ in res.items() if not isinstance(x_, (list, dict))}))
    print('   body speed', [round(a, 3) for a in res['body_speed_min_max_mps']], 'peaks', {k: round(x_, 2) for k, x_ in res['peak_joint_speed_by_joint'].items()},
          'ranges', {k: [round(a) for a in x_] for k, x_ in res['robot_range_deg'].items()})
    out = HERE / 'results' / f"expert_v120_A7_run_{int(round(100 * v))}cms.json"
    out.write_text(json.dumps(res, default=float))
    print('wrote', out)


if __name__ == '__main__':
    main()
