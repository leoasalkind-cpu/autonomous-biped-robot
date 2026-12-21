#!/usr/bin/env python3
"""V120 teacher A6 by trajectory optimisation (SIMULATION ONLY, kinematic), 12-17 ~01:45.
User: A3 has the better form; "fix this stopping after every end of a step cycle, it should be a continuous motion at a constant speed of
30 cm/s"; earlier: back knee raised, no unnatural vertical jump, feet always above the floor (knee limit raised to 85 deg in sim).
Patching joint curves one constraint at a time kept breaking another, so A6 solves the swing as one optimisation:
  * STANCE (fixed): A3's stance poses re-timed so the body moves at exactly V m/s (expert_v120.build_cv, raw re-timing);
  * SWING (solved): per joint, a cubic Hermite curve from the take-off state to the touchdown state (C1 with the stance) + a smooth
    shape basis tau (1 - tau) sin(k pi tau), k = 1..K; the legs mirror each other half a cycle apart.
    cost = closeness to A3's swing poses + penalties: joint speed > V_MAX, foot lowest point (toe / heel corners) < CLEAR above the floor
    (the floor = the other foot's lowest point while it stands), joint limits (knee <= 85 deg), roughness.
  * planar leg model (hip / knee / ankle anchors + sole corners) taken from the MuJoCo model and checked against it.
Writes results/expert_v120_A6_optimised.json (same layout as the other experts) and prints the checks.
    teacher_opt_v120.py [--v 0.30]"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expert_v120 as X  # noqa: E402

NB = X.NB
V_MAX = 5.0
CLEAR = 0.010
KNEE_HI = math.radians(85.0)
K_BASIS = 8


def planar_model(e, ik):
    """zero-configuration vectors in the sagittal plane (x forward, z up) with the torso leaning: hip->knee, knee->ankle, ankle->sole
    corners (front / back, bottom); rotation sign checked numerically"""
    m, d = ik.m, ik.d
    jid = e.joint_ids

    def pts(q8):
        ik.set(q8)
        f = ik.fwd
        P = lambda v: np.array([v @ f, v[2]])          # noqa: E731
        H, K, A = (P(d.xanchor[jid[k]]) for k in (1, 2, 3))
        g = ik.foot_geom
        R = d.geom_xmat[g].reshape(3, 3)
        corners = []
        for g_ in e.foot_geoms[0]:
            Rg = d.geom_xmat[g_].reshape(3, 3)
            c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
            w = d.geom_xpos[g_] + (c * m.geom_size[g_]) @ Rg.T
            corners.append(np.stack([w @ f, w[:, 2]], 1))
        return H, K, A, np.concatenate(corners)
    q0 = np.zeros(8)
    H0, K0, A0, C0 = pts(q0)
    t0, s0 = K0 - H0, A0 - K0
    cf = C0 - A0                                       # all foot box corners relative to the ankle (x, z)
    # rotation sign: +0.1 hip pitch should move the knee backward
    _, K1, _, _ = pts(np.r_[0, 0.1, 0, 0, 0, 0, 0, 0])
    sign = -1.0 if (K1 - H0)[0] < t0[0] else 1.0       # clockwise for "leg back" when sign = -1 in the CCW convention
    return {'H0': H0, 't0': t0, 's0': s0, 'cf': cf, 'sign': sign, 'pts': pts}


def rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c], -1)


def fk_np(M, hp, kn, an):
    sg = M['sign']
    K = M['H0'] + rot(M['t0'], sg * hp)[None] if np.ndim(hp) == 0 else M['H0'] + rot(np.broadcast_to(M['t0'], (len(hp), 2)), sg * hp)
    a1 = sg * (hp + kn)
    A = K + rot(np.broadcast_to(M['s0'], K.shape), a1)
    a2 = sg * (hp + kn + an)
    C = A[:, None, :] + rot(np.broadcast_to(M['cf'], (len(hp),) + M['cf'].shape), a2[:, None])
    return K, A, C


def main():
    import torch
    v = float(sys.argv[sys.argv.index('--v') + 1]) if '--v' in sys.argv else 0.30
    env = X.make_env()
    # 1. stance: A3 re-timed at constant speed (raw, no limiting)
    os.environ['V120_CV_MODE'] = 'raw'
    R = json.loads((HERE / 'results' / 'expert_v120_A3_exact_form.json').read_text())
    Q3 = np.asarray(R['q'], float)[:, 1:4]
    duty0 = float(R['duty'])
    half = NB // 2
    n_st0 = int(round(duty0 * NB))
    rows, C, lean, g0 = X.human_cycle()
    ik = X.LegIK(env, lean)
    xs = []
    for i in range(n_st0):
        ik.set(np.r_[0, Q3[i], 0, 0, 0, 0])
        xs.append(-(ik.d.xpos[env.foot_bodies[0]] - ik.d.xpos[env.root]) @ ik.fwd)
    xs = np.array(xs)
    dx = np.maximum(np.diff(np.r_[xs, xs[-1] + (xs[-1] - xs[-2])]), 1e-5)
    t_f = 2.0 * X.V0_MAX / 9.81
    n_fl0 = half - n_st0
    dt_half = np.r_[dx / v, np.full(n_fl0, t_f / max(n_fl0, 1))]
    dt = np.r_[dt_half, dt_half]
    T = float(dt.sum())
    duty = float(dt[:n_st0].sum()) / T
    tb = np.concatenate([[0.0], np.cumsum(dt)])
    tc = 0.5 * (tb[:-1] + tb[1:])
    tn = (np.arange(NB) + 0.5) / NB * T
    Q = np.stack([np.interp(tn, tc, Q3[:, j], period=T) for j in range(3)], 1)      # A3 poses at constant body speed
    n_st = int(round(duty * NB))
    dtb = T / NB
    # 2. planar model, checked against MuJoCo
    M = planar_model(env, ik)
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(20):
        q = np.r_[0, rng.uniform(-0.8, 0.4), rng.uniform(0.0, 1.2), rng.uniform(-0.3, 0.3)]
        H, K, A, Cm = M['pts'](np.r_[q, 0, 0, 0, 0])
        Kp, Ap, Cp = fk_np(M, np.array([q[1]]), np.array([q[2]]), np.array([q[3]]))
        errs.append(max(np.abs(Kp[0] - K).max(), np.abs(Ap[0] - A).max(), np.abs(Cp[0].min(0)[1] - Cm[:, 1].min())))
    print(f'planar model vs MuJoCo: max error {1000 * max(errs):.2f} mm (sign {M["sign"]})', flush=True)
    # 3. floor height relative to the hip while the OTHER leg stands: its lowest corner (fixed stance curves)
    _, _, Cst = fk_np(M, Q[:, 0], Q[:, 1], Q[:, 2])
    low_st = Cst[:, :, 1].min(1)                                   # lowest corner z rel hip, left leg, all bins
    floor = np.full(NB, np.nan)
    for i in range(NB):
        j = (i - half) % NB                                        # the right leg = left curve half a cycle earlier
        if j < n_st:
            floor[i] = low_st[j]
    # 4. swing optimisation (left leg, bins n_st .. NB-1, wrapping to touchdown at bin 0)
    n_sw = NB - n_st
    tau = (np.arange(n_sw) + 0.5) / n_sw
    Tsw = n_sw * dtb
    q_to, q_td = Q[n_st - 1], Q[0]
    qd_to = (Q[n_st - 1] - Q[n_st - 2]) / dtb * Tsw                # per unit tau
    qd_td = (Q[1] - Q[0]) / dtb * Tsw
    h00, h10, h01, h11 = 2 * tau ** 3 - 3 * tau ** 2 + 1, tau ** 3 - 2 * tau ** 2 + tau, -2 * tau ** 3 + 3 * tau ** 2, tau ** 3 - tau ** 2
    base = (h00[:, None] * q_to + h10[:, None] * qd_to + h01[:, None] * q_td + h11[:, None] * qd_td)
    Bk = np.stack([tau * (1 - tau) * np.sin((k + 1) * math.pi * tau) for k in range(K_BASIS)], 1)    # n_sw x K
    target = Q[n_st:]
    lo, hi = env.joint_lo[1:4].copy(), env.joint_hi[1:4].copy()
    hi[1] = KNEE_HI
    fl = floor[n_st:]
    has_floor = np.isfinite(fl)
    tt = lambda a: torch.tensor(a, dtype=torch.float64)            # noqa: E731
    base_t, Bk_t, target_t = tt(base), tt(Bk), tt(target)
    # least-squares start: basis fit of (target - base)
    c0 = np.linalg.lstsq(Bk, target - base, rcond=None)[0]
    cvar = torch.tensor(c0, dtype=torch.float64, requires_grad=True)
    H0, t0, s0, cf, sg = tt(M['H0']), tt(M['t0']), tt(M['s0']), tt(M['cf']), M['sign']
    fl_t = tt(np.nan_to_num(fl, nan=0.0))
    hf_t = tt(has_floor.astype(float))
    lo_t, hi_t = tt(lo), tt(hi)

    def rot_t(vv, a):
        c, s = torch.cos(a), torch.sin(a)
        return torch.stack([vv[..., 0] * c - vv[..., 1] * s, vv[..., 0] * s + vv[..., 1] * c], -1)

    def curves(cv):
        return base_t + Bk_t @ cv

    def losses(cv):
        q = curves(cv)
        hp, kn, an = q[:, 0], q[:, 1], q[:, 2]
        Kp = H0 + rot_t(t0.expand(len(hp), 2), sg * hp)
        Ap = Kp + rot_t(s0.expand(len(hp), 2), sg * (hp + kn))
        Cp = Ap[:, None, :] + rot_t(cf.expand(len(hp), cf.shape[0], 2), sg * (hp + kn + an)[:, None])
        low = Cp[:, :, 1].min(1).values
        h = low - fl_t                                             # height of the swing foot's lowest point above the floor
        clear = (torch.relu(CLEAR - h) ** 2 * hf_t).sum()
        qe = torch.cat([q, tt(Q[:1])], 0)
        qs = torch.cat([tt(Q[n_st - 1:n_st]), qe], 0)
        qd = (qs[1:] - qs[:-1]) / dtb
        speed = (torch.relu(qd.abs() - V_MAX) ** 2).sum()
        lim = (torch.relu(q - hi_t) ** 2 + torch.relu(lo_t - q) ** 2).sum()
        pose = ((q - target_t) ** 2).mean()
        rough = ((qs[2:] - 2 * qs[1:-1] + qs[:-2]) ** 2).sum() / dtb ** 2 * 1e-6
        return pose, clear, speed, lim, rough, h, qd
    opt = torch.optim.Adam([cvar], lr=0.02)
    for it in range(4000):
        opt.zero_grad()
        pose, clear, speed, lim, rough, h, qd = losses(cvar)
        L = pose + 3e5 * clear + 2.0 * speed + 1e3 * lim + rough
        L.backward()
        opt.step()
        if it % 500 == 0 or it == 3999:
            print(f'it {it}: pose rms {math.degrees(math.sqrt(float(pose))):.1f} deg, min clearance {1000 * float(h[torch.tensor(has_floor)].min()):.1f} mm, '
                  f'peak joint speed {float(qd.abs().max()):.2f} rad/s', flush=True)
    q_sw = curves(cvar).detach().numpy()
    HP = np.r_[Q[:n_st, 0], q_sw[:, 0]]
    KN = np.r_[Q[:n_st, 1], q_sw[:, 1]]
    AN = np.r_[Q[:n_st, 2], q_sw[:, 2]]
    # stance speed check (the fixed part)
    res = X.body_path(env, ik, HP, KN, AN, T, duty, 'A6_optimised', {'v_target_mps': v, 'knee_limit_deg': 85.0, 'clearance_m': CLEAR,
                                                                     'v_max_design': V_MAX, 'method': 'A3 stance at constant speed + optimised swing'},
                      v_flight=v)
    phb = (np.arange(NB) + 0.5) / NB
    tw = np.where(phb >= duty, (phb - duty) / (1.0 - duty), -1.0)
    sz = np.asarray(res['sole_z'])[:, 0]
    res['swing_clearance_min_mm'] = float(1000 * sz[(tw >= 0.08) & (tw <= 0.95)].min())
    VX = np.asarray(res['root_vx'])
    res['body_speed_min_max_mps'] = [float(VX.min()), float(VX.max())]
    QD = np.abs(np.asarray(res['qd']))
    res['peak_joint_speed_by_joint'] = {n_: float(QD[:, j].max()) for n_, j in (('hip', 1), ('knee', 2), ('ankle', 3))}
    print('A6', json.dumps({k: (round(x_, 4) if isinstance(x_, float) else x_) for k, x_ in res.items() if not isinstance(x_, (list, dict))}))
    print('   body speed', [round(a, 3) for a in res['body_speed_min_max_mps']], 'peaks', {k: round(x_, 2) for k, x_ in res['peak_joint_speed_by_joint'].items()},
          'ranges', {k: [round(a) for a in x_] for k, x_ in res['robot_range_deg'].items()})
    (HERE / 'results' / 'expert_v120_A6_optimised.json').write_text(json.dumps(res, default=float))


if __name__ == '__main__':
    main()
