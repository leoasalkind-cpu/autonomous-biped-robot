#!/usr/bin/env python3
"""V120 RUNNING EXPERT (SIMULATION ONLY), 12-17. User 12-16 ~23:50: "create an expert which runs exactly in the form seen here
(experiments/example_images/Screenshot 2026-12-16 at 10.03.42 AM.png, Muybridge's running man) and the new model need to copy the exact motion
as closely as possible (including the jumps)".

The expert is a KINEMATIC reference (a motion, not a physics policy): one full running cycle of BlueBot's 8 joints + its body path.
  1. Keypoints (shoulder, hip, knee, ankle, toe; image pixels, y down) read by hand from the 8 frames (6x zoom with a 1 px grid).
     Muybridge's cameras fire at equal intervals: row 2 = toe-off, flight, touchdown, early stance; row 1 = flight, touchdown, early
     stance, mid-stance. With the interval D: flight = 2 D, stance = 4 D, step = 6 D -> flight 1/3 of each step, duty factor 1/3.
     Each frame gives BOTH legs: the leading leg (late swing -> touchdown -> stance) and the trailing leg (toe-off -> swing), which is the
     same leg half a cycle later -> 16 samples of one leg's cycle. Phase 0 = touchdown of that leg.
  2. Per sample: thigh angle from vertical, knee flexion, ankle dorsiflexion (sole calibrated on the foot-flat frames), trunk lean.
     A periodic Fourier series (3 harmonics) through the samples = the human cycle.
  3. Retarget to BlueBot: hip pitch = -(thigh + trunk lean) (positive swings the leg back), knee = flexion, ankle = -dorsiflexion; hip roll 0.
     BlueBot's joint ranges are smaller than a man's: knee <= 67.7 deg (swing knee 100-120 deg in the photo) and ankle +-20 deg (photo ~+-30)
     -> those two are compressed smoothly near their limits (below the knee bend of 43 deg / ankle 13 deg nothing changes).
  4. Tempo: the photo's human tempo scaled to this leg length would need ~2x the servo speed. The cycle period T is set so the fastest
     joint moves at most 4.5 rad/s (servos: 5.5-5.9 rad/s unloaded; 0.09 rad per 20 ms tick, under the Pi's 0.12 rad step stop).
  5. Body path (MuJoCo forward kinematics on BlueBot): during a stance the stance foot stays where it landed and its sole touches the
     floor; during the flight the body follows a ballistic arc (gravity) from take-off to the next touchdown - the jumps.
Writes results/expert_v120.json (phase-binned table used by the student env) and results/expert_v120_fit.png.
    expert_v120.py"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEED = HERE.parent
sys.path.insert(0, str(SPEED))
os.environ.setdefault('SPEED_RUNS', str(SPEED / 'v111_20261216' / 'runs'))

# ---------------------------------------------------------------- 1. keypoints (screenshot pixels, x right = running direction, y down)
# per frame: shoulder S, hip H, lead leg (K, A, T), trail leg (K, A, T); u = time in camera intervals after the trailing leg's toe-off
FRAMES = {
    1: dict(u=1, S=(52, 26), H=(48, 51), lead=((70, 60), (67, 88), (79, 92)), trail=((32, 72), (14, 79), (8, 83))),
    2: dict(u=2, S=(151, 25), H=(148, 51), lead=((170, 65), (177, 90), (186, 94)), trail=((135, 74), (113, 69), (104, 67))),
    3: dict(u=3, S=(254, 26), H=(251, 51), lead=((266, 72), (265, 94), (273, 97)), trail=((247, 79), (224, 64), (216, 62))),
    4: dict(u=4, S=(353, 30), H=(350, 52), lead=((366, 73), (353, 94), (361, 97)), trail=((349, 71), (336, 62), (330, 64))),
    5: dict(u=0, S=(53, 155), H=(50, 178), lead=((75, 190), (61, 213), (66, 218)), trail=((34, 199), (22, 215), (16, 222))),
    6: dict(u=1, S=(153, 155), H=(149, 180), lead=((174, 193), (180, 217), (190, 222)), trail=((126, 200), (110, 212), (104, 218))),
    7: dict(u=2, S=(256, 157), H=(251, 183), lead=((277, 198), (284, 218), (293, 222)), trail=((242, 202), (221, 200), (210, 205))),
    8: dict(u=3, S=(356, 157), H=(352, 181), lead=((373, 200), (372, 219), (378, 222)), trail=((345, 204), (324, 193), (317, 196))),
}
FOOT_FLAT = [(3, 'lead'), (4, 'lead'), (8, 'lead')]     # stance feet flat on the floor: calibrate the ankle -> toe line
U_STEP, U_TD = 6.0, 2.0                                    # step = 6 intervals, touchdown 2 intervals after toe-off
DUTY = (U_STEP - U_TD) / (2 * U_STEP)                      # 1/3 of the cycle on the ground per foot
V_MAX = 4.5                                                # rad/s, fastest joint
NB = 400                                                   # phase bins of the table


def _ang(p, q):
    """angle of the vector p -> q from straight DOWN, positive = q ahead (larger x) of p, degrees"""
    return math.degrees(math.atan2(q[0] - p[0], q[1] - p[1]))


def samples():
    g0 = np.mean([math.degrees(math.atan2(FRAMES[f][s][2][1] - FRAMES[f][s][1][1], FRAMES[f][s][2][0] - FRAMES[f][s][1][0]))
                  for f, s in FOOT_FLAT])          # ankle -> toe line below horizontal on a flat foot
    rows = []
    for f, F in FRAMES.items():
        lean = math.degrees(math.atan2(F['S'][0] - F['H'][0], F['H'][1] - F['S'][1]))
        for side in ('lead', 'trail'):
            K, A, T = F[side]
            th = _ang(F['H'], K)                       # thigh from vertical (+ = knee ahead of hip)
            sh = _ang(K, A)                            # shank from vertical
            knee = th - sh                             # flexion
            beta = math.degrees(math.atan2(T[1] - A[1], T[0] - A[0])) - g0   # sole pitch, toe-down positive
            dorsi = (-sh - beta + 180.0) % 360.0 - 180.0   # feet pointing backward wrap around +-180
            dorsi = float(np.clip(dorsi, -40.0, 35.0))      # human running range (the robot ankle is +-20 anyway)
            u = F['u'] if side == 'lead' else F['u'] + U_STEP       # the trailing leg is the same leg one step later
            ph = ((u - U_TD) / (2 * U_STEP)) % 1.0
            rows.append(dict(frame=f, side=side, phase=ph, thigh=th, knee=knee, dorsi=dorsi, lean=lean))
    return rows, g0


def fourier_fit(ph, y, k=3, ridge=1e-3):
    X = [np.ones_like(ph)]
    for i in range(1, k + 1):
        X += [np.cos(2 * np.pi * i * ph), np.sin(2 * np.pi * i * ph)]
    X = np.stack(X, 1)
    c = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ y)
    return c


def fourier_eval(c, ph, d=0):
    k = (len(c) - 1) // 2
    y = np.full_like(ph, c[0] if d == 0 else 0.0, dtype=float)
    for i in range(1, k + 1):
        w = 2 * np.pi * i
        a, b = c[2 * i - 1], c[2 * i]
        if d == 0:
            y = y + a * np.cos(w * ph) + b * np.sin(w * ph)
        else:
            y = y + w * (-a * np.sin(w * ph) + b * np.cos(w * ph))
    return y


def soft_hi(x, a, b):
    """identity up to a, then approaches b smoothly (tanh)"""
    x = np.asarray(x, float)
    return np.where(x <= a, x, a + (b - a) * np.tanh((x - a) / (b - a)))


def soft_band(x, lo, hi, m):
    """identity inside [lo + m, hi - m], approaches lo / hi smoothly"""
    x = np.asarray(x, float)
    y = soft_hi(x, hi - m, hi)
    return -soft_hi(-y, -(lo + m), -lo)


SIGMA = 0.045                                              # kernel width (phase)


def kernel_curve(ph_s, y_s, ph, sigma=SIGMA):
    """periodic Gaussian kernel regression (bounded by the samples: no overshoot), on the grid ph"""
    d = (ph[:, None] - ph_s[None, :] + 0.5) % 1.0 - 0.5
    w = np.exp(-0.5 * (d / sigma) ** 2)
    return (w * y_s[None, :]).sum(1) / w.sum(1)


def _pchip(x, y, xq):
    """Fritsch-Carlson monotone cubic Hermite interpolation (x increasing)"""
    h = np.diff(x)
    dl = np.diff(y) / h
    m = np.zeros_like(y)
    for k in range(1, len(x) - 1):
        if dl[k - 1] * dl[k] > 0:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / dl[k - 1] + w2 / dl[k])
    m[0], m[-1] = dl[0], dl[-1]
    i = np.clip(np.searchsorted(x, xq) - 1, 0, len(x) - 2)
    t = (xq - x[i]) / h[i]
    h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    return h00 * y[i] + h10 * h[i] * m[i] + h01 * y[i + 1] + h11 * h[i] * m[i + 1]


def pchip_cycle(ph_s, y_s, ph, smooth=0.015):
    """periodic shape-preserving cubic (PCHIP) through the per-phase means (samples at the same phase averaged), then a light
    circular Gaussian smoothing (continuous speed); moves between frames spread over the whole gap, no overshoot"""
    u = np.unique(np.round(ph_s, 4))
    mval = np.array([np.mean(y_s[np.abs(np.round(ph_s, 4) - x) < 1e-6]) for x in u])
    xx = np.concatenate([u - 1.0, u, u + 1.0])
    yy = np.concatenate([mval, mval, mval])
    y = _pchip(xx, yy, ph)
    if smooth > 0:
        d = (ph[:, None] - ph[None, :] + 0.5) % 1.0 - 0.5
        w = np.exp(-0.5 * (d / smooth) ** 2)
        y = (w @ y) / w.sum(1)
    return y


def human_cycle():
    rows, g0 = samples()
    ph_s = np.array([r['phase'] for r in rows])
    grid = (np.arange(NB) + 0.5) / NB
    C = {k: pchip_cycle(ph_s, np.radians([r[k] for r in rows]), grid) for k in ('thigh', 'knee', 'dorsi')}
    lean = math.radians(float(np.mean([r['lean'] for r in rows])))
    return rows, C, lean, g0


def robot_cycle(C, lean, lim, knee_mode='prop'):
    """lim: (lo[8], hi[8]) training limits; returns per-phase functions for one leg (hip pitch, knee, ankle) on a fine grid"""
    lo, hi = lim
    ph = (np.arange(NB) + 0.5) / NB
    hp = -(C['thigh'] + lean)
    # knee / ankle PROPORTIONAL into BlueBot's smaller ranges (the photo's 121 deg swing knee -> 64.7 deg; stance knee keeps its share)
    if knee_mode == 'soft':          # 12-17 feedback: the photo's bend unchanged up to 50 deg, then saturating to the limit (back knee high)
        kn = soft_hi(np.maximum(C['knee'], 0.0), math.radians(50.0), hi[2] - 0.05)
    else:
        kn = np.maximum(C['knee'], 0.0) * (hi[2] - 0.05) / max(float(C['knee'].max()), 1e-6)
    kn = np.maximum(kn, lo[2] + 0.02)
    a_ = -C['dorsi']
    an = np.where(a_ >= 0, a_ * (hi[3] - 0.02) / max(float(a_.max()), 1e-6), a_ * (-(lo[3] + 0.02)) / max(float(-a_.min()), 1e-6))
    hp = soft_band(hp, lo[1] + 0.05, hi[1] - 0.05, math.radians(6.0))
    return ph, hp, kn, an



def leg_q(hp, kn, an, i):
    return np.array([0.0, hp[i], kn[i], an[i]])


V0_MAX = 0.20                                              # m/s, robot take-off speed per running step (sim two-leg max jump 0.26)
T_ROBOT = 0.50                                             # s, robot expert cycle (4 steps/s; the walkers: 0.51 s, 3.9 steps/s)


def _body_from_robot():
    from blue_bot_rl import robot as R
    return R.BODY_FROM_ROBOT


def make_env():
    import speed as V                                   # noqa: F401  (paths for the robot env)
    import common132  # noqa: F401
    import common13  # noqa: F401
    from blue_bot_rl.v2.env_robust import BlueBotRobustEnv
    e = BlueBotRobustEnv(V.cfg_d('v113'))
    e.reset(seed=1)
    return e


def warp(duty_new, duty_old=DUTY):
    """B-phase -> photo phase: stance [0, duty_new] -> [0, duty_old], swing [duty_new, 1] -> [duty_old, 1]"""
    phb = (np.arange(NB) + 0.5) / NB
    return np.where(phb < duty_new, phb / duty_new * duty_old, duty_old + (phb - duty_new) / (1 - duty_new) * (1 - duty_old))


def interp_cycle(y, ph_new):
    grid = (np.arange(NB) + 0.5) / NB
    return np.interp(ph_new % 1.0, grid, y, period=1.0)


def build(env, name, scale, T=None, duty=DUTY, verbose=True, flat_stance=False, center='mean'):
    """one expert: joint excursions x `scale` around the photo cycle's mean pose, period T (None: from V_MAX), duty factor `duty`
    (stance share per foot; the flight per step = (0.5 - duty) T)."""
    import mujoco
    e = env
    lo, hi = e.joint_lo.copy(), e.joint_hi.copy()
    rows, C, lean, g0 = human_cycle()
    ph, hp0, kn0, an0 = robot_cycle(C, lean, (lo, hi))
    pw = warp(duty)
    hp, kn, an = (interp_cycle(y, pw) for y in (hp0, kn0, an0))
    def dphase(y):
        return (np.roll(y, -1) - np.roll(y, 1)) / (2.0 / NB)
    if scale == 'per_joint':                                   # each joint: min(1, V_MAX T / its own peak speed per unit phase)
        scales = [min(1.0, V_MAX * T / np.abs(dphase(y)).max()) for y in (hp, kn, an)]
        if flat_stance:
            scales[2] = scales[1]                              # swing ankle moves with the knee
    else:
        scales = [float(scale)] * 3
    if center == 'mid':                    # mid-stance pose = BlueBot's standing crouch (foot under the hip), deviations scaled
        im = int(round(0.5 * duty * NB))
        th_home = -float(e.home_joint[1])                      # thigh 12 deg forward of the torso at home
        c_h = -(th_home + lean)                                # same thigh angle in the world with the torso leaning `lean`
        hp = c_h + scales[0] * (hp - hp[im])
        kn = float(e.home_joint[2]) + scales[1] * (kn - kn[im])
        an = an.mean() + scales[2] * (an - an.mean())
    else:
        hp, kn, an = (y.mean() + sc * (y - y.mean()) for y, sc in zip((hp, kn, an), scales))
    kn = np.clip(kn, lo[2] + 0.02, hi[2] - 0.05)
    hp = np.clip(hp, lo[1] + 0.05, hi[1] - 0.05)
    if flat_stance:                       # stance: ankle keeps the sole flat on the floor (thigh_world - knee), push-off / landing blended
        phb = (np.arange(NB) + 0.5) / NB
        flat = np.clip((-hp - lean) - kn, lo[3] + 0.02, hi[3] - 0.02)
        def smooth01(x):
            x = np.clip(x, 0.0, 1.0)
            return x * x * (3 - 2 * x)
        w = np.where(phb <= duty, 1.0, smooth01((duty + 0.10 - phb) / 0.10))           # flat through toe-off, then the photo's swing ankle
        w = np.maximum(w, smooth01((phb - (1.0 - 0.12)) / 0.12))                         # land flat
        an = w * flat + (1 - w) * an
        gd = (phb[:, None] - phb[None, :] + 0.5) % 1.0 - 0.5
        for sg in (0.01, 0.02, 0.03, 0.045, 0.06, 0.08):          # smooth the ankle until it is within the servo speed
            if np.abs(dphase(an)).max() / T <= V_MAX:
                break
            wk = np.exp(-0.5 * (gd / sg) ** 2)
            an = (wk @ an) / wk.sum(1)
    peak = max(np.abs(dphase(y)).max() for y in (hp, kn, an))
    if T is None:
        T = math.ceil(peak / V_MAX / 0.04) * 0.04
    half = NB // 2
    Q = np.zeros((NB, 8))
    for i in range(NB):
        Q[i, 0:4] = leg_q(hp, kn, an, i)
        Q[i, 4:8] = leg_q(hp, kn, an, (i + half) % NB)
    QD = np.stack([dphase(Q[:, j]) for j in range(8)], 1) / T
    m = e.model
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, e.home_key)
    base_quat = d.qpos[3:7].copy()
    AX = [np.array([0.0, 1.0, 0.0])]

    def set_pose(q8, z=0.3, pitch=0.0):
        d.qpos[:] = 0.0
        d.qpos[0:3] = [0.0, 0.0, z]
        qp = np.empty(4)
        ax = AX[0] / np.linalg.norm(AX[0])
        mujoco.mju_mulQuat(qp, np.concatenate([[math.cos(pitch / 2)], math.sin(pitch / 2) * ax]), base_quat)
        d.qpos[3:7] = qp
        d.qpos[e.qpos_idx] = q8
        mujoco.mj_kinematics(m, d)
    set_pose(e.home_joint)
    fwd = (d.xmat[e.root].reshape(3, 3) @ _body_from_robot())[:, 0]
    AX[0] = np.cross([0.0, 0.0, 1.0], fwd)
    set_pose(e.home_joint, pitch=0.2)
    up = (d.xmat[e.root].reshape(3, 3) @ _body_from_robot())[:, 2]
    sgn = 1.0 if float(up @ fwd) > 0 else -1.0
    pitch = sgn * lean
    fwd2 = np.array([fwd[0], fwd[1], 0.0]) / max(np.linalg.norm(fwd[:2]), 1e-9)
    lat = np.cross([0.0, 0.0, 1.0], fwd2)

    S = []
    for i in range(NB):
        set_pose(Q[i], pitch=pitch)
        sl = []
        for leg in (0, 1):
            pts = []
            for g in e.foot_geoms[leg]:
                c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
                pts.append(d.geom_xpos[g] + (c * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T)
            pts = np.concatenate(pts)
            sl.append((pts[np.argmin(pts[:, 2])].copy(), d.xpos[e.foot_bodies[leg]].copy()))
        S.append((sl, d.xpos[e.root].copy()))
    FEET = np.array([[[(S[i][0][leg][1] - S[i][1]) @ fwd2, (S[i][0][leg][1] - S[i][1]) @ lat, (S[i][0][leg][1] - S[i][1])[2]]
                      for leg in (0, 1)] for i in range(NB)])
    i_to0 = int(round(duty * NB))
    n_st, n_fl = i_to0, half - i_to0
    dt_b = T / NB
    xs, zs = [], []
    anchor = S[0][0][0][1] @ fwd2
    for i in range(n_st):
        sl, root = S[i]
        xs.append(anchor - sl[0][1] @ fwd2 + root @ fwd2)
        zs.append(root[2] - sl[0][0][2])
    xL, zL = np.array(xs) - xs[0], np.array(zs)
    t_fl = n_fl * dt_b
    v_to = (xL[-1] - xL[-2]) / dt_b
    v_td = (xL[1] - xL[0]) / dt_b
    v_fl = 0.5 * (v_to + v_td)
    step = xL[-1] + v_fl * (t_fl + dt_b)
    z_to, z_td = zL[-1], zL[0]
    g = 9.81
    v0 = (z_td - z_to) / (t_fl + dt_b) + 0.5 * g * (t_fl + dt_b)
    X, Z = np.zeros(NB), np.zeros(NB)
    stance = np.zeros((NB, 2), int)
    for k in range(n_st):
        X[k], Z[k] = xL[k], zL[k]
        X[half + k], Z[half + k] = xL[k] + step, zL[k]
        stance[k, 0] = stance[half + k, 1] = 1
    for k in range(n_fl):
        tt = (k + 1) * dt_b
        X[n_st + k] = xL[-1] + v_fl * tt
        if flight == 'low':                 # 12-17 feedback: low arc (the photo's hip height barely changes), not a ballistic jump
            u_ = tt / t_fl
            Z[n_st + k] = z_to + (z_td - z_to) * u_ + 0.001 * apex_mm * 4.0 * u_ * (1.0 - u_)
        else:
            Z[n_st + k] = z_to + v0 * tt - 0.5 * g * tt * tt
        X[half + n_st + k] = X[n_st + k] + step
        Z[half + n_st + k] = Z[n_st + k]
    cyc = 2.0 * step
    Xe = np.concatenate([[X[-1] - cyc], X, [X[0] + cyc]])
    VX = (Xe[2:] - Xe[:-2]) / (2 * dt_b)
    Ze = np.concatenate([[Z[-1]], Z, [Z[0]]])
    VZ = (Ze[2:] - Ze[:-2]) / (2 * dt_b)
    SOLEZ = np.array([[S[i][0][leg][0][2] - S[i][1][2] + Z[i] for leg in (0, 1)] for i in range(NB)])
    apex = 1000 * (Z[n_st:half].max() - max(z_to, z_td)) if n_fl > 0 else 0.0
    res = {
        'name': name, 'scale': scales, 'bins': NB, 'period_s': T, 'duty': duty, 'flight_s_per_step': t_fl, 'stance_s': n_st * dt_b,
        'speed_mps': cyc / T, 'step_m': step, 'cadence_steps_per_s': 2.0 / T, 'lean_deg': math.degrees(lean), 'pitch_rad': pitch,
        'apex_rise_mm': apex, 'takeoff_vz_mps': v0, 'peak_joint_speed_rad_s': float(np.abs(QD).max()), 'peak_joint_step_rad_per_tick':
        float(np.abs(QD).max()) * 0.02, 'v_max_design': V_MAX, 'joint_names': list(e.spec_robot.physical),
        'q': Q.tolist(), 'qd': QD.tolist(), 'root_x': X.tolist(), 'root_z': Z.tolist(), 'root_vx': VX.tolist(), 'root_vz': VZ.tolist(),
        'feet_rel': FEET.tolist(), 'sole_z': SOLEZ.tolist(), 'stance': stance.tolist(),
        'robot_range_deg': {k: [float(np.degrees(y).min()), float(np.degrees(y).max())] for k, y in (('hip_pitch', hp), ('knee', kn), ('ankle', an))},
        'curves_deg': {'hip_pitch': np.degrees(hp).tolist(), 'knee': np.degrees(kn).tolist(), 'ankle': np.degrees(an).tolist()},
    }
    if verbose:
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if not isinstance(v, (list, dict))}))
        print('   robot range deg', {k: [round(a, 1) for a in v] for k, v in res['robot_range_deg'].items()})
    return res, (rows, C, lean, ph, hp0, kn0, an0)


def plot(resA, resB, parts, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows, C, lean, ph, hp0, kn0, an0 = parts
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.8))
    for j, (k, lab) in enumerate((('thigh', 'thigh from vertical (+ forward)'), ('knee', 'knee flexion'), ('dorsi', 'ankle dorsiflexion'))):
        a = ax[0, j]
        for side, mk in (('lead', 'o'), ('trail', 's')):
            rr = [r for r in rows if r['side'] == side]
            a.scatter([r['phase'] for r in rr], [r[k] for r in rr], marker=mk, label=f'photo, {"leading" if side == "lead" else "trailing"} leg', zorder=3)
            for r in rr:
                a.annotate(str(r['frame']), (r['phase'], r[k]), fontsize=7, xytext=(3, 3), textcoords='offset points')
        a.plot(ph, np.degrees(C[k]), 'k-', lw=1.5, label='smoothed cycle')
        a.axvspan(0, DUTY, color='0.9', zorder=0)
        a.set_title(f'Muybridge runner: {lab} (deg)', fontsize=10); a.set_xlabel('phase (0 = touchdown; grey = foot on the ground)', fontsize=8)
        a.legend(fontsize=7)
    for j, (k, lab) in enumerate((('hip_pitch', 'hip pitch (+ = leg back)'), ('knee', 'knee flexion'), ('ankle', 'ankle (- = toes up)'))):
        a = ax[1, j]
        a.plot(ph, resA['curves_deg'][k], 'C1-', lw=1.8, label=f"expert A exact form ({resA['period_s']:.2f} s cycle)")
        a.plot(ph, resB['curves_deg'][k], 'C0-', lw=2.2, label=f"expert {'C physical' if 'C_' in resB['name'] else 'B robot-sized'} ({resB['period_s']:.2f} s cycle)")
        a.axvspan(0, resB['duty'], color='0.9', zorder=0)
        a.set_title(f'BlueBot: {lab} (deg)', fontsize=10); a.set_xlabel('phase (grey = expert B foot on the ground)', fontsize=8)
        a.legend(fontsize=7)
    fig.suptitle(f"A exact form: {resA['cadence_steps_per_s']:.1f} steps/s, {100 * resA['speed_mps']:.0f} cm/s, flight {1000 * resA['flight_s_per_step']:.0f} ms, "
                 f"low flight arc +{resA['apex_rise_mm']:.0f} mm   |   "
                 f"{'C physical' if 'C_' in resB['name'] else 'B robot-sized'}: {resB['cadence_steps_per_s']:.1f} steps/s, {100 * resB['speed_mps']:.0f} cm/s, flight {1000 * resB['flight_s_per_step']:.0f} ms, "
                 f"jump +{resB['apex_rise_mm']:.1f} mm (take-off {resB['takeoff_vz_mps']:.2f} m/s)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)




# ---------------------------------------------------------------- B by FOOT-PATH retargeting (12-17 01:45)
# Scaling joint angles one by one breaks the leg geometry (the stance thigh never passes vertical -> the body rises 27 mm in stance and
# the "flight" becomes a drop). Instead: the photo's ankle path relative to the hip (in leg lengths) is scaled about its mid-stance
# point and placed under BlueBot's hip at its standing crouch; hip pitch + knee come from inverse kinematics on the MuJoCo model; the
# stance ankle keeps the sole flat, the swing ankle follows the photo (proportional), blended at push-off / landing.

def human_foot_path():
    """ankle relative to hip per phase, in leg lengths: x forward, z up (photo y down)"""
    rows = []
    Ls = []
    for f, F in FRAMES.items():
        for side in ('lead', 'trail'):
            K, A, _T = F[side]
            Ls.append(math.dist(F['H'], K) + math.dist(K, A))
    L = float(np.mean(Ls))
    for f, F in FRAMES.items():
        for side in ('lead', 'trail'):
            K, A, _T = F[side]
            u = F['u'] if side == 'lead' else F['u'] + U_STEP
            ph = ((u - U_TD) / (2 * U_STEP)) % 1.0
            rows.append((ph, (A[0] - F['H'][0]) / L, -(A[1] - F['H'][1]) / L))
    ph_s = np.array([r[0] for r in rows])
    grid = (np.arange(NB) + 0.5) / NB
    x = pchip_cycle(ph_s, np.array([r[1] for r in rows]), grid)
    z = pchip_cycle(ph_s, np.array([r[2] for r in rows]), grid)
    return grid, x, z, L, rows


class LegIK:
    def __init__(self, e, lean_rad):
        import mujoco
        self.mj = mujoco
        self.e, self.m = e, e.model
        self.d = mujoco.MjData(self.m)
        mujoco.mj_resetDataKeyframe(self.m, self.d, e.home_key)
        self.base_quat = self.d.qpos[3:7].copy()
        self.jid = e.joint_ids
        self.set(e.home_joint, 0.0)
        self.fwd = (self.d.xmat[e.root].reshape(3, 3) @ _body_from_robot())[:, 0]
        self.fwd = np.array([self.fwd[0], self.fwd[1], 0.0]) / np.linalg.norm(self.fwd[:2])
        self.ax = np.cross([0.0, 0.0, 1.0], self.fwd)
        self.set(e.home_joint, 0.2)
        up = (self.d.xmat[e.root].reshape(3, 3) @ _body_from_robot())[:, 2]
        self.pitch = (1.0 if float(up @ self.fwd) > 0 else -1.0) * lean_rad
        self.foot_geom = min(e.foot_geoms[0], key=lambda g: self.m.geom_size[g][2])      # thin sole box of the left foot

    def set(self, q8, pitch=None):
        mj, d = self.mj, self.d
        p = self.pitch if pitch is None else pitch
        d.qpos[:] = 0.0
        d.qpos[2] = 0.3
        qp = np.empty(4)
        mj.mju_mulQuat(qp, np.concatenate([[math.cos(p / 2)], math.sin(p / 2) * (self.ax if hasattr(self, 'ax') else np.array([0, 1.0, 0]))]), self.base_quat)
        d.qpos[3:7] = qp
        d.qpos[self.e.qpos_idx] = q8
        mj.mj_kinematics(self.m, d)

    def ankle_rel(self, q8):
        self.set(q8)
        v = self.d.xanchor[self.jid[3]] - self.d.xanchor[self.jid[1]]
        return np.array([v @ self.fwd, v[2]])

    def sole_pitch(self, q8):
        self.set(q8)
        R = self.d.geom_xmat[self.foot_geom].reshape(3, 3)
        a = R[:, int(np.argmax(self.m.geom_size[self.foot_geom][:2]))]      # the sole's long axis
        a = a if a @ self.fwd > 0 else -a
        return math.atan2(a[2], a @ self.fwd)                                 # + = toes up

    def solve(self, target, q0):
        q = q0.copy()
        for _ in range(30):
            r = self.ankle_rel(q) - target
            if np.abs(r).max() < 2e-5:
                break
            J = np.zeros((2, 2))
            for k, j in enumerate((1, 2)):
                dq = q.copy(); dq[j] += 1e-4
                J[:, k] = (self.ankle_rel(dq) - self.ankle_rel(q)) / 1e-4
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
            q[1] += float(np.clip(step[0], -0.2, 0.2)); q[2] += float(np.clip(step[1], -0.2, 0.2))
            q[2] = float(np.clip(q[2], 0.02, getattr(self, 'knee_hi', self.e.joint_hi[2]) - 0.05))
            q[1] = float(np.clip(q[1], self.e.joint_lo[1] + 0.05, self.e.joint_hi[1] - 0.05))
        return q, float(np.abs(self.ankle_rel(q) - target).max())

    def flat_ankle(self, q):
        q = q.copy()
        for _ in range(8):
            p0 = self.sole_pitch(q)
            if abs(p0) < 1e-4:
                break
            dq = q.copy(); dq[3] += 1e-3
            g = (self.sole_pitch(dq) - p0) / 1e-3
            q[3] -= p0 / g
        return float(q[3])


def build_ik(env, name, s, T, duty, verbose=True, sz=None):
    sz = s if sz is None else sz
    e = env
    lo, hi = e.joint_lo, e.joint_hi
    rows, C, lean, g0 = human_cycle()
    ph, hp0, kn0, an0 = robot_cycle(C, lean, (lo, hi))
    grid, hx, hz, Lh, frows = human_foot_path()
    pw = warp(duty)
    hx, hz = interp_cycle(hx, pw), interp_cycle(hz, pw)
    an_sw = interp_cycle(an0, pw)
    ik = LegIK(e, lean)
    q_home = e.home_joint.copy()
    c = ik.ankle_rel(np.concatenate([q_home[:4], q_home[4:]]))             # robot ankle under the hip at its standing crouch
    Lr = abs(c[1]) / 0.84 * 0.5 + 0.5 * (ik.ankle_rel(np.zeros(8))[1] * -1.0)   # ~ robot leg length (hip -> ankle, straight)
    imid = int(round(0.5 * duty * NB))
    tgt = np.stack([c[0] + s * (hx - hx[imid]) * Lr, c[1] + sz * (hz - hz[imid]) * Lr], 1)
    q = q_home[:4].copy(); q8 = q_home.copy()
    HP, KN, AF, err = np.zeros(NB), np.zeros(NB), np.zeros(NB), 0.0
    for it in range(2):                                                    # second pass starts from the wrapped solution
        for i in range(NB):
            q8[:4] = q
            sol, er = ik.solve(tgt[i], q8)
            q = sol[:4].copy()
            HP[i], KN[i] = sol[1], sol[2]
            AF[i] = ik.flat_ankle(sol)
            err = max(err, er) if it == 1 else err
    phb = (np.arange(NB) + 0.5) / NB

    def smooth01(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3 - 2 * x)
    w = smooth01(phb / (0.15 * duty)) * smooth01((duty - phb) / (0.3 * duty))
    w = np.maximum(w, smooth01((phb - (1.0 - 0.12)) / 0.12))
    sw = AF.mean() + s * (an_sw - an_sw.mean()) * 1.0
    AN = np.clip(w * AF + (1 - w) * sw, lo[3] + 0.02, hi[3] - 0.02)

    def dphase(y):
        return (np.roll(y, -1) - np.roll(y, 1)) / (2.0 / NB)
    gd = (phb[:, None] - phb[None, :] + 0.5) % 1.0 - 0.5
    for sg in (0.01, 0.02, 0.03, 0.045, 0.06, 0.08):
        if np.abs(dphase(AN)).max() / T <= V_MAX:
            break
        wk = np.exp(-0.5 * (gd / sg) ** 2)
        AN = (wk @ AN) / wk.sum(1)
    peak_hk = max(np.abs(dphase(HP)).max(), np.abs(dphase(KN)).max()) / T
    return HP, KN, AN, peak_hk, err, ik, tgt, (hx, hz, Lh, Lr, c)


def body_path(e, ik, HP, KN, AN, T, duty, name, extra, flight='ballistic', apex_mm=4.0, v_flight=None):
    """stance foot pinned + flat, ballistic flight; same output layout as build()"""
    half = NB // 2
    Q = np.zeros((NB, 8))
    for i in range(NB):
        Q[i, 0:4] = [0.0, HP[i], KN[i], AN[i]]
        j = (i + half) % NB
        Q[i, 4:8] = [0.0, HP[j], KN[j], AN[j]]

    def dphase(y):
        return (np.roll(y, -1) - np.roll(y, 1)) / (2.0 / NB)
    QD = np.stack([dphase(Q[:, j]) for j in range(8)], 1) / T
    m, d = ik.m, ik.d
    fwd2 = ik.fwd
    lat = np.cross([0.0, 0.0, 1.0], fwd2)
    S = []
    for i in range(NB):
        ik.set(Q[i])
        sl = []
        for leg in (0, 1):
            pts = []
            for g in e.foot_geoms[leg]:
                cc = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
                pts.append(d.geom_xpos[g] + (cc * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T)
            pts = np.concatenate(pts)
            sl.append((pts[np.argmin(pts[:, 2])].copy(), d.xpos[e.foot_bodies[leg]].copy()))
        S.append((sl, d.xpos[e.root].copy()))
    FEET = np.array([[[(S[i][0][leg][1] - S[i][1]) @ fwd2, (S[i][0][leg][1] - S[i][1]) @ lat, (S[i][0][leg][1] - S[i][1])[2]]
                      for leg in (0, 1)] for i in range(NB)])
    i_to0 = int(round(duty * NB))
    n_st, n_fl = i_to0, half - i_to0
    dt_b = T / NB
    anchor = S[0][0][0][1] @ fwd2
    xL = np.array([anchor - S[i][0][0][1] @ fwd2 + S[i][1] @ fwd2 for i in range(n_st)])
    zL = np.array([S[i][1][2] - S[i][0][0][0][2] for i in range(n_st)])
    xL = xL - xL[0]
    t_fl = (n_fl + 1) * dt_b
    v_to = (xL[-1] - xL[-2]) / dt_b
    v_td = (xL[1] - xL[0]) / dt_b
    v_fl = 0.5 * (v_to + v_td) if v_flight is None else float(v_flight)
    step = xL[-1] + v_fl * t_fl
    z_to, z_td = zL[-1], zL[0]
    g = 9.81
    v0 = (z_td - z_to) / t_fl + 0.5 * g * t_fl
    X, Z = np.zeros(NB), np.zeros(NB)
    stance = np.zeros((NB, 2), int)
    for k in range(n_st):
        X[k], Z[k] = xL[k], zL[k]
        X[half + k], Z[half + k] = xL[k] + step, zL[k]
        stance[k, 0] = stance[half + k, 1] = 1
    for k in range(n_fl):
        tt = (k + 1) * dt_b
        X[n_st + k] = xL[-1] + v_fl * tt
        if flight == 'low':                 # 12-17 feedback: low arc (the photo's hip height barely changes), not a ballistic jump
            u_ = tt / t_fl
            Z[n_st + k] = z_to + (z_td - z_to) * u_ + 0.001 * apex_mm * 4.0 * u_ * (1.0 - u_)
        else:
            Z[n_st + k] = z_to + v0 * tt - 0.5 * g * tt * tt
        X[half + n_st + k] = X[n_st + k] + step
        Z[half + n_st + k] = Z[n_st + k]
    cyc = 2.0 * step
    Xe = np.concatenate([[X[-1] - cyc], X, [X[0] + cyc]])
    VX = (Xe[2:] - Xe[:-2]) / (2 * dt_b)
    Ze = np.concatenate([[Z[-1]], Z, [Z[0]]])
    VZ = (Ze[2:] - Ze[:-2]) / (2 * dt_b)
    SOLEZ = np.array([[S[i][0][leg][0][2] - S[i][1][2] + Z[i] for leg in (0, 1)] for i in range(NB)])
    apex = 1000 * (Z[n_st:half].max() - max(z_to, z_td)) if n_fl > 0 else 0.0
    res = {
        'name': name, 'bins': NB, 'period_s': T, 'duty': duty, 'flight_s_per_step': n_fl * dt_b, 'stance_s': n_st * dt_b,
        'speed_mps': cyc / T, 'step_m': step, 'cadence_steps_per_s': 2.0 / T, 'lean_deg': math.degrees(abs(ik.pitch)), 'pitch_rad': ik.pitch,
        'apex_rise_mm': apex, 'takeoff_vz_mps': v0 if flight != 'low' else None, 'flight_model': flight, 'z_td_mm': 1000 * z_td, 'z_to_mm': 1000 * z_to,
        'peak_joint_speed_rad_s': float(np.abs(QD).max()), 'peak_joint_step_rad_per_tick': float(np.abs(QD).max()) * 0.02,
        'v_max_design': V_MAX, 'joint_names': list(e.spec_robot.physical),
        'q': Q.tolist(), 'qd': QD.tolist(), 'root_x': X.tolist(), 'root_z': Z.tolist(), 'root_vx': VX.tolist(), 'root_vz': VZ.tolist(),
        'feet_rel': FEET.tolist(), 'sole_z': SOLEZ.tolist(), 'stance': stance.tolist(),
        'robot_range_deg': {k: [float(np.degrees(y).min()), float(np.degrees(y).max())] for k, y in (('hip_pitch', HP), ('knee', KN), ('ankle', AN))},
        'curves_deg': {'hip_pitch': np.degrees(HP).tolist(), 'knee': np.degrees(KN).tolist(), 'ankle': np.degrees(AN).tolist()},
    }
    res.update(extra)
    return res


def main_ik():
    env = make_env()
    resA, parts = build(env, 'A_exact_form', 1.0, T=None, duty=DUTY)
    t_f = 2.0 * V0_MAX / 9.81
    dutyB = 0.5 - t_f / T_ROBOT
    lo_s, hi_s = 0.05, 1.0
    for _ in range(12):                                                    # largest foot-path scale within the servo speed
        mid = 0.5 * (lo_s + hi_s)
        HP, KN, AN, pk, err, ik, tgt, info = build_ik(env, 'B', mid, T_ROBOT, dutyB, verbose=False)
        if pk <= V_MAX and err < 1e-3:
            lo_s = mid
        else:
            hi_s = mid
    HP, KN, AN, pk, err, ik, tgt, info = build_ik(env, 'B', lo_s, T_ROBOT, dutyB)
    resB = body_path(env, ik, HP, KN, AN, T_ROBOT, dutyB, 'B_robot_sized',
                     {'foot_path_scale': lo_s, 'ik_err_m': err, 'human_leg_px': info[2], 'robot_leg_m': info[3]})
    for r in (resA, resB):
        print(r['name'], json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, (list, dict))}))
        print('   robot range deg', {k: [round(a, 1) for a in v] for k, v in r['robot_range_deg'].items()})
    (HERE / 'results' / 'expert_v120_A_exact_form.json').write_text(json.dumps(resA, default=float))
    (HERE / 'results' / 'expert_v120_B_robot.json').write_text(json.dumps(resB, default=float))
    plot(resA, resB, parts, HERE / 'results' / 'expert_v120_fit.png')
    return resA, resB


def main():
    """A: the photo's joint curves in BlueBot's ranges at the servo-speed tempo (slow, huge jumps: shows the exact form, not physical).
    B: each joint keeps its photo curve shape with the largest swing the servos allow at a 0.5 s cycle, centred on BlueBot's standing
    crouch at mid-stance, foot flat through toe-off, 40 ms flight per step (take-off ~0, free fall ~8 mm). (The foot-path IK variant
    build_ik() gave at most ~11 cm/s; kept for reference.)"""
    env = make_env()
    resA, parts = build(env, 'A_exact_form', 1.0, T=None, duty=DUTY)
    t_f = 2.0 * V0_MAX / 9.81
    dutyB = 0.5 - t_f / T_ROBOT
    resB, _ = build(env, 'B_robot_sized', 'per_joint', T=T_ROBOT, duty=dutyB, flat_stance=True, center='mid')
    for r in (resA, resB):
        r['scale'] = [float(x) for x in r['scale']] if isinstance(r['scale'], list) else r['scale']
    (HERE / 'results' / 'expert_v120_A_exact_form.json').write_text(json.dumps(resA, default=float))
    (HERE / 'results' / 'expert_v120_B_robot.json').write_text(json.dumps(resB, default=float))
    plot(resA, resB, parts, HERE / 'results' / 'expert_v120_fit.png')
    return resA, resB



# ---------------------------------------------------------------- 12-17 ~01:10 user feedback on the expert video
# (1) "the back knee isn't raised enough", (2) "an unnatural vertical jump that should not be happening", (3) "make sure the feet are
# always above the floor so they don't hit it when moving the leg forward"; then "Expert A is more of what I am looking for, but we need to
# fix the motion so the policy actually learns how to run in reality". -> knee 'soft' mapping, swing clearance >= CLEAR_M enforced,
# A plays with a low flight arc, and C = A's form made physical: amplitude x s around A's mid-stance pose, cycle T_C, servo <= V_MAX_C,
# ballistic flight from a take-off the robot can make (V0_MAX), flat stance foot.
CLEAR_M = 0.010
V_MAX_C = 5.0
T_C = 1.0


def _smooth_c(y, sg):
    phb = (np.arange(NB) + 0.5) / NB
    d = (phb[:, None] - phb[None, :] + 0.5) % 1.0 - 0.5
    w = np.exp(-0.5 * (d / sg) ** 2)
    return (w @ y) / w.sum(1)


def build_c(env, name, s, T, duty, flight='ballistic', apex_mm=4.0, flat=True, vmax=V_MAX_C, clear=CLEAR_M, verbose=True, knee_hi_deg=None):
    e = env
    lo, hi = e.joint_lo.copy(), e.joint_hi.copy()
    if knee_hi_deg is not None:                          # 12-17 user: 'increase the knee limit so the leg can curl in' (simulation only)
        hi[2] = hi[6] = math.radians(knee_hi_deg)
    rows, C, lean, g0 = human_cycle()
    ph, hp0, kn0, an0 = robot_cycle(C, lean, (lo, hi), knee_mode='soft')
    pw = warp(duty)
    hp, kn, an = (interp_cycle(y, pw) for y in (hp0, kn0, an0))
    phb = (np.arange(NB) + 0.5) / NB
    im = int(round(0.5 * duty * NB))
    if s < 1.0:
        hp, kn, an = (y[im] + s * (y - y[im]) for y in (hp, kn, an))
    kn = np.clip(kn, lo[2] + 0.02, hi[2] - 0.05)
    hp = np.clip(hp, lo[1] + 0.05, hi[1] - 0.05)

    def smooth01(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3 - 2 * x)
    if flat:                                       # stance foot flat on the floor (thigh_world - knee), blended at push-off / landing
        flat_a = (-hp - lean) - kn
        w = np.where(phb <= duty, 1.0, smooth01((duty + 0.10 - phb) / 0.10))
        w = np.maximum(w, smooth01((phb - (1.0 - 0.12)) / 0.12))
        an = w * flat_a + (1 - w) * an
    an = np.clip(an, lo[3] + 0.02, hi[3] - 0.02)
    ik = LegIK(e, lean)
    tau = np.where(phb >= duty, (phb - duty) / (1.0 - duty), -1.0)
    swing = (tau >= 0.10) & (tau <= 0.88)          # mid-swing only (lift-off and landing are allowed to touch)
    w_sw = np.clip(np.minimum((tau - 0.0) / 0.10, (1.0 - tau) / 0.12), 0.0, 1.0)
    res = None
    for it in range(40):                           # swing foot >= `clear` above the floor: more knee bend + toes up + some hip flexion
        res = body_path(e, ik, hp, kn, an, T, duty, name, {}, flight=flight, apex_mm=apex_mm)
        sz = np.asarray(res['sole_z'])[:, 0]
        dfc = np.where(swing, np.maximum(0.0, clear - sz), 0.0)
        if dfc.max() < 5e-4:
            break
        dk = _smooth_c(dfc / 0.09 * 0.35, 0.03) * w_sw
        kn = np.clip(kn + dk, lo[2] + 0.02, hi[2] - 0.05)
        an = np.clip(an - dk, lo[3] + 0.02, hi[3] - 0.02)
        hp = np.clip(hp - 0.5 * dk, lo[1] + 0.05, hi[1] - 0.05)

    def dphase(y):
        return (np.roll(y, -1) - np.roll(y, 1)) / (2.0 / NB)
    for sg in (0.01, 0.015, 0.02, 0.03):           # joint speeds within the servo cap (smoothing, not shrinking)
        if max(np.abs(dphase(y)).max() for y in (hp, kn, an)) / T <= vmax * 1.02:
            break
        hp, kn, an = (_smooth_c(y, sg) for y in (hp, kn, an))
    res = body_path(e, ik, hp, kn, an, T, duty, name, {'scale': s, 'knee_mode': 'soft', 'clearance_m': clear, 'v_max_design': vmax},
                    flight=flight, apex_mm=apex_mm)
    sz = np.asarray(res['sole_z'])[:, 0]
    res['swing_clearance_min_mm'] = float(1000 * sz[swing].min())
    res['knee_limit_deg'] = math.degrees(hi[2])
    if verbose:
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if not isinstance(v, (list, dict))}))
        print('   robot range deg', {k: [round(a, 1) for a in v] for k, v in res['robot_range_deg'].items()})
    return res, (rows, C, lean, ph, hp0, kn0, an0)


def peak_per_phase(env, duty, s):
    """peak joint speed per unit phase of build_c's curves at scale s (to pick T or s from the servo cap)"""
    r, _ = build_c(env, 'probe', s, 1.0, duty, verbose=False)
    return r['peak_joint_speed_rad_s']                 # T = 1.0 -> rad per unit phase


def main_c():
    env = make_env()
    # A v2: the exact form (soft knee, clearance, low flight arc), servo-speed tempo
    dA = DUTY
    pA = peak_per_phase(env, dA, 1.0)
    TA = math.ceil(pA / V_MAX / 0.04) * 0.04
    resA, parts = build_c(env, 'A_exact_form', 1.0, TA, dA, flight='low', apex_mm=4.0, flat=False, vmax=V_MAX)
    # C: A's form made physical
    t_f = 2.0 * V0_MAX / 9.81
    dC = 0.5 - t_f / T_C
    lo_s, hi_s = 0.1, 1.0
    for _ in range(10):
        mid = 0.5 * (lo_s + hi_s)
        if peak_per_phase(env, dC, mid) / T_C <= V_MAX_C:
            lo_s = mid
        else:
            hi_s = mid
    resC, _ = build_c(env, 'C_physical', lo_s, T_C, dC, flight='ballistic')
    (HERE / 'results' / 'expert_v120_A_exact_form.json').write_text(json.dumps(resA, default=float))
    (HERE / 'results' / 'expert_v120_C_physical.json').write_text(json.dumps(resC, default=float))
    plot(resA, resC, parts, HERE / 'results' / 'expert_v120_fit.png')
    return resA, resC



# ---------------------------------------------------------------- 12-17 ~01:25 FOOT-PATH TEACHER (A's look, physical by construction)
# The photo's ankle loop relative to the hip (in leg lengths) defines the form: stance = the foot sliding straight back along the floor
# (TD +0.52 S ahead, TO -0.48 S behind, a small mid-stance dip), swing = the photo's loop (back and UP - the heel kick / raised back knee -
# then forward and down), kept >= CLEAR_M above the floor until just before touchdown (the man's late-swing foot skims the ground while he
# is airborne; on the robot it would scrape). The swing is traversed at an even pace along its path (the photo's uneven timing put
# the fastest joint far over the servo speed). BlueBot's hip pitch + knee from inverse kinematics on its own leg; ankle: sole flat in
# stance, toes slightly up in late swing, the photo's dropped foot in the heel kick (within the ankle range). Stance: the hip moves
# forward at constant speed (no bobbing); flight: a ballistic hop between steps with the take-off speed the robot can make.

def photo_loop():
    g, x, z, L, rows = human_foot_path()
    i_to = int(round(DUTY * NB))
    xtd, xto, zl = x[0], x[i_to], 0.5 * (z[0] + z[i_to])
    return g, x, z, xtd, xto, zl, i_to


def foot_loop(S, k, duty, Lr, c, clear):
    """robot ankle target relative to the hip per B-phase bin (x forward, z up), metres"""
    g, xh, zh, xtd, xto, zl, i_to = photo_loop()
    St = xtd - xto                                            # photo stride, leg lengths
    phb = (np.arange(NB) + 0.5) / NB
    n_st = int(round(duty * NB))
    P = np.zeros((NB, 2))
    # stance: straight line from TD to TO at constant speed, photo's mid-stance dip scaled with the stride
    dip_h = float(np.max(zl - zh[:i_to]))
    for i in range(n_st):
        u = (i + 0.5) / n_st
        xr = c[0] + S * ((xtd - xto) * (1 - u) + 0.0) / St - S * (xtd - 0.5 * (xtd + xto)) / St * 0.0
        xr = c[0] + S * (0.5 + (xtd - 0.5 * (xtd + xto)) / St - 0.5) + S * (-u)          # TD ahead by xtd share, moving back at constant speed
        P[i] = [xr, c[1] - (S / (St * Lr)) * dip_h * Lr * math.sin(math.pi * u)]
    # swing: the photo's loop resampled by arc length (even pace), shape scaled: x -> stride, lift above the stance line x k
    sw = np.arange(i_to, NB)
    xs = (xh[sw] - xto) / St                                  # 0 at TO .. 1 at TD (negative while the heel kicks back)
    lift = (zh[sw] - zl) * Lr                                 # metres above the stance line at full scale
    pts = np.stack([xs, lift], 1)
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.stack([xs * S, lift * k], 1), axis=0), axis=1))]
    seg /= max(seg[-1], 1e-9)
    n_sw = NB - n_st
    tau = (np.arange(n_sw) + 0.5) / n_sw
    xi = np.interp(tau, seg, xs)
    li = np.interp(tau, seg, lift) * k
    ramp = np.clip(np.minimum(tau / 0.12, (1 - tau) / 0.10), 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    li = np.maximum(li, clear * ramp)                          # never below the clearance floor except at lift-off / landing
    x_to_r = P[n_st - 1, 0] - S / n_st
    for j in range(n_sw):
        P[n_st + j] = [x_to_r + xi[j] * S, c[1] + li[j]]
    return P


def build_fp(env, name, S, k, T, duty, clear=CLEAR_M, vmax=V_MAX_C, verbose=True, smooth=0.012):
    e = env
    lo, hi = e.joint_lo.copy(), e.joint_hi.copy()
    rows, C, lean, g0 = human_cycle()
    ik = LegIK(e, lean)
    q_home = e.home_joint.copy()
    c = ik.ankle_rel(q_home)
    Lr = -ik.ankle_rel(np.zeros(8))[1]
    P = foot_loop(S, k, duty, Lr, c, clear)
    q = q_home.copy()
    HP, KN, AF, err = np.zeros(NB), np.zeros(NB), np.zeros(NB), 0.0
    for it in range(2):
        for i in range(NB):
            sol, er = ik.solve(P[i], q)
            q = sol.copy()
            HP[i], KN[i] = sol[1], sol[2]
            AF[i] = ik.flat_ankle(sol)
            if it == 1:
                err = max(err, er)
    phb = (np.arange(NB) + 0.5) / NB
    n_st = int(round(duty * NB))

    def smooth01(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3 - 2 * x)
    # ankle: flat in stance; swing: the photo's dropped foot early (within range), flat + toes up 6 deg before landing
    rows_, C_, lean_, g0_ = rows, C, lean, g0
    _, _, _, an_ph = robot_cycle(C, lean, (lo, hi), knee_mode='soft')
    an_sw = interp_cycle(an_ph, warp(duty))
    w_st = np.where(phb < duty, 1.0, 0.0)
    w_land = smooth01((phb - (1.0 - 0.25)) / 0.18)
    w_lift = np.where(phb >= duty, smooth01((phb - duty) / 0.08), 0.0)
    an = np.where(phb < duty, AF, (1 - w_land) * ((1 - w_lift) * AF + w_lift * an_sw) + w_land * (AF - math.radians(6.0)))
    an = np.clip(an, lo[3] + 0.02, hi[3] - 0.02)
    HP, KN, an = (_smooth_c(y, smooth) for y in (HP, KN, an))
    res = body_path(e, ik, HP, KN, an, T, duty, name, {'stride_m': S, 'heel_kick_scale': k, 'clearance_m': clear, 'ik_err_m': err,
                                                     'robot_leg_m': Lr, 'v_max_design': vmax, 'method': 'foot path from the photo + IK'})
    sz = np.asarray(res['sole_z'])[:, 0]
    res['swing_clearance_min_mm'] = float(1000 * sz[phb >= duty + 0.03].min()) if (phb >= duty + 0.03).any() else None
    if verbose:
        print(name, json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in res.items() if not isinstance(v, (list, dict))}))
        print('   robot range deg', {k_: [round(a, 1) for a in v] for k_, v in res['robot_range_deg'].items()})
    return res, (rows, C, lean, (np.arange(NB) + 0.5) / NB, None, None, None)


def max_stride(env, k, T, duty, vmax):
    lo_, hi_ = 0.02, 0.30
    best = None
    for _ in range(11):
        mid = 0.5 * (lo_ + hi_)
        r, _ = build_fp(env, 'probe', mid, k, T, duty, vmax=vmax, verbose=False)
        ok = r['peak_joint_speed_rad_s'] <= vmax and r['ik_err_m'] < 2e-3
        if ok:
            lo_, best = mid, r
        else:
            hi_ = mid
    return lo_, best


def main_fp():
    env = make_env()
    out = {}
    t_f = 2.0 * V0_MAX / 9.81
    for T in (0.5, 0.6, 0.7, 0.8):
        for k in (0.5, 0.75, 1.0):
            d_ = 0.5 - t_f / T
            S_, r = max_stride(env, k, T, d_, V_MAX_C)
            if r is None:
                print(f'T {T} k {k}: no feasible stride'); continue
            out[(T, k)] = (S_, r)
            print(f"T {T:.1f} heel-kick x{k:.2f}: stride {1000 * S_:.0f} mm, speed {100 * r['speed_mps']:.1f} cm/s, knee {r['robot_range_deg']['knee']}, "
                  f"hip {r['robot_range_deg']['hip_pitch']}, clearance {r['swing_clearance_min_mm']:.1f} mm, apex {r['apex_rise_mm']:.1f} mm", flush=True)
    return out



# ---------------------------------------------------------------- 12-17 ~01:40 ROBOT-NATIVE teacher in A's style (build_rn)
# BlueBot's feet are ~65 % of its leg length and its ankle only lifts the toes 20 deg: when the knee kicks up behind, the shank tilts back
# and the foot hangs toes-down; a dangling foot hits the floor even with the knee up (the man's foot is small). So:
#   stance: inverse kinematics along a straight floor line (constant forward speed, leg never straight: knee >= 15 deg at TD / TO),
#           sole flat;
#   swing: joint space - hip follows the photo's thigh shape between its take-off and touchdown angles, knee follows the photo's knee
#          shape (the back-knee raise) up to K_PEAK, toes lifted as far as the ankle allows, blended at take-off / landing;
#   clearance: wherever the swing foot's lowest point is < CLEAR_M above the floor, more hip flexion + knee bend (iterated).
def build_rn(env, name, S, kpeak_deg, T, duty, clear=CLEAR_M, vmax=V_MAX_C, verbose=True, knee_min_deg=15.0, kmid_deg=50.0, knee_hi_deg=None):
    e = env
    lo, hi = e.joint_lo.copy(), e.joint_hi.copy()
    if knee_hi_deg is not None:                          # 12-17 user: 'increase the knee limit so the leg can curl in' (simulation only)
        hi[2] = hi[6] = math.radians(knee_hi_deg)
    rows, C, lean, g0 = human_cycle()
    ik = LegIK(e, lean)
    q_home = e.home_joint.copy()
    c = ik.ankle_rel(q_home)
    Lr = -ik.ankle_rel(np.zeros(8))[1]
    phb = (np.arange(NB) + 0.5) / NB
    n_st = int(round(duty * NB))
    reach = Lr * math.cos(math.radians(knee_min_deg) / 2)
    zl = -Lr * math.cos(math.radians(kmid_deg) / 2)          # running crouch: knee ~kmid at mid-stance (the photo's bent stance knee)
    S = min(S, 2.0 * math.sqrt(max(reach ** 2 - zl ** 2, 1e-8)) / 1.04)
    c = np.array([0.0, zl])                                   # stance centred under the hip
    q = q_home.copy()
    HP, KN, AN = np.zeros(NB), np.zeros(NB), np.zeros(NB)
    for it in range(2):
        for i in range(n_st):
            u = (i + 0.5) / n_st
            tgt = np.array([c[0] + 0.52 * S - S * u, zl])
            sol, er = ik.solve(tgt, q)
            q = sol.copy()
            HP[i], KN[i] = sol[1], sol[2]
            AN[i] = ik.flat_ankle(sol)
    # swing in joint space, shapes from the photo (thigh, knee) over the photo's swing (phase 1/3 .. 1)
    n_sw = NB - n_st
    tau = (np.arange(n_sw) + 0.5) / n_sw
    ph_photo = DUTY + tau * (1.0 - DUTY)
    th = np.interp(ph_photo, phb, C['thigh'])                 # photo thigh angle (rad, + forward)
    kn_h = np.interp(ph_photo, phb, C['knee'])
    hp_to, hp_td = HP[n_st - 1], HP[0]
    kn_to, kn_td = KN[n_st - 1], KN[0]
    th0, th1 = th[0], th[-1]
    hp_sw = hp_to + (hp_td - hp_to) * (th - th0) / (th1 - th0)    # same shape, mapped to this robot's take-off / touchdown hip
    base = kn_to + (kn_td - kn_to) * tau
    bump = (kn_h - (kn_h[0] + (kn_h[-1] - kn_h[0]) * tau))
    bump = bump / max(bump.max(), 1e-6)
    kn_sw = base + np.maximum(bump, 0) * (math.radians(kpeak_deg) - base[int(np.argmax(bump))])
    def smooth01(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3 - 2 * x)
    toes_up = lo[3] + 0.03
    wa = smooth01(tau / 0.15) * smooth01((1 - tau) / 0.2)
    an_sw = (1 - wa) * (AN[n_st - 1] + (AN[0] - AN[n_st - 1]) * tau) + wa * toes_up
    HP[n_st:], KN[n_st:], AN[n_st:] = hp_sw, kn_sw, an_sw
    KN = np.clip(KN, lo[2] + 0.02, hi[2] - 0.05); HP = np.clip(HP, lo[1] + 0.05, hi[1] - 0.05); AN = np.clip(AN, lo[3] + 0.02, hi[3] - 0.02)
    swing = phb >= duty
    res = None
    for it in range(30):
        res = body_path(e, ik, HP, KN, AN, T, duty, name, {})
        sz = np.asarray(res['sole_z'])[:, 0]
        dfc = np.where(swing, np.maximum(0.0, clear - sz), 0.0)
        if dfc.max() < 3e-4:
            break
        dd = _smooth_c(dfc, 0.025) / 0.09
        KN = np.clip(KN + 0.6 * dd, lo[2] + 0.02, hi[2] - 0.05)
        HP = np.clip(HP - 0.6 * dd, lo[1] + 0.05, hi[1] - 0.05)        # thigh forward
    HP, KN, AN = (_smooth_c(y, 0.01) for y in (HP, KN, AN))
    res = body_path(e, ik, HP, KN, AN, T, duty, name, {'stride_m': S, 'knee_peak_deg': kpeak_deg, 'clearance_m': clear, 'robot_leg_m': Lr,
                                                     'knee_mid_deg': kmid_deg, 'knee_limit_deg': math.degrees(hi[2]),
                                                     'v_max_design': vmax, 'method': 'robot-native: stance IK on the floor line, swing = photo shapes'})
    sz = np.asarray(res['sole_z'])[:, 0]
    res['swing_clearance_min_mm'] = float(1000 * sz[phb >= duty + 0.04].min())
    if verbose:
        print(name, json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in res.items() if not isinstance(v, (list, dict))}))
        print('   robot range deg', {k_: [round(a, 1) for a in v] for k_, v in res['robot_range_deg'].items()})
    return res, (rows, C, lean, phb, None, None, None)


def main_rn():
    env = make_env()
    t_f = 2.0 * V0_MAX / 9.81
    for T in (0.6, 0.8, 1.0):
        d_ = 0.5 - t_f / T
        for kp in (45.0, 55.0, 64.0):
            lo_, hi_, best = 0.02, 0.30, None
            for _ in range(10):
                mid = 0.5 * (lo_ + hi_)
                r, _ = build_rn(env, 'probe', mid, kp, T, d_, verbose=False)
                if r['peak_joint_speed_rad_s'] <= V_MAX_C * 1.03 and r['swing_clearance_min_mm'] >= 1000 * CLEAR_M - 2.0:
                    lo_, best = mid, r
                else:
                    hi_ = mid
            if best is None:
                print(f'T {T} knee peak {kp}: none', flush=True); continue
            print(f"T {T:.1f} knee peak {kp:.0f}: stride {1000 * lo_:.0f} mm  speed {100 * best['speed_mps']:.1f} cm/s  peak {best['peak_joint_speed_rad_s']:.2f} rad/s  "
                  f"clearance {best['swing_clearance_min_mm']:.1f} mm  hip {[round(a) for a in best['robot_range_deg']['hip_pitch']]} knee {[round(a) for a in best['robot_range_deg']['knee']]} "
                  f"ankle {[round(a) for a in best['robot_range_deg']['ankle']]}", flush=True)



def main_a2():
    """A2 = A's exact joint form + the user's fixes (knee limit 85 deg in sim, swing clearance, 40 ms physical flight), servo-speed tempo;
    C2 = the same at half the swing, 1.0 s cycle (closer to what a robot this size can balance)."""
    env = make_env()
    t_f = 2.0 * V0_MAX / 9.81
    out = {}
    for name, sc, T in (('A2_exact_form', 1.0, None), ('C2_half_swing', 0.5, 1.0)):
        Tp = T if T else 2.4
        for _ in range(4):                              # tempo from the servo cap (duty depends on T: iterate)
            d_ = 0.5 - t_f / Tp
            r, _ = build_c(env, 'probe', sc, 1.0, d_, flight='ballistic', knee_hi_deg=85.0, vmax=99.0, verbose=False)
            Tn = math.ceil(r['peak_joint_speed_rad_s'] / V_MAX_C / 0.02) * 0.02
            if T or abs(Tn - Tp) < 0.021:
                break
            Tp = Tn
        if T is None:
            T_ = Tp
        else:
            T_ = T
            # half swing at 1.0 s: shrink the swing further if the servo cap still needs it
            sc = min(sc, sc * V_MAX_C * T_ / max(r['peak_joint_speed_rad_s'], 1e-6) * 0.98) if r['peak_joint_speed_rad_s'] / T_ > V_MAX_C else sc
        d_ = 0.5 - t_f / T_
        res, parts = build_c(env, name, sc, T_, d_, flight='ballistic', knee_hi_deg=85.0)
        res['scale_used'] = sc
        out[name] = (res, parts)
        (HERE / 'results' / f'expert_v120_{name}.json').write_text(json.dumps(res, default=float))
    plot(out['A2_exact_form'][0], out['C2_half_swing'][0], out['A2_exact_form'][1], HERE / 'results' / 'expert_v120_fit.png')
    return out



# ---------------------------------------------------------------- 12-17 ~02:00 A3: A's exact pose sequence, RE-TIMED (build_tw)
# Replaying the photo with its frame timing keeps the frame gaps as near-instant leg swings -> the servo cap made the cycle 6 s. A3 keeps
# A's exact sequence of poses (soft knee to 85 deg in sim, swing clearance, flat stance foot) and re-times it: every bin gets the time
# its fastest joint needs at the servo cap, stance stretched so each step has exactly a 40 ms flight (the take-off the robot can make).
def build_tw(env, name, s=1.0, knee_hi_deg=85.0, vmax=V_MAX_C, verbose=True):
    e = env
    t_f = 2.0 * V0_MAX / 9.81
    # 1. A's curves + clearance at the photo timing (duty 1/3), nominal 2 s cycle for the clearance body path
    r0, parts = build_c(env, name + '_photo_timing', s, 2.0, DUTY, flight='low', apex_mm=2.0, knee_hi_deg=knee_hi_deg, vmax=99.0, verbose=False)
    Q = np.asarray(r0['q'], float)
    leg = Q[:, 1:4]                                          # left hip pitch, knee, ankle per photo-phase bin
    n_st = int(round(DUTY * NB))
    dq = np.abs(np.diff(np.vstack([leg, leg[:1]]), axis=0)).max(1)      # max joint travel per bin (rad)
    dt = np.maximum(dq / vmax, 1e-4)
    t_st, t_sw = float(dt[:n_st].sum()), float(dt[n_st:].sum())
    # 2. contact timing: flight per step = (swing - stance) / 2 = t_f -> stretch whichever side is short
    want_st = t_sw - 2 * t_f
    if t_st < want_st:
        dt[:n_st] *= want_st / t_st
    else:
        dt[n_st:] *= (t_st + 2 * t_f) / t_sw
    T = float(dt.sum())
    duty = float(dt[:n_st].sum()) / T
    # 3. resample onto a uniform time grid (NB bins)
    tb = np.concatenate([[0.0], np.cumsum(dt)])               # time at bin edges
    tc = 0.5 * (tb[:-1] + tb[1:])                             # time at the old bin centres
    tn = (np.arange(NB) + 0.5) / NB * T
    newleg = np.stack([np.interp(tn, tc, leg[:, j], period=T) for j in range(3)], 1)
    HP, KN, AN = newleg[:, 0], newleg[:, 1], newleg[:, 2]
    HP, KN, AN = (_smooth_c(y, 0.006) for y in (HP, KN, AN))
    rows, C, lean, g0 = human_cycle()
    ik = LegIK(e, lean)
    lo, hi = e.joint_lo.copy(), e.joint_hi.copy()
    hi[2] = hi[6] = math.radians(knee_hi_deg)
    phb = (np.arange(NB) + 0.5) / NB

    def smooth01(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3 - 2 * x)
    u_st = np.where(phb < duty, phb / duty, 0.0)
    w_td = np.where(phb < duty, 1.0 - u_st, smooth01((phb - (1.0 - 0.15)) / 0.15))   # 1 at touchdown, 0 at toe-off, ramps in late swing

    def z_gap(dl):
        r_ = body_path(e, ik, HP, np.clip(KN - dl * w_td, lo[2] + 0.02, hi[2] - 0.05), AN, T, duty, 'tmp', {})
        return r_['z_td_mm'] - r_['z_to_mm']
    a_, b_ = -0.2, 0.6                                       # 4. touchdown height = take-off height (straighter touchdown knee)
    ga = z_gap(a_)
    for _ in range(18):
        m_ = 0.5 * (a_ + b_)
        gm = z_gap(m_)
        if (gm < 0) == (ga < 0):
            a_, ga = m_, gm
        else:
            b_ = m_
    dl = 0.5 * (a_ + b_)
    dl = 0.0 if os.environ.get('V120_TD_FIX', '0') != '1' else dl   # 02:10: the touchdown-knee fix saturated and jerked: off for now
    KN = np.clip(KN - dl * w_td, lo[2] + 0.02, hi[2] - 0.05)
    tau = np.where(phb >= duty, (phb - duty) / (1.0 - duty), -1.0)
    swing = (tau >= 0.10) & (tau <= 0.88)
    w_sw = np.clip(np.minimum(tau / 0.10, (1.0 - tau) / 0.12), 0.0, 1.0)
    for it in range(60):                                     # 5. clearance on the FINAL timing
        r_ = body_path(e, ik, HP, KN, AN, T, duty, 'tmp', {})
        sz = np.asarray(r_['sole_z'])[:, 0]
        dfc = np.where(swing, np.maximum(0.0, CLEAR_M - sz), 0.0)
        if dfc.max() < 5e-4:
            break
        dk = _smooth_c(dfc / 0.09 * 0.35, 0.03) * w_sw
        KN = np.clip(KN + dk, lo[2] + 0.02, hi[2] - 0.05)
        AN = np.clip(AN - dk, lo[3] + 0.02, hi[3] - 0.02)
        HP = np.clip(HP - 0.5 * dk, lo[1] + 0.05, hi[1] - 0.05)
    def dphase(y):
        return (np.roll(y, -1) - np.roll(y, 1)) / (2.0 / NB)
    for sg in (0.004, 0.008, 0.012, 0.018, 0.025, 0.035, 0.05):   # 6. back within the servo speed (smooth the clearance edits)
        if max(np.abs(dphase(y)).max() for y in (HP, KN, AN)) / T <= vmax * 1.10:
            break
        HP, KN, AN = (_smooth_c(y, sg) for y in (HP, KN, AN))
    res = body_path(e, ik, HP, KN, AN, T, duty, name, {'td_knee_straighten_rad': dl, 'scale': s, 'knee_limit_deg': knee_hi_deg, 'v_max_design': vmax, 'clearance_m': CLEAR_M,
                                                     'method': "A's exact pose sequence (photo), re-timed to the servo cap, 40 ms flight"})
    phb = (np.arange(NB) + 0.5) / NB
    tau = np.where(phb >= duty, (phb - duty) / (1.0 - duty), -1.0)
    swing = (tau >= 0.10) & (tau <= 0.88)
    sz = np.asarray(res['sole_z'])[:, 0]
    res['swing_clearance_min_mm'] = float(1000 * sz[swing].min())
    if verbose:
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if not isinstance(v, (list, dict))}))
        print('   robot range deg', {k: [round(a, 1) for a in v] for k, v in res['robot_range_deg'].items()})
    return res, parts


def main_tw():
    env = make_env()
    out = {}
    for name, sc in (('A3_exact_form', 1.0), ('A3_half', 0.5)):
        r, parts = build_tw(env, name, sc)
        out[name] = (r, parts)
        (HERE / 'results' / f'expert_v120_{name}.json').write_text(json.dumps(r, default=float))
    plot(out['A3_exact_form'][0], out['A3_half'][0], out['A3_exact_form'][1], HERE / 'results' / 'expert_v120_fit.png')
    return out



# ---------------------------------------------------------------- 12-17 ~01:10 A4: CONSTANT forward speed (build_cv)
# User on the A3 2 m video: "fix this stopping after every end of a step cycle, it should be a continuous motion at a constant speed of
# 30 cm/s". A3 was timed by joint travel (servo cap), so slices where the swing leg moves a lot while the stance leg barely pushes became
# slow-motion moments for the body. A4 keeps A3's poses and re-times them by BODY travel: every stance slice gets the time its forward
# displacement needs at V_TARGET; each step's flight is 40 ms at the same speed. Joint speeds are reported (servos ~5.5-5.9 rad/s).
V_TARGET = 0.30


def build_cv(env, name, src='A3_exact_form', v=V_TARGET, verbose=True):
    e = env
    R = json.loads((HERE / 'results' / f'expert_v120_{src}.json').read_text())
    Q = np.asarray(R['q'], float)
    leg = Q[:, 1:4]
    duty0 = float(R['duty'])
    half = NB // 2
    n_st = int(round(duty0 * NB))
    rows, C, lean, g0 = human_cycle()
    ik = LegIK(e, lean)
    # body forward position during the left stance (foot pinned), per bin
    xs = []
    for i in range(n_st):
        ik.set(Q[i])
        xs.append(-(ik.d.xpos[e.foot_bodies[0]] - ik.d.xpos[e.root]) @ ik.fwd)
    xs = np.array(xs)
    dx = np.diff(np.r_[xs, xs[-1] + (xs[-1] - xs[-2])])
    dx = np.maximum(dx, 1e-5)
    t_f = 2.0 * V0_MAX / 9.81
    n_fl = half - n_st
    dt_half = np.r_[dx / v, np.full(n_fl, t_f / max(n_fl, 1))]
    dt = np.r_[dt_half, dt_half]                                # right stance = left stance half a cycle later (symmetric)
    T = float(dt.sum())
    duty = float(dt[:n_st].sum()) / T
    tb = np.concatenate([[0.0], np.cumsum(dt)])
    tc = 0.5 * (tb[:-1] + tb[1:])
    tn = (np.arange(NB) + 0.5) / NB * T
    newleg = np.stack([np.interp(tn, tc, leg[:, j], period=T) for j in range(3)], 1)
    HP, KN, AN = newleg[:, 0], newleg[:, 1], newleg[:, 2]
    HP, KN, AN = (_smooth_c(y, 0.004) for y in (HP, KN, AN))
    lo, hi = e.joint_lo.copy(), e.joint_hi.copy()
    hi[2] = hi[6] = math.radians(float(R.get('knee_limit_deg') or 67.7))
    dtb = T / NB

    def rate_limit(y, r):
        """periodic slew-rate limit (r rad/s): the forward pass on three copies, the middle one kept (lags fast moves instead of cutting
        their size); then a light smoothing"""
        z = np.r_[y, y, y]
        o = z.copy()
        for k in range(1, len(z)):
            o[k] = min(max(z[k], o[k - 1] - r * dtb), o[k - 1] + r * dtb)
        return _smooth_c(o[NB:2 * NB], 0.004)
    phb = (np.arange(NB) + 0.5) / NB
    tau = np.where(phb >= duty, (phb - duty) / (1.0 - duty), -1.0)
    sw = (tau >= 0.10) & (tau <= 0.88)
    w_sw = np.clip(np.minimum(tau / 0.10, (1.0 - tau) / 0.12), 0.0, 1.0)
    if os.environ.get('V120_CV_MODE', 'swing') == 'swing':
        # 01:35: limit joint speed INSIDE the swing only (stance untouched -> the body speed stays exactly constant): smooth each joint
        # in the swing interior with a growing kernel until it is within the servo speed; 15 ms blends at take-off / landing
        w_in = np.clip(np.minimum(tau / 0.004, (1.0 - tau) / 0.03), 0.0, 1.0)
        def dph(y):
            return (np.roll(y, -1) - np.roll(y, 1)) / (2.0 * dtb)
        for y_name in ('HP', 'KN', 'AN'):
            y = {'HP': HP, 'KN': KN, 'AN': AN}[y_name]
            for sg in (0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.1):
                if np.abs(dph(y)).max() <= V_MAX_C * 1.05:
                    break
                y = w_in * _smooth_c(y, sg) + (1 - w_in) * y
            if y_name == 'HP': HP = y
            elif y_name == 'KN': KN = y
            else: AN = y
        rate_limit = lambda y, r: y                          # noqa: E731  (no further global limiting)
    HP, KN, AN = (rate_limit(y, V_MAX_C) for y in (HP, KN, AN))
    for rnd in range(40):                                    # swing clearance, mostly by bringing the thigh forward (lifts the dangling
        r_ = body_path(e, ik, HP, KN, AN, T, duty, 'tmp', {}, v_flight=v)          # foot and turns its toes up), then the servo limit again
        sz = np.asarray(r_['sole_z'])[:, 0]
        dfc = np.where(sw, np.maximum(0.0, CLEAR_M - sz), 0.0)
        if dfc.max() < 1e-3:
            break
        dk = _smooth_c(dfc / 0.09 * 0.6, 0.04) * w_sw
        HP = np.clip(HP - dk, lo[1] + 0.05, hi[1] - 0.05)
        KN = np.clip(KN + 0.25 * dk, lo[2] + 0.02, hi[2] - 0.05)
        AN = np.clip(AN - dk, lo[3] + 0.02, hi[3] - 0.02)
        HP, KN, AN = (rate_limit(y, V_MAX_C) for y in (HP, KN, AN))
    if os.environ.get('V120_CV_MODE', 'swing') == 'swing':                 # final swing-only smoothing (after the clearance edits)
        for y_name in ('HP', 'KN', 'AN'):
            y = {'HP': HP, 'KN': KN, 'AN': AN}[y_name]
            for sg in (0.01, 0.02, 0.03, 0.045, 0.06):
                if np.abs((np.roll(y, -1) - np.roll(y, 1)) / (2.0 * dtb)).max() <= V_MAX_C * 1.05:
                    break
                y = w_in * _smooth_c(y, sg) + (1 - w_in) * y
            if y_name == 'HP': HP = y
            elif y_name == 'KN': KN = y
            else: AN = y
    res = body_path(e, ik, HP, KN, AN, T, duty, name, {'source': src, 'v_target_mps': v, 'knee_limit_deg': R.get('knee_limit_deg'),
                                                     'method': "A3's poses re-timed for constant forward body speed, joints rate-limited to the servo speed, swing clearance"}, v_flight=v)
    X = np.asarray(res['root_x']); VX = np.asarray(res['root_vx'])
    res['body_speed_min_max_mps'] = [float(VX.min()), float(VX.max())]
    res['swing_clearance_min_mm'] = float(1000 * np.asarray(res['sole_z'])[:, 0][sw].min())
    QD = np.abs(np.asarray(res['qd']))
    res['peak_joint_speed_by_joint'] = {n_: float(QD[:, j].max()) for n_, j in (('hip', 1), ('knee', 2), ('ankle', 3))}
    if verbose:
        print(name, json.dumps({k: (round(v_, 4) if isinstance(v_, float) else v_) for k, v_ in res.items() if not isinstance(v_, (list, dict))}))
        print('   body speed min/max m/s', [round(a, 3) for a in res['body_speed_min_max_mps']], ' peak joint speed', {k: round(v_, 2) for k, v_ in res['peak_joint_speed_by_joint'].items()})
        print('   robot range deg', {k: [round(a, 1) for a in v_] for k, v_ in res['robot_range_deg'].items()})
    return res



# ---------------------------------------------------------------- 12-17 ~01:25 A5: designed from the FOOT PATH at constant speed (build_v5)
# Patching joint angles after the fact kept breaking another constraint. A5 is built so each one holds by construction:
#   stance: the foot moves straight back along the floor at exactly V_TARGET in a running crouch (knee KMID at mid-stance)
#           -> constant body speed, no bobbing; sole flat;
#   flight: 40 ms per step at the same speed (the take-off the robot can make);
#   swing:  the photo's foot loop (heel up behind, then forward) at an even pace, lifted by however far the dangling toes hang below
#           the ankle so the foot's lowest point stays >= CLEAR_M above the floor; toes lifted as far as the ankle allows;
#   joints: inverse kinematics on BlueBot's leg; the heel-kick height is the largest that keeps every joint <= V_MAX_C.
def build_v5(env, name, v=V_TARGET, S=0.13, kick=1.0, kmid_deg=50.0, knee_hi_deg=85.0, verbose=True, iters=6):
    e = env
    lo, hi = e.joint_lo.copy(), e.joint_hi.copy()
    hi[2] = hi[6] = math.radians(knee_hi_deg)
    rows, C, lean, g0 = human_cycle()
    ik = LegIK(e, lean)
    ik.knee_hi = hi[2]
    Lr = -ik.ankle_rel(np.zeros(8))[1]
    t_f = 2.0 * V0_MAX / 9.81
    zl = -Lr * math.cos(math.radians(kmid_deg) / 2)
    reach = Lr * math.cos(math.radians(12.0) / 2)
    S = min(S, 2.0 * math.sqrt(max(reach ** 2 - zl ** 2, 1e-8)) / 1.04)
    t_st = S / v
    T = 2.0 * (t_st + t_f)
    duty = t_st / T
    n_st = int(round(duty * NB))
    n_sw = NB - n_st
    g, xh, zh, xtd, xto, zlh, i_to = photo_loop()
    St = xtd - xto
    sw = np.arange(i_to, NB)
    xs = (xh[sw] - xto) / St
    lift_h = np.maximum(zh[sw] - zlh, 0.0) * Lr
    a_td, a_to = 0.52 * S, -0.48 * S
    q = e.home_joint.copy()
    extra = np.zeros(n_sw)
    HP = np.zeros(NB); KN = np.zeros(NB); AN = np.zeros(NB)
    for it in range(iters):
        P = np.zeros((NB, 2))
        for i in range(n_st):
            u = (i + 0.5) / n_st
            P[i] = [a_td - S * u, zl]
        li = lift_h * kick
        seg = np.r_[0.0, np.cumsum(np.hypot(np.diff(xs * S), np.diff(li)))]
        seg /= max(seg[-1], 1e-9)
        tau = (np.arange(n_sw) + 0.5) / n_sw
        xi = np.interp(tau, seg, xs)
        lz = np.interp(tau, seg, li)
        ramp = np.clip(np.minimum(tau / 0.10, (1 - tau) / 0.10), 0, 1)
        ramp = ramp * ramp * (3 - 2 * ramp)
        lz = np.maximum(lz, (CLEAR_M + extra) * ramp)
        for j in range(n_sw):
            P[n_st + j] = [a_to + xi[j] * S, zl + lz[j]]
        ERR = np.zeros(NB)
        for i in range(NB):
            sol, er = ik.solve(P[i], q)
            q = sol.copy()
            HP[i], KN[i] = sol[1], sol[2]
            ERR[i] = er
            if i < n_st:
                AN[i] = float(np.clip(ik.flat_ankle(sol), lo[3] + 0.02, hi[3] - 0.02))
            else:
                AN[i] = lo[3] + 0.03                         # toes up as far as the ankle allows
        def smooth01(x):
            x = np.clip(x, 0.0, 1.0)
            return x * x * (3 - 2 * x)
        # blend the ankle at take-off / landing (from flat to toes-up and back)
        AN[n_st:] = (AN[n_st - 1] + (AN[0] - AN[n_st - 1]) * tau) * (1 - smooth01(np.minimum(tau / 0.12, (1 - tau) / 0.15))) + \
            (lo[3] + 0.03) * smooth01(np.minimum(tau / 0.12, (1 - tau) / 0.15))
        KN = np.clip(KN, lo[2] + 0.02, hi[2] - 0.05)
        HP_, KN_, AN_ = (_smooth_c(y, 0.006) for y in (HP, KN, AN))
        r_ = body_path(e, ik, HP_, KN_, AN_, T, duty, 'tmp', {}, v_flight=v)
        sz = np.asarray(r_['sole_z'])[:, 0][n_st:]
        need = np.maximum(0.0, CLEAR_M - sz) * ramp
        if need.max() < 1e-3:
            break
        extra = np.minimum(extra + _smooth_c(np.r_[np.zeros(n_st), need], 0.02)[n_st:] * 1.1, 0.04)
    HP, KN, AN = HP_, KN_, AN_
    res = body_path(e, ik, HP, KN, AN, T, duty, name, {'ik_err_max_mm': float(1000 * ERR.max()), 'v_target_mps': v, 'stride_m': S, 'heel_kick_scale': kick, 'knee_mid_deg': kmid_deg,
                                                     'knee_limit_deg': knee_hi_deg, 'clearance_m': CLEAR_M, 'v_max_design': V_MAX_C,
                                                     'method': 'foot path at constant speed (stance line) + photo swing loop + IK'}, v_flight=v)
    phb = (np.arange(NB) + 0.5) / NB
    tw = np.where(phb >= duty, (phb - duty) / (1.0 - duty), -1.0)
    res['swing_clearance_min_mm'] = float(1000 * np.asarray(res['sole_z'])[:, 0][(tw >= 0.10) & (tw <= 0.90)].min())
    VX = np.asarray(res['root_vx'])
    res['body_speed_min_max_mps'] = [float(VX.min()), float(VX.max())]
    QD = np.abs(np.asarray(res['qd']))
    res['peak_joint_speed_by_joint'] = {n_: float(QD[:, j].max()) for n_, j in (('hip', 1), ('knee', 2), ('ankle', 3))}
    if verbose:
        print(name, f"S {S:.3f} kick {kick:.2f} kmid {kmid_deg:.0f} ik_err {res['ik_err_max_mm']:.1f} mm: T {T:.3f} duty {duty:.3f} speed {100 * res['speed_mps']:.1f} cm/s body {[round(a, 3) for a in res['body_speed_min_max_mps']]} "
              f"clear {res['swing_clearance_min_mm']:.1f} mm peaks {({k: round(v_, 2) for k, v_ in res['peak_joint_speed_by_joint'].items()})} "
              f"ranges {({k: [round(a) for a in v_] for k, v_ in res['robot_range_deg'].items()})} zTD {res['z_td_mm']:.1f} zTO {res['z_to_mm']:.1f}", flush=True)
    return res


def main_v5():
    env = make_env()
    best = None
    for S in (0.09, 0.10, 0.12):
        for kick in (0.5, 0.35, 0.25, 0.15):
            r = build_v5(env, 'A5_probe', S=S, kick=kick, kmid_deg=34.0)
            ok = max(r['peak_joint_speed_by_joint'].values()) <= V_MAX_C * 1.1 and r['swing_clearance_min_mm'] >= 7.0
            if ok and (best is None or kick > best[1] or (kick == best[1] and S > best[0])):
                best = (S, kick, r)
                break
    return best


if __name__ == '__main__':
    if '--v1' in sys.argv:
        main()
    elif '--c' in sys.argv:
        main_c()
    elif '--fp' in sys.argv:
        main_fp()
    elif '--rn' in sys.argv:
        main_rn()
    elif '--a2' in sys.argv:
        main_a2()
    elif '--tw' in sys.argv:
        main_tw()
    elif '--cv' in sys.argv:
        r4 = build_cv(make_env(), 'A4_constant_speed')
        (HERE / 'results' / 'expert_v120_A4_constant_speed.json').write_text(json.dumps(r4, default=float))
    elif '--v5' in sys.argv:
        b = main_v5()
        print('BEST', None if b is None else (b[0], b[1]))
        if b is not None:
            r5 = b[2]; r5['name'] = 'A5_constant_speed'
            (HERE / 'results' / 'expert_v120_A5_constant_speed.json').write_text(json.dumps(r5, default=float))
    else:
        r4 = build_cv(make_env(), 'A4_constant_speed')
        (HERE / 'results' / 'expert_v120_A4_constant_speed.json').write_text(json.dumps(r4, default=float))
