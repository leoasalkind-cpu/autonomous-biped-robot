"""Per-log feature extraction for the hardware performance report (READ-ONLY on the walker logs).

One walker log (~/bluebot_walk_v13_ism330/logs/ppo_{floor,rehearsal,suspended}_*.json) -> one compact dict:
  meta       walker, family, date, mode, stop reason + category, walked seconds, ...
  comm       reads/tick, per-joint feedback Hz, feedback age, same-joint gap, inter-read intervals, bus summary
  timing     control-loop overruns / period / CPU (the Pi side, not the servo bus)
  act        per joint: response delay, amplitude gain, tracking RMS (powered runs only)
  power      Vin at rest (precheck, all 8 servos nearly simultaneous) and every fresh Vin sample while powered
  thermal    temperature start / max per servo
  phys       torso pitch / roll / gyro / angular acceleration, heading, tilt margin, kinematic swing lift
  within     tick-level tests inside the run (feedback age -> later motion; Vin samples vs gait phase)

Nothing is written next to the logs. Units: ms, deg, V, degC, rad/s unless the key says otherwise.
Joint order everywhere = the walker's PHYSICAL order:
  0 L hip roll (ID8), 1 L hip pitch (ID7), 2 L knee (ID6), 3 L ankle (ID5),
  4 R hip roll (ID4), 5 R hip pitch (ID3), 6 R knee (ID2), 7 R ankle (ID1)
"""
import json
import math
import re
from pathlib import Path

import numpy as np

JOINTS = ['L_hip_roll', 'L_hip_pitch', 'L_knee', 'L_ankle', 'R_hip_roll', 'R_hip_pitch', 'R_knee', 'R_ankle']
IDS = [8, 7, 6, 5, 4, 3, 2, 1]
LEG_OF = [0, 0, 0, 0, 1, 1, 1, 1]          # 0 = left, 1 = right
THIGH, SHIN = 0.08075, 0.09825              # bluebot_deploy/reference.py (from the MJCF)
TICK_S = 0.02
GAIT_STATES = ('walk', 'turn', 'stopping')  # stepping ticks; 'standing' / 'finish' are standing
EXTRACT_VERSION = 10


def _p(a, q):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return None if a.size == 0 else round(float(np.percentile(a, q)), 3)


def _r(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def family(walker):
    if not walker:
        return 'unknown'
    m = re.match(r'(v\d+)(_2)?', walker)
    if walker.startswith('v19_sess_v4') or walker.startswith('v19_sess_v5'):
        return 'v19_sess_v4x/v5x (Dec 10-11 Mac models)'
    if walker.startswith('v19_sess'):
        return 'v19_sess (w/t/p/v3 Dec 6-8 models)'
    return m.group(0) if m else walker


def stop_category(reason, mode):
    r = (reason or '').lower()
    if not r:
        return 'none recorded'
    if 'test complete' in r:
        return 'completed'
    if 'stale servo' in r:
        return 'stale servo (communication)'
    if 'stale imu' in r or 'imu' in r and 'stale' in r:
        return 'stale IMU'
    if 'heading' in r:
        return 'heading watchdog'
    if 'body rotation' in r:
        return 'body rotation (gyro)'
    if 'tilt' in r:
        return 'tilt'
    if ' c >= ' in r or 'temperature' in r:
        return 'servo temperature'
    if 'homing' in r or 'refus' in r:
        return 'refused before walking'
    if 'stall' in r or 'behind' in r:
        return 'joint stall / lag'
    if 'vin' in r or 'voltage' in r or 'supply' in r:
        return 'supply voltage'
    return 'other: ' + r[:60]


def leg_down(hip, knee):
    """Sagittal hip-pitch-axis -> ankle-axis vertical extent (m), reference.leg_fk convention."""
    return THIGH * np.cos(hip) + SHIN * np.cos(hip + knee)


def _unique_reads(ticks, j):
    """All position reads of joint j: (stamp, value), deduplicated (every read survives: one joint is read at most
    about every 40 ms, ticks are 20 ms apart)."""
    st = np.array([t['meas_stamp'][j] if t['meas_stamp'][j] is not None else np.nan for t in ticks], float)
    q = np.array([t['q_meas'][j] if t['q_meas'][j] is not None else np.nan for t in ticks], float)
    ok = np.isfinite(st) & np.isfinite(q)
    st, q = st[ok], q[ok]
    if st.size == 0:
        return st, q
    st, idx = np.unique(st, return_index=True)
    return st, q[idx]


def _fit_response(tc, qc, tm, qm):
    """Delay L (0..200 ms, 5 ms steps) minimising RMS(qc(t - L) - qm) -- the walker's own latency_estimate method --
    then amplitude gain a and offset b of qm ~ a * qc(t - L) + b at that delay."""
    if tm.size < 20 or np.ptp(qc) < math.radians(2):
        return None
    lo, hi = tc[0] + 0.2, tc[-1]
    m = (tm > lo) & (tm <= hi)
    tm, qm = tm[m], qm[m]
    if tm.size < 20:
        return None
    errs = [(float(np.mean((np.interp(tm - L / 1000, tc, qc) - qm) ** 2)), L) for L in range(0, 201, 5)]
    e, L = min(errs)
    x = np.interp(tm - L / 1000, tc, qc)
    raw = np.interp(tm, tc, qc) - qm
    A = np.vstack([x, np.ones_like(x)]).T
    (a, b), *_ = np.linalg.lstsq(A, qm, rcond=None)
    out = {'delay_ms': L, 'rms_at_delay_deg': _r(math.degrees(math.sqrt(e)), 2),
           'rms_raw_deg': _r(math.degrees(float(np.sqrt(np.mean(raw ** 2)))), 2),
           'gain': _r(a, 3), 'offset_deg': _r(math.degrees(b), 2), 'n': int(tm.size),
           'cmd_std_deg': _r(math.degrees(float(np.std(x))), 2), 'meas_std_deg': _r(math.degrees(float(np.std(qm))), 2)}
    out['lag_model'] = _fit_lag_model(tc, qc, tm, qm)
    return out


def _fit_lag_model(tc, qc, tm, qm, dt=0.005):
    """Simulation-ready servo model: measured = k * LPF_tau(target(t - Td)) + b, with the target linearly interpolated
    between ticks (the servo is sent MOVE time 20 ms = one tick). Grid search Td 0..100 ms (5 ms), tau 0..250 ms (10 ms),
    k and b by least squares. Returns the best (Td, tau, k) and its RMS; also the best with k fixed to 1 (pure lag)."""
    from scipy.signal import lfilter
    tg = np.arange(tc[0], tc[-1], dt)
    if tg.size < 50:
        return None
    xg = np.interp(tg, tc, qc)
    best, best1 = None, None
    for tau in range(0, 251, 10):
        if tau == 0:
            y = xg
        else:
            a = dt / (tau / 1000 + dt)
            y, _ = lfilter([a], [1, -(1 - a)], xg, zi=[xg[0] * (1 - a)])
        for Td in range(0, 101, 5):
            s = np.interp(tm - Td / 1000, tg, y)
            A = np.vstack([s, np.ones_like(s)]).T
            (k, b), *_ = np.linalg.lstsq(A, qm, rcond=None)
            e = float(np.sqrt(np.mean((k * s + b - qm) ** 2)))
            e1 = float(np.sqrt(np.mean((s + np.mean(qm - s) - qm) ** 2)))
            if best is None or e < best[0]:
                best = (e, Td, tau, k)
            if best1 is None or e1 < best1[0]:
                best1 = (e1, Td, tau)
    return {'Td_ms': best[1], 'tau_ms': best[2], 'k': _r(best[3], 3), 'rms_deg': _r(math.degrees(best[0]), 3),
            'unity_gain': {'Td_ms': best1[1], 'tau_ms': best1[2], 'rms_deg': _r(math.degrees(best1[0]), 3)}}


def _spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return None, int(ok.sum())
    from scipy.stats import spearmanr
    r = spearmanr(x[ok], y[ok]).statistic
    return (None if not np.isfinite(r) else float(r)), int(ok.sum())


def _phase_residual(v, phase, nb=20):
    """v minus its mean in the same gait-phase bin (within this run): removes the gait's own rhythm."""
    v = np.asarray(v, float)
    out = np.full_like(v, np.nan)
    b = np.clip((np.asarray(phase, float) * nb).astype(int), 0, nb - 1)
    for k in range(nb):
        m = (b == k) & np.isfinite(v)
        if m.sum() >= 3:
            out[m] = v[m] - v[m].mean()
    return out


def extract(path):
    path = Path(path)
    d = json.loads(path.read_text())
    if not isinstance(d, dict):
        return None
    mode = d.get('mode')
    args = d.get('args') or {}
    ticks = d.get('ticks')
    if not isinstance(ticks, list):
        ticks = []
    ticks = [t for t in ticks if isinstance(t, dict) and 'meas_stamp' in t]
    summ = d.get('summary') or {}
    walker = args.get('walker') or (d.get('policy') or {}).get('walker')
    m = re.search(r'_(\d{8})_(\d{6})\.json$', path.name)
    out = {'file': path.name, 'extract_version': EXTRACT_VERSION,
           'meta': {'mode': mode, 'fake': bool(d.get('fake') or args.get('fake')), 'walker': walker,
                    'family': family(walker), 'date': m.group(1) if m else None, 'time': m.group(2) if m else None,
                    'started': d.get('started'), 'trial_note': (d.get('trial') or {}).get('note') or args.get('trial_note') or '',
                    'mass_kg': args.get('mass_kg'), 'cover': args.get('cover'), 'command_mps': args.get('command'),
                    'turn': args.get('turn'), 'script': args.get('script'), 'seconds_planned': args.get('seconds'),
                    'stop_reason': d.get('stop_reason'), 'stop_category': stop_category(d.get('stop_reason'), mode),
                    'n_ticks': len(ticks), 'actor_sha256': (d.get('policy') or {}).get('actor_sha256')}}
    if not ticks:
        return out
    meta = out['meta']

    # ---------------------------------------------------------------- tick classes
    def tstate(t):
        s = t.get('stop')
        return s.get('state') if isinstance(s, dict) else 'walk'
    states = np.array([tstate(t) for t in ticks])
    gait = np.isin(states, GAIT_STATES)
    turn = states == 'turn'
    meta['gait_s'] = round(float(gait.sum()) * TICK_S, 2)
    meta['turn_s'] = round(float(turn.sum()) * TICK_S, 2)
    meta['stand_s'] = round(float((~gait).sum()) * TICK_S, 2)
    meta['cmd_dist_m'] = _r(max((t.get('cmd_dist_m') or 0) for t in ticks), 3)
    fi = d.get('fault_tick') or {}
    meta['fault_t'] = fi.get('t')
    meta['fault_state'] = tstate(ticks[-1])

    tick_t = np.array([t['t'] for t in ticks], float)
    cmd_stamp = np.array([t.get('cmd_stamp') or np.nan for t in ticks], float)

    # ---------------------------------------------------------------- communication
    comm = {}
    reads = [_unique_reads(ticks, j) for j in range(8)]
    dur = (cmd_stamp[-1] - cmd_stamp[0]) if len(ticks) > 1 else np.nan
    # reads completed after the first tick's command (the warm-up reads before tick 0 are not counted: they would
    # inflate short runs), per tick over the same span
    t0c = cmd_stamp[0] if np.isfinite(cmd_stamp[0]) else -np.inf
    n_reads = sum(int((r[0] > t0c).sum()) for r in reads)
    comm['reads_per_tick'] = _r(n_reads / max(len(ticks) - 1, 1), 3)
    comm['per_joint_hz'] = [_r((r[0].size - 1) / (r[0][-1] - r[0][0]), 2) if r[0].size > 2 else None for r in reads]
    gaps = [np.diff(r[0]) * 1000 for r in reads]
    allg = np.concatenate([g for g in gaps if g.size]) if any(g.size for g in gaps) else np.array([])
    comm['same_joint_gap_ms'] = {'p50': _p(allg, 50), 'p95': _p(allg, 95), 'p99': _p(allg, 99),
                                 'max': _r(allg.max(), 1) if allg.size else None}
    comm['same_joint_gap_max_by_joint'] = [_r(g.max(), 1) if g.size else None for g in gaps]
    comm['gaps_over_100ms'] = int((allg > 100).sum())
    comm['gaps_over_120ms'] = int((allg > 120).sum())
    # A gap > ~1.6 x the median = at least one missed reply of that joint (round robin -> the next read is a full
    # cycle later). Counted as an inferred missed read.
    med = np.median(allg) if allg.size else np.nan
    comm['inferred_missed_reads'] = int((allg > 1.6 * med).sum()) if allg.size else None
    ages = np.array([[a if a is not None else np.nan for a in t['age_ms']] for t in ticks], float)
    comm['age_at_tick_ms'] = {'p50': _p(ages, 50), 'p95': _p(ages, 95), 'p99': _p(ages, 99), 'max': _r(np.nanmax(ages), 1)}
    comm['age_mean_by_joint'] = [_r(np.nanmean(ages[:, j]), 1) for j in range(8)]
    # inter-read interval on the whole bus (any joint): read transaction time, plus a write or status slot in between
    allst = np.sort(np.concatenate([r[0] for r in reads]))
    ir = np.diff(allst) * 1000
    comm['inter_read_ms'] = {'p10': _p(ir, 10), 'p25': _p(ir, 25), 'p50': _p(ir, 50), 'p75': _p(ir, 75), 'p90': _p(ir, 90),
                             'p99': _p(ir, 99), 'max': _r(ir.max(), 1) if ir.size else None}
    # histogram (1 ms bins up to 40 ms) for the bus simulation
    comm['inter_read_hist_1ms'] = np.histogram(np.clip(ir, 0, 40), bins=40, range=(0, 40))[0].tolist()
    bus = summ.get('bus') if isinstance(summ.get('bus'), dict) else {}
    keep = ['reads_per_tick', 'position_reads', 'status_reads', 'batches_written', 'batches_replaced_unsent',
            'position_read_ms', 'bus_time_pct', 'write_wait_ms (submit -> on the wire)', 'write_call_ms',
            'servo_errors', 'imu_errors', 'bus_error', 'same_joint_read_gap_ms', 'bus_seconds']
    comm['bus_summary'] = {k: bus.get(k) for k in keep if k in bus}
    comm['dur_s'] = _r(dur, 2)
    out['comm'] = comm

    # ---------------------------------------------------------------- control-loop timing (Pi side)
    tt = d.get('tick_timing') or {}
    ctr = d.get('ppo_counters') or d.get('ppo') or {}
    timing = {'overruns': ctr.get('overruns') if isinstance(ctr, dict) else None,
              'achieved_hz': _r(summ.get('achieved_hz'), 3), 'period_ms_p99': _r(summ.get('period_ms_p99'), 2),
              'late_ticks': len(tt.get('late_ticks') or []), 'gc_events': len(tt.get('gc') or []),
              'stale_fault_ticks': ctr.get('stale_fault_ticks') if isinstance(ctr, dict) else None}
    cpu = np.array([sum((t.get('cpu_ms') or {}).values()) for t in ticks], float)
    timing['cpu_ms_tick'] = {'p50': _p(cpu, 50), 'p99': _p(cpu, 99), 'max': _r(cpu.max(), 2)}
    imu_age = (cmd_stamp - np.array([t.get('imu_stamp') or np.nan for t in ticks], float)) * 1000
    timing['imu_age_ms'] = {'p50': _p(imu_age, 50), 'p99': _p(imu_age, 99), 'max': _r(np.nanmax(imu_age), 1)}
    # 2026-12-13 walker diagnostics (absent in older logs -> None): control-thread page faults per tick, system state before / after
    timing['page_faults'] = tt.get('page_faults')
    ssd = (d.get('system_snapshot') or {}).get('delta')
    timing['system_delta'] = {k: ssd.get(k) for k in ('MemAvailable_mb', 'SwapUsed_mb', 'pswpin', 'pswpout', 'pgmajfault', 'allocstall',
                                                      'pgscan_direct', 'cpu_time_by_freq_pct', 'temp_c', 'throttle_after')} if isinstance(ssd, dict) else None
    out['timing'] = timing

    # ---------------------------------------------------------------- power + thermal
    power = {}
    pre = (d.get('precheck') or {}).get('temps_vin') or {}
    rest = {}
    for sid, tv in pre.items():
        if isinstance(tv, (list, tuple)) and len(tv) == 2 and tv[1] is not None:
            rest[int(sid)] = float(tv[1])
    if rest:
        v = np.array([rest.get(i, np.nan) for i in IDS])
        power['rest_vin'] = [_r(x, 3) for x in v]
        power['rest_mean'] = _r(np.nanmean(v), 3)
        power['rest_spread'] = _r(np.nanmax(v) - np.nanmin(v), 3)
    vin = np.array([[x if x is not None else np.nan for x in t.get('vin_v') or [None] * 8] for t in ticks], float)
    temp = np.array([[x if x is not None else np.nan for x in t.get('temp_c') or [None] * 8] for t in ticks], float)
    power['tick0_vin'] = [_r(x, 3) for x in vin[0]]
    power['tick0_mean'] = _r(np.nanmean(vin[0]), 3)
    # fresh samples = the value changed (the status read is 1 mV resolution; an exact repeat is rare and is lost)
    samp = []  # (tick index, joint, value)
    for j in range(8):
        col = vin[:, j]
        ch = np.where(np.isfinite(col[1:]) & (col[1:] != col[:-1]))[0] + 1
        for k in ch:
            samp.append((int(k), j, float(col[k])))
    power['n_fresh_samples'] = len(samp)
    phase = np.array([t.get('phase') if t.get('phase') is not None else np.nan for t in ticks], float)
    base = power.get('rest_mean') or power['tick0_mean']
    gs = [(k, j, v) for k, j, v in samp if gait[k]]
    ss = [(k, j, v) for k, j, v in samp if not gait[k]]
    power['gait_vin'] = {'n': len(gs), 'median': _p([v for *_, v in gs], 50), 'min': _r(min([v for *_, v in gs]), 3) if gs else None,
                         'p10': _p([v for *_, v in gs], 10)}
    power['stand_vin'] = {'n': len(ss), 'median': _p([v for *_, v in ss], 50), 'min': _r(min([v for *_, v in ss]), 3) if ss else None}
    if base and gs:
        # each sample relative to the SAME servo's own rest value (removes per-servo ADC offsets)
        own = []
        for k, j, v in gs:
            ref = rest.get(IDS[j]) if rest else vin[0, j]
            if ref is not None and np.isfinite(ref):
                own.append(v - ref)
        power['gait_drop_vs_own_rest_V'] = {'median': _p(own, 50), 'p10': _p(own, 10), 'min': _r(min(own), 3) if own else None}
    # every sample, for pooled analysis: [t, joint, V, phase, state(0 stand,1 walk,2 turn,3 stopping), own-rest delta]
    sc = {'standing': 0, 'finish': 0, 'walk': 1, 'turn': 2, 'stopping': 3}
    rows = []
    for k, j, v in samp:
        ref = rest.get(IDS[j]) if rest else vin[0, j]
        rows.append([round(float(tick_t[k]), 3), j, round(v, 3), _r(phase[k], 3), sc.get(states[k], 0),
                     None if ref is None or not np.isfinite(ref) else round(v - ref, 3)])
    power['samples'] = rows
    out['power'] = power
    out['thermal'] = {'start_c': [_r(x, 0) for x in temp[0]], 'max_c': [_r(np.nanmax(temp[:, j]), 0) for j in range(8)],
                      'max_any_c': _r(np.nanmax(temp), 0)}
    pi_temp = None
    out['thermal']['pi'] = pi_temp

    # ---------------------------------------------------------------- physical + actuator (powered runs only)
    powered = mode in ('ppo_floor', 'ppo_suspended') and not meta['fake']
    if not powered or gait.sum() < 25:
        return out
    G = np.where(gait)[0]
    qc = np.array([t['q_cmd'] for t in ticks], float)
    tc = cmd_stamp
    act = []
    for j in range(8):
        tm, qm = reads[j]
        # only reads while stepping (+ the response delay window)
        if tm.size == 0:
            act.append(None)
            continue
        gwin = np.zeros(tm.size, bool)
        tg = tc[gait]
        idx = np.searchsorted(tg, tm - 0.25)
        idx2 = np.searchsorted(tg, tm)
        gwin = (idx2 - idx) > 0
        okc = np.isfinite(tc) & np.isfinite(qc[:, j])
        act.append(_fit_response(tc[okc], qc[okc, j], tm[gwin], qm[gwin]))
    out['act'] = act

    phys = {}
    pitch = np.array([t.get('pitch_deg') if t.get('pitch_deg') is not None else np.nan for t in ticks], float)
    roll = np.array([t.get('roll_deg') if t.get('roll_deg') is not None else np.nan for t in ticks], float)
    gyro = np.array([t.get('gyro') or [np.nan] * 3 for t in ticks], float)
    imu_st = np.array([t.get('imu_stamp') or np.nan for t in ticks], float)
    hd = np.array([t.get('heading_err_deg') if t.get('heading_err_deg') is not None else np.nan for t in ticks], float)
    yaw = np.array([t.get('yaw') if t.get('yaw') is not None else np.nan for t in ticks], float)
    if 'tilt_deg' in ticks[0]:
        tilt = np.array([t.get('tilt_deg') if t.get('tilt_deg') is not None else np.nan for t in ticks], float)
        bnd = np.array([t.get('tilt_boundary_deg') if t.get('tilt_boundary_deg') is not None else np.nan for t in ticks], float)
    else:
        tilt = np.hypot(pitch, roll)
        bnd = np.full_like(tilt, 15.0)
    pg, rg, gg = pitch[G], roll[G], gyro[G]
    phys['pitch'] = {'mean': _r(np.nanmean(pg), 2), 'std': _r(np.nanstd(pg), 2), 'p2p': _r(np.nanmax(pg) - np.nanmin(pg), 2),
                     'max': _r(np.nanmax(pg), 2)}
    phys['roll'] = {'mean': _r(np.nanmean(rg), 2), 'std': _r(np.nanstd(rg), 2), 'p2p': _r(np.nanmax(rg) - np.nanmin(rg), 2)}
    phys['gyro_rms'] = [_r(np.sqrt(np.nanmean(gg[:, i] ** 2)), 4) for i in range(3)]
    gn = np.linalg.norm(gg, axis=1)
    phys['gyro_norm'] = {'p95': _p(gn, 95), 'max': _r(np.nanmax(gn), 3)}
    # angular acceleration from the gyro at the IMU sample stamps (only where the IMU sample changed)
    st_g, ig = np.unique(imu_st[G], return_index=True)
    if st_g.size > 5:
        w = gg[ig]
        dt = np.diff(st_g)
        okd = dt > 0.003
        aa = np.linalg.norm(np.diff(w, axis=0)[okd] / dt[okd, None], axis=1)
        phys['ang_accel_rad_s2'] = {'p50': _p(aa, 50), 'p95': _p(aa, 95), 'p99': _p(aa, 99)}
    phys['tilt_max'] = _r(np.nanmax(tilt[G]), 2)
    phys['tilt_margin_min'] = _r(np.nanmin(bnd[G] - tilt[G]), 2)
    phys['heading_err_absmax'] = _r(np.nanmax(np.abs(hd[G])), 2)
    # heading drift rate while WALKING (not turning): slope of unwrapped yaw (deg/s), and per-cycle yaw swing
    W = np.where(states == 'walk')[0]
    if W.size > 50:
        yw = np.degrees(np.unwrap(yaw[W]))
        if np.all(np.isfinite(yw)):
            phys['walk_yaw_rate_dps'] = _r(np.polyfit(tick_t[W], yw, 1)[0], 3)
            phys['walk_yaw_swing_dps_rms'] = _r(np.degrees(np.sqrt(np.nanmean(gyro[W, 2] ** 2))), 2)
    phys['walk_s'] = round(float((states == 'walk').sum()) * TICK_S, 2)

    # kinematic swing lift: commanded vs measured (sagittal 2-link proxy, both legs from the same instant)
    tq = tc[G]
    qm_on = np.full((G.size, 8), np.nan)
    for j in range(8):
        tm, qmj = reads[j]
        if tm.size > 3:
            qm_on[:, j] = np.interp(tq, tm, qmj, left=np.nan, right=np.nan)
    qcg = qc[G]
    # sampling control: the COMMANDED joints sampled at the same read instants (16 Hz per joint, no delay) and
    # interpolated the same way -> how much of the measured peak loss is only the sparse feedback sampling
    qs_on = np.full((G.size, 8), np.nan)
    okc_all = np.isfinite(tc)
    for j in range(8):
        tm, _ = reads[j]
        if tm.size > 3:
            qs = np.interp(tm, tc[okc_all], qc[okc_all, j])
            qs_on[:, j] = np.interp(tq, tm, qs, left=np.nan, right=np.nan)
    dn_c = np.stack([leg_down(qcg[:, 1], qcg[:, 2]), leg_down(qcg[:, 5], qcg[:, 6])], 1)
    dn_m = np.stack([leg_down(qm_on[:, 1], qm_on[:, 2]), leg_down(qm_on[:, 5], qm_on[:, 6])], 1)
    dn_s = np.stack([leg_down(qs_on[:, 1], qs_on[:, 2]), leg_down(qs_on[:, 5], qs_on[:, 6])], 1)
    lift = {}
    for leg in (0, 1):
        lc = (dn_c[:, 1 - leg] - dn_c[:, leg]) * 1000      # mm this leg is shorter than the other (commanded)
        lm = (dn_m[:, 1 - leg] - dn_m[:, leg]) * 1000
        ls = (dn_s[:, 1 - leg] - dn_s[:, leg]) * 1000
        sw = lc > 2.0
        edges = np.flatnonzero(np.diff(np.r_[0, sw.astype(int), 0]))
        pk_c, pk_m, pk_s = [], [], []
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a < 3:
                continue
            ext = min(b + 8, lm.size)                       # allow up to 160 ms of response delay
            pk_c.append(np.nanmax(lc[a:b]))
            pk_m.append(np.nanmax(lm[a:ext]) if np.isfinite(lm[a:ext]).any() else np.nan)
            pk_s.append(np.nanmax(ls[a:b + 2]) if np.isfinite(ls[a:b + 2]).any() else np.nan)
        pk_c, pk_m, pk_s = np.array(pk_c), np.array(pk_m), np.array(pk_s)
        okp = np.isfinite(pk_m) & (pk_c > 0)
        oks = np.isfinite(pk_s) & (pk_c > 0)
        lift['LR'[leg]] = {'swings': int(pk_c.size), 'cmd_peak_mm': _p(pk_c, 50), 'meas_peak_mm': _p(pk_m[okp], 50),
                           'ratio_median': _p(pk_m[okp] / pk_c[okp], 50) if okp.any() else None,
                           'sampling_only_ratio': _p(pk_s[oks] / pk_c[oks], 50) if oks.any() else None,
                           'meas_peak_p10_mm': _p(pk_m[okp], 10)}
    phys['kin_lift'] = lift
    out['phys'] = phys

    # ---------------------------------------------------------------- within-run tests (tick level)
    within = {}
    agem = np.nanmean(ages, axis=1)
    agex = np.nanmax(ages, axis=1)
    gres = _phase_residual(np.linalg.norm(gyro, axis=1), phase)
    pres = _phase_residual(pitch, phase)
    # tracking error at the tick: commanded target vs the measured joint interpolated at the same instant, minus the
    # phase mean (so the ordinary servo lag in each phase does not count)
    terr = np.full(len(ticks), np.nan)
    qm_all = np.full((len(ticks), 8), np.nan)
    for j in range(8):
        tm, qmj = reads[j]
        if tm.size > 3:
            qm_all[:, j] = np.interp(tc, tm, qmj, left=np.nan, right=np.nan)
    with np.errstate(all='ignore'):
        sq = (qc - qm_all) ** 2
        cnt = np.isfinite(sq).sum(1)
        terr = np.where(cnt > 0, np.degrees(np.sqrt(np.nansum(sq, 1) / np.maximum(cnt, 1))), np.nan)
    tres = _phase_residual(terr, phase)
    for lag in (1, 3, 5, 10):
        a = agem[G][:-lag] if G.size > lag else []
        for name, sig in (('gyro', gres), ('pitch_abs', np.abs(pres)), ('track', tres)):
            b = sig[G][lag:] if G.size > lag else []
            r, n = _spearman(a, b)
            within[f'age_mean->{name}+{lag}'] = {'rho': _r(r, 4), 'n': n}
    r, n = _spearman(agex[G], tres[G])
    within['age_max->track+0'] = {'rho': _r(r, 4), 'n': n}
    # per-tick compact series (gait ticks only) for pooled analysis in the report
    within['series'] = {'age_mean': [_r(x, 1) for x in agem[G]], 'gyro_res': [_r(x, 4) for x in gres[G]],
                        'track_res': [_r(x, 3) for x in tres[G]], 'phase': [_r(x, 3) for x in phase[G]],
                        'pitch_res': [_r(x, 2) for x in pres[G]]}
    out['within'] = within
    return out
