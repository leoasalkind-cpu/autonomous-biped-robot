"""Powered floor walk: stop plot + interpretation (2026-12-08). Written beside the run's JSON as <log>.svg after shutdown
(never inside the 50 Hz loop); the JSON is only read. Plain SVG: no plotting library is installed on the Pi.

Question each plot answers: was the torso already tipping forward FASTER before servo release, or did that acceleration
begin afterward?

Signals (one monotonic clock, t = 0 at the first walking tick):
  forward pitch   deg, + = nose down: atan2(g_x, -g_z) of the unit gravity direction in the robot frame
  total tilt      deg, angle between the torso up axis and vertical
  boundary        the floor watchdog's tilt boundary used on each tick (logged per tick since 2026-12-08; for older logs
                  the old uniform rule, reconstructed and labelled as such)
  pitch rate      deg/s, + = tipping forward: gyro y in the robot frame (sensor gyro rotated by hardware_config
                  sensor_to_robot). Sign: robot y = left, so +rotation about y turns x (toes) down; checked on the
                  2026-12-08 floor logs: d(pitch)/dt vs +gyro_y slope 0.96-1.06, r 0.90-0.94.
Events: watchdog decision (the tick that raised the stop / the watchdog thread / the signal), torque-off command sent
(the first full MOVE_STOP + release round to all 8 written to the port), torque-off confirmed (all 8 read back OFF).

Order test (see analyse()): "tipping forward faster" = the trailing 110 ms mean forward pitch rate above the walking envelope
(99th percentile of the same quantity during steady walking up to 3 s before the stop; the gait itself swings the raw
rate +-30-40 deg/s).
The start of the rise that first crosses the envelope (from 0.3 s before release on) is compared with the release
window. Onset uncertainty = local sample spacing + SENSOR_LAG_S; the release window runs from the first release frame to
release_sent + SERVO_REACT_S (older logs without release timestamps: from the decision to the read-back). Overlap ->
"order unresolved"."""
import json
import math
import time
from pathlib import Path

import numpy as np

SENSOR_LAG_S = 0.005      # ISM330 at 208 Hz: a sample can be up to 4.8 ms older than its read time stamp
SERVO_REACT_S = 0.010     # allowance (not measured): release frames written -> servos actually limp (wire + servo firmware)
GAP_S = 0.035             # accepted IMU samples further apart than this are drawn as a gap (100 Hz nominal)
POST_STOP_S = 1.0         # passive IMU retained after torque-off
NOISE_DPS = 3.0           # dips smaller than this do not end a rise (gyro noise / small gait ripple)
LOOKBACK_S = 0.6          # how far back from the envelope crossing the start of that rise may lie
BASE_S = 3.0              # steady-walking baseline: up to 3 s before release (excluding the last 0.3 s and the first 1 s)
ENV_PCT = 99.0            # walking envelope = 99th percentile of the 110 ms mean forward pitch rate in that baseline
MEAN_S = 0.11             # trailing mean: smooths the step-to-step swing (+-30-40 deg/s at ~6 Hz), keeps a real tip
COVER_S = 0.05            # the IMU samples must reach within 50 ms of the release window, else the order is not judged
UNLOAD_MAX_S = 0.08       # older normal-completion logs: release assumed within 80 ms before the read-back (unload_all
                          # measured 61 ms decision -> read-back on 2026-12-08 19:53:22)

INK, INK2, GRID, SURF = '#191919', '#666666', '#e6e6e6', '#ffffff'
C_PITCH, C_TILT, C_RATE, C_SPEED = '#257de0', '#f47230', '#00b894', '#257de0'
SHADE_OFF, SHADE_GAP = '#f2f2f2', '#fbe3e3'


# ------------------------------------------------------------------------------------------------ run-time helper
def retain_post_stop(sensors, t_from, t_torque_off, seconds=POST_STOP_S, poll_s=0.02):
    """Called AFTER torque-off (main's finally), never in the control loop: the existing IMU thread keeps sampling while
    this waits until t_torque_off + seconds; returns the IMU attempts that started in (t_from, t_torque_off + seconds].
    Nothing is commanded. Ctrl+C ends the wait early (status 'interrupted'). Missing thread -> status 'unavailable'."""
    rec = {'requested_s': seconds, 'from_monotonic': round(t_from, 4), 'torque_off_monotonic': round(t_torque_off, 4)}
    trace = getattr(sensors, 'imu_trace', None)
    alive = bool(getattr(sensors, '_run', False)) and any(t.is_alive() and t.name == 'imu' for t in getattr(sensors, '_threads', []))
    if trace is None or not alive:
        return dict(rec, status='unavailable', why='IMU thread not running' if trace is not None else 'reader keeps no trace',
                    samples=[])
    t_end, status = t_torque_off + seconds, 'complete'
    try:
        while time.monotonic() < t_end:
            time.sleep(max(0.0, min(poll_s, t_end - time.monotonic())))
    except KeyboardInterrupt:
        status = 'interrupted'
    t_stop = min(time.monotonic(), t_end)
    samples = [{'t_start': round(a, 4), 't': round(b, 4), 'outcome': why, 'g': extra.get('g'), 'w': extra.get('w')}
               for a, b, why, extra in list(trace) if t_from < a <= t_stop]
    R = getattr(getattr(sensors, 'filter', None), 'R', None)
    return dict(rec, status=status, to_monotonic=round(t_stop, 4), samples=samples,
                sensor_to_robot=None if R is None else np.asarray(R).round(8).tolist(),
                note='raw IMU attempts (sensor frame: g = up x 9.81 m/s^2 from the reader filter, w = rad/s bias removed)')


# ------------------------------------------------------------------------------------------------ analysis
def classify(reason):
    r = str(reason or '')
    lo = r.lower()
    if 'test complete' in lo or lo.startswith('session ended: '):   # 2026-12-09: dashboard End Session / link loss from a standing hold
        return 'normal completion'
    if 'floor: tilt' in lo:
        return 'tilt stop'
    if 'heading' in lo:
        return 'heading stop'
    if 'body rotation' in lo:
        return 'body rotation stop'
    if 'stale imu' in lo or 'imu stream' in lo:
        return 'stale / lost IMU stop'
    if 'stale servo' in lo or 'missing response' in lo:
        return 'servo feedback stop'
    if 'watchdog' in lo:
        return 'watchdog stop (no heartbeat)'
    if 'signal' in lo or 'keyboardinterrupt' in lo or r == '':
        return 'operator stop (Ctrl+C / dashboard Abort / signal)' if r else 'unknown'
    if 'behind' in lo:
        return 'stall stop'
    if lo.startswith('safety stop'):
        return 'safety stop'
    return 'other stop'


def _hw_R():
    try:
        return np.array(json.loads((Path(__file__).resolve().parents[1] / 'hardware_config.json').read_text())['imu']['sensor_to_robot'])
    except (OSError, ValueError, KeyError):
        return None


def _attempt_ref(log):
    """imu_attempts times are relative to the PPO window start. Logged since 2026-12-08 (imu_window_monotonic); for older
    logs recovered by matching the ticks' IMU stamps to the attempts' end times (both time.monotonic())."""
    w = log.get('imu_window_monotonic')
    if w:
        return float(w[0]), 'logged'
    att = [a for a in log.get('imu_attempts') or [] if a.get('outcome') == 'ok']
    st = np.array(sorted({x['imu_stamp'] for x in log.get('ticks') or []}))
    if not att or len(st) < 5:
        return None, 'unavailable'
    ends = np.array(sorted(a['t_end_ms'] / 1000.0 for a in att))
    best, best_n = None, 0
    for s in st[2:5]:
        for c in s - ends:
            pred = st - c
            i = np.clip(np.searchsorted(ends, pred), 1, len(ends) - 1)
            d = np.minimum(np.abs(ends[i] - pred), np.abs(ends[i - 1] - pred))
            n = int(np.sum(d < 2e-4))
            if n > best_n:
                best, best_n = c, n
    if best is None or best_n < 0.8 * len(st):
        return None, f'unmatched ({best_n}/{len(st)} tick stamps)'
    return float(best), f'recovered from {best_n}/{len(st)} tick IMU stamps'


def _to_robot(g, w, R):
    g, w = np.asarray(g, float), np.asarray(w, float)
    n = np.linalg.norm(g)
    grav = -(R @ g) / n
    return grav, R @ w


def _angles(grav):
    gx, gy, gz = grav
    return (math.degrees(math.atan2(gx, -gz)), math.degrees(math.atan2(-gy, -gz)),
            math.degrees(math.acos(max(-1.0, min(1.0, -gz / max(1e-9, float(np.linalg.norm(grav))))))))


def imu_series(log):
    """Accepted IMU samples (pre-stop from imu_attempts, post-stop from imu_post_stop) on the monotonic clock:
    dict of arrays t, pitch, roll, tilt, rate (deg/s, + forward), post (bool); plus notes."""
    R_post = (log.get('imu_post_stop') or {}).get('sensor_to_robot')
    R = np.array(R_post) if R_post else _hw_R()
    rows, notes = [], []
    ref, how = _attempt_ref(log)
    if R is None:
        return None, ['no sensor_to_robot rotation available: IMU trace not converted']
    if ref is not None:
        for a in log.get('imu_attempts') or []:
            if a.get('outcome') == 'ok' and a.get('g') and a.get('w'):
                rows.append((ref + a['t_end_ms'] / 1000.0, a['g'], a['w'], False))
        notes.append(f'pre-stop IMU trace: imu_attempts, clock reference {how}')
    else:
        notes.append(f'pre-stop IMU trace not usable ({how}); tick samples used')
    post = log.get('imu_post_stop') or {}
    last_pre = max((r[0] for r in rows), default=-np.inf)
    for s in post.get('samples') or []:
        if s.get('outcome') == 'ok' and s.get('g') and s.get('w') and s['t'] > last_pre + 1e-6:
            rows.append((s['t'], s['g'], s['w'], True))
    if not rows:
        return None, notes
    rows.sort(key=lambda r: r[0])
    out = {k: [] for k in ('t', 'pitch', 'roll', 'tilt', 'rate', 'post')}
    for t, g, w, p in rows:
        grav, gyro = _to_robot(g, w, R)
        pi, ro, ti = _angles(grav)
        out['t'].append(t)
        out['pitch'].append(pi)
        out['roll'].append(ro)
        out['tilt'].append(ti)
        out['rate'].append(math.degrees(float(gyro[1])))
        out['post'].append(p)
    return {k: np.array(v) for k, v in out.items()}, notes


def tick_series(log):
    from .tilt_rule import TiltRule
    T = log.get('ticks') or []
    if not T:
        return None, None
    st = np.array([x['imu_stamp'] for x in T], float)
    G = np.array([x['grav'] for x in T], float)
    pitch = np.array([x.get('pitch_deg', _angles(g)[0]) for x, g in zip(T, G)])
    tilt = np.array([x['tilt_deg'] if 'tilt_deg' in x else _angles(g)[2] for x, g in zip(T, G)])
    rate = np.degrees(np.array([x['gyro'][1] for x in T], float))
    if all('tilt_boundary_deg' in x for x in T):
        bnd, label = np.array([x['tilt_boundary_deg'] for x in T]), 'watchdog boundary used on each tick (logged)'
    else:                                          # older log: the uniform rule then in force (the fault text shows its value)
        base = 15.0
        ft = (log.get('fault_tick') or {}).get('faults') or []
        for f in ft:
            if 'floor: tilt' in f and '>' in f:
                try:
                    base = float(f.split('>')[1].split()[0])
                except (ValueError, IndexError):
                    pass
        tr = log.get('tilt_rule')
        rule = TiltRule(tr['base_deg'], tr['forward_deg']) if tr else TiltRule(base)
        bnd = np.array([rule.evaluate(g)['boundary_deg'] for g in G])
        label = (f'watchdog boundary (rule recorded in log, recomputed per tick)' if tr else
                 f'watchdog boundary: old uniform {base:g} deg rule (not logged per tick; reconstructed)')
    return {'t': st, 'pitch': pitch, 'tilt': tilt, 'rate': rate, 'boundary': bnd}, label


def ev_any(ev, name):
    return any(e.get('event') == name for e in ev)


def stop_events(log):
    """decision / sent / confirmed on the monotonic clock, each {'t', 'how'} (t None = not recorded)."""
    reason = log.get('stop_reason')
    kind = classify(reason)
    ev = log.get('events') or []
    w0 = (log.get('first_walking_tick') or {}).get('monotonic', -np.inf)
    offs = [e for e in ev if e.get('event') == 'TORQUE OFF' and (e.get('t') or 0) >= w0]
    off = offs[0] if offs else None
    tm = (off or {}).get('timing') or {}
    dec = {'t': None, 'how': 'not recorded'}
    ft = log.get('fault_tick') or {}
    if kind == 'normal completion':
        if log.get('ppo_end_monotonic'):
            dec = {'t': log['ppo_end_monotonic'], 'how': 'no watchdog decision: walking loop finished (then 2 s return to home)'}
        elif log.get('ticks'):
            dec = {'t': log['ticks'][-1]['cmd_stamp'] + 0.02, 'how': 'no watchdog decision: walking loop finished (last tick + 20 ms; '
                   'then 2 s return to home)'}
    elif ft.get('decision_monotonic') is not None:
        dec = {'t': ft['decision_monotonic'], 'how': f"fault tick k={ft.get('k')} (logged decision time)"}
    elif (log.get('watchdog_trip') or {}).get('monotonic') is not None:
        dec = {'t': log['watchdog_trip']['monotonic'], 'how': 'watchdog thread trip (logged)'}
    elif ft.get('now') is not None:
        dec = {'t': ft['now'], 'how': f"fault tick k={ft.get('k')} observation time (decision follows within the tick's safety stage, "
               f"a few ms; exact decision time not logged before 2026-12-08)"}
    elif off is not None and 'signal' in str(off.get('reason')) and tm.get('called') is not None:
        dec = {'t': tm['called'], 'how': f"signal handler ({off.get('reason')})"}
    never = off is None and not (log.get('commands_sent') or {}).get('armed') and not ev_any(ev, 'TORQUE OFF')
    sent = {'t': tm.get('release_sent'), 'how': 'first MOVE_STOP + release round to all 8 written' if tm.get('release_sent')
            else 'not applicable: torque was never enabled (stopped before arming)' if never
            else 'not recorded (torque-off timing not logged before 2026-12-08)'}
    states = (off or {}).get('torque_on') or {}
    all_off = bool(states) and all(v is False for v in states.values())
    conf = {'t': None, 'how': ('not applicable: torque was never enabled' if never else 'no torque-off event') if off is None
            else 'NOT confirmed: ' + ', '.join(f'servo {k} {"ON" if v else "no reply"}' for k, v in states.items() if v is not False)}
    if never and dec['how'] == 'not recorded':
        dec = {'t': None, 'how': 'not applicable: stopped before arming (no walking loop, no watchdog)'}
    if off is not None and all_off:
        if tm.get('readback_done') is not None:
            conf = {'t': tm['readback_done'], 'how': 'all 8 read back OFF'}
        else:
            conf = {'t': off.get('t'), 'how': 'all 8 read back OFF (event time, logged right after the read-back)'}
    first = tm.get('first_frame') or tm.get('called')
    if sent['t'] is not None:
        win = (first if first is not None else sent['t'], sent['t'] + SERVO_REACT_S, 'first release frame .. release sent + '
               f'{1000 * SERVO_REACT_S:.0f} ms servo allowance')
    elif kind == 'normal completion' and conf['t'] is not None:
        win = (conf['t'] - UNLOAD_MAX_S, conf['t'], f'release time not logged: assumed within {1000 * UNLOAD_MAX_S:.0f} ms before '
               'the read-back (after the 2 s return to home)')
    elif dec['t'] is not None and conf['t'] is not None:
        win = (dec['t'], conf['t'], 'release time not logged: somewhere between the decision and the read-back')
    else:
        win = None
    return {'reason': reason, 'kind': kind, 'decision': dec, 'sent': sent, 'confirmed': conf, 'release_window': win,
            'torque_off_reason': (off or {}).get('reason'), 'all_off': all_off}


def _fit_slope(t, y):
    if len(t) < 3:
        return None, None
    A = np.vstack([t - t.mean(), np.ones_like(t)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    dof = len(t) - 2
    s2 = float(np.sum((y - A @ coef) ** 2) / dof) if dof > 0 else float('nan')
    se = math.sqrt(s2 / float(np.sum((t - t.mean()) ** 2))) if dof > 0 else float('nan')
    return float(coef[0]), se


def analyse(log, assist=None):
    ev = stop_events(log)
    imu, imu_notes = imu_series(log)
    ticks, bnd_label = tick_series(log)
    t0 = (log.get('first_walking_tick') or {}).get('monotonic')
    if t0 is None and ticks is not None:
        t0 = float(ticks['t'][0])
    src = imu if imu is not None and len(imu['t']) > 10 else (
        {'t': ticks['t'], 'rate': ticks['rate'], 'post': np.zeros(len(ticks['t']), bool)} if ticks is not None else None)
    post = log.get('imu_post_stop') or {}
    conf_t = ev['confirmed']['t']
    have_post = bool(src is not None and np.any(src['post']) and conf_t is not None
                     and np.max(src['t'][src['post']]) > conf_t + 0.05)
    # 2026-12-09: arrest / assist are set up front, so EVERY early return below has them (a trial stopped before walking,
    # e.g. homing refused, has no IMU trace or no torque-off event; render_svg read an['assist'] -> KeyError: 'assist')
    out = {'events': ev, 'imu_notes': imu_notes, 'boundary_label': bnd_label, 't0': t0, 'have_post': have_post,
           'post_status': post.get('status', 'not recorded (log written before 2026-12-08)'), 'onset': None, 'arrest': None,
           'assist': (assist or '').strip() or ((log.get('trial') or {}).get('note') or '').strip() or 'none recorded'}
    if have_post:
        pt = src['t'][src['post']]
        gaps = np.diff(np.r_[conf_t, pt[pt > conf_t]])
        out['post_cover_s'] = round(float(pt.max() - conf_t), 3)
        out['post_max_gap_ms'] = round(1000 * float(gaps.max()), 1) if len(gaps) else None
    W = ev['release_window']
    lines = []
    if src is None or W is None:
        out['verdict'] = 'order unresolved'
        lines.append('not enough data: ' + ('no IMU samples' if src is None else 'release time unknown (no torque-off event)'))
        out['lines'] = lines
        return out
    r0, r1 = W[0], W[1]
    t, w = src['t'], src['rate']
    t_end = t.max() if have_post else r0
    sel = (t >= r0 - LOOKBACK_S) & (t <= min(t_end, r1 + POST_STOP_S))
    if not have_post:
        sel &= t <= r0
    pre = (t >= r0 - 0.2) & (t <= r0)
    a_pre, se_pre = _fit_slope(t[pre], w[pre])
    pst = (t >= r1) & (t <= r1 + 0.2)
    a_post, se_post = _fit_slope(t[pst], w[pst]) if have_post else (None, None)
    out.update(a_pre=a_pre, se_pre=se_pre, a_post=a_post, se_post=se_post,
               rate_at_release=float(np.interp(r0, t, w)) if t.min() <= r0 <= t.max() else None)
    # coverage: no judgement without samples up to the release
    before = t[t <= r0]
    if not len(before) or r0 - before.max() > COVER_S:
        gap = r0 - before.max() if len(before) else float('inf')
        out['verdict'] = 'order unresolved: no IMU samples just before release'
        lines.append(f'the IMU samples end {gap:.2f} s before the release window' + (
            ' (this log kept the IMU trace only to the end of the walking loop)' if 'imu_post_stop' not in log else ''))
        if not have_post:
            out['verdict'] += '; post-release motion UNKNOWN'
        out['lines'] = lines
        out['arrest'], out['assist'] = None, (assist or '').strip() or ((log.get('trial') or {}).get('note') or '').strip() or 'none recorded'
        return out
    # walking envelope: the forward pitch rate the gait itself produces (99th percentile of the trailing 110 ms mean)
    n_m = max(1, int(round(MEAN_S / max(float(np.median(np.diff(t))), 1e-3))))
    w3 = np.convolve(w, np.ones(n_m) / n_m, mode='full')[:len(w)]
    w3[:n_m - 1] = np.nan
    base = (t >= max(t.min(), r0 - BASE_S)) & (t <= r0 - 0.3)
    if t0_walk := (log.get('first_walking_tick') or {}).get('monotonic'):
        base &= t >= t0_walk + 1.0
    if np.sum(base) < 30:
        out['verdict'] = 'order unresolved'
        lines.append('too little steady walking before the stop to define the walking envelope')
        out['lines'] = lines
        return out
    env = float(np.nanpercentile(w3[base], ENV_PCT))
    out['envelope_dps'] = round(env, 1)
    last = (t >= r0 - 0.15) & (t <= r0)
    if np.any(last):
        out['mean_rate_last150_dps'] = round(float(np.mean(w[last])), 1)
    # the excursion that matters is the one in progress AT release (or, with post-stop samples, the first one after it):
    # a gait swing that crossed earlier and fell back inside the envelope is not "tipping forward faster"
    with np.errstate(invalid='ignore'):
        above = np.nan_to_num(w3, nan=-np.inf) > env
    i_rel = int(np.nonzero(t <= r0)[0][-1])
    out['mean_rate_at_release_dps'] = round(float(w3[i_rel]), 1) if np.isfinite(w3[i_rel]) else None
    cross = []
    if above[i_rel]:
        ix = i_rel
        while ix - 1 >= 0 and above[ix - 1]:
            ix -= 1
        cross = [ix]
    elif have_post:
        after = np.nonzero(above & (t > r0) & (t <= r1 + POST_STOP_S))[0]
        cross = list(after[:1])
    rel = lambda x: f'{1000 * (x - r0):+.0f} ms'
    if not len(cross):
        verdict = 'no forward tipping beyond the walking envelope ' + ('before or after release' if have_post else 'at release')
        lines.append(f'110 ms mean forward pitch rate at release {out["mean_rate_at_release_dps"]:+.1f} deg/s, inside the walking envelope '
                     f'({env:.1f} deg/s = 99th pct of steady walking)' + (' and it stayed inside for the retained samples' if have_post else '')
                     + (f'; raw rate over the last 150 ms {out["mean_rate_last150_dps"]:+.1f} deg/s mean' if 'mean_rate_last150_dps' in out else ''))
    else:
        ix = int(cross[0])
        k0 = max(0, ix - n_m + 1)
        ipk0 = k0 + int(np.argmax(w[k0:ix + 1]))          # the raw-rate peak inside the averaging window, then back to its trough
        j, jmin = ipk0, ipk0
        while j - 1 >= 0 and t[j - 1] >= t[ix] - LOOKBACK_S:
            j -= 1
            if w[j] < w[jmin]:
                jmin = j
            elif w[j] > w[jmin] + NOISE_DPS:
                break
        dts = np.diff(t[max(jmin - 1, 0):jmin + 2])
        u = (float(np.max(dts)) if len(dts) else 0.02) + SENSOR_LAG_S
        t_on = float(t[jmin])
        ipk = int(np.nonzero(sel)[0][np.argmax(w[sel])])
        out['onset'] = {'t': t_on, 'u_s': round(u, 4), 'rate_on_dps': round(float(w[jmin]), 1), 'cross_t': float(t[ix]),
                        'peak_t': float(t[ipk]), 'peak_dps': round(float(w[ipk]), 1)}
        desc = (f'110 ms mean forward pitch rate left the walking envelope ({env:.1f} deg/s) at {rel(t[ix])}; that rise began at {rel(t_on)} '
                f'(+-{1000 * u:.0f} ms) from {w[jmin]:.1f} deg/s; release window [{0:+.0f}, {1000 * (r1 - r0):+.0f} ms]')
        if t_on + u < r0:
            verdict = 'tipping forward faster BEFORE release'
        elif t_on - u > r1:
            verdict = 'acceleration began AFTER release'
        else:
            verdict = 'order unresolved'
            desc += ': acceleration and release within the measurement uncertainty'
        lines.append(desc)
    if not have_post:
        verdict += '; post-release motion UNKNOWN (no IMU samples after torque-off)'
    out['verdict'] = verdict
    # assistance
    arrest = None
    if have_post:
        m = src['post'] & (t > r1)
        tp, wp = t[m], w[m]
        if len(wp) > 3:
            k = int(np.argmax(wp))
            after = (tp > tp[k]) & (tp <= tp[k] + 0.3)
            if wp[k] > 30 and np.any(after) and wp[after].min() < 0.3 * wp[k]:
                arrest = (float(tp[k]), float(wp[k]), float(wp[after].min()))
    out['arrest'] = arrest
    note = (assist or '').strip() or ((log.get('trial') or {}).get('note') or '').strip()
    out['assist'] = note or 'none recorded'
    out['lines'] = lines
    return out


# ------------------------------------------------------------------------------------------------ SVG
def _esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def _nice_ticks(lo, hi, n=6):
    span = max(hi - lo, 1e-9)
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=mag * 10)
    a = math.ceil(lo / step) * step
    return [a + i * step for i in range(int((hi - a) / step + 1e-9) + 1)]


class Panel:
    n = 0

    def __init__(self, svg, x, y, w, h, xlim, ylim, ylabel, xlabel=True):
        self.s, self.x, self.y, self.w, self.h, self.xl, self.yl = svg, x, y, w, h, xlim, ylim
        s = self.s
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{SURF}" stroke="{GRID}"/>')
        for v in _nice_ticks(*ylim, n=5):
            py = self.Y(v)
            s.append(f'<line x1="{x}" x2="{x + w}" y1="{py:.1f}" y2="{py:.1f}" stroke="{GRID}" stroke-width="1"/>')
            s.append(f'<text x="{x - 6}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="{INK2}">{v:g}</text>')
        for v in _nice_ticks(*xlim, n=10):
            px = self.X(v)
            s.append(f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{y + h}" y2="{y + h + 4}" stroke="{INK2}"/>')
            if xlabel:
                s.append(f'<text x="{px:.1f}" y="{y + h + 16}" text-anchor="middle" font-size="11" fill="{INK2}">{v:g}</text>')
        s.append(f'<text x="{x - 44}" y="{y + h / 2:.1f}" transform="rotate(-90 {x - 44} {y + h / 2:.1f})" text-anchor="middle" '
                 f'font-size="12" fill="{INK}">{_esc(ylabel)}</text>')
        Panel.n += 1
        self.labels = []
        s.append(f'<clipPath id="clip{Panel.n}"><rect x="{x}" y="{y}" width="{w}" height="{h}"/></clipPath>')
        self.clip = f'clip-path="url(#clip{Panel.n})"'

    def X(self, v):
        return self.x + (v - self.xl[0]) / (self.xl[1] - self.xl[0]) * self.w

    def Y(self, v):
        return self.y + self.h - (v - self.yl[0]) / (self.yl[1] - self.yl[0]) * self.h

    def band(self, a, b, fill, label=None, hatch=False, row=0, opacity=0.9):
        a, b = max(a, self.xl[0]), min(b, self.xl[1])
        if b <= a:
            return
        f = 'url(#hatch)' if hatch else fill
        self.s.append(f'<rect x="{self.X(a):.1f}" y="{self.y}" width="{self.X(b) - self.X(a):.1f}" height="{self.h}" fill="{f}" '
                      f'opacity="{opacity}"/>')
        if label:                                  # drawn later (flush_labels), above every band
            right = self.X(a) > self.x + self.w - 260          # near the right edge: end the label at the edge
            xx, anc = (self.x + self.w - 4, 'end') if right else (self.X(a) + 4, 'start')
            self.labels.append(f'<text x="{xx:.1f}" y="{self.y + 14 + 14 * row}" text-anchor="{anc}" font-size="11" fill="{INK}" '
                               f'stroke="{SURF}" stroke-width="3" paint-order="stroke">{_esc(label)}</text>')

    def flush_labels(self):
        self.s.extend(self.labels)
        self.labels = []

    def line(self, t, y, color, width=2, dash=None, gap_s=GAP_S, step=False, title=None):
        t, y = np.asarray(t, float), np.asarray(y, float)
        keep = (t >= self.xl[0] - 0.05) & (t <= self.xl[1] + 0.05) & np.isfinite(y)
        t, y = t[keep], y[keep]
        if not len(t):
            return
        cuts = np.nonzero(np.diff(t) > gap_s)[0] + 1
        d = f' stroke-dasharray="{dash}"' if dash else ''
        for seg_t, seg_y in zip(np.split(t, cuts), np.split(y, cuts)):
            if step and len(seg_t) > 1:
                pts = []
                for i in range(len(seg_t)):
                    if i:
                        pts.append(f'{self.X(seg_t[i]):.1f},{self.Y(seg_y[i - 1]):.1f}')
                    pts.append(f'{self.X(seg_t[i]):.1f},{self.Y(seg_y[i]):.1f}')
            else:
                pts = [f'{self.X(a):.1f},{self.Y(b):.1f}' for a, b in zip(seg_t, seg_y)]
            if len(pts) == 1:
                self.s.append(f'<circle cx="{pts[0].split(",")[0]}" cy="{pts[0].split(",")[1]}" r="2" fill="{color}" {self.clip}/>')
                continue
            tt = f'<title>{_esc(title)}</title>' if title else ''
            self.s.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="{width}" '
                          f'stroke-linejoin="round" stroke-linecap="round"{d} {self.clip}>{tt}</polyline>')

    def hline(self, v, color, dash='4 3'):
        if self.yl[0] <= v <= self.yl[1]:
            self.s.append(f'<line x1="{self.x}" x2="{self.x + self.w}" y1="{self.Y(v):.1f}" y2="{self.Y(v):.1f}" stroke="{color}" '
                          f'stroke-width="1" stroke-dasharray="{dash}"/>')

    def vline(self, v, color, dash, label=None, row=0, top=False):
        if v is None or not self.xl[0] <= v <= self.xl[1]:
            return
        px = self.X(v)
        self.s.append(f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{self.y}" y2="{self.y + self.h}" stroke="{color}" stroke-width="1.5"'
                      + (f' stroke-dasharray="{dash}"' if dash else '') + '/>')
        if label:
            yy = self.y + 14 + 13 * row if top else self.y + self.h - 6 - 13 * row
            self.s.append(f'<text x="{px + 3:.1f}" y="{yy}" font-size="11" fill="{INK}" stroke="{SURF}" stroke-width="3" '
                          f'paint-order="stroke">{_esc(label)}</text>')


EV_STYLE = {'decision': (INK, '6 3', 'decision'), 'sent': (INK, None, 'torque-off sent'), 'confirmed': (INK2, '2 3', 'confirmed')}


def _legend(s, x, y, items):
    for i, (color, dash, width, text) in enumerate(items):
        yy = y + 16 * i
        d = f' stroke-dasharray="{dash}"' if dash else ''
        s.append(f'<line x1="{x}" x2="{x + 26}" y1="{yy}" y2="{yy}" stroke="{color}" stroke-width="{width}"{d}/>')
        s.append(f'<text x="{x + 32}" y="{yy + 4}" font-size="11" fill="{INK}">{_esc(text)}</text>')


def _wrap(text, n):
    import textwrap
    return textwrap.wrap(str(text), n) or ['']


def render_svg(log, an, title):
    W, X0, PW = 1200, 80, 860                    # width, plot left, plot width (legend column to the right)
    t0 = an['t0'] or 0.0
    ev = an['events']
    imu, _ = imu_series(log)
    ticks, _ = tick_series(log)
    rel = lambda v: None if v is None else v - t0
    td, ts, tc = (rel(ev[k]['t']) for k in ('decision', 'sent', 'confirmed'))
    t_last = max([v for v in (td, ts, tc) if v is not None] + ([float(ticks['t'][-1] - t0)] if ticks is not None else [0.0]))
    if imu is not None:
        t_last = max(t_last, float(imu['t'].max() - t0))
    speed = log.get('measured_forward_speed')
    speed_ok = isinstance(speed, dict) and speed.get('clock') == 'monotonic' and speed.get('t')
    # ---- header text (wrapped) -----------------------------------------------------------------------------------------
    hdr = [(17, 'bold', title), (13, 'normal', f'Stop reason: {ev["kind"].upper()}  |  {ev["reason"]}'),
           (14, 'bold', f'Before or after release? {an["verdict"]}')]
    hdr += [(12, 'normal', '    ' + ln) for ln in an.get('lines', [])]
    for k in ('decision', 'sent', 'confirmed'):
        e = ev[k]
        when = f't = {e["t"] - t0:.3f} s' if e['t'] is not None else '-' if str(e['how']).startswith('not applicable') else 'MISSING'
        if k != 'decision' and e['t'] is not None and ev['decision']['t'] is not None:
            when += f' ({1000 * (e["t"] - ev["decision"]["t"]):+.0f} ms after the decision)'
        name = ('walking loop finished' if (k == 'decision' and ev['kind'] == 'normal completion') else
                {'decision': 'watchdog decision', 'sent': 'torque-off sent', 'confirmed': 'torque-off confirmed'}[k])
        hdr.append((12, 'normal', f'{name}: {e["how"]}' if when == '-' else f'{name}: {when} - {e["how"]}'))
    if str(ev['confirmed']['how']).startswith('not applicable'):
        hdr.append((12, 'normal', 'passive IMU after torque-off: not applicable (torque was never enabled)'))
    else:
        hdr.append((12, 'normal', 'passive IMU after torque-off: ' + an['post_status'] + (
            f', {an.get("post_cover_s")} s covered after the read-back, max gap {an.get("post_max_gap_ms")} ms' if an['have_post']
            else ' - post-release motion UNKNOWN')))
    arrest = an.get('arrest')
    atxt = f'Assistance: {an["assist"]}.'
    if arrest:
        atxt += (f' Auto-check: forward pitch rate fell from {arrest[1]:.0f} to {arrest[2]:.0f} deg/s within 0.3 s of t = '
                 f'{arrest[0] - t0:.2f} s - consistent with a catch (hand or support line); check the video.')
    elif an['have_post']:
        atxt += ' Auto-check: no abrupt arrest of the forward pitch rate after release.'
    atxt += ' A hand catch or support-line load after release is not free fall.'
    hdr.append((12, 'bold' if arrest or an['assist'] != 'none recorded' else 'normal', atxt))
    hdr.append((12, 'normal', ('measured forward speed: plotted below (' + str(speed.get('source', '?')) + ', monotonic clock)') if speed_ok else
                ('measured forward speed: not available (no synchronized measurement in this log). The commanded '
                 f'{(log.get("trial") or {}).get("command_mps", "?")} m/s is a target and cannot show when the robot physically slowed.')))
    lines = []
    for size, weight, text in hdr:
        for i, piece in enumerate(_wrap(text, int(1150 / ((0.64 if weight == 'bold' else 0.56) * size)))):
            lines.append((size, weight, ('      ' if i else '') + piece))
    head = 18 + sum(int(1.45 * sz) for sz, _, _ in lines)
    view_h = 30 + 240 + 12 + 130 + 44
    H = head + 20 + 2 * view_h + (130 if speed_ok else 0) + 30 + 18 * 4
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="DejaVu Sans, Helvetica, Arial, sans-serif">',
         '<defs><pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
         f'<rect width="8" height="8" fill="{SHADE_GAP}"/><line x1="0" y1="0" x2="0" y2="8" stroke="#e7a3a3" stroke-width="2"/>'
         '</pattern></defs>', f'<rect width="{W}" height="{H}" fill="{SURF}"/>']
    y = 4
    for size, weight, text in lines:
        y += int(1.45 * size)
        s.append(f'<text x="20" y="{y}" font-size="{size}" font-weight="{weight}" fill="{INK}" xml:space="preserve">{_esc(text)}</text>')
    sent_lab = 'torque-off sent' + ('' if ts is not None else ' (NOT RECORDED)')
    dec_lab = 'walking loop finished' if ev['kind'] == 'normal completion' else 'watchdog decision'
    ev_lab = {'decision': dec_lab, 'sent': 'torque-off sent', 'confirmed': 'confirmed'}

    def view(y0, xlim, label, zoom):
        s.append(f'<text x="20" y="{y0 + 16}" font-size="14" font-weight="bold" fill="{INK}">{_esc(label)}</text>')
        ya, yb = y0 + 30, y0 + 30 + 240 + 12
        inwin = lambda tt: (tt - t0 >= xlim[0]) & (tt - t0 <= xlim[1])
        vals = []
        if ticks is not None:
            m = inwin(ticks['t'])
            for arr in (ticks['pitch'], ticks['tilt'], ticks['boundary']):
                vals += list(arr[m])
        if imu is not None:
            m = inwin(imu['t'])
            vals += list(imu['pitch'][m]) + list(imu['tilt'][m])
        vals = [v for v in vals if np.isfinite(v)] or [0.0, 16.0]
        lo, hi = min(min(vals), 0.0), max(max(vals), 16.0)
        pad = 0.06 * (hi - lo)
        A = Panel(s, X0, ya, PW, 240, xlim, (lo - pad, hi + pad), 'angle (deg)', xlabel=False)
        rv = list(imu['rate'][inwin(imu['t'])]) if imu is not None else (list(ticks['rate'][inwin(ticks['t'])]) if ticks is not None else [])
        rv = [v for v in rv if np.isfinite(v)] or [-10.0, 10.0]
        rl, rh = min(min(rv), -10.0), max(max(rv), 10.0)
        rp = 0.08 * (rh - rl)
        B = Panel(s, X0, yb, PW, 130, xlim, (rl - rp, rh + rp), 'pitch rate (deg/s)')
        s.append(f'<text x="{X0 + PW / 2}" y="{yb + 130 + 32}" text-anchor="middle" font-size="12" fill="{INK}">time since the '
                 f'first walking tick (s, monotonic clock)</text>')
        end_post = float(imu['t'][imu['post']].max() - t0) if (an['have_post'] and imu is not None) else None
        RW = ev['release_window']
        for P in (A, B):
            lab = (P is A) and zoom
            if tc is not None and end_post is not None:
                P.band(tc, end_post, SHADE_OFF, 'torque OFF: passive samples' if lab else None, row=1)
            tt = (imu['t'] - t0) if imu is not None else ((ticks['t'] - t0) if ticks is not None else np.array([]))
            for i in np.nonzero(np.diff(tt) > GAP_S)[0]:          # no IMU samples (rejected / failed reads, not retained)
                P.band(float(tt[i]), float(tt[i + 1]), None, 'no IMU samples' if lab and tt[i + 1] - tt[i] > 0.3 else None,
                       hatch=True, row=2)
            if len(tt) and tt[-1] < xlim[1] - 0.01:
                P.band(float(tt[-1]), xlim[1], None, ('no IMU samples retained' + ('' if an['have_post'] else
                                                     ': post-release motion UNKNOWN')) if lab else None, hatch=True, row=2)
            if ts is None and RW is not None:
                P.band(RW[0] - t0, RW[1] - t0, '#ffe8a3', 'release time not logged: somewhere in here' if lab else None, row=0,
                       opacity=0.75)
            if tc is None and td is not None:
                P.band(td, xlim[1], None, 'torque-off not confirmed / not recorded' if lab else None, hatch=True, row=3)
        A.hline(0.0, INK2, '1 3')
        B.hline(0.0, INK2, '1 3')
        if ticks is not None:
            A.line(ticks['t'] - t0, ticks['boundary'], INK, 1.5, dash='5 3', step=True, gap_s=0.06, title='watchdog boundary')
            A.line(ticks['t'] - t0, ticks['tilt'], C_TILT, 2, gap_s=0.06, title='total tilt (tick)')
        if imu is not None:
            pre, pst = ~imu['post'], imu['post']
            A.line(imu['t'][pre] - t0, imu['pitch'][pre], C_PITCH, 2, title='forward pitch')
            A.line(imu['t'][pst] - t0, imu['tilt'][pst], C_TILT, 2, dash='5 3', title='total tilt (passive)')
            A.line(imu['t'][pst] - t0, imu['pitch'][pst], C_PITCH, 2, dash='5 3', title='forward pitch (passive)')
            B.line(imu['t'][pre] - t0, imu['rate'][pre], C_RATE, 2, title='forward pitch rate')
            B.line(imu['t'][pst] - t0, imu['rate'][pst], C_RATE, 2, dash='5 3', title='forward pitch rate (passive)')
        elif ticks is not None:
            A.line(ticks['t'] - t0, ticks['pitch'], C_PITCH, 2, gap_s=0.06)
            B.line(ticks['t'] - t0, ticks['rate'], C_RATE, 2, gap_s=0.06)
        if an.get('envelope_dps') is not None:
            B.hline(an['envelope_dps'], C_RATE, '2 4')
        ft = log.get('fault_tick') or {}
        if ft.get('tilt_deg') is not None and td is not None:
            s.append(f'<circle cx="{A.X(td):.1f}" cy="{A.Y(ft["tilt_deg"]):.1f}" r="4" fill="{C_TILT}" stroke="{SURF}" stroke-width="2">'
                     f'<title>fault tick tilt {ft["tilt_deg"]} deg, boundary {ft.get("tilt_boundary_deg")}</title></circle>')
        on = an.get('onset')
        if on:
            B.vline(on['t'] - t0, C_RATE, '2 2', 'start of the rise' if zoom else None, row=0, top=True)
        for r_, k in enumerate(('decision', 'sent', 'confirmed')):
            col, dash, lab = EV_STYLE[k]
            A.vline(rel(ev[k]['t']), col, dash, ev_lab[k] if zoom else None, row=r_)
            B.vline(rel(ev[k]['t']), col, dash)
        A.flush_labels()
        B.flush_labels()
        lx = X0 + PW + 18
        _legend(s, lx, ya + 12, [(C_PITCH, None, 2, 'forward pitch (IMU)'), (C_TILT, None, 2, 'total tilt (tick)'),
                                  (INK, '5 3', 1.5, 'watchdog boundary'), (C_PITCH, '5 3', 2, 'dashed: after torque-off')])
        for i, piece in enumerate(_wrap(an['boundary_label'] or '', 40)):
            s.append(f'<text x="{lx}" y="{ya + 90 + 14 * i}" font-size="11" fill="{INK2}">{_esc(piece)}</text>')
        items = [(C_RATE, None, 2, 'forward pitch rate (+ = forward)'), (INK, '6 3', 1.5, dec_lab),
                 (INK, None, 1.5, sent_lab), (INK2, '2 3', 1.5, 'torque-off confirmed')]
        if an.get('envelope_dps') is not None:
            items.append((C_RATE, '2 4', 1, f'walking envelope {an["envelope_dps"]:g} deg/s'))
        _legend(s, lx, yb + 12, items)
        return y0 + view_h

    y = head + 20
    y = view(y, (0.0, max(1.0, t_last + 0.1)), 'Full run', False)
    if speed_ok:
        ts_ = np.array(speed['t'], float) - t0
        S = Panel(s, X0, y, PW, 90, (0.0, max(1.0, t_last + 0.1)), (min(0.0, min(speed['mps'])), max(0.05, max(speed['mps']))),
                  'measured m/s')
        S.line(ts_, speed['mps'], C_SPEED, 2, gap_s=0.5)
        y += 130
    anchor = td if td is not None else (tc if tc is not None else t_last)
    lo_z = max(0.0, anchor - 1.5)
    hi_z = max([v for v in (tc, ts, td) if v is not None] + [anchor]) + (POST_STOP_S + 0.2 if an['have_post'] else 0.5)
    y = view(y, (lo_z, hi_z), f'Zoom around the stop ({lo_z:.2f} .. {hi_z:.2f} s)', True) + 10
    notes = ['forward pitch / pitch rate / passive tilt: 100 Hz IMU (gravity = reader complementary filter, tau 0.5 s); tilt and '
             'boundary: per 50 Hz tick, at the IMU sample the watchdog used',
             'pitch rate = gyro y in the robot frame (sensor_to_robot), + = tipping forward; order test: rise start +- (sample '
             f'spacing + {1000 * SENSOR_LAG_S:.0f} ms) vs the release window (+ {1000 * SERVO_REACT_S:.0f} ms servo allowance); '
             'hatched = no data'] + an.get('imu_notes', [])
    for n_ in notes:
        for piece in _wrap(n_, 190):
            s.append(f'<text x="20" y="{y}" font-size="11" fill="{INK2}">{_esc(piece)}</text>')
            y += 15
    s.append('</svg>')
    s[0] = s[0].replace(f'height="{H}" viewBox="0 0 {W} {H}"', f'height="{y + 10}" viewBox="0 0 {W} {y + 10}"')
    s[2] = f'<rect width="{W}" height="{y + 10}" fill="{SURF}"/>'
    return '\n'.join(s) + '\n'


def write_plot(json_path, log=None, assist=None, out=None):
    """<log>.svg beside the JSON (or `out`). The JSON is only read. Returns (svg path, analysis)."""
    json_path = Path(json_path)
    if log is None:
        log = json.loads(json_path.read_text())
    an = analyse(log, assist)
    walker = (log.get('args') or {}).get('walker') or (log.get('policy') or {}).get('walker') or '?'
    title = f'{walker} powered floor walk | {json_path.name}' + (' | SIMULATED (--fake)' if log.get('fake') else '')
    svg = render_svg(log, an, title)
    dest = Path(out) if out else json_path.with_suffix('.svg')
    dest.write_text(svg)
    return dest, an


def summary_line(an):
    ev = an['events']
    return f"FLOOR STOP PLOT: {ev['kind']}; before or after release: {an['verdict']}"
