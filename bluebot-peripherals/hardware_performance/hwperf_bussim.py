"""Discrete-event model of the walker's servo-bus thread (bluebot_deploy/single_bus.py), for 1..N independent buses.

Per bus (one half-duplex serial line, one adapter, one thread), exactly the single_bus.py priority order:
  1. a new batch of targets (submitted by the 50 Hz loop after its compute time) is written first: the bus is busy for
     write_call + n_servos x 10 bytes x 10 bits / baud (the bytes occupy the wire; the next request queues behind them);
  2. otherwise one status read (temperature or voltage, alternating) when STATUS_PERIOD_S has elapsed;
  3. otherwise the next position read, round robin over this bus's servos.
A read takes a random transaction time drawn from a lognormal fitted to the measured position-read times. A failed
read (probability p_err) produces no sample and holds the bus for the serial timeout (20 ms in hardware_config.json).

Outputs per scenario: per-joint feedback rate, feedback age at the tick, same-joint gap, command latency (submit ->
that servo's frame fully on the wire), and the probability that ONE dropped reply makes that joint's gap exceed the
walker's 120 ms stale limit. Pure numpy, deterministic seed.
"""
import math

import numpy as np

FRAME_BITS = 10 * 10            # one 10-byte MOVE frame, 10 bits per byte


def lognormal_from_p50_p90(p50, p90):
    mu = math.log(p50)
    sigma = max((math.log(p90) - mu) / 1.2816, 1e-3)
    return mu, sigma


def empirical_sampler(hist_1ms, max_ms=9):
    """Read-time sampler from the measured inter-read histogram (1 ms bins), keeping only intervals below max_ms (a
    read with no write slot in between); uniform within a bin."""
    h = np.asarray(hist_1ms[:max_ms], float)
    p = h / h.sum()
    pool_rng = np.random.default_rng(7)
    state = {'pool': None, 'i': 0}

    def draw(rng):
        if state['pool'] is None or state['i'] >= state['pool'].size:
            state['pool'] = pool_rng.choice(len(p), size=100000, p=p) + pool_rng.random(100000)
            state['i'] = 0
        x = state['pool'][state['i']]
        state['i'] += 1
        return float(x)
    return draw


def simulate_bus(n_servos, read_mu, read_sigma, seconds=120.0, tick_s=0.02, compute_ms=(4.8, 1.0),
                 status_period_s=0.1, baud=115200, write_call_ms=0.2, p_err=0.0, timeout_ms=20.0,
                 read_floor_ms=None, seed=1, force_error_every=None, sampler=None, read_scale=1.0, snap_ms=0.0):
    """One bus. Returns raw arrays (stamps per servo, ages at ticks, command latencies, error gaps)."""
    rng = np.random.default_rng(seed)
    frame_ms = FRAME_BITS / baud * 1000
    t = 0.0
    T = seconds * 1000
    tick = tick_s * 1000
    stamps = [[] for _ in range(n_servos)]
    last = [-1e9] * n_servos
    rr = 0
    last_status = -1e9
    next_tick_k = 0
    pending = None            # submit time of the pending batch
    ages, cmd_lat, waits = [], [], []
    err_marks = []            # (servo, time of the failed read)
    n_pos = 0
    n_reads_total = 0

    def draw():
        x = sampler(rng) if sampler else rng.lognormal(read_mu, read_sigma)
        x *= read_scale
        return max(x, read_floor_ms) if read_floor_ms else x

    while t < T:
        # advance tick bookkeeping: ticks whose start passed -> record ages; their batch submits after compute
        while next_tick_k * tick <= t:
            tk = next_tick_k * tick
            sub = tk + max(0.5, rng.normal(*compute_ms))
            ages.append((tk + min(snap_ms, sub - tk), sub))   # observation snapshot (tick + snap_ms); age stamped at the command (log age_ms)
            pending = sub if pending is None else min(pending, sub)   # a newer batch replaces an unsent one
            next_tick_k += 1
        if pending is not None and pending <= t:
            waits.append(t - pending)
            for i in range(n_servos):
                cmd_lat.append(t - pending + write_call_ms + (i + 1) * frame_ms)
            t += write_call_ms + n_servos * frame_ms
            pending = None
            continue
        if pending is not None and pending > t and pending - t < 0.05:
            t = pending
            continue
        if t - last_status >= status_period_s * 1000:
            last_status = t
            t += draw() if rng.random() >= p_err else timeout_ms
            n_reads_total += 1
            continue
        fail = rng.random() < p_err
        if force_error_every and n_pos and n_pos % force_error_every == 0:
            fail = True
        if fail:
            err_marks.append((rr, t))
            t += timeout_ms
        else:
            t += draw()
            stamps[rr].append(t)
            last[rr] = t
        n_pos += 1
        n_reads_total += 1
        rr = (rr + 1) % n_servos
    st = [np.array(x) for x in stamps]
    snap = np.array([a for a, _ in ages[5:]])
    meas_t = np.array([b for _, b in ages[5:]])
    age_rows = []
    for x in st:
        k = np.searchsorted(x, snap, side='right') - 1
        a = np.where(k >= 0, meas_t - x[np.maximum(k, 0)], np.nan)
        age_rows.append(a)
    ages_arr = np.array(age_rows).T
    return {'stamps': st, 'ages': ages_arr, 'cmd_lat': np.array(cmd_lat),
            'write_wait': np.array(waits), 'err_marks': err_marks, 'seconds': seconds, 'n_pos': n_pos,
            'ticks': next_tick_k}


def summarize(buses, tick_s=0.02, stale_ms=120.0):
    """Combine one or more independent buses into the walker's view of all joints."""
    gaps, hz, ages = [], [], []
    n_pos, ticks = 0, None
    for b in buses:
        for s in b['stamps']:
            if s.size > 2:
                g = np.diff(s)
                gaps.append(g)
                hz.append((s.size - 1) / ((s[-1] - s[0]) / 1000))
        ages.append(b['ages'].ravel())
        n_pos += b['n_pos']
        ticks = b['ticks'] if ticks is None else min(ticks, b['ticks'])
    g = np.concatenate(gaps)
    a = np.concatenate(ages)
    a = a[np.isfinite(a)]
    cl = np.concatenate([b['cmd_lat'] for b in buses])
    ww = np.concatenate([b['write_wait'] for b in buses])
    return {'reads_per_tick_total': round(n_pos / ticks, 2), 'per_joint_hz': round(float(np.mean(hz)), 1),
            'gap_ms': {'p50': round(float(np.percentile(g, 50)), 1), 'p95': round(float(np.percentile(g, 95)), 1),
                       'p99': round(float(np.percentile(g, 99)), 1), 'max': round(float(g.max()), 1)},
            'age_ms': {'p50': round(float(np.percentile(a, 50)), 1), 'p95': round(float(np.percentile(a, 95)), 1),
                       'p99': round(float(np.percentile(a, 99)), 1)},
            'cmd_latency_ms': {'mean': round(float(cl.mean()), 2), 'p99': round(float(np.percentile(cl, 99)), 2),
                               'max_servo_mean': round(float(np.mean(cl.reshape(-1, len(buses[0]['stamps']))[:, -1])), 2)},
            'write_wait_ms': {'p50': round(float(np.percentile(ww, 50)), 2), 'p99': round(float(np.percentile(ww, 99)), 2)}}


def p_stale_given_one_drop(n_buses, n_per_bus, read_mu, read_sigma, stale_ms=120.0, seconds=200.0, **kw):
    """Force a dropped reply every ~97 reads (no other errors) and measure the gap that each drop causes for the
    affected joint; returns the fraction of drops whose gap exceeds stale_ms, and the gap distribution."""
    over, gl = 0, []
    for bi in range(n_buses):
        b = simulate_bus(n_per_bus, read_mu, read_sigma, seconds=seconds, force_error_every=97, seed=11 + bi, **kw)
        for sid, te in b['err_marks']:
            s = b['stamps'][sid]
            k = np.searchsorted(s, te)
            if 0 < k < s.size:
                gap = s[k] - s[k - 1]
                gl.append(gap)
                over += gap > stale_ms
    gl = np.array(gl)
    return {'p_stale': round(over / max(len(gl), 1), 3), 'gap_after_drop_ms_p50': round(float(np.median(gl)), 1),
            'gap_after_drop_ms_max': round(float(gl.max()), 1), 'n_drops': int(len(gl))}


def scenario(name, n_buses, n_per_bus, p50=4.4, p90=5.1, p_err=0.0, compute_ms=(4.8, 1.0), seconds=120.0, note='',
             **kw):
    mu, sg = lognormal_from_p50_p90(p50, p90)
    buses = [simulate_bus(n_per_bus, mu, sg, seconds=seconds, p_err=p_err, compute_ms=compute_ms, seed=3 + i, **kw)
             for i in range(n_buses)]
    out = {'name': name, 'buses': n_buses, 'servos_per_bus': n_per_bus, 'read_ms_p50': p50, 'read_ms_p90': p90,
           'note': note}
    out.update(summarize(buses))
    out['one_drop'] = p_stale_given_one_drop(n_buses, n_per_bus, mu, sg, compute_ms=compute_ms, **kw)
    return out
