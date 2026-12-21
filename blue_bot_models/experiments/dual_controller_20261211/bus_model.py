#!/usr/bin/env python3
"""Servo-bus timing model for the dual-controller study (SIMULATION ONLY, 12-11).

One BusTimeline per USB servo controller. Each controller runs its own bus thread exactly like the Pi's single_bus.py loop:
continuous round-robin POSITION reads of its own servos, a STATUS read (temperature / voltage) every `status_every` position reads,
and once per 20 ms control tick a WRITE of its servos' new targets, which waits for the read in progress (a transaction is never
interrupted). Read durations are drawn from a mixture fitted to the Pi's measured position-read times (p50 5.2 ms, p90 10.7 ms,
max 15-24 ms; 11 real floor logs, phase1_log_stats.json), scaled per configuration to reach its target per-servo feedback rate.

Separated on purpose (user: "separate communication delay from physical motor response delay"):
  communication  = write wait + USB packet + the board forwarding the frame to the servo ((position in batch + 1) x 0.87 ms at 115200)
                   and, for feedback, the read transaction (the servo samples ~1.5 ms after the request; the reply arrives at its end)
  motor response = the servo's own DEAD time (per episode 30-70 ms, the simulator's existing calibrated value) + the motor dynamics
                   (MuJoCo actuator, unchanged). Neither depends on the number of controllers.

Configurations (per-servo feedback rate; the episode's position inside the range follows the existing per-episode bus draw so paired
episodes keep their order):
  A  one controller, 8 servos, measured read-time mixture (scale 1.0)            -> calibrated to the logs (~16.4 Hz)
  B  two controllers x 4 servos, conservative 24-26 Hz (USB / GIL contention slows each read ~1.3x)
  C  two controllers x 4 servos, expected 30-33 Hz (each read as fast as today)
  D  two controllers x 4 servos, optimistic 38-40 Hz (fewer slow reads than today; the timing ceiling is ~44 Hz, see report)
"""
import math

import numpy as np

FRAME_S = 10 * 10 / 115200            # one 10-byte move frame from the board to a servo (the simulator's existing value)
WRITE_USB_S = 0.0003                  # one USB packet with the batch (measured bus time share of writes 1.4 %)
SAMPLE_S = 0.0015                     # servo samples its position this long after the request starts
STATUS_S = 0.0072                     # measured status-read transaction (cycles status_ms 7.16)
MIX = ((0.70, 'n', 5.2, 0.35), (0.27, 'n', 10.6, 0.5), (0.03, 'u', 12.0, 24.0))   # ms; fitted to p50 5.2 / p90 10.7 / max 15-24
MEAN_READ_MS = sum(w * (a if k == 'n' else 0.5 * (a + b)) for w, k, a, b in MIX)

CONFIGS = {
    'A': {'controllers': [list(range(8))], 'hz': (15.8, 17.0), 'doc': 'current: one controller, 8 servos (measured behaviour)'},
    'B': {'controllers': [[0, 1, 2, 3], [4, 5, 6, 7]], 'hz': (24.0, 26.0), 'doc': 'two controllers x 4 servos, conservative ~25 Hz'},
    'C': {'controllers': [[0, 1, 2, 3], [4, 5, 6, 7]], 'hz': (30.0, 33.0), 'doc': 'two controllers x 4 servos, expected 30-33 Hz'},
    'D': {'controllers': [[0, 1, 2, 3], [4, 5, 6, 7]], 'hz': (38.0, 40.0), 'doc': 'two controllers x 4 servos, optimistic ~40 Hz'},
}
STATUS_PER_SERVO_HZ = 9.7 / 8         # measured: 100 status reads in 10.35 s over 8 servos


def scale_for(hz, n_servos, status_every):
    """read-duration scale that gives `hz` position reads per servo per second (writes ~1.4 %, status reads included)."""
    per_read_budget = (1.0 - 0.014) / (hz * n_servos)                      # s of bus time per position read incl. its status share
    status_share = STATUS_S / status_every
    return max(0.2, (per_read_budget - status_share) / (MEAN_READ_MS / 1000))


class BusTimeline:
    def __init__(self, servos, hz, rng, t0=0.0):
        self.servos, self.rng = list(servos), rng
        n = len(self.servos)
        self.status_every = max(2, int(round(hz * n / (STATUS_PER_SERVO_HZ * n))))
        self.scale = scale_for(hz, n, self.status_every)
        self.t_free = t0 + float(rng.uniform(0.0, 0.006))      # random phase: the two controllers are not synchronised
        self.rr = int(rng.integers(n))
        self.n_reads = 0

    def _read_s(self):
        u, acc = self.rng.random(), 0.0
        for w, k, a, b in MIX:
            acc += w
            if u <= acc:
                ms = self.rng.normal(a, b) if k == 'n' else self.rng.uniform(a, b)
                return max(0.002, ms / 1000 * self.scale)
        return MEAN_READ_MS / 1000 * self.scale

    def tick(self, t0, dt, t_write, targets, dead):
        """one control tick [t0, t0 + dt): returns (reads [(t_sample, t_stamp, joint)], writes [(t_arrive_incl_dead, joint, value)],
        write_wait_s). The write is inserted when the bus is free after t_write; reads fill the rest of the tick."""
        reads, writes, ww = [], [], None
        t_end = t0 + dt
        wrote = False
        while True:
            if not wrote and self.t_free >= t_write:
                # the write waits for the transaction in progress, but at most one NORMAL read: the Pi measured write waits
                # p50 0.35-2.5 / p99 <= 5 ms although slow reads take 10-24 ms (the batch goes out between a slow read's retries)
                ws = max(t_write, min(self.t_free, max(t_write, getattr(self, '_cur_start', t_write) + 0.0052 * self.scale)))
                ww = ws - t_write
                if ws < self.t_free:                          # the slow read finishes after the write
                    self.t_free += WRITE_USB_S
                for p, j in enumerate(self.servos):
                    writes.append((ws + WRITE_USB_S + (p + 1) * FRAME_S + dead, j, targets[j]))
                self.t_free = max(self.t_free, ws + WRITE_USB_S)
                wrote = True
                continue
            if self.t_free >= t_end:
                break
            if self.n_reads and self.n_reads % self.status_every == 0 and getattr(self, '_last_status', -1) != self.n_reads:
                self._last_status = self.n_reads
                self.t_free += STATUS_S * self.scale
                continue
            start = self.t_free
            self._cur_start = start
            d = self._read_s()
            j = self.servos[self.rr]
            self.rr = (self.rr + 1) % len(self.servos)
            self.n_reads += 1
            self.t_free = start + d
            reads.append((start + min(SAMPLE_S, 0.5 * d), start + d, j))
        if not wrote:                                         # the bus was busy past the tick end: write as soon as it frees
            ws = self.t_free
            ww = ws - t_write
            for p, j in enumerate(self.servos):
                writes.append((ws + WRITE_USB_S + (p + 1) * FRAME_S + dead, j, targets[j]))
            self.t_free = ws + WRITE_USB_S
        return reads, writes, ww


def simulate(cfg, seconds=600.0, seed=1, hz=None):
    """bus-only simulation: per-servo read gaps, feedback age at the tick, write waits, stale (> 120 ms) events per minute."""
    C = CONFIGS[cfg]
    rng = np.random.default_rng(seed)
    hz = hz if hz is not None else float(np.mean(C['hz']))
    buses = [BusTimeline(s, hz, rng) for s in C['controllers']]
    dt, last = 0.02, np.full(8, 0.0)
    gaps, ages, waits, stale = [[] for _ in range(8)], [], [], 0
    stamps = [[] for _ in range(8)]
    pending = []
    for k in range(int(seconds / dt)):
        t0 = k * dt
        for b in buses:
            r, w, ww = b.tick(t0, dt, t0 + 0.0025, np.zeros(8), 0.05)
            waits.append(ww)
            pending += r
        pending.sort()
        keep = []
        for ts, tst, j in pending:
            if tst <= t0 + dt:
                stamps[j].append(tst)
            else:
                keep.append((ts, tst, j))
        pending = keep
        tick = t0 + dt
        for j in range(8):
            if stamps[j]:
                ages.append(tick - stamps[j][-1])
                if tick - stamps[j][-1] > 0.12:
                    stale += 1
    for j in range(8):
        s = np.asarray(stamps[j])
        gaps[j] = np.diff(s) * 1000
    g = np.concatenate(gaps)
    hzm = np.mean([len(stamps[j]) / seconds for j in range(8)])
    return {'cfg': cfg, 'hz_target': hz, 'hz_measured': float(hzm), 'gap_ms': np.percentile(g, [5, 50, 95, 99]).round(1).tolist() + [round(float(g.max()), 1)],
            'p_gap_gt_120': float((g > 120).mean()), 'age_ms': np.percentile(np.asarray(ages) * 1000, [50, 95]).round(1).tolist(),
            'write_wait_ms': np.percentile(np.asarray(waits) * 1000, [50, 99]).round(2).tolist(), 'stale_ticks_per_min': stale / (seconds / 60),
            'scale': [round(b.scale, 3) for b in buses], 'status_every': [b.status_every for b in buses]}


if __name__ == '__main__':
    import json
    for c in CONFIGS:
        print(json.dumps(simulate(c)))
