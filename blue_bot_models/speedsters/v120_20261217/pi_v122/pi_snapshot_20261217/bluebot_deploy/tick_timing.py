"""Lightweight per-tick timing capture for the 50 Hz PPO loop (2026-12-08). Diagnostics only: nothing here feeds control,
safety or the gate, and nothing is printed per tick.

Per tick (one small tuple, a few microseconds):
  k, start_late_ms   - start of the tick relative to its 20 ms slot
  work_ms            - wall time of the tick's work (tick start -> the deadline check)
  end_late_ms        - work end relative to the tick's deadline (> 0 = an overrun)
  cpu_ms             - CPU time of the CONTROL THREAD itself during the work (time.thread_time). work_ms >> cpu_ms means the
                       thread was waiting (GIL held by another thread, or preempted); cpu_ms ~ work_ms means it was computing
  vcsw, ivcsw        - voluntary / involuntary context switches of the control thread during the work (getrusage
                       RUSAGE_THREAD): voluntary = it blocked (e.g. waiting for the GIL), involuntary = the kernel preempted it
  wake_over_ms       - how late the sleep after the work returned (0 when there was no sleep)
  minflt, majflt     - (2026-12-13) minor / major page faults of the control thread during the work, from the SAME getrusage call
                       as vcsw / ivcsw (no extra system call). majflt > 0 = the thread waited for a page from swap (zram) or disk;
                       a burst of minflt with high cpu_ms = memory being re-mapped / reclaimed. Appended AFTER wake_over_ms so the
                       column positions of older logs (8 columns) are unchanged; readers should use 'columns'.
Garbage-collector passes during the loop (any thread): (tick, generation, ms, thread name).
"""
import gc
import resource
import threading
import time

COLUMNS = ['k', 'start_late_ms', 'work_ms', 'end_late_ms', 'cpu_ms', 'vcsw', 'ivcsw', 'wake_over_ms', 'minflt', 'majflt']
_RT = getattr(resource, 'RUSAGE_THREAD', None)


def _ru():
    if _RT is None:
        return 0, 0, 0, 0
    r = resource.getrusage(_RT)             # one system call; the fault counters come with it
    return r.ru_nvcsw, r.ru_nivcsw, r.ru_minflt, r.ru_majflt


class TickTiming:
    def __init__(self, dt):
        self.dt = dt
        self.rows, self.gc = [], []
        self.k = -1
        self._main = threading.get_ident()
        self._gc_start = None
        gc.callbacks.append(self._gc_cb)

    def _gc_cb(self, phase, info):
        now = time.perf_counter()
        if phase == 'start':
            self._gc_start = now
        elif self._gc_start is not None:
            th = 'control' if threading.get_ident() == self._main else threading.current_thread().name
            self.gc.append((self.k, info.get('generation'), round(1000 * (now - self._gc_start), 2), th))
            self._gc_start = None

    def begin(self, k, tick0, slot0):
        self.k = k
        self._t0, self._slot0 = tick0, slot0
        self._cpu0 = time.thread_time()
        self._ru0 = _ru()

    def end(self, t_end, deadline):
        """call right before the deadline check; returns the row index (for wake())"""
        v, iv, mn, mj = _ru()
        r0 = self._ru0
        self.rows.append([self.k, round(1000 * (self._t0 - self._slot0), 2), round(1000 * (t_end - self._t0), 2),
                          round(1000 * (t_end - deadline), 2), round(1000 * (time.thread_time() - self._cpu0), 2),
                          v - r0[0], iv - r0[1], 0.0, mn - r0[2], mj - r0[3]])

    def wake(self, overshoot_s):
        if self.rows:
            self.rows[-1][7] = round(1000 * overshoot_s, 2)

    def close(self):
        try:
            gc.callbacks.remove(self._gc_cb)
        except ValueError:
            pass

    def record(self, ticks=None, top=8):
        """the log entry: all rows, GC passes, and the late ticks with the existing stage timings joined in"""
        late = []
        for r in self.rows:
            if r[3] > 0:
                d = dict(zip(COLUMNS, r))
                if ticks is not None and r[0] < len(ticks):
                    d['stages_ms'] = ticks[r[0]].get('cpu_ms')
                d['gc'] = [g for g in self.gc if g[0] == r[0]]
                late.append(d)
        fl = {'minflt': sum(r[8] for r in self.rows), 'majflt': sum(r[9] for r in self.rows),
              'ticks_with_majflt': sum(1 for r in self.rows if r[9] > 0)}
        return {'columns': COLUMNS, 'rows': self.rows, 'gc': self.gc, 'late_ticks': late, 'page_faults': fl,
                'note': 'end_late_ms > 0 = overrun; work_ms >> cpu_ms = control thread waiting (GIL / preemption); '
                        'minflt / majflt = page faults of the control thread during the work (majflt = waited for swap / disk)'}

    @staticmethod
    def summary_text(rec, top=5):
        late = sorted(rec.get('late_ticks', []), key=lambda d: -d['end_late_ms'])[:top]
        gcs = rec.get('gc', [])
        g = f"; GC passes {len(gcs)} (max {max(x[2] for x in gcs):.1f} ms)" if gcs else '; GC passes 0'
        if not late:
            return f"TICK TIMING: no late tick{g}{TickTiming._flt_text(rec)}"
        parts = []
        for d in late:
            st = d.get('stages_ms') or {}
            parts.append(f"k={d['k']} late {d['end_late_ms']:.1f} ms (start +{d['start_late_ms']:.1f}, work {d['work_ms']:.1f}, "
                         f"thread CPU {d['cpu_ms']:.1f}, csw {d['vcsw']}/{d['ivcsw']}"
                         + (f", faults {d['minflt']}/{d['majflt']}" if 'majflt' in d else '') + ", stages "
                         + '/'.join(f"{v:.1f}" for v in st.values()) + (f", GC {d['gc']}" if d['gc'] else '') + ')')
        return f"TICK TIMING: {len(rec['late_ticks'])} late tick(s){g}{TickTiming._flt_text(rec)}: " + '; '.join(parts)

    @staticmethod
    def _flt_text(rec):
        f = rec.get('page_faults')                  # absent in logs before 2026-12-13
        return f"; page faults minor {f['minflt']} / major {f['majflt']} ({f['ticks_with_majflt']} tick(s) with major)" if f else ''


# ---------------------------------------------------------------------------------------------- garbage collector hold
# 2026-12-08 (verified on the Pi, V13 Clearance torque-off rehearsals): CPython's automatic collector ran a generation-1
# pass of 11-14 ms every ~3.3 s of the loop, at a deterministic point (~t = 3.4-3.6 s). On the control thread it put
# a tick past its 20 ms deadline (overrun); on the IMU / bus thread it held the GIL while the control thread slept, so
# the next tick woke up to 12.6 ms late. The collector is process-wide, so powered runs are affected the same way.
# Automatic collection is therefore held from the first tick until after TORQUE OFF (gc_release() in the launcher's
# final cleanup), then one full collection runs and the previous state is restored. Reference counting still frees
# everything that is not in a reference cycle; the cycles found at release are counted in the log.
_gc_held = None


def gc_hold():
    """stop automatic garbage collection (all threads) for the timed loop; idempotent"""
    global _gc_held
    if _gc_held is None:
        _gc_held = gc.isenabled()
        gc.disable()


def gc_release():
    """after TORQUE OFF: one full collection, then restore. -> {'collected', 'ms'} or None if nothing was held"""
    global _gc_held
    if _gc_held is None:
        return None
    mono, t0 = time.monotonic(), time.perf_counter()
    n = gc.collect()
    ms = round(1000 * (time.perf_counter() - t0), 1)
    if _gc_held:
        gc.enable()
    _gc_held = None
    return {'collected_objects': n, 'ms': ms, 'mono': round(mono, 4)}
