"""System state before and after a PPO run (2026-12-13). Diagnostics only: nothing here feeds control, safety or the gate.

Called OUTSIDE the 50 Hz loop: once before it (after the last pre-loop watchdog feed, before the bus thread starts) and once
after TORQUE OFF. No file is read and no process is started inside the loop. Every source is optional; a missing or failing
source becomes None (or an 'error' text), and a failure never raises.

Recorded:
  memory      MemAvailable / MemFree / SwapTotal / SwapFree (MB)                                       /proc/meminfo
  vmstat      pswpin / pswpout (swap pages), pgmajfault, pgfault, allocstall_* (direct-reclaim stalls),
              pgscan_direct / pgscan_kswapd (pages scanned by reclaim)                                 /proc/vmstat
  pressure    PSI 'some' / 'full' total stall microseconds for cpu / memory / io; None when the kernel has PSI
              disabled (Raspberry Pi OS: CONFIG_PSI_DEFAULT_DISABLED=y, enabled only by 'psi=1' on the kernel command line)
  cpu         governor, current frequency of every CPU (kHz), cpufreq time_in_state (10 ms units) and total_trans
  thermal     SoC temperature (deg C)                                                                     thermal_zone0
  throttle    'vcgencmd get_throttled' (bounded by a 0.2 s timeout) and the rpi_volt under-voltage alarm (sysfs)
  loadavg     /proc/loadavg
delta(before, after) gives the change over the run (the counters are cumulative since boot).
"""
import glob
import subprocess
import time

VMSTAT_KEYS = ('pswpin', 'pswpout', 'pgmajfault', 'pgfault', 'pgscan_direct', 'pgscan_kswapd')
VCGENCMD_TIMEOUT_S = 0.2
THROTTLE_BITS = {0: 'under-voltage now', 1: 'ARM frequency capped now', 2: 'throttled now', 3: 'soft temperature limit now',
                 16: 'under-voltage occurred', 17: 'ARM frequency capping occurred', 18: 'throttling occurred',
                 19: 'soft temperature limit occurred'}


def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _meminfo():
    s = _read('/proc/meminfo')
    if s is None:
        return None
    kb = {}
    for line in s.splitlines():
        k, _, v = line.partition(':')
        if k in ('MemTotal', 'MemAvailable', 'MemFree', 'SwapTotal', 'SwapFree', 'SwapCached'):
            kb[k] = int(v.split()[0])
    out = {f'{k}_mb': round(v / 1024, 1) for k, v in kb.items()}
    if 'SwapTotal' in kb and 'SwapFree' in kb:
        out['SwapUsed_mb'] = round((kb['SwapTotal'] - kb['SwapFree']) / 1024, 1)
    return out


def _vmstat():
    s = _read('/proc/vmstat')
    if s is None:
        return None
    out, stall = {}, 0
    for line in s.splitlines():
        k, _, v = line.partition(' ')
        if k in VMSTAT_KEYS:
            out[k] = int(v)
        elif k.startswith('allocstall'):
            stall += int(v)
    out['allocstall'] = stall
    return out


def _pressure():
    out = {}
    for r in ('cpu', 'memory', 'io'):
        s = _read(f'/proc/pressure/{r}')
        if s is None:
            out[r] = None                        # PSI disabled or not built
            continue
        d = {}
        for line in s.splitlines():
            kind, *fields = line.split()
            d[f'{kind}_total_us'] = int(dict(f.split('=') for f in fields)['total'])
        out[r] = d
    return out


def _cpu():
    base = '/sys/devices/system/cpu'
    cur = {}
    for p in sorted(glob.glob(f'{base}/cpu[0-9]*/cpufreq/scaling_cur_freq')):
        v = _read(p)
        if v is not None:
            cur[p.split('/')[5]] = int(v)
    gov = _read(f'{base}/cpu0/cpufreq/scaling_governor')
    tis = _read(f'{base}/cpu0/cpufreq/stats/time_in_state')
    trans = _read(f'{base}/cpu0/cpufreq/stats/total_trans')
    return {'governor': gov.strip() if gov else None, 'cur_freq_khz': cur,
            'time_in_state_10ms': {int(a): int(b) for a, b in (ln.split() for ln in tis.splitlines())} if tis else None,
            'total_trans': int(trans) if trans else None}


def _temp_c():
    v = _read('/sys/class/thermal/thermal_zone0/temp')
    return round(int(v) / 1000, 2) if v else None


def _throttle():
    out = {}
    try:
        r = subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True, text=True, timeout=VCGENCMD_TIMEOUT_S)
        raw = r.stdout.strip().partition('=')[2]
        val = int(raw, 16)
        out['get_throttled'] = raw
        out['flags'] = [t for b, t in THROTTLE_BITS.items() if val >> b & 1]
    except Exception as e:   # noqa: BLE001 - vcgencmd missing / slow / unexpected output
        out['get_throttled'] = None
        out['error'] = f'{type(e).__name__}: {e}'[:120]
    for p in glob.glob('/sys/class/hwmon/hwmon*/name'):
        if (_read(p) or '').strip() == 'rpi_volt':
            v = _read(p.replace('name', 'in0_lcrit_alarm'))
            out['undervoltage_alarm'] = None if v is None else int(v)
    return out


def snapshot(label):
    """one snapshot; never raises. 'ms' is how long it took (the launcher's pre-loop budget)."""
    t0, mono = time.perf_counter(), time.monotonic()
    out = {'label': label, 'monotonic': round(mono, 4), 'wall': time.strftime('%Y-%m-%dT%H:%M:%S')}
    for k, fn in (('memory', _meminfo), ('vmstat', _vmstat), ('pressure', _pressure), ('cpu', _cpu), ('temp_c', _temp_c),
                  ('throttle', _throttle)):
        try:
            out[k] = fn()
        except Exception as e:   # noqa: BLE001 - diagnostics must never cost the run
            out[k] = {'error': f'{type(e).__name__}: {e}'[:120]}
    la = _read('/proc/loadavg')
    out['loadavg'] = la.split()[:3] if la else None
    out['ms'] = round(1000 * (time.perf_counter() - t0), 2)
    return out


def delta(b, a):
    """change over the run; None where either side lacks the value"""
    def g(d, *ks):
        for k in ks:
            d = d.get(k) if isinstance(d, dict) else None
        return d

    def sub(*ks, nd=1):
        x, y = g(b, *ks), g(a, *ks)
        return round(y - x, nd) if isinstance(x, (int, float)) and isinstance(y, (int, float)) else None
    out = {'seconds': sub('monotonic', nd=2)}
    for k in ('MemAvailable_mb', 'MemFree_mb', 'SwapUsed_mb'):
        out[k] = sub('memory', k)
    for k in VMSTAT_KEYS + ('allocstall',):
        out[k] = sub('vmstat', k, nd=0)
    for r in ('cpu', 'memory', 'io'):
        for kind in ('some', 'full'):
            v = sub('pressure', r, f'{kind}_total_us', nd=0)
            if v is not None:
                out[f'psi_{r}_{kind}_us'] = v
    out['pressure_available'] = any(isinstance(g(b, 'pressure', r), dict) for r in ('cpu', 'memory', 'io'))
    tb, ta = g(b, 'cpu', 'time_in_state_10ms'), g(a, 'cpu', 'time_in_state_10ms')
    if isinstance(tb, dict) and isinstance(ta, dict):
        d = {f: ta.get(f, 0) - tb.get(f, 0) for f in ta}
        tot = sum(d.values())
        if tot > 0:
            out['cpu_time_by_freq_pct'] = {f'{f // 1000}MHz': round(100 * v / tot, 1) for f, v in sorted(d.items()) if v > 0}
    out['cpufreq_transitions'] = sub('cpu', 'total_trans', nd=0)
    out['temp_c'] = sub('temp_c', nd=2)
    out['throttle_before'], out['throttle_after'] = g(b, 'throttle', 'get_throttled'), g(a, 'throttle', 'get_throttled')
    return out


def summary_text(rec):
    d = (rec or {}).get('delta') or {}
    if not d:
        return None
    b, a = rec.get('before') or {}, rec.get('after') or {}
    ma, mb = (b.get('memory') or {}).get('MemAvailable_mb'), (a.get('memory') or {}).get('MemAvailable_mb')
    fr = d.get('cpu_time_by_freq_pct')
    su = d.get('SwapUsed_mb')
    su = f'{su:+}' if isinstance(su, (int, float)) else su
    return (f"SYSTEM over the run: MemAvailable {ma} -> {mb} MB, swap used {su} MB, "
            f"swap pages in/out +{d.get('pswpin')}/+{d.get('pswpout')}, major faults +{d.get('pgmajfault')}, "
            f"direct-reclaim stalls +{d.get('allocstall')}, CPU time by frequency {fr}, "
            f"temp {b.get('temp_c')} -> {a.get('temp_c')} C, throttled {d.get('throttle_before')} -> {d.get('throttle_after')}"
            + ('' if d.get('pressure_available') else ', PSI not enabled in this kernel'))
