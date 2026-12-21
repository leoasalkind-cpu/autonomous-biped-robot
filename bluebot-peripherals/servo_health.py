"""Servo temperature / supply-voltage classification for the Hardware health panel (display and alerts only).

Every threshold comes from a named source and is reported with it:
  * the deployed V19 controller's safety settings: <walker_dir>/artifacts/walkers/<bundle>/deploy_config.json
    "safety" (temp_warn_c / temp_fault_c / temp_overrides, vin_min_v) - the limits its safety monitor applies;
  * the walker's motor_test.py constants (DASH_MAX_TEMP_C, DASH_RELEASE_C, MAX_VIN_V), read from the file text;
  * the Hiwonder HTD-35H documentation (product listing): working voltage 9-12.6 V, rated 11.1 V; it lists
    over-temperature protection without a temperature value.
A threshold whose source cannot be read is None: the value is still shown and the threshold is flagged missing.
The controller's own safety checks are unchanged and independent of this module.

Levels per measurement: green normal, yellow approaching a limit, blue below the preferred range, red critical
(including critical undervoltage), gray missing or stale. A measurement that was red stays red, marked
"telemetry lost", until a fresh reading that is not critical confirms recovery.
"""
import json
import re
import time
from pathlib import Path

STALE_S = 5.0                 # a reading older than this is stale (hub polls each servo every ~2 s, the walker ~1.6 s)
VOLT_APPROACH_V = 0.5         # dashboard margin above the controller minimum (not from a datasheet)
DOC = {"vin_min_v": 9.0, "vin_max_v": 12.6, "vin_rated_v": 11.1,
       "source": "Hiwonder HTD-35H documentation (product listing): working voltage 9-12.6 V, rated 11.1 V; "
                 "over-temperature protection listed without a temperature value"}


def load_limits(walker_dir, bundle, ids=range(1, 9)):
    walker_dir = Path(walker_dir)
    sources, missing = [], []
    safety = None
    for cfg_path in (walker_dir / "artifacts" / "walkers" / bundle / "deploy_config.json",
                     walker_dir / "artifacts" / "deploy_config.json"):
        try:
            safety = json.loads(cfg_path.read_text())["safety"]
            sources.append({"key": "controller", "path": str(cfg_path),
                            "text": f"deployed controller safety settings ({cfg_path.relative_to(walker_dir)})"})
            break
        except (OSError, ValueError, KeyError):
            continue
    if safety is None:
        missing.append("controller safety settings (deploy_config.json) unreadable: temperature warn/fault and "
                       "minimum voltage unknown")
        safety = {}
    mt = {}
    mt_path = walker_dir / "motor_test.py"
    try:
        m = re.search(r"^DASH_MAX_TEMP_C,\s*DASH_RELEASE_C,\s*MAX_VIN_V\s*=\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)",
                      mt_path.read_text(), re.M)
        if m:
            mt = {"start_max_c": float(m[1]), "release_c": float(m[2]), "vin_max_v": float(m[3])}
            sources.append({"key": "motor_test", "path": str(mt_path),
                            "text": "walker motor_test.py: DASH_MAX_TEMP_C (start), DASH_RELEASE_C, MAX_VIN_V"})
    except OSError:
        pass
    if not mt:
        missing.append("motor_test.py limits unreadable: warm threshold and maximum voltage unknown")
    sources.append({"key": "doc", "path": None, "text": DOC["source"]})
    missing.append("no lower temperature limit (none in the controller settings or the HTD-35H documentation): "
                   "temperature is never blue")
    over = safety.get("temp_overrides") or {}
    per = {}
    for sid in ids:
        o = over.get(str(sid), {})
        warn, fault = o.get("warn_c", safety.get("temp_warn_c")), o.get("fault_c", safety.get("temp_fault_c"))
        warm = None if mt.get("start_max_c") is None else (mt["start_max_c"] if warn is None else min(mt["start_max_c"], warn))
        per[sid] = {"temp_warm_c": warm, "temp_warn_c": warn, "temp_fault_c": fault, "override": bool(o)}
    vmin = safety.get("vin_min_v")
    volt = {"crit_low_v": vmin, "approach_low_v": None if vmin is None else round(vmin + VOLT_APPROACH_V, 2),
            "rated_v": DOC["vin_rated_v"], "doc_max_v": DOC["vin_max_v"], "crit_high_v": mt.get("vin_max_v")}
    return {"servo": per, "voltage": volt, "stale_s": STALE_S, "sources": sources, "missing": missing,
            "loaded_ts": time.time()}


def _thr(value, unit):
    return None if value is None else f"{value:g} {unit}"


def classify_temp(t, lim):
    """(level, label, threshold text) for a fresh temperature reading."""
    warm, warn, fault = lim["temp_warm_c"], lim["temp_warn_c"], lim["temp_fault_c"]
    if fault is None and warn is None and warm is None:
        return "gray", "no temperature limits known: raw value only", None
    if fault is not None and t >= fault:
        return "red", f"critical: ≥ {fault:g} °C controller fault (SAFETY STOP)", f"≥ {fault:g} °C (temp_fault_c)"
    if warn is not None and t >= warn:
        return "yellow", f"controller warning ≥ {warn:g} °C; fault at {_thr(fault, '°C') or '? (missing)'}", f"≥ {warn:g} °C (temp_warn_c)"
    if warm is not None and t >= warm:
        return "yellow", f"warm: ≥ {warm:g} °C (motor_test start limit); warning at {_thr(warn, '°C') or '?'}", f"≥ {warm:g} °C"
    return "green", f"normal: below {_thr(warm or warn or fault, '°C')}", None


def classify_volt(v, lim):
    lo, ap, rated, dmax, hi = (lim["crit_low_v"], lim["approach_low_v"], lim["rated_v"], lim["doc_max_v"],
                               lim["crit_high_v"])
    if lo is not None and v < lo:
        return "red", f"critical undervoltage: < {lo:g} V controller minimum", f"< {lo:g} V (vin_min_v)"
    if hi is not None and v > hi:
        return "red", f"critical overvoltage: > {hi:g} V (motor_test MAX_VIN_V)", f"> {hi:g} V (MAX_VIN_V)"
    if dmax is not None and v > dmax:
        return "yellow", f"above the documented {dmax:g} V maximum", f"> {dmax:g} V (HTD-35H doc)"
    if lo is None and rated is not None and v < rated:
        return "gray", (f"below the rated {rated:g} V; critical minimum unknown (controller settings missing): "
                        "raw value only"), None
    if ap is not None and v < ap:
        return "yellow", f"approaching the {lo:g} V minimum (within {VOLT_APPROACH_V:g} V)", f"< {ap:g} V"
    if rated is not None and v < rated:
        return "blue", f"below the rated {rated:g} V (preferred {rated:g}–{dmax:g} V)", f"< {rated:g} V (HTD-35H rated)"
    if lo is None:
        return "gray", "minimum voltage unknown (controller settings missing): raw value only", None
    return "green", f"normal: {rated:g}–{dmax:g} V", None


MEASURES = (("temperature", "temperature_c", "temperature_ts", "°C"),
            ("voltage", "supply_voltage_v", "voltage_ts", "V"))


class Tracker:
    """Per-measurement levels with the red latch. evaluate() is idempotent for unchanged inputs."""

    def __init__(self, limits, on_alert=None):
        self.limits = limits
        self.active = {}              # (sid, measure) -> alert dict
        self.recovered = []           # recent recoveries (newest last)
        self.on_alert = on_alert      # called once when a measurement first turns red

    def evaluate(self, rows, now=None):
        now = time.time() if now is None else now
        out = {}
        for row in rows:
            sid = row["id"]
            lim_t = self.limits["servo"].get(sid) or {"temp_warm_c": None, "temp_warn_c": None, "temp_fault_c": None}
            ev = {}
            for measure, key, ts_key, unit in MEASURES:
                value, ts = row.get(key), row.get(ts_key)
                age = None if ts is None else round(now - ts, 1)
                akey = (sid, measure)
                if value is None:
                    level, label, thr = "gray", "missing: no reading yet", None
                elif age is not None and age > self.limits["stale_s"]:
                    level, label, thr = "gray", f"stale: last reading {age:.0f} s ago", None
                else:
                    level, label, thr = (classify_temp(value, lim_t) if measure == "temperature"
                                         else classify_volt(value, self.limits["voltage"]))
                fresh = value is not None and not (age is not None and age > self.limits["stale_s"])
                if fresh and level == "red":
                    alert = self.active.get(akey)
                    if alert is None:
                        alert = self.active[akey] = {
                            "key": f"{sid}-{measure}-{int(now * 1000)}", "id": sid, "measure": measure,
                            "joint": row.get("physical_name") or row.get("physical_joint") or "?",
                            "since": now, "first_value": value}
                        if self.on_alert:
                            try:
                                self.on_alert(dict(alert, value=value, unit=unit, threshold=thr, label=label))
                            except Exception:  # noqa: BLE001 - alerts must not break the status feed
                                pass
                    alert.update(value=value, unit=unit, threshold=thr, label=label, ts=ts, lost=False, age_s=age)
                elif akey in self.active:
                    alert = self.active[akey]
                    if fresh:                       # a fresh, non-critical reading confirms recovery
                        self.recovered.append(dict(alert, recovered_ts=now, recovered_value=value))
                        self.recovered = self.recovered[-8:]
                        del self.active[akey]
                    else:                           # stale or gone: keep the last critical reading
                        alert.update(lost=True, age_s=None if alert.get("ts") is None else round(now - alert["ts"], 1))
                        level, thr = "red", alert["threshold"]
                        label = (f"TELEMETRY LOST — last reading {alert['value']:g} {unit} "
                                 f"{alert['age_s']:.0f} s ago ({alert['label']})")
                        value = alert["value"]
                ev[measure] = {"level": level, "label": label, "threshold": thr, "age_s": age, "value": value}
            out[sid] = ev
        alerts = sorted(self.active.values(), key=lambda a: a["since"])
        return out, [dict(a) for a in alerts]
