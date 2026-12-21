#!/usr/bin/env python3
"""Servo voltage / temperature health: thresholds, levels, red latch, bus hand-over, dashboard (no hardware, nothing moves).

    .venv/bin/python tests/test_servo_health.py            # all parts (the dashboard part needs chromium)
    .venv/bin/python tests/test_servo_health.py --no-ui

1. limits: read from the deployed walker's controller settings and motor_test.py, with sources; missing ones flagged.
2. levels + latch (simulated readings): warm warning, controller warning, overheating, low voltage, below-rated,
   overvoltage, missing, stale, a hot servo that drops off ("telemetry lost") and its recovery.
3. hub telemetry on a fake servo link: the same hot-servo disconnect through the hub's own reader.
4. bus hand-over on a pseudo-terminal standing in for the servo port: the hub's reader holds the port, the walker's
   claim (walker_bridge/agent_bridge.py, the code installed into the walker) makes it close the port first; the
   open intervals never overlap; the hub takes the bus back after the walker exits; a lock holder that does not
   hand over makes the walker refuse to start; the hub never opens the bus for a walker without the hand-over.
5. dashboard (real Chromium + replay hub, simulated walker feed labelled FAKE): colours and labels per measurement,
   the persistent red banner, the alert sound (enable, beep on first red, acknowledge keeps the banner),
   telemetry lost, recovery.
Locks live in a scratch XDG_RUNTIME_DIR, so the real hub (and the real servo bus) are never touched.
"""
import asyncio
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(tempfile.mkdtemp(prefix="servo_health_", dir=os.environ.get("TMPDIR")))
os.environ["XDG_RUNTIME_DIR"] = str(SCRATCH / "xdg")          # before devices is imported: scratch lock dir
(SCRATCH / "xdg").mkdir()
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tests")]
import devices  # noqa: E402
import servobus  # noqa: E402
import servo_health  # noqa: E402
import servos  # noqa: E402
import agent_config  # noqa: E402

WALKER = Path(agent_config.DEFAULTS["walker_dir"])
BUNDLE = agent_config.DEFAULTS["walker_bundle"]
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def row(sid, temp=None, volt=None, ts=None, tts=None, vts=None, name=None):
    now = time.time()
    return {"id": sid, "physical_name": name or f"joint{sid}", "temperature_c": temp, "supply_voltage_v": volt,
            "temperature_ts": tts if tts is not None else (now if ts is None else ts) if temp is not None else None,
            "voltage_ts": vts if vts is not None else (now if ts is None else ts) if volt is not None else None}


# ---------------------------------------------------------------------------------------------- 1 + 2
def part_limits_and_levels():
    print("1. limits from the deployed controller settings")
    lim = servo_health.load_limits(WALKER, BUNDLE)
    s1, s2 = lim["servo"][1], lim["servo"][2]
    check("per-ID temperature limits (ID 1 stricter override)", (s1["temp_warn_c"], s1["temp_fault_c"]) == (55.0, 63.0)
          and (s2["temp_warn_c"], s2["temp_fault_c"]) == (60.0, 70.0) and s2["temp_warm_c"] == 50.0,
          f"ID1 {s1}, others {s2}")
    v = lim["voltage"]
    check("voltage limits: 9.5 V minimum (controller), 12.7 V max (motor_test), 11.1 rated / 12.6 max (HTD-35H doc)",
          (v["crit_low_v"], v["crit_high_v"], v["rated_v"], v["doc_max_v"]) == (9.5, 12.7, 11.1, 12.6), str(v))
    check("sources named; missing lower temperature limit flagged", len(lim["sources"]) == 3
          and any("lower temperature" in m for m in lim["missing"]), "; ".join(x["text"] for x in lim["sources"]))
    gone = servo_health.load_limits(SCRATCH / "no_walker", BUNDLE)
    lv, label, _ = servo_health.classify_volt(8.0, gone["voltage"])
    tl = servo_health.classify_temp(80.0, gone["servo"][1])
    check("unreadable settings: thresholds None, raw value shown, missing threshold flagged",
          gone["servo"][1]["temp_fault_c"] is None and tl[0] == "gray" and "raw value" in tl[1]
          and lv == "gray" and "raw value" in label and len(gone["missing"]) >= 2, f"{tl[1]} | {label}")

    print("2. levels and the red latch (simulated readings)")
    alerts = []
    tr = servo_health.Tracker(dict(lim, stale_s=5.0), on_alert=alerts.append)
    now = time.time()
    rows = [row(1, 64, 11.5, name="Right ankle"), row(2, 52, 11.5), row(3, 61, 11.5), row(4, 28, 9.8),
            row(5, 28, 9.3), row(6, 28, 10.6), row(7, 71, 11.5, name="Left thigh"), row(8, None, 12.65)]
    ev, act = tr.evaluate(rows, now)
    lvl = {sid: (e["temperature"]["level"], e["voltage"]["level"]) for sid, e in ev.items()}
    check("warm warning: ID 2 52 °C yellow (≥ 50 motor_test start limit)", lvl[2][0] == "yellow"
          and "warm" in ev[2]["temperature"]["label"], ev[2]["temperature"]["label"])
    check("controller warning: ID 3 61 °C yellow", lvl[3][0] == "yellow" and "controller warning" in ev[3]["temperature"]["label"])
    check("overheating: ID 1 64 °C red (ID 1 fault 63), ID 7 71 °C red (fault 70)", lvl[1][0] == "red" and lvl[7][0] == "red",
          ev[1]["temperature"]["label"])
    check("critical undervoltage: ID 5 9.3 V red", lvl[5][1] == "red" and "undervoltage" in ev[5]["voltage"]["label"],
          ev[5]["voltage"]["label"])
    check("approaching minimum: ID 4 9.8 V yellow; below rated: ID 6 10.6 V blue; ID 8 12.65 V yellow (above doc max)",
          lvl[4][1] == "yellow" and lvl[6][1] == "blue" and lvl[8][1] == "yellow", f"{lvl[4][1]} {lvl[6][1]} {lvl[8][1]}")
    check("missing temperature: gray", lvl[8][0] == "gray" and "missing" in ev[8]["temperature"]["label"])
    check("one alert per red onset, naming joint / ID / reading / threshold", len(alerts) == 3 and len(act) == 3
          and {(a["id"], a["measure"]) for a in act} == {(1, "temperature"), (5, "voltage"), (7, "temperature")},
          "; ".join(f"{a['joint']} ID {a['id']} {a['value']} {a['unit']} {a['threshold']}" for a in alerts))
    tr.evaluate(rows, now + 1)
    check("no repeat alert while it stays red", len(alerts) == 3)
    rows[6] = row(7, 71, 11.5, ts=now, name="Left thigh")       # ID 7 stops answering: its readings age
    ev, act = tr.evaluate(rows, now + 8)
    e7 = ev[7]["temperature"]
    lost = [a for a in act if a["id"] == 7]
    check("hot servo drops off: stays red with its last reading, marked TELEMETRY LOST",
          e7["level"] == "red" and e7["value"] == 71 and "TELEMETRY LOST" in e7["label"] and lost and lost[0]["lost"],
          e7["label"])
    rows2 = [row(2, 30, 11.5, ts=now - 20)]
    ev2, _ = servo_health.Tracker(lim).evaluate(rows2, now)
    check("stale non-critical reading: gray, with its age", ev2[2]["temperature"]["level"] == "gray"
          and "20 s" in ev2[2]["temperature"]["label"], ev2[2]["temperature"]["label"])
    rows[6] = row(7, 45, 11.5, name="Left thigh")
    ev, act = tr.evaluate(rows, time.time())
    check("a fresh reading confirms recovery: alert cleared, level from the new reading",
          ev[7]["temperature"]["level"] == "green" and not [a for a in act if a["id"] == 7]
          and tr.recovered[-1]["id"] == 7, ev[7]["temperature"]["label"])


# ---------------------------------------------------------------------------------------------- 3
class FakeServos:
    def __init__(self):
        self.temp = {i: 28 for i in range(1, 9)}
        self.volt = {i: 11.5 for i in range(1, 9)}
        self.dead = set()

    def _alive(self, sid):
        if sid in self.dead:
            raise servobus.NoResponse(f"ID {sid}: no reply (simulated disconnect)")

    def position(self, link, sid):
        self._alive(sid)
        return 500

    def voltage(self, link, sid):
        self._alive(sid)
        return self.volt[sid]

    def temperature(self, link, sid):
        self._alive(sid)
        return self.temp[sid]


class NullLink:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def part_hub_reader():
    print("3. hub's own reader on a simulated bus (hot servo drops off)")
    fake = FakeServos()
    orig = (servobus.open_bus, servobus.position_units, servobus.voltage_v, servobus.temperature_c)
    servobus.open_bus = lambda port: NullLink()
    servobus.position_units, servobus.voltage_v, servobus.temperature_c = fake.position, fake.voltage, fake.temperature
    opened = devices.open_by_others
    devices.open_by_others = lambda device: []
    try:
        tel = servos.Telemetry("/dev/null-sim-servo-bus")
        tel.start()
        lim = dict(servo_health.load_limits(WALKER, BUNDLE), stale_s=3.0)
        tr = servo_health.Tracker(lim)
        fake.temp[7] = 72
        time.sleep(2.6)
        ev, act = tr.evaluate(tel.snapshot()["rows"])
        check("simulated 72 °C on ID 7 read by the hub: red", ev[7]["temperature"]["level"] == "red"
              and tel.snapshot()["state"] == "live", ev[7]["temperature"]["label"])
        fake.dead.add(7)
        time.sleep(4.5)
        snap = tel.snapshot()
        ev, act = tr.evaluate(snap["rows"])
        r7 = [r for r in snap["rows"] if r["id"] == 7][0]
        check("ID 7 stops replying: row 'no_response', temperature still red 72 °C, TELEMETRY LOST",
              r7["status"] == "no_response" and ev[7]["temperature"]["level"] == "red"
              and "TELEMETRY LOST" in ev[7]["temperature"]["label"], ev[7]["temperature"]["label"])
        fake.dead.clear()
        fake.temp[7] = 40
        time.sleep(4.0)
        ev, act = tr.evaluate(tel.snapshot()["rows"])
        check("ID 7 answers again at 40 °C: recovered (green)", ev[7]["temperature"]["level"] == "green" and not act,
              ev[7]["temperature"]["label"])
        tel.stop()
        tel.join(3)
    finally:
        servobus.open_bus, servobus.position_units, servobus.voltage_v, servobus.temperature_c = orig
        devices.open_by_others = opened


# ---------------------------------------------------------------------------------------------- 4
CHILD = r'''
import json, sys, time
sys.path.insert(0, sys.argv[1])
import agent_bridge, serial
port, timeout, hold = sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
t0 = time.time()
try:
    agent_bridge.claim_servo_bus(port, timeout_s=timeout)
except RuntimeError as exc:
    print(json.dumps({"refused": str(exc), "waited_s": round(time.time() - t0, 2)}), flush=True)
    sys.exit(3)
t1 = time.time()
link = serial.Serial(port, 115200, timeout=0.01, exclusive=True)
t2 = time.time()
print(json.dumps({"claim_s": round(t1 - t0, 3), "opened": t2}), flush=True)
time.sleep(hold)
link.close()
print(json.dumps({"closed": time.time()}), flush=True)
'''


def part_handover():
    print("4. bus hand-over (pseudo-terminal as the servo port; scratch lock dir)")
    master, slave = os.openpty()
    port = os.ttyname(slave)
    os.close(slave)
    child_py = SCRATCH / "walker_claim.py"
    child_py.write_text(CHILD)
    intervals = []
    real_open = servobus.open_bus

    def tracking_open(p):
        link = real_open(p)
        rec = {"opened": time.time(), "closed": None}
        intervals.append(rec)
        orig_close = link.close

        def close():
            orig_close()
            rec["closed"] = time.time()
        link.close = close
        return link
    servobus.open_bus = tracking_open
    feed = SCRATCH / "rt" / "servo_status.json"
    feed.parent.mkdir()
    try:
        tel = servos.Telemetry(port, feed_path=feed)
        tel.start()
        time.sleep(1.0)
        check("hub reader holds the (simulated) servo port while no walker runs", tel.ownership is not None
              and intervals and intervals[-1]["closed"] is None, f"state {tel.state}")
        env = dict(os.environ)
        p = subprocess.Popen([sys.executable, str(child_py), str(ROOT / "walker_bridge"), port, "5", "3"], env=env,
                             stdout=subprocess.PIPE, text=True)
        first = json.loads(p.stdout.readline())
        hub_closed = intervals[0]["closed"]
        check("walker claim: the hub closed the port BEFORE the walker opened it (no overlap)",
              hub_closed is not None and hub_closed <= first["opened"],
              f"claim took {first['claim_s']} s; hub closed {first['opened'] - hub_closed:.3f} s before the walker opened")
        time.sleep(1.0)
        snap = tel.snapshot()
        check("while the walker owns the bus the hub does not reopen it; it reports the owner",
              len(intervals) == 1 and snap["state"] == "busy" and "V19 walker" in (snap["owner"] or ""),
              f"{snap['state']}: {snap['owner']}")
        last = json.loads(p.stdout.readline())
        p.wait(5)
        time.sleep(servos.RETRY_BUS_S + 1.0)
        check("after the walker exits the hub takes the bus back (never while the walker had it open)",
              len(intervals) == 2 and intervals[1]["opened"] >= last["closed"] and tel.ownership is not None,
              f"reopened {intervals[1]['opened'] - last['closed']:.2f} s after the walker closed" if len(intervals) == 2 else str(intervals))
        tel.stop()
        tel.join(3)
        holder = subprocess.Popen([sys.executable, "-c", "import sys,time; sys.path.insert(0, sys.argv[1]); import devices; "
                                   "o = devices.acquire('servo bus', None, 'stuck reader that ignores hand-over requests'); "
                                   "print('held', flush=True); time.sleep(4)", str(ROOT)], env=env, stdout=subprocess.PIPE, text=True)
        holder.stdout.readline()
        r = subprocess.run([sys.executable, str(child_py), str(ROOT / "walker_bridge"), port, "1", "0"], env=env,
                           capture_output=True, text=True)
        out = json.loads(r.stdout.splitlines()[0])
        check("a lock holder that does not hand over: the walker refuses to start (port never opened)",
              r.returncode == 3 and "stuck reader" in out.get("refused", ""), out.get("refused"))
        holder.wait(6)
        intervals.clear()
        tel2 = servos.Telemetry(port, feed_path=feed, guard=lambda: "walker has no servo-bus hand-over (test)")
        tel2.start()
        time.sleep(1.5)
        check("walker without the hand-over installed: the hub never opens the bus", not intervals
              and tel2.snapshot()["state"] == "busy", tel2.snapshot()["owner"])
        tel2.stop()
        tel2.join(3)
    finally:
        servobus.open_bus = real_open
        os.close(master)


# ---------------------------------------------------------------------------------------------- 5
class FeedWriter(threading.Thread):
    """Stands in for the walker's agent bridge: servo_status.json at 5 Hz, labelled FAKE / TEST."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.stop = Path(path), threading.Event()
        self.temp = {i: 28.0 for i in range(1, 9)}
        self.volt = {i: 11.5 for i in range(1, 9)}
        self.frozen = {}                       # sid -> monotonic stamp kept (servo stopped answering)

    def run(self):
        while not self.stop.is_set():
            m = time.monotonic()
            servos_ = {}
            for i in range(1, 9):
                st = self.frozen.get(i, m)
                servos_[str(i)] = {"counts": 500, "pos_mono": st, "temp_c": self.temp[i], "temp_mono": st,
                                   "vin_v": self.volt[i], "vin_mono": st}
            tmp = self.path.with_name(".tmp-feed")
            tmp.write_text(json.dumps({"v": 2, "pid": os.getpid(), "source": "TEST simulated readings", "fake": True,
                                       "wall_ts": time.time(), "mono": m, "servos": servos_}))
            os.replace(tmp, self.path)
            time.sleep(0.2)


class Tab:
    ids = itertools.count(1)

    def __init__(self, dbg, url):
        req = urllib.request.Request(f"http://127.0.0.1:{dbg}/json/new", method="PUT")
        self.info, self.url = json.loads(urllib.request.urlopen(req).read()), url

    async def __aenter__(self):
        import websockets
        self.ws = await websockets.connect(self.info["webSocketDebuggerUrl"], max_size=None)
        await self.call("Emulation.setDeviceMetricsOverride", width=1600, height=1000, deviceScaleFactor=1, mobile=False)
        await self.call("Page.navigate", url=self.url)
        return self

    async def __aexit__(self, *a):
        await self.ws.close()

    async def call(self, method, **params):
        i = next(self.ids)
        await self.ws.send(json.dumps({"id": i, "method": method, "params": params}))
        while True:
            m = json.loads(await self.ws.recv())
            if m.get("id") == i:
                return m.get("result")

    async def js(self, expr, gesture=False):
        r = await self.call("Runtime.evaluate", expression=expr, returnByValue=True, userGesture=gesture)
        return r["result"].get("value")

    async def shot(self, path):
        import base64
        r = await self.call("Page.captureScreenshot", format="png")
        Path(path).write_bytes(base64.b64decode(r["data"]))


STATE_JS = """JSON.stringify({rows:[...document.querySelectorAll('#health-rows tr')].slice(1).map(tr=>{const c=tr.children;
 return {name:c[0].textContent, t:c[1].className, tt:c[1].textContent, v:c[2].className, vt:c[2].textContent, age:c[6].textContent}}),
 banner:document.getElementById('servo-alert').hidden?null:document.getElementById('servo-alert').innerText,
 ack:document.querySelector('#servo-alert button')?.textContent||null, beeps:window.__servoBeeps,
 sound:document.getElementById('sound-btn').textContent, bus:document.getElementById('servo-bus').textContent,
 legend:document.getElementById('servo-legend').textContent})"""


async def ui(url, feed, shots):
    async with Tab(9341, url) as tab:
        async def state():
            for _ in range(40):
                raw = await tab.js(STATE_JS)
                if raw:
                    return json.loads(raw)
                await asyncio.sleep(0.25)

        async def until(pred, timeout=15):
            end, s = time.time() + timeout, None
            while time.time() < end:
                s = await state()
                if s and pred(s):
                    return s
                await asyncio.sleep(0.3)
            return s
        s = await until(lambda s: len(s["rows"]) == 8 and all("lv-green" in r["t"] and "lv-green" in r["v"] for r in s["rows"]))
        check("idle walker feed: 8 servos, joint name + ID, °C and V green with labels, per-measurement age",
              s and len(s["rows"]) == 8 and all("lv-green" in r["t"] for r in s["rows"]) and s["banner"] is None
              and s["rows"][0]["name"] == "Right ankle · ID 1" and "°C" in s["rows"][0]["age"],
              s and f"{s['rows'][0]['name']} | {s['rows'][0]['tt']} | {s['rows'][0]['vt']} | {s['rows'][0]['age']}")
        check("bus owner and the threshold legend with sources are shown", s and "FAKE walker" in s["bus"]
              and "Sources:" in s["legend"] and "Missing thresholds" in s["legend"], s and s["bus"])
        await tab.js("document.getElementById('sound-btn').click()", gesture=True)
        s = await state()
        check("Enable alert sound (one click): on, one confirmation beep", s["sound"] == "Alert sound on" and s["beeps"] == 1)
        feed.temp.update({1: 64.0, 2: 52.0, 3: 61.0, 7: 71.0})
        feed.volt.update({4: 9.8, 5: 9.3, 6: 10.6})
        s = await until(lambda s: s["banner"] and s["banner"].count("SERVO CRITICAL") == 3)
        lv = {r["name"].split(" · ID ")[1]: (r["t"].split("lv-")[1], r["v"].split("lv-")[1]) for r in s["rows"]}
        check("levels per measurement: 52 °C yellow, 61 °C yellow, 64 °C (ID 1) red, 71 °C red, 9.8 V yellow, 9.3 V red, "
              "10.6 V blue", lv["2"][0] == "yellow" and lv["3"][0] == "yellow" and lv["1"][0] == "red" and lv["7"][0] == "red"
              and lv["4"][1] == "yellow" and lv["5"][1] == "red" and lv["6"][1] == "blue", json.dumps(lv))
        check("persistent red banner names joint, ID, reading and threshold", s["banner"] and "Right ankle (ID 1) temperature 64 °C"
              in s["banner"] and "≥ 63 °C" in s["banner"] and "(ID 5) voltage 9.3 V" in s["banner"] and "< 9.5 V" in s["banner"],
              s["banner"].replace("\n", " | ")[:300])
        check("alert sound: beeped when the servos first turned red", s["beeps"] >= 2, f"beeps {s['beeps']}")
        await tab.shot(shots / "servo_alerts.png")
        await tab.js("document.querySelector('#servo-alert button').click()", gesture=True)
        b0 = (await state())["beeps"]
        await asyncio.sleep(6.5)
        s = await state()
        check("Acknowledge sound: no more beeps, the banner stays", s["beeps"] == b0 and s["banner"]
              and s["ack"] == "Sound acknowledged", f"beeps {b0} -> {s['beeps']}")
        feed.frozen[7] = time.monotonic()          # ID 7 (hot) stops answering
        s = await until(lambda s: s["banner"] and "TELEMETRY LOST" in s["banner"], 12)
        r7 = [r for r in s["rows"] if r["name"].endswith("ID 7")][0]
        check("hot servo drops off: last critical reading kept, red, TELEMETRY LOST (cell and banner)",
              "lv-red" in r7["t"] and "71" in r7["tt"] and "TELEMETRY LOST" in r7["tt"] and "TELEMETRY LOST" in s["banner"],
              r7["tt"][:120])
        await tab.shot(shots / "servo_telemetry_lost.png")
        feed.temp[8] = 75.0
        s = await until(lambda s: s["banner"] and "(ID 8)" in s["banner"], 8)
        await asyncio.sleep(0.6)
        s = await state()
        check("a new red servo after acknowledging beeps again", s["beeps"] > b0, f"beeps {b0} -> {s['beeps']}")
        del feed.frozen[7]
        feed.temp.update({7: 45.0, 8: 28.0, 1: 28.0})
        s = await until(lambda s: "(ID 7)" not in (s["banner"] or "") and "(ID 1)" not in (s["banner"] or ""), 10)
        r7 = [r for r in s["rows"] if r["name"].endswith("ID 7")][0]
        check("fresh reading confirms recovery: ID 7 back to green, removed from the banner", "lv-green" in r7["t"]
              and "(ID 7)" not in (s["banner"] or ""), r7["tt"])


def part_ui():
    print("5. dashboard (Chromium, replay hub, simulated walker feed)")
    if not shutil.which("chromium"):
        check("chromium available for the dashboard part", False, "skipped")
        return
    import replay_stack as rs
    import test_agent_replay as t
    run, env, _ = rs.prepare("door_propose", 8793, base=SCRATCH / "replay")
    env["XDG_RUNTIME_DIR"] = os.environ["XDG_RUNTIME_DIR"]
    feed = FeedWriter(run / "rt" / "servo_status.json")
    feed.start()
    hub = subprocess.Popen([rs.PY, "-u", str(ROOT / "hub.py")], cwd=ROOT, env=env, stdout=open(run / "hub.log", "w"),
                           stderr=subprocess.STDOUT)
    chrome = subprocess.Popen(["chromium", "--headless=new", "--no-sandbox", "--disable-gpu", "--autoplay-policy=no-user-gesture-required",
                               "--remote-debugging-port=9341", f"--user-data-dir={SCRATCH / 'chrome'}", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shots = ROOT / "captures" / "servo_health"
    shots.mkdir(parents=True, exist_ok=True)
    try:
        for _ in range(100):
            try:
                t.get("http://127.0.0.1:8793", "/api/robot/state")
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.2)
        time.sleep(2)
        asyncio.run(ui("http://localhost:8793/", feed, shots))
        ev = [json.loads(x) for x in (run / "events" / "events.jsonl").read_text().splitlines()]
        alerts = [e for e in ev if e["procedure"] == "Servo_Alert"]
        check("each red onset logged once as a Servo_Alert event (IDs 1, 7, 5, then 8)", len(alerts) == 4,
              "; ".join(e["reason"] for e in alerts))
        print(f"   screenshots: {shots}/servo_alerts.png, servo_telemetry_lost.png")
    finally:
        feed.stop.set()
        chrome.terminate()
        hub.terminate()
        hub.wait(10)


def main():
    part_limits_and_levels()
    part_hub_reader()
    part_handover()
    if "--no-ui" not in sys.argv:
        part_ui()
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} servo health checks passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
