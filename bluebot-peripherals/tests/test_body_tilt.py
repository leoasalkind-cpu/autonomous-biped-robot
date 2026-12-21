#!/usr/bin/env python3
"""Body pitch / roll for the 3D robot view. No hardware is opened (a fake spidev stands in for the ISM330), nothing
moves, no paid call.

    .venv/bin/python tests/test_body_tilt.py

1. math: the walker's convention (pitch + = leaning forward, roll + = right side down) through the real IMU mounting
   calibration (walker hardware_config.json imu.sensor_to_robot).
2. IMU hand-over (fake spidev, private lock folder): the hub reader never opens the IMU unless the hub's telemetry
   holds the servo bus; yield_now() closes it and restores the registers; a walker's servo-bus claim closes it; with
   the real servos.Telemetry hooks, the IMU is already free when the servo-bus lock is released to a walker.
3. 3D view in Chromium against replay hubs: UNKNOWN (drawn upright) without an IMU, the clearly-labelled feet estimate,
   the walker's measured pitch with its source; torso tilt direction; the lowest sole on the floor; measured joint
   angles unchanged by the body tilt. Screenshots: captures/body_tilt/.
"""
import asyncio
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tests")]
RESULTS = []
SHOTS = ROOT / "captures" / "body_tilt"


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def accel_for(R, pitch, roll):
    import numpy as np
    d = np.array([math.tan(math.radians(pitch)), -math.tan(math.radians(roll)), -1.0])
    d /= np.linalg.norm(d)
    return -R.T @ d                       # down = -(R a)/|a|  =>  a = -R^T down (1 g)


def part_math():
    print("1. math")
    import agent_config
    import body_tilt
    R, note = body_tilt.load_mount(agent_config.load()["walker_dir"])
    check("IMU mounting calibration loads", R is not None, note)
    if R is None:
        return
    for p, r in ((0, 0), (10, 0), (-7, 0), (0, 5), (12, -4)):
        gp, gr, _ = body_tilt.pitch_roll(R, accel_for(R, p, r))
        check(f"pitch {p:+} roll {r:+} round-trips", abs(gp - p) < 1e-6 and abs(gr - r) < 1e-6, f"{gp:.3f}, {gr:.3f}")


# ------------------------------------------------------------------ 2. hand-over (runs in a child process)

class FakeSpi:
    opened = 0
    open_now = 0
    regs = {0x10: 0x00, 0x12: 0x04}
    accel = (0, 0, 0)

    def open(self, bus, dev):
        FakeSpi.opened += 1
        FakeSpi.open_now += 1

    def close(self):
        FakeSpi.open_now -= 1

    def xfer2(self, data):
        reg = data[0]
        if reg & 0x80:
            reg &= 0x7F
            n = len(data) - 1
            if reg == 0x0F:
                return [0, 0x6B]
            if reg == 0x1E:
                return [0, 1]
            if reg == 0x28:
                import struct
                return [0, *struct.pack("<3h", *FakeSpi.accel)][:n + 1]
            return [0, FakeSpi.regs.get(reg, 0)]
        FakeSpi.regs[reg] = data[1]
        return [0, 0]


def until(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def child_handover():
    sys.modules["spidev"] = types.SimpleNamespace(SpiDev=FakeSpi)
    import agent_config
    import body_tilt
    import devices
    walker_dir = agent_config.load()["walker_dir"]
    R, _ = body_tilt.load_mount(walker_dir)
    a = accel_for(R, 10, -5) / body_tilt.A_LSB_G
    FakeSpi.accel = tuple(int(round(v)) for v in a)

    def imu_free():
        try:
            devices.acquire("IMU", None, "test probe").release()
            return True
        except devices.DeviceBusy:
            return False

    t = body_tilt.BodyTilt(walker_dir)
    t.start()
    time.sleep(1.5)
    check("no hub-held servo bus: the IMU is never opened", FakeSpi.opened == 0 and t.state == "no_bus", t.state)
    t.allow()
    ok = until(lambda: t.snapshot()["fresh"])
    s = t.snapshot()
    check("allowed: live, fresh pitch/roll from the (fake) accelerometer",
          ok and abs(s["pitch_deg"] - 10) < 0.1 and abs(s["roll_deg"] + 5) < 0.1 and s["still"], json.dumps(s)[:160])
    check("while reading, the shared IMU lock is held", not imu_free())
    t0 = time.monotonic()
    closed = t.yield_now()
    check("yield_now() returns with the IMU closed and unlocked", closed and FakeSpi.open_now == 0 and imu_free(),
          f"{1000 * (time.monotonic() - t0):.0f} ms")
    check("registers restored after closing", FakeSpi.regs[0x10] == 0x00 and FakeSpi.regs[0x12] == 0x04,
          f"CTRL1_XL={FakeSpi.regs[0x10]:#04x} CTRL3_C={FakeSpi.regs[0x12]:#04x}")
    n = FakeSpi.opened
    time.sleep(1.5)
    check("after yield_now the IMU stays closed until allowed again", FakeSpi.opened == n and t.state == "no_bus", t.state)

    # A walker's servo-bus claim (request file from another live process) closes the IMU at once.
    t.allow()
    until(lambda: t.snapshot()["fresh"])
    other = subprocess.Popen(["sleep", "30"])
    req = devices.LOCK_DIR / "servo bus.request"
    req.write_text(json.dumps({"pid": other.pid, "who": "test walker", "port": "/dev/fake"}))
    check("walker claim request: IMU closed and unlocked within 0.5 s", until(imu_free, 0.5) and FakeSpi.open_now == 0)
    check("state says the IMU is left to the walker", until(lambda: t.state == "walker", 2.0), t.why)
    req.unlink()
    t.stop_event.set()
    t.yield_now()
    t.join(3)

    # The real servos.Telemetry hooks: IMU closed BEFORE the servo-bus lock is let go.
    import contextlib
    import servobus
    import servos
    servobus.open_bus = lambda port: contextlib.nullcontext(None)
    servos.Telemetry._poll_position = lambda self, link, sid, started: None
    servos.Telemetry._poll_health = lambda self, link, sid: None
    log = []
    orig_release = devices.Ownership.release

    def release(self):
        if self.name == "servo bus" and self._handle:
            log.append(("bus released", imu_free(), FakeSpi.open_now))
        orig_release(self)
    devices.Ownership.release = release
    tilt = body_tilt.BodyTilt(walker_dir)
    tel = servos.Telemetry("/dev/fake-servo-port", after_acquire=tilt.allow, before_release=tilt.yield_now)
    tilt.start()
    tel.start()
    check("telemetry holds the bus -> body tilt live", until(lambda: tilt.snapshot()["fresh"], 4.0), tilt.state)
    req.write_text(json.dumps({"pid": other.pid, "who": "test walker", "port": "/dev/fake-servo-port"}))
    until(lambda: log, 3.0)
    check("hand-over: when the servo-bus lock is released the IMU is already closed and free",
          log and log[0][1] and log[0][2] == 0, str(log))
    got_bus = got_imu = False
    try:
        devices.acquire("servo bus", None, "test walker").release()
        got_bus = True
        devices.acquire("IMU", None, "test walker").release()
        got_imu = True
    except devices.DeviceBusy as exc:
        print("   ", exc)
    check("a walker then gets the servo bus and the IMU", got_bus and got_imu)
    check("body tilt stays off while the claim is pending", until(lambda: tilt.state == "walker", 2.0) and FakeSpi.open_now == 0,
          tilt.state)
    req.unlink()
    other.kill()
    tel.stop()
    tilt.stop_event.set()
    tel.join(5)
    tilt.join(3)
    print("RESULT_JSON " + json.dumps(RESULTS))


def part_handover():
    print("2. IMU hand-over (fake spidev, private lock folder)")
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, XDG_RUNTIME_DIR=tmp)
        out = subprocess.run([sys.executable, __file__, "--child-handover"], env=env, capture_output=True, text=True,
                             timeout=90)
    for line in out.stdout.splitlines():
        if line.startswith("RESULT_JSON "):
            RESULTS.extend(json.loads(line[12:]))
        else:
            print(line)
    if out.returncode:
        print(out.stderr[-2000:])
        check("hand-over child process exited cleanly", False, f"exit {out.returncode}")


# ------------------------------------------------------------------ 3. UI

VIEW_JS = """(() => { const v = window.blueBotRobot; const b = document.getElementById('robot-tilt');
  const hidden = ['robot-tilt-text', 'robot-axes', 'robot-labels', 'robot-front', 'robot-side', 'robot-home', 'robot-estimate'].filter(id => {
    const e = document.getElementById(id); if (e.hidden) return false; const r = e.getBoundingClientRect();
    const hit = document.elementFromPoint(r.left + Math.min(r.width / 2, 12), r.top + r.height / 2); return !(hit && (hit === e || e.contains(hit))); });
  return JSON.stringify({ready: !!v, covered: hidden, kind: b.dataset.kind, pitch: b.dataset.pitch, text: document.getElementById('robot-tilt-text').textContent,
    src: document.getElementById('robot-tilt-src').textContent, est_hidden: document.getElementById('robot-estimate').hidden,
    pose: v && v.bodyPose()}); })()"""


async def wait_js(tab, expr, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        v = await tab.js(expr)
        if v:
            return v
        await asyncio.sleep(0.25)
    return None


async def part_ui_unknown(url, dbg):
    from test_lidar_match import Tab
    async with Tab(dbg, url + "/") as tab:
        await tab.call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
        await wait_js(tab, "!!window.blueBotRobot && document.getElementById('robot-tilt').dataset.kind === 'unknown'")
        s = json.loads(await tab.js(VIEW_JS))
        p = s["pose"]
        check("no IMU: badge says UNKNOWN, drawn upright, with the reason", s["kind"] == "unknown"
              and "UNKNOWN" in s["text"] and "drawn upright" in s["text"] and "replay" in s["src"], f"{s['text']} | {s['src']}")
        check("unknown: torso drawn upright", p["pitch_deg"] is None and abs(p["torso_up"][2] - 1) < 1e-6, str(p["torso_up"]))
        check("lowest sole on the floor", abs(p["lowest_sole_z"] - p["floor_z"]) < 1e-5, f"lift {p['lift_m'] * 1000:.1f} mm")
        check("'Estimate from feet' offered", not s["est_hidden"])
        check("badge and view buttons are on top of the 3D canvas (clickable)", not s["covered"], str(s["covered"]))
        await tab.shot(SHOTS / "unknown.png")

        # direct view checks (one synchronous evaluation, so no servo snapshot can interleave)
        r = json.loads(await tab.js("""(() => { const v = window.blueBotRobot; const out = {};
          const ank = {}; for (const n of v.jointNames) ank[n] = /ankle/.test(n) ? 0.1 : 0;
          v.setJointAngles(ank); const before = v.renderedAngles();
          out.est = v.estimateFromFeet();
          v.setBodyTilt({pitch_deg: 10, roll_deg: 0}); out.p10 = v.bodyPose();
          v.setBodyTilt({pitch_deg: 0, roll_deg: 5}); out.r5 = v.bodyPose();
          v.setBodyTilt(out.est); out.flat = v.bodyPose();
          out.same = JSON.stringify(before) === JSON.stringify(v.renderedAngles());
          const asym = {}; for (const n of v.jointNames) asym[n] = /^left_ankle/.test(n) ? 0.1 : /ankle/.test(n) ? -0.1 : 0;
          v.setJointAngles(asym); out.asym = v.estimateFromFeet();
          v.setBodyTilt(null);
          return JSON.stringify(out); })()"""))
        e = r["est"]
        check("feet estimate, both ankles +0.1 rad: pitch magnitude 5.7°, roll 0, soles agree",
              abs(abs(e["pitch_deg"]) - 5.73) < 0.05 and abs(e["roll_deg"]) < 0.05 and e["disagreement_deg"] < 0.05,
              f"pitch {e['pitch_deg']:.2f} roll {e['roll_deg']:.2f} dis {e['disagreement_deg']:.2f}")
        up = r["p10"]["torso_up"]
        check("pitch +10° leans the torso toward the robot's front (model -y)",
              abs(up[1] + math.sin(math.radians(10))) < 1e-3 and abs(up[0]) < 1e-6, str(up))
        up = r["r5"]["torso_up"]
        check("roll +5° drops the robot's right side (torso top toward model -x)",
              abs(up[0] + math.sin(math.radians(5))) < 1e-3 and abs(up[1]) < 1e-6, str(up))
        check("tilted poses keep the lowest sole on the floor",
              all(abs(r[k]["lowest_sole_z"] - r[k]["floor_z"]) < 1e-5 for k in ("p10", "r5", "flat")))
        st = r["flat"]["sole_tilt_deg"]
        check("applying the feet estimate puts both soles flat", all(v < 0.05 for v in st.values()), str(st))
        check("joint angles unchanged by the body tilt", r["same"])
        check("feet estimate flags soles that cannot both be flat", r["asym"]["disagreement_deg"] > 10,
              f"{r['asym']['disagreement_deg']:.1f}°")

        await tab.js("document.getElementById('robot-estimate').click()")
        await asyncio.sleep(0.5)
        s = json.loads(await tab.js(VIEW_JS))
        check("estimate toggle: badge labelled ESTIMATED, assumption stated", s["kind"] == "estimated"
              and "ESTIMATED from feet" in s["text"] and "not measured" in s["src"], f"{s['text']} | {s['src'][:90]}")
        await tab.js("document.getElementById('robot-side').click()")
        await asyncio.sleep(0.4)
        await tab.shot(SHOTS / "estimated_side.png")
        await tab.js("document.getElementById('robot-estimate').click()")
        await asyncio.sleep(0.4)
        s = json.loads(await tab.js(VIEW_JS))
        check("estimate off again -> UNKNOWN", s["kind"] == "unknown")


async def part_ui_walker(url, dbg):
    from test_lidar_match import Tab
    async with Tab(dbg, url + "/") as tab:
        await tab.call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
        ok = await wait_js(tab, "!!window.blueBotRobot && document.getElementById('robot-tilt').dataset.kind === 'measured'", 60)
        s = json.loads(await tab.js(VIEW_JS))
        want = math.degrees(math.atan2(0.05, 0.998))          # mock walker gravity_robot [0.05, 0, -0.998]
        check("walker running: measured pitch from the walker IMU, with its source", bool(ok) and s["kind"] == "measured"
              and abs(float(s["pitch"]) - want) < 0.02 and "walker IMU" in s["src"] and "mock" in s["src"].lower(),
              f"{s['text']} | {s['src']}")
        check("pitch shown in degrees with the lean direction", "+2.9°" in s["text"] and "leaning forward" in s["text"], s["text"])
        check("measured: no estimate button", s["est_hidden"])
        check("badge and view buttons are on top of the 3D canvas (clickable)", not s["covered"], str(s["covered"]))
        p = s["pose"]
        check("measured pitch applied to the drawing, sole on the floor", abs(p["pitch_deg"] - want) < 0.02
              and abs(p["lowest_sole_z"] - p["floor_z"]) < 1e-5)
        await tab.js("document.getElementById('robot-side').click()")
        await asyncio.sleep(0.4)
        await tab.shot(SHOTS / "walker_side.png")


async def ui(dbg):
    import replay_stack as rs
    a = rs.start("door_propose", 8797)
    b = rs.start("turn_picture", 8798)
    try:
        for port in (8797, 8798):
            import urllib.request
            end = time.time() + 30
            while time.time() < end:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2)
                    break
                except OSError:
                    time.sleep(0.3)
        print("3. 3D view, replay without a walker (door_propose)")
        await part_ui_unknown("http://127.0.0.1:8797", dbg)
        print("   3D view, replay with the mock walker running (turn_picture)")
        await part_ui_walker("http://127.0.0.1:8798", dbg)
    finally:
        rs.stop(a)
        rs.stop(b)


import contextlib  # noqa: E402


@contextlib.contextmanager
def chromium(port):
    import shutil
    import urllib.request
    tmp = Path(tempfile.mkdtemp(prefix="bodytilt_"))
    chrome = subprocess.Popen(["chromium", "--headless=new", "--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", f"--remote-debugging-port={port}",
                               f"--user-data-dir={tmp}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1)
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.2)
        yield port
    finally:
        chrome.terminate()
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    if "--child-handover" in sys.argv:
        child_handover()
        return
    SHOTS.mkdir(parents=True, exist_ok=True)
    part_math()
    part_handover()
    with chromium(9345) as dbg:
        asyncio.run(ui(dbg))
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
