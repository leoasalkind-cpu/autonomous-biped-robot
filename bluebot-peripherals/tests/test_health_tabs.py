#!/usr/bin/env python3
"""Robot Dashboard | Hardware Health tabs, in real Chromium. No walker, nothing moves, no paid model call.

    .venv/bin/python tests/test_health_tabs.py            # replay hub only
    .venv/bin/python tests/test_health_tabs.py --live     # also the running hub on 127.0.0.1:8770 (read-only page)

1. replay hub (door_propose: mock model, fixture sensors, no walker), with an active Observation Test started from the
   page's own client id (the operator):
   Robot Dashboard is the default (four panels in a 2×2 grid, no health table); Hardware Health shows the Pi row and the
   servo rows with the Pi temperature in the same coloured-number + label cell and column as the servos, core voltage
   labelled apart from the supply, "Not measured" for missing readings; the URL and history never change; the hub
   WebSocket is never reopened and the operator ping keeps going (~1/s) on both tabs; Stop Task is reachable from the
   tab bar while the timeline is hidden; the timeline scroll position and follow mode survive the round trip; a critical
   alert (injected into the page's copy of the status) shows on both tabs and switching never beeps; back on Robot
   Dashboard the camera and LiDAR feeds still update and Observe still works (mock model).
2. --live: the running hub, page only (no control request): fresh Pi and servo readings on Hardware Health, then live
   camera / LiDAR / 3D on Robot Dashboard and enabled task buttons.
Screenshots: captures/health_tabs/.
"""
import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import replay_stack as rs  # noqa: E402
from test_lidar_match import Tab  # noqa: E402
from test_sidebar_ui import post, state, wait  # noqa: E402

RESULTS = []
SHOTS = ROOT / "captures" / "health_tabs"
DBG = 9346

# Counts WebSocket opens per path and operator pings; can add a fake servo alert to the page's copy of the hub status.
PROBE = r"""(() => {
  const W = window.WebSocket;
  window.__probe = { opened: {}, pings: 0, pingAt: [], msgs: {}, errors: [] };
  addEventListener("error", (e) => window.__probe.errors.push(String(e.message)));
  window.WebSocket = class extends W {
    constructor(u, p) { super(u, p); const path = new URL(u).pathname; __probe.opened[path] = (__probe.opened[path] || 0) + 1; }
    send(d) { if (String(d).includes('"ping"')) { __probe.pings++; __probe.pingAt.push(Math.round(performance.now())); } return super.send(d); }
    set onmessage(fn) {
      const path = new URL(this.url).pathname;
      super.onmessage = (ev) => {
        __probe.msgs[path] = (__probe.msgs[path] || 0) + 1;
        let d = ev.data;
        if (path === "/ws" && window.__fakeAlert && typeof d === "string") {
          const j = JSON.parse(d);
          if (j.type === "status" || j.type === "hello") { j.health = j.health || {}; j.health.servo_alerts = [window.__fakeAlert]; d = JSON.stringify(j); }
        }
        fn.call(this, { data: d });
      };
    }
    get onmessage() { return super.onmessage; }
  };
})();"""

SNAP = r"""(() => {
  const r = (e) => { if (!e) return null; const b = e.getBoundingClientRect(); return {x: b.left, y: b.top, w: b.width, h: b.height}; };
  const vis = (e) => !!e && getComputedStyle(e).visibility === 'visible' && e.getClientRects().length > 0;
  const top = (e) => { const b = e.getBoundingClientRect(); const h = document.elementFromPoint(b.left + b.width / 2, b.top + Math.min(8, b.height / 2));
                      return !!h && (h === e || e.contains(h)); };
  const rows = [...document.querySelectorAll('#health-rows tr')];
  const cells = (tr) => [...tr.children].map((td) => ({cls: td.className, b: td.querySelector('b')?.textContent || null,
      why: td.querySelector('.why')?.textContent || null, text: td.textContent, x: Math.round(td.getBoundingClientRect().left)}));
  const list = document.getElementById('timeline');
  const cam = document.getElementById('camera-img');
  return JSON.stringify({
    url: location.href, hist: history.length, tabRobot: document.getElementById('tab-robot').getAttribute('aria-selected'),
    robotVisible: ['view-robot', 'view-map', 'view-lidar', 'view-camera'].map((id) => vis(document.getElementById(id))),
    panels: ['view-robot', 'view-map', 'view-lidar', 'view-camera'].map((id) => r(document.getElementById(id))),
    healthShown: !document.getElementById('health-view').hidden && vis(document.querySelector('#health-view .health')),
    healthInRobot: !!document.querySelector('#views .health'),
    sidebarVisible: vis(document.getElementById('sidebar')) && top(document.getElementById('task-stop')),
    rows: rows.map(cells), alertShown: !document.getElementById('servo-alert').hidden && top(document.getElementById('servo-alert')),
    tabTask: !document.getElementById('tab-task').hidden && top(document.getElementById('tab-task-stop')),
    tabTaskText: document.getElementById('tab-task').innerText,
    scroll: list.scrollTop, scrollH: list.scrollHeight, clientH: list.clientHeight,
    agentState: document.getElementById('agent-state').textContent,
    cam: cam.src.slice(0, 40), camW: cam.naturalWidth, probe: window.__probe, beeps: window.__servoBeeps,
    canvas3d: (() => { const c = document.querySelector('#robot-body canvas'); return c ? {w: c.width, h: c.height, vis: getComputedStyle(c).visibility} : null; })(),
    legend: document.getElementById('pi-legend').textContent, dot: !document.getElementById('tab-health-dot').hidden,
  }); })()"""


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


async def snap(tab):
    return json.loads(await tab.js(SNAP))


async def open_probed(tab):
    await tab.call("Page.enable")
    await tab.call("Page.addScriptToEvaluateOnNewDocument", source=PROBE)
    await tab.call("Page.reload", ignoreCache=True)
    for _ in range(120):
        v = await tab.js("document.getElementById('stage')?.textContent || ''") or ""
        if v.startswith("stage ") and "—" not in v and await tab.js("!!window.__probe"):
            return
        await asyncio.sleep(0.25)


async def settle_3d(tab):
    """Wait for the 3D view's first drawing (software WebGL in headless Chromium on the Pi is slow)."""
    for _ in range(240):
        v = await tab.js("(() => { const c = document.querySelector('#robot-body canvas'); return c ? getComputedStyle(c).visibility : ''; })()")
        if v == "visible":
            break
        await asyncio.sleep(0.25)
    for _ in range(60):
        await asyncio.sleep(1.0)
        gaps = json.loads(await tab.js("JSON.stringify(__probe.pingAt.slice(-4).map((v, i, a) => i ? v - a[i - 1] : 0).slice(1))"))
        if len(gaps) == 3 and max(gaps) < 1500:
            return


async def click(tab, id_):
    await tab.js(f"document.getElementById('{id_}').click()")
    await asyncio.sleep(0.15)


def health_checks(s, label):
    rows = s["rows"]
    pi = rows[0] if rows else []
    servo = rows[1:]
    check(f"{label}: Pi row + 8 servo rows", len(rows) == 9 and pi and pi[0]["text"] == "Raspberry Pi 4",
          f"{len(rows)} rows: " + ", ".join(r[0]["text"].split(" · ")[-1] for r in rows))
    if not pi:
        return
    t = pi[1]
    check(f"{label}: Pi temperature = coloured number + short label, like the servo temperatures",
          t["cls"].startswith("lv lv-") and t["b"] and t["why"] and (t["b"].endswith("°C") or t["b"] == "Not measured"),
          f"{t['b']} / {t['why']} ({t['cls']})")
    same_cols = all(len(r) == len(pi) and [c["x"] for c in r] == [c["x"] for c in pi] for r in servo)
    check(f"{label}: Pi cells in the same columns as the servo rows", same_cols and servo and servo[0][1]["cls"].startswith("lv"),
          f"x = {[c['x'] for c in pi]}")
    check(f"{label}: supply 'Not measured', SoC core voltage labelled separately",
          pi[2]["b"] == "Not measured" and "SoC core voltage" in pi[5]["text"] and "not the supply" in pi[5]["text"]
          and "Supply" not in pi[5]["text"], pi[5]["text"][:120])
    check(f"{label}: Pi threshold legend shown", "Pi 4 SoC temperature" in s["legend"] and "80" in s["legend"], s["legend"][:90])


async def part_replay(url):
    async with Tab(DBG, url + "/") as tab:
        await tab.call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
        await open_probed(tab)
        cid = await tab.js("sessionStorage.getItem('bluebot-client')")
        post(url, "/api/robot/task/start", {"request_id": "tabs-1", "mode": "propose"}, cid)
        tid = state(url)["task_id"]
        post(url, "/api/robot/task/finish_recording", {"task_id": tid}, cid)
        wait(url, lambda t: t["state"] == "awaiting_observe" and t["steps"] and t["steps"][-1].get("decision"))
        await asyncio.sleep(1.5)
        s0 = await snap(tab)
        p = s0["panels"]
        check("Robot Dashboard is the default: 3D, map, LiDAR, camera visible in a 2×2 grid, timeline visible, no health table",
              s0["tabRobot"] == "true" and all(s0["robotVisible"]) and not s0["healthShown"] and not s0["healthInRobot"]
              and s0["sidebarVisible"] and abs(p[0]["y"] - p[1]["y"]) < 2 and abs(p[2]["y"] - p[3]["y"]) < 2 and p[2]["y"] > p[0]["y"],
              "panels " + ", ".join(f"{q['w']:.0f}×{q['h']:.0f}" for q in p))
        await tab.shot(SHOTS / "robot_dashboard.png")

        # timeline: scroll to a middle position (not following), remember it
        await tab.js("document.getElementById('timeline').scrollTop = 40")
        await asyncio.sleep(0.4)
        before = await snap(tab)
        # a critical alert (page copy of the status only), sound on, then acknowledged: from now on no beep is due
        await tab.js("window.__fakeAlert = {key: 'fake-ID6-temperature', id: 6, joint: 'left_knee', measure: 'temperature', "
                     "value: 71, unit: '°C', threshold: '≥ 70 °C', since: Date.now() / 1000, lost: false}")
        await asyncio.sleep(1.2)
        await click(tab, "sound-btn")
        await asyncio.sleep(1.2)
        beeps_on = await tab.js("window.__servoBeeps")
        await tab.js("document.querySelector('#servo-alert .btn').click()")
        await asyncio.sleep(0.6)
        b0 = await tab.js("window.__servoBeeps")
        pings0, url0, hist0, opened0 = before["probe"]["pings"], before["url"], before["hist"], dict(before["probe"]["opened"])
        t_switch = await tab.js("performance.now()")

        await click(tab, "tab-health")
        await asyncio.sleep(2.5)
        h = await snap(tab)
        check("Hardware Health: shown in place, robot panels and timeline hidden, same URL and no history entry",
              h["healthShown"] and not any(h["robotVisible"]) and not h["sidebarVisible"] and h["url"] == url0 and h["hist"] == hist0,
              h["url"])
        health_checks(h, "Hardware Health (replay)")
        check("critical alert banner visible on Hardware Health", h["alertShown"])
        check("active task: state and Stop Task in the tab bar while the timeline is hidden", h["tabTask"] and state(url)["state"] == "awaiting_observe"
              and "Proposed" in h["tabTaskText"], h["tabTaskText"].replace("\n", " "))
        await tab.shot(SHOTS / "hardware_health.png")
        for _ in range(10):                          # rapid switching
            await click(tab, "tab-robot")
            await click(tab, "tab-health")
        await asyncio.sleep(1.0)
        await click(tab, "tab-robot")
        await asyncio.sleep(2.0)
        r = await snap(tab)
        check("back on Robot Dashboard: panels and timeline visible, health hidden", all(r["robotVisible"]) and r["sidebarVisible"]
              and not r["healthShown"] and r["url"] == url0 and r["hist"] == hist0)
        check("critical alert banner visible on Robot Dashboard", r["alertShown"])
        check("sound on: one confirmation beep; switching 21 times never beeps", beeps_on >= 1 and r["beeps"] == b0,
              f"beeps after enabling {beeps_on}, before switching {b0}, after {r['beeps']}")
        at = [t for t in r["probe"]["pingAt"] if t >= t_switch]
        gap = max((b - a for a, b in zip(at, at[1:])), default=None)
        check("hub WebSocket not reopened; operator ping every ~1 s through the switches (max gap < 2 s)",
              r["probe"]["opened"] == opened0 and len(at) >= 5 and gap is not None and gap < 2000,
              f"opened {r['probe']['opened']}, {len(at)} pings, max gap {gap} ms")
        check("timeline scroll position unchanged by the round trip", abs(r["scroll"] - before["scroll"]) <= 1,
              f"{before['scroll']} -> {r['scroll']} (list {before['scrollH']} / {before['clientH']} px)")
        check("same active task and state", r["agentState"] == before["agentState"] and state(url)["task_id"] == tid
              and state(url)["state"] == "awaiting_observe", r["agentState"])
        m0 = dict(r["probe"]["msgs"])
        await asyncio.sleep(2.0)
        m1 = (await snap(tab))["probe"]["msgs"]
        check("live feeds still updating on Robot Dashboard (camera, LiDAR, servo pose, status)",
              all(m1.get(k, 0) > m0.get(k, 0) for k in ("/ws/camera", "/ws/lidar", "/ws")),
              ", ".join(f"{k} +{m1.get(k, 0) - m0.get(k, 0)}" for k in sorted(m1)))
        await tab.shot(SHOTS / "robot_dashboard_after.png")
        # task controls still work: Observe again (mock model) from the page, then Stop Task from the tab bar
        await click(tab, "pp-still")
        t = wait(url, lambda t: t["state"] == "awaiting_observe" and len(t["steps"]) == 2, 30)
        check("task controls work after switching: 'Not moved → Observe' gives a new proposal (mock model)", len(t["steps"]) == 2,
              f"{len(t['steps'])} steps, {t['state']}")
        await click(tab, "tab-health")
        await asyncio.sleep(1.0)
        await click(tab, "tab-task-stop")
        t = wait(url, lambda t: t["state"] == "stopped", 10)
        await asyncio.sleep(1.0)
        h2 = await snap(tab)
        check("Stop Task from the tab bar stops the task; the strip disappears", t["state"] == "stopped" and not h2["tabTask"], t["state"])
        await tab.js("window.__fakeAlert = null")
        check("no page errors", not r["probe"]["errors"] and not h2["probe"]["errors"], str(h2["probe"]["errors"]))


async def part_live(url):
    async with Tab(DBG, url + "/") as tab:
        await tab.call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
        await open_probed(tab)
        await settle_3d(tab)
        s0 = await snap(tab)
        check("live: Robot Dashboard by default", s0["tabRobot"] == "true" and all(s0["robotVisible"]) and not s0["healthShown"])
        await click(tab, "tab-health")
        await asyncio.sleep(3.0)
        h = await snap(tab)
        health_checks(h, "live Hardware Health")
        check("live: 3D canvas hidden with its tab (not drawn over the table)", h["canvas3d"] and h["canvas3d"]["vis"] == "hidden",
              json.dumps(h["canvas3d"]))
        pi = h["rows"][0] if h["rows"] else []
        ages = [r[6]["text"] for r in h["rows"]]
        def secs(txt):
            import re
            v = [float(x) for x in re.findall(r"([0-9.]+) s", txt)]
            return max(v) if v and "never" not in txt else None
        pi_age = secs(ages[0]) if ages else None
        check("live: Pi reading fresh (≤ 15 s)", pi_age is not None and pi_age <= 15, f"{ages[0] if ages else '?'} · {pi and pi[1]['b']}"
              f" / {pi and pi[1]['why']}")
        servo_ages = [secs(a) for a in ages[1:]]
        print("      servo rows: " + " | ".join(f"{r[0]['text'].split(' · ')[-1]} {r[1]['b']} {r[2]['b']} {r[5]['text'].split(' ')[0]} [{r[6]['text']}]"
                                             for r in h["rows"][1:]))
        check("live: servo readings fresh (temperature, voltage and position all ≤ 5 s old on every servo)",
              servo_ages and all(a is not None and a <= 5 for a in servo_ages), str(servo_ages))
        await tab.shot(SHOTS / "live_hardware_health.png")
        await asyncio.sleep(2.0)
        h2 = await snap(tab)
        check("live: readings keep updating while Hardware Health is shown", [r[6]["text"] for r in h2["rows"]] != ages)
        await click(tab, "tab-robot")
        await asyncio.sleep(1.0)
        m0 = (await snap(tab))["probe"]["msgs"]
        await asyncio.sleep(3.0)
        r = await snap(tab)
        m1 = r["probe"]["msgs"]
        check("live: back on Robot Dashboard, camera / LiDAR / servo-pose / status feeds updating, nothing reopened",
              all(m1.get(k, 0) > m0.get(k, 0) for k in ("/ws/camera", "/ws/lidar", "/ws"))
              and r["probe"]["opened"] == s0["probe"]["opened"],
              ", ".join(f"{k} +{m1.get(k, 0) - m0.get(k, 0)}" for k in sorted(m1)) + f" · opened {r['probe']['opened']}")
        check("live: camera image and 3D view present", r["camW"] > 0 and r["canvas3d"] and r["canvas3d"]["w"] > 300,
              f"camera {r['camW']} px wide, 3D canvas {r['canvas3d']}")
        btn = json.loads(await tab.js("JSON.stringify(['task-start','task-propose','task-stop'].map(id => "
                                      "({id, hidden: document.getElementById(id).hidden, disabled: document.getElementById(id).disabled})))"))
        check("live: task controls present (Start Task and Start Observation Test enabled; not pressed: no paid call)",
              all(not b["hidden"] for b in btn[:2]) and not btn[0]["disabled"] and not btn[1]["disabled"], json.dumps(btn))
        await tab.shot(SHOTS / "live_robot_dashboard.png")
        check("live: no page errors", not r["probe"]["errors"], str(r["probe"]["errors"]))


def chromium(port, webgl):
    """Headless Chromium. The replay part runs without WebGL: on the Pi, software WebGL (SwiftShader) freezes the page
    for seconds while drawing the robot, longer than the 4 s operator lease (same with the pre-tabs UI); a Mac browser
    has a GPU. The live part (no task) keeps software WebGL so the 3D view is checked too."""
    tmp = Path(tempfile.mkdtemp(prefix="tabs_"))
    gl = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] if webgl else ["--disable-gpu"]
    proc = subprocess.Popen(["chromium", "--headless=new", "--no-sandbox", *gl, f"--remote-debugging-port={port}",
                             f"--user-data-dir={tmp}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1)
            break
        except Exception:  # noqa: BLE001
            time.sleep(0.2)
    return proc, tmp


def main():
    global DBG
    if not shutil.which("chromium"):
        print("chromium not found")
        sys.exit(1)
    SHOTS.mkdir(parents=True, exist_ok=True)
    print("1. tabs on a replay hub (door_propose: mock model, fixture sensors, no walker)")
    chrome, tmp = chromium(DBG, webgl=False)
    try:
        stack = rs.start("door_propose", port=8799)
        try:
            asyncio.run(part_replay("http://localhost:8799"))
        finally:
            rs.stop(stack)
    finally:
        chrome.terminate()
        shutil.rmtree(tmp, ignore_errors=True)
    if "--live" in sys.argv:
        print("2. the running hub on 127.0.0.1:8770 (page only, no control request)")
        DBG += 1
        chrome, tmp = chromium(DBG, webgl=True)
        try:
            asyncio.run(part_live("http://localhost:8770"))
        finally:
            chrome.terminate()
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n   screenshots: {SHOTS}")
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} tab checks passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
