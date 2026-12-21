#!/usr/bin/env python3
"""Command timeline sidebar + Observation Test recovery, in real Chromium against replay hubs (mock model, fixture
sensors, no walker, nothing moves, no paid call).

    .venv/bin/python tests/test_sidebar_ui.py

1. layout, at 1440×900 and 1280×720 with normal zoom, with a full observation loaded (door_propose scenario):
   the event list has its own scroll area of at least half the sidebar height; goal, state and the task controls are
   visible above it; the model image is a thumbnail that opens a dialog; the sensor readings are in a collapsed
   "Observation details"; the latest Model_Decision() event is fully visible in the list; the sidebar can be dragged
   wider (and the event list keeps its share).
2. recovery (propose_retry scenario): after a model timeout the panel says "No proposal received" and shows Retry
   Gemini; one click gives one fresh observation and a proposal on screen; after a 503, Retry and End test while the
   slow reply is pending: the test ends and the late reply never appears.
Screenshots: captures/sidebar_ui/.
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

RESULTS = []
SHOTS = ROOT / "captures" / "sidebar_ui"


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def post(url, path, body, cid="ui-test"):
    req = urllib.request.Request(url + path, data=json.dumps({"client_id": cid, **body}).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Bluebot-Client": cid})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def state(url):
    return json.loads(urllib.request.urlopen(url + "/api/robot/state", timeout=5).read())["task"]


def wait(url, pred, timeout=40):
    end = time.time() + timeout
    while time.time() < end:
        t = state(url)
        if t and pred(t):
            return t
        time.sleep(0.2)
    return state(url)


LAYOUT_JS = """(() => { const r = (id) => { const e = document.getElementById(id); if (!e) return null; const b = e.getBoundingClientRect();
  return {top: b.top, bottom: b.bottom, left: b.left, right: b.right, h: b.height, w: b.width, hidden: e.hidden}; };
  const list = document.getElementById('timeline'), side = document.getElementById('sidebar');
  const items = [...list.querySelectorAll('.item')].filter(i => i.querySelector('.proc')?.textContent === 'Model_Decision()');
  const last = items[items.length - 1]; const lb = list.getBoundingClientRect(); const ib = last ? last.getBoundingClientRect() : null;
  const agent = document.getElementById('agent').getBoundingClientRect();
  return JSON.stringify({side: r('sidebar'), list: r('timeline'), goal: r('agent-goal'), state: r('agent-state'), stop: r('task-stop'),
    moved: r('pp-moved'), still: r('pp-still'), thumb: r('pp-thumb'), agentBottom: agent.bottom,
    details_open: document.getElementById('pp-details').open, details_text: document.getElementById('pp-details').textContent.length,
    md_count: items.length, md: ib && {top: ib.top, bottom: ib.bottom, text: last.innerText.slice(0, 160)},
    md_visible: !!ib && ib.top >= lb.top - 1 && ib.bottom <= lb.bottom + 1, list_scroll: list.scrollHeight > list.clientHeight,
    font: getComputedStyle(last || list).fontSize, zoom: window.devicePixelRatio, inner: [innerWidth, innerHeight],
    unseen: ['agent-goal', 'agent-state', 'task-stop', 'pp-moved', 'pp-still', 'pp-thumb', 'pp-proposal', 'pp-details'].filter(id => {
      const e = id === 'pp-details' ? document.querySelector('#pp-details > summary') : document.getElementById(id); const b = e.getBoundingClientRect();
      const hit = document.elementFromPoint(b.left + Math.min(b.width / 2, 20), b.top + Math.min(b.height / 2, 8));
      return !(hit && (hit === e || e.contains(hit))); })}); })()"""


async def layout_checks(tab, label):
    await tab.call("Emulation.setDeviceMetricsOverride", width=label[0], height=label[1], deviceScaleFactor=1, mobile=False)
    await asyncio.sleep(1.5)
    await asyncio.sleep(0.3)                       # no manual scrolling: what the page's own follow mode shows
    s = json.loads(await tab.js(LAYOUT_JS))
    name = f"{label[0]}×{label[1]}"
    ctrl = [s[k] for k in ("goal", "state", "stop", "moved", "still")]
    check(f"{name}: event list ≥ half the sidebar height, own scroll area",
          s["list"]["h"] >= 0.5 * s["side"]["h"] - 1, f"list {s['list']['h']:.0f} px of sidebar {s['side']['h']:.0f} px")
    check(f"{name}: goal, state, Stop/End and Observe controls visible above the list",
          all(c and not c["hidden"] and c["bottom"] <= s["list"]["top"] + 1 and c["top"] >= s["side"]["top"] and c["h"] > 0 for c in ctrl)
          and s["agentBottom"] <= s["list"]["top"] + 1 and not s["unseen"], f"not visible: {s['unseen']} · " + " · ".join(f"{k} {s[k]['top']:.0f}-{s[k]['bottom']:.0f}" for k in
                                                                    ("goal", "stop", "moved")) + f" · list top {s['list']['top']:.0f}")
    check(f"{name}: model image as a thumbnail, sensor readings in collapsed Observation details",
          s["thumb"] and not s["thumb"]["hidden"] and s["thumb"]["w"] <= 100 and not s["details_open"] and s["details_text"] > 20,
          f"thumb {s['thumb']['w']:.0f}×{s['thumb']['h']:.0f} px")
    check(f"{name}: latest Model_Decision() event fully visible in the list at normal zoom (font {s['font']})",
          s["md_count"] >= 1 and s["md_visible"] and s["zoom"] == 1, (s["md"] or {}).get("text", "").replace("\n", " | ")[:140])
    await tab.shot(SHOTS / f"sidebar_{name}.png")
    return s


async def drag(tab, x0, y, dx):
    await tab.call("Input.dispatchMouseEvent", type="mouseMoved", x=x0, y=y)
    await tab.call("Input.dispatchMouseEvent", type="mousePressed", x=x0, y=y, button="left", clickCount=1)
    for k in range(1, 11):
        await tab.call("Input.dispatchMouseEvent", type="mouseMoved", x=x0 + dx * k / 10, y=y, button="left", buttons=1)
    await tab.call("Input.dispatchMouseEvent", type="mouseReleased", x=x0 + dx, y=y, button="left", clickCount=1)


async def ready(tab):
    for _ in range(80):
        v = await tab.js("document.getElementById('stage')?.textContent || ''") or ""
        if v.startswith("stage ") and "—" not in v:
            return
        await asyncio.sleep(0.25)


async def part_layout(url, dbg):
    async with Tab(dbg, url + "/") as tab:
        await ready(tab)
        # the page follows the task this tab sees; start it from the page's own client id so it is "the operator"
        cid = await tab.js("sessionStorage.getItem('bluebot-client')")
        post(url, "/api/robot/task/start", {"request_id": "ui-1", "mode": "propose"}, cid)
        tid = state(url)["task_id"]
        post(url, "/api/robot/task/finish_recording", {"task_id": tid}, cid)
        wait(url, lambda t: t["state"] == "awaiting_observe" and t["steps"] and t["steps"][-1].get("decision"))
        post(url, "/api/robot/task/observe", {"task_id": tid, "moved": True, "note": "turned right by hand"}, cid)
        wait(url, lambda t: t["state"] == "awaiting_observe" and len(t["steps"]) == 2)
        await asyncio.sleep(1.5)
        for size in ((1440, 900), (1280, 720)):
            s = await layout_checks(tab, size)
        await tab.js("document.getElementById('pp-thumb').click()")
        await asyncio.sleep(0.6)
        d = json.loads(await tab.js("JSON.stringify({open: document.getElementById('pp-dialog').open, "
                                    "w: document.getElementById('pp-dialog-img').naturalWidth})"))
        check("thumbnail click opens the model image in a dialog", d["open"] and d["w"] > 300, json.dumps(d))
        await tab.shot(SHOTS / "thumbnail_dialog.png")
        await tab.js("document.getElementById('pp-dialog').close()")
        await tab.js("document.getElementById('pp-details').open = true")
        await asyncio.sleep(0.4)
        o = json.loads(await tab.js(LAYOUT_JS))
        check("details opened: they scroll inside the task block; controls and the event list keep their place",
              o["list"]["h"] >= 0.5 * o["side"]["h"] - 1 and o["moved"]["bottom"] <= o["list"]["top"] + 1 and not o["unseen"],
              f"list {o['list']['h']:.0f}/{o['side']['h']:.0f} px")
        await tab.shot(SHOTS / "details_open.png")
        await tab.js("document.getElementById('pp-details').open = false")
        w0 = o["side"]["w"]
        await drag(tab, o["side"]["left"], o["side"]["top"] + 300, -220)
        await asyncio.sleep(0.8)
        o2 = json.loads(await tab.js(LAYOUT_JS))
        check("drag the sidebar edge: wider, width remembered, list still ≥ half", o2["side"]["w"] > w0 + 150
              and float(await tab.js("localStorage.getItem('bluebot-sidebar-w')") or 0) > w0 + 150
              and o2["list"]["h"] >= 0.5 * o2["side"]["h"] - 1, f"{w0:.0f} -> {o2['side']['w']:.0f} px")
        await tab.shot(SHOTS / "sidebar_wide_1280x720.png")
        await tab.js("localStorage.removeItem('bluebot-sidebar-w')")
        post(url, "/api/robot/task/stop", {"task_id": tid}, cid)


RETRY_JS = """JSON.stringify({prop: document.getElementById('pp-proposal').innerText, retry: !document.getElementById('pp-retry').hidden,
  retry_enabled: !document.getElementById('pp-retry').disabled, state: document.getElementById('agent-state').textContent})"""


async def part_retry(url, dbg):
    async with Tab(dbg, url + "/") as tab:
        await tab.call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
        await ready(tab)
        cid = await tab.js("sessionStorage.getItem('bluebot-client')")
        post(url, "/api/robot/task/start", {"request_id": "ui-r", "mode": "propose"}, cid)
        tid = state(url)["task_id"]
        post(url, "/api/robot/task/finish_recording", {"task_id": tid}, cid)
        wait(url, lambda t: t["state"] == "awaiting_observe" and len(t["steps"]) == 1)
        await asyncio.sleep(1.0)
        s = json.loads(await tab.js(RETRY_JS))
        fit = json.loads(await tab.js("JSON.stringify([...document.querySelectorAll('.pp-observe .btn')].filter(b => !b.hidden)"
                                      ".map(b => b.getBoundingClientRect().right <= document.getElementById('sidebar').getBoundingClientRect().right))"))
        check("Retry row fits inside the sidebar (wraps instead of overflowing)", fit and all(fit), str(fit))
        check("timeout: “No proposal received” and an enabled Retry Gemini button", "No proposal received" in s["prop"]
              and "timed out" in s["prop"] and s["retry"] and s["retry_enabled"], s["prop"].replace("\n", " | ")[:150])
        await tab.shot(SHOTS / "retry_offered.png")
        await tab.js("document.getElementById('pp-retry').click(); document.getElementById('pp-retry').click()")
        t = wait(url, lambda t: t["state"] == "awaiting_observe" and len(t["steps"]) == 2)
        await asyncio.sleep(1.0)
        s = json.loads(await tab.js(RETRY_JS))
        check("Retry Gemini (double-clicked): one new step, the proposal is displayed, Retry hidden again",
              len(t["steps"]) == 2 and "Proposed — not executed" in s["prop"] and "take_picture" in s["prop"] and not s["retry"],
              s["prop"].replace("\n", " | ")[:150])
        await tab.shot(SHOTS / "retry_success.png")
        post(url, "/api/robot/task/observe", {"task_id": tid, "moved": False}, cid)
        wait(url, lambda t: t["state"] == "awaiting_observe" and len(t["steps"]) == 3)
        await asyncio.sleep(1.0)
        s = json.loads(await tab.js(RETRY_JS))
        check("HTTP 503: “No proposal received” + Retry Gemini", "No proposal received" in s["prop"] and s["retry"],
              s["prop"].replace("\n", " | ")[:120])
        await tab.js("document.getElementById('pp-retry').click()")
        wait(url, lambda t: len(t["steps"]) == 4 and t["steps"][-1].get("state") == "deciding", 15)
        await asyncio.sleep(0.3)
        await tab.js("document.getElementById('task-stop').click()")
        wait(url, lambda t: t["state"] == "stopped", 10)
        await asyncio.sleep(4.5)
        s = json.loads(await tab.js(RETRY_JS))
        page = await tab.js("document.body.innerText")
        check("End test during the slow retry: stopped, the late reply never shown", "LATE REPLY" not in page
              and "Proposed — not executed" not in s["prop"] and "Stopped" in s["state"], s["state"])
        await tab.shot(SHOTS / "retry_end_test.png")


def main():
    if not shutil.which("chromium"):
        print("chromium not found")
        sys.exit(1)
    SHOTS.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="sidebar_"))
    chrome = subprocess.Popen(["chromium", "--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=9344",
                               f"--user-data-dir={tmp}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen("http://127.0.0.1:9344/json/version", timeout=1)
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.2)
        print("1. sidebar layout (door_propose replay: full observation, mock model)")
        stack = rs.start("door_propose", port=8795)
        try:
            asyncio.run(part_layout("http://localhost:8795", 9344))
        finally:
            rs.stop(stack)
        print("2. Observation Test recovery (propose_retry replay)")
        stack = rs.start("propose_retry", port=8796)
        try:
            asyncio.run(part_retry("http://localhost:8796", 9344))
        finally:
            rs.stop(stack)
    finally:
        chrome.terminate()
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n   screenshots: {SHOTS}")
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} sidebar UI checks passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
