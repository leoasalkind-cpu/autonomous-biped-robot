#!/usr/bin/env python3
"""Gemini request diagnosis from one saved step (no walker, no hub, no sensors: the saved observation is reused).

    .venv/bin/python tools/gemini_diag.py <step-id> parts                 # what goes over HTTPS, byte by byte (no network)
    (set -a; . ~/.config/bluebot/gemini.env; set +a
     .venv/bin/python tools/gemini_diag.py <step-id> models MODEL...)      # models.get per model (no generation)
    (... same env ...; .venv/bin/python tools/gemini_diag.py <step-id> send MODEL VARIANT [--note TEXT])
    .venv/bin/python tools/gemini_diag.py <step-id> table                 # all recorded sends

--thinking LEVEL adds generationConfig.thinkingConfig.thinkingLevel (as Aidan's mac_brain.py sets "minimal").
VARIANT: full (the exact saved request, JPEG restored from <step>-model.jpg), nojpeg (the same body with only the
image part removed), minimal (same system instruction, response schema and generationConfig; the user text is only
the goal and the available action names), control (service check: "Reply with the single word OK.", no system
instruction, no schema; its reply is not a proposal). Each send is ONE request through the hub's own GeminiClient._post (same
endpoint, header, 30 s overall deadline, no retry). Results (no key, no prompt) are appended to
captures/agent/diag/<step-id>-gemini.jsonl.
"""
import argparse
import base64
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import agent_config  # noqa: E402
import agent_contract as contract  # noqa: E402
import agent_gemini  # noqa: E402

AGENT = ROOT / "captures" / "agent"


def load(step):
    rec = json.loads((AGENT / f"{step}-request.json").read_text())
    body = rec["body"]
    jpg_path = AGENT / f"{step}-model.jpg"
    jpeg = jpg_path.read_bytes() if jpg_path.exists() else None
    for part in body["contents"][0]["parts"]:
        if "inlineData" in part:
            desc = part["inlineData"]["data"]
            want = desc.split("sha256 ")[1][:16]
            got = hashlib.sha256(jpeg).hexdigest()[:16]
            if got != want:
                sys.exit(f"{jpg_path.name} sha256 {got} does not match the request record ({want})")
            part["inlineData"]["data"] = base64.b64encode(jpeg).decode()
    reply = json.loads((AGENT / f"{step}-reply.json").read_text()) if (AGENT / f"{step}-reply.json").exists() else {}
    prompt = json.loads(body["contents"][0]["parts"][0]["text"])
    return body, jpeg, prompt, reply


def variant(body, prompt, name):
    b = json.loads(json.dumps(body))
    if name == "full":
        return b
    if name == "nojpeg":
        b["contents"][0]["parts"] = [p for p in b["contents"][0]["parts"] if "inlineData" not in p]
        return b
    if name == "minimal":
        text = json.dumps({"task_goal_verbatim": prompt["task_goal_verbatim"],
                           "available_actions": list(prompt["available_actions"])}, indent=1)
        b["contents"][0]["parts"] = [{"text": text}]
        return b
    if name == "control":           # service check: no system instruction, no schema, one short sentence
        return {"contents": [{"role": "user", "parts": [{"text": "Reply with the single word OK."}]}],
                "generationConfig": {"temperature": 0.2}}
    raise SystemExit(f"unknown variant {name}")


def wire(obj):
    return len(json.dumps(obj).encode())


def cmd_parts(step):
    body, jpeg, prompt, reply = load(step)
    data = json.dumps(body).encode()
    logged = (reply.get("http_timing") or {}).get("request_bytes")
    print(f"Step {step}: request body {len(data)} B as sent (json.dumps(body), same as GeminiClient._post)"
          + (f"; the hub logged {logged} B for the real attempt -> {'IDENTICAL size' if logged == len(data) else 'DIFFERENT'}" if logged else ""))
    print("Headers: Content-Type: application/json, x-goog-api-key (the key; not counted), Host, Content-Length.\n")
    text = body["contents"][0]["parts"][0]["text"]
    rows = [("systemInstruction (fixed rules text)", wire(body["systemInstruction"]), len(agent_gemini.SYSTEM.encode()))]
    rows.append(("user prompt JSON text (total)", wire(text), len(text.encode())))
    for k, v in prompt.items():
        piece = json.dumps({k: v}, indent=1, default=str)
        rows.append((f"   prompt.{k}", wire(piece) - 2, len(piece.encode())))
    obs = prompt.get("observation") or {}
    for k, v in sorted(obs.items(), key=lambda kv: -len(json.dumps(kv[1]))):
        piece = json.dumps({k: v}, indent=1, default=str)
        rows.append((f"      observation.{k}", wire(piece) - 2, len(piece.encode())))
    img = [p for p in body["contents"][0]["parts"] if "inlineData" in p]
    if img:
        rows.append((f"JPEG inlineData (base64 of {len(jpeg)} B JPEG)", wire(img[0]), len(jpeg)))
    gc = body["generationConfig"]
    rows.append(("generationConfig.responseJsonSchema", wire(gc["responseJsonSchema"]), None))
    rows.append(("generationConfig other (mime type, temperature)", wire({k: v for k, v in gc.items() if k != "responseJsonSchema"}), None))
    top = rows[0][1] + rows[1][1] + (rows[[r[0] for r in rows].index(next(r[0] for r in rows if r[0].startswith("JPEG")))][1] if img else 0) \
        + wire(gc)
    rows.append(("JSON envelope (keys, brackets)", len(data) - top, None))
    print(f"{'part':58} {'on the wire':>12} {'raw':>9}")
    for name, w, raw in rows:
        print(f"{name:58} {w:>10} B {'' if raw is None else f'{raw:>7} B'}")
    print("  (on the wire = bytes inside the HTTPS body: the prompt is a JSON string, so quotes and newlines are escaped;\n"
          "   the prompt.* and observation.* rows are pieces of the prompt total, they overlap with it.)\n")
    # Which files are carried, and which are only named
    mimes = [p["inlineData"]["mimeType"] for p in body["contents"][0]["parts"] if "inlineData" in p]
    print(f"Binary parts in the body: {mimes or 'none'} (the only non-text part).")
    paths = sorted({w.strip('",') for w in text.split() if w.strip('",').startswith("/") and "." in w})
    for p in paths:
        size = Path(p).stat().st_size if Path(p).exists() else None
        print(f"  path string in the prompt: {p} ({size} B on disk) -> only the path text ({len(p)} B) is sent")
    task_id = step.rsplit("-s", 1)[0]
    task = json.loads((AGENT / "tasks" / f"{task_id}.json").read_text()) if (AGENT / "tasks" / f"{task_id}.json").exists() else {}
    wav = (task.get("goal") or {}).get("audio_path")
    csv = AGENT / f"{step}-lidar.csv"
    for label, path in (("microphone WAV", wav), ("raw LiDAR CSV", str(csv))):
        if not path or not Path(path).exists():
            continue
        raw = Path(path).read_bytes()
        probe = raw[44:44 + 48] if path.endswith(".wav") else raw.splitlines()[3]
        b64 = base64.b64encode(raw[:3000]).decode()[:40]
        inside = probe in data or b64.encode() in data
        print(f"  {label}: {path} ({len(raw)} B): content {'FOUND' if inside else 'NOT present'} in the request body "
              f"(checked raw bytes and base64)")
    lid = obs.get("lidar") or {}
    print(f"  LiDAR in the prompt: summary only ({wire(lid)} B: {', '.join(list(lid)[:8])}...)")


def key_present():
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY is not in this environment. Run inside: (set -a; . ~/.config/bluebot/gemini.env; set +a; ...)")


def cmd_models(models):
    key_present()
    for m in models:
        req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{m}",
                                     headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                d = json.loads(r.read())
            print(f"{m}: HTTP 200 in {time.perf_counter() - t0:.2f} s · {d.get('displayName')} · version {d.get('version')} · "
                  f"input limit {d.get('inputTokenLimit')} · generateContent "
                  f"{'yes' if 'generateContent' in d.get('supportedGenerationMethods', []) else 'NO'} · thinking {d.get('thinking')}")
        except urllib.error.HTTPError as exc:
            print(f"{m}: HTTP {exc.code}: {agent_gemini._scrub(exc.read().decode(errors='replace'))[:300]}")
        except Exception as exc:  # noqa: BLE001
            print(f"{m}: {type(exc).__name__}: {agent_gemini._scrub(exc)}")


def quota_info(detail):
    """Quota name(s) and retry delay from a Google error body (QuotaFailure / RetryInfo details), if present."""
    try:
        err = json.loads(detail)["error"]
    except (ValueError, KeyError, TypeError):      # the client keeps the message text: parse its quota lines
        import re
        quotas = [dict(zip(("quotaMetric", "limit", "model"), m.groups())) for m in
                  re.finditer(r"Quota exceeded for metric: (\S+), limit: (\d+), model: ([\w.-]+)", detail or "")]
        delay = re.search(r"retry in ([\dhms.]+)", detail or "")
        return {k: v for k, v in (("quotas", quotas), ("retry_delay", delay and delay.group(1))) if v}
    out = {"status": err.get("status")}
    for d in err.get("details") or []:
        t = d.get("@type", "")
        if t.endswith("QuotaFailure"):
            out["quotas"] = [{k: v.get(k) for k in ("quotaMetric", "quotaId", "quotaDimensions", "quotaValue") if v.get(k)}
                             for v in d.get("violations") or []]
        elif t.endswith("RetryInfo"):
            out["retry_delay"] = d.get("retryDelay")
    return out


def cmd_send(step, model, var, note, thinking=None):
    key_present()
    body, jpeg, prompt, _ = load(step)
    b = variant(body, prompt, var)
    if thinking:                    # Gemini 3 thinkingLevel (REST generationConfig.thinkingConfig)
        b.setdefault("generationConfig", {})["thinkingConfig"] = {"thinkingLevel": thinking}
        var = f"{var}+thinking={thinking}"
    cfg = agent_config.load()
    client = agent_gemini.GeminiClient(model, cfg.get("gemini_timeout_s", 30.0))
    out = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step, "model": model, "variant": var, "note": note,
           "request_bytes": wire(b), "deadline_s": client.timeout_s}
    try:
        data, tm = client._post(b)
        out["timing"] = tm
        out["outcome"] = f"HTTP {tm.get('http_status')}"
        try:
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
            if var == "control":
                out["reply_text"] = text[:80]
                raise ValueError("control: not a proposal")
            reply = json.loads(text)
            out["reply"] = reply
            try:
                d = contract.validate(reply, cfg, list(prompt["available_actions"]))
                out["valid"] = True
                out["decision"] = contract.describe(d)
            except contract.ContractError as exc:
                out["valid"], out["invalid_why"] = False, str(exc)
        except (KeyError, IndexError, ValueError, TypeError):
            out["valid"], out["invalid_why"] = False, ("n/a (control; replied " + repr(out["reply_text"]) + ")" if var == "control" else
                                                       "unreadable reply: " + str((data.get("candidates") or [{}])[0].get("finishReason")))
        out["usage"] = data.get("usageMetadata")
    except agent_gemini.GeminiError as exc:
        out["timing"] = exc.timing
        out["outcome"] = exc.kind + (f" (HTTP {exc.timing.get('http_status')})" if exc.timing and exc.timing.get("http_status") else "")
        out["error"] = str(exc)[:400]
        if getattr(exc, "detail", None):
            out["error_body"] = exc.detail
            out["quota"] = quota_info(exc.detail)
        out["valid"] = False
    tm = out.get("timing") or {}
    ph = tm.get("phases_s") or {}
    first = sum(ph.get(k, 0) for k in ("dns", "connect", "tls", "send", "wait")) if "read" in ph or tm.get("http_status") else None
    out["first_response_s"] = round(first, 2) if first is not None else None
    path = AGENT / "diag" / f"{step}-gemini.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(out, default=str) + "\n")
    u = out.get("usage") or {}
    print(f"{model} {var}: {out['outcome']} · first response {out['first_response_s']} s · total {tm.get('total_s')} s · "
          f"valid {out.get('valid')}{' ' + out.get('decision', '') if out.get('valid') else ' (' + str(out.get('invalid_why') or out.get('error', ''))[:160] + ')'}"
          f" · tokens prompt {u.get('promptTokenCount')} thoughts {u.get('thoughtsTokenCount')} out {u.get('candidatesTokenCount')}"
          f" · phases {ph}" + (f" · quota {out['quota']}" if out.get("quota") else ""))


def cmd_table(step):
    path = AGENT / "diag" / f"{step}-gemini.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    print("| # | time | model | input | request B | outcome | first response | valid proposal | thoughts tok | note |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(rows, 1):
        u = r.get("usage") or {}
        fr = r.get("first_response_s")
        print(f"| {i} | {r['at'][11:]} | {r['model']} | {r['variant']} | {r['request_bytes']} | {r['outcome']} | "
              f"{'—' if fr is None else f'{fr:.1f} s'} | {('yes: ' + r['decision']) if r.get('valid') else ('n/a (control)' if r['variant'] == 'control' else 'no')} | "
              f"{u.get('thoughtsTokenCount', '—')} | {r.get('note') or ''} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("cmd", choices=["parts", "models", "send", "table"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--note", default="")
    ap.add_argument("--thinking", choices=["minimal", "low", "medium", "high"],
                    help="set generationConfig.thinkingConfig.thinkingLevel (default: not set = model default)")
    a = ap.parse_args()
    if a.cmd == "parts":
        cmd_parts(a.step)
    elif a.cmd == "models":
        cmd_models(a.args)
    elif a.cmd == "send":
        cmd_send(a.step, a.args[0], a.args[1], a.note, a.thinking)
    else:
        cmd_table(a.step)


if __name__ == "__main__":
    main()
