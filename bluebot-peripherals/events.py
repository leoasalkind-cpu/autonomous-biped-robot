"""Command-timeline events shared by every Blue-Bot process.

Any process appends one JSON line per event to captures/events/events.jsonl.
The dashboard hub tails that file, so publishing works whether or not the hub
is running and never blocks on a browser. Non-Python publishers can POST the
same JSON to http://127.0.0.1:<port>/api/events instead.

Event fields (schema version 1):
    v           1
    ts          Unix time in seconds (float) when the event was emitted
    event_id    unique id of this event
    action_id   id shared by the "started" and final event of one procedure call
    parent_id   action_id of the enclosing action, or null
    run_id      id of one agent run (Start_Operating ... Goal_Reached), or null
    procedure   name of the procedure that ran, e.g. "Take_Image"
    source      who requested it, e.g. "Claude chat via MCP (pid 1234)"
    status      "started" | "succeeded" | "failed" | "info"
    reason      short reason supplied by the agent, or null
    summary     brief result text, or null
    error       error text when status is "failed", or null
    duration_s  seconds from start to this final event, or null
    artifacts   list of {"kind": "image"|"audio"|"scan"|"file", "path": str, "label": str}
    demo        true only for demonstration events (browser-only, nothing ran)
    replay      true when the event came from a replay run (fixtures / mock walker / mock model); optional

Python use:
    import events
    with events.action("Execute_Action_From_Agent", run_id=run, reason="Check the doorway"):
        Take_Image()        # logged automatically as a child of this action
        Record_Lidar(5)
"""
import contextvars
import json
import os
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from paths import CAPTURES  # noqa: E402
LOG = CAPTURES / "events" / "events.jsonl"
ROTATE_BYTES = 5_000_000
STATUSES = ("started", "succeeded", "failed", "info")
ARTIFACT_KINDS = ("image", "audio", "scan", "file")

REPLAY = os.environ.get("BLUEBOT_REPLAY") not in (None, "", "0")
SOURCE = os.environ.get("BLUEBOT_EVENT_SOURCE") or f"python {Path(sys.argv[0]).name or 'process'} (pid {os.getpid()})"
_current = contextvars.ContextVar("bluebot_action", default=None)


def new_id(prefix="a"):
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _clip(text, limit):
    if text is None:
        return None
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def make_event(procedure, status, *, action_id=None, parent_id=None, run_id=None, source=None,
               reason=None, summary=None, error=None, duration_s=None, artifacts=None, demo=False, ts=None,
               replay=None):
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    if not procedure or not isinstance(procedure, str):
        raise ValueError("procedure must be a non-empty string")
    clean = []
    for item in artifacts or []:
        kind = item.get("kind", "file")
        clean.append({"kind": kind if kind in ARTIFACT_KINDS else "file",
                      "path": str(item["path"]), "label": _clip(item.get("label"), 80)})
    return {
        "v": 1,
        "ts": float(ts) if ts is not None else time.time(),
        "event_id": new_id("e"),
        "action_id": action_id or new_id(),
        "parent_id": parent_id,
        "run_id": run_id,
        "procedure": _clip(procedure, 80),
        "source": _clip(source or SOURCE, 120),
        "status": status,
        "reason": _clip(reason, 300),
        "summary": _clip(summary, 500),
        "error": _clip(error, 1000),
        "duration_s": None if duration_s is None else round(float(duration_s), 3),
        "artifacts": clean,
        "demo": bool(demo),
        **({"replay": True} if (replay if replay is not None else REPLAY) else {}),
    }


def write(event):
    """Append one event atomically. Never raises: logging must not break a sensor call."""
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        try:
            if LOG.stat().st_size > ROTATE_BYTES:
                LOG.replace(LOG.with_name(f"events-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"))
        except FileNotFoundError:
            pass
        line = (json.dumps(event, separators=(",", ":")) + "\n").encode()
        fd = os.open(LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except Exception as exc:  # pragma: no cover - logging is best effort
        print(f"bluebot events: could not write event: {exc}", file=sys.stderr)
    return event


def publish(procedure, status, **fields):
    """Publish one event. Returns it (its action_id links started/final events)."""
    if fields.get("parent_id") is None and _current.get() is not None:
        parent = _current.get()
        fields["parent_id"] = parent.action_id
        fields.setdefault("run_id", parent.run_id)
    return write(make_event(procedure, status, **fields))


class Action:
    def __init__(self, procedure, action_id, parent_id, run_id, source, reason, demo):
        self.procedure, self.action_id, self.parent_id = procedure, action_id, parent_id
        self.run_id, self.source, self.reason, self.demo = run_id, source, reason, demo
        self.summary, self.artifacts = None, []
        self.started = time.monotonic()

    def finish(self, summary=None, artifacts=()):
        """Record the result shown when the action succeeds."""
        self.summary = summary
        self.artifacts.extend(artifacts)


@contextmanager
def action(procedure, *, run_id=None, reason=None, source=None, demo=False):
    """Log `procedure` as started, then succeeded or failed (re-raising the error)."""
    parent = _current.get()
    act = Action(procedure, new_id(), parent.action_id if parent else None,
                 run_id or (parent.run_id if parent else None), source, reason, demo)
    common = dict(action_id=act.action_id, parent_id=act.parent_id, run_id=act.run_id,
                  source=source, reason=reason, demo=demo)
    write(make_event(procedure, "started", **common))
    token = _current.set(act)
    try:
        yield act
    except BaseException as exc:
        write(make_event(procedure, "failed", error=str(exc) or type(exc).__name__,
                         duration_s=time.monotonic() - act.started, **common))
        raise
    else:
        write(make_event(procedure, "succeeded", summary=act.summary, artifacts=act.artifacts,
                         duration_s=time.monotonic() - act.started, **common))
    finally:
        _current.reset(token)


def read_recent(limit=400):
    """Return up to `limit` most recent events from the current log."""
    try:
        with LOG.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 400 * limit))
            lines = handle.read().splitlines()[-limit:]
    except FileNotFoundError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out
