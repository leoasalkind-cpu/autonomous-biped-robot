"""One owner per physical device, across the hub, MCP servers and agents.

Each device has an flock file in $XDG_RUNTIME_DIR/bluebot/. The lock is released
automatically when its owner exits or crashes. Because older code (or other
scripts) may open a device without taking the lock, acquisition also checks
/proc for any other process of this user that already has the device open.
"""
import fcntl
import os
from contextlib import contextmanager
from pathlib import Path



def _runtime_dir():
    """XDG_RUNTIME_DIR, else /run/user/<uid>, else /tmp (the walker's agent bridge uses the same rule)."""
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        return Path(xdg)
    run = Path(f"/run/user/{os.getuid()}")
    return run if run.is_dir() else Path("/tmp")


LOCK_DIR = _runtime_dir() / "bluebot"


class DeviceBusy(RuntimeError):
    pass


def describe(pid):
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode().strip()
    except OSError:
        cmd = "?"
    return f"pid {pid} ({cmd[:80]})"


def open_by_others(device):
    """PIDs of other processes (readable by this user) that hold `device` open."""
    try:
        target = os.path.realpath(device)
    except OSError:
        return []
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(f"/proc/{pid}/fd/{fd}") == target:
                    found.append(int(pid))
                    break
            except OSError:
                pass
    return found


class Ownership:
    def __init__(self, name, handle):
        self.name = name
        self._handle = handle

    def release(self):
        if self._handle:
            self._handle.close()
            self._handle = None


def acquire(name, device, purpose):
    """Take exclusive ownership of `name`, or raise DeviceBusy naming the holder."""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    handle = open(LOCK_DIR / f"{name}.lock", "a+")
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            holder = handle.read().strip() or "another process"
            raise DeviceBusy(f"The {name} is in use by {holder}.") from None
        if device:
            others = open_by_others(device)
            if others:
                raise DeviceBusy(f"{device} is already open in {describe(others[0])}. "
                                 f"Close that reader before using the {name}.")
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid {os.getpid()}, {purpose}")
        handle.flush()
        return Ownership(name, handle)
    except BaseException:
        handle.close()
        raise


@contextmanager
def owned(name, device, purpose):
    ownership = acquire(name, device, purpose)
    try:
        yield ownership
    finally:
        ownership.release()


def claim_request(name):
    """A live hand-over request for `name` (the walker writes '<name>.request' before waiting for the lock):
    the requesting process's description, or None if there is none or its process has exited."""
    path = LOCK_DIR / f"{name}.request"
    try:
        import json
        req = json.loads(path.read_text())
        pid = int(req["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if pid == os.getpid() or not Path(f"/proc/{pid}").exists():
        return None
    return req.get("who") or f"pid {pid}"


def holder(name):
    """Text the current owner wrote into the lock file (may be stale if nobody holds it)."""
    try:
        return (LOCK_DIR / f"{name}.lock").read_text().strip() or None
    except OSError:
        return None
