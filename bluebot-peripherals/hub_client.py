"""Ask the long-running Blue-Bot hub to perform a device action.

If nothing is listening on the hub port, the caller is told to use the device
directly (under the same device lock). If the hub accepted the request but did
not answer in time, the error is reported and the action is NOT repeated,
because the hardware may already have acted.
"""
import json
import socket
import urllib.error
import urllib.request

DEFAULT_PORT = 8770


class HubUnavailable(Exception):
    """No hub is listening. Safe to fall back to direct device access."""


def port():
    from sensors import setting
    return int(setting("dashboard_port", DEFAULT_PORT))


def call(op, params, timeout):
    url = f"http://127.0.0.1:{port()}/api/device/{op}"
    body = json.dumps(params).encode()
    request = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as exc:
        try:
            message = json.loads(exc.read()).get("error")
        except Exception:
            message = None
        raise RuntimeError(message or f"Sensor service error {exc.code} for {op}.") from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ConnectionRefusedError):
            raise HubUnavailable() from None
        if isinstance(exc.reason, (socket.timeout, TimeoutError)):
            raise _timed_out(op, timeout) from None
        raise RuntimeError(f"Sensor service request {op} failed: {exc.reason}") from None
    except (socket.timeout, TimeoutError):
        raise _timed_out(op, timeout) from None


def _timed_out(op, timeout):
    return RuntimeError(f"Sensor service did not answer {op} within {timeout:g} s. "
                        "The hardware action may still have run, so it was not repeated.")
