#!/usr/bin/env python3
"""Read-only servo check: position, voltage and temperature for the given IDs.

    .venv/bin/python servo_read.py 2          # right knee only
    .venv/bin/python servo_read.py 1 2 3 4 5 6 7 8

Uses servo_port from sensors.local.json, takes the servo-bus lock and refuses to
run if any other process has the bus open (for example the hub's telemetry).
Never sends move, torque or configuration commands.
"""
import sys
import time

import devices
import servobus
from sensors import setting


def main(ids):
    port = setting("servo_port")
    if not port:
        sys.exit("Set servo_port in sensors.local.json to the confirmed servo controller first.")
    with devices.owned("servo bus", port, "servo_read.py (read-only)"), servobus.open_bus(port) as link:
        print(f"{'ID':>2}  {'raw':>5}  {'angle':>7}  {'temp':>5}  {'volt':>6}  sample age")
        for sid in ids:
            t0 = time.monotonic()
            try:
                raw = servobus.position_units(link, sid)
                volts = servobus.voltage_v(link, sid)
                temp = servobus.temperature_c(link, sid)
                age = time.monotonic() - t0
                print(f"{sid:>2}  {raw:>5}  {raw * servobus.DEG_PER_UNIT:>6.2f}°  {temp:>3} °C  {volts:>5.2f} V  {age * 1000:.0f} ms")
            except servobus.NoResponse as exc:
                print(f"{sid:>2}  no response: {exc}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2])
