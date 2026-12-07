#!/usr/bin/env python3
"""i2c_bus.resolve_bus on simulated /sys/bus/i2c/devices trees (Mac; no hardware)."""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bluebot_deploy.i2c_bus import resolve_bus  # noqa: E402


def cells(*v):
    return b''.join(int(x).to_bytes(4, 'big') for x in v)


def make(root, bus, driver, name, sda=None, scl=None, legacy=False, ctl=None):
    """REAL Pi layout (seen 2026-11-21): /sys/bus/i2c/devices/i2c-N -> /sys/devices/platform/<controller>/i2c-N.
    The adapter directory has 'name' and 'of_node' but NO 'device' link; the controller directory (its parent)
    carries 'driver' and 'of_node'."""
    ctl_dir = root / 'devices' / 'platform' / (ctl or f'ctl{bus}')
    of = root / 'dt' / f'node{bus}'
    of.mkdir(parents=True)
    drv = root / 'drivers' / driver
    drv.mkdir(parents=True, exist_ok=True)
    ad = ctl_dir / f'i2c-{bus}'
    ad.mkdir(parents=True)
    os.symlink(drv, ctl_dir / 'driver')
    os.symlink(of, ctl_dir / 'of_node')
    os.symlink(of, ad / 'of_node')
    (ad / 'name').write_text(name + '\n')
    if sda is not None:
        if legacy:
            (of / 'gpios').write_bytes(cells(7, sda, 6, 7, scl, 6))
        else:
            (of / 'sda-gpios').write_bytes(cells(7, sda, 6))
            (of / 'scl-gpios').write_bytes(cells(7, scl, 6))
        (of / 'i2c-gpio,delay-us').write_bytes(cells(2))
    (root / 'sys').mkdir(exist_ok=True)
    os.symlink(ad, root / 'sys' / f'i2c-{bus}')


CASES = []


def case(fn):
    CASES.append(fn)
    return fn


@case
def hardware_today(r, pkg):
    make(r, 1, 'i2c-bcm2835', 'bcm2835 (i2c@7e804000)')
    make(r, 20, 'i2c-brcmstb', 'fef04500.i2c')
    b, i = resolve_bus(pkg, r / 'sys')
    return b == 1 and i['kind'] == 'hardware', (b, i['kind'], i['reason'])


@case
def gpio_takes_bus1(r, pkg):
    make(r, 1, 'i2c-gpio', 'i2c@1', 2, 3)
    make(r, 20, 'i2c-brcmstb', 'fef04500.i2c')
    b, i = resolve_bus(pkg, r / 'sys')
    return b == 1 and i['kind'].startswith('software') and i['delay_us'] == 2, (b, i['kind'], i['reason'])


@case
def pi_observed_name(r, pkg):                # name '100000002.i2c' as printed on the Pi: driver decides, not the name
    make(r, 1, 'i2c-gpio', '100000002.i2c', 2, 3, ctl='100000002.i2c')
    b, i = resolve_bus(pkg, r / 'sys')
    return b == 1 and i['driver'] == 'i2c-gpio' and i['kind'].startswith('software') and i['gpio_pins'] == (2, 3), \
        (b, i['driver'], i['kind'], i['gpio_pins'])


@case
def gpio_gets_other_number(r, pkg):          # bus 1 NOT available: the number the kernel chose is found
    make(r, 20, 'i2c-brcmstb', 'fef04500.i2c')
    make(r, 23, 'i2c-gpio', 'i2c@1', 2, 3)
    b, i = resolve_bus(pkg, r / 'sys')
    return b == 23 and 'GPIO 2/3' in i['reason'], (b, i['reason'])


@case
def legacy_gpios_binding(r, pkg):
    make(r, 3, 'i2c-gpio', 'i2c@0', 2, 3, legacy=True)
    b, i = resolve_bus(pkg, r / 'sys')
    return b == 3 and i['gpio_pins'] == (2, 3), (b, i['gpio_pins'])


@case
def other_gpio_bus_ignored(r, pkg):          # an unrelated software bus on GPIO 23/24 is never picked
    make(r, 1, 'i2c-bcm2835', 'bcm2835 (i2c@7e804000)')
    make(r, 3, 'i2c-gpio', 'i2c@0', 23, 24)
    b, i = resolve_bus(pkg, r / 'sys')
    return b == 1, (b, i['reason'])


@case
def explicit_file_wins(r, pkg):
    make(r, 1, 'i2c-bcm2835', 'bcm2835 (i2c@7e804000)')
    make(r, 23, 'i2c-gpio', 'i2c@1', 2, 3)
    (pkg / 'imu_i2c.json').write_text(json.dumps({'bus': 1}))
    b, i = resolve_bus(pkg, r / 'sys')
    return b == 1 and 'explicit' in i['reason'] and i['kind'] == 'hardware', (b, i['reason'])


@case
def missing_bus_reported(r, pkg):            # nothing at all: bus 1 with exists False (the IMU open then fails loudly)
    (r / 'sys').mkdir(exist_ok=True)
    b, i = resolve_bus(pkg, r / 'sys')
    return b == 1 and not i['exists'], (b, i['exists'])


def main():
    ok = True
    for fn in CASES:
        with tempfile.TemporaryDirectory() as d:
            r, pkg = Path(d) / 'root', Path(d) / 'pkg'
            r.mkdir(); pkg.mkdir()
            good, detail = fn(r, pkg)
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {fn.__name__:24s} {detail}")
    print('ALL PASS' if ok else 'FAILURES')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
