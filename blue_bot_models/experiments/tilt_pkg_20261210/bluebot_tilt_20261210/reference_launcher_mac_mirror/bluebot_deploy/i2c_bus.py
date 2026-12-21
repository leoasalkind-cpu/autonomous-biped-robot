"""Which Linux I2C bus the BNO055 is on - without assuming /dev/i2c-1.

Selection (first match wins, the choice and its reason are logged):
  1. imu_i2c.json in the package folder, {"bus": N}: explicit bus number
  2. exactly one software adapter (driver i2c-gpio) on GPIO 2 (SDA) / GPIO 3 (SCL); if the pins cannot be read from the
     device tree, exactly one i2c-gpio adapter
  3. bus 1 - the original behaviour (board.I2C(), the hardware controller on GPIO 2/3)

open_i2c(bus): bus 1 -> board.I2C() exactly as before; any other number -> a busio.I2C on /dev/i2c-<N>
(adafruit_extended_bus.ExtendedI2C if installed, else the same few lines inline). Both give adafruit_bno055 the
identical busio interface.
"""
import json
import os
from pathlib import Path

SYS_I2C = Path('/sys/bus/i2c/devices')
SDA_GPIO, SCL_GPIO = 2, 3


def _gpio_pins(of_node):
    """(sda, scl) GPIO numbers from the i2c-gpio device-tree node, or None. Cells: <phandle pin flags>."""
    def cells(name):
        try:
            b = (of_node / name).read_bytes()
        except OSError:
            return None
        return [int.from_bytes(b[i:i + 4], 'big') for i in range(0, len(b) - 3, 4)]
    sda, scl = cells('sda-gpios'), cells('scl-gpios')
    if sda and scl and len(sda) >= 2 and len(scl) >= 2:
        return sda[1], scl[1]
    g = cells('gpios')                                   # legacy binding: <ph sda fl ph scl fl>
    if g and len(g) >= 6:
        return g[1], g[4]
    return None


def adapter_info(bus, sys_root=SYS_I2C):
    base = Path(sys_root) / f'i2c-{bus}'
    out = {'bus': bus, 'dev': f'/dev/i2c-{bus}', 'exists': base.exists(), 'dev_exists': os.path.exists(f'/dev/i2c-{bus}')}
    try:
        out['adapter_name'] = (base / 'name').read_text().strip()
    except OSError:
        out['adapter_name'] = None
    # /sys/bus/i2c/devices/i2c-N -> /sys/devices/platform/<controller>/i2c-N : the adapter has no 'device' link; its
    # PARENT directory is the controller (platform device) that carries the 'driver' link (found on the Pi, 2026-11-21)
    parent = Path(os.path.realpath(base)).parent
    out['controller'] = parent.name if base.exists() else None
    out['driver'] = None
    for link in (parent / 'driver', base / 'device' / 'driver'):
        if os.path.islink(link):
            out['driver'] = Path(os.path.realpath(link)).name
            break
    of = next((d for d in (base / 'of_node', parent / 'of_node', base / 'device' / 'of_node') if d.exists()), base / 'of_node')
    out['of_node'] = os.path.realpath(of).replace('/sys/firmware/devicetree/base', '') if of.exists() else None
    out['gpio_pins'] = _gpio_pins(of)
    try:
        out['delay_us'] = int.from_bytes((of / 'i2c-gpio,delay-us').read_bytes()[:4], 'big')
    except OSError:
        out['delay_us'] = None
    try:
        out['clock_frequency_hz'] = int.from_bytes((of / 'clock-frequency').read_bytes()[:4], 'big')
    except OSError:
        out['clock_frequency_hz'] = None
    d = f"{out['driver'] or ''} {out['adapter_name'] or ''}"
    out['kind'] = 'software (i2c-gpio)' if 'gpio' in d else ('hardware' if ('bcm2835' in d or 'brcmstb' in d) else 'unknown')
    return out


def list_adapters(sys_root=SYS_I2C):
    root = Path(sys_root)
    if not root.exists():
        return []
    nums = sorted(int(p.name[4:]) for p in root.iterdir() if p.name.startswith('i2c-') and p.name[4:].isdigit())
    return [adapter_info(n, root) for n in nums]


def resolve_bus(pkg_dir=None, sys_root=SYS_I2C):
    """-> (bus number, info dict incl. 'reason')."""
    if pkg_dir is not None:
        f = Path(pkg_dir) / 'imu_i2c.json'
        if f.exists():
            bus = int(json.loads(f.read_text())['bus'])
            info = adapter_info(bus, sys_root)
            info['reason'] = f'explicit ({f.name})'
            return bus, info
    soft = [a for a in list_adapters(sys_root) if a['kind'].startswith('software')]
    on_pins = [a for a in soft if a['gpio_pins'] == (SDA_GPIO, SCL_GPIO)]
    unknown = [a for a in soft if a['gpio_pins'] is None]
    if len(on_pins) == 1:
        info = dict(on_pins[0], reason='auto: the i2c-gpio adapter on GPIO 2/3')
        return info['bus'], info
    if not on_pins and len(unknown) == 1 and len(soft) == 1:
        info = dict(unknown[0], reason='auto: the only i2c-gpio adapter (pins not readable)')
        return info['bus'], info
    info = adapter_info(1, sys_root)
    info['reason'] = ('default bus 1' if not soft else
                      f'default bus 1 (software adapters {[(a["bus"], a["gpio_pins"]) for a in soft]} not uniquely on '
                      'GPIO 2/3: set imu_i2c.json)')
    return 1, info


def open_i2c(bus, frequency=100000):
    if bus == 1:
        import board                                    # original path, unchanged
        return board.I2C()
    try:
        from adafruit_extended_bus import ExtendedI2C
        return ExtendedI2C(bus, frequency=frequency)
    except ImportError:
        pass
    import threading
    import busio
    from adafruit_blinka.microcontroller.generic_linux.i2c import I2C as _LinuxI2C

    class _BusI2C(busio.I2C):                           # what adafruit_extended_bus.ExtendedI2C does
        def __init__(self, bus_id, frequency):          # noqa: D401 - busio.I2C.__init__ is replaced on purpose
            self._i2c = _LinuxI2C(bus_id, mode=_LinuxI2C.MASTER, baudrate=frequency)
            self._lock = threading.RLock()
    return _BusI2C(bus, frequency)
