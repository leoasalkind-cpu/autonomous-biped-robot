#!/usr/bin/env bash
# Blue Bot - I2C / BNO055 inspection. READ-ONLY: changes nothing, needs no sudo, never touches the servo port.
# Run it before the change and again after the reboot; paste the whole output (also saved to ~/i2c_inspect_<time>.txt).
#   bash pi_i2c_inspect.sh
# Stop any walking / IMU program first (the bus scan must not interleave with a running reader).
set -u
OUT=~/i2c_inspect_$(date +%Y%m%d_%H%M%S).txt
VENV_PY=~/autonomous-biped-robot/.venv/bin/python3
{
echo "== 1 system"
tr -d '\0' < /proc/device-tree/model; echo; uname -r; grep PRETTY_NAME /etc/os-release
CFG=/boot/firmware/config.txt; [ -f "$CFG" ] || CFG=/boot/config.txt
echo "config file: $CFG"

echo; echo "== 2 config.txt: active lines (section headers included) and every i2c mention"
grep -nvE '^[[:space:]]*(#|$)' "$CFG"
echo "-- i2c mentions (incl. comments):"; grep -ni 'i2c' "$CFG" || echo "(none)"
echo "-- existing backups:"; ls -l "$CFG".bak* 2>/dev/null || echo "(none)"

echo; echo "== 3 is software I2C already configured?"
grep -nE '^[^#]*i2c-gpio' "$CFG" && echo "-> i2c-gpio IS in config.txt" || echo "-> no i2c-gpio line in config.txt"
ls /boot/firmware/overlays/i2c-gpio.dtbo /boot/overlays/i2c-gpio.dtbo 2>/dev/null
echo "-- this firmware's documentation of the overlay (meaning of 'bus'):"
dtoverlay -h i2c-gpio 2>&1 | head -40
echo "-- overlays loaded at runtime:"; dtoverlay -l 2>&1

echo; echo "== 4 i2c-dev (needed for any /dev/i2c-N)"
grep -rnsw 'i2c-dev\|i2c_dev' /etc/modules /etc/modules-load.d/ || echo "(i2c-dev not listed in /etc/modules or modules-load.d)"
grep -sw 'i2c-dev' "/lib/modules/$(uname -r)/modules.builtin" && echo "(built into the kernel)"
lsmod | grep -iE 'i2c' || echo "(no i2c modules loaded)"

echo; echo "== 5 I2C adapters (bus number -> driver, device-tree node)"
ls -l /dev/i2c-* 2>&1
for a in /sys/bus/i2c/devices/i2c-*; do
  [ -e "$a/name" ] || continue
  n=${a##*-}; ctl=$(dirname "$(readlink -f "$a")")          # the adapter's parent = controller; it owns the driver link
  drv=$(basename "$(readlink -f "$ctl/driver" 2>/dev/null)" 2>/dev/null)
  echo "i2c-$n: name='$(cat "$a/name")' controller=$(basename "$ctl") driver=$drv node=$(readlink -f "$a/of_node" 2>/dev/null | sed 's#/sys/firmware/devicetree/base##')"
done
echo "-- device-tree aliases:"
for f in /proc/device-tree/aliases/i2c*; do [ -e "$f" ] && echo "  $(basename "$f") -> $(tr -d '\0' < "$f")"; done
for node in /proc/device-tree/soc/i2c@7e804000 /proc/device-tree/soc/i2c@7e205000; do
  [ -e "$node/status" ] && echo "  $(basename "$node") status: $(tr -d '\0' < "$node/status")"
done

echo; echo "== 6 GPIO 0-27 functions (GPIO 2/3 = I2C pins; anything else claiming them is a conflict)"
if command -v pinctrl >/dev/null; then pinctrl get 0-27; else raspi-gpio get 0-27; fi

echo; echo "== 7 scan of every I2C bus (read-mode probe; expect 28 = BNO055)"
command -v i2cdetect >/dev/null || echo "(i2c-tools not installed)"
for d in /dev/i2c-*; do [ -e "$d" ] || continue; n=${d##*-}
  echo "-- bus $n:"; timeout 10 i2cdetect -y -r "$n" 2>&1 | tail -n +2 | grep -E '[0-9a-f]{2} ' | grep -oE ' [0-9a-f]{2}( |$)' | tr -d ' ' | tr '\n' ' '; echo
done

echo; echo "== 8 anything holding the bus / running"
fuser -v /dev/i2c-* 2>&1 || echo "(nothing holds /dev/i2c-*)"
pgrep -af 'python|bluebot' || echo "(no python processes)"
systemctl list-units --type=service --state=running --no-pager 2>/dev/null | grep -iE 'robot|bluebot|imu|i2c' || echo "(no robot services)"
id

echo; echo "== 9 Python driver (the controller's venv)"
"$VENV_PY" - <<'PY' 2>&1
import importlib
for m in ('adafruit_blinka', 'adafruit_bno055', 'adafruit_platformdetect', 'Adafruit_PureIO', 'adafruit_extended_bus'):
    try:
        mod = importlib.import_module(m); print(f'{m:26s} {getattr(mod, "__version__", "installed")}')
    except Exception as e:
        print(f'{m:26s} NOT AVAILABLE ({type(e).__name__})')
try:
    import board
    from microcontroller.pin import i2cPorts
    print('board.I2C() pins: SCL', board.SCL, 'SDA', board.SDA)
    print('Blinka i2cPorts (bus, scl, sda):', [(p[0], str(p[1]), str(p[2])) for p in i2cPorts])
    print('-> board.I2C() opens bus', next(p[0] for p in i2cPorts if p[1] == board.SCL and p[2] == board.SDA))
except Exception as e:
    print('board / i2cPorts check failed:', type(e).__name__, e)
try:
    from importlib.metadata import version
    print('Adafruit-Blinka dist version', version('Adafruit-Blinka'))
except Exception:
    pass
PY

echo; echo "== 10 Blue Bot folders on this Pi"
ls -d ~/bluebot_* 2>/dev/null
} 2>&1 | tee "$OUT"
echo; echo "saved: $OUT"
