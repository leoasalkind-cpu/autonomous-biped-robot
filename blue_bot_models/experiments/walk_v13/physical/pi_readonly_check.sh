#!/bin/bash
# BlueBot V13 physical comparison - READ-ONLY Pi inspection. Opens no serial, SPI or I2C device; sends nothing to any servo;
# starts, stops and edits nothing. Reads files, symlinks and the process table only, and writes one report file.
#   bash pi_readonly_check.sh            -> ~/v13_readonly_<time>.txt  (copy it back to the Mac)
OUT=~/v13_readonly_$(date +%Y%m%d_%H%M%S).txt
exec > >(tee "$OUT") 2>&1
h() { printf '\n===== %s =====\n' "$*"; }

h "host / time"
hostname; date; uptime; uname -a

h "1 serial devices (by-path: servo expected on usb-0:1.3, LiDAR on usb-0:1.4)"
ls -l /dev/serial/by-path/ /dev/serial/by-id/ 2>&1
ls -l /dev/ttyUSB* /dev/ttyACM* 2>&1
for d in /dev/serial/by-path/*; do printf '%s -> %s\n' "$d" "$(readlink -f "$d")"; done 2>/dev/null

h "2 SPI / I2C devices present (not opened)"
ls -l /dev/spidev* /dev/i2c-* 2>&1
grep -E '^(dtparam|dtoverlay)' /boot/firmware/config.txt /boot/config.txt 2>/dev/null

h "3 who has the devices open right now"
for dev in /dev/ttyUSB* /dev/ttyACM* /dev/spidev0.0 /dev/spidev0.1 /dev/i2c-1; do
  [ -e "$dev" ] || continue
  real=$(readlink -f "$dev")
  for p in /proc/[0-9]*; do
    for fd in "$p"/fd/*; do
      [ "$(readlink "$fd" 2>/dev/null)" = "$real" ] && echo "$dev  pid ${p#/proc/}  $(tr '\0' ' ' < "$p/cmdline" | cut -c1-120)"
    done
  done 2>/dev/null
done
echo "(device-lock files:)"; for f in "${XDG_RUNTIME_DIR:-/tmp}"/bluebot/*.lock /tmp/bluebot/*.lock; do [ -e "$f" ] && echo "$f: $(cat "$f")"; done 2>/dev/null

h "4 dashboard hub"
cd ~/bluebot-peripherals 2>/dev/null && { ./hub.sh status 2>&1; cat sensors.local.json; sha256sum servo_calibration.json servo_dashboard_corrections.json hub.py servos.py heading.py devices.py; tail -5 captures/hub.log; } || echo "~/bluebot-peripherals not found"
ps -eo pid,etime,cmd | grep -E 'hub.py|uvicorn|server.py|walk_from_home|ppo_|dry_run|motor_test|caffeinate' | grep -v grep

h "5 walking controller: locate"
WFH=$(find ~ -maxdepth 4 -name walk_from_home.py -not -path '*/.venv/*' 2>/dev/null)
echo "$WFH"
for f in $WFH; do d=$(dirname "$f"); echo "--- $d"; ls -la "$d"; sha256sum "$f"; done

h "6 walking controller: device, IMU, calibration and safety references"
for f in $WFH; do d=$(dirname "$f")
  grep -rn --include=*.py --include=*.json -E 'ttyUSB|serial/by-|/dev/|spidev|SpiDev|i2c|BNO055|bno055|ISM330|ism330|0x28|0x6b|sensor_to_robot|yaw_sign|forward_axis|frame_verified' "$d" 2>/dev/null | grep -v '/logs/' | head -80
  echo "--- dashboard-correction / hub references (must be none in motor paths)"
  grep -rn --include=*.py -E 'servo_dashboard_corrections|offset_rad|bluebot-peripherals|hub_client|devices\.acquire|flock' "$d" 2>/dev/null | head -20
  echo "--- servo map / calibration"
  grep -rn --include=*.py --include=*.json -E 'servo_id|neutral_counts|direction_sign|calibration_sha256|joint_order' "$d" 2>/dev/null | grep -v '/logs/' | head -40
  echo "--- watchdogs / stop conditions / limits"
  grep -rn --include=*.py --include=*.json -E 'watchdog|heartbeat|max_tilt|max_heading|max_gyro|stall|max_seconds|floor_speeds|FLOOR_SPEEDS|command_range|temp_fault|vin_min|imu_max_age|servo_max_age|torque' "$d" 2>/dev/null | grep -v '/logs/' | head -60
  echo "--- limit files"
  for j in "$d"/floor_limits.json "$d"/recovery_limits.json "$d"/hardware_config.json "$d"/artifacts/deploy_config.json; do [ -f "$j" ] && { echo "## $j"; sha256sum "$j"; head -c 2500 "$j"; echo; }; done
  echo "--- walker registry (names the launcher resolves)"
  grep -rn --include=*.py --include=*.json -E 'WALKERS|walkers *=|register|v9_b_6500k|v10_a_2500k|v12_|v13_' "$d" 2>/dev/null | grep -v '/logs/' | head -30
  echo "--- launcher options"
  grep -n -E 'add_argument' "$f" | head -40
done
command -v robot_joint_reset; type robot_joint_reset 2>/dev/null; ls -la ~/run ./run 2>/dev/null

h "7 latest floor-trial records (names only)"
for f in $WFH; do d=$(dirname "$f"); ls -t "$d"/trial_records "$d"/logs 2>/dev/null | head -12; done

h "8 python packages used by the controller"
python3 -c "import numpy, serial; print('numpy', numpy.__version__, 'pyserial', serial.__version__)" 2>&1
python3 -c "import spidev; print('spidev ok')" 2>&1
python3 -c "import adafruit_bno055; print('adafruit_bno055 present')" 2>&1

echo; echo "REPORT: $OUT"
