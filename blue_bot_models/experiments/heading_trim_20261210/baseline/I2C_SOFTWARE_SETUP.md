# BNO055 on software I²C (`i2c-gpio`): setup, verification, rollback

**Status: prepared, NOT applied.** Nothing below has been run on the Pi. Steps 0 and 1 are read-only or create a new folder. Step 2 changes the boot configuration and needs your approval.

## Why

The rehearsal logs (`pi_floor_logs/imu_fix/`, 2026-11-21) show single-bit errors on the BNO055 data:
- one gravity axis off by exactly **±1.28 m/s²** (bit 7) or **±327.68 m/s²** (bit 15), in bursts up to about 220 ms;
- I²C transactions taking 9–20 ms instead of about 3 ms.

That is the documented failure of the Raspberry Pi's hardware I²C controller with devices that use **clock stretching**, as the BNO055 does. The bit after a stretched clock is sampled wrongly, and the first bit of a byte is the one hit.

The Linux `i2c-gpio` driver bit-bangs the bus in the kernel. It waits for SCL to go high, so clock stretching is handled correctly.

| | Option A: hardware I²C at 10 kHz | **Option B: `i2c-gpio`, same pins (recommended)** |
|---|---|---|
| Fixes the cause | Only makes it less likely (a longer bit period absorbs short stretches) | Yes: stretching is honoured |
| Time per 6-byte register read | about 8–9 ms (≈ 81 bits at 100 µs) | about 1 ms (≈ 100 kHz effective) |
| IMU sample rate (gravity + gyro) | ≤ 50–55 Hz before any Python overhead | 100 Hz (the BNO055's fusion rate is the limit) |
| Margin to the 50 ms gyro limit | about 2 samples | about 5 samples |
| Wiring change | none | **none** (GPIO 2 = SDA, GPIO 3 = SCL, as now) |
| Cost | — | the kernel busy-waits during transfers: about 2–3 ms of one core per 10 ms |

Option A fails the verification criteria (≥ 90 Hz, gaps ≤ 30 ms) even if it cured the corruption, so it is not prepared.

**Why the same pins work:** the two controllers cannot share pins, so the hardware controller (`i2c_arm`) is switched **off** and `i2c-gpio` takes GPIO 2/3. GPIO 2/3 have the Pi's on-board 1.8 kΩ pull-ups, which suits a bit-banged bus. The servo bus is USB serial (`/dev/ttyUSB0`) and is not affected.

**Bus number: `/dev/i2c-1` is not assumed.** The overlay is asked for bus 1 (`bus=1`). The firmware documentation calls that a *preferred* number, so the kernel may assign another. `board.I2C()` (Blinka) always opens bus 1, so the code no longer relies on it:
- `bluebot_deploy/i2c_bus.py` uses `imu_i2c.json` `{"bus": N}` if present. Otherwise it uses the single `i2c-gpio` adapter on GPIO 2/3, whatever its number. Otherwise it falls back to bus 1, the original behaviour.
- A bus other than 1 is opened as a `busio.I2C` on `/dev/i2c-N`, the same interface `adafruit_bno055` already uses.
- `IMUReader`, `imu_bus_check.py` and the rehearsal log record the bus, the driver and the reason it was chosen.
- Tests: `tests/test_i2c_bus.py` checks 7 simulated `/sys` layouts, including software I²C landing on bus 23 and an unrelated `i2c-gpio` bus on GPIO 23/24 that must not be picked.

## 0. Copy the package to a NEW Pi folder (Mac; nothing existing is touched)

```bash
rsync -av --exclude logs --exclude __pycache__ --exclude hardware_config.json --exclude hardware_config.json.bak \
  --exclude imu_calibration.json ~/Downloads/blue_bot_rl_mac/deploy/walk_v2_goal2_imu_bus_stage/ \
  leo@leos-pi.local:~/bluebot_walk_v2_goal2_imu_bus/
# on the Pi: the calibrated files come from the folder you have been running
cd ~/bluebot_walk_v2_goal2_imu_bus && cp -n ~/bluebot_walk_v2_goal2_imu_fix/hardware_config.json . \
  && cp -n ~/bluebot_walk_v2_goal2_imu_fix/imu_calibration.json . 2>/dev/null; mkdir -p logs
```

## 1. Read-only inspection (Pi; changes nothing, no sudo)

```bash
cd ~/bluebot_walk_v2_goal2_imu_bus && bash pi_i2c_inspect.sh
```
It reports:
- `config.txt` and any existing `i2c-gpio` line;
- this firmware's documentation of the overlay;
- how `i2c-dev` is loaded;
- every I²C adapter (number → driver → device-tree node) and the aliases;
- GPIO 0–27 functions, to show conflicts;
- a scan of every bus (expect `28`);
- anything holding `/dev/i2c-*`;
- the Blinka / bno055 versions and which bus `board.I2C()` opens.

The output is saved to `~/i2c_inspect_<time>.txt`. **Send it to me.**

## 2. Change (only after approval; servo power OFF, robot resting safely)

```bash
bash pi_i2c_apply.sh            # DRY RUN: prints the exact diff, writes nothing
bash pi_i2c_apply.sh --apply    # 2 backups, write, verify; never reboots
sudo reboot
```

The exact change (diff against a stock Bookworm `config.txt`):
```diff
-dtparam=i2c_arm=on
+#dtparam=i2c_arm=on  # Blue Bot: hardware I2C off - replaced by i2c-gpio at the end of this file
 ...
+[all]
+# Blue Bot: BNO055 on software I2C - i2c-gpio honours BNO055 clock stretching (the hardware controller corrupts bits).
+# Same wiring: GPIO2 = SDA, GPIO3 = SCL. Preferred bus number 1; the code finds the bus whatever number it gets.
+dtparam=i2c_arm=off
+dtoverlay=i2c-gpio,bus=1,i2c_gpio_sda=2,i2c_gpio_scl=3,i2c_gpio_delay_us=2
```
- The `[all]` header makes sure the lines are not inside a `[cm4]`/`[pi5]` conditional section at the end of the file.
- `i2c_gpio_delay_us=2` gives about 100 kHz, the BNO055's standard rate.

The script **refuses** to edit, and changes nothing, if:
- an `i2c-gpio` line already exists;
- any `i2c_arm` line other than a plain `dtparam=i2c_arm=on` exists;
- `i2c-dev` is not loaded at boot from `/etc/modules`, in which case no `/dev/i2c-N` would appear.

It makes two backups: `config.txt.bak_before_i2c_gpio_<time>` on the boot partition, and `~/config.txt.bak_before_i2c_gpio_<time>`.

## 3. Check after the reboot (read-only)

```bash
bash pi_i2c_inspect.sh
```
Required:
- one adapter with driver `i2c-gpio` whose scan shows `28`;
- no hardware adapter on GPIO 2/3;
- GPIO 2/3 no longer in the `a0` (I2C1) function.

The bus number may be 1 or another; both work.

## 4. Rollback (any time)

```bash
bash pi_i2c_rollback.sh           # DRY RUN: shows the backup and the diff
bash pi_i2c_rollback.sh --apply   # restore (the modified file is kept as config.txt.i2c_gpio_<time>); then: sudo reboot
```
- **Manual rollback:** delete the 5 added lines (`[all]`, two comments, `dtparam=i2c_arm=off`, `dtoverlay=i2c-gpio...`), change `#dtparam=i2c_arm=on ...` back to `dtparam=i2c_arm=on`, and reboot.
- **If the Pi is not reachable** (this change does not touch networking, but just in case): put the SD card in the Mac and open the `bootfs` volume. Copy `config.txt.bak_before_i2c_gpio_<time>` over `config.txt`, or make the manual edit, then eject.

## 5. Read-only verification (torque never enabled)

```bash
cd ~/bluebot_walk_v2_goal2_imu_bus && source ~/autonomous-biped-robot/.venv/bin/activate
python3 imu_bus_check.py --seconds 20 --label still1
python3 imu_bus_check.py --seconds 20 --label still2
python3 imu_bus_check.py --seconds 20 --label rotate       # gently rotate / tilt the robot by hand while it runs
python3 ppo_suspended_test.py --seconds 10                 # full control software, servo reads, torque OFF; x3
python3 analyze_imu_trace.py $(ls -t logs/ppo_rehearsal_*.json | head -1)
```

**Pass, all required:**
- every `imu_bus_check` run prints `BUS CHECK PASS`: zero read errors, zero invalid values, zero bit signatures, ≥ 90 Hz, max gap ≤ 30 ms, gravity/gyro agreement p99 ≤ 2.5°;
- every rehearsal shows `BUS QUALITY: PASS`, achieved 50 Hz with 0 overruns, and `IMU bus /dev/i2c-N: software (i2c-gpio)` at start-up.

A single bit signature anywhere means the fix is **not** successful.
