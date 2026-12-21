#!/usr/bin/env bash
# Blue Bot - move the BNO055 to software I2C (i2c-gpio) on the SAME pins (GPIO2 = SDA, GPIO3 = SCL).
#   bash pi_i2c_apply.sh            # DRY RUN (default): prints the exact diff of config.txt, writes nothing
#   bash pi_i2c_apply.sh --apply    # backup (2 copies) -> write config.txt -> verify. NEVER reboots.
# Rollback: bash pi_i2c_rollback.sh (see I2C_SOFTWARE_SETUP.md, also the SD-card-on-the-Mac method).
set -euo pipefail
CFG=/boot/firmware/config.txt; [ -f "$CFG" ] || CFG=/boot/config.txt
OVERLAY_LINE='dtoverlay=i2c-gpio,bus=1,i2c_gpio_sda=2,i2c_gpio_scl=3,i2c_gpio_delay_us=2'

if grep -qE '^[^#]*i2c-gpio' "$CFG"; then
  echo "REFUSED: $CFG already has an i2c-gpio line:"; grep -nE 'i2c-gpio' "$CFG"; exit 1
fi
other=$(grep -nE '^[^#]*i2c_arm' "$CFG" | grep -vE ':dtparam=i2c_arm=on[[:space:]]*$' || true)
if [ -n "$other" ]; then
  echo "REFUSED: unexpected i2c_arm line(s) - not edited automatically, send me this:"; echo "$other"; exit 1
fi
if ! grep -rqsw 'i2c-dev' /etc/modules /etc/modules-load.d/ && ! grep -qsw 'i2c-dev' "/lib/modules/$(uname -r)/modules.builtin"; then
  echo "REFUSED: i2c-dev is not loaded at boot by /etc/modules (it was probably loaded via raspi-config's I2C option);"
  echo "without it no /dev/i2c-N exists. Send me the inspection output - the fix (one line in /etc/modules) needs approval."
  exit 1
fi

NEW=$(mktemp)
trap 'rm -f "$NEW"' EXIT
sed -E 's/^dtparam=i2c_arm=on[[:space:]]*$/#dtparam=i2c_arm=on  # Blue Bot: hardware I2C off - replaced by i2c-gpio at the end of this file/' "$CFG" > "$NEW"
cat >> "$NEW" <<EOF

[all]
# Blue Bot: BNO055 on software I2C - i2c-gpio honours BNO055 clock stretching (the hardware controller corrupts bits).
# Same wiring: GPIO2 = SDA, GPIO3 = SCL. Preferred bus number 1; the code finds the bus whatever number it gets.
dtparam=i2c_arm=off
$OVERLAY_LINE
EOF
echo "=== proposed change to $CFG ==="
diff -u "$CFG" "$NEW" || true

if [ "${1:-}" != "--apply" ]; then
  echo; echo "DRY RUN - nothing written. Re-run with --apply after approval."; exit 0
fi

TS=$(date +%Y%m%d_%H%M%S)
BAK="$CFG.bak_before_i2c_gpio_$TS"
sudo cp -p "$CFG" "$BAK"
cp "$CFG" ~/config.txt.bak_before_i2c_gpio_$TS                # second copy on the root filesystem
sudo cmp "$CFG" "$BAK" && cmp "$CFG" ~/config.txt.bak_before_i2c_gpio_$TS
sudo cp "$NEW" "$CFG"
sync
cmp "$NEW" "$CFG"
echo; echo "WRITTEN. Backups: $BAK  and  ~/config.txt.bak_before_i2c_gpio_$TS"
echo "i2c lines now:"; grep -ni 'i2c' "$CFG"
echo; echo "NOT rebooted. Servo power OFF, robot resting safely, then:  sudo reboot"
