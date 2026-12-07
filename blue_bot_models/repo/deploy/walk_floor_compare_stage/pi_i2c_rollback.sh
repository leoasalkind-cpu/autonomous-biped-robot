#!/usr/bin/env bash
# Blue Bot - undo pi_i2c_apply.sh: restore config.txt from the backup it made.
#   bash pi_i2c_rollback.sh            # DRY RUN: shows which backup and the diff
#   bash pi_i2c_rollback.sh --apply    # restores it (the current file is kept as config.txt.i2c_gpio_<time>). NEVER reboots.
set -euo pipefail
CFG=/boot/firmware/config.txt; [ -f "$CFG" ] || CFG=/boot/config.txt
BAK=$(ls -1t "$CFG".bak_before_i2c_gpio_* 2>/dev/null | head -1 || true)
[ -n "$BAK" ] || BAK=$(ls -1t ~/config.txt.bak_before_i2c_gpio_* 2>/dev/null | head -1 || true)
[ -n "$BAK" ] || { echo "no backup found (*.bak_before_i2c_gpio_*): use the manual rollback in I2C_SOFTWARE_SETUP.md"; exit 1; }
echo "=== restore $CFG from $BAK ==="
diff -u "$CFG" "$BAK" || true
if [ "${1:-}" != "--apply" ]; then echo; echo "DRY RUN - nothing written. Re-run with --apply."; exit 0; fi
sudo cp -p "$CFG" "$CFG.i2c_gpio_$(date +%Y%m%d_%H%M%S)"
sudo cp "$BAK" "$CFG"
sync
cmp "$BAK" "$CFG" && echo "RESTORED. i2c lines now:" && grep -ni 'i2c' "$CFG"
echo "NOT rebooted:  sudo reboot"
