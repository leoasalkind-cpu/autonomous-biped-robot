#!/bin/bash
# ADD-ONLY install of the V122 run walker (2026-12-17). Run ON THE PI from the unpacked folder:  bash install_v122.sh
# Adds 3 things to ~/bluebot_walk_v13_ism330 and changes nothing that is there:
#   ppo_run_v122.py (a separate launcher for V122 only), bluebot_deploy/table_ref.py (new module), artifacts/walkers/v122_run_52000k/
set -euo pipefail
cd "$(dirname "$0")"
D="$HOME/bluebot_walk_v13_ism330"
W=v122_run_52000k
[ -d "$D" ] || { echo "REFUSED: $D not found"; exit 1; }
sha256sum -c --quiet SHA256SUMS || { echo "REFUSED: package files damaged (SHA256SUMS); nothing installed"; exit 1; }
# the Pi code ppo_run_v122.py was built on (as copied from this Pi on 12-17 11:39); any difference -> refuse (send these files to the Mac)
bad=0
while read -r want f; do
  got=$(sha256sum "$D/$f" 2>/dev/null | cut -d' ' -f1 || true)
  if [ "$got" != "$want" ]; then echo "DIFFERENT on this Pi: $f"; bad=1; fi
done <<'EOF'
eb723fc94e1cb32f637223ffdf95b1a799f8b81a774707d473baa7c4a3ee7db7 ppo_suspended_test.py
234e28eb182185db5f897d4a1f353276d272a385b4658cec33bbe51530aa0706 motor_test.py
20f1558233f55cd83768c923851d3ae87fcffc3d82795251560a623f858f79ce bluebot_deploy/controller.py
886f04eecfe6847b67683db8c479d2d23d20c57468391c16558cbb363b0f9ad2 bluebot_deploy/actor.py
0f060ef2158e3f6821d059a498ad0d8527db06e48498ecbfcdc444677a8c1f3c bluebot_deploy/servo_map.py
d13e828ebbfe5561e3a2a4b74082bf2619c5094bf54553a7f5d8f291ec61f573 bluebot_deploy/motor.py
4fcca7f6dcc4969c4f96372a4dd2c92a94ca57c4b626dfc1eb52aabb70b1955e bluebot_deploy/safety.py
EOF
if [ "$bad" = 1 ]; then
  echo "REFUSED: the Pi code differs from the version this launcher was built on; nothing installed."
  echo "Send the files listed above to the Mac and Claude will rebuild ppo_run_v122.py on them."
  exit 1
fi
for f in ppo_run_v122.py bluebot_deploy/table_ref.py "artifacts/walkers/$W"; do
  if [ -e "$D/$f" ]; then echo "REFUSED: $D/$f already exists (add-only install); nothing installed"; exit 1; fi
done
cp files/ppo_run_v122.py "$D/"
cp files/bluebot_deploy/table_ref.py "$D/bluebot_deploy/"
mkdir -p "$D/artifacts/walkers"
cp -r "files/artifacts/walkers/$W" "$D/artifacts/walkers/"
(cd files && sha256sum ppo_run_v122.py bluebot_deploy/table_ref.py artifacts/walkers/$W/*) | (cd "$D" && sha256sum -c --quiet -)
echo "copies verified (sha256)"
echo "self-test on a SIMULATED bus (nothing moves; its log is marked fake and never opens the floor gate):"
cd "$D"
if python3 ppo_run_v122.py --walker "$W" --seconds 2 --fake > /tmp/v122_selftest.txt 2>&1 && grep -q "PPO LOOP: completed" /tmp/v122_selftest.txt; then
  echo "SELF-TEST PASS"
else
  echo "SELF-TEST FAILED (see /tmp/v122_selftest.txt):"; tail -20 /tmp/v122_selftest.txt; exit 1
fi
echo "installed $W. Next: the rehearsal (nothing moves): python3 ppo_run_v122.py --walker $W --seconds 5"
