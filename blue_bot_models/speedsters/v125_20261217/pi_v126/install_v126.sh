#!/bin/bash
# ADD-ONLY install of the V125 / V126 friction walkers (2026-12-18). Run ON THE PI from the unpacked folder:  bash install_v126.sh
# Adds to ~/bluebot_walk_v13_ism330 and changes nothing that is there:
#   artifacts/walkers/<each walker in WALKERS>/ (new folders only)
#   ppo_run_v124.py, bluebot_deploy/family_ref.py, bluebot_deploy/speed_gov.py: the V124 launcher and modules, byte for byte the V124
#   package's. If the V124 package is already installed they must be identical (then they are left as they are); if absent they are added.
set -euo pipefail
cd "$(dirname "$0")"
D="$HOME/bluebot_walk_v13_ism330"
[ -d "$D" ] || { echo "REFUSED: $D not found"; exit 1; }
sha256sum -c --quiet SHA256SUMS || { echo "REFUSED: package files damaged (SHA256SUMS); nothing installed"; exit 1; }
WALKERS=$(cat WALKERS)
# the Pi code ppo_run_v124.py was built on (as copied from this Pi on 12-17 11:39); any difference -> refuse (send these files to the Mac)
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
  echo "REFUSED: the Pi code differs from the version the launcher was built on; nothing installed."
  echo "Send the files listed above to the Mac and Claude will rebuild the launcher on them."
  exit 1
fi
# V124 launcher + modules: identical if present (left alone), else added
ADD_CODE=""
for f in ppo_run_v124.py bluebot_deploy/family_ref.py bluebot_deploy/speed_gov.py; do
  want=$(sha256sum "files/$f" | cut -d' ' -f1)
  if [ -e "$D/$f" ]; then
    got=$(sha256sum "$D/$f" | cut -d' ' -f1)
    if [ "$got" != "$want" ]; then echo "REFUSED: $D/$f exists but differs from the V124 package's version; nothing installed"; exit 1; fi
    echo "already installed (identical): $f"
  else
    ADD_CODE="$ADD_CODE $f"
  fi
done
for W in $WALKERS; do
  if [ -e "$D/artifacts/walkers/$W" ]; then echo "REFUSED: $D/artifacts/walkers/$W already exists (add-only install); nothing installed"; exit 1; fi
done
for f in $ADD_CODE; do
  cp "files/$f" "$D/$f"
  echo "added: $f"
done
mkdir -p "$D/artifacts/walkers"
for W in $WALKERS; do
  cp -r "files/artifacts/walkers/$W" "$D/artifacts/walkers/"
done
(cd files && sha256sum ppo_run_v124.py bluebot_deploy/family_ref.py bluebot_deploy/speed_gov.py $(for W in $WALKERS; do echo artifacts/walkers/$W/*; done)) \
  | (cd "$D" && sha256sum -c --quiet -)
echo "copies verified (sha256)"
echo "self-test on a SIMULATED bus for every walker (nothing moves; the logs are marked fake and never open the floor gate):"
cd "$D"
for W in $WALKERS; do
  if python3 ppo_run_v124.py --walker "$W" --seconds 2 --fake > "/tmp/v126_selftest_$W.txt" 2>&1 && grep -q "PPO LOOP: completed" "/tmp/v126_selftest_$W.txt"; then
    echo "SELF-TEST PASS $W"
  else
    echo "SELF-TEST FAILED $W (see /tmp/v126_selftest_$W.txt):"; tail -20 "/tmp/v126_selftest_$W.txt"; exit 1
  fi
done
echo "installed: $WALKERS"
echo "Next: the rehearsal for the walker you want to run (nothing moves): python3 ppo_run_v124.py --walker <name> --seconds 5"
