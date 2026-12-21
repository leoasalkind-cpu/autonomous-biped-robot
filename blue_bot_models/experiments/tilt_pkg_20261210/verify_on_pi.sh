#!/bin/bash
# Tilt-fix walker 2026-12-10: check each installed candidate with the Pi's OWN launcher on the SIMULATED bus and IMU (--fake). NOTHING MOVES and the
# real servos / IMU are not opened. Fake runs never count for the floor gate. Run after install_on_pi.sh:
#     cd ~/bluebot_tilt_20261210 && bash verify_on_pi.sh
# V13 walker: 5 s walk. V19 session walkers: walk -> Stop_and_Stand -> standing hold -> Walk_Forward -> Stop_and_Stand -> standing.
set -u
PKGDIR="$(cd "$(dirname "$0")" && pwd)"
PI_DIR="${PI_DIR:-$HOME/bluebot_walk_v13_ism330}"
PY="${PY:-python3}"
cd "$PI_DIR" || exit 2
if pgrep -f ppo_suspended_test >/dev/null; then echo "STOP: a launcher is running"; exit 3; fi
OUT="$PKGDIR/pi_fake_checks_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$OUT"; fail=0
for n in $(python3 -c "import json;print(' '.join(json.load(open('$PKGDIR/MANIFEST.json'))['presets']))"); do
  kind=$(python3 -c "import json;print(json.load(open('$PKGDIR/MANIFEST.json'))['presets']['$n']['bundle_type'])")
  if [ "$kind" = "v19_session" ]; then
    $PY ppo_suspended_test.py --fake --walker "$n" --seconds 20 --command 0.025 --script 4:Stop_and_Stand,8:Walk_Forward,13:Stop_and_Stand > "$OUT/$n.log" 2>&1 < /dev/null
    if grep -q "^SESSION: #0 walk .*standing +.*#1 walk (Walk_Forward.*standing +" "$OUT/$n.log"; then echo "$n: fake session OK  ($(grep '^SESSION:' "$OUT/$n.log"))"; else echo "$n: fake session FAILED (see $OUT/$n.log)"; fail=1; fi
  else
    $PY ppo_suspended_test.py --fake --walker "$n" --seconds 5 --command 0.025 > "$OUT/$n.log" 2>&1 < /dev/null
    if grep -q "^log: " "$OUT/$n.log" && grep -q "^250 ticks at 50.0 Hz" "$OUT/$n.log"; then echo "$n: fake 5 s walk OK"; else echo "$n: fake walk FAILED (see $OUT/$n.log)"; fail=1; fi
  fi
done
echo "(the POWERED-PPO GATE line in a --fake run is about the simulated bus and is expected to say FAIL; the real gate is the torque-off rehearsal)"
[ $fail -eq 0 ] && echo "FAKE CHECKS OK -> logs in $OUT" || echo "FAKE CHECKS: FAILURES -> logs in $OUT"
exit $fail
