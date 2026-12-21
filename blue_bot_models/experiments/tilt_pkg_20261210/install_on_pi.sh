#!/bin/bash
# Tilt-fix walker 2026-12-10: install the candidate walker bundles ALONGSIDE the existing ones. NOTHING MOVES; no launcher file, config, default
# walker or existing bundle is changed. Run on the Pi from the unpacked package folder:
#     cd ~/bluebot_tilt_20261210 && bash install_on_pi.sh
# Refuses while a launcher / motor test runs. An existing bundle with the same name is kept: identical -> "already installed";
# different -> STOP (nothing overwritten). Writes install_record_<time>.txt in this folder.
set -u
PKGDIR="$(cd "$(dirname "$0")" && pwd)"
PI_DIR="${PI_DIR:-$HOME/bluebot_walk_v13_ism330}"
W="$PI_DIR/artifacts/walkers"
if command -v sha256sum >/dev/null; then SHA="sha256sum"; else SHA="shasum -a 256"; fi
REC="$PKGDIR/install_record_$(date +%Y%m%d_%H%M%S).txt"
say() { echo "$*" | tee -a "$REC"; }

[ -d "$W" ] || { echo "STOP: $W not found (is this the Blue Bot Pi?)"; exit 2; }
if pgrep -f ppo_suspended_test >/dev/null || pgrep -f motor_test >/dev/null; then echo "STOP: a launcher or motor test is running - wait until it ends"; exit 3; fi
say "install $(date) into $W"
cd "$PKGDIR" && $SHA -c SHA256SUMS --quiet >/dev/null 2>&1 || { say "STOP: package files do not match SHA256SUMS (run: $SHA -c SHA256SUMS)"; exit 4; }
say "package SHA256SUMS: OK"
ls "$W" > "$PKGDIR/walkers_before_install.txt"
fail=0
for src in "$PKGDIR"/walkers/*/; do
  n=$(basename "$src")
  if [ -e "$W/$n" ]; then
    if diff -rq "$src" "$W/$n" >/dev/null; then say "$n: already installed (identical)"; else say "$n: STOP - a DIFFERENT bundle with this name exists; not overwritten"; fail=1; fi
    continue
  fi
  rm -rf "$W/.tmp_$n" && cp -a "$src" "$W/.tmp_$n" && mv "$W/.tmp_$n" "$W/$n" && say "$n: installed"
done
# verify every installed file against the package manifest
( cd "$PKGDIR/walkers" && for d in */; do n=${d%/}; ( cd "$W/$n" && grep "^[0-9a-f]\{64\}  walkers/$n/" "$PKGDIR/SHA256SUMS" | sed "s#  walkers/$n/#  #" | $SHA -c --quiet - ) \
    && say "$n: installed files sha256 OK" || { say "$n: installed files sha256 MISMATCH"; exit 9; }; done ) || fail=1
# launcher compatibility: the Pi's launcher files vs the Mac mirror these bundles were verified with (report only; nothing changed)
diffc=0
while read -r h f; do
  if [ -f "$PI_DIR/$f" ]; then ph=$($SHA "$PI_DIR/$f" | cut -c1-64); else ph=missing; fi
  if [ "$ph" != "$h" ]; then say "launcher file differs from the Mac-verified copy: $f (Pi ${ph:0:12} vs Mac ${h:0:12})"; diffc=$((diffc+1)); fi
done < "$PKGDIR/pi_launcher_expected_sha256.txt"
[ $diffc -eq 0 ] && say "launcher files: identical to the Mac-verified copy" || say "launcher files: $diffc differ (expected if the Pi was edited after 12-06, e.g. the default walker); run verify_on_pi.sh - it checks the new bundles with the Pi's OWN launcher"
# bundle hash as the Pi's own launcher computes it (what the floor gate checks)
cd "$PI_DIR"
for src in "$PKGDIR"/walkers/*/; do
  n=$(basename "$src"); want=$(python3 -c "import json;print(json.load(open('$PKGDIR/MANIFEST.json'))['presets']['$n']['bundle_sha256'])")
  got=$(python3 -c "from bluebot_deploy.stop import load_actor; print(load_actor('artifacts/walkers/$n').bundle_sha256)" 2>&1 | tail -1)
  [ "$got" = "$want" ] && say "$n: bundle_sha256 (Pi loader) ${got:0:12} = manifest" || { say "$n: bundle_sha256 MISMATCH Pi loader '$got' vs manifest $want"; fail=1; }
  python3 -c "import ppo_suspended_test as P,sys; sys.exit(0 if '$n' in P.WALKERS else 1)" 2>/dev/null && say "$n: listed by ppo_suspended_test --walker" || { say "$n: NOT listed by the launcher"; fail=1; }
done
[ $fail -eq 0 ] && say "INSTALL OK (record: $REC)" || say "INSTALL INCOMPLETE - see above (record: $REC)"
exit $fail
