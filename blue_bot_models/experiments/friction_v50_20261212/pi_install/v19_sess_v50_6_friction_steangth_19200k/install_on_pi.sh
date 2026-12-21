#!/bin/bash
# ADD-ONLY install of the walker bundle v19_sess_v50_6_friction_steangth_19200k (12-12). Run ON THE PI from this folder: bash install_on_pi.sh
# Copies the bundle into ~/bluebot_walk_v13_ism330/artifacts/walkers/v19_sess_v50_6_friction_steangth_19200k/ (refuses if it exists), checks every file's sha256.
# Changes nothing else: no other bundle, no code, no agent setting, no homing, power or motion.
set -euo pipefail
D=~/bluebot_walk_v13_ism330/artifacts/walkers/v19_sess_v50_6_friction_steangth_19200k
if [ -e "$D" ]; then echo "$D exists - nothing changed"; exit 1; fi
cp -r "v19_sess_v50_6_friction_steangth_19200k" "$D"
python3 - "$D" <<'EOF'
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1]); want = json.loads(Path('SHA256.json').read_text())
bad = [f for f, h in want.items() if hashlib.sha256((d / f).read_bytes()).hexdigest() != h]
print('sha256 check:', 'OK' if not bad else f'MISMATCH {bad}')
sys.exit(1 if bad else 0)
EOF
echo "installed v19_sess_v50_6_friction_steangth_19200k. Floor test: ppo_suspended_test.py --walker v19_sess_v50_6_friction_steangth_19200k ... ; agent: set \"walker_bundle\": \"v19_sess_v50_6_friction_steangth_19200k\" in agent.local.json, then restart the agent server"
