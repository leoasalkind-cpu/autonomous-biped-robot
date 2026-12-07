#!/usr/bin/env bash
# Physical campaign: motion-disabled preparation of ONE walker on the Pi, run from the Mac. Nothing here can move the robot:
#  - no --enable-motion, no BLUEBOT_MOTION_ENABLE: the launcher runs its rehearsal (read frames only: position / voltage / temperature,
#    never armed, 0 command frames, no torque on/off);
#  - joint_check.py reads the 8 servos once through the peripherals hub's servo_read.py (read frames only).
# Steps: (1) no controller running, (2) walker identity = Pi bundle files byte-identical to the preserved reference copy and the
# launcher's own identity line, (3) joints + supply, (4) 5 s rehearsal at 0.025 m/s with gate + timing summary from its log.
#   bash experiments/physical_campaign/prep_walker.sh v13_cl_str_4000k
set -euo pipefail
W="${1:?walker name}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REF="$HERE/reference_walkers/$W/pi_bundle"
[ -d "$REF" ] || REF="$HERE/../walk_v13/physical/pi_controller_ism330/artifacts/walkers/$W"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=8 -i "$HOME/.ssh/id_ed25519_bluebot" leo@192.168.1.21)

echo "== 0. Pi reachable"; "${SSH[@]}" 'hostname; date "+%F %T"'
echo "== 1. no controller running"
"${SSH[@]}" 'pgrep -af "ppo_suspended_test|walk_from_home" | grep -v -e pgrep -e bash || echo "none running"'

echo "== 2. identity: Pi bundle vs Mac reference ($REF)"
LOCAL=$(cd "$REF" && shasum -a 256 base_actor.npz base_norm.npz controller.json deploy_config.json residual_actor.npz startup_actor.npz)
REMOTE=$("${SSH[@]}" "cd ~/bluebot_walk_v13_ism330/artifacts/walkers/$W && sha256sum base_actor.npz base_norm.npz controller.json deploy_config.json residual_actor.npz startup_actor.npz")
if diff <(echo "$LOCAL" | awk '{print $1, $2}') <(echo "$REMOTE" | awk '{print $1, $2}'); then echo "IDENTITY: all 6 bundle files byte-identical"; else echo "IDENTITY MISMATCH - stop"; exit 2; fi
"${SSH[@]}" "cd ~/bluebot_walk_v13_ism330 && python3 -c \"
import json,sys; sys.path.insert(0,'.')
from bluebot_deploy.composite import CompositeActor
c=json.load(open('artifacts/walkers/$W/controller.json')); d=json.load(open('artifacts/walkers/$W/deploy_config.json'))
print('bundle', CompositeActor('artifacts/walkers/$W').bundle_sha256[:12], '| source zip', c['source_zip_sha256'][:12], '|', d['selection'], '| lift_m', d['reference_params']['lift_m'])
\""

echo "== 3. joints + supply (read-only)"
"${SSH[@]}" 'python3 ~/v13_imu/joint_check.py'

echo "== 4. motion-disabled rehearsal (5 s, 0.025 m/s; never armed)"
"${SSH[@]}" "cd ~/bluebot_walk_v13_ism330 && PYTHONDONTWRITEBYTECODE=1 timeout 150 python3 -u ppo_suspended_test.py --walker $W --seconds 5 --command 0.025 < /dev/null 2>&1 | grep -E 'WALKER|WOULD REFUSE|largest correction|IMU ok|ticks at|feedback age|GATE|STOPPED|Error|log:|armed|frames'; echo \"launcher exit \${PIPESTATUS[0]}\"
F=\$(ls -t logs/ppo_rehearsal_${W}_*.json | head -1); echo \"log \$F\"
PYTHONDONTWRITEBYTECODE=1 python3 - \"\$F\" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); T = d['ticks']; s = d.get('summary', {}); g = s.get('gate', {})
imu = [1000 * (x['cmd_stamp'] - x['imu_stamp']) for x in T]
v = [x for t in T for x in (t.get('vin_v') or []) if x]
print('mode', d.get('mode'), '| commands_sent', d.get('commands_sent'), '| ticks', len(T), '| Hz %.1f' % (s.get('achieved_hz') or 0))
print('worst IMU age %.1f ms | max feedback age/gap %.0f ms | supply %.2f-%.2f V' % (max(imu), g.get('max_age_or_gap_ms', -1), min(v), max(v)))
print('GATE', 'PASS' if g.get('pass') else 'FAIL', g.get('checks'))
EOF"
echo "== done: nothing moved (rehearsal mode, motion never enabled)"
