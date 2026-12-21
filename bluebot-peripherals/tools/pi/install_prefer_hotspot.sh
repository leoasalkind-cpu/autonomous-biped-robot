#!/bin/bash
# One-time setup on the Pi: make a saved phone hotspot the Pi's preferred network whenever it is on.
#
#   sudo ~/bluebot-peripherals/tools/pi/install_prefer_hotspot.sh "<saved hotspot connection name>"
#   sudo ~/bluebot-peripherals/tools/pi/install_prefer_hotspot.sh --remove
#
# 1. The hotspot's saved NetworkManager connection gets autoconnect priority 200 (above every other network), so the
#    Pi picks it at boot whenever it is visible.
# 2. A small service (bluebot-prefer-hotspot, see prefer_hotspot.sh) moves the Pi onto the hotspot when it appears
#    while the Pi is on another network (never while a walker runs). Logs: journalctl -u bluebot-prefer-hotspot
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Run with sudo: sudo $0 \"<hotspot connection name>\""; exit 1; }
here=$(cd -- "$(dirname -- "$(readlink -f -- "$0")")" && pwd)
unit=/etc/systemd/system/bluebot-prefer-hotspot.service

if [ "${1:-}" = "--remove" ]; then
  systemctl disable --now bluebot-prefer-hotspot 2>/dev/null || true
  rm -f "$unit" /usr/local/sbin/bluebot-prefer-hotspot /etc/default/bluebot-prefer-hotspot
  systemctl daemon-reload
  echo "Removed the service. (The hotspot connection keeps its priority; lower it with:"
  echo "  sudo nmcli connection modify \"<name>\" connection.autoconnect-priority 0)"
  exit 0
fi

conn=${1:?usage: sudo $0 "<saved hotspot connection name>"}
case $conn in *'"'*|*'\'*) echo "Connection name must not contain quotes or backslashes"; exit 1 ;; esac
if ! nmcli -g connection.id connection show "$conn" >/dev/null 2>&1; then
  echo "No saved connection '$conn'. Join the hotspot once first, e.g.: sudo nmcli device wifi connect \"$conn\" --ask"
  exit 1
fi
nmcli connection modify "$conn" connection.autoconnect yes connection.autoconnect-priority 200
install -m 755 "$here/prefer_hotspot.sh" /usr/local/sbin/bluebot-prefer-hotspot
printf 'HOTSPOT_CONNECTION="%s"\nHOTSPOT_IFACE=wlan0\nHOTSPOT_INTERVAL_S=20\n' "$conn" >/etc/default/bluebot-prefer-hotspot
cat >"$unit" <<'EOF'
[Unit]
Description=Blue-Bot: switch to the operator's phone hotspot whenever it is on
After=NetworkManager.service
Wants=NetworkManager.service

[Service]
EnvironmentFile=/etc/default/bluebot-prefer-hotspot
ExecStart=/usr/local/sbin/bluebot-prefer-hotspot
Restart=always
RestartSec=10
Nice=10

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now bluebot-prefer-hotspot
echo
echo "Done. Saved Wi-Fi networks (highest priority first):"
nmcli -t -f NAME,TYPE,AUTOCONNECT-PRIORITY connection show | awk -F: '$2 ~ /wireless/ {print "  " $3 "  " $1}' | sort -rn
echo "Service: $(systemctl is-active bluebot-prefer-hotspot) (logs: journalctl -u bluebot-prefer-hotspot)"
echo "If you are connected to the Pi over another network, this session drops when the hotspot is on and the Pi switches."
