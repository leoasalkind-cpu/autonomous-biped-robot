#!/bin/bash
# bluebot-prefer-hotspot — keep the Pi on the operator's phone hotspot whenever that hotspot is on.
#
# Installed as /usr/local/sbin/bluebot-prefer-hotspot by install_prefer_hotspot.sh, which also gives the hotspot's
# saved NetworkManager connection the highest autoconnect priority (so at boot it wins). NetworkManager alone never
# leaves a working network for a better one, so this loop does that: every HOTSPOT_INTERVAL_S seconds, if wlan0 is
# not on the hotspot and the hotspot's SSID is visible, it activates the hotspot connection. If the hotspot goes away,
# NetworkManager falls back to the other saved networks by itself.
#
# Never switches while a walker (ppo_suspended_test.py) runs: a network change would drop the dashboard's SSH tunnel.
# Settings (from /etc/default/bluebot-prefer-hotspot): HOTSPOT_CONNECTION (required), HOTSPOT_IFACE, HOTSPOT_INTERVAL_S.
CONN=${HOTSPOT_CONNECTION:?HOTSPOT_CONNECTION is not set}
IFACE=${HOTSPOT_IFACE:-wlan0}
INTERVAL=${HOTSPOT_INTERVAL_S:-20}
retry_after=0

echo "watching for '$CONN' on $IFACE every ${INTERVAL} s"
while true; do
  sleep "$INTERVAL"
  active=$(nmcli -g GENERAL.CONNECTION device show "$IFACE" 2>/dev/null)
  [ "$active" = "$CONN" ] && continue
  pgrep -f 'ppo_suspended_test\.py' >/dev/null && continue       # a walker is running: stay on this network
  now=$(date +%s)
  [ "$now" -lt "$retry_after" ] && continue
  ssid=$(nmcli -g 802-11-wireless.ssid connection show "$CONN" 2>/dev/null)
  [ -n "$ssid" ] || { echo "no saved connection '$CONN'"; retry_after=$((now + 300)); continue; }
  # --rescan auto: NetworkManager scans only if its list is older than ~30 s
  if nmcli -g SSID device wifi list ifname "$IFACE" --rescan auto 2>/dev/null | grep -Fxq -- "$ssid"; then
    echo "hotspot '$ssid' is on (current: ${active:-not connected}); switching"
    if nmcli connection up "$CONN" ifname "$IFACE" >/dev/null 2>&1; then
      echo "connected to '$ssid'"
    else
      echo "could not connect to '$ssid'; next try in 2 min"
      retry_after=$((now + 120))
    fi
  fi
done
