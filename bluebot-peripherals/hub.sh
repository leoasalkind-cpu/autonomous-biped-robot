#!/usr/bin/env bash
# Start, stop or inspect the Blue-Bot hub. It runs detached, so it survives SSH disconnects.
set -euo pipefail
cd -- "$(dirname -- "$0")"
pidfile=captures/hub.pid
log=captures/hub.log
running() { [[ -f $pidfile ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; }
case "${1:-status}" in
  start)
    if running; then echo "Hub already running (pid $(cat "$pidfile"))."; exit 0; fi
    mkdir -p captures
    setsid nohup .venv/bin/python -u hub.py >>"$log" 2>&1 < /dev/null &
    echo $! >"$pidfile"
    sleep 2
    if running; then echo "Hub started (pid $(cat "$pidfile")). Forward port 8770, then open http://localhost:8770/"
    else echo "Hub failed to start. Last log lines:"; tail -n 20 "$log"; exit 1; fi ;;
  stop)
    if running; then kill "$(cat "$pidfile")"; sleep 1; echo "Hub stopped."; else echo "Hub not running."; fi
    rm -f "$pidfile" ;;
  restart) "$0" stop; "$0" start ;;
  status)
    if running; then echo "Hub running (pid $(cat "$pidfile"))."; else echo "Hub not running."; fi
    tail -n 5 "$log" 2>/dev/null || true ;;
  *) echo "usage: $0 start|stop|restart|status"; exit 2 ;;
esac
