#!/bin/bash
# Review hook for the 3-hourly checks: exits when results/<marker> appears, when the controller process is gone, or after a timeout.
#   wait_review.sh <root> <marker> <controller pid> <timeout s>
ROOT="$1"; MARK="$2"; PID="$3"; TMO="${4:-14400}"
T0=$(date +%s)
while true; do
  if [ -f "$ROOT/results/$MARK" ]; then echo "marker $MARK at $(date '+%H:%M:%S')"; exit 0; fi
  if ! ps -p "$PID" > /dev/null 2>&1; then echo "controller $PID gone at $(date '+%H:%M:%S')"; exit 2; fi
  if [ $(( $(date +%s) - T0 )) -gt "$TMO" ]; then echo "timeout waiting for $MARK at $(date '+%H:%M:%S')"; exit 3; fi
  sleep 30
done
