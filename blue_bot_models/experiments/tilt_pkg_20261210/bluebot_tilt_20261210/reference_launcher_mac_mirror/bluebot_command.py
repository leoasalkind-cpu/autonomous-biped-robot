#!/usr/bin/env python3
"""Agent-callable commands for a running live trial (the same command handler as the keys s / w / l / r):

    python3 bluebot_command.py Stop_and_Stand
    python3 bluebot_command.py Walk_Forward        (V19 session walkers, from the standing hold)
    python3 bluebot_command.py Turn_Left           (V19 session walkers, from the standing hold; 90 deg)
    python3 bluebot_command.py Turn_Right

Fails (exit 1) when no live trial (--live-stop or a v19_session walker) is listening. Changes nothing else."""
import sys

from bluebot_deploy.commands import COMMANDS, FIFO, send

cmd = sys.argv[1] if len(sys.argv) > 1 else 'Stop_and_Stand'
cmd = cmd.split('(')[0]
if cmd not in COMMANDS:
    raise SystemExit(f'unknown command {cmd!r}; known: {", ".join(COMMANDS)}')
try:
    send(cmd)
except OSError as e:
    raise SystemExit(f'no live trial is listening on {FIFO} ({e.strerror})')
print(f'{cmd} sent to {FIFO}')
