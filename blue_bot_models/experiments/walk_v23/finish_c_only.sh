#!/bin/zsh
# 2026-12-08 19:20 user request: all compute to arm C. A and B stopped at 10.0M (final = newest checkpoint).
# 1) resume C from its newest checkpoint with 9 envs until its original deadline (train_state deadline_unix ~22:15)
# 2) mark P2_train done in status.json (C final from its own state, A/B from their newest checkpoint)
# 3) resume the V23 supervisor: P3 selection, P4 FINAL, P5 clips, P6 report (P0 / P2 are skipped as done)
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
R=experiments/walk_v23/runs/v23_20261208
export PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') C-only: resuming arm C with 9 envs" >> $R/supervisor.log
.venv/bin/python experiments/walk_v23/v23/train23.py --run $R/train_C --arm C --n-envs 9 --hours 3 >> $R/train_C.log 2>&1
echo "$(date '+%F %T') C-only: arm C trainer exited (rc $?)" >> $R/supervisor.log
.venv/bin/python - <<'PY' >> $R/supervisor.log 2>&1
import json, time
from pathlib import Path
R = Path('experiments/walk_v23/runs/v23_20261208')
s = json.loads((R / 'status.json').read_text())
out = {}
for a in 'ABC':
    t = json.loads((R / f'train_{a}' / 'train_state.json').read_text())
    if t.get('final'):
        out[a] = {'final': t['final'], 'cur': t.get('cur'), 'n_checkpoints': len(t['checkpoints']), 'resumes': t.get('resumes')}
now = time.strftime('%Y-%m-%d %H:%M:%S')
s['phases']['P2_train'] = {'started': s['phases'].get('P2_train', {}).get('started'), 'done': True, 'ended': now, 'out': out,
                           'note': 'A and B stopped at 10.0M on user request 19:17; C resumed with 9 envs to the original deadline'}
s.setdefault('log', []).append(f'{now} P2_train: done (C-only finish)')
(R / 'status.json').write_text(json.dumps(s, indent=1, default=float))
print(f'{now} C-only: P2_train marked done; arms {list(out)}; C final {out.get("C", {}).get("final")}')
PY
exec .venv/bin/python experiments/walk_v23/v23/supervisor23.py --run $R --hours 9 >> $R/supervisor.log 2>&1
