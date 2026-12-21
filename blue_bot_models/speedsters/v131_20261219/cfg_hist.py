#!/usr/bin/env python3
"""SIMULATION ONLY (12-18 01:40, V125 review 1; copied to V127 12-18 21:10, to V130 12-19 16:45: logs searched here, then in v127_20261218, v125_20261217, v124_20261217 logs). The reward settings a checkpoint was actually trained with.

runs/<run>/reward_cfg.json is hot-reloaded during training, so after a review changes it, the file no longer describes the earlier
checkpoints. The training log records the effective settings at the start ({"event": "start", "cfg": ...}) and every reload
({"event": "cfg_reload", "steps": n, "cfg": ...}, applied from step n on). cfg_at() replays them up to a checkpoint's step.
Used by orchestrate_v125.py (V126 children inherit their parent checkpoint's own settings) and by the Pi export (gov_lead etc.).
    cfg_hist.py <run> <steps>        prints the settings in effect at that step"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG_DIRS = [HERE / 'logs', HERE.parent / 'v130_20261219' / 'logs', HERE.parent / 'v127_20261218' / 'logs', HERE.parent / 'v125_20261217' / 'logs', HERE.parent / 'v124_20261217' / 'logs']


def log_of(run):
    for d in LOG_DIRS:
        if (d / f'train_{run}.log').exists():
            return d / f'train_{run}.log'
    return None


def cfg_at(run, steps):
    """settings of run `run` (e.g. 'v125_run60') in effect for training up to `steps` (a checkpoint's step count)"""
    cfg, seen_start = None, False
    lf = log_of(run)
    if lf is None:
        raise SystemExit(f'no training log for {run}')
    for line in lf.read_text().splitlines():
        if not line.startswith('{"event"'):
            continue
        d = json.loads(line)
        if d['event'] == 'start':
            if seen_start:                       # a later restart of the same run name is not expected; keep the first
                continue
            cfg, seen_start = dict(d['cfg']), True
        elif d['event'] == 'cfg_reload' and cfg is not None and int(d['steps']) <= int(steps):
            cfg.update(d['cfg'])
    if cfg is None:
        raise SystemExit(f'no start event in logs/train_{run}.log')
    cfg.pop('v_top', None)                       # the top speed lives in the checkpoint state, not in the reward settings
    return cfg


def steps_of(stem):
    st = Path(str(stem) + '_state.json')
    if st.exists():
        return int(json.loads(st.read_text())['steps'])
    m = re.search(r'_(\d+)k$', Path(stem).name)
    return int(m.group(1)) * 1000 if m else None


if __name__ == '__main__':
    print(json.dumps(cfg_at(sys.argv[1], int(sys.argv[2])), indent=1))
