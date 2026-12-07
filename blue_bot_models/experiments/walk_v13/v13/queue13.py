#!/usr/bin/env python3
"""V13 chunk queue (atomic claims via mkdir). Items = (run name, chunk end) in order: every run's first chunk, then every second chunk, ...
A chunk is claimable when the run's previous chunk is complete (CHUNK_<k>k.json or DONE.json).

    queue13.py next  --run <RUN_ID>          prints '<name> <until>' or nothing when no item is claimable / left
    queue13.py reset --run <RUN_ID>          drops claims of incomplete items (relaunch after an interruption)
    queue13.py status --run <RUN_ID>
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common13 as C13  # noqa: E402


def items(root):
    b = json.loads((root / 'budget.json').read_text())
    cs = int(b['chunk_steps'])
    ends = list(range(cs, int(b['steps']), cs)) + [int(b['steps'])]
    return [(n, e) for e in ends for n in C13.RUN_NAMES]


def complete(root, name, until, budget):
    d = root / name
    return (d / 'DONE.json').exists() or (until < budget and (d / f'CHUNK_{until // 1000}k.json').exists())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['next', 'reset', 'status'])
    ap.add_argument('--run', required=True)
    a = ap.parse_args()
    root = C13.RUNS / a.run
    cl = root / 'claims'
    cl.mkdir(exist_ok=True)
    budget = int(json.loads((root / 'budget.json').read_text())['steps'])
    its = items(root)
    if a.cmd == 'reset':
        for n, u in its:
            c = cl / f'{n}@{u}'
            if c.exists() and not complete(root, n, u, budget):
                shutil.rmtree(c)
        return
    if a.cmd == 'status':
        for n, u in its:
            c = cl / f'{n}@{u}'
            print(f"{n:16s} -> {u // 1000:>5d}k  {'done' if complete(root, n, u, budget) else 'running' if c.exists() else 'queued'}")
        return
    for n, u in its:
        if complete(root, n, u, budget):
            continue
        prev = [x for x in its if x[0] == n and x[1] < u]
        if prev and not complete(root, n, prev[-1][1], budget):
            continue
        try:
            os.mkdir(cl / f'{n}@{u}')
        except FileExistsError:
            continue
        print(f'{n} {u}')
        return


if __name__ == '__main__':
    main()
