#!/usr/bin/env python3
"""Stop plot for powered floor walks (also written automatically after every powered floor walk).

    python3 plot_floor_run.py logs/ppo_floor_<walker>_<stamp>.json [more.json ...]
    python3 plot_floor_run.py LOG.json --assist "hand catch at about 10.4 s"     # what the operator / video showed
    python3 plot_floor_run.py LOG.json --out-dir /tmp/plots

Writes <log>.svg beside each JSON (or into --out-dir). The JSON is never modified; --assist goes into the plot only.
See bluebot_deploy/floor_plot.py for the signals, events and the before/after-release test."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bluebot_deploy.floor_plot import summary_line, write_plot  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--assist', default=None, help='assistance during / after the stop (e.g. "hand catch at 10.4 s", "none")')
    ap.add_argument('--out-dir', default=None)
    a = ap.parse_args()
    rc = 0
    for p in a.logs:
        p = Path(p)
        out = Path(a.out_dir) / (p.stem + '.svg') if a.out_dir else None
        try:
            dest, an = write_plot(p, assist=a.assist, out=out)
            print(f'{p.name}: {summary_line(an)}')
            for ln in an.get('lines', []):
                print(f'    {ln}')
            print(f'    plot: {dest}')
        except Exception as e:   # noqa: BLE001
            print(f'{p.name}: plot FAILED: {type(e).__name__}: {e}')
            rc = 1
    return rc


if __name__ == '__main__':
    sys.exit(main())
