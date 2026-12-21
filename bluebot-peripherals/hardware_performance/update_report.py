#!/usr/bin/env python3
"""After a physical test: extract any new walker logs (load-safe, nice 19) and rebuild REPORT.md / hwperf_model.json.

    python3 hardware_performance/update_report.py          # refuses while a walker runs or the logs changed < 2 min ago
    python3 hardware_performance/update_report.py --force  # only when you are sure no trial is in progress

Read-only on ~/bluebot_walk_v13_ism330/logs; never opens the servo bus, IMU or camera; changes nothing in the walker.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwperf_cache  # noqa: E402
import hwperf_report  # noqa: E402

if __name__ == '__main__':
    hwperf_cache.update(force='--force' in sys.argv)
    d, n_new = hwperf_report.build()
    print(f"REPORT.md updated (data through {d['data_through']}; {n_new} new logs since the previous update)")
