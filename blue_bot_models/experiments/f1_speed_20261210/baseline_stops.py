#!/usr/bin/env python3
"""12-11 00:25: stop-count baseline for v40 (user: "count the number of stops we eliminated"): v36 at 22.4M (= the checkpoint v39 / v40
descend from) on the fair-check walks, now with stops by reason (f1_eval.summarize stops_by / launch_stops_by)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_v35 as CV  # noqa: E402

if __name__ == '__main__':
    full = CV.ARMS
    CV.ARMS = ('v36',)
    CV.evaluate([22400])
    CV.ARMS = full
    CV.table(json.loads(CV.OUT.read_text()))
    S = json.loads(CV.OUT.read_text())['points']['22400']['v36']
    for rb, s in S.items():
        print(rb, 'completed', s['completed'], '/', s['n'], 'stops', s['stops_by'], 'first 10 cm', s['launch_stops_by'])
