#!/usr/bin/env python3
"""After unzipping: point the V06 code's promoted-startup record at THIS copy of the models (writes
repo/v06_stable_start/results/V06A_PASSED.json from its template). Safe to run repeatedly. Touches nothing outside the package."""
import json
from pathlib import Path
PKG = Path(__file__).resolve().parent.parent
REPO = PKG / 'repo'
t = (REPO / 'v06_stable_start' / 'results' / 'V06A_PASSED.template.json').read_text().replace('{ROOT}', str(REPO))
(REPO / 'v06_stable_start' / 'results' / 'V06A_PASSED.json').write_text(json.dumps(json.loads(t), indent=1))
print('relocated to', REPO)
