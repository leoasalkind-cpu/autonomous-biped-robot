#!/usr/bin/env python3
"""2026-12-09 resume of the V13 stages that failed overnight (P3_v13 'No module named common22' in spawned workers; fixed in evalc.py by putting
walk_v22/v22 on sys.path at import). SIMULATION ONLY. Runs exactly campaign.Camp._p3_fam('v13') (same DEV seeds 27100000.., same selection rule,
1.839 kg) and _p4_fam('v13') (FINAL seeds 27500000.., nominal at 1.839 + 1.760 paired, stress at 1.839) with the overnight arguments, then merges
the outputs into status.json (V19 entries untouched; backup results/status_pre_v13resume.json) and rebuilds REPORT_OVERNIGHT.md."""
import json
import shutil
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import campaign as CP  # noqa: E402

if __name__ == '__main__':
    shutil.copy2(CP.STATUS, CP.RES / 'status_pre_v13resume.json')
    st0 = json.loads(CP.STATUS.read_text())
    a = Namespace(**{**st0['args'], 'v192_arms': None})
    C = CP.Camp(a)
    C.say('resume_v13: start (evalc common22 path fix)')
    P = C.st['phases']
    tr = P['P2_train']['out']
    sel = P['P3_select']['out'] or {}
    if 'v13.2_strait_improved' not in sel:
        out = {}
        C._p3_fam('v13', tr, out)
        sel.update(out)
        P['P3_select']['out'] = sel
        C.st.setdefault('resolved_errors', {})['P3_v13'] = C.st.get('errors', {}).pop('P3_v13', None)
        C.save()
    fin = P['P4_final']['out'] or {}
    if 'v13' not in fin:
        out = {}
        C._p4_fam('v13', sel, out)
        fin.update(out)
        P['P4_final']['out'] = fin
        C.save()
    import report_c
    report_c.build(C.st)
    C.say('resume_v13: done; report rebuilt')
