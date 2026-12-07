"""Held-out evaluation of the lift pilot (block 23600000, 8 seeds, V16 nominal + robust sets), original evaluation rules."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lift18 as L
RUN = Path(__file__).resolve().parents[1] / 'runs' / 'lift_pilot_20261205'
OUT = Path(__file__).resolve().parents[1] / 'runs' / 'lift'
ARMS = {'L_ref13': (0.013, None), 'L_ref16r': (0.016, (3.0, 5.0))}
def cands():
    C = {'PARENT@8.6': (L.PARENT_ZIP, L.CURRENT_LIFT_M, None), 'PARENT@13': (L.PARENT_ZIP, 0.013, None), 'PARENT@16r': (L.PARENT_ZIP, 0.016, (3.0, 5.0))}
    for arm, (lm, rp) in ARMS.items():
        st = json.loads((RUN / arm / 'v17_state.json').read_text())
        ck = sorted((RUN / arm / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda p: int(p.stem.split('_')[1][:-1]))
        if st.get('best'):
            C[f'{arm}_best'] = (str(RUN / arm / 'checkpoints' / st['best']['checkpoint']) + '.zip', lm, rp)
        if ck:
            C[f'{arm}_final'] = (str(ck[-1]), lm, rp)
    return C
def main():
    C = cands()
    T = []
    for n, (z, lm, rp) in C.items():
        T += [dict(t, name=n) for t in L.tasks([lm], 23600000, 8, zip_path=z, name_fmt=n, ramp=rp)]
    P = __import__('multiprocessing').get_context('spawn').Pool(9); t0 = time.time()
    rows = list(P.imap_unordered(L.run, T, chunksize=2)); P.close()
    (OUT / 'final_rows.json').write_text(json.dumps(rows, default=float))
    (OUT / 'final_cands.json').write_text(json.dumps({k: {'zip': v[0], 'lift_m': v[1], 'ramp': v[2]} for k, v in C.items()}, indent=1))
    print('done', time.time() - t0, list(C))
if __name__ == '__main__':
    main()
