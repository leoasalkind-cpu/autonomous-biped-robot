import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import turn18 as T
OUT = Path(__file__).resolve().parents[1] / 'runs' / 'turn'
D08 = {'kind': 'delay', 'delay_s': 0.8}
V_DEV = {
    'E0_existing': {'fin': {'kind': 'existing'}, 'stop': {'kind': 'turn'}},
    'C1_closed': {'fin': {'kind': 'closed', 'win_s': 0.5, 'tol_deg': 2.0, 'rate_dps': 5.0, 'bias_deg': 0.0, 'hold_s': 0.1}, 'stop': {'kind': 'turn'}},
    'C2_closed_PI': {'fin': {'kind': 'closed', 'win_s': 0.5, 'tol_deg': 2.0, 'rate_dps': 5.0, 'bias_deg': 0.0, 'hold_s': 0.1, 'kp': 0.5, 'ki': 0.5, 'clamp_deg': 8.0},
                     'stop': {'kind': 'turn'}},
    'H1_hybrid_stop': {'fin': {'kind': 'existing'}, 'stop': {'kind': 'hybrid', 'k_post': 0.15, 'handoff_s': 0.3, 'trigger': D08}},
    'H2_turnpol_handoff': {'fin': {'kind': 'existing'}, 'stop': {'kind': 'turn_handoff', 'k_post': 0.15, 'handoff_s': 0.3, 'trigger': D08}},
}
def main(tag, variants, block, n, workers):
    tk = T.tasks(variants, block, n)
    P = T.E17.pool(workers); t0 = time.time(); rows = []
    for k, r in enumerate(P.imap_unordered(T.run, tk, chunksize=2)):
        rows.append(r)
        if k % 50 == 0: print(f'{k}/{len(tk)} {time.time()-t0:.0f}s', flush=True)
    P.close()
    (OUT / f'{tag}_rows.json').write_text(json.dumps(rows, default=float)); print('done', time.time() - t0, flush=True)
if __name__ == '__main__':
    if sys.argv[1] == 'dev':
        main('dev', V_DEV, 23200000, 12, int(sys.argv[2]))
    else:
        V = json.loads((OUT / f'{sys.argv[1]}_variants.json').read_text())
        main(sys.argv[1], V, int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[2]))
