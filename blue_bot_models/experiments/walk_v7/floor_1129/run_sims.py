"""Run the sim side: matched start for each physical run + the 96-episode ensemble. -> results/sim_traces.json (EVALUATION ONLY)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phys as P  # noqa: E402
import sim as S  # noqa: E402


def main():
    out = {'matched': {}, 'ensemble': []}
    for name in P.RUNS:
        m = P.load(name)['meta']
        q = np.array(m['start_q_meas_minus_home_deg'])
        gw, pr = S.matched_gravity(m['start_pitch_deg'], m['start_roll_deg'], q)
        o = S.episode({'kind': 'matched', 'placement': 'v7_shell', 'kg': S.CM.EVAL_KG, 'seed': 0, 'grav_world': gw, 'q_start_deg': q})
        o['start_pitch_roll_sim'] = pr
        o['floor_tilt_deg'] = float(np.degrees(np.arccos(-gw[2] / np.linalg.norm(gw))))
        out['matched'][name] = o
        print(name, 'matched: floor tilt %.2f deg, stop %s' % (o['floor_tilt_deg'], o['stop']), flush=True)
    tasks = [{'kind': 'ensemble', 'placement': pl, 'kg': kg, 'seed': s}
             for s in S.VE.seeds('V7_BASE', 48) for pl, kg in S.VE.MASS_1806]
    with S.VE.pool() as pool:
        out['ensemble'] = pool.map(_ep, tasks, chunksize=4)
    print('ensemble', len(out['ensemble']), 'stops', sum(1 for o in out['ensemble'] if o['stop']), flush=True)
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / 'sim_traces.json').write_text(json.dumps(out))


def _ep(task):
    sys.path.insert(0, str(HERE))
    import sim
    return sim.episode(task)


if __name__ == '__main__':
    main()
