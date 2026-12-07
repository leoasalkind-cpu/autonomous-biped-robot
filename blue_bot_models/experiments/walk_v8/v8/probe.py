#!/usr/bin/env python3
"""V8 friction probe (EVALUATION ONLY): inspect V06-A2's friction model, run the frozen parent at candidate grip levels on a small
matched development set, and FREEZE the three branch treatments before any training. -> results/friction_frozen.json (+ .md)

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v8/v8/probe.py            # refuses to overwrite a frozen file

1. Friction model as V06-A2 trained (inspected, not assumed):
   - per episode, the base env's randomize_physics draws s ~ U(0.5, 1.2) (randomization.friction) and sets the sliding coefficient of
     EVERY geom (floor and feet alike) to nominal x s; nominal = 1.0 for floor, soles and shoes;
   - reset order: JuanEnv.randomize_physics -> mass variant (V7 placements) -> base randomize_physics (masses, CoM, friction, armature,
     floor tilt, servos) -> start state / settle; nothing later touches friction;
   - MuJoCo combines a contact pair's coefficients with max() (equal priority), so the effective sole-floor sliding friction = s;
     measured here from the active contacts (mjContact.friction) over parent-randomized resets;
   - condim 3: sliding friction only - the torsional (0.005) and rolling (1e-4) coefficients are inactive in this model and stay so
     in every branch; contact softness (solref / solimp), actuators and all other distributions are untouched.
2. Grid (the parent at each level, Pi floor profile, 12 seeds x {v7_shell, v7_cad} = 24 matched episodes, V8_PROBE seed block).
3. Rule (fixed in this file before it was run):
   reference = the parent at its typical effective grip MU_REF = 0.85 (mean of U(0.5, 1.2)).
   A = the LOWEST grid level at which the parent still takes forward steps (median clean alternating steps >= 4 and >= 50 % of
       episodes with >= 4 clean steps) AND its planted-foot slide rate is >= 2.0 x the reference's ("substantially more slip").
   B = midway between A and MU_REF, rounded to 0.05.
   C = per-episode bands spanning A .. 1.2, rotated strictly (equal exposure): low [A, (A+B)/2], medium [(A+B)/2, (B+MU_REF)/2],
       normal/high [(B+MU_REF)/2, 1.2]; mu uniform inside the band.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
import v8_eval as VE  # noqa: E402

GRID = [1.2, 1.0, 0.85, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2]
MU_REF = 0.85
N_SEEDS = 12
SLIP_FACTOR = 2.0


def inspect_model():
    """effective contact friction over parent-randomized resets + the model's own coefficients."""
    import mujoco
    from env_v8 import V8Env
    env = V8Env(CM.v8_config('probe', {'kind': 'parent'}))
    CM.push_state(env)
    e = env.env
    m = e.model
    geoms = {}
    for g in [0] + [int(x) for gs in e.foot_geoms for x in gs]:
        geoms[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or 'floor'] = {'friction': e.nominal['friction'][g].tolist(),
                                                                                 'condim': int(m.geom_condim[g]), 'priority': int(m.geom_priority[g]),
                                                                                 'solref': m.geom_solref[g].tolist(), 'solimp': m.geom_solimp[g].tolist()}
    drawn, eff = [], []
    for k in range(200):
        env.reset(seed=CM.SEEDS['V8_PROBE'] + 50_000 + k)
        drawn.append(float(e.domain.friction_scale))
        eff.append(env.effective_mu())
    drawn, eff = np.array(drawn), np.array(eff)
    ok = np.isfinite(eff)
    return {'geoms': geoms, 'randomization_friction': list(e.cfg.randomization.friction), 'cone': int(m.opt.cone),
            'n_resets': 200, 'drawn_scale_min_mean_max': [float(drawn.min()), float(drawn.mean()), float(drawn.max())],
            'effective_mu_min_mean_max': [float(eff[ok].min()), float(eff[ok].mean()), float(eff[ok].max())],
            'effective_equals_drawn_max_abs_diff': float(np.abs(eff[ok] - drawn[ok]).max()),
            'note': 'effective = mjContact.friction[0] of the active sole/shoe-floor contacts after the settle; max() combination'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(CM.RESULTS / 'friction_frozen.json'))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists: the friction treatments are frozen (delete it deliberately to re-probe)')
    t0 = time.time()
    model = inspect_model()
    print('model:', json.dumps(model, default=float)[:1200], flush=True)
    s = VE.seeds('V8_PROBE', N_SEEDS)
    table = {}
    with VE.pool() as P:
        for mu in GRID:
            rows = VE.evaluate(['PARENT'], 'pi', mu, s, P, fr={})
            S = VE.summarize(rows, 'PARENT')
            steps = np.array([r['steps'] for r in rows])
            S['steps_median'] = float(np.median(steps))
            S['share_ge4_steps'] = float(np.mean(steps >= 4))
            table[mu] = S
            print(f"mu {mu:.2f}: slide {S['slide_rate']:.1f} mm/s, steps median {S['steps_median']:.0f} (>=4: {S['share_ge4_steps']:.2f}), "
                  f"clear {S['clear_mm']:.1f} mm, shuffle {S['shuffle_frac']:.2f}, travel {1000 * S['travel_m']:.0f} mm, stops {S['stopped']:.2f}, "
                  f"return ok {S['ret_success']:.2f}, walk_score {S['walk_score']:.2f}", flush=True)
    ref = table[MU_REF]
    cand = [mu for mu in GRID if table[mu]['steps_median'] >= 4 and table[mu]['share_ge4_steps'] >= 0.5
            and table[mu]['slide_rate'] >= SLIP_FACTOR * ref['slide_rate']]
    if cand:
        A = min(cand)
        why = f'lowest level with median clean steps >= 4, >= 50 % of episodes with >= 4 steps and slide rate >= {SLIP_FACTOR} x the reference'
    else:
        stepping = [mu for mu in GRID if table[mu]['steps_median'] >= 4 and table[mu]['share_ge4_steps'] >= 0.5]
        A = min(stepping)
        why = f'NO level reached {SLIP_FACTOR} x slip while stepping; fallback = lowest level that still steps (reported as a deviation)'
    B = round(round(((A + MU_REF) / 2) / 0.05) * 0.05, 2)
    e1, e2 = round((A + B) / 2, 3), round((B + MU_REF) / 2, 3)
    frozen = {'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'rule': __doc__.split('3. Rule')[1].strip(), 'mu_ref': MU_REF,
              'A': {'kind': 'fixed', 'mu': A, 'why': why}, 'B': {'kind': 'fixed', 'mu': B, 'why': 'midway between A and MU_REF, rounded to 0.05'},
              'C': {'kind': 'bands', 'bands': [[A, e1], [e1, e2], [e2, 1.2]], 'band_names': ['low', 'medium', 'normal/high'],
                    'why': 'one band per episode in strict rotation (offset by worker rank), mu uniform inside the band, own RNG stream'},
              'common_to_all_branches': 'torsional / rolling friction (inactive at condim 3), contact softness, actuators, masses, every other '
                                        'randomization: unchanged V06-A2 settings',
              'model': model, 'probe': {'seeds': [s[0], s[-1]], 'placements': [p for p, _ in CM.EVAL_PLACEMENTS], 'profile': 'pi',
                                        'table': {str(k): v for k, v in table.items()}}, 'minutes': (time.time() - t0) / 60}
    if B not in table:
        with VE.pool() as P:
            rows = VE.evaluate(['PARENT'], 'pi', B, s, P, fr={})
            S = VE.summarize(rows, 'PARENT')
            steps = np.array([r['steps'] for r in rows])
            S['steps_median'], S['share_ge4_steps'] = float(np.median(steps)), float(np.mean(steps >= 4))
            frozen['probe']['table'][str(B)] = S
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(frozen, indent=1, default=float) + '\n')
    L = ['# V8 friction probe: frozen parent V06-A2 400K, Pi floor profile, 24 matched episodes per level', '',
         f"Frozen {frozen['frozen_at']}: **A = {A}**, **B = {B}**, **C = bands {frozen['C']['bands']}** (reference grip {MU_REF}).", '',
         f"A: {why}.", '', '| mu | slide rate [mm/s] | x ref | clean steps (median) | >= 4 steps | clearance [mm] | shuffled swings | travel [mm] | stops | return ok | walk score |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for k in sorted(frozen['probe']['table'], key=lambda x: -float(x)):
        S = frozen['probe']['table'][k]
        L.append(f"| {float(k):.2f} | {S['slide_rate']:.1f} | {S['slide_rate'] / ref['slide_rate']:.1f} | {S['steps_median']:.0f} | {S['share_ge4_steps']:.2f} | "
                 f"{S['clear_mm']:.1f} | {S['shuffle_frac']:.2f} | {1000 * S['travel_m']:.0f} | {S['stopped']:.2f} | {S['ret_success']:.2f} | {S['walk_score']:.2f} |")
    L += ['', f"Model: {json.dumps(model['geoms'])}", f"Effective contact friction over 200 parent resets: {model['effective_mu_min_mean_max']} "
          f"(drawn {model['drawn_scale_min_mean_max']}, max |effective - drawn| {model['effective_equals_drawn_max_abs_diff']:.2e})."]
    out.with_suffix('.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
