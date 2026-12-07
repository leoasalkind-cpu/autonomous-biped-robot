#!/usr/bin/env python3
"""V12 preflight (SIMULATION ONLY). Writes <out>/preflight.json + feasibility.json; exit 1 on any FAIL.

    .venv/bin/python experiments/walk_v12/v12/preflight12.py --out experiments/walk_v12/results/preflight [--quick]

1 identity + parity: parent / comparator / V9-B zip sha256 = the frozen hashes; V12Env with the swing lift at 0 reproduces V11Env bit for bit
  (qpos and actions, 500 ticks, CHECK seed); with a lift the targets change only for the swinging leg.
2 scorer scenarios (synthetic gait states, V11 generator): under the V12 alignment scorer every failure mode loses to clean stepping
  (inward collapse, outward splay, a wide stance that masks leg lean, narrow V landings, low clearance, kick-then-drag, marching, sliding,
  shuffling, hopping, lunging); normal torso sway (weight transfer) costs < 3 %; slow clean steps beat fast sliding. Reports the actual leg
  angles (deg vs calibrated neutral, common / differential) and widths (x standing width) of every scenario, under V11 and V12 alignment.
3 feasibility (reference gait, joint correction bounds, servo speed 5.8 rad/s, joint limits): static reach (reference + lift + composite
  +-0.25 rad authority, joint limits), servo-speed-limited free-air reach of reference + lift, and the dynamic test (untrained parent, and the
  reference with zero correction, each with lift L; FEAS seeds x 2 placements x low / normal grips, 10 s): stops, stop kinds, per-foot
  clearance, milestone hit rates, alternating loaded forward landings. Decides ff(H) and the curriculum ceiling (config12 feasibility rule).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common12 as C12  # noqa: E402
import eval12 as E12  # noqa: E402

RES = []


def report(n, name, ok, detail):
    RES.append({'check': n, 'name': name, 'ok': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {n} {name}", flush=True)


# ---------------------------------------------------------------- 1
def check_identity(cfg):
    from stable_baselines3 import PPO
    from env_v11 import V11Env
    from env_v12 import V12Env
    hs = {'parent': (C12.sha(str(C12.parent_stem(cfg)) + '.zip'), cfg['parent']['zip_sha256'])}
    for k, v in cfg['controls'].items():
        hs[k] = (C12.sha(str(C12.PKG / v['stem']) + '.zip'), v['zip_sha256'])
    ok = all(a == b for a, b in hs.values())
    pol = PPO.load(str(C12.parent_stem(cfg)) + '.zip', device='cpu')
    c11 = C12.C11.load_config(C12.PKG / 'experiments/walk_v11/runs/p_v9b_6500k/config_used.json')

    def roll(env, n=500):
        env.set_eval('v7_cad', C12.EVAL_KG, 'pi', 0.62)
        obs, _ = env.reset(seed=cfg['eval']['seeds']['CHECK'])
        Q, A, T = [], [], []
        for _ in range(n):
            a = pol.predict(obs[None], deterministic=True)[0][0]
            A.append(a)
            obs, _, te, tr, _ = env.step(a)
            Q.append(env.env.data.qpos.copy())
            T.append(np.asarray(env.env.episode.target_buf[-1]).copy())
            if te or tr:
                break
        return np.array(Q), np.array(A), np.array(T)
    e11 = V11Env(C12.C11.cfg_d_for(C12.parent_stem(cfg), 'C1', c11, clear_target=0.025))
    C12.push_state(e11)
    e12 = V12Env(C12.cfg_d_for(cfg, 'AC', 0.025, 0.0))
    C12.push_state(e12)
    q1, a1, _ = roll(e11)
    q2, a2, _ = roll(e12)
    n = min(len(q1), len(q2))
    par = {'ticks': [len(q1), len(q2)], 'max_qpos_diff': float(np.abs(q1[:n] - q2[:n]).max()), 'max_action_diff': float(np.abs(a1[:n] - a2[:n]).max())}
    ok &= par['max_qpos_diff'] == 0.0 and par['max_action_diff'] == 0.0 and len(q1) == len(q2)
    report(1, 'identity of parent / comparators; V12Env (lift 0) == V11Env bit for bit', ok, {'sha256 (got, frozen)': hs, 'parity': par})
    return ok


# ---------------------------------------------------------------- 2
def lean_states(states, hip_shift=0.0, cm_dev=None):
    """hip_shift (m): both hips moved OUTWARD (+) / inward (-) by this amount on every tick (feet unchanged): legs lean inward / outward."""
    out = []
    for st in states:
        s = dict(st)
        h = np.array(st['hip3'], float).copy()
        yaw = float(st['yaw'])
        bl = np.array([-math.sin(yaw), math.cos(yaw)])
        h[0, :2] += hip_shift * bl
        h[1, :2] -= hip_shift * bl
        s['hip3'] = h
        out.append(s)
    return out


def check_scenarios(cfg):
    import v11_preflight as P11
    from reward12 import R12
    from reward11 import frontal_angle
    PER = P11.PERIOD
    slow = dict(pace=0.016 / (PER / 2), gap=0.016, lift=0.025)
    base = P11.synth(**slow)
    scen = {
        'clean slow alternating steps (25 mm, W0 width, neutral legs)': (base, False),
        'same + normal side-to-side weight transfer (20 mm torso sway)': (P11.synth(**dict(slow, sway=0.020)), False),
        'inward leg collapse (hips 25 mm wider than neutral, feet unchanged)': (lean_states(base, +0.025), False),
        'outward leg splay (hips 25 mm narrower than neutral, feet unchanged)': (lean_states(base, -0.025), False),
        'wide stance masking leg lean (1.12 x W0 feet + hips 15 mm in: splayed legs)': (lean_states(P11.synth(**dict(slow, width_frac=1.12)), -0.015), False),
        'very wide stance (1.5 x W0)': (P11.synth(**dict(slow, width_frac=1.5)), False),
        'narrow V landings (0.6 x W0; the V11 parents)': (P11.synth(**dict(slow, width_frac=0.6)), False),
        'low clearance (12 mm), otherwise clean': (P11.synth(**dict(slow, lift=0.012)), False),
        'brief 30 mm kick then toe drag': (P11.synth(**dict(slow, lift=0.030, kick_then_drag=True)), False),
        'faster sliding forward on planted feet': (P11.synth(kind='skate', pace=0.05), False),
        'high marching in place (60 mm)': (P11.synth(kind='march', lift=0.060), False),
        'sideways shuffle (2 mm lifts)': (P11.synth(kind='shuffle', drift_v=0.010), False),
        'hopping stance foot (8 mm)': (P11.synth(**dict(slow, stance_hop=0.008)), False),
        'lunge into a stop at 1.6 s': (P11.synth(kind='lunge', stop_t=1.6), True),
    }
    res, ok, why = {}, True, []
    for align in ('v11', 'v12'):
        arm = 'CL' if align == 'v11' else 'AC'
        blk = C12.v12_block(cfg, arm, 0.025)
        d = {}
        for name, (states, stopped) in scen.items():
            r = R12(blk)
            s0 = dict(states[0])
            s0.update({'t': 0.0, 'yaw': 0.0, 'sole_z': np.zeros(2), 'soles_xy': np.array([[0.0, 0.129 / 2], [0.0, -0.129 / 2]]), 'torso_xy': np.zeros(2)})
            if name.startswith(('inward', 'outward', 'wide stance masking')):          # neutral = the UNSHIFTED crouch (calibrated)
                s0['hip3'] = base[0]['hip3']
            r.reset(s0)
            rew = []
            for st in states:
                p = r.tick(st)
                rew.append(p['tick'] + p['event'])
            if stopped:
                r.finish()
                rew[-1] += blk['terminal']['stop_penalty'] + r.stop_charge()
            else:
                rew[-1] += r.finish() + blk['terminal']['ret_ok']
            sm = r.summary()
            LB = [t for t in r.tds if t['alt'] and t['max_load'] >= 0.5]
            ang = [frontal_angle(states[len(states) // 2]['hip3'], states[len(states) // 2]['sole3'], 0.0, f) for f in (0, 1)]
            d[name] = {'total': round(float(sum(rew)), 1), 'pen': {k: round(v, 1) for k, v in r.pen.items()},
                       'touchdown_lean_dev_deg_L_R': [round(float(np.median([t.get('lean_dev_deg', np.nan) for t in LB if t['foot'] == f])), 1) if LB else None for f in (0, 1)],
                       'width_x_W0': round(float(np.median([t.get('width_ratio', np.nan) for t in LB])), 2) if LB else None,
                       'cm_lean_mean_deg': round(sm['cm_lean_mean_deg'], 1), 'dm_lean_absmean_deg': round(sm['dm_lean_absmean_deg'], 1),
                       'frontal_deg_mid_walk_L_R': [round(x, 1) for x in ang]}
        res[align] = d
    d = res['v12']
    clean = d['clean slow alternating steps (25 mm, W0 width, neutral legs)']['total']
    for name in scen:
        if name.startswith(('clean', 'same + normal')):
            continue
        if d[name]['total'] >= clean:
            ok = False
            why.append(f'V12: {name} {d[name]["total"]} >= clean {clean}')
    sway = d['same + normal side-to-side weight transfer (20 mm torso sway)']['total']
    if sway < 0.97 * clean:
        ok = False
        why.append(f'V12: sway {sway} < 0.97 x clean {clean}')
    for name in ('inward leg collapse (hips 25 mm wider than neutral, feet unchanged)', 'outward leg splay (hips 25 mm narrower than neutral, feet unchanged)',
                 'wide stance masking leg lean (1.12 x W0 feet + hips 15 mm in: splayed legs)'):
        if not res['v12'][name]['pen']['cm'] + res['v12'][name]['pen']['lean'] < res['v11'][name]['pen']['lean'] - 1.0:
            ok = False
            why.append(f'{name}: V12 alignment does not charge it more than V11')
    report(2, 'scorer scenarios (V12 alignment): clean slow steps beat every failure mode; weight transfer free; collapse / splay / masked lean charged', ok,
           {'why': why, 'scenarios': res})
    return ok


# ---------------------------------------------------------------- 3
def check_feasibility(cfg, out, quick, workers):
    import mujoco
    import v11_preflight as P11
    from env_v12 import V12Env
    F = cfg['feasibility']
    grid = [x / 1000 for x in cfg['swing_ff']['grid_mm']]
    env = V12Env(C12.cfg_d_for(cfg, 'AC', 0.025, 0.0))
    C12.push_state(env)
    e = env.env
    kin, servo = {}, {}
    m, d = e.model, mujoco.MjData(e.model)
    T = e.reference.p
    for L in grid:
        env.ff_m, env.ff_gain, env._in_act = L, 1.0, True
        k = P11.kinematic(env)
        kin[f'{1000 * L:.0f}'] = {f: {'reference_plus_lift': k[f]['reference']['clear_mm'], 'with_authority': k[f]['composite +-0.25 rad']['clear_mm'],
                                      'joint_limits_only': k[f]['joint limits only (any target inside the joint range)']['clear_mm']} for f in C12.FOOT}
        dt = e.dt / 10
        q = e.reference.targets(0.0, speed=0.025, t=10.0, amplitude=1.0)
        pk = {0: 0.0, 1: 0.0}
        for i in range(int(2 * T.period / dt)):
            ph = (i * dt / T.period) % 1.0
            tq = e.reference.targets(ph, speed=0.025, t=10.0, amplitude=1.0)
            q = q + np.clip(tq - q, -e.servo.speed * dt, e.servo.speed * dt)
            for f in (0, 1):
                if e.reference.swing_u(ph, f) is not None:
                    pk[f] = max(pk[f], P11._clear(e, m, d, np.clip(q, e.joint_lo, e.joint_hi), f))
        servo[f'{1000 * L:.0f}'] = {C12.FOOT[f]: round(1000 * pk[f], 1) for f in (0, 1)}
        env._in_act = False
    z = str(C12.parent_stem(cfg)) + '.zip'
    pols = {}
    for L in grid:
        pols[f'parent+lift{1000 * L:.0f}'] = (z, L)
        pols[f'reference+lift{1000 * L:.0f}'] = (None, L)
    P = E12.pool(workers)
    rows = []
    for g in ('low', 'normal'):
        rows += E12.evaluate(pols, g, E12.seeds(cfg, 'FEAS', 2 if quick else F['seeds']), P, 0.025, 10.0, cfg)
    P.close()
    dyn = {}
    for n in pols:
        s = E12.summarize(rows, n)
        dyn[n] = {k: (round(s[k], 3) if isinstance(s[k], float) else s[k]) for k in ('n', 'stopped', 'stops', 'travel_m', 'clear_med_mm_L', 'clear_med_mm_R', 'weak_hit20',
                                                                                  'weak_hit25', 'weak_hit35', 'weak_hit50', 'bilateral', 'weak_fwd_landing', 'weak_toe_share',
                                                                                  'slip_rate', 'ff_peak_deg')}
    base = dyn['parent+lift0']
    mil = {}
    for H in cfg['curriculum']['milestones_m']:
        choice, tried = None, []
        for L in grid:
            k = kin[f'{1000 * L:.0f}']
            kin_ok = min(k['L']['with_authority'], k['R']['with_authority']) >= 1000 * H + F['kin_margin_mm']
            dd = dyn[f'parent+lift{1000 * L:.0f}']
            weak_med = min(dd['clear_med_mm_L'], dd['clear_med_mm_R'])
            dyn_ok = (dd['stopped'] <= base['stopped'] + F['max_stop_increase'] + 1e-9 and dd['bilateral'] >= F['min_bilateral']
                      and weak_med >= F['min_weak_med_frac'] * 1000 * H)
            tried.append({'lift_mm': round(1000 * L), 'kinematic_reach_mm_L_R': [k['L']['with_authority'], k['R']['with_authority']], 'kin_ok': kin_ok,
                          'untrained_stops': dd['stopped'], 'bilateral': dd['bilateral'], 'weak_med_mm': round(weak_med, 1), 'dyn_ok': dyn_ok})
            if kin_ok and dyn_ok:
                choice = L
                break
        mil[f'{1000 * H:.0f}'] = {'feasible': choice is not None, 'ff_mm': None if choice is None else round(1000 * choice), 'tried': tried}
    maxreach = max(min(v['L']['with_authority'], v['R']['with_authority']) for v in kin.values())
    diag = (f'kinematic ceiling with the swing lift + the policy authority: {maxreach:.1f} mm (the swing knee reaches its {math.degrees(float(e.joint_hi[2])):.1f} deg limit '
            f'along the reference IK; more lift does not raise the foot further); servo-speed-limited free-air reach of reference + lift saturates at '
            f'{max(min(v.values()) for v in servo.values()):.1f} mm; the untrained parent trips the hardware-protection stop (impact / loaded overspeed) '
            f"at {dyn['parent+lift20']['stopped']:.2f} of episodes with a 20 mm lift.")
    feas = {'built': time.strftime('%Y-%m-%dT%H:%M:%S'), 'rule': F, 'kinematic_mm': kin, 'servo_free_air_mm': servo, 'dynamic_10s': dyn, 'milestones': mil,
            'ladder_mm': [k for k, v in mil.items() if v['feasible']], 'diagnosis': diag,
            'alternating_loaded_forward_landings_demonstrated': {'policy': 'parent (no lift)', 'bilateral': base['bilateral'], 'weak_fwd_landing': base['weak_fwd_landing'],
                                                                 'stops': base['stopped']},
            'servo_speed_rad_s': [float(x) for x in e.servo.speed], 'joint_lo_deg': [round(math.degrees(float(x)), 1) for x in e.joint_lo],
            'joint_hi_deg': [round(math.degrees(float(x)), 1) for x in e.joint_hi], 'swing_s': T.swing_frac * T.period, 'reference_lift_mm': 1000 * T.lift_m}
    ladder = []
    for H in cfg['curriculum']['milestones_m']:
        if not mil[f'{1000 * H:.0f}']['feasible']:
            break
        ladder.append(H)
    feas['ladder_trained_mm'] = [round(1000 * H) for H in ladder]
    (Path(out) / 'feasibility.json').write_text(json.dumps(feas, indent=1, default=float) + '\n')
    ok = len(ladder) >= 1 and base['bilateral'] >= F['min_bilateral']
    report(3, f"feasibility: trained ladder {feas['ladder_trained_mm']} mm (lift {[mil[f'{1000 * H:.0f}']['ff_mm'] for H in ladder]} mm); {diag}", ok,
           {'milestones': mil, 'kinematic_mm': kin, 'servo_free_air_mm': servo})
    return ok, feas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--config', default=str(C12.CONFIG))
    ap.add_argument('--skip-feasibility', action='store_true')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = C12.load_config(a.config)
    t0 = time.time()
    check_identity(cfg)
    check_scenarios(cfg)
    if not a.skip_feasibility:
        check_feasibility(cfg, out, a.quick, a.workers)
    ok = all(r['ok'] for r in RES)
    (out / 'preflight.json').write_text(json.dumps({'ok': ok, 'minutes': round((time.time() - t0) / 60, 1), 'checks': RES}, indent=1, default=float) + '\n')
    print(f"PREFLIGHT {'PASSED' if ok else 'FAILED'} ({(time.time() - t0) / 60:.1f} min) -> {out}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
