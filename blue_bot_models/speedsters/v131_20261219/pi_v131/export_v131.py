#!/usr/bin/env python3
"""Export a V131 checkpoint as a Pi 'family walker' (MAC ONLY; nothing is sent to the Pi), 12-20 05:20.
= ../../v130_20261219/pi_v130/export_v130.py on imit131 (V130 env + soft-floor band + the three strategy rewards; actor observation
unchanged, 106 inputs, so the Pi side is the V124 launcher as before) and V131's cfg_hist.py (searches v131, v130, v127, v125, v124 logs;
replays the 02:25 reload rug_p 0.6 -> 0.4, fric_mu_range [0.9, 2.2] -> [0.9, 2.0] to the checkpoint's own step).
run_family.json 'source' adds the trained soft-floor band and strategy weights (information only; the Pi does not use them).
    export_v131.py runs/v131_<arm>/checkpoints/v131_<arm>_<k>k [more stems ...]      (run from speedsters/v131_20261219)
V130 docstring:
= speedsters/v125_20261217/pi_v126/export_v126.py with these changes:
  * the env is imit127 (= imit125 + disturbances push / trip / slip / sag + a per-episode friction band; the actor observation is
    unchanged, 106 inputs), so the Pi side is unchanged: the V124 launcher ppo_run_v124.py + bluebot_deploy/family_ref.py + speed_gov.py;
  * the training settings come from V127's cfg_hist.py (loaded by file path: imit127 puts v125_20261217 first on sys.path, whose
    cfg_hist does not search the V127 logs), replayed to the checkpoint's own step (reviews hot-reloaded pert_p, pert_gap, lvl_*, k_tilt);
  * run_family.json 'source' records the trained friction band and the disturbance settings (information only; the Pi does not use them).
    export_v130.py runs/v130_a/checkpoints/v130_a_<k>k [more stems ...]      (run from speedsters/v130_20261219)
-> pi_v130/pi/artifacts/walkers/<stem name>/  actor.npz, run_family.json, deploy_config.json (formats exactly as V124 / V126)"""
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V131 = HERE.parent
SP = V131.parent
V130 = SP / 'v130_20261219'
V127 = SP / 'v127_20261218'
V125 = SP / 'v125_20261217'
V124 = SP / 'v124_20261217'
V120 = SP / 'v120_20261217'
for p in (SP, V120, V124, V125, V127, V130, V131):
    sys.path.insert(0, str(p))
SHARED_CFG = SP / 'v111_20261216' / 'pi_install' / 'v19_sess_v113_w1_g0_81200k' / 'v19_sess_v113_w1_g0_81200k' / 'deploy_config.json'
KNEE_REC = Path.home() / 'Desktop' / 'BlueBot_knee_limits_20261217' / 'knee_limits_20261217_110626.json'
ACCEL_DEFAULT = 0.10
PERT_KEYS = ('pert_p', 'pert_mix', 'pert_t0', 'pert_gap', 'push_v', 'push_w', 'trip_bw', 'trip_s', 'slip_drop', 'slip_s', 'sag_drop', 'sag_s',
             'lvl0', 'lvl_down', 'lvl_up', 'rec_s', 'rec_imit')
RUG_KEYS = ('rug_p', 'rug_lvl0', 'rug_lvl_max', 'rug_up', 'rug_down', 'rug_solref', 'rug_solimp', 'rug_margin')
STRAT_KEYS = ('k_cap', 'cap_fwd_lo', 'cap_fwd_hi', 'cap_lat_in', 'cap_max', 'k_edge', 'edge_max', 'k_warn', 'k_rate', 'rate_sc', 'k_acc',
              'acc_sc', 'smooth_max')


def load_cfg_hist():
    sp_ = importlib.util.spec_from_file_location('cfg_hist_v131', V131 / 'cfg_hist.py')
    m = importlib.util.module_from_spec(sp_)
    sp_.loader.exec_module(m)
    return m


def export(stem):
    import imit131 as J
    import imit120 as I
    cfg_hist = load_cfg_hist()
    import speed  # noqa: F401
    import common132  # noqa: F401
    import common13  # noqa: F401
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_v2 import mirror_maps_v2
    stem = Path(stem).resolve()
    run = stem.parent.parent
    m = PPO.load(str(stem) + '.zip', device='cpu', custom_objects={'learning_rate': 1e-4, 'lr_schedule': lambda _: 1e-4, 'clip_range': lambda _: 0.2})
    vn = VecNormalize.load(str(stem) + '_vecnormalize.pkl', DummyVecEnv([J.make_env(0, 1)]))
    st = json.loads(Path(str(stem) + '_state.json').read_text())
    pol = m.policy
    env = J.make_env(0, 1)().env
    A = env.actor_obs_dim
    mask = pol.pi_features_extractor.mask.numpy()
    assert A == 106 and np.all(mask[:A] == 1) and np.all(mask[A:] == 0), 'actor mask is not the first 106 inputs'
    lin = [x for x in pol.mlp_extractor.policy_net if hasattr(x, 'weight')] + [pol.action_net]
    w = {}
    for i, layer in enumerate(lin):
        W = layer.weight.detach().numpy().astype(np.float64)
        w[f'W{i}'] = W[:, :A] if i == 0 else W
        w[f'b{i}'] = layer.bias.detach().numpy().astype(np.float64)
    perm = pol.obs_perm.numpy().astype(np.int64)
    sign = pol.obs_sign.numpy().astype(np.float64)
    assert np.all(perm[:A] < A), 'mirror map mixes actor and privileged inputs'
    p2, s2, _, _ = mirror_maps_v2(env)
    assert list(p2[:A]) == list(perm[:A]) and np.allclose(s2[:A], sign[:A]), 'policy mirror buffers differ from mirror_maps_v2'
    name = stem.name
    out = HERE / 'pi' / 'artifacts' / 'walkers' / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    np.savez(out / 'actor.npz', **w, obs_mean=vn.obs_rms.mean[:A], obs_var=vn.obs_rms.var[:A], clip_obs=np.array(vn.clip_obs),
             epsilon=np.array(vn.epsilon), obs_perm=perm[:A], obs_sign=sign[:A], act_perm=pol.act_perm.numpy().astype(np.int64),
             act_sign=pol.act_sign.numpy().astype(np.float64), mirror=np.array(bool(pol.mirror)), n_layers=np.array(len(lin)))
    actor_sha = hashlib.sha256((out / 'actor.npz').read_bytes()).hexdigest()
    c = dict(J.CFG)
    steps = cfg_hist.steps_of(stem)
    c.update(cfg_hist.cfg_at(run.name, steps))                           # the settings THIS checkpoint was trained with (not the run's latest)
    assert int(steps) == int(st['steps']), (steps, st['steps'])
    trained_pace = 'self' if c.get('pace') == 'self' else 'time'
    band = c.get('fric_mu_range')
    fam = env.fam
    rec = json.loads(KNEE_REC.read_text())
    perm_deg = {s: float(rec['knees'][s]['proposal']['proposed_usable_bend_deg']) for s in ('left', 'right')}
    F = {'name': name, 'source': {'checkpoint': str(stem), 'run': run.name, 'steps': st.get('steps'), 'family_file': str(J.FAMILY),
                                  'env': 'imit131 = imit130 (V127 disturbances, adaptive level, recovery window, friction band, exploration) + soft-floor band '
                                         '(rug_p, adaptive rug level: solref / solimp width / ground margin) + V131 strategy reward (steps = capture-point band, '
                                         'calm = near-fall barrier + near-miss cost, smooth = target-rate / joint-acceleration cost), V120_KNEE_HI_DEG 85',
                                  'trained_rug': {k: c.get(k) for k in RUG_KEYS}, 'trained_strategy': {k: c.get(k) for k in STRAT_KEYS},
                                  'trained_fric_mu': c.get('fric_mu'), 'trained_fric_mu_range': band,
                                  'trained_pert': {k: c.get(k) for k in PERT_KEYS},
                                  'trained_cfg_from': f'cfg_hist.cfg_at({run.name!r}, {steps})',
                                  'trained_k': {k: c.get(k) for k in ('k_fall', 'k_imp', 'imp_free_bw', 'k_speed_top', 'k_flight', 'p_ramp', 'p_weak_r',
                                                                      'k_tilt', 'k_roll', 'k_w', 'k_back', 'k_up_rec', 'ppo_ent_coef', 'ppo_log_std_max')}},
         'v': fam.v.tolist(), 'duty': fam.duty.tolist(), 'T': fam.T.tolist(), 'pitch_rad': fam.pitch.tolist(), 'L': fam.L.tolist(),
         'NU': int(fam.L.shape[1]), 'NB': int(J.J.NB), 'lead_s': float(I.REF_LEAD_S), 'cmd_div': float(c['cmd_div']),
         'hold_s': float(c['hold_s']), 'blend_s': float(c['blend_s']), 'v_top_mps': float(st['v_top']),
         'pace_default': trained_pace, 'pace_trained': trained_pace + (f" ({100 * (1 - float(c.get('p_pace_time', 0))):.0f} % self, "
                                                                          f"{100 * float(c.get('p_pace_time', 0)):.0f} % timed)" if trained_pace == 'self' else ''),
         'accel_default_mps2': ACCEL_DEFAULT, 'accel_trained_mps2': list(c['accel']),
         'gov_lead': float(c['gov_lead']), 'gov_a_max': float(c['gov_a_max']), 'gov_d_max': float(c['gov_d_max']), 'est_tau': float(c['est_tau']),
         'knee_hi_deg': float(os.environ['V120_KNEE_HI_DEG']), 'knee_permitted_deg': perm_deg,
         'knee_measurement': {'file': KNEE_REC.name, 'margin_deg': 3.0}, 'phase0': 0.0, 'actor_sha256': actor_sha,
         'ref_amp_obs': float(env.ref_amp), 'trained_episode_s': float(c['ep_s'])}
    (out / 'run_family.json').write_text(json.dumps(F))
    cfg = json.loads(SHARED_CFG.read_text())
    fr = f'mu band {band[0]}-{band[1]}' if band else f'mu {c.get("fric_mu") or "0.5-1.2"}'
    cfg.update({'source_run': str(stem), 'model_file': stem.name + '.zip', 'model_sha256': hashlib.sha256(Path(str(stem) + '.zip').read_bytes()).hexdigest(),
                'vecnormalize_sha256': hashlib.sha256(Path(str(stem) + '_vecnormalize.pkl').read_bytes()).hexdigest(),
                'walker': name, 'selection': f'V131 rug walker ({run.name}, trained {fr} with soft floors in {100 * float(c.get("rug_p") or 0):.0f} % of episodes + disturbances, top {st["v_top"]} m/s, '
                                             f'pace {trained_pace}, lead {c["gov_lead"]})'})
    for k in ('walk_model_sha256', 'stop_model_sha256', 'session_walker', 'composite'):
        cfg.pop(k, None)
    (out / 'deploy_config.json').write_text(json.dumps(cfg, indent=1))
    return {'walker': name, 'actor_sha256': actor_sha[:12], 'v_top': st['v_top'], 'pace_default': trained_pace, 'gov_lead': c['gov_lead'],
            'trained_fric_mu_range': band, 'pert_p': c.get('pert_p'), 'rug_p': c.get('rug_p'), 'k_cap': c.get('k_cap'), 'k_edge': c.get('k_edge'),
            'k_rate': c.get('k_rate'), 'teachers': len(fam.v)}


if __name__ == '__main__':
    for s in sys.argv[1:]:
        print(json.dumps(export(s)))
