#!/usr/bin/env python3
"""Export a V125 / V126 checkpoint as a Pi 'family walker' (MAC ONLY; nothing is sent to the Pi), 12-18.
= speedsters/v124_20261217/pi_v124/export_v124.py with two changes:
  * the env is imit125 (= imit124 + reward terms + fixed friction; the actor observation is unchanged);
  * the speed-plan settings (gov_lead, gov_a_max, gov_d_max, est_tau) and the rest of the run settings are the ones the CHECKPOINT was
    trained with (cfg_hist.cfg_at over the training log's cfg_reload events), not the run's latest reward_cfg.json: reviews hot-reloaded
    gov_lead (v125_stable 0.06 -> 0.03 at 15.0M, v125_run60 0.06 -> 0.10 at 14.9M; V126 0.03 throughout).
  The trained floor friction (fric_mu) is recorded in run_family.json 'source' (information only; the Pi does not use it).
The Pi side is unchanged: the V124 launcher ppo_run_v124.py + bluebot_deploy/family_ref.py + speed_gov.py run these walkers.
    export_v126.py runs/v126_fric2/checkpoints/v126_fric2_final_<k>k [more stems ...]      (run from speedsters/v125_20261217)
-> pi_v126/pi/artifacts/walkers/<stem name>/
     actor.npz         NumpyActor format: the SB3 actor (input columns cut to the 106 actor observations; the 31 privileged inputs are
                       masked to 0 by the trained ActorMask), VecNormalize mean / var / clip, mirror maps (the policy's own buffers)
     run_family.json   the speed family exactly as trained (imit124.Family arrays: speeds, duty, periods, stance-normalised left-leg
                       cycles), lead 80 ms, home fade-in, speed plan (pace default: 'self' for V124c, 'time' for V124 / V124b; timed
                       ramp 0.10 m/s^2 default), governor + estimator settings, top speed = the checkpoint's curriculum top speed,
                       command input = speed / cmd_div, knee limit 85 deg + the user's measured bend - 3 deg, actor sha256
     deploy_config.json  the shared deploy_config (copied from the installed V113 w1 bundle) with this walker's identity fields"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V125 = HERE.parent
SP = V125.parent
V124 = SP / 'v124_20261217'
V120 = SP / 'v120_20261217'
sys.path.insert(0, str(V125))
sys.path.insert(0, str(V124))
sys.path.insert(0, str(V120))
sys.path.insert(0, str(SP))
SHARED_CFG = SP / 'v111_20261216' / 'pi_install' / 'v19_sess_v113_w1_g0_81200k' / 'v19_sess_v113_w1_g0_81200k' / 'deploy_config.json'
KNEE_REC = Path.home() / 'Desktop' / 'BlueBot_knee_limits_20261217' / 'knee_limits_20261217_110626.json'
ACCEL_DEFAULT = 0.10


def export(stem):
    import imit125 as J
    import imit120 as I
    import cfg_hist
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
    fam = env.fam
    rec = json.loads(KNEE_REC.read_text())
    perm_deg = {s: float(rec['knees'][s]['proposal']['proposed_usable_bend_deg']) for s in ('left', 'right')}
    F = {'name': name, 'source': {'checkpoint': str(stem), 'run': run.name, 'steps': st.get('steps'), 'family_file': str(J.FAMILY),
                                  'env': 'imit125 = imit124.RunRampEnv (imit120.RunImitEnv + family reference + speed plan) + V125 reward terms '
                                         '+ fixed friction, V120_KNEE_HI_DEG 85',
                                  'trained_fric_mu': c.get('fric_mu'), 'trained_cfg_from': f'cfg_hist.cfg_at({run.name!r}, {steps})',
                                  'trained_k': {k: c.get(k) for k in ('k_fall', 'k_imp', 'imp_free_bw', 'k_speed_top', 'k_flight', 'p_ramp', 'p_weak_r')}},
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
    cfg.update({'source_run': str(stem), 'model_file': stem.name + '.zip', 'model_sha256': hashlib.sha256(Path(str(stem) + '.zip').read_bytes()).hexdigest(),
                'vecnormalize_sha256': hashlib.sha256(Path(str(stem) + '_vecnormalize.pkl').read_bytes()).hexdigest(),
                'walker': name, 'selection': f'V126 friction family walker ({run.name}, trained mu {c.get("fric_mu") or "0.5-1.2"}, top {st["v_top"]} m/s, '
                                             f'pace {trained_pace}, lead {c["gov_lead"]})'})
    for k in ('walk_model_sha256', 'stop_model_sha256', 'session_walker', 'composite'):
        cfg.pop(k, None)
    (out / 'deploy_config.json').write_text(json.dumps(cfg, indent=1))
    return {'walker': name, 'actor_sha256': actor_sha[:12], 'v_top': st['v_top'], 'pace_default': trained_pace, 'gov_lead': c['gov_lead'],
            'trained_fric_mu': c.get('fric_mu'), 'teachers': len(fam.v),
            'speeds': [round(x, 2) for x in fam.v.tolist()], 'periods': [round(x, 2) for x in fam.T.tolist()]}


if __name__ == '__main__':
    for s in sys.argv[1:]:
        print(json.dumps(export(s)))
