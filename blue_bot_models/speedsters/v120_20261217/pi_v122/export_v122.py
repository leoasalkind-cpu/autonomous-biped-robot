#!/usr/bin/env python3
"""Export a V122 checkpoint as a Pi 'table walker' (MAC ONLY; nothing is sent to the Pi), 12-17.
    export_v122.py [--ckpt v122_52000k] [--phase0 P]
-> pi_v122/pi/artifacts/walkers/v122_run_<n>k/
     actor.npz       NumpyActor format (bluebot_deploy/actor.py): the SB3 actor (ELU 256-128-64 + head), input columns cut to the 106
                     actor observations (the 31 privileged ones are masked to 0 by the trained ActorMask), VecNormalize mean / var
                     / clip, mirror maps (the policy's own buffers)
     run_table.json  teacher A7 joint table (controller joint order), period 0.7 s, lead 80 ms, knee limit 85 deg (as trained), the
                     user's measured knee bend minus 3 deg (knee_limits_20261217_110626.json), command 0.05 m/s as a step (as trained),
                     phase0 (the start phase), actor sha256
     deploy_config.json  the shared deploy_config (copied from the installed V113 w1 bundle, so the launcher's equality check passes)
                     with this walker's identity fields"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V120 = HERE.parent
SP = V120.parent
sys.path.insert(0, str(V120))
sys.path.insert(0, str(SP))
os.environ.setdefault('V120_EXPERT', str(V120 / 'results' / 'expert_v120_A7_run_45cms.json'))
os.environ.setdefault('V120_KNEE_HI_DEG', '85')
os.environ.setdefault('V120_J_SOFT_DEG', '6.0')
SHARED_CFG = SP / 'v111_20261216' / 'pi_install' / 'v19_sess_v113_w1_g0_81200k' / 'v19_sess_v113_w1_g0_81200k' / 'deploy_config.json'
KNEE_REC = Path.home() / 'Desktop' / 'BlueBot_knee_limits_20261217' / 'knee_limits_20261217_110626.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='v122_52000k')
    ap.add_argument('--phase0', type=float, default=None, help='start phase (default: results/v122_phase0_sweep.json best)')
    a = ap.parse_args()
    import imit120 as I
    import student_video_v120 as SV
    stem = V120 / 'runs' / 'v122' / 'checkpoints' / a.ckpt
    m, vn, st = SV.load_policy(str(stem))
    pol = m.policy
    env = I.make_env(0, 1, rsi=False)().env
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
    from blue_bot_rl.v2.env_v2 import mirror_maps_v2
    p2, s2, ap2, as2 = mirror_maps_v2(env)
    assert list(p2[:A]) == list(perm[:A]) and np.allclose(s2[:A], sign[:A]), 'policy mirror buffers differ from mirror_maps_v2'
    name = f"v122_run_{a.ckpt.split('_')[-1]}"
    out = HERE / 'pi' / 'artifacts' / 'walkers' / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    np.savez(out / 'actor.npz', **w, obs_mean=vn.obs_rms.mean[:A], obs_var=vn.obs_rms.var[:A], clip_obs=np.array(vn.clip_obs),
             epsilon=np.array(vn.epsilon), obs_perm=perm[:A], obs_sign=sign[:A], act_perm=pol.act_perm.numpy().astype(np.int64),
             act_sign=pol.act_sign.numpy().astype(np.float64), mirror=np.array(bool(pol.mirror)), n_layers=np.array(len(lin)))
    actor_sha = hashlib.sha256((out / 'actor.npz').read_bytes()).hexdigest()
    X = json.loads(Path(os.environ['V120_EXPERT']).read_text())
    rec = json.loads(KNEE_REC.read_text())
    perm_deg = {s: float(rec['knees'][s]['proposal']['proposed_usable_bend_deg']) for s in ('left', 'right')}
    ph0 = a.phase0
    sweep = V120 / 'results' / 'v122_phase0_sweep.json'
    if ph0 is None:
        ph0 = float(json.loads(sweep.read_text())['best_phase0']) if sweep.exists() else 0.0
    T = {'name': name, 'source': {'checkpoint': str(stem), 'teacher': X['name'], 'teacher_file': os.environ['V120_EXPERT'],
                                  'env': 'imit120.RunImitEnv (BlueBotRobustEnv + dual_env bus A), V120_KNEE_HI_DEG 85'},
         'q': np.asarray(X['q'], float).tolist(), 'period_s': float(X['period_s']), 'lead_s': float(I.REF_LEAD_S),
         'knee_hi_deg': float(os.environ['V120_KNEE_HI_DEG']), 'knee_permitted_deg': perm_deg,
         'knee_measurement': {'file': KNEE_REC.name, 'recorded_bend_deg': {s: rec['knees'][s]['latest_recording']['endpoint']['deg'] for s in ('left', 'right')},
                              'margin_deg': 3.0},
         'command_mps': float(I.CMD), 'command_step': True, 'phase0': float(ph0), 'actor_sha256': actor_sha,
         'ref_amp_obs': float(env.ref_amp),
         'trained_speed_target_mps': float(st.get('v_tgt', X['speed_mps'])), 'trained_gyro_stop_rad_s': st.get('gyro')}
    (out / 'run_table.json').write_text(json.dumps(T))
    cfg = json.loads(SHARED_CFG.read_text())
    cfg.update({'source_run': str(stem), 'model_file': a.ckpt + '.zip', 'model_sha256': hashlib.sha256(Path(str(stem) + '.zip').read_bytes()).hexdigest(),
                'vecnormalize_sha256': hashlib.sha256(Path(str(stem) + '_vecnormalize.pkl').read_bytes()).hexdigest(),
                'walker': name, 'selection': 'V122 run imitation of teacher A7 (user 12-17: floor test of 52000k)'})
    for k in ('walk_model_sha256', 'stop_model_sha256', 'session_walker', 'composite'):
        cfg.pop(k, None)
    (out / 'deploy_config.json').write_text(json.dumps(cfg, indent=1))
    print(json.dumps({'walker': name, 'dir': str(out), 'actor_sha256': actor_sha, 'phase0': ph0, 'knee_permitted_deg': perm_deg,
                      'n_layers': len(lin), 'obs_dim': A}, indent=1))


if __name__ == '__main__':
    main()
