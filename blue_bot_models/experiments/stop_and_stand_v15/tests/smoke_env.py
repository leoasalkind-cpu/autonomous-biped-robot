"""V15 smoke test (SIMULATION ONLY, light): parity of the expanded policy with its parent on a no-stop walk; request visibility tick;
one stop-and-hold episode with the learner at step 0 and with the scripted v1 baseline on the parent."""
import sys, json, numpy as np, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 's15'))
import common15 as C
from env_s15 import V15Env
import policy15 as P15
from stable_baselines3 import PPO
cfg = C.load_config()
stem = sys.argv[1] if len(sys.argv) > 1 else 'experiments/walk_v13/runs/v13_20261203/CL_width/checkpoints/checkpoint_4000k'
cfg_d = C.cfg_d_for(cfg, stem)
par = PPO.load(str(C.PKG / stem) + '.zip', device='cpu')
envL = V15Env(cfg_d, mode='learner'); C.push_state(envL)
new = P15.child_from_parent(par, envL)
envP = V15Env(cfg_d, mode='parent'); C.push_state(envP)
for env in (envL, envP):
    env.set_eval('v7_cad', 1.76, 'pi', 0.9); env.set_stop(None)
oL, _ = envL.reset(seed=18050000); oP, _ = envP.reset(seed=18050000)
da = 0.0
for k in range(400):
    aL = new.predict(oL[None], deterministic=True)[0][0]; aP = par.predict(oP[None], deterministic=True)[0][0]
    da = max(da, float(np.abs(aL - aP).max()))
    oL, _, tL, trL, _ = envL.step(aL); oP, _, tP, trP, _ = envP.step(aP)
    if tL or trL or tP or trP: break
print(json.dumps({'parity_no_stop': {'ticks': k + 1, 'max_action_diff': da, 'ok': da == 0.0}}))
for mode, pol in (('learner', new), ('baseline_v1', par)):
    env = V15Env(cfg_d, mode='learner' if mode == 'learner' else 'parent'); C.push_state(env)
    env.set_eval('v7_cad', 1.76, 'pi', 0.9); env.set_stop({'t_stop': 5.0, 'hold': 5.0})
    o, _ = env.reset(seed=18050001); vis = None; n = 0; t0 = time.time(); cmds = []
    while True:
        a = pol.predict(o[None], deterministic=True)[0][0]; o, r, te, tr, info = env.step(a); n += 1
        cmds.append(float(env.env.command.vec[0]))
        if vis is None and env.req_t is not None:
            vis = {'policy_sees_request_in_obs_of_tick': n, 'sim_t_s': round(float(env.env.episode.t), 3), 'req_t_s': env.req_t, 'flag_in_obs': float(o[116]) if mode == 'learner' else 'n/a (parent obs)'}
        if te or tr: break
    s = info['v9']['s15']
    print(json.dumps({mode: {'ticks': n, 'visibility': vis, 'swing_at_req': s['swing_at_req'], 'settle_s': s['settle_s'], 'travel_m': s['travel_req_to_standing_m'],
                             'steps_after': s['steps_after'], 'peak_pitch': round(s['peak_pitch_deg'], 1), 'peak_roll': round(s['peak_roll_deg'], 1),
                             'result': s['result'], 'hold': s['hold'], 'cmd_after_req_first5': [round(c, 4) for c in cmds[vis['policy_sees_request_in_obs_of_tick']:vis['policy_sees_request_in_obs_of_tick'] + 5]] if vis else None,
                             'seconds': round(time.time() - t0, 1)}}, default=float))
