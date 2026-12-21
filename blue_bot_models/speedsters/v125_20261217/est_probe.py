"""SIM ONLY: self-pace estimator vs true speed, and the plan, per checkpoint (deterministic policy, eval seeds)."""
import sys, json, math
from pathlib import Path
import numpy as np
H = Path('/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/speedsters/v125_20261217')
sys.path.insert(0, str(H))
import imit125 as J, speed, common132, common13  # noqa
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
for stem in sys.argv[1:]:
    m = PPO.load(stem + '.zip', device='cpu', custom_objects={'learning_rate': 1e-4, 'lr_schedule': lambda _: 1e-4, 'clip_range': lambda _: 0.2})
    vn = VecNormalize.load(stem + '_vecnormalize.pkl', DummyVecEnv([J.make_env(0, 1)])); vn.training = False
    st = json.loads(Path(stem + '_state.json').read_text())
    run = Path(stem).parent.parent.name
    import cfg_hist
    lead = cfg_hist.cfg_at(run, st['steps'])['gov_lead'] if run.startswith('v125') else 0.06
    rows = []
    for k in range(8):
        seed = 12_000_000 + 101 * k
        mon = J.make_env(0, seed, v_top=float(st['v_top']))(); e = mon.env
        e.set_cfg({'p_ramp': 1.0, 'p_weak_r': 0.0, 'pace': 'self', 'p_pace_time': 0.0, 'gov_lead': lead})
        obs, _ = mon.reset(seed=seed); done = False; t = 0
        while not done:
            a, _ = m.predict(vn.normalize_obs(obs[None])[0], deterministic=True)
            obs, r, te, tr, info = mon.step(a); done = te or tr; t += 1
            if t * e.dt >= 4.0:
                rows.append((e.stats['v_ema'], e.pace['v_est'], e.v_sched(), e.v_tgt))
    R = np.array(rows)
    print(f"{Path(stem).name:>22} lead {lead:.2f} | t>=4s: true {R[:,0].mean():.3f}  est {R[:,1].mean():.3f}  bias {np.mean(R[:,1]-R[:,0]):+.3f}  plan {R[:,2].mean():.3f}  v_tgt {R[:,3].mean():.3f}  plan-true {np.mean(R[:,2]-R[:,0]):+.3f}  n {len(R)}")
