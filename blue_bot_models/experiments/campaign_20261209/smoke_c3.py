import sys, json, numpy as np
sys.path.insert(0, 'experiments/campaign_20261209')
import env_c3
from c3 import BRANCHES
def main():
    from stable_baselines3 import PPO
    for b in BRANCHES:
        cd, _ = env_c3.cfg_for(b)
        env = env_c3.make_env(b, cd, 0, 123)()
        pol = PPO.load(str(BRANCHES[b]['parent']) + '.zip', device='cpu')
        masses = []
        for ep in range(3):
            o, _ = env.reset(seed=500 + ep)
            inner = env.env
            masses.append(round(float(inner.env.model.body_subtreemass[inner.env.root]), 4))
            for k in range(400):
                a = pol.predict(o[None], deterministic=True)[0][0]
                o, r, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            c = info.get('c3') or inner._c3_info()
            print(b, 'ep', ep, 'ticks', k + 1, 'stress', c['stress'], 'mass', round(c['mass_kg'], 4), 'conv', c['conv_pos_m'], 'cost', {x: round(y, 3) for x, y in c['cost'].items()}, 'dist', round(c['dist_m'], 3), 'stop', (info.get('v9') or {}).get('stop'))
        print(b, 'episode masses', masses)
if __name__ == '__main__':
    main()
