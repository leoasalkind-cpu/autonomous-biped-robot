#!/usr/bin/env python3
"""Verify this package on any computer.

    python tools/verify_package.py                 # checksums + NumPy reconstruction of all five controllers (needs only numpy)
    python tools/verify_package.py --sb3           # + reload the ORIGINAL SB3 checkpoints from repo/ and compare (needs env/ requirements)
    python tools/verify_package.py --sb3 --sim     # + run one simulated walk per controller from repo/ (needs mujoco etc.)
1. every file against SHA256SUMS.txt;  2. portable NumPy controllers vs the recorded SB3 actions (test_vectors.npz, 10 s of simulated walking);
3. (--sb3) SB3 + VecNormalize loaded from repo/ reproduce the same actions;  4. (--sim) the repo/ code simulates each controller (robot start,
nominal, its operating command) - on the build Mac the trajectory is identical to the recorded one; other CPUs / MuJoCo builds may diverge slowly.
"""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / 'portable'))
MODELS = ['goal_v2', 'v04a_500k', 'v05a_450k', 'v06a2_400k', 'v06b3a_300k']
OK = []


def check(name, ok, detail=''):
    OK.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sb3', action='store_true'); ap.add_argument('--sim', action='store_true'); a = ap.parse_args()
    lines = (PKG / 'SHA256SUMS.txt').read_text().split('\n')
    bad = [l.split('  ', 1)[1] for l in lines if l and sha(PKG / l.split('  ', 1)[1]) != l.split('  ', 1)[0]]
    check('checksums', not bad, f'{len([l for l in lines if l])} files' + (f'; mismatch {bad[:5]}' if bad else ''))
    from bluebot_portable import Controller
    for m in MODELS:
        z = np.load(PKG / 'portable' / m / 'test_vectors.npz')
        c = Controller(PKG / 'portable' / m)
        d = max(float(np.abs(c.act(o, t) - a_).max()) for o, t, a_ in zip(z['obs'], z['t'], z['action_sb3']))
        check(f'NumPy reconstruction {m}', d < 1e-4, f'{len(z["t"])} steps at {float(z["command_mps"]):.3f} m/s, max |action diff| {d:.2e}')
    if a.sb3 or a.sim:
        subprocess.run([sys.executable, str(PKG / 'tools' / 'relocate.py')], check=True)
        sb3_check(a.sim)
    print(f"VERIFY {'OK' if all(OK) else 'FAILED'}: {sum(OK)}/{len(OK)}")
    sys.exit(0 if all(OK) else 1)


def sb3_check(sim):
    repo = PKG / 'repo'
    V6 = repo / 'v06_stable_start'
    for p in (str(repo), str(repo / 'juan_imitation'), str(repo / 'ss10m_exp'), str(repo / 'v03_balance_juan'), str(repo / 'v04_impact_robust'),
              str(repo / 'v05_safe_acceleration'), str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(V6 / 'b3'), str(V6 / 'c')):
        sys.path.insert(0, p)
    import v06_common as C, v06_startup as S, b_common as B
    from blue_bot_rl.v2 import gait_lab as G
    man = json.loads((PKG / 'MANIFEST.json').read_text())

    class Clock:
        t = 0.0
    for m in MODELS:
        z = np.load(PKG / 'portable' / m / 'test_vectors.npz')
        cfg_d = G.variant_config({})
        src = man['models'][m]['source_checkpoint']
        if m == 'v06a2_400k':
            sp = B.a2_spec()
            bm, vn = G.load_policy((sp[2], sp[3]), cfg_d)
            base = S.FrozenBase.__new__(S.FrozenBase); base.model, base.vn = bm, vn
            model = S.Composite(base, S.StartupModule(sp[1]), lambda: Clock.t, S.spec_k(sp))
        elif m == 'v06b3a_300k':
            model, vn = B.load_b(B.b_spec(str(repo / src)), G.load_policy, cfg_d, lambda: Clock.t)
        elif m == 'goal_v2':
            model, vn = G.load_policy(str(repo / 'runs_v2/walk_v2_goal2_5m/best_goal_policy'), cfg_d)
        else:
            model, vn = G.load_policy((str(repo / src), str(repo / src.replace('.zip', '_vecnormalize.pkl'))), cfg_d)
        dmax = 0.0
        for o, t, a_ in zip(z['obs'], z['t'], z['action_sb3']):
            Clock.t = float(t)
            dmax = max(dmax, float(np.abs(model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0] - a_).max()))
        check(f'SB3 reload from repo/ {m}', dmax < 1e-6, f'max |action diff| {dmax:.2e}')
        if sim:
            v = float(z['command_mps'])
            env, obs, cfg = C.make(dict(ref='v2', cell='nominal', seed=0, seconds=11.0, start='robot', target=v))
            env._max_steps = int(round(11.0 / env.dt))
            Clock.t = 0.0
            if m in ('v06a2_400k', 'v06b3a_300k'):
                model.clock = lambda: env.episode.t
            same, n, fell = True, 0, False
            for o_rec in z['obs']:
                same &= bool(np.allclose(obs, o_rec, atol=1e-9))
                act = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
                obs, _, term, trunc, _ = env.step(act)
                n += 1
                if term or trunc:
                    fell = bool(term); break
            check(f'simulation from repo/ {m}', n > 0 and not fell, f'{n} steps at {v:.3f} m/s, fell {fell}; trajectory identical to the recorded one: {same}')


if __name__ == '__main__':
    main()
