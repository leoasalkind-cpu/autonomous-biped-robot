#!/usr/bin/env python3
"""Goal SS10M preflight, part 1 (no training): source checkpoint, processes, disk, environment, randomization, curriculum
levels, guard / gate rules. Writes only to --out (a temporary folder).

    .venv/bin/python ss10m_exp/preflight.py --out <tmp dir>
"""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_ss10m as T  # noqa: E402  (sets sys.path)
from env_ss10m import SS10MEnv, make_ss10m  # noqa: E402

RES = {}


def check(name, ok, detail=''):
    RES[name] = {'ok': bool(ok), 'detail': detail}
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.config_v2 import V2Config

    # 1 source checkpoint
    src = T.SOURCE
    files = {s: Path(str(src) + s) for s in ('.zip', '_vecnormalize.pkl', '_config.json', '_curriculum.json')}
    check('1 source files exist', all(f.exists() for f in files.values()), ', '.join(f.name for f in files.values()))
    sha = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files.values()}
    cfg = V2Config.from_dict(json.loads(files['_config.json'].read_text()))
    j = cfg.robust.get('juan', {})
    check('1 source config = Juan reference, 9 mm, measured mass', abs(j.get('crouch_m', 0) - 0.009) < 1e-9 and j.get('heavy_kg') == [1.66, 1.76]
          and j.get('placements') == ['cad_scaled', 'cover_shell'], json.dumps(j))
    make_ss10m(cfg)
    cfg_d = cfg.to_dict()
    vn = VecNormalize.load(str(files['_vecnormalize.pkl']), DummyVecEnv([lambda: SS10MEnv(cfg_d)]))
    vn.training = False
    model = PPO.load(str(files['.zip']), device='cpu')
    check('1 policy / VecNormalize / env spaces match', model.observation_space.shape == vn.observation_space.shape == vn.obs_rms.mean.shape
          and model.action_space.shape == (8,), f'obs {model.observation_space.shape}, action {model.action_space.shape}')
    # 2 processes, 9 disk
    ps = subprocess.run(['ps', '-Ao', 'pid,command'], capture_output=True, text=True).stdout
    busy = [l for l in ps.splitlines() if any(k in l for k in ('ji_train.py', 'su_train.py', 'v2_train.py', 'v31_train.py', 'v4_train.py',
                                                                 'train_ss10m.py --run-dir runs_v2'))]
    check('2 no other training process', not busy, '; '.join(busy)[:200])
    free = shutil.disk_usage(T.ROOT).free / 1e9
    check('9 disk space >= 20 GB', free >= 20, f'{free:.0f} GB free')
    run_dir = T.ROOT / 'runs_v2' / 'ss10m_juan500k'
    check('9 run directory is new', not run_dir.exists(), str(run_dir))
    # 3 environment
    env = vn.venv.envs[0]
    mro = [c.__name__ for c in type(env).__mro__[:5]]
    check('3 env class chain', mro == ['SS10MEnv', 'GoalSSEnv', 'BlueBotJuanEnv', 'BlueBotStartupEnv', 'BlueBotGoal31Env'], str(mro))
    check('3 Juan reference 9 mm', type(env.reference).__name__ == 'JuanReference' and abs(env.reference.p.crouch_m - 0.009) < 1e-9)
    check('3 ankle floor -19.8 deg, 15 deg tilt stop', abs(float(np.degrees(env._ankle_lo).min()) + 19.8) < 0.05 and env.g['stop_tilt_deg'] == 15.0,
          f"ankle {float(np.degrees(env._ankle_lo).min()):.2f}, tilt {env.g['stop_tilt_deg']}")
    check('3 hardware delay model unchanged (30-70 ms dead time)', list(env.rb['dead_ms']) == [30.0, 70.0], str(env.rb['dead_ms']))
    com, mass, lean, kp, fric, dead = [], [], [], [], [], []
    for i in range(80):
        env.reset(seed=5000 + i)
        com.append(env.phys.get('com_mm', np.nan)); lean.append(env.phys.get('lean_deg', np.nan))
        mass.append(float(env.model.body_subtreemass[env.root])); kp.append(float(np.mean(env.servo.kp) / env.cfg.robot.kp))
        fric.append(float(env.domain.friction_scale)); dead.append(1000 * env.bus['dead'])
    com = np.array(com, float)
    check('A CoM fore-aft reaches +20..+25 mm and -30..-35 mm', np.nanmax(com) > 20 and np.nanmin(com) < -25, f'{np.nanmin(com):+.1f}..{np.nanmax(com):+.1f} mm')
    check('A mass 1.66-1.76 kg (measured placements)', 1.64 < min(mass) and max(mass) < 1.80, f'{min(mass):.3f}..{max(mass):.3f} kg')
    check('A servo stiffness / friction / dead time vary', np.ptp(kp) > 0.2 and np.ptp(fric) > 0.2 and 30 <= min(dead) and max(dead) <= 70,
          f'kp {min(kp):.2f}..{max(kp):.2f}, friction {min(fric):.2f}..{max(fric):.2f}, dead {min(dead):.0f}..{max(dead):.0f} ms')
    check('A initial lean varies both ways', np.nanmin(lean) < 0.5 and np.nanmax(lean) > 1.5, f'lean {np.nanmin(lean):.2f}..{np.nanmax(lean):.2f} deg (static-lean model)')
    # 5 curriculum levels + env reaction per stage
    lv = [T.levels(1, 0), T.levels(1, 300_000), T.levels(2, 500_000), T.levels(2, 2_000_000), T.levels(3, 0), T.levels(3, 1_000_000)]
    ok = (lv[0]['su'] == 0 and lv[1]['su'] == 1 and abs(lv[2]['v31'] - 0.25) < 1e-9 and lv[3]['v31'] == 0.5 and lv[4]['pace'] == 0
          and lv[5]['pace'] == 1 and all(x['v31'] == 0 for x in lv[:2]) and all(x['pace'] == 0 for x in lv[:4]))
    check('5 level schedule (su 300k ramp, v31 0->0.5 over 1M, pace 0->1 over 1M)', ok, json.dumps(lv))
    terms, modes = {}, {}
    for st in ({'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 0.0}, {'stage': 2, 'su': 1.0, 'v31': 0.5, 'pace': 0.0},
               {'stage': 3, 'su': 1.0, 'v31': 0.5, 'pace': 1.0}):
        got = env.set_ss_state(st)
        tot, md = {}, []
        for ep in range(12):
            obs, _ = env.reset(seed=7000 + ep)
            md.append(env.mode)
            for _ in range(150):
                act, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
                obs, r, te, tr, info = env.step(act[0])
                for k, v in info.get('reward_terms', {}).items() if isinstance(info.get('reward_terms'), dict) else []:
                    tot[k] = tot.get(k, 0.0) + v
                if te or tr:
                    break
            for k, v in env.ss_sum.items():
                tot[k] = tot.get(k, 0.0) + v
            for k, v in env.s['sum'].items():
                tot[k] = tot.get(k, 0.0) + v
        terms[st['stage']], modes[st['stage']] = {k: round(v, 3) for k, v in tot.items() if v}, md
        check(f"5 stage {st['stage']} levels reach the workers", abs(got['v31'] - st['v31']) < 1e-9 and abs(got['pace'] - st['pace']) < 1e-9
              and abs(got['su'] - st['su']) < 1e-9, json.dumps(got))
    check('5 stage 1: startup + edge terms active, no velocity episodes, no pace', terms[1].get('su_pitch', 0) > 0 and 'ss_pace' not in terms[1]
          and all(m == 'goal' for m in modes[1]), f"{terms[1]} modes {set(modes[1])}")
    check('5 stage 2: velocity-command episodes appear', 'velocity' in modes[2], f"modes {modes[2]}")
    check('5 stage 3: pace term active', terms[3].get('ss_pace', 0) > 0, str(terms[3]))
    env.set_ss_state({'stage': 1, 'su': 0.0, 'v31': 0.0, 'pace': 0.0})
    st_ = env.curriculum_state(); env.set_curriculum_state({**st_, 'v31_level': 0.5})
    check('5 curriculum state round trip keeps the V3.1 level', abs(env.lam - 0.5) < 1e-9, f'lam {env.lam}')
    # 4 decision rules
    j5 = {'unsafe_all': 0.2, 'forward_m': 1.0, 'reached_1m': 0.6, 'su_stop': 0.1, 'su_fwd_pitch_deg': 7.0, 'unsafe_stress': 0.3,
          'unsafe_sequence': 0.0, 'stand_drift_mm': 20.0}
    v2 = {**j5, 'unsafe_all': 0.18}
    good = {**j5, 'su_stop': 0.05, 'su_fwd_pitch_deg': 5.5, 'unsafe_stress': 0.25, 'unsafe_all': 0.15}
    g1 = T.guard_decision({**j5, 'unsafe_all': 0.5}, j5, v2, prev_bad=False)
    g2 = T.guard_decision({**j5, 'unsafe_all': 0.5}, j5, v2, prev_bad=True)
    g3 = T.guard_decision({**j5, 'forward_m': float('nan')}, j5, v2, prev_bad=False)
    g4 = T.guard_decision(good, j5, v2, prev_bad=True)
    check('4 guard: one bad checkpoint warns, two consecutive stop, NaN stops, good passes',
          g1[0] and not g1[2] and g2[2] and g3[2] and not g4[0], f'{g1}, {g2}, {g3}, {g4}')
    p1, c1 = T.gate_decision(1, good, j5, v2)
    p2, _ = T.gate_decision(1, {**good, 'su_fwd_pitch_deg': 6.5}, j5, v2)
    p3, _ = T.gate_decision(2, {**good, 'unsafe_sequence': 0.2}, j5, v2)
    p4, _ = T.gate_decision(2, good, j5, v2)
    check('4 gates: pass when all hold; fail on too little lunge reduction / sequence unsafe', p1 and not p2 and not p3 and p4, json.dumps(c1))
    (out / 'preflight_part1.json').write_text(json.dumps({'results': RES, 'source_sha256_16': sha, 'stage_terms': terms}, indent=1, default=str))
    bad = [k for k, v in RES.items() if not v['ok']]
    print('PART 1: ALL PASS' if not bad else f'PART 1: FAILED {bad}')
    sys.exit(0 if not bad else 1)


if __name__ == '__main__':
    main()
