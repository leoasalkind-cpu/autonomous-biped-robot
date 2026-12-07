#!/usr/bin/env python3
"""Goal JI PILOT (imitation-assisted PPO on the Juan-derived reference) - SIMULATION ONLY; the user runs it.

    .venv/bin/python juan_imitation/ji_train.py --pilot                 # 400k new steps (250k..500k allowed)
    .venv/bin/python juan_imitation/ji_train.py --pilot --dry-run       # checks only: no PPO update, nothing written
then:
    .venv/bin/python juan_imitation/ji_select.py runs_v2/walk_ji_juan_ref_pilot

Initialised from runs_v2/walk_v2_goal2_5m/best_goal_policy (read only). Environment juan_imitation/env_juan.py: Goal V2's
reward unchanged, Juan-derived reference (9 mm crouch), mass 1.69-2.15 kg with four placements. Conservative PPO (lr 3e-5,
clip 0.1, target KL 0.01, 5 epochs, 40k-step critic warm-up with the actor frozen - the critic must first learn the new
reference's returns), Goal V4's PPO-health stop, checkpoint every 50k with a collapse guard against BOTH baselines
(Goal V2 on its own reference, and Goal V2 zero-shot on the Juan reference).
"""
import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
os.environ['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(HERE), os.environ.get('PYTHONPATH', '')])

import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize  # noqa: E402

from blue_bot_rl.training import save_curriculum  # noqa: E402
from blue_bot_rl.v2.callbacks_goal31 import CriticWarmup  # noqa: E402
from blue_bot_rl.v2.callbacks_startup import SUSchedule  # noqa: E402
from blue_bot_rl.v2.callbacks_v2 import V2Stats  # noqa: E402
from blue_bot_rl.v2.config_v2 import V2Config  # noqa: E402
import ji_eval as JE  # noqa: E402
from env_juan import BlueBotJuanEnv, make_juan  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v31 = _load('v31_train', ROOT / 'scripts' / 'v31_train.py')        # read-only reuse: source_files(), ppo_overrides()
v4 = _load('v4_train', ROOT / 'scripts' / 'v4_train.py')           # read-only reuse: PPOHealth
RUNS = ROOT / 'runs_v2'
V2_BEST = RUNS / 'walk_v2_goal2_5m' / 'best_goal_policy'
PILOT = 'walk_ji_juan_ref_pilot'


class JISchedule(SUSchedule):
    """SUSchedule (checkpoints + VecNormalize + curriculum + config, PPO-health stop, su_state.json) with a guard that
    evaluates candidates WITH the Juan reference, on the model as built and at 2.05 kg, against both baselines."""

    def _set_level(self):
        self.logger.record('ji/new_steps', int(self.num_timesteps) - (self.origin or 0))

    quick_cells = None

    def _guard(self, stem):
        pols = {'cand': ((str(stem) + '.zip', str(stem) + '_vecnormalize.pkl'), 'juan')}
        if self._base_rows is None:
            pols.update({'v2': (str(V2_BEST), 'v2'), 'zero': (str(V2_BEST), 'juan')})
        with mp.get_context('spawn').Pool(8) as pool:
            r = JE.evaluate(pool, pols, self.quick_cells or JE.QUICK_CELLS, seconds=8.0)
        if self._base_rows is None:
            self._base_rows = {'v2': r['v2'], 'zero': r['zero']}
        rows = lambda d: [x for c in d for x in d[c]]
        m = lambda rs, k: float(np.nanmean([x[k] for x in rs]))
        c, b, z = rows(r['cand']), rows(self._base_rows['v2']), rows(self._base_rows['zero'])
        g = {'checkpoint': stem.name, **{f'{k}_{n}': m(rs, k) for n, rs in (('cand', c), ('v2', b), ('zero', z))
                                         for k in ('unsafe', 'su_alt_steps', 'su_fwd_mm', 'forward_m', 'alt_per_s')}}
        self.state['guard'].append(g)
        ref_unsafe = min(g['unsafe_v2'], g['unsafe_zero'])
        why = []
        if g['unsafe_cand'] > ref_unsafe + 0.25:
            why.append(f'unsafe {g["unsafe_cand"]:.2f} > baselines {ref_unsafe:.2f} + 0.25')
        if g['alt_per_s_cand'] < 0.7 * g['alt_per_s_zero']:
            why.append(f'alternating steps/s {g["alt_per_s_cand"]:.2f} < 0.7 x zero-shot {g["alt_per_s_zero"]:.2f}')
        if g['forward_m_cand'] < 0.7 * g['forward_m_v2']:
            why.append(f'forward {g["forward_m_cand"]:.3f} m < 0.7 x Goal V2 {g["forward_m_v2"]:.3f}')
        print(f'[JI guard] {stem.name}: unsafe {g["unsafe_cand"]:.2f} (V2 {g["unsafe_v2"]:.2f}, zero-shot {g["unsafe_zero"]:.2f}); '
              f'forward {1000 * g["forward_m_cand"]:.0f} (V2 {1000 * g["forward_m_v2"]:.0f}, zero-shot {1000 * g["forward_m_zero"]:.0f}) mm; '
              f'alt/s {g["alt_per_s_cand"]:.2f} (zero-shot {g["alt_per_s_zero"]:.2f})' + (f'  -> STOP: {"; ".join(why)}' if why else ''), flush=True)
        if why:
            self.stop = 'collapse guard: ' + '; '.join(why)


def make_env(cfg_d, rank, seed):
    def _init():
        env = Monitor(BlueBotJuanEnv(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pilot', action='store_true', required=True)
    p.add_argument('--run-name', default=PILOT)
    p.add_argument('--timesteps', type=int, default=400_000)
    p.add_argument('--resume', default=str(V2_BEST))
    p.add_argument('--ckpt-every', type=int, default=50_000)
    p.add_argument('--no-guard', action='store_true')
    p.add_argument('--n-envs', type=int, default=10)
    p.add_argument('--rollout', type=int, default=20480)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.01)
    p.add_argument('--n-epochs', type=int, default=5)
    p.add_argument('--critic-warmup', type=int, default=40960)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mass-config', choices=('v1', 'measured'), default='v1',
                   help='v1: 1.69-2.15 kg (first pilot); measured: 1,711 g robot with covers, 1.66-1.76 kg, two CAD readings')
    p.add_argument('--init-std', type=float, help='set the policy action std at the start (exploration); <= 0.10 '
                   '(juan_imitation/exploration_check.py: rollouts stay fall-free up to 0.10, 4/12 falls at 0.15)')
    p.add_argument('--long-run', action='store_true', help='explicitly allow 500k..50M training steps')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if a.init_std is not None and not 0.0 < a.init_std <= 0.10:
        raise SystemExit('--init-std must be in (0, 0.10]')
    if a.long_run:
        if not 500_000 < a.timesteps <= 50_000_000:
            raise SystemExit('--long-run requires 500,001..50,000,000 steps')
        if a.no_guard:
            raise SystemExit('--no-guard is not permitted for long runs')
    elif not 250_000 <= a.timesteps <= 500_000:
        raise SystemExit('the Goal JI pilot is limited to 250k..500k new steps')
    if a.lr > 3e-5 or a.clip_range > 0.1 or a.target_kl > 0.01:
        raise SystemExit('conservative PPO only: lr <= 3e-5, clip <= 0.1, target KL <= 0.01 (Goal V3 lesson)')
    if 'walk_v2_goal3' in str(a.resume):
        raise SystemExit('never initialise from the failed Goal V3 policy')
    run_dir = RUNS / a.run_name
    if run_dir.exists() and any(run_dir.iterdir()) and not a.dry_run:
        raise SystemExit(f'{run_dir} exists: choose another --run-name (nothing is overwritten)')
    mz, vz, cz, cfgz = v31.source_files(a.resume)
    for f in (mz, vz, cfgz):
        if not f.exists():
            raise SystemExit(f'missing {f}')
    cfg = V2Config.from_dict(json.loads(cfgz.read_text()))
    MASS = {'v1': None, 'measured': {'placements': ['cad_scaled', 'cover_shell'], 'heavy_kg': [1.66, 1.76], 'p_heavy': 1.0,
                                     'heavy_scale': [0.98, 1.02]}}
    make_juan(cfg, MASS[a.mass_config])
    cfg_d = cfg.to_dict()
    cur = json.loads(cz.read_text()) if cz.exists() else {}
    ppo = v31.ppo_overrides(a, max(1, a.rollout // a.n_envs))

    if a.dry_run:
        from stable_baselines3.common.logger import configure
        venv = VecNormalize.load(str(vz), DummyVecEnv([make_env(cfg_d, 0, a.seed)]))
        venv.training = False
        model = PPO.load(str(mz), env=venv, device='cpu', custom_objects=ppo)
        model.set_logger(configure(None, []))
        if a.init_std is not None:
            import math
            model.policy.log_std.data.fill_(math.log(a.init_std))
        if cur:
            venv.env_method('set_curriculum_state', cur)
        masses = []
        obs = venv.reset()
        e = venv.envs[0].unwrapped
        for ep in range(6):
            venv.env_method('reset', seed=900 + ep)
            masses.append(round(float(e.model.body_subtreemass[e.root]), 3))
        obs = venv.reset()
        for _ in range(60):
            act, _ = model.predict(obs, deterministic=True)
            obs, _, _, _ = venv.step(act)
        checks = {'run_dir': str(run_dir), 'resume': str(mz), 'resumed_total_timesteps': int(model.num_timesteps),
                  'obs_space_match': model.observation_space.shape == venv.observation_space.shape,
                  'action_space_match': model.action_space.shape == venv.action_space.shape,
                  'finite': bool(np.all(np.isfinite(obs))), 'ppo': ppo,
                  'env': {'class': type(e).__name__, 'reference': type(e.reference).__name__, 'crouch_m': e.reference.p.crouch_m,
                          'swing_frac': e.reference.p.swing_frac, 'period_s': e.reference.p.period, 'v31_level': e.lam,
                          'imitation_weight': float(e.imitation_weight), 'ref_amp': float(e.ref_amp),
                          'ankle_floor_deg': float(np.degrees(e._ankle_lo).min()), 'training_masses_kg_sample': masses,
                          'mass_config': a.mass_config, 'placements': e.ji['placements'], 'heavy_kg': e.ji['heavy_kg']},
                  'policy_std_start': float(np.exp(model.policy.log_std.detach().numpy()).mean()),
                  'schedule': {'timesteps': a.timesteps, 'ckpt_every': a.ckpt_every, 'critic_warmup': a.critic_warmup, 'guard': not a.no_guard}}
        ok = (checks['obs_space_match'] and checks['action_space_match'] and checks['finite']
              and type(e.reference).__name__ == 'JuanReference' and abs(e.reference.p.crouch_m - 0.009) < 1e-9)
        venv.close()
        print('DRY RUN (no PPO update, nothing written):\n' + json.dumps(checks, indent=1, default=str))
        print('DRY RUN OK' if ok else 'DRY RUN FAILED')
        sys.exit(0 if ok else 1)

    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'command_{stamp}.json').write_text(json.dumps({'argv': sys.argv}, indent=2))
    venv = VecNormalize.load(str(vz), SubprocVecEnv([make_env(cfg_d, i, a.seed) for i in range(a.n_envs)]))
    model = PPO.load(str(mz), env=venv, device='cpu', tensorboard_log=str(run_dir), custom_objects=ppo)
    if a.init_std is not None:
        import math
        model.policy.log_std.data.fill_(math.log(a.init_std))
    if cur:
        venv.env_method('set_curriculum_state', cur)
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({'weights': f'resumed from {mz}', 'start_total_timesteps': int(model.num_timesteps),
                                                                'learn_timesteps': a.timesteps, 'ppo': ppo, 'juan': cfg_d['robust']['juan'], 'mass_config': a.mass_config,
                                                                'init_std': a.init_std,
                                                                'simulation_only': True}, indent=2) + '\n')
    health = v4.PPOHealth(model, run_dir)
    sched = JISchedule(run_dir, str(V2_BEST), a.timesteps, cfg_d, ckpt_every=a.ckpt_every, level_max=0.0, health=health,
                       quick=not a.no_guard)
    sched.quick_cells = JE.CELL_SETS[a.mass_config][0]
    cbs = [V2Stats(run_dir), CriticWarmup(a.critic_warmup), sched]
    print(f'Goal JI PILOT: {mz} -> {run_dir}; {a.timesteps:,} new steps; Juan reference (9 mm crouch); mass config {a.mass_config} {cfg_d["robust"]["juan"]["heavy_kg"]} kg; init std {a.init_std}; '
          f'checkpoint + guard every {a.ckpt_every:,}', flush=True)
    try:
        model.learn(total_timesteps=a.timesteps, callback=cbs, reset_num_timesteps=False)
    finally:
        model.save(run_dir / 'final_model', exclude=['train'])
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        try:
            save_curriculum(venv, run_dir)
        except Exception as e:                   # noqa: BLE001
            print(f'WARNING: curriculum not saved ({e})', flush=True)
        try:
            venv.close()
        except Exception:                        # noqa: BLE001
            pass
        print(f'saved {run_dir}' + (f'; STOPPED: {sched.stop}' if sched.stop else '; budget finished'), flush=True)
        print(f'next: .venv/bin/python juan_imitation/ji_select.py {run_dir.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
