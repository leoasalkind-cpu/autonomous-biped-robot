#!/usr/bin/env python3
"""Goal SS10M: 10M-step, three-stage PPO fine-tune from Juan 500K (SIMULATION ONLY; never touches the robot).

    .venv/bin/python ss10m_exp/train_ss10m.py --run-dir runs_v2/ss10m_juan500k            # the overnight run
    .venv/bin/python ss10m_exp/train_ss10m.py --run-dir <tmp> --scale 0.01 --quick-n 1    # preflight (compressed stages)

Source (read only): runs_v2/juan_50m_measured/checkpoints/checkpoint_500k{.zip,_vecnormalize.pkl,_config.json,
_curriculum.json}. Environment: ss10m_exp/env_ss10m.SS10MEnv (BlueBotJuanEnv + Goal SU startup terms + robustness;
observation / action spaces unchanged -> deployable with the existing 8-servo controller). PPO: the Juan runs' settings
(lr 3e-5, clip 0.1, target KL 0.01, 5 epochs, 10 envs x 2048, batch 4096, init std 0.08, 40k-step critic warm-up),
Goal V4's PPO-health stop, checkpoints with VecNormalize + curriculum + config.

CURRICULUM (new-step budgets are UPPER limits; a stage advances only through its gate):
  Stage 1  0 - 1M    startup + CoM robustness: su level 0 -> 1 over 300k; checkpoint every 50k
  Stage 2  .. 4M     controlled acceleration: V3.1 level 0 -> 0.5 over 1M (velocity-command episodes <= 20 %,
                     goal v_max 0.04-0.05, gait gate); checkpoint every 100k
  Stage 3  .. 10M    efficient walking: pace / slip / in-place level 0 -> 1 over 1M; checkpoint every 100k
GUARD (every checkpoint, VAL_QUICK seeds, baselines Juan 500K + Goal V2 evaluated once on the same seeds) -> STOP when
  two CONSECUTIVE checkpoints have unsafe > max(baselines) + 0.25, or forward < 0.6 x Juan 500K, or 1 m success
  < Juan 500K - 0.4; or any metric is NaN; or the PPO-health monitor flags instability.
GATES (VAL_GATE seeds, every 250k once the stage has run its minimum: stage 1 >= 500k, stage 2 >= 1M):
  1 -> 2  startup stops <= Juan 500K; startup forward pitch peak <= Juan 500K - 0.75 deg; stress-cell unsafe <= Juan 500K;
          all-cell unsafe <= Juan 500K + 0.03; forward >= 0.85 x Juan 500K; 1 m success >= Juan 500K - 0.10
  2 -> 3  the 1 -> 2 conditions still hold AND sequence-test unsafe <= max(baselines) + 0.05 AND stand drift
          <= Juan 500K + 10 mm
  A stage whose budget ends without passing STOPS the run (no automatic advance); the best checkpoint so far is recorded.
State: ss_state.json (stages, levels, every guard / gate evaluation, best checkpoint), metrics.csv, ppo_health.csv.
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'startup_stability_exp'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'startup_stability_exp'), str(HERE),
                                            os.environ.get('PYTHONPATH', '')])

import numpy as np  # noqa: E402

SOURCE = ROOT / 'runs_v2' / 'juan_50m_measured' / 'checkpoints' / 'checkpoint_500k'
STAGES = [(1, 1_000_000, 50_000), (2, 4_000_000, 100_000), (3, 10_000_000, 100_000)]   # (stage, end new-step, ckpt every)
STAGE_MIN = {1: 500_000, 2: 1_000_000}
GATE_EVERY = 250_000
RAMP = {'su': 300_000, 'v31': 1_000_000, 'pace': 1_000_000}
V31_MAX = 0.5


# ---------------------------------------------------------------------------------------------- pure decision rules
def guard_decision(cand, j500, v2, prev_bad):
    """-> (bad: bool, reasons). The run STOPS only when this and the previous checkpoint are both bad (or NaN / health)."""
    why = []
    vals = [cand[k] for k in ('unsafe_all', 'forward_m', 'reached_1m')]
    if not all(np.isfinite(v) for v in vals):
        return True, ['NaN metric'], True
    ref_unsafe = max(j500['unsafe_all'], v2['unsafe_all'])
    if cand['unsafe_all'] > ref_unsafe + 0.25:
        why.append(f"unsafe {cand['unsafe_all']:.2f} > baselines {ref_unsafe:.2f} + 0.25")
    if cand['forward_m'] < 0.6 * j500['forward_m']:
        why.append(f"forward {cand['forward_m']:.2f} m < 0.6 x Juan 500K {j500['forward_m']:.2f}")
    if cand['reached_1m'] < j500['reached_1m'] - 0.4:
        why.append(f"1 m success {cand['reached_1m']:.2f} < Juan 500K {j500['reached_1m']:.2f} - 0.4")
    bad = bool(why)
    return bad, why, bad and prev_bad


def gate_decision(stage, cand, j500, v2):
    """-> (passed, {condition: bool})."""
    c = {'startup stops <= Juan 500K': cand['su_stop'] <= j500['su_stop'] + 1e-9,
         'startup forward pitch <= Juan 500K - 0.75 deg': cand['su_fwd_pitch_deg'] <= j500['su_fwd_pitch_deg'] - 0.75,
         'stress-cell unsafe <= Juan 500K': cand['unsafe_stress'] <= j500['unsafe_stress'] + 1e-9,
         'all-cell unsafe <= Juan 500K + 0.03': cand['unsafe_all'] <= j500['unsafe_all'] + 0.03,
         'forward >= 0.85 x Juan 500K': cand['forward_m'] >= 0.85 * j500['forward_m'],
         '1 m success >= Juan 500K - 0.10': cand['reached_1m'] >= j500['reached_1m'] - 0.10}
    if stage == 2:
        ref = max(j500['unsafe_sequence'], v2['unsafe_sequence'])
        c['sequence unsafe <= baselines + 0.05'] = cand['unsafe_sequence'] <= ref + 0.05
        c['stand drift <= Juan 500K + 10 mm'] = cand['stand_drift_mm'] <= j500['stand_drift_mm'] + 10.0
    return all(c.values()), c


def stage_of(new_steps, stage, scale=1.0):
    """budget end of the CURRENT stage (scaled); the stage itself only changes through a passed gate."""
    return int(STAGES[stage - 1][1] * scale)


def levels(stage, steps_in_stage, scale=1.0):
    r = lambda k: min(1.0, steps_in_stage / max(RAMP[k] * scale, 1))
    if stage == 1:
        return {'stage': 1, 'su': r('su'), 'v31': 0.0, 'pace': 0.0}
    if stage == 2:
        return {'stage': 2, 'su': 1.0, 'v31': V31_MAX * r('v31'), 'pace': 0.0}
    return {'stage': 3, 'su': 1.0, 'v31': V31_MAX, 'pace': r('pace')}


# ---------------------------------------------------------------------------------------------- callback
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402


class SS10Schedule(BaseCallback):
    def __init__(self, run_dir, cfg_d, total, scale=1.0, quick_n=2, gate_n=6, workers=8, guard=True, force_eval=None):
        super().__init__()
        self.dir, self.cfg_d, self.total, self.scale = Path(run_dir), cfg_d, int(total), float(scale)
        self.quick_n, self.gate_n, self.workers, self.guard_on = quick_n, gate_n, workers, guard
        self.force_eval = force_eval                  # preflight: callable(kind, summary) -> summary (fault injection)
        self.health, self.stop, self.origin = None, None, None
        self.stage, self.stage_start, self.next_ck, self.next_gate = 1, 0, None, None
        self.prev_bad, self.base_q, self.base_g, self.pool = False, None, None, None
        self.state = {'stages': [{'stage': 1, 'start_new_steps': 0}], 'checkpoints': [], 'guard': [], 'gates': [], 'best': None}

    # helpers
    def new_steps(self):
        return int(self.num_timesteps) - self.origin

    def _every(self):
        return int(STAGES[self.stage - 1][2] * self.scale)

    def _push_levels(self):
        lv = levels(self.stage, self.new_steps() - self.stage_start, self.scale)
        self.training_env.env_method('set_ss_state', lv)
        for k, v in lv.items():
            self.logger.record(f'ss/{k}', v)
        self.levels = lv

    def _evaluate(self, stem, seeds_name, n):
        import ss_eval as E
        if self.pool is None:
            self.pool = mp.get_context('spawn').Pool(self.workers)
        seeds = E.seed_set(seeds_name, n)
        pols = {'cand': ((str(stem) + '.zip', str(stem) + '_vecnormalize.pkl'), 'juan')}
        base_attr = 'base_q' if seeds_name == 'VAL_QUICK' else 'base_g'
        if getattr(self, base_attr) is None:
            pols.update({'juan_500k': E.BASELINES['juan_500k'], 'goal_v2': E.BASELINES['goal_v2']})
        res = E.evaluate(pols, seeds, pool=self.pool)
        S = E.summarize(res)
        if getattr(self, base_attr) is None:
            setattr(self, base_attr, {'juan_500k': S['juan_500k'], 'goal_v2': S['goal_v2']})
        cand = S['cand']
        if self.force_eval is not None:
            cand = self.force_eval(seeds_name, cand)
        return cand, getattr(self, base_attr), res

    # SB3 hooks
    def _on_training_start(self):
        self.origin = int(self.num_timesteps)
        self.next_ck = self._every()
        self.next_gate = int(STAGE_MIN[1] * self.scale)
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        self._push_levels()

    def _on_rollout_end(self):
        self._push_levels()

    def _save(self):
        k = self.new_steps() // 1000
        stem = self.dir / 'checkpoints' / f'checkpoint_{k}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        cur = self.training_env.env_method('curriculum_state')[0]
        Path(str(stem) + '_curriculum.json').write_text(json.dumps(cur, indent=1))
        Path(str(stem) + '_config.json').write_text(json.dumps(self.cfg_d, indent=1))
        self.state['checkpoints'].append({'name': stem.name, 'new_steps': self.new_steps(), 'stage': self.stage,
                                          'levels': self.levels, 'time': time.time()})
        return stem

    def _metrics_row(self, kind, stem, cand):
        import ss_eval as E
        row = {'kind': kind, 'checkpoint': stem.name, 'new_steps': self.new_steps(), 'stage': self.stage,
               'score': E.safety_score(cand), **{k: v for k, v in cand.items() if k != 'cells'}}
        path = self.dir / 'metrics.csv'
        new = not path.exists()
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        return row

    def _checkpoint(self):
        stem = self._save()
        if not self.guard_on:
            return
        cand, base, _ = self._evaluate(stem, 'VAL_QUICK', self.quick_n)
        row = self._metrics_row('quick', stem, cand)
        bad, why, stop = guard_decision(cand, base['juan_500k'], base['goal_v2'], self.prev_bad)
        self.prev_bad = bad
        self.state['guard'].append({'checkpoint': stem.name, 'new_steps': self.new_steps(), 'stage': self.stage, 'bad': bad,
                                    'why': why, 'summary': {k: v for k, v in cand.items() if k != 'cells'}})
        if self.state['best'] is None or row['score'] > self.state['best']['score']:
            if not bad:
                self.state['best'] = {'checkpoint': stem.name, 'score': row['score'], 'stage': self.stage, 'new_steps': self.new_steps()}
        print(f"[SS10 guard] {stem.name} stage {self.stage}: unsafe {cand['unsafe_all']:.2f} (J500 {base['juan_500k']['unsafe_all']:.2f}, "
              f"V2 {base['goal_v2']['unsafe_all']:.2f}); startup stops {cand['su_stop']:.2f}, fwd pitch {cand['su_fwd_pitch_deg']:.1f} deg "
              f"(J500 {base['juan_500k']['su_fwd_pitch_deg']:.1f}); 1 m {cand['reached_1m']:.2f} in {cand['time_to_1m_s']:.1f} s; "
              f"score {row['score']:.2f}" + (f"  BAD: {'; '.join(why)}" if bad else ''), flush=True)
        if stop:
            self.stop = 'collapse guard (2 consecutive): ' + '; '.join(why)
            return
        ns = self.new_steps()
        stage_end = stage_of(ns, self.stage, self.scale) if self.stage < 3 else None
        if self.stage < 3 and (ns >= self.next_gate or ns >= stage_end):      # always a last gate at the budget end
            self.next_gate = ns + int(GATE_EVERY * self.scale)
            cand_g, base_g, _ = self._evaluate(stem, 'VAL_GATE', self.gate_n)
            self._metrics_row('gate', stem, cand_g)
            passed, cond = gate_decision(self.stage, cand_g, base_g['juan_500k'], base_g['goal_v2'])
            self.state['gates'].append({'checkpoint': stem.name, 'new_steps': ns, 'stage': self.stage, 'passed': passed,
                                        'conditions': cond, 'summary': {k: v for k, v in cand_g.items() if k != 'cells'},
                                        'juan_500k': {k: v for k, v in base_g['juan_500k'].items() if k != 'cells'}})
            print(f"[SS10 gate {self.stage}->{self.stage + 1}] {stem.name}: {'PASSED' if passed else 'not passed'} "
                  + ', '.join(f"{k}: {'ok' if v else 'NO'}" for k, v in cond.items()), flush=True)
            if passed:
                self.stage += 1
                self.stage_start = ns
                self.state['stages'].append({'stage': self.stage, 'start_new_steps': ns, 'gate_checkpoint': stem.name})
                if self.stage == 2:
                    self.next_gate = ns + int(STAGE_MIN[2] * self.scale)
                self._push_levels()
                return
        if self.stage < 3 and ns >= stage_of(ns, self.stage, self.scale):
            self.stop = f'stage {self.stage} gate not passed within its budget ({stage_of(ns, self.stage, self.scale):,} new steps)'

    def _write(self):
        self.state.update({'stopped': self.stop, 'stage_now': self.stage, 'origin': self.origin,
                           'new_steps': self.new_steps() if self.origin is not None else 0, 'updated': time.time()})
        (self.dir / 'ss_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop = self.health.reason
        if not self.stop and self.new_steps() >= self.next_ck:
            self.next_ck += self._every()
            self._checkpoint()
            self._write()
        if self.stop:
            print(f'[SS10] STOPPING: {self.stop}', flush=True)
            self._write()
            return False
        return True

    def _on_training_end(self):
        self._write()
        if self.pool is not None:
            self.pool.close(); self.pool.join(); self.pool = None


# ---------------------------------------------------------------------------------------------- main
def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        from env_ss10m import SS10MEnv
        env = Monitor(SS10MEnv(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def main():
    import importlib.util
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    from blue_bot_rl.training import save_curriculum
    from blue_bot_rl.v2.callbacks_goal31 import CriticWarmup
    from blue_bot_rl.v2.callbacks_v2 import V2Stats
    from blue_bot_rl.v2.config_v2 import V2Config
    from env_ss10m import make_ss10m

    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--source', default=str(SOURCE))
    p.add_argument('--timesteps', type=int, default=10_000_000)
    p.add_argument('--scale', type=float, default=1.0, help='compress stage budgets / ramps / checkpoint spacing (preflight)')
    p.add_argument('--quick-n', type=int, default=2)
    p.add_argument('--gate-n', type=int, default=6)
    p.add_argument('--n-envs', type=int, default=10)
    p.add_argument('--rollout', type=int, default=20480)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.01)
    p.add_argument('--n-epochs', type=int, default=5)
    p.add_argument('--init-std', type=float, default=0.08)
    p.add_argument('--critic-warmup', type=int, default=40960)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--inject', default=None, help='preflight only: "guard" (fake collapse) | "gate_pass" (force gates)')
    a = p.parse_args()
    if a.lr > 3e-5 or a.clip_range > 0.1 or a.target_kl > 0.01 or not 0 < a.init_std <= 0.10:
        raise SystemExit('conservative PPO only: lr <= 3e-5, clip <= 0.1, target KL <= 0.01, 0 < init std <= 0.10')
    if a.timesteps > 10_000_000:
        raise SystemExit('this experiment is approved for at most 10,000,000 new steps')
    if a.inject and a.scale >= 1.0:
        raise SystemExit('--inject is a preflight-only option')
    run_dir = Path(a.run_dir).resolve()
    protected = [ROOT / 'runs_v2' / n for n in ('walk_v2_goal2_5m', 'juan_50m_measured', 'walk_ji_juan_ref_pilot', 'walk_ji_measured_pilot')]
    if any(run_dir == q or q in run_dir.parents for q in protected):
        raise SystemExit(f'{run_dir} is a protected run directory')
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f'{run_dir} exists and is not empty (nothing is overwritten)')
    src = Path(a.source)
    mz, vz, cz, cfgz = (Path(str(src) + s) for s in ('.zip', '_vecnormalize.pkl', '_curriculum.json', '_config.json'))
    for f in (mz, vz, cfgz):
        if not f.exists():
            raise SystemExit(f'missing {f}')
    cfg = V2Config.from_dict(json.loads(cfgz.read_text()))
    make_ss10m(cfg)
    cfg_d = cfg.to_dict()
    cur = json.loads(cz.read_text()) if cz.exists() else {}
    spec = importlib.util.spec_from_file_location('v4_train', ROOT / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v4)

    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    ppo = {'learning_rate': a.lr, 'clip_range': a.clip_range, 'target_kl': a.target_kl, 'n_epochs': a.n_epochs,
           'n_steps': max(1, a.rollout // a.n_envs), 'batch_size': a.batch_size}
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'command_{stamp}.json').write_text(json.dumps({'argv': sys.argv, 'cwd': os.getcwd(), 'pid': os.getpid()}, indent=2))
    venv = VecNormalize.load(str(vz), SubprocVecEnv([make_env(cfg_d, i, a.seed) for i in range(a.n_envs)]))
    venv.training = True
    model = PPO.load(str(mz), env=venv, device='cpu', tensorboard_log=str(run_dir), custom_objects=ppo)
    model.policy.log_std.data.fill_(math.log(a.init_std))
    if cur:
        venv.env_method('set_curriculum_state', cur)
    info = {'source': str(mz), 'source_total_timesteps': int(model.num_timesteps), 'learn_timesteps': a.timesteps, 'ppo': ppo,
            'init_std': a.init_std, 'critic_warmup': a.critic_warmup, 'scale': a.scale, 'stages': STAGES, 'stage_min': STAGE_MIN,
            'ramps': RAMP, 'v31_max': V31_MAX, 'ss10': cfg_d['robust']['ss10'], 'goal_ss': cfg_d['robust']['goal_ss'],
            'juan': cfg_d['robust']['juan'], 'simulation_only': True, 'pid': os.getpid(), 'started': stamp}
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps(info, indent=2, default=str) + '\n')
    inject = None
    if a.inject == 'guard':
        inject = lambda kind, s: {**s, 'unsafe_all': 1.0} if kind == 'VAL_QUICK' else s
    elif a.inject == 'gate_pass':
        inject = lambda kind, s: ({**s, 'su_stop': 0.0, 'su_fwd_pitch_deg': -99.0, 'unsafe_stress': 0.0, 'unsafe_all': 0.0,
                                   'forward_m': 9.0, 'reached_1m': 1.0, 'unsafe_sequence': 0.0, 'stand_drift_mm': 0.0}
                                  if kind == 'VAL_GATE' else s)
    sched = SS10Schedule(run_dir, cfg_d, a.timesteps, scale=a.scale, quick_n=a.quick_n, gate_n=a.gate_n, force_eval=inject)
    sched.health = v4.PPOHealth(model, run_dir)
    cbs = [V2Stats(run_dir), CriticWarmup(a.critic_warmup), sched]
    print(f'Goal SS10M: {mz.name} -> {run_dir}; {a.timesteps:,} new steps (scale {a.scale}); stages {STAGES}', flush=True)
    t0 = time.time()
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
        sched._write()
        done = {'stopped': sched.stop, 'new_steps': sched.new_steps() if sched.origin is not None else 0,
                'hours': (time.time() - t0) / 3600, 'stage_now': sched.stage, 'best': sched.state['best']}
        (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
        print(f'saved {run_dir}; ' + (f'STOPPED: {sched.stop}' if sched.stop else 'budget finished') + f'; {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
