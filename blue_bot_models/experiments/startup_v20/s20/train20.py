#!/usr/bin/env python3
"""startup_v20 LEARNED STARTUP CORRECTION (SIMULATION ONLY). Frozen: V13 CL clearance walker, V17 S_hybrid_res stop (0.8 s handoff), V17 T_signed
2500k turn (P50, K3) = the floor-tested v19_sess_t17p50, plus the selected frozen-weight blend. The learner outputs ONLY a bounded joint-target
offset (common20.CORR: +-0.05 rad, full to 1.5 s after the start command, cosine fade to 0 at 2.5 s, 0.6 low-pass) from Pi-available inputs
(env20.pi_features). One learner episode = one start: initial walk from the settled homing crouch, walk after a STOP, a turn from standing, a
turn right after the opposite turn's hold (frozen prefix segments run inside reset). The learner acts for the 2.5 s window; the frozen stack then
continues to 4.0 s inside the last step and its outcome is credited there.

Reward (simulation truth allowed): graded progress along the requested line / turn direction; first alternating step, useful motion (walk 10 mm,
turn 5 deg toward the command) and a second step = weight accepted; penalties for nose-down pitch beyond the natural lean, forward pitch rate while
already leaning forward, backward lean (so leaning back cannot win), correction effort; terminal penalties for protective stops / falls and for
no useful motion by 4 s (freezing, shuffling, tiny steps or delay fail).
    .venv/bin/python experiments/startup_v20/s20/train20.py --run <dir> --blend B1 --minutes 90 --envs 8
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import common20 as C20  # noqa: E402

REW = {'w_prog_mm': 0.02, 'w_prog_deg': 0.08, 'm_step': 1.0, 'm_useful': 1.5, 'm_weight': 1.0,
       'w_pitch': 0.6, 'pitch_free': 9.0, 'pitch_full': 15.0,        # parent's natural start lean: median 8-9 deg nose down (DEV P1)
       'w_rate': 0.4, 'rate_lean_deg': 6.0, 'rate_free': 50.0, 'rate_full': 120.0,
       'w_back': 0.6, 'back_free': 1.0, 'back_full': 6.0,
       'w_eff': 0.03, 'fail_balance': 40.0, 'fail_other': 15.0, 'no_useful': 8.0, 'learn_s': 2.5, 'cont_s': 4.0}
CASES = {'initial': 0.45, 'restart': 0.30, 'turn': 0.25}       # turn-after-turn: evaluated, not trained (its ~25 s frozen prefix stalled the lockstep envs)
STRESS_P = {'nominal': 0.4, 'fwd': 0.2, 'fwd_lag': 0.2, 'back': 0.2}


def c2(x, free, full):
    return min(1.0, (max(0.0, x - free) / max(full - free, 1e-9)) ** 2)


class CorrEnv:
    """gymnasium env; built lazily inside each SubprocVecEnv worker."""

    def __init__(self, rank, blend, parent='t17p50'):
        import gymnasium as gym
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (28,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (C20.CORR['n_act'],), np.float32)
        self.metadata, self.render_mode, self.spec = {}, None, None
        self.rank, self.blend, self.parent = rank, blend, parent
        self.rng = np.random.default_rng([C20.SEEDS['TRAIN'], rank])
        self.ep_count = 0
        self.env = None
        self.stats = {'episodes': 0, 'balance_fail': 0, 'other_fail': 0, 'no_useful': 0, 'by_case': {}}

    def _build(self):
        import run20
        P = C20.PARENTS[self.parent]
        self.P = P
        self.env = run20.env_for(P['profile'], P['v_turn'])

    def _draw(self):
        r = self.rng
        case = r.choice(list(CASES), p=list(CASES.values()))
        stress = r.choice(list(STRESS_P), p=list(STRESS_P.values()))
        sign = 1.0 if r.uniform() < 0.5 else -1.0
        walk = lambda ts, hold: {'kind': 'walkstop', 'v': C20.V, 't_stop': ts, 'hold': hold}
        turn = lambda sg, hold: {'kind': 'turn', 'angle': sg * 90.0, 't_cmd': 0.0, 'hold': hold}
        if case == 'initial':
            seq, li = [walk(8.0, 1.0)], 0
        elif case == 'restart':
            seq, li = [walk(float(r.uniform(3.0, 6.0)), float(r.uniform(0.5, 2.0))), dict(walk(8.0, 1.0), heading='keep')], 1
        elif case == 'turn':
            seq, li = [walk(float(r.uniform(3.0, 6.0)), float(r.uniform(0.5, 2.0))), turn(sign, 3.0)], 1
        else:
            seq, li = [walk(float(r.uniform(3.0, 5.0)), 1.0), turn(sign, float(r.uniform(1.0, 3.0))), turn(-sign, 3.0)], 2
        return case, stress, seq, li

    def reset(self, seed=None, options=None):
        import seq4
        import eval15 as E15
        import common4 as C4
        if self.env is None:
            self._build()
        env = self.env
        while True:
            self.ep_count += 1
            case, stress, seq, li = self._draw()
            surf, grip = C20.SURFACES[int(self.rng.integers(2))]
            pl = C20.PLACEMENTS[int(self.rng.integers(2))]
            s = int(C20.SEEDS['TRAIN'] + 100000 * self.rank + self.ep_count)
            env.set_variant(blend=self.blend, stress=stress)
            env._corr_policy = 'train'
            cand = {'turn': self.P['turn'], 'walker': 'W', 'stop': 'S17'}
            for sg in seq:
                sg['walk_drv'], sg['stop_drv'] = seq4.drivers(cand, sg)
            c15 = C4.C17.cfg15()
            env.set_eval(pl, c15['robot']['mass_kg'], 'pi', E15.grip_mu(c15, grip, s), trace=False)
            env.set_cmd(C20.V)
            env.set_push(None)
            env.set_sequence(seq)
            self.obs_w, _ = env.reset(seed=s)
            self.case, self.li, self.done_prefix = case, li, True
            ok = True
            while env.si < li:                              # frozen prefix (no correction)
                env.corr_cmd = np.zeros(8)
                _, _, term, trunc, _ = self._frozen_step()
                if term or trunc:
                    ok = False
                    break
            if ok:
                break
        self.m = {'step': False, 'useful': False, 'weight': False, 'alt0': int(env.env.tracker.alt_steps)}
        self.prog_prev = 0.0
        self.R = 0.0
        return self._feat(), {}

    def _frozen_step(self):
        import seq4
        env = self.env
        d = env.driver()
        k = 'walker' if d in ('W', 'W_STR', 'WCHILD') else ('stop' if d == 'S17' else 'turn')
        a = seq4.pol(d).predict(env.view(self.obs_w, k)[None], deterministic=True)[0][0]
        out = env.step(a)
        self.obs_w = out[0]
        return out

    def _feat(self):
        from env20 import pi_features
        return pi_features(self.env)

    def _tick_reward(self, act):
        env, R = self.env, REW
        e = env.env
        S = env._sl
        g = e.gravity_robot()
        pitch = math.degrees(math.atan2(g[0], -g[2]))
        rate = math.degrees(float(e.gyro_robot()[1]))
        r = 0.0
        r -= R['w_pitch'] * c2(pitch, R['pitch_free'], R['pitch_full'])
        if pitch > R['rate_lean_deg']:
            r -= R['w_rate'] * c2(rate, R['rate_free'], R['rate_full'])
        r -= R['w_back'] * c2(-pitch, R['back_free'], R['back_full'])
        if act is not None:
            r -= R['w_eff'] * float(np.mean(np.square(act)))
        if S is not None and not S['done']:
            prog = env._progress(S)
            dp = prog - self.prog_prev
            self.prog_prev = prog
            r += (R['w_prog_deg'] if S['sign'] else R['w_prog_mm']) * dp
            alt = int(e.tracker.alt_steps) - self.m['alt0']
            if not self.m['step'] and alt >= 1:
                self.m['step'] = True
                r += R['m_step']
            if not self.m['weight'] and alt >= 2:
                self.m['weight'] = True
                r += R['m_weight']
            if not self.m['useful'] and prog >= (5.0 if S['sign'] else 10.0):
                self.m['useful'] = True
                r += R['m_useful']
        return r

    def _fail(self, info):
        v = (info or {}).get('v9') or {}
        stop = v.get('stop') or self.env._m.get('stop') or 'ended'
        bal = C20.is_balance(stop)
        self.stats['balance_fail' if bal else 'other_fail'] += 1
        return -(REW['fail_balance'] if bal else REW['fail_other'])

    def step(self, action):
        env = self.env
        act = np.clip(np.asarray(action, float), -1.0, 1.0)
        env.corr_cmd = C20.expand_corr(act)
        _, _, term, trunc, info = self._frozen_step()
        r = self._tick_reward(act)
        t = float(env.env.episode.t)
        done = False
        if term:
            r += self._fail(info)
            done = True
        elif trunc or env.si != self.li:
            done = True
        elif t >= REW['learn_s'] - 1e-9:                          # window over: frozen continuation to cont_s, credited here
            env.corr_cmd = np.zeros(8)
            while float(env.env.episode.t) < REW['cont_s'] - 1e-9:
                _, _, term, trunc, info = self._frozen_step()
                r += self._tick_reward(None)
                if term:
                    r += self._fail(info)
                    break
                if trunc or env.si != self.li:
                    break
            done = True
        if done:
            if not self.m['useful']:
                r -= REW['no_useful']
                self.stats['no_useful'] += 1
            self.stats['episodes'] += 1
            bc = self.stats['by_case'].setdefault(self.case, 0)
            self.stats['by_case'][self.case] = bc + 1
        self.R += r
        return self._feat(), float(r), bool(done), False, {'case': self.case, 'useful': self.m['useful']} if done else {}

    def close(self):
        pass

    def render(self):
        return None

    def get_wrapper_attr(self, name):
        return getattr(self, name)


def make(rank, blend):
    def _f():
        import gymnasium as gym
        import torch as th
        th.set_num_threads(1)
        sys.path.insert(0, str(Path(__file__).resolve().parent))

        class G(gym.Env):
            def __init__(self):
                self.c = CorrEnv(rank, blend)
                self.observation_space, self.action_space = self.c.observation_space, self.c.action_space

            def reset(self, seed=None, options=None):
                return self.c.reset(seed, options)

            def step(self, a):
                return self.c.step(a)

            def get_stats(self):
                return self.c.stats
        from stable_baselines3.common.monitor import Monitor
        return Monitor(G())
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--blend', default='B0')
    ap.add_argument('--minutes', type=float, default=90.0)
    ap.add_argument('--envs', type=int, default=8)
    ap.add_argument('--ckpt-every', type=int, default=150000)
    a = ap.parse_args()
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv
    th.set_num_threads(2)
    run = Path(a.run)
    (run / 'ckpts').mkdir(parents=True, exist_ok=True)
    vec = SubprocVecEnv([make(i, a.blend) for i in range(a.envs)], start_method='spawn')
    model = PPO('MlpPolicy', vec, n_steps=128, batch_size=512, n_epochs=5, learning_rate=3e-4, gamma=0.98, gae_lambda=0.95, clip_range=0.2,
                ent_coef=0.0, use_sde=True, sde_sample_freq=4, policy_kwargs={'net_arch': [64, 64], 'log_std_init': -1.5},
                seed=C20.SEEDS['TRAIN'], device='cpu', verbose=0)
    deadline = time.time() + 60 * a.minutes
    prog = run / 'train_progress.json'
    t0 = time.time()

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_ck = a.ckpt_every
            self.ep_r, self.ep_u = [], []

        def _on_step(self):
            for inf in self.locals.get('infos', []):
                if 'episode' in inf:
                    self.ep_r.append(float(inf['episode']['r']))
                if 'useful' in inf:
                    self.ep_u.append(float(inf['useful']))
            n = self.num_timesteps
            if n >= self.next_ck:
                self.next_ck += a.ckpt_every
                self.model.save(str(run / 'ckpts' / f'corr_{n // 1000}k.zip'))
                st = vec.env_method('get_stats')
                agg = {k: sum(s[k] for s in st) for k in ('episodes', 'balance_fail', 'other_fail', 'no_useful')}
                rec = {'timesteps': n, 'elapsed_min': round((time.time() - t0) / 60, 1), 'ep_reward_mean_last200': float(np.mean(self.ep_r[-200:])) if self.ep_r else None,
                       'useful_rate_last200': float(np.mean(self.ep_u[-200:])) if self.ep_u else None, 'env_totals': agg, 'ckpt': f'corr_{n // 1000}k.zip',
                       'at': time.strftime('%H:%M:%S')}
                hist = C20.load_json(prog, [])
                hist.append(rec)
                prog.write_text(json.dumps(hist, indent=1))
            return time.time() < deadline

    model.learn(total_timesteps=10 ** 9, callback=CB(), progress_bar=False)
    model.save(str(run / 'ckpts' / 'corr_final.zip'))
    st = vec.env_method('get_stats')
    (run / 'train_done.json').write_text(json.dumps({'timesteps': int(model.num_timesteps), 'minutes': round((time.time() - t0) / 60, 1), 'env_stats': st,
                                                     'blend': a.blend, 'rew': REW, 'cases': CASES, 'stress_p': STRESS_P, 'corr': C20.CORR}, indent=1, default=str))
    vec.close()


if __name__ == '__main__':
    main()
