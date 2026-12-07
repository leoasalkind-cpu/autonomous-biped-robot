#!/usr/bin/env python3
"""V10 physical screen: collect the checkpoints for the A-vs-B floor trials, verify them offline, and build the Pi inputs (Mac only).

    .venv/bin/python experiments/walk_v10/physical/v10_collect.py              # after the pause; ~15 min (simulation checks)
    .venv/bin/python experiments/walk_v10/physical/v10_collect.py --quick      # smaller screen (tests)

Refuses to run while V10 is training (the checkpoint set could change underneath it).

1 COLLECT  per arm (A, B): the checkpoint chosen by V10's existing rule (runs/v10_X/best.json = the ELIGIBLE checkpoint with the highest
           mean dev-seed score10, from the monitor records in v10_state.json). Reported: exact step, sha256 of zip / normaliser / config,
           evaluation status (the monitor record: dev seeds x 2 mass placements x low + normal grips vs frozen V9-D), training budget
           (steps trained / 7.5M; DONE.json or PARTIAL). If an arm has no evaluated eligible checkpoint beyond checkpoint_0k (= V9-D
           itself), its newest COMPLETE checkpoint is evaluated offline here with the identical monitor procedure before it is proposed.
2 VERIFY   per chosen checkpoint (and frozen V9-B 6500k, the physical reference):
           a identity  - zip sha256 (what the Pi logs as policy.model_sha256), the controller stack (config identical to V9-D's outside the
                         reward block; same V05-A base + normaliser, V06-A2 startup module, K8, gait period, window) and parameter count;
           b replay    - an independent NumPy port of the full inference path (V05-A normalisation + base actor, V06-A2 startup module x w(t),
                         K8 x mirror-symmetric correction e, clip) reproduces the SB3 composite's ACTIONS and, driving the simulator
                         closed loop, its JOINT TARGETS on the same episodes (max differences reported);
           c tracking  - simulated joint target - measured joint position during 20 s walks (max / RMS per joint);
           d stops     - injected yaw (25 deg) and tilt (17 deg) disturbances trigger the simulator's Pi-threshold stops (heading 20 deg,
                         tilt 15 deg), and natural stop reasons / return-to-crouch outcomes over the screen episodes.
3 SCREEN   held-out simulation screen on a NEW seed block (V10_PHYS, disjoint from DEV / FINAL / CHECK): the 20 s Pi profile (0.010 m/s^2
           to 0.025 m/s), both mass placements, low + normal grips, every candidate on identical episodes. Simulation grips only.
4 EXPORT   physical/export_<stamp>/BlueBot_V10_Pi_inputs_<stamp>.tar.gz in the V9 Pi-inputs layout (v10/ package, runs/config_used.json,
           runs/v10_X/checkpoints/checkpoint_<N>k{.zip,_vecnormalize.pkl,_config.json}) + pi_check/ (NumPy walkers, test vectors,
           verify_on_pi.py, MANIFEST.json), plus TRIAL_PLAN.md, trial_log.csv and one insights_<walker>.txt template per checkpoint.
"""
import argparse
import hashlib
import json
import math
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
sys.path.insert(0, str(EXP / 'v10'))
sys.path.insert(0, str(HERE))
import common10 as C10  # noqa: E402
import v10_pause as VP  # noqa: E402

RUNS = EXP / 'runs'
V9B = PKG / 'experiments' / 'walk_v9' / 'runs' / 'v9_B' / 'checkpoints' / 'checkpoint_6500k'
BUDGET = 7_500_000
PHYS_SEED = 13_800_000                       # V10_PHYS: new block, disjoint from V10_DEV 13.1M, V10_FINAL 13.6M, V10_CHECK 13.05M, FRICTION 13.02M
SURFACES = ('parquet', 'regular_mat')
N_BASE = 106


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def walker_name(arm, steps):
    return f'v10_{arm.lower()}_{steps // 1000}k'


# ------------------------------------------------------------------------------------------------ 1 collect
def collect(quick, workers):
    out = {}
    for arm in ('A', 'B'):
        d = RUNS / f'v10_{arm}'
        st = json.loads((d / 'v10_state.json').read_text())
        recs = {c['checkpoint']: c for c in st['checkpoints']}
        best = json.loads((d / 'best.json').read_text()) if (d / 'best.json').exists() else None
        s = VP.arm_status(RUNS, arm)
        done = (d / 'DONE.json').exists()
        info = {'arm': arm, 'run_dir': str(d.relative_to(PKG)), 'state': 'complete' if done else 'PARTIAL',
                'trained_steps_saved': s['latest_complete_steps'], 'budget_steps': BUDGET,
                'budget_fraction': round(s['latest_complete_steps'] / BUDGET, 3), 'checkpoints_evaluated': len(recs),
                'rule': 'V10 existing rule: ELIGIBLE (walking-stop rate <= V9-D + 0.05 in low and in normal grip) with the highest mean dev-seed score10'}
        if best and best['checkpoint'] != 'checkpoint_0k':
            ck = best['checkpoint']
            rec = recs[ck]
            info['evaluation'] = 'monitor-evaluated during training'
        else:
            ck = s['latest_complete']
            print(f'[collect] V10-{arm}: no evaluated eligible checkpoint beyond V9-D - evaluating {ck} offline with the monitor procedure', flush=True)
            rec = offline_monitor(d / 'checkpoints' / ck, workers)
            info['evaluation'] = 'evaluated offline by v10_collect (identical monitor procedure)'
            if rec['verdict'] != 'ELIGIBLE':
                info['blocked'] = f'{ck} is {rec["verdict"]}: not proposed for physical use'
        stem = d / 'checkpoints' / ck
        ok, why = VP.complete(stem)
        if not ok:
            raise SystemExit(f'V10-{arm} chosen {ck} is not a complete checkpoint: {why}')
        steps = int(ck.split('_')[1][:-1]) * 1000
        info.update({'checkpoint': ck, 'steps': steps, 'walker': walker_name(arm, steps), 'stem': str(stem.relative_to(PKG)),
                     'zip_sha256': sha(str(stem) + '.zip'), 'vecnormalize_sha256': sha(str(stem) + '_vecnormalize.pkl'),
                     'config_sha256': sha(str(stem) + '_config.json'), 'verdict': rec['verdict'],
                     'dev_score10': round(rec['score'], 4), 'dev_score10_v9d': round(rec['score_base'], 4),
                     'dev_episodes': {g: rec[g]['cand']['n'] for g in ('low', 'normal')},
                     'dev': {g: {k: round(rec[g]['cand'][k], 4) for k in ('travel_m', 'xt_peak_m', 'xt_final_abs_m', 'stopped', 'bilateral', 'slip_rate', 'ret_success')} for g in ('low', 'normal')},
                     'dev_v9d': {g: {k: round(rec[g]['base'][k], 4) for k in ('travel_m', 'xt_peak_m', 'xt_final_abs_m', 'stopped', 'bilateral', 'slip_rate', 'ret_success')} for g in ('low', 'normal')},
                     'held_out_final_v10': 'not run (V10 sequence paused before its final)'})
        info['label'] = f"V10-{arm} {steps // 1000}k" + ('' if done else f' (PARTIAL: {s["latest_complete_steps"] / 1e6:.1f}M of {BUDGET / 1e6:.1f}M steps)')
        out[arm] = info
    return out


def offline_monitor(stem, workers):
    import v10_eval as VE
    cfg = json.loads((RUNS / 'config_used.json').read_text())
    pool = VE.pool(workers)
    s = VE.seeds('V10_DEV', cfg['train']['monitor_seeds'])
    cand = f'V10:{stem}.zip'
    rec = {'checkpoint': stem.name, 'steps': int(stem.name.split('_')[1][:-1]) * 1000}
    eligible, scores = True, []
    for g in cfg['friction']['rank_grips']:
        rows = VE.evaluate([cand, 'V9D'], g, s, pool)
        c, b = VE.summarize(rows, cand), VE.summarize(rows, 'V9D')
        rec[g] = {'cand': c, 'base': b}
        scores.append(c['score10'])
        eligible &= c['stopped'] <= b['stopped'] + cfg['select']['max_stop_increase'] + 1e-9
    pool.close()
    rec['score'] = float(np.mean(scores))
    rec['score_base'] = float(np.mean([rec[g]['base']['score10'] for g in cfg['friction']['rank_grips']]))
    rec['verdict'] = 'ELIGIBLE' if eligible else 'NOT_ELIGIBLE'
    return rec


# ------------------------------------------------------------------------------------------------ NumPy port of the V8 composite
def _mlp_npz(policy, n_in, path, mirror_maps=None):
    lin = [m for m in policy.mlp_extractor.policy_net if hasattr(m, 'weight')] + [policy.action_net]
    acts = {type(m).__name__ for m in policy.mlp_extractor.policy_net if not hasattr(m, 'weight')}
    if acts != {'ELU'}:
        raise SystemExit(f'unexpected activation {acts}')
    w = {}
    for i, layer in enumerate(lin):
        W = layer.weight.detach().numpy().astype(np.float64)
        w[f'W{i}'] = W[:, :n_in] if i == 0 else W
        w[f'b{i}'] = layer.bias.detach().numpy().astype(np.float64)
    sd = policy.state_dict()
    mir = bool(getattr(policy, 'mirror', False))
    if mir:
        op, os_ = sd['obs_perm'].numpy()[:n_in], sd['obs_sign'].numpy()[:n_in].astype(np.float64)
        if np.any(op >= n_in):
            raise SystemExit('mirror permutation leaves the actor inputs')
        ap, as_ = sd['act_perm'].numpy(), sd['act_sign'].numpy().astype(np.float64)
    else:
        op, os_, ap, as_ = np.arange(n_in), np.ones(n_in), np.arange(8), np.ones(8)
    np.savez(path, **w, obs_perm=op, obs_sign=os_, act_perm=ap, act_sign=as_, mirror=np.array(mir), n_layers=np.array(len(lin)))
    return path


class NpActor:
    def __init__(self, path):
        z = np.load(path)
        n = int(z['n_layers'])
        self.W, self.b = [z[f'W{i}'] for i in range(n)], [z[f'b{i}'] for i in range(n)]
        self.p, self.s, self.ap, self.as_, self.mirror = z['obs_perm'], z['obs_sign'], z['act_perm'], z['act_sign'], bool(z['mirror'])

    def _f(self, x):
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = W @ x + b
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return self.W[-1] @ x + self.b[-1]

    def __call__(self, x):
        m = self._f(x)
        if self.mirror:
            m = 0.5 * (m + self._f(x[self.p] * self.s)[self.ap] * self.as_)
        return m


def window(t, full=1.5, end=2.5):
    if t <= full:
        return 1.0
    if t >= end:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (t - full) / (end - full)))


class NpComposite:
    """a = clip(a_V05A + K_s w(t) d_A2 + K8 e, -1, 1); a_V05A = clip(base(norm(obs))), d_A2 = clip(startup(x)), e = clip(residual(x)),
    x = [norm(obs)[:106], w(t), min(t, 2.5) / 2.5, a_V05A]; norm = V05-A's frozen VecNormalize: clip((obs - mean) / sqrt(var + eps), +-clip)."""

    def __init__(self, folder):
        f = Path(folder)
        self.spec = json.loads((f / 'controller.json').read_text())
        z = np.load(f / 'base_norm.npz')
        self.mean, self.var, self.clip, self.eps = z['mean'], z['var'], float(z['clip_obs']), float(z['epsilon'])
        self.base, self.su, self.res = NpActor(f / 'base_actor.npz'), NpActor(f / 'startup_actor.npz'), NpActor(f / 'residual_actor.npz')
        self.ks, self.k8 = float(self.spec['k_startup']), float(self.spec['k8'])

    def act(self, raw_obs, t):
        bn = np.clip((np.asarray(raw_obs, float) - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        a_b = np.clip(self.base(bn[:N_BASE]), -1, 1)
        w = window(t)
        x = np.concatenate([bn[:N_BASE], [w, min(t, 2.5) / 2.5], a_b])
        d = np.clip(self.su(x), -1, 1) if w > 0 else np.zeros(8)
        e = np.clip(self.res(x), -1, 1)
        return np.clip(a_b + self.ks * w * d + self.k8 * e, -1, 1), {'a_base': a_b, 'd_s': d, 'e': e, 'w': w}


def build_portable(stem, out_dir, env):
    """NumPy walker folder for one V8-stack checkpoint (base / startup from the env's own frozen modules, residual from the zip)."""
    from stable_baselines3 import PPO
    out_dir.mkdir(parents=True, exist_ok=True)
    vn = env.base.vn
    np.savez(out_dir / 'base_norm.npz', mean=vn.obs_rms.mean, var=vn.obs_rms.var, clip_obs=np.array(vn.clip_obs), epsilon=np.array(vn.epsilon))
    _mlp_npz(env.base.model.policy, N_BASE, out_dir / 'base_actor.npz')
    _mlp_npz(env.su.model.policy, N_BASE + 10, out_dir / 'startup_actor.npz')
    pol = PPO.load(str(stem) + '.zip', device='cpu').policy
    _mlp_npz(pol, N_BASE + 10, out_dir / 'residual_actor.npz')
    spec = {'type': 'v8_composite', 'formula': 'a = clip(a_V05A + k_startup * w(t) * d_A2 + k8 * e, -1, 1)', 'k_startup': float(env.k_s), 'k8': float(env.k8),
            'window_s': [1.5, 2.5], 'inputs': '116 = V05-A-normalised obs[:106], w(t), min(t, 2.5) / 2.5, a_V05A[8]',
            'source_zip': str(Path(str(stem) + '.zip').relative_to(PKG)), 'source_zip_sha256': sha(str(stem) + '.zip')}
    (out_dir / 'controller.json').write_text(json.dumps(spec, indent=1) + '\n')
    return {f.name: sha(f) for f in sorted(out_dir.glob('*.npz'))}


# ------------------------------------------------------------------------------------------------ 2 verification
def make_env(seconds):
    from env_v10 import V10Env
    cfg_d = C10.v10_cfg_d('A')
    ticks = int(round(seconds / 0.02))
    cfg_d['robust']['v8']['episodes']['pi']['walk_ticks'] = ticks
    cfg_d['robust']['v10']['episode']['walk_ticks'] = ticks
    env = V10Env(cfg_d)
    C10.push_state(env)
    return env


class _Patch:
    """closed loop on the NumPy port ONLY: the env's frozen V05-A normaliser / base actor and V06-A2 module are replaced by the NumPy
    versions for the episode, and e comes from the NumPy residual, so every term of the composite the env applies is NumPy-computed."""

    def __init__(self, env, npc):
        self.env, self.npc = env, npc

    def __enter__(self):
        b, s, n = self.env.base, self.env.su, self.npc
        self.saved = (b.norm, b.act, s.delta)
        b.norm = lambda obs: np.clip((np.asarray(obs, float) - n.mean) / np.sqrt(n.var + n.eps), -n.clip, n.clip)
        b.act = lambda bn: np.clip(n.base(np.atleast_2d(bn)[0][:N_BASE]), -1, 1)[None]
        s.delta = lambda x: np.clip(n.su(np.asarray(np.atleast_2d(x)[0][:N_BASE + 10], float)), -1, 1)[None]
        return self

    def __exit__(self, *a):
        self.env.base.norm, self.env.base.act, self.env.su.delta = self.saved


def rollout(env, pol=None, npc=None, seed=0, mu=0.9, placement='v7_cad', inject=None, max_ticks=None):
    """one episode; actions from the SB3 policy (pol) or the NumPy composite (npc, closed loop with every module NumPy). Records raw obs,
    parts, composite action, joint target, measured joints."""
    if npc is not None:
        with _Patch(env, npc):
            return _rollout(env, None, npc, seed, mu, placement, inject, max_ticks)
    return _rollout(env, pol, None, seed, mu, placement, inject, max_ticks)


def _rollout(env, pol, npc, seed, mu, placement, inject, max_ticks):
    env.set_eval(placement, C10.EVAL_KG, 'pi', mu)
    obs, _ = env.reset(seed=seed)
    e = env.env
    rec = []
    n = 0
    while True:
        t = float(e.episode.t)
        raw = env._raw.copy()                              # the raw observation THIS tick's action is computed from
        if npc is not None:
            act = np.clip(npc.res(np.asarray(obs[:N_BASE + 10], float)), -1, 1)
        else:
            act = pol.predict(obs[None], deterministic=True)[0][0]
        if inject and n == inject['tick']:
            inject['fn'](env)
        obs, _, term, trunc, info = env.step(act)
        lp = env.last_parts
        qi = e.qpos_idx
        rec.append({'t': t, 'raw': raw, 'a': np.asarray(lp['a']).copy(), 'e': np.asarray(lp['e']).copy(), 'a_base': np.asarray(lp['a_base']).copy(),
                    'd_s': np.asarray(lp['d_s']).copy(), 'target': np.asarray(e.episode.target_buf[-1], float).copy(),
                    'q': (e.data.qpos[qi] - e.servo.joint_offset).copy()})
        n += 1
        if term or trunc or (max_ticks and n >= max_ticks):
            break
    return rec, info.get('v9', {})


def verify(picks, folders, quick):
    from stable_baselines3 import PPO
    out = {}
    env20 = make_env(20.0)
    seeds = [PHYS_SEED + 900 + k for k in range(2 if quick else 4)]
    for name, stem in picks.items():
        pol = PPO.load(str(stem) + '.zip', device='cpu')
        npc = NpComposite(folders[name])
        r = {'zip_sha256': sha(str(stem) + '.zip'), 'params': int(sum(p.numel() for p in pol.policy.parameters()))}
        cfg = json.loads(Path(str(stem) + '_config.json').read_text())
        ref = json.loads(Path(str(C10.V9D) + '_config.json').read_text())
        r['config_same_as_v9d_outside_reward'] = sorted(k for k in set(_flat(cfg)) | set(_flat(ref)) if _flat(cfg).get(k) != _flat(ref).get(k)
                                                        and not k.startswith(('robust.v9.', 'robust.v10.')))
        r['stack'] = {'k8': env20.k8, 'k_startup': env20.k_s, 'gait_period': cfg['reference']['period'], 'window_end_s': 2.5,
                      'v05a_vecnormalize_sha256': sha(C10.C9.CM8.PARENT_FILES['v05a_vecnormalize'])[:16]}
        # b: open loop (same obs) and closed loop (NumPy drives the simulator) vs the SB3 composite
        da_open, de_open, dt_closed, da_closed, first_div, tracking, ctrl_div = 0.0, 0.0, 0.0, 0.0, [], [], []
        for k, sd in enumerate(seeds):
            mu = (0.45, 0.95)[k % 2]
            rec, v = rollout(env20, pol=pol, seed=sd, mu=mu)
            if k == 0:
                np.savez(Path(folders[name]) / 'test_vectors.npz', raw=np.array([x['raw'] for x in rec]), t=np.array([x['t'] for x in rec]),
                         a=np.array([x['a'] for x in rec]), target=np.array([x['target'] for x in rec]))
            for x in rec:
                a_np, parts = npc.act(x['raw'], x['t'])
                da_open = max(da_open, float(np.abs(a_np - x['a']).max()))
                de_open = max(de_open, float(np.abs(parts['e'] - x['e']).max()))
            rec2, _ = rollout(env20, npc=npc, seed=sd, mu=mu)
            n = min(len(rec), len(rec2))
            div = next((i for i in range(n) if np.abs(rec[i]['target'] - rec2[i]['target']).max() > 1e-4), None)
            first_div.append(div if div is not None else n)
            rec3, _ = rollout(env20, pol=_Noisy(pol), seed=sd, mu=mu)            # control: the SB3 controller vs itself + 1e-7 action noise
            n3 = min(len(rec), len(rec3))
            ctrl_div.append(next((i for i in range(n3) if np.abs(rec[i]['target'] - rec3[i]['target']).max() > 1e-4), n3))
            for i in range(n):
                dt_closed = max(dt_closed, float(np.abs(rec[i]['target'] - rec2[i]['target']).max()))
                da_closed = max(da_closed, float(np.abs(rec[i]['a'] - rec2[i]['a']).max()))
            q = np.array([x['q'] for x in rec])
            tg = np.array([x['target'] for x in rec])
            tracking.append(np.degrees(tg[1:] - q[1:]))                    # target issued at tick i vs measured one tick later
        tr = np.concatenate(tracking)
        r['replay'] = {'episodes': len(seeds), 'ticks_each_max': 1000, 'open_loop_max_action_diff': da_open, 'open_loop_max_e_diff': de_open,
                       'closed_loop_max_action_diff': da_closed, 'closed_loop_max_joint_target_diff_rad': dt_closed,
                       'closed_loop_ticks_identical_to_1e-4_rad': first_div,
                       'control_sb3_vs_sb3_plus_1e-7_noise_ticks_identical': ctrl_div,
                       'note': 'closed-loop separation after a few hundred ticks is contact chaos: the SB3 controller separates from itself the same way with 1e-7 action noise (control row); the open-loop agreement is the port check'}
        r['tracking_deg'] = {'joint_order': 'physical L hip roll, L hip pitch, L knee, L ankle, R hip roll, R hip pitch, R knee, R ankle (sim order)',
                             'max_abs': np.abs(tr).max(axis=0).round(2).tolist(), 'rms': np.sqrt((tr ** 2).mean(axis=0)).round(2).tolist()}
        r['stops'] = stop_injection(env20, pol, quick)
        out[name] = r
    return out


class _Noisy:
    def __init__(self, pol):
        self.pol, self.g = pol, np.random.default_rng(0)

    def predict(self, o, deterministic=True):
        a, _ = self.pol.predict(o, deterministic=True)
        return a + self.g.normal(0, 1e-7, a.shape).astype(a.dtype), None


def _flat(x, p=''):
    o = {}
    if isinstance(x, dict):
        for k, v in x.items():
            o.update(_flat(v, p + k + '.'))
    else:
        o[p] = x
    return o


def stop_injection(env, pol, quick):
    import mujoco

    def yaw25(en):
        d = en.env.data
        q = d.qpos[3:7].copy()
        r = np.zeros(4)
        mujoco.mju_axisAngle2Quat(r, np.array([0, 0, 1.0]), math.radians(25))
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, r, q)
        d.qpos[3:7] = out
        mujoco.mj_forward(en.env.model, d)

    def tilt17(en):
        d = en.env.data
        q = d.qpos[3:7].copy()
        r = np.zeros(4)
        mujoco.mju_axisAngle2Quat(r, np.array([0, 1.0, 0]), math.radians(17))
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, q, r)
        d.qpos[3:7] = out
        mujoco.mj_forward(en.env.model, d)

    res = {}
    for nm, fn in (('yaw +25 deg at 3 s', yaw25), ('pitch +17 deg at 3 s', tilt17)):
        rec, v = rollout(env, pol=pol, seed=PHYS_SEED + 950, mu=0.9, inject={'tick': 150, 'fn': fn})
        res[nm] = {'stop': v.get('stop') or 'none', 'stop_t_s': round(float(v.get('stop_t', float('nan'))), 3), 'walking_ticks': len(rec)}
    return res


# ------------------------------------------------------------------------------------------------ 3 screen
def screen(picks, quick, workers):
    import v10_eval as VE
    import v10_eval_ext as X
    pool = X.pool(workers)
    n = 4 if quick else 20
    seeds = list(range(PHYS_SEED, PHYS_SEED + n))
    rows = []
    for g in ('low', 'normal'):
        tasks = [{'policy': name, 'zip': str(stem) + '.zip', 'placement': pl, 'kg': kg, 'seed': s, 'grip': g, 'mu': VE.grip_mu(g, s), 'seconds': 20.0}
                 for s in seeds for pl, kg in C10.EVAL_PLACEMENTS for name, stem in picks.items()]
        rows += pool.map(X.run, tasks, chunksize=1)
    pool.close()
    summ = {}
    for name in picks:
        for g in ('low', 'normal', 'both'):
            R = [r for r in rows if r['policy'] == name and (g == 'both' or r['grip'] == g)]
            summ.setdefault(name, {})[g] = X.summarize(R)
    return rows, summ


# ------------------------------------------------------------------------------------------------ 4 export + trial documents
def export(col, ver, scr_summ, folders, stamp, quick):
    out = HERE / ('export_' + stamp + ('_quick' if quick else ''))
    out.mkdir(parents=True, exist_ok=True)
    stage = out / 'stage'
    for name in ('v10',):
        shutil.copytree(EXP / name, stage / name, ignore=shutil.ignore_patterns('__pycache__'))
    (stage / 'runs').mkdir(parents=True, exist_ok=True)
    shutil.copy2(RUNS / 'config_used.json', stage / 'runs' / 'config_used.json')
    for arm, c in col.items():
        dst = stage / 'runs' / f'v10_{arm}' / 'checkpoints'
        dst.mkdir(parents=True, exist_ok=True)
        for suf in ('.zip', '_vecnormalize.pkl', '_config.json'):
            shutil.copy2(PKG / (c['stem'] + suf), dst / (c['checkpoint'] + suf))
    pc = stage / 'pi_check'
    for name, f in folders.items():
        shutil.copytree(f, pc / name)
    shutil.copy2(HERE / 'verify_on_pi.py', pc / 'verify_on_pi.py')
    man = {'built': stamp, 'simulation_only_tools': True, 'layout': 'same as BlueBot_V9_Pi_inputs (v10/ package, runs/config_used.json, runs/v10_X/checkpoints/...)',
           'walkers': {c['walker']: {'label': c['label'], 'source_run': f"experiments/walk_v10/runs/v10_{arm}/checkpoints/{c['checkpoint']}.zip",
                                     'model_sha256 (Pi logs this as policy.model_sha256)': c['zip_sha256'], 'vecnormalize_sha256': c['vecnormalize_sha256'],
                                     'config_sha256': c['config_sha256'], 'steps': c['steps'], 'state': c['state'], 'budget_fraction': c['budget_fraction'],
                                     'evaluation': c['evaluation'], 'verdict': c['verdict']} for arm, c in col.items()},
           'pi_check_npz_sha256': {n: {k: v for k, v in ver[n]['npz'].items()} for n in folders},
           'files_sha256': {}}
    for p in sorted(stage.rglob('*')):
        if p.is_file():
            man['files_sha256'][str(p.relative_to(stage))] = sha(p)
    (pc / 'MANIFEST.json').write_text(json.dumps(man, indent=1) + '\n')
    tgz = out / f'BlueBot_V10_Pi_inputs_{stamp}.tar.gz'
    with tarfile.open(tgz, 'w:gz') as tf:
        for p in sorted(stage.rglob('*')):
            tf.add(p, arcname=str(p.relative_to(stage)), recursive=False)
    shutil.copy2(pc / 'MANIFEST.json', out / 'MANIFEST.json')
    shutil.rmtree(stage)
    return out, tgz, man


def trial_docs(out, tgz, col, ver, scr, stamp):
    order = [(col['A'], 'parquet'), (col['A'], 'regular_mat'), (col['B'], 'parquet'), (col['B'], 'regular_mat')]
    with open(out / 'trial_log.csv', 'w') as f:
        f.write('order,walker,label,model_sha256_expected,surface,video_file,trial_id,walking_ticks,walking_s,stop_reason,attempt_kind,model_sha256_logged,notes\n')
        for i, (c, s) in enumerate(order, 1):
            f.write(f"{i},{c['walker']},{c['label']},{c['zip_sha256']},{s},,,,,,,,\n")
    for c in col.values():
        (out / f"insights_{c['walker']}.txt").write_text(INSIGHTS.format(label=c['label'], walker=c['walker'], sha=c['zip_sha256'][:12], date=time.strftime('%d %B %Y')))


INSIGHTS = """BlueBot V10 insights | {label} | walker {walker} | model {sha} | {date}
Floor trials: up to 20 s walking, target 0.025 m/s, ramp 0.010 m/s^2, both covers, 1.806 kg. Fill every field; write "unknown" where a
quantity cannot be measured from the log or video. A blocked start with zero walking ticks is a blocked attempt, not a trial.

=== Bare parquet ===
Video file (slow motion):
Trial ID:
Pi log (ppo_floor_*.json):
Model sha256 printed by the Pi (first 12):
Walking ticks / walking duration (s):
Stop reason (exact message):
Unaided travel along the starting heading before first push / catch / stop (mm):
Sideways drift at that point, left + / right - (mm):
Heading change (deg):
Visible swing-foot drag (which foot, when):
Visible stance-foot slide:
Stance width (narrow / normal / wide; V or inverted-V legs?):
Forward / backward balance (lean direction, when):
First push or catch (time, direction):
Assisted travel after the first push (mm):
Finish (completed 20 s / protective stop / fall) and return to crouch:
Other observations:

=== Regular face of the mat ===
Video file (slow motion):
Trial ID:
Pi log (ppo_floor_*.json):
Model sha256 printed by the Pi (first 12):
Walking ticks / walking duration (s):
Stop reason (exact message):
Unaided travel along the starting heading before first push / catch / stop (mm):
Sideways drift at that point, left + / right - (mm):
Heading change (deg):
Visible swing-foot drag (which foot, when):
Visible stance-foot slide:
Stance width (narrow / normal / wide; V or inverted-V legs?):
Forward / backward balance (lean direction, when):
First push or catch (time, direction):
Assisted travel after the first push (mm):
Finish (completed 20 s / protective stop / fall) and return to crouch:
Other observations:

=== Comparison with V9-B 6500k (physical reference) ===
Better / same / worse on: forward travel, straightness, drag, stance width, balance:
Candidate V11 parent? (yes / no / unsure) and why:
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--allow-running', action='store_true', help='(tests) do not refuse while V10 runs')
    a = ap.parse_args()
    if VP.v10_tree('walk_v10')[2] and not a.allow_running:
        raise SystemExit('V10 is still running - pause it first (experiments/walk_v10/physical/v10_pause.py)')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    t0 = time.time()
    col = collect(a.quick, a.workers)
    picks = {col['A']['walker']: PKG / col['A']['stem'], col['B']['walker']: PKG / col['B']['stem'], 'v9_b_6500k': V9B}
    tmp = HERE / f'.portable_{stamp}'
    env = make_env(10.0)
    folders, npz = {}, {}
    for name, stem in picks.items():
        folders[name] = tmp / name
        npz[name] = build_portable(stem, folders[name], env)
    print(f'[collect] verifying {len(picks)} controllers (replay, tracking, stops) ...', flush=True)
    ver = verify(picks, folders, a.quick)
    for n in ver:
        ver[n]['npz'] = npz[n]
    print('[collect] held-out 20 s screen ...', flush=True)
    rows, summ = screen(picks, a.quick, a.workers)
    out, tgz, man = export(col, ver, summ, folders, stamp, a.quick)
    shutil.rmtree(tmp)
    rep = {'built': stamp, 'collect': col, 'verify': ver, 'screen': summ, 'minutes': round((time.time() - t0) / 60, 1), 'archive': str(tgz.relative_to(PKG)),
           'archive_sha256': sha(tgz)}
    (out / 'collect.json').write_text(json.dumps(rep, indent=1, default=float) + '\n')
    with open(out / 'screen_episodes.csv', 'w') as f:
        keys = [k for k in rows[0] if not isinstance(rows[0][k], (list, dict))]
        f.write(','.join(keys) + '\n')
        for r in rows:
            f.write(','.join(str(r[k]) for k in keys) + '\n')
    trial_docs(out, tgz, col, ver, summ, stamp)
    import v10_trial_docs as TD
    TD.write_plan(out, tgz, rep)
    print(f'[collect] done in {rep["minutes"]} min -> {out.relative_to(PKG)}', flush=True)
    TD.print_summary(rep)


if __name__ == '__main__':
    main()
