#!/usr/bin/env python3
"""turn_90_v3 supervisor (SIMULATION ONLY, Mac; detached + resumable; refuses a duplicate launch).

    cd <repo> && nohup caffeinate -dims .venv/bin/python experiments/turn_models/turn_90_v3/t3/supervisor3.py --run v3_20261205 \
        > experiments/turn_models/turn_90_v3/logs/supervisor_v3_20261205.log 2>&1 &
    status: .venv/bin/python experiments/turn_models/turn_90_v3/t3/progress3.py --run v3_20261205

1 preflight     parent identities, the DEV frozen selection (profile), a 300-tick smoke of the training env, step-0 policy = the parent
2 training      train3.py (--hours active training from the first optimizer update), relaunched from its latest checkpoint if it dies (max 3)
3 checkpoints   every new checkpoint evaluated on the DEV seeds (frozen3's block, both directions); best = highest weaker-direction strict success
                (ties: fewer protective stops / falls, then earlier) -> runs/<run>/best/; the last checkpoint -> runs/<run>/final/
4 afterwards    final3.py (held-out FINAL comparison, walk-turn-stand-walk test, gallery, clips) if present
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common3 as C3  # noqa: E402

PY = sys.executable
HERE = Path(__file__).resolve().parent


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def preflight(run, scale):
    pf = run / 'preflight.json'
    if pf.exists() and json.loads(pf.read_text()).get('ok'):
        return json.loads(pf.read_text())
    out = {'parents': C3.verify_parents(), 'profile_scale': scale}
    import numpy as np
    import train3 as T3
    from stable_baselines3 import PPO
    env = T3.make_env_fn(scale, 0, 999)()
    m = PPO.load(C3.T_ZIP, device='cpu')
    obs, _ = env.reset(seed=4242)
    e = env.env                       # Monitor -> Turn3Env (gym .unwrapped would descend to the inner V05 env)
    e.set_eval('v7_cad', 1.76, 'pi', 0.9)
    e.set_cmd(0.025)
    e.set_push(None)
    e.set_turn({'t_cmd': 3.0, 'angle_deg': 90.0, 'hold': 3.0})
    obs, _ = env.reset(seed=4242)
    n, term, trunc = 0, False, False
    while n < 300 and not (term or trunc):
        a = m.predict(obs[None], deterministic=True)[0][0]
        obs, r, term, trunc, info = env.step(a)
        n += 1
    out['smoke'] = {'ticks': n, 'obs_dim': int(np.asarray(obs).shape[0]), 'policy_obs_dim': int(m.observation_space.shape[0]), 'turn_latched': e.turn is not None,
                    'plan_anchored': e.plan3 is not None}
    out['ok'] = bool(out['smoke']['obs_dim'] == out['smoke']['policy_obs_dim'] and out['smoke']['turn_latched'] and n >= 150)
    pf.write_text(json.dumps(out, indent=1) + '\n')
    return out


def eval_ckpt(run, stem, scale, workers, seeds):
    import eval3 as E
    T = E.tasks({stem.name: {'zip': str(stem) + '.zip', 'scale': scale, 'stop': 'turn_handoff'}}, 'DEV', seeds)
    rows = E.pool_run(T, workers)
    S = E.summarize(rows)[stem.name]
    (run / 'dev_evals').mkdir(exist_ok=True)
    (run / 'dev_evals' / f'{stem.name}.json').write_text(json.dumps({'summary': S, 'rows': rows}, default=float))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--hours', type=float, default=3.0)
    ap.add_argument('--n-envs', type=int, default=8)
    ap.add_argument('--eval-workers', type=int, default=2)
    ap.add_argument('--dev-seeds', type=int, default=12)
    a = ap.parse_args()
    run = C3.RUNS / a.run
    run.mkdir(parents=True, exist_ok=True)
    lock = run / 'supervisor.pid'
    if lock.exists() and alive(lock.read_text().strip()) and int(lock.read_text().strip()) != os.getpid():
        raise SystemExit(f'supervisor already running (PID {lock.read_text().strip()}) - not launching a duplicate')
    lock.write_text(str(os.getpid()))
    st_f = run / 'supervisor_state.json'
    st = json.loads(st_f.read_text()) if st_f.exists() else {'evaluated': {}, 'best': None, 'restarts': 0, 'phase': 'start'}

    def save():
        st_f.write_text(json.dumps(st, indent=1, default=float) + '\n')
    sel = json.loads((C3.RESULTS / 'frozen_dev_selection.json').read_text())
    scale = float(sel['scale'])
    cfgf = run / 'config.json'
    if not cfgf.exists():
        import train3 as T3
        cfgf.write_text(json.dumps({'experiment': 'turn_90_v3', 'parent': {'turn': C3.T_ZIP, 'turn_sha256': C3.T_SHA, 'stop_K3': C3.S_ZIP, 'stop_sha256': C3.S_SHA,
                                    'finish': C3.K3['fin'], 'handoff': C3.K3['stop']['trigger']}, 'profile': sel['selected'], 'profile_scale': scale,
                                    'selection': sel, 'stop_structure': C3.K1_STOP, 'train_overrides': T3.TRAIN_OVERRIDES, 'stop_reward': T3.STOP_REWARD,
                                    'ppo': T3.PPO, 'critic_warmup': T3.WARMUP, 'hours': a.hours, 'n_envs': a.n_envs,
                                    'dev_block': C3.SEEDS['DEV'], 'final_block': C3.SEEDS['FINAL'], 'created': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1) + '\n')
    log(f'supervisor PID {os.getpid()} run {run} profile {sel["selected"]} (x{scale})')
    st['phase'] = 'preflight'
    save()
    pf = preflight(run, scale)
    log(f'preflight: {json.dumps(pf)}')
    if not pf.get('ok'):
        st['phase'] = 'preflight FAILED'
        save()
        raise SystemExit('preflight failed - nothing trained')
    st['phase'] = 'training'
    save()
    proc = None
    tlog = Path(str(C3.EXP / 'logs' / f'train_{a.run}.log'))
    while True:
        done = (run / 'TRAINING_DONE.json').exists()
        if not done and (proc is None or proc.poll() is not None):
            if proc is not None:
                st['restarts'] += 1
                log(f'train3 exited (code {proc.returncode}) before the budget - restart {st["restarts"]}')
                if st['restarts'] > 3:
                    st['phase'] = 'training FAILED (too many restarts)'
                    save()
                    break
            proc = subprocess.Popen([PY, str(HERE / 'train3.py'), '--run', a.run, '--n-envs', str(a.n_envs), '--hours', str(a.hours)],
                                    stdout=open(tlog, 'a'), stderr=subprocess.STDOUT, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
            st['train_pid'] = proc.pid
            save()
            log(f'train3 PID {proc.pid} -> {tlog}')
        # evaluate new checkpoints
        state = json.loads((run / 'state.json').read_text()) if (run / 'state.json').exists() else {'checkpoints': []}
        for c in state['checkpoints']:
            if c['stem'] in st['evaluated']:
                continue
            stem = run / 'checkpoints' / c['stem']
            if not Path(str(stem) + '_vecnormalize.pkl').exists():
                continue
            log(f'DEV evaluation of {c["stem"]} ({c["steps"]:,} steps, {c["active_min"]} active min)')
            S = eval_ckpt(run, stem, scale, a.eval_workers, a.dev_seeds)
            prot = sum(v for k, v in S['both']['classes'].items() if k.startswith('protective') or k == 'fall')
            st['evaluated'][c['stem']] = {'steps': c['steps'], 'active_min': c['active_min'], 'left': S['left']['success'], 'right': S['right']['success'],
                                          'n_dir': S['left']['n'], 'weaker_rate': S['weaker_rate'], 'protective': prot, 'tag': c['tag']}
            b = st['best']
            key = lambda r: (-r['weaker_rate'], r['protective'], r['steps'])
            if b is None or key(st['evaluated'][c['stem']]) < key(st['evaluated'][b]):
                st['best'] = c['stem']
                bd = run / 'best'
                if bd.exists():
                    shutil.rmtree(bd)
                bd.mkdir()
                for suf in ('.zip', '_vecnormalize.pkl'):
                    shutil.copy2(str(stem) + suf, bd / (c['stem'] + suf))
                (bd / 'BEST.json').write_text(json.dumps({'checkpoint': c['stem'], **st['evaluated'][c['stem']]}, indent=1) + '\n')
            log(f"  {c['stem']}: left {S['left']['success']}/{S['left']['n']} right {S['right']['success']}/{S['right']['n']} protective {prot} | best {st['best']}")
            save()
        if done and (proc is None or proc.poll() is not None) and all(c['stem'] in st['evaluated'] for c in state['checkpoints']):
            break
        time.sleep(30)
    if (run / 'TRAINING_DONE.json').exists():
        state = json.loads((run / 'state.json').read_text())
        last = state['checkpoints'][-1]['stem']
        fd = run / 'final'
        if fd.exists():
            shutil.rmtree(fd)
        fd.mkdir()
        for suf in ('.zip', '_vecnormalize.pkl'):
            shutil.copy2(str(run / 'checkpoints' / last) + suf, fd / (last + suf))
        (fd / 'FINAL.json').write_text(json.dumps({'checkpoint': last, **st['evaluated'].get(last, {})}, indent=1) + '\n')
        st['phase'] = 'final evaluation'
        save()
        f3 = HERE / 'final3.py'
        if f3.exists():
            log('final3.py: held-out comparison, restart test, gallery')
            r = subprocess.run([PY, str(f3), '--run', a.run], env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
            st['final3_code'] = r.returncode
        st['phase'] = 'DONE'
        save()
    log(f"supervisor finished: phase {st['phase']}, best {st['best']}")
    lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
