"""V21 end-of-run evaluation (SIMULATION ONLY): parent (V13 CL clearance 3500k) vs V21 best vs V21 final, each at level 0 (V13 reference)
and at the highest level reached, 2 cover placements x 6 seeds (held-out seed block 21900000), 15 s episodes; side-view videos
(parent | best | final, same seed) at the reached level. Writes runs/<run>/eval/eval21.json, REPORT_V21.md and *.mp4."""
import json
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
sys.path.insert(0, str(PKG / 'experiments' / 'walk_v9' / 'v9'))
SEED0 = 21900000


def _env():
    import train21
    from env_v21 import V21Env
    env = V21Env(train21.cfg_d())
    env.rank = 0
    return env


def episode(env, pol, L, seed, placement, capture=False):
    env.set_fixed_level(L)
    if hasattr(env, 'set_eval'):
        pass
    env.env.forced_mass = (placement, 1.76) if hasattr(env.env, 'forced_mass') else None
    o, _ = env.reset(seed=seed)
    yaw0 = float(env.env.yaw())
    cap = [] if capture else None
    while True:
        a = pol.predict(o[None], deterministic=True)[0][0]
        o, r, term, trunc, info = env.step(a)
        if cap is not None:
            cap.append(env.env.data.qpos.copy())
        if term or trunc:
            break
    out = dict(info.get('v21', {}))
    if cap is not None:
        out['_cap'] = cap
        out['_yaw0'] = yaw0
    return out


def summarize(rows):
    k = sum(1 for r in rows if r['completed'])
    return {'n': len(rows), 'completed': k, 'apex_med_mm': float(np.median([r['apex_med_mm'] for r in rows])),
            'step_len_med_mm': float(np.median([r['step_len_med_mm'] for r in rows])), 'pitch_abs_max_med_deg': float(np.median([r['pitch_abs_max_deg'] for r in rows])),
            'travel_med_m': float(np.median([r['travel_m'] for r in rows])), 'stops': {s: sum(1 for r in rows if r['stop'] == s) for s in {r['stop'] for r in rows if r['stop']}}}


def video(env, cols, L, seed, placement, out):
    import v9_video as V9V
    from PIL import Image
    V9V.VW, V9V.VH = 420, 320
    views = V9V.Views(env.env.model)
    caps = []
    for name, pol in cols:
        r = episode(env, pol, L, seed, placement, capture=True)
        caps.append((name, r))
    fd = out.parent / f'frames_{out.stem}'
    fd.mkdir(parents=True, exist_ok=True)
    n = max(len(c['_cap']) for _, c in caps)
    fi = 0
    for k in range(0, n, 2):                                   # 25 fps = real time (every 2nd 50 Hz tick)
        blocks = []
        for name, c in caps:
            q = np.asarray(c['_cap'][min(k, len(c['_cap']) - 1)])
            im = views.render(q, 'side', c['_yaw0'], np.asarray(c['_cap'][0][0:2]))
            lines = [(name, (20, 20, 20)), (f'level {L:.2f}  t {k * 0.02:4.1f} s  apex med {c["apex_med_mm"]:.0f} mm  step {c["step_len_med_mm"]:.0f} mm', (60, 60, 60))]
            if k >= len(c['_cap']) - 1 and c.get('stop'):
                lines.append((f"STOP: {c['stop']} at {c['seconds']:.1f} s", (185, 28, 28)))
            blocks.append(np.asarray(V9V.text(im, lines, size=11)))
            blocks.append(np.full((V9V.VH, 4, 3), 40, np.uint8))
        g = np.concatenate(blocks[:-1], axis=1)
        g = g[:g.shape[0] - g.shape[0] % 2, :g.shape[1] - g.shape[1] % 2]
        Image.fromarray(g.astype(np.uint8)).save(fd / f'f{fi:05d}.png')
        fi += 1
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '25', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23',
                    '-movflags', '+faststart', str(out)], check=True)
    shutil.rmtree(fd)
    return str(out)


def run_all(run, st):
    from stable_baselines3 import PPO
    run = Path(run)
    ev = run / 'eval'
    ev.mkdir(exist_ok=True)
    out = {'seed_block': SEED0, 'rows': {}, 'summary': {}, 'videos': [], 'errors': []}
    try:
        env = _env()
        pols = {'parent V13 CL clr 3500k': PPO.load(st['parent'], device='cpu')}
        if st.get('best'):
            pols[f"V21 best {st['best']['steps'] // 1000}k (L {st['best']['level']:.2f})"] = PPO.load(st['best']['stem'] + '.zip', device='cpu')
        pols[f"V21 final {st['final']['steps'] // 1000}k (L {st['final']['level']:.2f})"] = PPO.load(st['final']['stem'] + '.zip', device='cpu')
        L_hi = max(st['best']['level'] if st.get('best') else 0.0, st['final']['level'])
        levels = sorted({0.0, L_hi, 1.0})
        for name, pol in pols.items():
            for L in levels:
                rows = [episode(env, pol, L, SEED0 + i, pl) for pl in ('v7_shell', 'v7_cad') for i in range(int(st.get('eval_seeds', 6)))]
                out['rows'][f'{name} @L{L:.2f}'] = rows
                out['summary'][f'{name} @L{L:.2f}'] = summarize(rows)
        (ev / 'eval21.json').write_text(json.dumps(out, indent=1, default=float))
        cols = list(pols.items())
        for L in sorted({L_hi, 1.0}):
            for i in range(int(st.get('eval_videos', 2))):
                p = ev / f'side_L{L:.2f}_seed{SEED0 + i}.mp4'
                try:
                    out['videos'].append(video(env, cols, L, SEED0 + i, 'v7_cad', p))
                except Exception:                              # noqa: BLE001
                    out['errors'].append(traceback.format_exc()[-800:])
    except Exception:                                          # noqa: BLE001
        out['errors'].append(traceback.format_exc()[-1500:])
    (ev / 'eval21.json').write_text(json.dumps(out, indent=1, default=float))
    L = ['# V21 human-like gait (SIMULATION ONLY)', '', f"Run `{run}`; parent `{st['parent']}`; final level {st['final']['level']}; best {st.get('best')}", '',
         '| policy @ level | completed | toe apex med (mm above rest) | step length med (mm) | max |pitch| med (deg) | travel med (m) | stops |', '|---|---|---|---|---|---|---|']
    for k, s in out['summary'].items():
        L.append(f"| {k} | {s['completed']}/{s['n']} | {s['apex_med_mm']:.1f} | {s['step_len_med_mm']:.1f} | {s['pitch_abs_max_med_deg']:.1f} | {s['travel_med_m']:.2f} | {s['stops']} |")
    L += ['', 'Videos:'] + [f'- `{v}`' for v in out['videos']] + ([''] + ['Errors:'] + out['errors'] if out['errors'] else [])
    (ev / 'REPORT_V21.md').write_text('\n'.join(L) + '\n')
    return {'summary': out['summary'], 'videos': out['videos'], 'errors': out['errors'], 'report': str(ev / 'REPORT_V21.md')}
