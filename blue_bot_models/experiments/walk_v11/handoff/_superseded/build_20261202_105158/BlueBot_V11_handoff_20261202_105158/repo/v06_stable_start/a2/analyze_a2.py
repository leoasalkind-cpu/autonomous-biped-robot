#!/usr/bin/env python3
"""Summaries of diag_a2 (evaluation only) -> results/diag_a2.md + results/diag_a2_summary.json."""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
V6 = Path(__file__).resolve().parent.parent
R = json.loads((V6 / 'results' / 'diag_a2.json').read_text())
TR = json.loads((V6 / 'results' / 'diag_a2_traces.json').read_text())
rows = R['rows']
by = {}
for r in rows:
    by.setdefault(r['abl'], {})[(r['cell'], r['seed'])] = r
def ci(x):
    x = np.array([v for v in x if np.isfinite(v)], float)
    h = 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float('nan')
    return float(x.mean()), float(h)
K = ['st_surge_mm_06', 'st_vx_peak_06', 'st_pitch_max', 'st_pitch_min', 'st_rate_p_peak', 'st_roll_absmax', 'st_osc_p', 'st_t_first_lift', 'st_stance_load_max',
     'st_stop2s', 'unsafe', 'forward_m', 'st_alt_steps_3s']
S = {'ablations': {}, 'paired_vs_v05a': {}}
L = ['# V06-A2 diagnosis: why V06-A 350K reduced pitch but not the forward surge (evaluation only)\n',
     f"V06A2_PROBE seeds (6.0M+), robot start, 8 cells x 16 seeds, 8 s episodes; {len(R['unstandable'])} unstandable starts excluded (identical for all variants).\n",
     '## Ablations (mean; paired difference vs V05-A in brackets for surge / pitch / unsafe)\n',
     '| variant | surge 0-0.6 s mm | peak vx m/s | pitch+ deg | pitch- deg | pitch rate dps | roll deg | pitch osc | first lift s | stance load BW | stop 0-2 s | unsafe 8 s | forward 8 s m | alt steps by 3 s |',
     '|' + '---|' * 14]
for ab in ['ref', 'v05a', 'v06a', 'auth_0.5', 'auth_1.5', 'auth_2', 'auth_3', 'delay_0.1', 'delay_0.2', 'end_0.6', 'end_1.0', 'end_3.5',
           'only_hip', 'only_knee', 'only_ankle', 'only_hroll', 'no_ankle', 'cancel_sag_0.6']:
    if ab not in by:
        continue
    m = {k: ci([r[k] for r in by[ab].values()]) for k in K}
    keys = [k for k in by[ab] if k in by['v05a']]
    P = {k: ci([by[ab][s][k] - by['v05a'][s][k] for s in keys]) for k in ('st_surge_mm_06', 'st_pitch_max', 'unsafe', 'st_vx_peak_06')}
    S['ablations'][ab], S['paired_vs_v05a'][ab] = m, P
    L.append(f"| {ab} | {m['st_surge_mm_06'][0]:.1f} [{P['st_surge_mm_06'][0]:+.1f}] | {m['st_vx_peak_06'][0]:.3f} | {m['st_pitch_max'][0]:.2f} [{P['st_pitch_max'][0]:+.2f}] | "
             f"{m['st_pitch_min'][0]:.2f} | {m['st_rate_p_peak'][0]:.1f} | {m['st_roll_absmax'][0]:.2f} | {m['st_osc_p'][0]:.2f} | {m['st_t_first_lift'][0]:.2f} | "
             f"{m['st_stance_load_max'][0]:.2f} | {m['st_stop2s'][0]:.3f} | {m['unsafe'][0]:.3f} [{P['unsafe'][0]:+.3f}] | {m['forward_m'][0]:.3f} | {m['st_alt_steps_3s'][0]:.1f} |")
# traces
NT = 125
TT = np.round(np.arange(1, NT + 1) * 0.02, 4)


def pad(v):
    v = np.array(v, float)
    o = np.full((NT,) + v.shape[1:], np.nan)
    o[:min(NT, len(v))] = v[:NT]
    return o


def mean_trace(name, key, idx=None):
    arr = np.array([pad(tr[key]) for tr in TR[name]])
    if idx is not None:
        arr = arr[:, :, idx]
    return np.nanmean(arr, axis=0), TT


out = {}
for name in ('ref', 'v05a', 'v06a'):
    x, t = mean_trace(name, 'x')
    xc, _ = mean_trace(name, 'xc')
    vx = np.gradient(x, t); ax = np.gradient(vx, t)
    p, _ = mean_trace(name, 'pitch')
    out[name] = {'t': t.tolist(), 'x_mm': (1000 * x).tolist(), 'xc_mm': (1000 * xc).tolist(), 'vx': vx.tolist(), 'ax': ax.tolist(), 'pitch': p.tolist()}
    for key in ('roll', 'rate_p', 'rate_r', 'load_l', 'load_r', 'w', 'c_surge', 'c_att', 'sat'):
        out[name][key] = mean_trace(name, key)[0].tolist()
    for key in ('q', 'cmd_tgt', 'applied', 'a_base', 'delta'):
        out[name][key] = mean_trace(name, key)[0].tolist()
S['mean_traces'] = out
t = np.array(out['v06a']['t'])
early = t <= 0.6
win = t <= 2.5
v5, v6 = out['v05a'], out['v06a']
# authority / timing
D = np.abs(np.array([pad(tr['delta']) for tr in TR['v06a']]))
tt = TT
A6 = np.abs(np.array([pad(tr['a_base']) for tr in TR['v06a']]))
from v06_startup import K
groups = {'hip pitch': [1, 5], 'knee': [2, 6], 'ankle': [3, 7], 'hip roll': [0, 4]}
L.append('\n## Correction authority and timing (V06-A 350K, mean |K w delta| in action units; 1 unit = 14.3 deg of joint target)\n')
L.append('| joint group | mean 0-0.3 s | mean 0.3-0.6 s | mean 0.6-1.5 s | share of ticks at >= 95 % of authority (0-0.6 s) | V05-A residual |a_base| 0-0.6 s |')
L.append('|---|---|---|---|---|---|')
for g, idx in groups.items():
    seg = lambda lo, hi: float(np.nanmean(D[:, (tt > lo) & (tt <= hi)][:, :, idx]))
    satf = float(np.nanmean(D[:, tt <= 0.6][:, :, idx] >= 0.95 * K))
    L.append(f"| {g} | {seg(0, 0.3):.3f} | {seg(0.3, 0.6):.3f} | {seg(0.6, 1.5):.3f} | {satf:.3f} | {float(np.nanmean(A6[:, tt <= 0.6][:, :, idx])):.3f} |")
S['authority'] = {g: {'mean_0_0.6': float(D[:, tt <= 0.6][:, :, idx].mean()), 'sat_frac_0_0.6': float(np.nanmean(D[:, tt <= 0.6][:, :, idx] >= 0.95 * K))} for g, idx in groups.items()}
# cost landscape: saturation of the surge cost over the window
satw = {nm: float(np.mean([np.mean(np.array(tr['sat'])[np.array(tr['t']) <= 2.5]) for tr in TR[nm]])) for nm in ('v05a', 'v06a')}
cs = {nm: float(np.mean([np.sum(tr['c_surge']) for tr in TR[nm]])) for nm in ('v05a', 'v06a')}
ca = {nm: float(np.mean([np.sum(tr['c_att']) for tr in TR[nm]])) for nm in ('v05a', 'v06a')}
cs06 = {nm: float(np.mean([np.sum(np.array(tr['c_surge'])[np.array(tr['t']) <= 0.6]) for tr in TR[nm]])) for nm in ('v05a', 'v06a')}
first_sat = []
for tr in TR['v05a']:
    s_ = np.array(tr['sat']); tt_ = np.array(tr['t'])
    first_sat.append(float(tt_[np.argmax(s_ > 0)]) if s_.any() else float('nan'))
x_end = {nm: float(np.mean([1000 * (tr['x'][min(len(tr['x']) - 1, 124)] - tr['xc'][min(len(tr['xc']) - 1, 124)]) for tr in TR[nm]])) for nm in ('v05a', 'v06a')}
S['cost'] = {'surge_saturated_share_of_window': satw, 'surge_cost_per_episode': cs, 'att_cost_per_episode': ca, 'surge_cost_0_0.6': cs06,
             'median_first_saturation_s_v05a': float(np.nanmedian(first_sat)), 'x_minus_xcmd_at_2.5s_mm': x_end}
L.append('\n## Startup cost landscape seen by V06-A (its own reward terms, recomputed per tick)\n')
L.append(f"- surge cost saturated (CoM >= 30 mm ahead of the commanded distance) on **{100 * satw['v05a']:.0f} %** of the 2.5 s window for V05-A and "
         f"**{100 * satw['v06a']:.0f} %** for V06-A 350K; it saturates at a median t = {np.nanmedian(first_sat):.2f} s and stays saturated: at 2.5 s the "
         f"CoM is still {x_end['v05a']:.0f} mm (V05-A) / {x_end['v06a']:.0f} mm (V06-A) ahead of the commanded distance.")
L.append(f"- surge cost per startup: V05-A {cs['v05a']:.1f}, V06-A {cs['v06a']:.1f} (of which 0-0.6 s: {cs06['v05a']:.1f} / {cs06['v06a']:.1f}); attitude cost: "
         f"{ca['v05a']:.1f} / {ca['v06a']:.1f}.")
# when does the lunge happen
i_v = int(np.argmax(np.array(v5['vx'])[early])); i_a = int(np.argmax(np.array(v5['ax'])[early]))
S['timing'] = {'v05a_t_peak_vx': float(t[early][i_v]), 'v05a_t_peak_ax': float(t[early][i_a]), 'v05a_peak_vx': float(np.array(v5['vx'])[early][i_v]),
               'v06a_peak_vx': float(np.max(np.array(v6['vx'])[early]))}
L.append(f"\n## Timing of the lunge (mean traces)\n\n- V05-A: forward acceleration peaks at {t[early][i_a]:.2f} s, CoM velocity peaks at {t[early][i_v]:.2f} s "
         f"({np.array(v5['vx'])[early][i_v]:.3f} m/s); V06-A peak {S['timing']['v06a_peak_vx']:.3f} m/s.")
(V6 / 'results' / 'diag_a2_summary.json').write_text(json.dumps(S, default=float))
(V6 / 'results' / 'diag_a2.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
