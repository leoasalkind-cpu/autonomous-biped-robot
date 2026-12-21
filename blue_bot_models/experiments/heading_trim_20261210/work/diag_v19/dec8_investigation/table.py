import json, glob, os, numpy as np
L = "/home/leo/bluebot_walk_v13_ism330/logs/"
PRE = {'v19_sess_t17p50': 't17p50 (V19 session, V13-clr walk residual)', 'v19_sess_wp1000k': 'wp1000k (V19 session)',
       'v19_sess_w4000k': 'w4000k (V19 session)', 'v19_sess_w6000k': 'w6000k (V19 session)', 'v13_cl_str_4000k': 'V13 Straight 4000k'}
rows = []
for f in sorted(glob.glob(L + 'ppo_*_20261208_1[67]*.json'), key=lambda p: json.load(open(p)).get('started', '')):
    d = json.load(open(f)); a = d['args']; T = d.get('ticks') or []
    reh = 'rehearsal' in os.path.basename(f); kind = 'rehearsal (motion off)' if reh else 'floor'
    fw = (d.get('first_walking_tick') or {}).get('iso', '')[11:]
    if reh:
        g = d['summary']['gate']; ppo = d.get('ppo') or {}
        walked = '— (5 s, torque off)'; dirn = 'n/a'
        stop = f"gate {'PASS' if g['pass'] else 'FAIL'}" + ('' if g['pass'] else ': ' + ', '.join(k for k, v in g['checks'].items() if not v)) + f"; overruns {ppo.get('overruns')}, max age/gap {g['max_age_or_gap_ms']:.0f} ms"
    elif T:
        y = np.degrees(np.unwrap([x['yaw'] for x in T])); h = y[-1] - y[0]
        walked = f"{(d.get('fault_tick') or {}).get('t', T[-1]['t']):.2f} s"
        dirn = f"right ({h:+.1f}° at last tick)" if h < -5 else f"≈straight ({h:+.1f}°)"
        stop = d['stop_reason'].replace('SAFETY STOP: ', '')
    else:
        walked = '0'; dirn = 'n/a'; stop = d['stop_reason'][:90]
    rows.append(f"| {d.get('started','')[11:19]} | {fw or '—'} | {PRE.get(a['walker'], a['walker'])} | {kind} | {walked} | {dirn} | {stop} | `{os.path.basename(f)}` |")
print("| launched | walk start | preset | type | walked | measured heading change | stop / result | log |\n|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
