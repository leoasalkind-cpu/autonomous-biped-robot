"""V18 follow-ups report: runs/gallery/index.html (reads the JSON results; SIMULATION ONLY)."""
import html
import json
import time
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / 'runs'
G = RUNS / 'gallery'


def J(p):
    p = RUNS / p
    return json.loads(p.read_text()) if p.exists() else None


def pct(k, n):
    return f'{k}/{n} ({100 * k / n:.0f}%)' if n else '-'


def ci(c):
    return f'{100 * c[0]:.0f}-{100 * c[1]:.0f}%'


def f(x, nd=1):
    return '-' if x is None else f'{x:.{nd}f}'


def table(head, rows):
    return ('<table><tr>' + ''.join(f'<th>{h}</th>' for h in head) + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
            + '</table>')


def build():
    H = []
    css = (":root{--bg:#fff;--fg:#1b1b1b;--mut:#5b5b5b;--line:#dcdcdc;--card:#f6f6f4;--ok:#15803d;--bad:#b91c1c}"
           "@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#151515;--fg:#ececec;--mut:#a8a8a8;--line:#333;--card:#1f1f1f;--ok:#4ade80;--bad:#f87171}}"
           "body{background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,Helvetica,Arial,sans-serif;max-width:1180px;margin:0 auto;padding:16px}"
           "h1{font-size:22px}h2{font-size:18px;margin-top:34px;border-bottom:1px solid var(--line);padding-bottom:4px}h3{font-size:15px;margin-bottom:4px}"
           ".ans{background:var(--card);border-radius:8px;padding:10px 14px;margin:10px 0}.ans h3{margin:0 0 4px}.mut{color:var(--mut)}"
           "table{border-collapse:collapse;font-size:12.5px;margin:8px 0;display:block;overflow-x:auto}td,th{border:1px solid var(--line);padding:3px 7px;text-align:left;white-space:nowrap}"
           "th{background:var(--card)}img{max-width:100%;background:#fff;border-radius:6px}video{width:100%;background:#000}")
    H.append(f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>BlueBot V18 follow-ups</title>"
             f"<style>{css}</style></head><body><h1>BlueBot V18 follow-ups: Pi-usable stop trigger, turn finish, raised swing reference</h1>"
             f"<p class='mut'>Built {time.strftime('%Y-%m-%d %H:%M')} | SIMULATION ONLY (MuJoCo, V8-V17 stack, 1.76 kg, Pi profile, bus / servo model, every protective stop) | "
             "tuning on DEV seeds, every choice frozen before the fresh seeds | every attempted episode counts | V17 is unchanged except its corrected lift headline.</p>")
    # ---------------------------------------------------------------- answers
    sf = J('stop/fresh_report.json')
    tf = J('turn/fresh_report.json')
    lr = J('lift/final_report.json')
    a = []
    if sf:
        r = sf['res3500|delay0.8']
        a.append(f"<div class='ans'><h3>1. Hybrid stop with Pi sensors</h3><b>The gain survives without the simulator's foot-load signal.</b> On 96 fresh matched stops "
                 f"S_hybrid_res 3500k completed the full stop + 8 s hold on <b>{sf['res3500|load']['success']}</b> with the simulator foot-load trigger, "
                 f"<b>{r['success']}</b> with a fixed 0.8 s delay and <b>{sf['res3500|sensor']['success']}</b> with the quiet-IMU-and-servo rule "
                 f"(v1 {sf['v1']['success']}, V15 {sf['V15']['success']}; untrained hybrid {sf['untrained|load']['success']} / {sf['untrained|delay0.8']['success']} / "
                 f"{sf['untrained|sensor']['success']}). No extra steps at any handoff. <b>Recommendation: the fixed 0.8 s delay</b> - the simplest trigger, "
                 "no thresholds to calibrate on the robot, and nothing better was found. Every remaining failure is sole slide.</div>")
    if tf:
        k3, e0 = tf['K3_PI+hybrid_stop'], tf['E0_existing']
        a.append(f"<div class='ans'><h3>2. End of the 90&deg; turn</h3><b>Both changes are needed and they add up.</b> Final heading within &plusmn;5&deg; for the whole hold "
                 f"AND a strict quiet hold, fresh seeds: existing finish {pct(e0['left']['success'], 96)} left / {pct(e0['right']['success'], 96)} right; "
                 f"closed-loop heading correction + improved stop <b>{pct(k3['left']['success'], 96)} left / {pct(k3['right']['success'], 96)} right</b>. "
                 "The existing finish failed the quiet hold on torso speed in almost every turn; the improved stop fixes that, and the heading correction "
                 "removes the ~4.6&deg; shortfall at brake onset.</div>")
    if lr:
        a.append(f"<div class='ans'><h3>3. Raised swing reference</h3>{lr['answer']}</div>")
    H += a
    # ---------------------------------------------------------------- STOP
    H.append('<h2>1. Hybrid stop: Pi-usable handoff trigger</h2>')
    ft = J('stop/frozen_triggers.json')
    H.append("<p>Starting point: S_hybrid_res checkpoint_3500k (V17). Before the handoff the hybrid is V15 alone, so the outcome depends only on WHEN the handoff "
             "happens. Triggers compared: <b>load</b> = the V17 simulator truth (both feet &ge; 0.25 BW for 0.1 s, &ge; 0.3 s after the command); <b>delay</b> = "
             "a fixed time after the command; <b>sensor</b> = only what the Pi controller sees, read from the policy's own simulated Pi observation: ISM330 gyro "
             "(208 Hz, 4 Hz low-pass, noise / bias, 5 % stale samples) and joint speeds from the round-robin servo position reads (2.4-3.1 reads per 50 Hz tick, "
             "each joint ~40-120 ms old). The LX-16A-type servos report position, voltage and temperature only - no load - so there is no foot-load signal on the Pi.</p>")
    dt = J('stop/dev_tune.json')
    if dt:
        H.append(f"<h3>DEV tuning (seed block 23100000, 96 stops)</h3><img src='stop_delay_dev.png' alt='handoff delay sweep'>"
                 f"<p>Sensor rules: 256 combinations scored offline from the recorded pre-handoff Pi traces (outcome of a handoff at the rule's fire time), the "
                 "top ones re-run exactly (exact within 1 of the prediction). Frozen before the fresh seeds: "
                 f"<code>{html.escape(json.dumps(ft['triggers']))}</code> (sensor = |gyro| &lt; 0.6 rad/s and every joint speed &lt; 0.8 rad/s for 0.2 s, "
                 "&ge; 0.3 s after the command, fallback 1.2 s). DEV: load 57, delay 0.8 s 60, sensor rule 60.</p>")
    if sf:
        rows = []
        lab = {'v1': 'v1 scripted stop', 'V15': 'V15 straight final', 'untrained|load': 'hybrid untrained, load', 'untrained|delay0.8': 'hybrid untrained, delay 0.8 s',
               'untrained|sensor': 'hybrid untrained, sensor', 'res3500|load': 'S_hybrid_res 3500k, load', 'res3500|delay0.8': '<b>S_hybrid_res 3500k, delay 0.8 s</b>',
               'res3500|sensor': 'S_hybrid_res 3500k, sensor'}
        for n, o in sf.items():
            bs = o['by_swing']
            sw = ' / '.join(f"{bs[s][0]}/{bs[s][1]}" if s in bs else '-' for s in ('left swing', 'right swing', 'double support'))
            hc = o.get('handoff_class')
            rows.append([lab[n], pct(o['success'], o['n']), ci(o['ci95']), o['protective'], sw, f(o['hold_slide_med_mm']), f(o['hold_speed_med_mmps']),
                         ' / '.join(f(x) for x in o['foot_slide_med_mm_LR']) if o.get('foot_slide_med_mm_LR') else '-',
                         ' / '.join(str(x) for x in o['foot_slide_over5_LR']) if o.get('foot_slide_over5_LR') else '-',
                         f"{hc['early']} / {hc['on_time']} / {hc['late']}" if hc else '-',
                         f"{o['handoff_class_success']['early']} / {o['handoff_class_success']['on_time']}" if hc else '-',
                         f(o.get('handoff_after_req_med_s'), 2), f"{o['extra_steps_after_handoff']}" if hc else '-', ', '.join(f'{k} {v}' for k, v in o['failed_checks'].items())])
        H.append("<h3>Fresh matched episodes (seed block 23700000, 96 stops each, same episodes for every row, existing 8 s hold rules)</h3>" + table(
            ['stop', 'full passes', '95% CI', 'protective', 'by command phase L swing / R swing / double', 'hold slide med mm', 'torso speed med mm/s',
             'slide per foot med L / R mm', 'feet > 5 mm L / R', 'handoff early / on time / late', 'passes early / on time', 'handoff after cmd med s',
             'extra steps after handoff', 'failed checks'], rows))
        H.append("<p class='mut'>Early = a foot below 0.25 BW at the handoff; late = more than 0.3 s after the simulator load condition. Early handoffs are common with the "
                 "delay and sensor triggers and mostly harmless; none caused an extra step.</p>")
    H.append("<h3>What happens in the failed left-swing stops</h3><img src='stop_left_swing_slide.png' alt='slide traces'>"
             "<p>All 19 failed left-swing stops (delay trigger) fail on sole slide only - no falls, no protective stops, torso quiet (median 3.4 mm/s). Both feet creep "
             "slowly through the whole hold (median 1.9 mm at 1 s, 3.0 mm at 2 s) and cross 5 mm between 1.7 and 8.7 s; the handoff itself adds ~2 mm. Failed "
             "stops more often needed a third step (6/19 vs 0/8 passes) or handed off with one foot still nearly unloaded (9/19 vs 1/8).</p>")
    for v in sorted((G / 'videos').glob('stop_*.mp4')):
        H.append(f"<h3>{html.escape(v.stem.replace('_', ' '))}</h3><p class='mut'>top = v1 scripted stop, bottom = S_hybrid_res 3500k + 0.8 s delay handoff; "
                 "live sole slide (mm, limit 5) and 0.5 s torso speed (mm/s, limit 10).</p><video controls preload='metadata' src='videos/{0}'></video>".format(v.name))
    # ---------------------------------------------------------------- TURN
    H.append('<h2>2. End of the 90&deg; turn (T_signed checkpoint_2500k)</h2>')
    H.append("<p>Score per direction: final heading within &plusmn;5&deg; for the whole hold AND the strict quiet hold (V15 rules: sole slide &le; 5 mm, 0.5 s torso speed "
             "&le; 10 mm/s, IMU rate &le; 0.10 rad/s, both feet loaded, no lift-off, drift, tilt). Changes: <b>closed-loop</b> = after the heading profile completes the "
             "walker keeps steering, a PI outer loop on its heading target (kp 0.5, ki 0.5, &plusmn;8&deg;) removes the stride-averaged error, and the brake waits until "
             "|0.5 s mean error| &le; 2&deg; and yaw rate &le; 5&deg;/s (IMU), timeout = V17's; <b>improved stop</b> = at brake onset the actions come from S_hybrid_res "
             "3500k, then the frozen 0.8 s delay handoff to the v1 stand controller (+0.15 residual); <b>turn-policy handoff</b> = T_signed keeps acting with the same "
             "handoff. Heading watchdog = deviation from the intended trajectory (simulation only, unchanged from V17).</p>")
    for tag, title in (('dev', 'DEV (block 23200000), single changes'), ('devK', 'DEV, combinations'), ('fresh', 'Fresh matched episodes (block 23800000), frozen variants')):
        rep = J(f'turn/{tag}_report.json')
        if not rep:
            continue
        rows = []
        for n, v in rep.items():
            for d in ('left', 'right'):
                o = v[d]
                rows.append([n if d == 'left' else '', d, pct(o['success'], o['n']), ci(o['ci95']), o['heading_ok'], o['protective'],
                             f"{f(o['err_brake']['median'])} / {f(o['err_feet']['median'])} / {f(o['err_stand']['median'])} / {f(o['err_end']['median'])}",
                             f(o['err_end']['abs_p90']), f(o['cmd_to_brake_s']), f(o['settle_s']), f(o['displacement_m'], 2), f(o['hold_speed_mmps']), o['brake_timeouts'],
                             ', '.join(f'{k} {c}' for k, c in o['strict_failed'].items() if k not in ('no_fall_or_protective_stop', 'standing_within_limit', 'hold_completed',
                                                                                                    'both_feet_loaded', 'no_liftoffs', 'drift'))])
        H.append(f'<h3>{title}</h3>' + table(['variant', 'dir', 'heading &plusmn;5 + quiet hold', '95% CI', 'heading &plusmn;5 only', 'protective',
                                               'heading error med: brake / feet settled / standing / end (deg)', '|end error| p90', 'command to brake s',
                                               'command to standing s', 'displacement m', 'hold torso speed mm/s', 'brake timeouts', 'quiet-hold failures'], rows))
    H.append("<img src='turn_heading_error.png' alt='heading error at brake onset, feet settled, standing, end of hold'>")
    # ---------------------------------------------------------------- LIFT
    H.append('<h2>3. Raised swing reference (V14 Lane B clearance checkpoint_13000k)</h2>')
    H.append("<p>The stepping reference's swing ankle lift (lift_m, currently 8.57 mm, scaled by the walking gate ~0.73) was raised with the policy frozen; measured joint "
             "ranges still clip every target, the &plusmn;1 residual clip, servo / bus model and every protective stop are unchanged. Mean ankle lift = the V16 definition. "
             "Original V16 evaluation rules, nominal (2 grips x 2 placements) and robust (pushes / conditions) sets, 8 seeds each (block 23300000). "
             "'broke' = the simulator's hardware-protection stop (foot impact above the break limit, overspeed while loaded, or leg penetration).</p><img src='lift_sweep.png'>")
    for fn, title in (('lift/sweep_report.json', 'Frozen policy, reference raised from the start'), ('lift/ramp_report.json', 'Frozen policy, reference ramped in at 3-5 s')):
        rep = J(fn)
        if not rep:
            continue
        rows = []
        for n, v in rep.items():
            for st in ('nominal', 'robust'):
                o = v[st]
                rows.append([n if st == 'nominal' else '', st, ' / '.join(f(x, 2) for x in o['lift_cm_LR']), f(o['steps_per_ep']), f(o['travel_m'], 2), f(o['slip_mm']),
                             o['falls'], o['balance_fail'], ', '.join(f'{k} {c}' for k, c in o['stops'].items()), ' / '.join(f(x, 2) for x in o['share_ge2cm_LR'])])
        H.append(f'<h3>{title}</h3>' + table(['reference', 'set', 'mean ankle lift L / R cm', 'completed forward steps / episode', 'distance m', 'slip mm', 'falls',
                                               'balance failures', 'stops', 'share of swings &ge; 2 cm L / R'], rows))
    H.append("<h3>Requested vs achieved ankle trajectories, consecutive left and right swings (frozen policy)</h3><img src='lift_traj_frozen.png'>")
    if lr:
        H.append(lr['html'])
    H.append("<h2>Files</h2><p class='mut'>runs/stop (dev_rows, dev_tune, frozen_triggers, fresh_rows, fresh_report, left_swing_probes, videos), runs/turn "
             "(dev / devK / fresh rows, variants, reports), runs/lift (sweep, ramp, final rows and reports, traj), runs/lift_pilot_20261205 (config, checkpoints, logs). "
             "Code: f18/.</p></body></html>")
    (G / 'index.html').write_text('\n'.join(H))
    print('built', G / 'index.html')


if __name__ == '__main__':
    build()
