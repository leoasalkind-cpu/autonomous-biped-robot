"""Arc geometry of the current controller (reference variant, screen pairs, +-90 deg): intended vs actual torso path, one frame, mm.
Start frame: origin = torso at the turn command, x = initial forward, y = robot's left. Intended: R 0.30 m quarter circle, length 471 mm,
chord 424 mm, end (300, +-300) mm. Actual: torso path (raw, and low-passed over one gait cycle to remove the per-step lateral sway),
displacement at braking start and at HOLD_HOME, endpoint error, and the controller's own odometry (integral of its speed command).
OUTPUT results/stop_probe/arc_geometry.json, arc_geometry.png
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stop_probe as S  # noqa: E402


def q(v, p):
    return float(np.percentile(v, p)) if v else None


def main():
    rows = [r for r in json.loads((S.OUT / 'screen_rows.json').read_text()) if r.get('variant') == S.REF and abs(r['angle_deg']) == 90
            and r.get('standable') and r.get('geometry')]
    out = {'intended': {'radius_mm': 300, 'path_mm': 1000 * 0.30 * math.pi / 2, 'chord_mm': 1000 * 0.30 * math.sqrt(2), 'end_mm': [300, 300]}}
    for d in ('left', 'right', 'both'):
        rr = [r for r in rows if d == 'both' or r['direction'] == d]
        rh = [r for r in rr if r['outcome'] != 'stop']
        g = lambda k, src=rh: [r['geometry'][k] for r in src if r['geometry'].get(k) is not None]
        out[d] = {'n_reached_hold_or_end': len(rh), **{k: {'median': q(g(k), 50), 'p10': q(g(k), 10), 'p90': q(g(k), 90)} for k in
                  ('displacement_mm', 'path_smoothed_mm', 'path_raw_mm', 'endpoint_err_mm', 'odometry_at_brake_mm', 'odometry_end_mm',
                   'path_smoothed_at_brake_mm', 'displacement_at_brake_mm')},
                  'heading_at_brake_deg': {'median': q([r['heading_at_brake_deg'] for r in rh if r.get('heading_at_brake_deg') is not None], 50)},
                  'displacement_below_150mm': sum(1 for x in g('displacement_mm') if x < 150),
                  'endpoint_within_100mm': sum(1 for x in g('endpoint_err_mm') if x <= 100),
                  'endpoint_accuracy_vs_heading_success': {o: {'n': sum(r['outcome'] == o for r in rh),
                                                               'endpoint_err_median_mm': q([r['geometry']['endpoint_err_mm'] for r in rh if r['outcome'] == o], 50)}
                                                           for o in ('success', 'heading_miss', 'hold_fail')}}
        out[d]['by_cell_displacement_median_mm'] = {c: q([r['geometry']['displacement_mm'] for r in rh if r['cell'] == c], 50)
                                                    for c in sorted({r['cell'] for r in rh})}
    # the postmortem case that showed ~10 cm
    import csv
    pm = S.C.RESULTS / 'postmortem_c91' / 'videos' / 'loss_left' / 'loss_left_s0_trace.csv'
    if pm.exists():
        last = list(csv.DictReader(open(pm)))[-1]
        out['postmortem_loss_left_end_mm'] = [float(last['sim_torso_x_mm_start_frame']), float(last['sim_torso_y_mm_start_frame'])]
    (S.OUT / 'arc_geometry.json').write_text(json.dumps(out, indent=1, default=float))
    # figure
    from PIL import Image, ImageDraw, ImageFont
    W, H = 1700, 1000
    img = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    try:
        F = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 15)
        FB = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 18)
    except OSError:
        F = FB = ImageFont.load_default()
    sc = 1.9                                             # px per mm
    ox, oy = 250, H // 2
    XY = lambda p: (ox + p[0] * sc, oy - p[1] * sc)
    for v in range(-400, 401, 100):
        d.line([XY((-100, v)), XY((500, v))], fill=(235, 235, 235))
        d.text((ox - 140 * sc - 40, XY((0, v))[1] - 8), f'{v}', fill=(120, 120, 120), font=F)
    for v in range(-100, 501, 100):
        d.line([XY((v, -400)), XY((v, 400))], fill=(235, 235, 235))
        d.text((XY((v, 0))[0] - 12, XY((0, -400))[1] + 6), f'{v}', fill=(120, 120, 120), font=F)
    col = {'left': (37, 110, 214), 'right': (232, 104, 30)}
    for r in rows:
        pts = [XY(p) for p in r['geometry']['path_xy_mm_every_5']]
        if len(pts) > 1:
            d.line(pts, fill=tuple(int(c * 0.35 + 255 * 0.65) for c in col[r['direction']]), width=1)
    for sg, dname in ((1, 'left'), (-1, 'right')):
        arc = [(300 * math.sin(a), sg * 300 * (1 - math.cos(a))) for a in np.linspace(0, math.pi / 2, 100)]
        for (a0, a1) in zip(arc[:-1:2], arc[1::2]):
            d.line([XY(a0), XY(a1)], fill=(20, 20, 20), width=3)
        e = (300, sg * 300)
        d.ellipse([XY(e)[0] - 6, XY(e)[1] - 6, XY(e)[0] + 6, XY(e)[1] + 6], outline=(20, 20, 20), width=2)
        ends = np.array([r['geometry']['end_mm'] for r in rows if r['direction'] == dname and r['outcome'] != 'stop'])
        if len(ends):
            m = np.median(ends, axis=0)
            d.ellipse([XY(m)[0] - 7, XY(m)[1] - 7, XY(m)[0] + 7, XY(m)[1] + 7], fill=col[dname])
            d.text((XY(m)[0] + 10, XY(m)[1] - 8), f'median actual end ({m[0]:.0f}, {m[1]:.0f}) mm', fill=col[dname], font=F)
        d.text((XY(e)[0] + 10, XY(e)[1] - 8), f'intended end (300, {sg * 300}) mm', fill=(20, 20, 20), font=F)
    d.ellipse([ox - 5, oy - 5, ox + 5, oy + 5], fill=(0, 0, 0))
    d.text((20, 15), 'C90 / c91_0k arc turns (current stop sequence), +-90 deg, T91_DEV offset 500: torso paths in the START frame (mm; x = initial forward, '
           'y = robot left)', fill=(0, 0, 0), font=FB)
    b = out['both']
    d.text((20, 42), f"intended (black dashed): R 300 mm quarter circle, path 471 mm, chord 424 mm.  actual: displacement median {b['displacement_mm']['median']:.0f} mm "
           f"(p10 {b['displacement_mm']['p10']:.0f} / p90 {b['displacement_mm']['p90']:.0f}), endpoint error median {b['endpoint_err_mm']['median']:.0f} mm, "
           f"path (gait-averaged) {b['path_smoothed_mm']['median']:.0f} mm, odometry at braking {b['odometry_at_brake_mm']['median']:.0f} mm",
           fill=(60, 60, 60), font=F)
    d.text((20, 64), 'thin lines: each episode (raw torso path incl. per-step sway; blue = turn_left, orange = turn_right); filled dot = median end',
           fill=(60, 60, 60), font=F)
    img.save(S.OUT / 'arc_geometry.png')
    print(json.dumps({k: out[k] for k in ('both', 'left', 'right')}, indent=1, default=float)[:3000])
    print('postmortem loss_left end', out.get('postmortem_loss_left_end_mm'))


if __name__ == '__main__':
    main()
