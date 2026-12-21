#!/usr/bin/env python3
"""V63 controller (SIMULATION ONLY; never touches the Pi): 2 arms (v63.ARMS: pitch target 10 / 11 deg + foot-clearance preservation)
from V60.2 g1_2162k, N_ENVS envs each, identical settings. Natural selection every ROUND_MIN minutes: candidate (newest checkpoint) vs
best-so-far vs the original V60.2, all three on the same new seeds (rug x 24, parquet x 8, friction 8 x 8 at 30 s, rug forward / backward
push x 6 each). Decision, in the user's priority order:
  * guards (never promoted): falls above the incumbent's + 0.05; distance < 0.9 x incumbent; mean step length < 0.9 x V60.2's;
    clearance gate failed (per foot mean lift and mean sole apex >= V60.2's on the same seeds - 0.1 mm) while the incumbent passes it
  * score eval_v63.score (good walks, falls, clearance deficit vs V60.2, pitch error vs target, distance, push recovery, drift):
    promote if >= incumbent, roll back to the incumbent if worse by > MARGIN, else keep training
  * 'best_trained' = best-scoring trained checkpoint seen (exported if no candidate ever replaced V60.2)
Every checkpoint (every 200k steps) is kept. Deadline -> last round -> FINAL held-out evaluation (seeds 65500000+, never used for training
or selection) of V60.2, V62.1, V62.2, V63.1, V63.2: rug x 32, parquet x 16, friction 8 x 16, high friction x 16, weak-right-hip robot on
rug x 16 (30 s), rug x 16 (60 s), rug forward / backward push x 12 each -> REPORT_V63.md, results/final.json -> prep_v63.py.
    orchestrate_v63.py --deadline-unix T [--test]"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PY = str(EXP.parent / '.venv/bin/python')
TEST = '--test' in sys.argv
ROOT = HERE / '_test_orch' if TEST else HERE
RUNS = ROOT / 'runs'
os.environ['V63_RUNS'] = str(RUNS)
sys.path.insert(0, str(HERE))
import v63 as V  # noqa: E402
import eval_v63 as EV6  # noqa: E402

DEADLINE = float(sys.argv[sys.argv.index('--deadline-unix') + 1])
ROUND_MIN, MARGIN, N_ENVS = 45.0, 5.0, 8
PUSH_F, PUSH_B = EV6.push_spec(+1), EV6.push_spec(-1)
ROUND_SET = [('rug', 30.0, 24, 'nominal', None), ('parquet', 30.0, 8, 'nominal', None), ('fric8', 30.0, 8, 'nominal', None),
             ('rug', 30.0, 6, 'nominal', PUSH_F), ('rug', 30.0, 6, 'nominal', PUSH_B)]
FINAL_SET = [('rug', 30.0, 32, 'nominal', None), ('parquet', 30.0, 16, 'nominal', None), ('fric8', 30.0, 16, 'nominal', None),
             ('high', 30.0, 16, 'nominal', None), ('rug', 30.0, 16, 'weakR', None), ('rug', 60.0, 16, 'nominal', None),
             ('rug', 30.0, 12, 'nominal', PUSH_F), ('rug', 30.0, 12, 'nominal', PUSH_B)]
SEEDS = {'round': 65000000, 'final': 65500000}
LAST_GAP = 1200
V62D = EXP / 'pitch_v62_20261212'
REF_MODELS = {'V60.2 (parent)': str(V.START), 'V62.1 (13 deg)': str(V62D / 'runs/v62_1_pitch_13/checkpoints/g0_6858k'),
              'V62.2 (14 deg)': str(V62D / 'runs/v62_2_pitch_14/checkpoints/g1_5036k')}
if TEST:
    ROUND_MIN, N_ENVS, LAST_GAP = 1.5, 2, 30
    ROUND_SET = [(a, b, 1, d, e) for a, b, _, d, e in ROUND_SET]
    FINAL_SET = [(a, b, 1, d, e) for a, b, _, d, e in FINAL_SET]
SF = ROOT / 'orchestrator_state.json'
LOG = ROOT / 'orchestrator.log'
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'results').mkdir(parents=True, exist_ok=True)
CHILD = {}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def save(S):
    tmp = SF.with_suffix('.tmp')
    tmp.write_text(json.dumps(S, indent=1, default=float))
    tmp.replace(SF)


def ps_cmd(pid):
    try:
        out = subprocess.run(['ps', '-o', 'stat=,command=', '-p', str(int(pid))], capture_output=True, text=True).stdout.strip()
    except Exception:                                                    # noqa: BLE001
        return None
    if not out or out.split()[0].startswith('Z'):
        if int(pid) in CHILD:
            CHILD[int(pid)].poll()
        return None
    return out


def verified(pid, arm):
    c = ps_cmd(pid)
    return bool(c) and 'train_v63.py' in c and f'--arm {arm}' in c


def signal_arm(S, arm, sig):
    pid = S['arms'][arm].get('pid')
    if pid and verified(pid, arm):
        os.kill(int(pid), sig)
        return True
    return False


def name_of(stem, arm=None):
    if stem in (None, 'start', 'parent'):
        return V.START_LABEL
    return Path(stem).name


def zip_of(stem, arm=None):
    return str(V.START) + '.zip' if stem in (None, 'start', 'parent') else stem + '.zip'


def start_arm(S, arm, resume):
    A = S['arms'][arm]
    gen = A['gen'] + 1 if A.get('started_once') else A['gen']
    A['gen'] = gen
    cmd = [PY, str(HERE / 'train_v63.py'), '--arm', arm, '--n-envs', str(N_ENVS), '--deadline', str(DEADLINE), '--gen', str(gen)]
    if TEST:
        cmd += ['--ckpt-every', '8192']
    if resume and resume != 'start':
        cmd += ['--resume-from', resume]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', V63_RUNS=str(RUNS))
    fh = open(ROOT / 'logs' / f'{arm}_g{gen}.log', 'a')
    p = subprocess.Popen(cmd, cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    CHILD[p.pid] = p
    A.update({'pid': p.pid, 'status': 'training', 'started_once': True, 'resume': resume})
    A.setdefault('events', []).append({'at': time.strftime('%H:%M:%S'), 'event': 'start', 'gen': gen, 'from': resume, 'pid': p.pid})
    log(f'{arm}: start gen {gen} from {name_of(resume or "start", arm)} ({N_ENVS} envs, pid {p.pid})')
    save(S)


def stop_arm(S, arm, why, wait_s=90):
    A = S['arms'][arm]
    pid = A.get('pid')
    if pid and verified(pid, arm):
        os.kill(int(pid), signal.SIGCONT)
        os.kill(int(pid), signal.SIGTERM)
        t0 = time.time()
        while time.time() - t0 < wait_s and ps_cmd(pid):
            time.sleep(2)
        if ps_cmd(pid) and verified(pid, arm):
            log(f'{arm}: pid {pid} still alive after {wait_s} s -> SIGKILL')
            os.kill(int(pid), signal.SIGKILL)
            time.sleep(3)
    A['pid'] = None
    A.setdefault('events', []).append({'at': time.strftime('%H:%M:%S'), 'event': 'stop', 'why': why})
    log(f'{arm}: stopped ({why})')
    save(S)


def latest_ckpt(arm, gen=None):
    sf = RUNS / arm / 'train_state.json'
    if not sf.exists():
        return None
    st = json.loads(sf.read_text())
    for seg in reversed(st['segments']):
        if seg.get('last_ckpt') and (gen is None or seg['gen'] == gen):
            return str(RUNS / arm / 'checkpoints' / seg['last_ckpt'])
    return None


def steps_of(stem):
    return 0 if stem in (None, 'start') else int(json.loads(Path(stem + '_anchor.json').read_text())['steps'])


def hist_of(arm, key):
    sf = RUNS / arm / 'train_state.json'
    if not sf.exists():
        return None
    for h in reversed(json.loads(sf.read_text()).get('history') or []):
        v = h.get(key) if key not in ('dev_deg', 'entropy', 'approx_kl', 'explained_variance') else (h.get('anchor') or {}).get(key)
        if v is not None and v == v:
            return float(v)
    return None


def tasks_for(nm, zipf, seeds, sets, target):
    T = []
    for j, (sf, ws, n, robot, push) in enumerate(sets):
        T += [EV6.task(nm, zipf, sf, seeds + 100 * j + i, target, ws, robot, push) for i in range(n)]
    return T


def f1(x, nd=1):
    return '-' if x is None else f'{x:.{nd}f}'


def do_round(S, arms, k):
    seeds = SEEDS['round'] + 1000 * k
    T, cand = [], {}
    for a in arms:
        A = S['arms'][a]
        c = latest_ckpt(a, A['gen'])
        if c is None or c == A['incumbent']:
            log(f'{a}: no new checkpoint this round')
            continue
        cand[a] = c
        tg = V.ARMS[a]['target']
        T += tasks_for(f'{a}|cand', zip_of(c), seeds, ROUND_SET, tg)
        if A['incumbent'] != 'start':
            T += tasks_for(f'{a}|inc', zip_of(A['incumbent']), seeds, ROUND_SET, tg)
    if not T:
        return {}
    T += tasks_for('V60.2', zip_of('start'), seeds, ROUND_SET, 10.0)
    t0 = time.time()
    R = EV6.run_tasks(T, workers=10, out_jsonl=str(ROOT / 'results' / f'round{k}.jsonl'))
    log(f'eval round{k}: {len(R)} walks in {(time.time() - t0) / 60:.1f} min, errors {sum("error" in r for r in R)}')
    base = EV6.summarize([r for r in R if r['model'] == 'V60.2'])
    dec = {}
    for a, c in cand.items():
        A = S['arms'][a]
        tg = V.ARMS[a]['target']
        mc = EV6.summarize([r for r in R if r['model'] == f'{a}|cand'])
        mi = EV6.summarize(EV6.retarget([r for r in R if r['model'] == (f'{a}|inc' if A['incumbent'] != 'start' else 'V60.2')], tg))
        sc, si = EV6.score(mc, base), EV6.score(mi, base)
        gc, dc = EV6.clearance_gate(mc, base)
        gi, _ = EV6.clearance_gate(mi, base) if A['incumbent'] != 'start' else (True, 0.0)
        guards = []
        if mc['fall_share'] > mi['fall_share'] + 0.05:
            guards.append('more falls')
        if mc['dist_m_per_30s'] < 0.9 * mi['dist_m_per_30s']:
            guards.append('slower than 0.9 x best')
        if (mc['step_mm'] or 0) < 0.9 * (base['step_mm'] or 0):
            guards.append('steps shorter than 0.9 x V60.2')
        if gi and not gc:
            guards.append(f'clearance below V60.2 (deficit {dc:.2f} mm)')
        d = 'promote' if (sc >= si and not guards) else ('rollback' if sc < si - MARGIN else 'keep')
        if TEST and k == 1 and a == arms[0]:
            d = 'rollback'
        if d == 'promote':
            A['incumbent'] = c
        bt = A.get('best_trained')
        if bt is None or sc + (0 if gc else -1000) > bt['score'] + (0 if bt['gate'] else -1000):
            A['best_trained'] = {'stem': c, 'score': sc, 'gate': gc, 'round': k}
        A.setdefault('rounds', []).append({'round': k, 'at': time.strftime('%H:%M:%S'), 'candidate': Path(c).name, 'cand_steps': steps_of(c),
                                           'score_cand': sc, 'score_inc': si, 'decision': d, 'guards': guards, 'gate_cand': gc, 'clear_deficit_mm': dc,
                                           'cand': mc, 'inc': mi, 'base': base, 'dev_deg': hist_of(a, 'dev_deg')})
        dec[a] = d
        log(f"{a}: round {k} cand {Path(c).name} {sc:.1f} vs best {si:.1f} -> {d}{(' [' + '; '.join(guards) + ']') if guards else ''} "
            f"(pitch {f1(mc['p_mean'])}/{f1(mi['p_mean'])} target {tg:g}, |err| {f1(mc['p_abs_err'], 2)}/{f1(mi['p_abs_err'], 2)}, good {mc['good']:.2f}/{mi['good']:.2f}, "
            f"{f1(mc['speed_cm_s'], 2)}/{f1(mi['speed_cm_s'], 2)} cm/s, falls {mc['fall_share']:.2f}/{mi['fall_share']:.2f}, "
            f"lift L/R {f1(mc['feet'][0]['lift_mean'], 2)}/{f1(mc['feet'][1]['lift_mean'], 2)} vs V60.2 {f1(base['feet'][0]['lift_mean'], 2)}/{f1(base['feet'][1]['lift_mean'], 2)}, "
            f"apex L/R {f1(mc['feet'][0]['apex_mean'], 2)}/{f1(mc['feet'][1]['apex_mean'], 2)} vs {f1(base['feet'][0]['apex_mean'], 2)}/{f1(base['feet'][1]['apex_mean'], 2)}, "
            f"push {f1(mc.get('push_recovered'), 2)}/{f1(mi.get('push_recovered'), 2)})")
    save(S)
    return dec


COLS_P = ['target', 'p_mean', 'p_median', 'p_std', 'p_between_sd', 'p_abs_err', 'p_rms_err', 'p_in05', 'p_in1', 'p_in2', 'p_min', 'p_max',
          'p_above15', 'p_above17', 'p_above19', 'raw_mean']
COLS_W = ['good', 'one_m', 'completed', 'dist_m_per_30s', 'speed_cm_s', 'v_ss_cm_s', 'fall_forward', 'fall_backward', 'fall_sideways',
          'startup_fail', 'su_p_min', 'su_p_max', 'drift_cm_per_m', 'head_end_abs_deg', 'roll_rms', 'power_w']


def cell(s, c, nd=2):
    v = (s or {}).get(c)
    return f1(v, nd) if isinstance(v, (int, float)) else str(v)


def write_report(S, final=None):
    B = V.BASE
    L = ['# V63 forward pitch 10 / 11 deg with foot-clearance preservation, from V60.2 (12-13, simulation only)', '',
         f'Parent {V.START_LABEL} (sha256 {V.START_SHA[:12]}, verified). Training env = V60.2\'s own + the measured Pi servo bus (one controller). '
         f'Pitch: robot-equivalent x = sim pitch + 3.2 + {V.CAL_TRAIN:.2f} deg (V60.2 reads its physical ~10 deg on the rug), penalty lambda x 0.5 x (e^2 + e^4), '
         f'e = (x - T) / 2, lambda = {V.LAMBDA:.3f}. Clearance: per-foot running means vs V60.2 (same surface class), lambda_clear {V.LAMC:.2f} per step '
         f'(= {V.LAMBDA:.3f} per tick per mm^2 sustained), + streak / premature contact / asymmetry / high-step / drag / flight terms.', '',
         f'Started {S["t0_str"]}; training deadline {time.strftime("%H:%M", time.localtime(DEADLINE))}.', '',
         '| arm | target | best | training: pitch (robot eq.) | rug | abs err | lift L / R mm | apex L / R mm | low-step share | completed | rug dist m | entropy | KL | expl. var | dev from anchor deg |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for a, Bm in V.ARMS.items():
        A = S['arms'].get(a, {})
        L.append(f"| {a} | {Bm['target']:g} | {name_of(A.get('incumbent'), a)} | {f1(hist_of(a, 'q_pitch_mean'))} | {f1(hist_of(a, 'q_pitch_rug'))} | {f1(hist_of(a, 'q_abs_err'), 2)} | "
                 f"{f1(hist_of(a, 'q_lift_L'))} / {f1(hist_of(a, 'q_lift_R'))} | {f1(hist_of(a, 'q_apex_L'))} / {f1(hist_of(a, 'q_apex_R'))} | {f1(hist_of(a, 'q_low_share'), 2)} | "
                 f"{f1(hist_of(a, 'completed'), 2)} | {f1(hist_of(a, 'rug_dist_m'), 2)} | {f1(hist_of(a, 'entropy'), 2)} | {f1(hist_of(a, 'approx_kl'), 4)} | "
                 f"{f1(hist_of(a, 'explained_variance'), 2)} | {f1(hist_of(a, 'dev_deg'), 2)} |")
    L += ['', '## Rounds (candidate / best-so-far, same seeds; V60.2 on the same seeds is the clearance reference)', '',
          '| arm | round | candidate | steps | score cand / best | pitch | abs err | good | cm/s | falls | lift L/R (V60.2) | apex L/R (V60.2) | push rec. | decision |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for a, A in S['arms'].items():
        for r in A.get('rounds', []):
            c_, i_, b_ = r['cand'], r['inc'], r['base']
            L.append(f"| {a} | {r['round']} | {r['candidate']} | {r['cand_steps'] / 1e6:.2f}M | {r['score_cand']:.1f} / {r['score_inc']:.1f} | {f1(c_.get('p_mean'))} / {f1(i_.get('p_mean'))} | "
                     f"{f1(c_.get('p_abs_err'), 2)} / {f1(i_.get('p_abs_err'), 2)} | {c_['good']:.2f} / {i_['good']:.2f} | {f1(c_.get('speed_cm_s'), 2)} / {f1(i_.get('speed_cm_s'), 2)} | "
                     f"{c_['fall_share']:.2f} / {i_['fall_share']:.2f} | {f1(c_['feet'][0]['lift_mean'])}/{f1(c_['feet'][1]['lift_mean'])} ({f1(b_['feet'][0]['lift_mean'])}/{f1(b_['feet'][1]['lift_mean'])}) | "
                     f"{f1(c_['feet'][0]['apex_mean'])}/{f1(c_['feet'][1]['apex_mean'])} ({f1(b_['feet'][0]['apex_mean'])}/{f1(b_['feet'][1]['apex_mean'])}) | "
                     f"{f1(c_.get('push_recovered'), 2)} / {f1(i_.get('push_recovered'), 2)} | {r['decision']}{(' (' + '; '.join(r['guards']) + ')') if r.get('guards') else ''} |")
    if final:
        L += ['', f'## FINAL held-out evaluation (seeds {SEEDS["final"]}+, never used in training or selection; harness: Pi bus A, Pi protections, 1.839 kg)', '',
              'Pitch = robot-equivalent (harness sim + 3.2 + %.2f, V60.2 calibrated to its physical ~10 deg on the rug); raw_mean = the V62-comparable harness value. '
              'Steady state = after 3 s. Pitch-error columns vs each model\'s own target (V60.2 / V62 vs 10 deg).' % EV6.CAL_EVAL, '']
        for title, k in (('All 30 s walks without pushes (rug, parquet, friction 8, high friction, weak-right robot on rug)', 'all30'),
                         ('Rug, 30 s', 'rug|30s'), ('Rug, 60 s (good = >= 2 m, no stop)', 'rug|60s')):
            L += [f'### {title}', '', '| model | ' + ' | '.join(COLS_P) + ' |', '|---' * (len(COLS_P) + 1) + '|']
            for m, v in final['models'].items():
                L.append(f'| {m} | ' + ' | '.join(cell(v['sets'].get(k), c) for c in COLS_P) + ' |')
            L += ['', '| model | score | clearance gate | ' + ' | '.join(COLS_W) + ' |', '|---' * (len(COLS_W) + 3) + '|']
            for m, v in final['models'].items():
                g = v['gate'].get(k) or {}
                L.append(f"| {m} | {f1(v['score'].get(k))} | {'PASS' if g.get('ok') else 'FAIL'} ({f1(g.get('deficit_mm'), 2)} mm) | " + ' | '.join(cell(v['sets'].get(k), c) for c in COLS_W) + ' |')
            L += ['', '| model | foot | lift mean / median / p10 / p90 mm | apex (sole-floor) mean / median / p10 / p90 mm | scuff share | steps | step mm | steps/s | slip mm/s |', '|---|---|---|---|---|---|---|---|---|']
            for m, v in final['models'].items():
                s_ = v['sets'].get(k) or {}
                for leg, nm in ((0, 'left'), (1, 'right')):
                    f = (s_.get('feet') or [{}, {}])[leg]
                    L.append(f"| {m} | {nm} | {f1(f.get('lift_mean'), 2)} / {f1(f.get('lift_median'), 2)} / {f1(f.get('lift_p10'), 2)} / {f1(f.get('lift_p90'), 2)} | "
                             f"{f1(f.get('apex_mean'), 2)} / {f1(f.get('apex_median'), 2)} / {f1(f.get('apex_p10'), 2)} / {f1(f.get('apex_p90'), 2)} | {f1(f.get('scuff_share'), 3)} | "
                             f"{f.get('n_steps')} | {f1(s_.get('step_mm'))} | {f1(s_.get('steps_per_s'), 2)} | {f1(s_.get('slip_mmps'))} |")
            L.append('')
        L += ['### Pushes on the rug (0.10 m/s at 10 s) and other conditions', '', '| model | forward push recovered | backward push recovered | peak pitch excursion deg | back within 2 deg s | '
              'parquet good | friction 8 good | high friction good | weak-right robot good |', '|---|---|---|---|---|---|---|---|---|']
        for m, v in final['models'].items():
            st = v['sets']
            pf, pb = st.get('rug|30s|push_forward') or {}, st.get('rug|30s|push_backward') or {}
            L.append(f"| {m} | {f1(pf.get('push_recovered'), 2)} | {f1(pb.get('push_recovered'), 2)} | {f1(((pf.get('push_peak_dev') or 0) + (pb.get('push_peak_dev') or 0)) / 2, 2)} | "
                     f"{f1(pf.get('push_back_s'), 2)} / {f1(pb.get('push_back_s'), 2)} | {cell(st.get('parquet|30s'), 'good')} | {cell(st.get('fric8|30s'), 'good')} | "
                     f"{cell(st.get('high|30s'), 'good')} | {cell(st.get('rug|30s|weakR'), 'good')} |")
        L += ['', 'Stop reasons (all final walks): ' + '; '.join(f"{m}: {v['sets']['every']['stops']}" for m, v in final['models'].items()),
              '', 'Stop_and_Stand and walking restart: AGENT_V63.md (session launch check, written by prep_v63.py).', '',
              '## Requirements check', '']
        for m, v in final['models'].items():
            if m.startswith('V63'):
                L.append(f"- {m}: " + '; '.join(f"{k}: {'met' if ok else 'MISSED'}" for k, ok in v['requirements'].items()))
    L += ['', '## Arm history', '']
    for a, A in S['arms'].items():
        bt = A.get('best_trained') or {}
        L.append(f"- {a}: status {A.get('status')}, selected {name_of(A.get('incumbent'), a)}, best trained {name_of(bt.get('stem'))} (round {bt.get('round')}); events: " +
                 '; '.join(f"{e['at']} {e['event']}" + (f" g{e['gen']} from {name_of(e.get('from') or 'start', a)}" if e['event'] == 'start' else f" ({e.get('why')})")
                           for e in A.get('events', [])))
    (ROOT / 'REPORT_V63.md').write_text('\n'.join(L) + '\n')


def final_eval(S):
    models = {}
    for a in V.ARMS:
        A = S['arms'][a]
        stem = A['incumbent'] if A['incumbent'] != 'start' else (A.get('best_trained') or {}).get('stem') or latest_ckpt(a)
        A['final_stem'] = stem
        A['final_how'] = 'selected (beat V60.2 in selection)' if A['incumbent'] != 'start' else 'best trained checkpoint (none replaced V60.2 in selection)'
        models[f"V63.{a.split('_')[1]} ({V.ARMS[a]['target']:g} deg)"] = (zip_of(stem), V.ARMS[a]['target'], a)
    for nm, stem in REF_MODELS.items():
        models[nm] = (stem + '.zip', 10.0, None)
    T = []
    for nm, (z, tg, _) in models.items():
        T += tasks_for(nm, z, SEEDS['final'], FINAL_SET, tg)
    t0 = time.time()
    R = EV6.run_tasks(T, workers=10, out_jsonl=str(ROOT / 'results' / 'final.jsonl'))
    log(f'eval final: {len(R)} walks in {(time.time() - t0) / 60:.1f} min, errors {sum("error" in r for r in R)}')
    return models, R


def build_final(models, R):
    def sets_of(X):
        out = {'every': EV6.summarize(X), 'all30': EV6.summarize([r for r in X if float(r.get('walk_s', 30)) == 30.0 and not r.get('push_dir')])}
        for k in sorted({EV6.key(r) for r in X}):
            out[k] = EV6.summarize([r for r in X if EV6.key(r) == k])
        return out
    M = {}
    base_rows = [r for r in R if r['model'] == 'V60.2 (parent)']
    bsets = sets_of(base_rows)
    for nm, (z, tg, arm) in models.items():
        X = [r for r in R if r['model'] == nm]
        st = sets_of(X)
        gate = {k: dict(zip(('ok', 'deficit_mm'), EV6.clearance_gate(st.get(k), bsets.get(k)))) for k in ('all30', 'rug|30s', 'rug|60s')}
        sc = {k: EV6.score(st.get(k), bsets.get(k)) for k in ('all30', 'rug|30s', 'rug|60s')}
        M[nm] = {'target': tg, 'zip': z, 'arm': arm, 'sets': st, 'gate': gate, 'score': sc}
        if nm.startswith('V63'):
            b30, c30 = bsets['all30'], st['all30']
            br, cr = bsets['rug|30s'], st['rug|30s']
            M[nm]['requirements'] = {
                'walking without falling (falls <= V60.2 + 0.03, all 30 s)': c30['fall_share'] <= b30['fall_share'] + 0.03,
                'clearance maintained, each foot, all 30 s (lift and sole apex)': gate['all30']['ok'],
                'clearance maintained, each foot, rug': gate['rug|30s']['ok'],
                f'pitch error better than V60.2 vs {tg:g} deg': (c30['p_abs_err'] or 99) < (EV6.summarize(EV6.retarget(base_rows, tg))['p_abs_err'] or 0),
                'forward displacement >= 0.9 x V60.2 (all 30 s)': c30['dist_m_per_30s'] >= 0.9 * b30['dist_m_per_30s'],
                'forward displacement >= 0.9 x V60.2 (rug)': cr['dist_m_per_30s'] >= 0.9 * br['dist_m_per_30s'],
                'no more forward falls than V60.2 on the rug (60 s)': (st['rug|60s']['fall_forward'] <= bsets['rug|60s']['fall_forward'] + 0.0625),
            }
    return M


def main():
    S = json.loads(SF.read_text()) if SF.exists() else {'t0': time.time(), 't0_str': time.strftime('%Y-%m-%d %H:%M:%S'), 'arms': {}, 'round': 0,
                                                        'phase': 'train', 'deadline': DEADLINE}
    for a in V.ARMS:
        if a not in S['arms']:
            S['arms'][a] = {'gen': 0, 'incumbent': 'start', 'status': 'training', 'pid': None}
            start_arm(S, a, 'start')
        elif S['arms'][a].get('pid') and not verified(S['arms'][a]['pid'], a):
            S['arms'][a]['pid'] = None
    log(f"controller pid {os.getpid()} phase {S['phase']} round {S['round']} t0 {S['t0_str']} deadline {time.strftime('%H:%M', time.localtime(DEADLINE))}")
    S['controller_pid'] = os.getpid()
    save(S)
    write_report(S)
    while S['phase'] == 'train':
        now = time.time()
        training = [a for a, A in S['arms'].items() if A['status'] == 'training']
        for a in training:
            A = S['arms'][a]
            if (not A.get('pid') or not ps_cmd(A['pid'])) and now < DEADLINE - 300:
                c = latest_ckpt(a, A['gen']) or A['incumbent']
                log(f'{a}: trainer pid {A.get("pid")} not running -> restart from {name_of(c, a)}')
                A['pid'] = None
                start_arm(S, a, c)
        if now >= DEADLINE:
            break
        nxt = S['t0'] + 60 * ROUND_MIN * (S['round'] + 1)
        if now >= nxt and nxt < DEADLINE - LAST_GAP:
            k = S['round'] + 1
            for a in training:
                signal_arm(S, a, signal.SIGSTOP)
            log(f'round {k}: paused {", ".join(training)}')
            try:
                dec = do_round(S, training, k)
            except Exception as ex:                                       # noqa: BLE001
                dec = {}
                log(f'round {k} FAILED: {ex!r}')
            S['round'] = k
            for a in training:
                if dec.get(a) == 'rollback':
                    stop_arm(S, a, f'rollback after round {k}')
                    start_arm(S, a, S['arms'][a]['incumbent'])
                else:
                    signal_arm(S, a, signal.SIGCONT)
            save(S)
            write_report(S)
        time.sleep(30 if not TEST else 5)
    if S['phase'] == 'train':
        log('deadline reached: waiting for the trainers to save and exit')
        training = [a for a, A in S['arms'].items() if A['status'] == 'training']
        t0 = time.time()
        while time.time() - t0 < 300 and any(S['arms'][a].get('pid') and ps_cmd(S['arms'][a]['pid']) for a in training):
            time.sleep(5)
        for a in training:
            if S['arms'][a].get('pid') and ps_cmd(S['arms'][a]['pid']):
                stop_arm(S, a, 'deadline (still running)')
            S['arms'][a]['pid'] = None
        try:
            do_round(S, training, S['round'] + 1)
        except Exception as ex:                                           # noqa: BLE001
            log(f'last round FAILED: {ex!r}')
        for a in training:
            S['arms'][a]['status'] = 'final'
        S['phase'] = 'final_eval'
        save(S)
    if S['phase'] == 'final_eval':
        models, R = final_eval(S)
        M = build_final(models, R)
        final = {'models': M, 'paths': {m: v['zip'][:-4] for m, v in M.items()}, 'arms': {a: {'stem': S['arms'][a].get('final_stem'), 'how': S['arms'][a].get('final_how')} for a in V.ARMS},
                 'cal_eval': EV6.CAL_EVAL, 'cal_train': V.CAL_TRAIN, 'lambda': V.LAMBDA, 'lambda_clear': V.LAMC, 'seeds': SEEDS, 'final_set': [list(x[:4]) + [bool(x[4])] for x in FINAL_SET],
                 'at': time.strftime('%Y-%m-%d %H:%M:%S')}
        (ROOT / 'results' / 'final.json').write_text(json.dumps(final, indent=1, default=float))
        write_report(S, final)
        log('final evaluation written: REPORT_V63.md, results/final.json')
        S['phase'] = 'prep'
        save(S)
    if S['phase'] == 'prep':
        prep = HERE / 'prep_v63.py'
        if prep.exists() and not TEST:
            log('starting prep_v63.py (bundles, Stop_and_Stand / restart launch check, plots, commands, Desktop zip)')
            r = subprocess.run([PY, str(prep)], cwd=str(HERE), env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                               stdout=open(ROOT / 'logs' / 'prep_v63.log', 'a'), stderr=subprocess.STDOUT)
            log(f'prep_v63.py exit {r.returncode}')
        S['phase'] = 'done'
        save(S)
    log('done')


if __name__ == '__main__':
    main()
