"""Writes README.md, MODELS.md and the pi/ trial documents for the V11 handoff bundle (called by the Mac mini builder)."""
import json
import time
from pathlib import Path

INSIGHTS = """BlueBot V11 insights | {label} | walker {walker} | model {sha} | {date}
Floor trials: up to 20 s walking, target 0.025 m/s, ramp 0.010 m/s^2, both covers, 1.806 kg. Fill every field; write "unknown" where a
quantity cannot be measured from the log or video. A blocked start with zero walking ticks is a blocked attempt, not a trial.
{blocks}
=== Comparison with its parent control ({parent}) ===
Better / same / worse on: forward travel, straightness, toe drag, stance-foot slide, foot lift, stance width / leg lean, balance:
"""
BLOCK = """
=== {surface} ===
Video file (slow motion):
Trial ID:
Model sha256 printed by the Pi (first 12):
Walking ticks / walking duration (s):
Stop reason (exact message):
Unaided travel along the starting heading before first push / catch / stop (mm):
Sideways drift at that point, left + / right - (mm):
Heading change (deg):
Visible foot lift (left / right; clean / scraping):
Visible swing-foot drag (which foot, when):
Visible stance-foot slide:
Stance width (narrow / normal / wide; V or inverted-V legs?):
Forward / backward balance (lean direction, when):
First push or catch (time, direction):
Finish (completed 20 s / protective stop / fall) and return to crouch:
Other observations:
"""
SURF = (('parquet', 'Bare parquet'), ('regular_mat', 'Regular face of the mat'))
ORDER = ['v9b_c1', 'v9b_c2', 'v9b_parent', 'v10b_c1', 'v10b_c2', 'v10b_parent']


def f(v, d=2):
    return '-' if v is None else f'{v:.{d}f}'


def write(root, man, fin, lin):
    root = Path(root)
    N = man['names']
    W = man['walkers']
    pi = man['pi_inputs']
    tar = pi['file']
    date = time.strftime('%d %B %Y')
    # MODELS.md
    L = ['# V11 models in this bundle', '',
         f"Source: `{man['source']}` (final.json policies + lineage.json). One file set per checkpoint; names that share a checkpoint are aliases.", '',
         'Held-out FINAL seeds, 20 s Pi profile, both mass placements, low + normal simulated grip (n = episodes). Clearance = median peak of the '
         'lowest sole point per expected swing; width = touchdown width / standing width W0; frontal = hip-to-ankle frontal angle at touchdown.', '',
         '| name | Pi walker | checkpoint | n | score11 | stops | travel m | clear L / R mm | hit25 L / R | kick-drag L / R | slip mm/s | toe-drag share | width/W0 L / R | frontal L / R deg | end drift m |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for n, m in N.items():
        s = m.get('final_20s_both_grips') or {}
        L.append(f"| `{n}` | `{m['walker']}` | `{m['stem']}` | {s.get('n_episodes_20s', '-')} | {f(s.get('score11'), 3)} | {f(s.get('stopped'))} | {f(s.get('travel_m'))} | "
                 f"{f(s.get('clear_med_mm_L'), 1)} / {f(s.get('clear_med_mm_R'), 1)} | {f(s.get('hit25_L'))} / {f(s.get('hit25_R'))} | "
                 f"{f(s.get('kick_drag_L'))} / {f(s.get('kick_drag_R'))} | {f(s.get('slip_rate_mmps'), 1)} | {f(s.get('drag_share'), 3)} | "
                 f"{f(s.get('width_ratio_L'))} / {f(s.get('width_ratio_R'))} | {f(s.get('frontal_deg_L'), 1)} / {f(s.get('frontal_deg_R'), 1)} | {f(s.get('xt_final_abs_m'), 3)} |")
    L += ['', '## Hashes (zip sha256 = what the Pi logs as `policy.model_sha256`)', '',
          '| Pi walker | names | zip sha256 | vecnormalize sha256 | residual actor (NumPy) sha256 | open-loop NumPy vs SB3 max diff | same seed twice |', '|---|---|---|---|---|---|---|']
    for w, x in W.items():
        al = ', '.join(f'`{n}`' for n, m in N.items() if m['walker'] == w)
        r = x['replay']
        L.append(f"| `{w}` | {al} | `{x['model_sha256 (Pi logs this as policy.model_sha256)']}` | `{x['vecnormalize_sha256'][:16]}` | `{x['residual_actor_sha256'][:16]}` | "
                 f"{r['open_loop_max_action_diff']:.1e} | {r['sb3_same_seed_twice']['max_action_diff_same_seed_twice']:.0e} |")
    L += ['', 'Shared NumPy assets (identical for every walker, stored once in `pi/pi_check/_shared/`): ' +
          ', '.join(f'`{k}` {v[:16]}' for k, v in man['shared_actor_files_sha256'].items()) + '.',
          'Frozen controller stack (V05-A 450k base + normaliser, V06-A2 400k startup module), stored once under `repo/runs_v2/`: ' +
          ', '.join(f'`{Path(k).name}` {v[:12]}' for k, v in man['frozen_stack_sha256'].items()) + '.', '',
          '## Lineage', '', 'Full lineage, fork parity and every kept checkpoint: `experiments/walk_v11/runs/overnight_p_v9b_6500k__p_v10b_6000k/lineage.md`.', '']
    for lab, x in lin.items():
        L.append(f"- **{lab}** (run `{x['run']}`): parent {x['parent']['label']} `{x['parent']['zip_sha256'][:12]}`; " +
                 '; '.join(f"{b} from `{Path(v['init']).parent.parent.name}/{Path(v['init']).stem}` -> selected `{v['best']['checkpoint']}`" for b, v in x['branches'].items()))
    (root / 'MODELS.md').write_text('\n'.join(L) + '\n')

    # pi/TRIAL_PLAN.md + trial_log.csv + insights
    P = ['# V11 floor trials (you install and operate the robot; prepared offline)', '',
         'Run the **MacBook** blocks in Terminal inside the extracted bundle folder; run the **Pi** blocks on the Pi (`ssh leo@leos-pi.local`). '
         'Set the launcher folder once per shell: it is the folder where you ran the V9 / V10 floor trials (`walk_from_home.py`, `./run`).', '',
         '```bash', "PI_DIR='<the folder holding walk_from_home.py on the Pi>'", '```', '',
         '## 1. Build, check and copy the Pi inputs (MacBook)', '', '```bash', '.venv/bin/python tools/make_pi_inputs.py',
         f'scp pi/{tar} leo@leos-pi.local:~/', '```',
         f"`make_pi_inputs.py` must print PASS twice: the tarball sha256 equals the mini's build (`{pi['sha256']}`) and the offline Pi check passes.", '',
         '## 2. Install and check on the Pi (nothing moves)', '', '```bash', 'mkdir -p ~/bluebot_v11_inputs', f'tar xzf ~/{tar} -C ~/bluebot_v11_inputs',
         'python3 ~/bluebot_v11_inputs/pi_check/verify_on_pi.py', '```',
         'Expect `ALL PASS`. Then register the V11 walkers with the floor launcher **the same way you registered the V10 walkers**. The launcher '
         '(`walk_from_home.py`), its walker registry and `robot_joint_reset` exist only on the Pi, so I could not test this step. The parent controls '
         '`v9_b_6500k` and `v10_b_6000k` are already deployed; their files are included unchanged for the identity check. If the launcher cannot '
         'resolve a name with its pose, IMU, servo, bus-timing, watchdog and floor checks intact, stop and do not substitute another walker.', '',
         '| Pi walker | model names | checkpoint inside the archive | expected `policy.model_sha256` |', '|---|---|---|---|']
    import re
    for w, x in W.items():
        al = ', '.join(n for n, m in N.items() if m['walker'] == w)
        P.append(f"| `{w}` | {al} | `{re.split(r'experiments/walk_v[0-9]+/', x['source_run'], maxsplit=1)[1]}` | `{x['model_sha256 (Pi logs this as policy.model_sha256)']}` |")
    P += ['', 'Optional identity check on the fake bus, only if `--fake` uses the simulated bus as in the V10 plan (it must print the expected sha256):',
          '```bash', 'cd "$PI_DIR"', 'WALKER=v11_v9b_c1_1500k', 'python3 walk_from_home.py --walker $WALKER --fake --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface fake_check', '```', '',
          '## 3. One trial (Pi): choose the walker and surface, reset, walk', '',
          'Same 20 s profile and protections as every earlier floor trial: one "press Enter" prompt, the automatic pose / IMU / servo / bus-timing / '
          'watchdog / floor checks, up to 20 s at 0.025 m/s with the 0.010 m/s² ramp, both covers, 1.806 kg, then the return to crouch. Film in slow motion.', '',
          '```bash', 'cd "$PI_DIR"', 'WALKER=v11_v9b_c1_1500k      # any walker in the table above', 'SURFACE=parquet              # parquet | regular_mat',
          './run robot_joint_reset',
          'python3 walk_from_home.py --walker $WALKER --enable-motion --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface $SURFACE', '```',
          'A blocked start with zero walking ticks is a blocked attempt: log it, reset again, then retry.', '',
          'Suggested order (each on parquet, then regular_mat): ' + ', '.join(f"`{N[n]['walker']}`" for n in ORDER if n in N) + '.', '',
          '## 4. Retrieve the logs (MacBook) and pair the videos', '', '```bash',
          'STAMP=$(date +%Y%m%d_%H%M%S)',
          "ssh leo@leos-pi.local \"cd $PI_DIR && tar czf - trial_records logs\" > ~/Desktop/BlueBot_V11_trials_$STAMP.tar.gz",
          '.venv/bin/python tools/record_trials.py --records ~/Desktop/BlueBot_V11_trials_$STAMP.tar.gz --videos ~/Desktop/<folder with the trial videos>', '```',
          '`record_trials.py` lists every V11 trial (walker, surface label, trial ID, walking ticks and seconds, exact stop reason, blocked flag, logged '
          'sha256 vs expected) and pairs each with the video recorded closest to its start (within 180 s), appending to `pi/trial_log_recorded.csv`. '
          'Check every pairing against the footage, then fill in `pi/insights_<walker>.txt`.', '',
          'Forward-lean alignment of a trial folder (optional): `.venv/bin/python experiments/walk_v11/v11/pi_lean_align.py --help`.']
    (root / 'pi' / 'TRIAL_PLAN.md').write_text('\n'.join(P) + '\n')
    with open(root / 'pi' / 'trial_log.csv', 'w') as fh:
        fh.write('order,walker,model_names,model_sha256_expected,surface,video_file,trial_id,walking_ticks,walking_s,stop_reason,attempt_kind,model_sha256_logged,notes\n')
        k = 0
        for n in ORDER:
            if n in N:
                w = N[n]['walker']
                for s, _ in SURF:
                    k += 1
                    fh.write(f"{k},{w},{n},{W[w]['model_sha256 (Pi logs this as policy.model_sha256)']},{s},,,,,,,,\n")
    for w, x in W.items():
        lab = x['label']
        par = 'v9_b_6500k' if 'V9B' in lab else 'v10_b_6000k'
        (root / 'pi' / f'insights_{w}.txt').write_text(INSIGHTS.format(label=lab, walker=w, sha=x['model_sha256 (Pi logs this as policy.model_sha256)'][:12], date=date,
                                                                       blocks=''.join(BLOCK.format(surface=t) for _, t in SURF), parent=par))

    # README.md
    R = [f"# BlueBot V11 handoff ({man['built']})", '',
         'Everything needed away from the Mac mini: the 12 evaluated V11 candidates (A25, A50, B1, B2, C1, C2 for each parent), the two frozen '
         'parents as controls, both shared-A checkpoints, the frozen controller stack, the simulator code and model, the overnight report and '
         'videos, an offline Python 3.12 + exact package wheels, and the Pi inputs. Paths are relative to this folder.', '',
         '- `MODELS.md`: names, checkpoints, held-out metrics, hashes, lineage. `models.json`: the same, machine-readable.',
         '- `experiments/walk_v11/runs/overnight_p_v9b_6500k__p_v10b_6000k/report.md`: the overnight report (videos in `videos/`).',
         '- `pi/TRIAL_PLAN.md`: Pi install, reset, walk, log retrieval, video pairing.', '',
         '## Setup (once; offline; Apple Silicon, macOS 14+)', '', '```bash', 'cd ~/Downloads/' + root.name + '      # wherever you unzipped it',
         'xattr -dr com.apple.quarantine . 2>/dev/null; ./setup_mac.sh', '.venv/bin/python tools/verify_bundle.py          # checksums, hashes, Pi tarball, offline Pi check',
         '.venv/bin/python tools/verify_bundle.py --sb3    # + SB3 replay of every checkpoint in the simulator (~2 min)', '```', '',
         '## Workflow 1: 20 s simulation replay + video', '', '```bash', './sim.sh --list',
         './sim.sh --model v9b_c1 --open',
         './sim.sh --model v9b_c1 --compare v9b_parent v9b_c2 --open                 # matched episode, rows = models',
         './sim.sh --model v9b_c1 --grip low --seed 14600007 --placement v7_cad --open', '```',
         'Default episode: seed 14600000 (held-out FINAL block), normal grip, v7_shell placement, 1.806 kg, the 20 s Pi profile. Output in `out/`.', '',
         '## Workflow 2: Pi install and floor trials', '', 'Follow `pi/TRIAL_PLAN.md` (MacBook builds and checks the Pi tarball, copies it; Pi extracts, '
         'verifies, then reset + walk per trial; MacBook retrieves the logs and pairs the videos).', '',
         '## Warm starts', '', 'Every checkpoint zip contains the policy, value function and optimizer state, with its `_vecnormalize.pkl` and '
         '`_config.json` beside it at the same repo-relative path the V11 code uses, so `experiments/walk_v11/v11/v11_train.py` can fork from it '
         'unchanged once a training config points at it.', '',
         '## Tested on the Mac mini before handoff', '',
         '- Every checkpoint: NumPy port of the full inference path vs the SB3 composite (open loop, 4 episodes x 20 s), closed-loop joint '
         'targets with the 1e-7 noise control, the same seed rolled out twice (bitwise identical actions), injected Pi-threshold stops; see `MODELS.md`.',
         '- The ZIP was extracted into a new empty folder; `setup_mac.sh` built `.venv` offline from `runtime/` + `wheels/`; `verify_bundle.py --sb3` and '
         '`sim.sh` (20 s, video) ran there with file access confined to the extracted folder.', '',
         '## Needs the MacBook or the Pi (not testable here)', '',
         '- Gatekeeper prompts on your MacBook (the `xattr` line above clears the download quarantine).',
         '- Walker registration in the Pi launcher, `robot_joint_reset`, the floor trials and log retrieval (the launcher exists only on the Pi).', '']
    (root / 'README.md').write_text('\n'.join(R) + '\n')
