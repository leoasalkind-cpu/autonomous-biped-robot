#!/usr/bin/env python3
"""Physical comparison campaign (2026-12-05): build the trial list from the checkpoint files, the V13 physical manifest / trial log and the
recorded floor results. Mac only - nothing here touches the Pi. Re-run any time; it hashes every checkpoint it lists.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/physical_campaign/build_trial_list.py

Physical status vocabulary (one per walker):
  completed floor trial        - the launcher ran the full floor duration (stop reason 'test complete')
  early stop after stepping    - walking ticks > 0, then a protective stop
  stopped before stepping      - the attempt ended before any walking tick (refusal / pre-walk stop)
  simulation only              - never attempted on the floor
Launcher support (current deployed launcher ~/bluebot_walk_v13_ism330/ppo_suspended_test.py, Mac copy walk_v13/physical/pi_controller_ism330):
  supported                    - a verified bundle is in artifacts/walkers/ and the launcher accepts it
  needs bundle + registry      - same 147-input composite and identical non-reward config as the deployed V13 walkers; needs a
                                 verified bundle and the registry glob v1[23]_* widened (no interlock change)
  blocked by interlock         - the launcher refuses it by design (deploy_config must equal the shared one)
  unsupported inputs           - the policy needs inputs / commands / controllers the Pi launcher does not provide
"""
import csv
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
X = PKG / 'experiments'
V13P = X / 'walk_v13' / 'physical'
EXPORT = V13P / 'export_20261203_134955'
LAUNCHER = V13P / 'pi_controller_ism330'


def sha(p):
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ''


def obs_dim(zip_path):
    with zipfile.ZipFile(zip_path) as f:
        return json.loads(f.read('data'))['observation_space'].get('_shape', [None])[0]


def cfg_of(stem, run_cfg=None):
    c = Path(str(stem) + '_config.json')
    if c.exists():
        return str(c.relative_to(PKG)), sha(c)
    return (str(Path(run_cfg).relative_to(PKG)), sha(run_cfg)) if run_cfg else ('', '')


# ---- recorded floor results (Pi logs on the Pi; operator measurements as reported) -----------------------------------------------------
PHYS = {
    'v13_cl_str_4000k': ('completed floor trial',
                         'ppo_floor_v13_cl_str_4000k_20261204_025305: 15.00 s, test complete; 889 mm (35 in) WITH light fingertip '
                         'assistance to prevent forward tipping; peak forward pitch +14.8 deg at 9.42 s. Earlier attempt 025157: early '
                         'stop after stepping at 1.88 s (stale servo 8, 121 ms > 120 ms)'),
    'v13_cl_clr_3500k': ('completed floor trial',
                         'ppo_floor_v13_cl_clr_3500k_20261204_031150: 15.00 s, test complete; about 50 cm (operator); visibly higher '
                         'steps; assistance UNRECORDED'),
    'v13_cl_stp_4000k': ('stopped before stepping',
                         'attempt after rehearsal 03:27:35 stopped before walking on low servo voltage (~10.2 V) per operator; no gait '
                         'result; Pi log not yet copied to the Mac - awaiting its first physical walk'),
}

V13_DIR = X / 'walk_v13' / 'runs' / 'v13_20261203'
V14 = X / 'walk_v14' / 'runs' / 'v14_20261204'
V16 = X / 'walk_v16' / 'runs' / 'v16_20261204'
S15 = X / 'stop_and_stand_v15' / 'runs' / 's15_20261204'
V17 = X / 'night_v17' / 'runs' / 'v17_20261205'
V18 = X / 'v18_followups' / 'runs'
P_STR = 'v13_cl_str_4000k'
P_CLR = 'v13_cl_clr_3500k'


def rows():
    out = []
    walkers = json.loads((EXPORT / 'walkers.json').read_text())
    bundles = {p.name for p in (LAUNCHER / 'artifacts' / 'walkers').iterdir() if (p / 'controller.json').exists()}
    for w in walkers:
        stem = PKG / w['stem']
        z = str(stem) + '.zip'
        st, ev = PHYS.get(w['walker'], ('simulation only', 'no floor attempt in the V13 trial log'))
        parent = {'AL': 'v12_al_14000k (V12 AL checkpoint_14000k)', 'CL': 'v12_cl_4000k (V12 CL checkpoint_4000k)'}[w['parent']]
        if w['objective'] is None:
            parent = 'V12 C1 lane parent (V11 tree)'
        role = {P_STR: 'PHYSICAL REFERENCE (straight family)', P_CLR: 'PHYSICAL REFERENCE (clearance family)',
                'v13_cl_stp_4000k': 'awaiting first physical walk'}.get(w['walker'], 'V13 remaining walker')
        out.append(dict(version='V13', walker=w['walker'], parent=parent, checkpoint=w['stem'], zip_sha256=sha(z),
                        config=str(Path(str(stem) + '_config.json').relative_to(PKG)), config_sha256=sha(str(stem) + '_config.json'),
                        obs=obs_dim(z), physical_status=st, physical_evidence=ev,
                        launcher='supported' if w['walker'] in bundles else 'needs bundle + registry',
                        launcher_note=f'bundle artifacts/walkers/{w["walker"]} (same bundle that ran on the Pi for CL str/clr/stp)'
                        if w['walker'] in bundles else '', role=role, sim_note=w['verdict']))
    # ---- later candidates -------------------------------------------------------------------------------------------------------------
    later = [
        ('V14', 'v14_a_str_5000k', f'{P_STR}', V14 / 'A_straight/checkpoints/checkpoint_5000k', None, 'needs bundle + registry', '',
         'straight family #2', 'Lane A DEV-best (balance-primary, nose-down recovery)'),
        ('V14', 'v14_b_clr_2000k', f'{P_CLR}', V14 / 'B_clearance/checkpoints/checkpoint_2000k', None, 'needs bundle + registry', '',
         'clearance family candidate', 'Lane B DEV-best overall'),
        ('V14', 'v14_b_clr_13000k', f'{P_CLR}', V14 / 'B_clearance/checkpoints/checkpoint_13000k', None, 'needs bundle + registry', '',
         'clearance family candidate', 'Lane B clearance pick (parent of V16 B lanes and V18 lift pilot); ankle lift 1.12/1.13 cm'),
        ('V16', 'v16_a_4cm_5000k', 'v14_a_str_5000k', V16 / 'A_4cm/checkpoints/checkpoint_5000k', None, 'needs bundle + registry', '',
         'straight family #3', 'final 5000k: balance failures 37/336 vs parent 63/336; lift unchanged'),
        ('V16', 'v16_other_lanes', 'V14 A 5000k / B 13000k', V16 / 'B_4cm/checkpoints/checkpoint_5000k', None, 'needs bundle + registry', '',
         'not proposed', 'B_3cm/B_4cm/B_5cm/A_5cm: no lift gain; B finals more balance failures than parent (row hashes B_4cm final)'),
    ]
    for nm, s, ckpt in (('v15_v13_width', 'width', 'checkpoint_1000k'), ('v15_v13_straight', 'straight', 'checkpoint_500k'),
                        ('v15_v13_clearance', 'clearance', 'checkpoint_4000k'), ('v15_v14_straight', 'v14 straight', 'checkpoint_2000k'),
                        ('v15_v14_clearance', 'v14 clearance', 'checkpoint_500k')):
        par = json.loads((S15 / 'parents.json').read_text())[nm]['label']
        later.append(('V15', f'{nm}_{ckpt[11:]}', par, S15 / nm / 'checkpoints' / ckpt, None, 'unsupported inputs',
                      '152 inputs (5 stop inputs 116..120) + scripted brake / ref fade / stand PD; launcher has no Stop_and_Stand() '
                      'command, stop-input feed or stand controller', 'stop family', 'DEV-best; superseded by V17/V18 hybrid'))
    later += [
        ('V17', 'v17_t_signed_2500k', P_STR, V17 / 'T_signed/checkpoints/checkpoint_2500k', V17 / 'config_used.json', 'unsupported inputs',
         '156 inputs (9 turn inputs 116..124: signed angle, heading-reference rotation); launcher has no Turn_Left/Right command; Pi floor '
         'heading check is anchored to the FIRST yaw (20 deg) and would stop any 90 deg turn - must change before powered turns; '
         'V18 K3 finish also needs the S_hybrid_res stop', 'turn family', 'V18 K3 (PI heading correction + improved stop): 44/96 L, '
         '50/96 R in sim'),
        ('V17', 'v17_s_hybrid_res_3500k', 'V15 v13_straight + stop_and_stand_v1', V17 / 'S_hybrid_res/checkpoints/checkpoint_3500k',
         V17 / 'config_used.json', 'unsupported inputs',
         '152 inputs (stop inputs) + V15 braking + handoff to the v1 stand controller; launcher has no stop command / stand controller. '
         'Handoff: V18 fixed 0.8 s delay needs only the Pi clock (sim foot-load trigger is NOT available on the Pi - no load readback)',
         'stop family', 'V18 fresh: 50/96 full passes with 0.8 s delay vs v1 14, V15 13'),
        ('V17', 'v17_lift_arms', 'v14_b_clr_13000k', V17 / 'L_orig/checkpoints', V17 / 'config_used.json', 'needs bundle + registry',
         '', 'not proposed', 'no repeatable lift gain'),
        ('V18', 'v18_l_ref13_1000k', 'v14_b_clr_13000k', V18 / 'lift_pilot_20261205/L_ref13/checkpoints/checkpoint_1000k',
         V18 / 'lift_pilot_20261205/config_used.json', 'blocked by interlock',
         'same 147-input composite, but trained with reference swing lift 13 mm (deployed 8.57 mm). The launcher refuses any walker whose '
         'reference_params differ from the shared deploy_config; deploying it means a deliberate, reviewed change to that check',
         'clearance family candidate (later)', 'held-out ankle lift 1.29/1.34 cm vs parent 1.04/1.18, 0 balance failures'),
    ]
    for ver, name, parent, stem, run_cfg, lsup, lnote, role, simnote in later:
        z = Path(str(stem) + '.zip')
        if not z.exists():                                   # a folder of arms (not proposed) - list without hashing
            out.append(dict(version=ver, walker=name, parent=parent, checkpoint=str(Path(stem).relative_to(PKG)), zip_sha256='',
                            config=str(Path(run_cfg).relative_to(PKG)) if run_cfg else '', config_sha256='', obs='',
                            physical_status='simulation only', physical_evidence='', launcher=lsup, launcher_note=lnote, role=role,
                            sim_note=simnote))
            continue
        c, cs = cfg_of(stem, run_cfg)
        out.append(dict(version=ver, walker=name, parent=parent, checkpoint=str(Path(stem).relative_to(PKG)), zip_sha256=sha(z),
                        config=c, config_sha256=cs, obs=obs_dim(z), physical_status='simulation only', physical_evidence='',
                        launcher=lsup, launcher_note=lnote or ('147-input composite, non-reward config identical to the deployed V13 '
                                                               'walkers; export + verify with the V13 exporter, then widen the '
                                                               'registry glob'), role=role, sim_note=simnote))
    return out


def main():
    R = rows()
    keys = list(R[0])
    with open(HERE / 'trial_list.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(R)
    (HERE / 'trial_list.json').write_text(json.dumps(R, indent=1))
    for r in R:
        print(f"{r['version']:4} {r['walker']:28} {r['physical_status']:26} {r['launcher']:24} {r['role']}")


if __name__ == '__main__':
    main()
