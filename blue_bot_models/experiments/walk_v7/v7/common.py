"""BlueBot Walk V7: shared definitions. SIMULATION ONLY. Nothing outside experiments/walk_v7 is written.

V7 = the frozen V06-B3-A 300K composite walker (V05-A 450K base + V06-A2 400K startup correction + V06-B3-A 300K cruise residual)
plus ONE new trainable residual e, active for the whole episode (startup and cruise):

    a = clip( a_V05A + 1.0 w(t) d_A2 + 1.0 (1 - w(t)) r_B3A + K7 e,  -1, 1 )        K7 = 0.5 (+-0.5 action units = +-7.2 deg target)

    e is initialised from V06-B3-A 300K's own learner (same 147-entry observation, same actor/critic weights) with its OUTPUT LAYER
    ZEROED, so before training e = 0 and V7 reproduces V06-B3-A exactly (verified in v7_preflight.py).

The training environment is V06-B3-A's own (b3/b3_env.V06B3Env, experiment A settings: target-focused 0.070 m/s speeds, V05 ramp
0.01 x v / 0.05, V06-A2 startup / hand-over costs, V04 touchdown objective, actuator corner p 0.30, every randomization and stop rule).
The ONLY environment change is the robot's mass model (MASS below): V06 trained on 1.66-1.76 kg; V7 trains on the assembled robot,
1.806 kg nominal (1.755-1.855 kg, the same +-2.9 % relative width as V06), with the measured LiDAR / camera / cover masses placed.
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                   # experiments/walk_v7
PKG = EXP.parents[1]                                # BlueBot_models_20261123
REPO = PKG / 'repo'
V6 = REPO / 'v06_stable_start'
PATHS = [str(REPO), str(REPO / 'juan_imitation'), str(REPO / 'startup_stability_exp'), str(REPO / 'ss10m_exp'),
         str(REPO / 'v03_balance_juan'), str(REPO / 'v04_impact_robust'), str(REPO / 'v05_safe_acceleration'), str(V6),
         str(V6 / 'a2'), str(V6 / 'b'), str(V6 / 'b3'), str(HERE)]
for p in PATHS:
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['PYTHONPATH'] = os.pathsep.join(PATHS + [os.environ.get('PYTHONPATH', '')])
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.dont_write_bytecode = True

RUNS = REPO / 'runs_v2'
B3A = RUNS / 'v06_B3_A' / 'checkpoints' / 'checkpoint_300k'
A2 = RUNS / 'v06_A2_startup' / 'checkpoints' / 'checkpoint_400k'
V05A = RUNS / 'v05_A_cons' / 'checkpoints' / 'checkpoint_450k'
GOAL_V2 = RUNS / 'walk_v2_goal2_5m' / 'best_goal_policy'
PARENT_FILES = {'b3a_zip': Path(str(B3A) + '.zip'), 'b3a_vecnormalize': Path(str(B3A) + '_vecnormalize.pkl'),
                'b3a_config': Path(str(B3A) + '_config.json'), 'a2_zip': Path(str(A2) + '.zip'),
                'v05a_zip': Path(str(V05A) + '.zip'), 'v05a_vecnormalize': Path(str(V05A) + '_vecnormalize.pkl'),
                'v05a_curriculum': Path(str(V05A) + '_curriculum.json')}
PARENT_SHA256 = {'b3a_zip': '0943781a29cff7fa', 'b3a_vecnormalize': 'e15d56c587f3f9b9', 'a2_zip': '4c365294eb82e2be',
                 'v05a_zip': '12f817ad29bf7bc3', 'v05a_vecnormalize': 'd300eb44e62578df'}      # prefixes, checked by the preflight
RESULTS = EXP / 'results'
TARGET = 0.070
K7 = 0.5
PPO_STD_APPLIED = 0.08                              # V06-B3's applied exploration std (action units)

# ---------------------------------------------------------------------------------------------------------------- mass
# Measurements (user, 2026-11-29): 1,665 g assembled with LiDAR, camera and electronics, no covers; front cover 74 g, back cover 67 g;
# 1,806 g total. Earlier measurement (2026-11-21, mass_variants.py): 1,569 g without covers and WITHOUT LiDAR / camera mount / camera,
# covers 142 g. So LiDAR + camera + mount = 1,665 - 1,569 = 96 g (the covers re-weighed at 141 g, consistent).
MEAS = dict(total_kg=1.806, no_cover_kg=1.665, cover_front_kg=0.074, cover_back_kg=0.067, prev_no_cover_no_lidar_kg=1.569)
MEAS['lidar_camera_kg'] = round(MEAS['no_cover_kg'] - MEAS['prev_no_cover_no_lidar_kg'], 4)       # 0.096
LIDAR_BRACKET = np.array([0.0, -0.0068, 0.461458])      # CAD geom torso_lidar_bracket centre (torso body frame), half-height 15.5 mm
# ASSUMPTION (labelled): LiDAR + camera + mount lumped as one 70 x 70 x 40 mm block centred 20 mm above the bracket's top face
# (z = 0.4615 + 0.0155 + 0.020 = 0.497 m), on the bracket's fore-aft / lateral position. The camera's position is not in the CAD
# model; if it sits on the front of the torso the true CoM is a few mm further forward (bounded by the CoM randomization below).
LIDAR_BLOCK = (LIDAR_BRACKET + np.array([0.0, 0.0, 0.0155 + 0.020]), np.array([0.07, 0.07, 0.04]))
SHELLS = [((0.0, -0.0085, 0.393109), (0.1556, 0.1158, 0.1476)), ((0.0, -0.01475, 0.29095), (0.1610, 0.0825, 0.0665))]
FWD_BODY = np.array([0.0, -1.0, 0.0])                    # robot forward in the torso body frame (robot.BODY_FROM_ROBOT[:, 0])
MASS = dict(placements=['v7_shell', 'v7_cad'], heavy_kg=[1.755, 1.855], p_heavy=1.0, heavy_scale=[0.98, 1.02])
EVAL_KG = MEAS['total_kg']
V06_TRAIN_CENTRE_KG = 1.711                             # centre of V06's 1.66-1.76 kg training range (= the 21 Nov measurement)


def _install_mass_placements():
    """Adds the V7 placements to juan_imitation/mass_variants.apply IN MEMORY (the file is not edited):
      v7_shell  CAD torso EXCLUDES covers and LiDAR / camera: torso core scaled to (total - legs - 141 g covers - 96 g LiDAR/camera),
                CoM / inertia shape of the CAD torso; front cover 74 g on the FRONT halves and back cover 67 g on the BACK halves of
                the two CAD shell boxes (2 mm thin walls, mass by area); 96 g block at the LiDAR bracket (LIDAR_BLOCK).
      v7_cad    CAD torso INCLUDES the covers (their asymmetry is in the CAD geometry), not the LiDAR / camera: CAD torso scaled to
                (total - legs - 96 g), CoM unchanged; 96 g block at the LiDAR bracket.
    Legs and feet keep their CAD masses in both. For totals other than 1.806 kg (training range) the difference goes to the torso core."""
    import mujoco
    import mass_variants as MV
    if getattr(MV, '_v7_installed', False):
        return MV
    orig_apply = MV.apply

    def halves(center, size, sign):
        c, s = np.asarray(center, float), np.asarray(size, float)
        d = s[1] / 4.0                                    # body y = fore-aft; forward = -y
        cc = c + sign * d * FWD_BODY
        return cc, np.array([s[0], s[1] / 2.0, s[2]])

    def apply(env, name, target_kg=MV.TARGET_KG):
        if name not in ('v7_shell', 'v7_cad'):
            return orig_apply(env, name, target_kg)
        m, d, root = env.model, env.data, env.root
        m.body_mass[:], m.body_inertia[:], m.body_ipos[:] = env.nominal['mass'], env.nominal['inertia'], env.nominal['ipos']
        if not hasattr(env, '_iquat0'):
            env._iquat0 = m.body_iquat.copy()
        m.body_iquat[:] = env._iquat0
        base = float(m.body_mass[1:].sum())
        legs = base - float(m.body_mass[root])
        lid = MEAS['lidar_camera_kg']
        covers = MEAS['cover_front_kg'] + MEAS['cover_back_kg']
        if name == 'v7_shell':
            core = target_kg - legs - covers - lid
        else:
            core = target_kg - legs - lid
        k = core / float(m.body_mass[root])
        m.body_mass[root] *= k
        m.body_inertia[root] *= k
        if name == 'v7_shell':
            parts = []
            for kg, sign in ((MEAS['cover_front_kg'], +1.0), (MEAS['cover_back_kg'], -1.0)):
                hs = [halves(c, s, sign) for c, s in SHELLS]
                area = [2 * (s[0] * s[1] + s[1] * s[2] + s[0] * s[2]) for _, s in hs]
                parts += [(kg * a / sum(area), c, s) for (c, s), a in zip(hs, area)]
            MV._merge_shells(m, root, parts)
        MV._merge(m, root, [(lid, LIDAR_BLOCK[0], LIDAR_BLOCK[1])])
        mujoco.mj_setConst(m, d)
        old_w = env.weight
        env.weight = float(m.body_subtreemass[root] * -m.opt.gravity[2])
        kk = env.weight / old_w
        tr = env.tracker
        tr.unload, tr.load, tr.slip_load = tr.unload * kk, tr.load * kk, tr.slip_load * kk
        env.nominal.update({'mass': m.body_mass.copy(), 'inertia': m.body_inertia.copy(), 'ipos': m.body_ipos.copy()})
        from blue_bot_rl import robot as R
        mujoco.mj_forward(m, d)
        whole = R.BODY_FROM_ROBOT.T @ (d.subtree_com[root] - d.xpos[root])
        return {'variant': name, 'mass_kg': float(m.body_subtreemass[root]), 'torso_kg': float(m.body_mass[root]),
                'torso_com_robot_mm': (1000 * (R.BODY_FROM_ROBOT.T @ m.body_ipos[root])).round(1).tolist(),
                'whole_com_robot_mm': (1000 * whole).round(1).tolist(), 'torso_inertia_diag': m.body_inertia[root].round(6).tolist()}

    MV.apply = apply
    MV._v7_installed = True
    return MV


def _install_local_passed():
    """V06's code reads the promoted startup model from v06_stable_start/results/V06A_PASSED.json, whose paths point at another
    machine. Point b_common at a LOCAL copy inside this experiment (same content, this package's paths) - nothing in repo is edited."""
    import b_common as B
    p = RESULTS / 'V06A_PASSED_local.json'
    if not p.exists():
        RESULTS.mkdir(parents=True, exist_ok=True)
        rec = {'review': 'see results/V06A2_review', 'stage': 'V06-A2', 'module_zip': str(PARENT_FILES['a2_zip']),
               'spec': ['v06', str(PARENT_FILES['a2_zip']), str(PARENT_FILES['v05a_zip']), str(PARENT_FILES['v05a_vecnormalize']), 1.0],
               'checkpoint': 'checkpoint_400k', 'run': str(A2.parent.parent), 'note': 'walk_v7 local copy of repo/v06_stable_start/results/V06A_PASSED.json'}
        p.write_text(json.dumps(rec, indent=1) + '\n')
    B.PASSED = p
    return B


def stub_cycle(variant='a'):
    """juan_imitation/out/juan_cycle.json is not in this package (nor in ~/Downloads/blue_bot_rl_mac). V06's environment chain
    builds a JuanReference at construction and V04Env then REPLACES it with Goal V2's SteppingReference (cfg robust.v04.reference
    = 'v2'), so the cycle's content should not matter. A stub is written inside this experiment; the preflight proves independence
    by running identical episodes with two different stubs ('a', 'b') and requiring bit-identical trajectories."""
    p = RESULTS / f'stub_juan_cycle_{variant}.json'
    if not p.exists():
        RESULTS.mkdir(parents=True, exist_ok=True)
        n = 64
        ph = np.linspace(0, 1, n, endpoint=False)
        k = 1.0 if variant == 'a' else 1.7
        rec = {'note': 'STUB written by experiments/walk_v7 (not Juan data); replaced by Goal V2 SteppingReference in V04Env',
               'swing_frac': 0.42 if variant == 'a' else 0.35, 'left_mid_swing_phase': 0.25 if variant == 'a' else 0.6,
               'stance_travel_mm': 30.0 * k,
               'curves': {'X': (0.5 * np.sin(2 * np.pi * ph) * k).tolist(), 'Z': np.clip(np.sin(2 * np.pi * ph), 0, None).tolist(),
                          'bob': (0.01 * k * np.cos(4 * np.pi * ph)).tolist()}}
        p.write_text(json.dumps(rec) + '\n')
    return p


def _install_stub_cycle():
    import juan_reference as JR
    JR.CYCLE = stub_cycle(os.environ.get('V7_STUB_CYCLE', 'a'))
    return JR


MV = _install_mass_placements()
B = _install_local_passed()
JR = _install_stub_cycle()


def v7_config(mass=None):
    """V06-B3-A 300K's saved training config, with ONLY the mass model replaced (robust.juan) and a v7 block added."""
    cfg_d = json.loads(PARENT_FILES['b3a_config'].read_text())
    cfg_d['robust']['juan'] = {**cfg_d['robust']['juan'], **(mass or MASS)}
    cfg_d['robust']['v7'] = {'parent': 'V06-B3-A 300K', 'k7': K7, 'mass': mass or MASS, 'meas': MEAS, 'w_e': 0.02, 'w_e_smooth': 0.02}
    return cfg_d


def push_state(env_or_venv):
    """The same curriculum / level state V06-B3 pushed into every training worker (v06_train.push_state + b3 stage target)."""
    st = json.loads(PARENT_FILES['v05a_curriculum'].read_text())
    call = (lambda n, *a: env_or_venv.env_method(n, *a)) if hasattr(env_or_venv, 'env_method') else (lambda n, *a: getattr(env_or_venv, n)(*a))
    call('set_curriculum_state', st)
    call('set_speed_cap', 0.065)
    call('set_ss_state', {'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 1.0})
    call('set_v04_level', 1.0)
    call('set_v06_level', 1.0)
    call('set_speed_cap', TARGET)
    call('set_stage_target', TARGET)


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def robot_frame_com(env):
    import mujoco
    from blue_bot_rl import robot as R
    mujoco.mj_forward(env.model, env.data)
    d, root = env.data, env.root
    return 1000 * (R.BODY_FROM_ROBOT.T @ (d.subtree_com[root] - d.xpos[root]))
