"""BlueBot Walk V8: shared definitions. SIMULATION ONLY. Nothing outside experiments/walk_v8 is written.

V8 = the frozen V06-A2 400K composite that ran on the Pi (V05-A 450K base + V06-A2 400K startup correction, K_s = 1.0)
plus ONE new trainable residual e, active for the whole episode (startup AND sustained walking):

    a = clip( a_V05A + 1.0 w(t) d_A2 + K8 e ,  -1, 1 )            K8 = 0.5  (+-0.5 action units = +-7.2 deg joint target)

    e sees exactly the 116 inputs V06-A2's correction sees on the Pi (V05-A's normalized actor observation, w(t), elapsed time,
    V05-A's own action). e is initialised from V06-A2 400K's own learner network (actor + critic) with its OUTPUT LAYER ZEROED,
    so at step 0 e = 0 and V8 reproduces the deployed V06-A2 composite (v8_preflight checks it against portable/v06a2_400k, the
    byte-identical files the Pi logged).

Three branches differ ONLY in the floor friction they train on (env_v8 friction treatments, frozen in results/friction_frozen.json
by probe.py before any training): V8-A very slippery (fixed), V8-B moderately slippery (fixed), V8-C randomized per episode.
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                   # experiments/walk_v8
PKG = EXP.parents[1]                                # BlueBot_models_20261123
REPO = PKG / 'repo'
V6 = REPO / 'v06_stable_start'
PATHS = [str(REPO), str(REPO / 'juan_imitation'), str(REPO / 'startup_stability_exp'), str(REPO / 'ss10m_exp'),
         str(REPO / 'v03_balance_juan'), str(REPO / 'v04_impact_robust'), str(REPO / 'v05_safe_acceleration'), str(V6),
         str(V6 / 'a2'), str(V6 / 'b'), str(HERE)]
for p in PATHS:
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['PYTHONPATH'] = os.pathsep.join(PATHS + [os.environ.get('PYTHONPATH', '')])
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.dont_write_bytecode = True

RUNS = REPO / 'runs_v2'
A2 = RUNS / 'v06_A2_startup' / 'checkpoints' / 'checkpoint_400k'
V05A = RUNS / 'v05_A_cons' / 'checkpoints' / 'checkpoint_450k'
PORTABLE = PKG / 'portable' / 'v06a2_400k'
PARENT_FILES = {'a2_zip': Path(str(A2) + '.zip'), 'a2_vecnormalize': Path(str(A2) + '_vecnormalize.pkl'),
                'a2_config': Path(str(A2) + '_config.json'), 'v05a_zip': Path(str(V05A) + '.zip'),
                'v05a_vecnormalize': Path(str(V05A) + '_vecnormalize.pkl'), 'v05a_curriculum': Path(str(V05A) + '_curriculum.json')}
PARENT_SHA256 = {'a2_zip': '4c365294eb82e2be', 'v05a_zip': '12f817ad29bf7bc3', 'v05a_vecnormalize': 'd300eb44e62578df'}
# the files the Pi logged for the V06-A2 floor runs of 2026-11-29 (policy_log.json model_components_sha256)
PI_COMPONENTS = {'base_actor.npz': '40597612fa821a1acf04785ce471dcb23e877296a140041ef0abb84f6c6a1978',
                 'startup_actor.npz': '5340f676e577bf0225cb822bd1188530e848bc6bc77c1ad246a11b1f4b0913b7',
                 'controller.json': '3ebd729c0681da10ddee8dca78baeb097f7d35cb981476b188ffe8912dcba733'}
PI_PORTABLE_PY = ('bluebot_portable.py', 'f618b2e29c408e317cab2822d8a5d7ca861acee4f78c2959aae6e4da3b9d76b8')
PI_ACTOR_SHA256 = '72f2c4e5cff351f7ce126672af1bfb9d0895e9a745c47c31dadc68ae26f23333'
RESULTS = EXP / 'results'
RUNS_V8 = EXP / 'runs'
K8 = 0.5
PPO_STD_APPLIED = 0.09                              # V06-A2's applied exploration std (action units): learner std 0.18 at K8 0.5
BRANCHES = ('A', 'B', 'C')
SEEDS = {'V8_PROBE': 11_000_000, 'V8_DEV': 11_100_000, 'V8_FINAL': 11_600_000, 'V8_VIDEO': 11_900_000}

# ---------------------------------------------------------------------------------------------------------------- mass (= Walk V7)
MEAS = dict(total_kg=1.806, no_cover_kg=1.665, cover_front_kg=0.074, cover_back_kg=0.067, prev_no_cover_no_lidar_kg=1.569)
MEAS['lidar_camera_kg'] = round(MEAS['no_cover_kg'] - MEAS['prev_no_cover_no_lidar_kg'], 4)       # 0.096
LIDAR_BRACKET = np.array([0.0, -0.0068, 0.461458])
LIDAR_BLOCK = (LIDAR_BRACKET + np.array([0.0, 0.0, 0.0155 + 0.020]), np.array([0.07, 0.07, 0.04]))      # labelled assumption (V7)
SHELLS = [((0.0, -0.0085, 0.393109), (0.1556, 0.1158, 0.1476)), ((0.0, -0.01475, 0.29095), (0.1610, 0.0825, 0.0665))]
FWD_BODY = np.array([0.0, -1.0, 0.0])
MASS = dict(placements=['v7_shell', 'v7_cad'], heavy_kg=[1.755, 1.855], p_heavy=1.0, heavy_scale=[0.98, 1.02])
EVAL_KG = MEAS['total_kg']
EVAL_PLACEMENTS = [('v7_shell', EVAL_KG), ('v7_cad', EVAL_KG)]


def _install_mass_placements():
    """The Walk V7 placements (v7_shell: CAD torso without covers + 74 g / 67 g cover halves + 96 g LiDAR/camera block;
    v7_cad: CAD torso with covers + the 96 g block), added to juan_imitation/mass_variants.apply IN MEMORY."""
    import mujoco
    import mass_variants as MV
    if getattr(MV, '_v7_installed', False):
        return MV
    orig_apply = MV.apply

    def halves(center, size, sign):
        c, s = np.asarray(center, float), np.asarray(size, float)
        cc = c + sign * (s[1] / 4.0) * FWD_BODY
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
        core = target_kg - legs - lid - (covers if name == 'v7_shell' else 0.0)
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
        mujoco.mj_forward(m, d)
        return {'variant': name, 'mass_kg': float(m.body_subtreemass[root]), 'torso_kg': float(m.body_mass[root])}

    MV.apply = apply
    MV._v7_installed = True
    return MV


def _install_local_passed():
    """V06's code reads the promoted startup model from v06_stable_start/results/V06A_PASSED.json (paths of another machine).
    Point b_common at a LOCAL copy inside this experiment - nothing in repo is edited."""
    import b_common as B
    p = RESULTS / 'V06A_PASSED_local.json'
    if not p.exists():
        RESULTS.mkdir(parents=True, exist_ok=True)
        rec = {'stage': 'V06-A2', 'module_zip': str(PARENT_FILES['a2_zip']),
               'spec': ['v06', str(PARENT_FILES['a2_zip']), str(PARENT_FILES['v05a_zip']), str(PARENT_FILES['v05a_vecnormalize']), 1.0],
               'checkpoint': 'checkpoint_400k', 'note': 'walk_v8 local copy of repo/v06_stable_start/results/V06A_PASSED.json'}
        p.write_text(json.dumps(rec, indent=1) + '\n')
    B.PASSED = p
    return B


def stub_cycle(variant='a'):
    """juan_imitation/out/juan_cycle.json is not in this package; V04Env replaces the Juan reference with Goal V2's
    SteppingReference, so its content does not matter (Walk V7 preflight check 3: two different stubs, bit-identical episodes)."""
    p = RESULTS / f'stub_juan_cycle_{variant}.json'
    if not p.exists():
        RESULTS.mkdir(parents=True, exist_ok=True)
        ph = np.linspace(0, 1, 64, endpoint=False)
        k = 1.0 if variant == 'a' else 1.7
        rec = {'note': 'STUB (not Juan data); replaced by Goal V2 SteppingReference in V04Env', 'swing_frac': 0.42 if variant == 'a' else 0.35,
               'left_mid_swing_phase': 0.25 if variant == 'a' else 0.6, 'stance_travel_mm': 30.0 * k,
               'curves': {'X': (0.5 * np.sin(2 * np.pi * ph) * k).tolist(), 'Z': np.clip(np.sin(2 * np.pi * ph), 0, None).tolist(),
                          'bob': (0.01 * k * np.cos(4 * np.pi * ph)).tolist()}}
        p.write_text(json.dumps(rec) + '\n')
    return p


def _install_stub_cycle():
    import juan_reference as JR
    JR.CYCLE = stub_cycle(os.environ.get('V8_STUB_CYCLE', 'a'))
    return JR


MV = _install_mass_placements()
B = _install_local_passed()
JR = _install_stub_cycle()


def v8_config(branch, friction):
    """V06-A2 400K's saved training config, with ONLY the mass model replaced (robust.juan) and a v8 block added
    (branch friction treatment + the V8 objective's settings, identical for every branch apart from 'friction')."""
    import env_v8 as E
    cfg_d = json.loads(PARENT_FILES['a2_config'].read_text())
    cfg_d['robust']['juan'] = {**cfg_d['robust']['juan'], **MASS}
    cfg_d['robust']['v8'] = {'parent': 'V06-A2 400K composite (Pi)', 'k8': K8, 'branch': branch, 'friction': friction,
                             'episodes': E.EPISODES, 'reward': E.R8, 'mass': MASS, 'meas': MEAS}
    return cfg_d


def push_state(env_or_venv):
    """The curriculum / level state V06-A2 trained under (V05-A's saved curriculum, speed cap 0.065, SS stage 1, V04 level 1,
    startup level 1)."""
    st = json.loads(PARENT_FILES['v05a_curriculum'].read_text())
    call = (lambda n, *a: env_or_venv.env_method(n, *a)) if hasattr(env_or_venv, 'env_method') else (lambda n, *a: getattr(env_or_venv, n)(*a))
    call('set_curriculum_state', st)
    call('set_speed_cap', 0.065)
    call('set_ss_state', {'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 1.0})
    call('set_v04_level', 1.0)
    call('set_v06_level', 1.0)


def frozen_friction():
    p = RESULTS / 'friction_frozen.json'
    if not p.exists():
        raise SystemExit(f'{p} missing: run probe.py first (friction levels are frozen before any training)')
    return json.loads(p.read_text())


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
