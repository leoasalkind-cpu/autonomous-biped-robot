"""V06-B shared definitions (SIMULATION ONLY): the 3-network composite and its spec.

    a = clip( a_V05A(obs)                                   frozen cruising base (V05-A 450K + its frozen VecNormalize)
            + K_s * w(t)       * delta_V06A2(x)             frozen startup correction (V06-A2 400K, K_s = 1.0)
            + K_c * (1 - w(t)) * rho_V06B(x),  -1, 1 )      TRAINABLE speed-conditioned cruising residual (K_c = 1.0)
    w(t) = 1 to 1.5 s, cosine to 0 at 2.5 s (v06_startup.window); x = the V06 learner observation (V05-A's normalized actor
    obs, w, t/2.5, a_V05A | privileged for the critic only). The command (incl. the target speed) is inside V05-A's obs.
While w = 1 (t <= 1.5 s) the residual has no effect: the start is V06-A2's, bit for bit, whatever V06-B learns. During the
fade the two corrections cross-fade continuously (no command discontinuity). The startup module always receives V05-A's own
action - exactly the input it was trained on. With rho = 0 the composite equals V06-A2 exactly (checked bit-for-bit).
spec = ('v06b', base_zip, base_pkl, startup_zip, K_s, cruise_zip | None, K_c)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402

ROOT = V6.parent
K_C = 1.0
PASSED = V6 / 'results' / 'V06A_PASSED.json'
A2_RUN = ROOT / 'runs_v2' / 'v06_A2_startup'
A2_CK = A2_RUN / 'checkpoints' / 'checkpoint_400k'
C.SEEDS.update({'V06B_PROBE': 7_000_000, 'V06B2_DEV': 7_100_000, 'V06B2_SELECT': 7_300_000, 'V06B2_FINAL': 7_600_000})
STAGES = (0.070, 0.075, 0.080)


def a2_spec():
    """the promoted V06-A2 composite (from results/V06A_PASSED.json, checked against the expected checkpoint)."""
    P = json.loads(PASSED.read_text())
    sp = tuple(P['spec'])
    if P.get('stage') != 'V06-A2' or Path(sp[1]).resolve() != Path(str(A2_CK) + '.zip').resolve():
        raise SystemExit(f'V06A_PASSED.json does not name V06-A2 checkpoint_400k: {P}')
    return sp


def b_spec(cruise_zip=None, k_c=K_C):
    sp = a2_spec()
    return ('v06b', sp[2], sp[3], sp[1], S.spec_k(sp), None if cruise_zip is None else str(cruise_zip), float(k_c))


def is_b(p):
    return isinstance(p, (tuple, list)) and len(p) == 7 and p[0] == 'v06b'


def compose_b(a_base, delta_s, k_s, rho, k_c, t):
    w = S.window(t)
    return np.clip(np.asarray(a_base) + k_s * w * np.asarray(delta_s) + k_c * (1.0 - w) * np.asarray(rho), -1.0, 1.0)


class CompositeB:
    """predict(obs_norm) with SB3's signature; obs_norm = V05-A-normalized observation; clock() = seconds since the start."""

    def __init__(self, base, startup, k_s, cruise, k_c, clock):
        self.base, self.startup, self.k_s, self.cruise, self.k_c, self.clock = base, startup, float(k_s), cruise, float(k_c), clock
        self.last = {}

    def predict(self, obs_norm, deterministic=True, state=None, episode_start=None):
        obs_norm = np.atleast_2d(obs_norm)
        t = float(self.clock())
        w = S.window(t)
        a_b = self.base.act(obs_norm)
        x = S.learner_obs(obs_norm, t, a_b) if (w > 0.0 or self.cruise is not None) else None
        d = self.startup.delta(x) if w > 0.0 else np.zeros_like(a_b)
        if self.cruise is not None and w < 1.0:
            r = self.cruise.delta(x)
            a = np.clip(a_b + self.k_s * w * d + self.k_c * (1.0 - w) * r, -1.0, 1.0)
        else:                                                   # identical arithmetic to V06-A2's Composite
            r = np.zeros_like(a_b)
            a = S.compose(a_b, d, t, self.k_s)
        self.last = {'t': t, 'w': w, 'a_base': a_b[0], 'delta': d[0], 'rho': r[0]}
        return a, None


def load_b(spec, ld, cfg_d, clock):
    """spec -> (CompositeB, base VecNormalize); ld = the evaluator's own loader for plain (zip, pkl) policies."""
    _, bz, bp, sz, ks, cz, kc = spec
    base_model, vn = ld((bz, bp), cfg_d)
    base = S.FrozenBase.__new__(S.FrozenBase)
    base.model, base.vn = base_model, vn
    return CompositeB(base, S.StartupModule(sz), ks, S.StartupModule(cz) if cz else None, kc, clock), vn
