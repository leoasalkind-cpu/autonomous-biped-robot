"""Goal SS (startup stability, sagittal): an OPTIONAL fine-tune on top of the Juan imitation policy. SIMULATION ONLY.

Isolated: a new class composed from two existing, UNCHANGED environments (nothing in blue_bot_rl/ or juan_imitation/
is edited; the live 50M run never imports this file):
  juan_imitation.env_juan.BlueBotJuanEnv     Juan reference (9 mm crouch), measured-mass sampling (1.66-1.76 kg,
                                             CAD-scaled / cover-shell placements), Goal V2 task / reward / stop rules
  blue_bot_rl.v2.env_startup.BlueBotStartupEnv  Goal SU startup stages + bounded startup terms (already implemented and
                                             reward-replayed, never trained), rehearsal / short-episode curriculum
MRO: GoalSS -> Juan -> Startup -> Goal3.1 (all methods call super(), so each layer applies once). Juan's set_su_level is a
no-op on purpose (its schedule has no introduction level); GoalSS restores the Startup one.

What is changed, and why (diagnosis: startup_stability_exp/README.md):
  1. SAGITTAL weighting of the existing startup terms. Measured failure = pitch (+13 deg at 0.9 s, 61 deg/s), roll stayed
     <= 3.4 deg. Goal SU had pitch caps 0.03 / 0.02 (vs roll 0.04 / 0.04): raised to 0.08 / 0.06, pitch-rate dead zone
     25/45 -> 20/35 deg/s. Roll / lateral terms unchanged. Penalty budget unchanged (reward scale >= 0.82).
  2. CoM fore-aft range extended FORWARD: Goal V2 trained with -35 .. +10 mm (backward-biased, plus a fitted backward-
     fall case at -30 mm). In simulation Goal V2's early correction does not adapt to the CoM (pre-emptive lunge) and it
     falls forward at +25 mm (+13.4 deg at 0.46 s, the real robot's peak). New: -35 .. +25 mm; backward side unchanged.
Variants (an ablation, so the smallest sufficient change is the one kept):
  A  make_juan_com       + BlueBotJuanEnv : change 2 only (CoM range), reward identical to the Juan run
  B  make_juan_startup   + GoalSSEnv      : changes 1 + 2 (CoM range + sagittal startup terms)
Unchanged: reference, its 1 s amplitude ramp and the 0.01 m/s^2 command ramp, hardware / delay model (30-70 ms dead time
= 65-110 ms effective, real 70-100 ms), joint limits, -19.8 deg ankle floor, 15 deg tilt stop, IMU model, observation and
action interface (a Juan / Goal V2 checkpoint loads as is).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation')):
    if p not in sys.path:
        sys.path.insert(0, p)

from blue_bot_rl.v2.env_startup import BlueBotStartupEnv, make_startup  # noqa: E402
from env_juan import BlueBotJuanEnv, make_juan  # noqa: E402

SS_STARTUP = dict(pitch=(1.5, 2.5, 3.0, 0.08), pitch_rate=(20.0, 35.0, 40.0, 0.06))
SS_PHYSICS = dict(com_fwd_mm=25.0, com_fore_aft=(-0.035, 0.025))
MEASURED_MASS = {'placements': ['cad_scaled', 'cover_shell'], 'heavy_kg': [1.66, 1.76], 'p_heavy': 1.0, 'heavy_scale': [0.98, 1.02]}


def make_juan_startup(cfg2, startup=None, physics=None, mass=MEASURED_MASS):
    """V2Config (Goal V2's / the Juan run's config) -> Goal SS config, in place. Both makers set Goal V3.1 level 0."""
    make_startup(cfg2, {**SS_STARTUP, **(startup or {})})
    make_juan(cfg2, mass)
    g = cfg2.robust['goal']
    for k, v in {**SS_PHYSICS, **(physics or {})}.items():
        g[k] = list(v) if isinstance(v, tuple) else v
    cfg2.robust['goal_ss'] = {'startup': {**SS_STARTUP, **(startup or {})}, 'physics': {**SS_PHYSICS, **(physics or {})}}
    return cfg2


def make_juan_com(cfg2, physics=None, mass=MEASURED_MASS):
    """Variant A (the SMALLEST change): the Juan run's environment exactly (BlueBotJuanEnv, Goal V2 reward, no startup
    terms, no curriculum change) with only the CoM fore-aft range extended forward. Use with BlueBotJuanEnv."""
    make_juan(cfg2, mass)
    g = cfg2.robust['goal']
    for k, v in {**SS_PHYSICS, **(physics or {})}.items():
        g[k] = list(v) if isinstance(v, tuple) else v
    cfg2.robust['goal_ss'] = {'variant': 'A_com_only', 'physics': {**SS_PHYSICS, **(physics or {})}}
    return cfg2


class GoalSSEnv(BlueBotJuanEnv, BlueBotStartupEnv):
    def set_su_level(self, lam):
        return BlueBotStartupEnv.set_su_level(self, lam)
