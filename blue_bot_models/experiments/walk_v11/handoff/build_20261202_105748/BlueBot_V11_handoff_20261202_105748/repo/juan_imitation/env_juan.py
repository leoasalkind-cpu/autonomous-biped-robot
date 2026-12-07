"""Goal JI: Goal V2 fine-tuned on the Juan-derived reference (task-space retarget, 9 mm crouch). SIMULATION ONLY.

Base = Goal V3.1's environment at level 0 = Goal V2's task and reward EXACTLY (no reward term is added or changed).
Only the scripted reference is replaced by juan_reference.JuanReference (crouch_m 9 mm). Goal V2's own reward terms that
read the reference therefore become the (bounded) imitation signal automatically:
  imitation      w * imitation_weight * exp(-mean (q - q_ref)^2 / sigma^2)   joint tracking of the Juan-derived targets
  contact_match  stance / swing schedule = Juan's timing (swing fraction 0.42)
  clearance      lift profile = Juan's shape at Blue Bot's 8.6 mm
imitation_weight keeps Goal V2's curriculum value (0.465); balance, progress, safety, stop rules, joint limits (ankle
-19.8 deg) and the hardware / servo model are Goal V2's.

Mass randomization (training episodes only): with probability p_heavy one of the mass_variants placements is applied
with a total mass drawn from heavy_kg (1.85 .. 2.15 kg; 2.05 kg = the previously reported weight), otherwise the model
as built (1.686 kg). The variant is applied INSIDE randomize_physics, before Goal V2's own randomization, which then
acts on top (its total / torso mass scales narrowed to +-3 % in heavy episodes so the missing mass is not counted twice).
"""
import numpy as np

from blue_bot_rl.v2.env_goal31 import BlueBotGoal31Env, make_goal31

JI = dict(crouch_m=0.009, p_heavy=0.75, heavy_kg=(1.85, 2.15), heavy_scale=(0.97, 1.03),
          placements=('torso_mid', 'torso_high', 'high_back', 'proportional'))


def make_juan(cfg2, overrides=None):
    make_goal31(cfg2, overrides={'level': 0.0})
    ji = {**JI, **(overrides or {})}
    ji['placements'] = list(ji['placements'])
    ji['heavy_kg'] = list(ji['heavy_kg'])
    ji['heavy_scale'] = list(ji['heavy_scale'])
    cfg2.robust['juan'] = ji
    cfg2.reference.speed_gain = 1.0
    return cfg2


class BlueBotJuanEnv(BlueBotGoal31Env):
    def __init__(self, config=None):
        super().__init__(config)
        import juan_reference as JR
        self.ji = {**JI, **self.rb.get('juan', {})}
        JR.install(self)
        self.reference.p.crouch_m = float(self.ji['crouch_m'])
        self._base = {'nominal': {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in self.nominal.items()},
                      'iquat': self.model.body_iquat.copy(), 'weight': self.weight,
                      'thr': (self.tracker.unload, self.tracker.load, self.tracker.slip_load)}
        self.mass_info = {'variant': 'model'}
        self.forced_mass = None                      # evaluation: (variant, kg) or None
        self.set_v31_level(0.0)

    def set_v31_level(self, lam):
        return super().set_v31_level(0.0)

    def set_su_level(self, lam):                     # schedule-callback compatibility (no introduction level here)
        return 0.0

    def _restore_mass(self):
        b = self._base
        self.nominal.update({k: (v.copy() if hasattr(v, 'copy') else v) for k, v in b['nominal'].items()})
        self.model.body_iquat[:] = b['iquat']
        self.model.body_mass[:], self.model.body_inertia[:], self.model.body_ipos[:] = (
            self.nominal['mass'], self.nominal['inertia'], self.nominal['ipos'])
        self.weight = b['weight']
        self.tracker.unload, self.tracker.load, self.tracker.slip_load = b['thr']

    def _choose_mass(self):
        if self.forced_mass is not None:
            return self.forced_mass
        if self.eval_case is None and self.np_random.uniform() < self.ji['p_heavy']:
            rng = self.np_random
            return (self.ji['placements'][int(rng.integers(len(self.ji['placements'])))], float(rng.uniform(*self.ji['heavy_kg'])))
        return None

    def _apply_mass(self):
        """Restore the model as built, then apply this episode's mass variant to model AND nominal arrays."""
        import mujoco
        import mass_variants as MV
        self._restore_mass()
        mujoco.mj_setConst(self.model, self.data)
        choice = self._choose_mass()
        self.mass_info = MV.apply(self, choice[0], choice[1]) if choice else {'variant': 'model'}
        return choice

    def randomize_physics(self):
        # BlueBotEnv.reset() calls this BEFORE _start_episode: the variant must be in place first so Goal V2's own
        # randomization (per-body x0.95-1.05, CoM offset, friction, servos ...) acts on the heavier robot. In heavy
        # episodes Goal V2's "unmodelled mass" scales (total x0.95-1.10, torso x0.95-1.15) are narrowed to +-3 %:
        # the explicit 1.85-2.15 kg variant already represents that missing mass (no double counting).
        choice = self._apply_mass()
        c = self.cfg.randomization
        saved = (c.total_mass_scale, c.torso_mass_scale)
        if choice is not None:
            c.total_mass_scale, c.torso_mass_scale = tuple(self.ji['heavy_scale']), tuple(self.ji['heavy_scale'])
        try:
            super().randomize_physics()
        finally:
            c.total_mass_scale, c.torso_mass_scale = saved

    def set_nominal_physics(self):
        if getattr(self, '_base', None) is not None:           # randomization off (evaluation): variant only
            self._apply_mass()
        super().set_nominal_physics()

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if (term or trunc) and 'episode_metrics' in info:
            info['episode_metrics']['ji_mass_kg'] = float(self.mass_info.get('mass_kg', self._base['weight'] / 9.81))
        return obs, r, term, trunc, info
