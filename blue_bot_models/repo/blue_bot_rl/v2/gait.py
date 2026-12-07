"""Corrected gait measurements for Blue Bot (used by the v2 env, the reference validator and evaluation).

What v1 got wrong (blue_bot_rl/env.py `_measure` / `episode_metrics`), checked in scripts/v2_diagnose.py:
  * a "touchdown" was any 0 -> 1 change of the 20 ms peak-force contact flag, so the initial settling drop
    after reset counted as 2 touchdowns + 1 "alternating step", and force chatter counted as steps;
  * "stance slip" was the speed of ONE box corner (the first of the tied lowest corners), so a foot rocking
    on its edge (rotation x 70 mm lever) read as slip even with the contact patch stationary;
  * swing clearance was only booked on a touchdown that ended a > 2 mm excursion, with no airtime check.

Here:
  * foot load = sum of MuJoCo contact NORMAL forces between that foot's geoms and the floor;
  * a foot lifts off when its load drops below `unload_bw` x body weight, and touches down when it rises
    above `load_bw`; a REAL STEP is a touchdown after >= `min_air_s` unloaded with peak sole clearance
    >= `min_clear_m` (lowest corner of the sole/shoe boxes above the floor);
  * an ALTERNATING STEP is a real step by the other foot than the previous real step;
  * slip = horizontal displacement, over one control step, of the foot's MATERIAL point that was at the
    force-weighted contact centroid at the previous step, counted while the foot carries >= `slip_load_bw`
    of body weight at both steps. Rolling about an edge moves the contact point but not that material
    point (no slip); sliding inside a 20 ms control step is still captured (it is a displacement, not a
    sampled velocity).
"""
from __future__ import annotations

import mujoco
import numpy as np

BOX_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


class GaitTracker:
    def __init__(self, env, unload_bw=0.02, load_bw=0.10, min_air_s=0.06, min_clear_m=0.005, slip_load_bw=0.2):
        self.env = env
        m = env.model
        self.unload, self.load = unload_bw * env.weight, load_bw * env.weight
        self.min_air, self.min_clear, self.slip_load = min_air_s, min_clear_m, slip_load_bw * env.weight
        self.geom_foot = env.geom_foot              # -1 or leg index (physical order)
        self.world = env.geom_is_world
        self._f6 = np.zeros(6)
        self._v6 = np.zeros(6)
        self.foot_geoms = env.foot_geoms
        self.floor_z = 0.0
        self.reset()

    def reset(self):
        self.t = 0.0
        self.airborne = np.zeros(2, bool)          # start in stance (robot is put on the floor)
        self.air_start = np.zeros(2)
        self.air_peak = np.zeros(2)
        self.last_step_leg = -1
        self.steps, self.alt_steps = 0, 0
        self.step_clear, self.step_air, self.step_legs, self.step_times = [], [], [], []
        self.slip_m = np.zeros(2)
        self.stance_s = np.zeros(2)
        self.max_slip_speed = 0.0
        self.loads = np.zeros(2)
        self.prev_local = [None, None]            # previous contact centroid in the foot body frame
        self.prev_world = [None, None]
        self.clearance = np.zeros(2)
        self.slip_speed = np.zeros(2)
        self.new_step = np.zeros(2, bool)           # set on the control step a real step lands
        self.new_alt_step = False
        self.liftoffs = 0

    # ------------------------------------------------------------------ raw measurements
    def foot_loads(self):
        """(normal load per foot N, contact centroid per foot (2, 3))."""
        m, d = self.env.model, self.env.data
        loads, cen = np.zeros(2), np.zeros((2, 3))
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if self.world[g1] == self.world[g2]:
                continue
            leg = self.geom_foot[g2 if self.world[g1] else g1]
            if leg < 0:
                continue
            mujoco.mj_contactForce(m, d, i, self._f6)
            fn = max(self._f6[0], 0.0)
            loads[leg] += fn
            cen[leg] += fn * c.pos
        for leg in (0, 1):
            if loads[leg] > 1e-9:
                cen[leg] /= loads[leg]
        return loads, cen

    def sole_clearance(self):
        m, d = self.env.model, self.env.data
        out = np.empty(2)
        for leg in (0, 1):
            z = np.inf
            for g in self.foot_geoms[leg]:
                pts = d.geom_xpos[g] + (BOX_CORNERS * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
                z = min(z, pts[:, 2].min())
            out[leg] = z - self.floor_z
        return out

    def point_velocity(self, leg, p):
        m, d = self.env.model, self.env.data
        bid = self.env.foot_bodies[leg]
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, bid, self._v6, 0)
        return self._v6[3:] + np.cross(self._v6[:3], p - d.xpos[bid])

    # ------------------------------------------------------------------ per control step
    def update(self, dt):
        self.t += dt
        loads, cen = self.foot_loads()
        clear = self.sole_clearance()
        self.loads, self.clearance = loads, clear
        self.new_step[:] = False
        self.new_alt_step = False
        d = self.env.data
        for leg in (0, 1):
            bid = self.env.foot_bodies[leg]
            Rb, pb = d.xmat[bid].reshape(3, 3), d.xpos[bid]
            if loads[leg] >= self.slip_load:
                if self.prev_local[leg] is not None and dt > 0:
                    moved = pb + Rb @ self.prev_local[leg] - self.prev_world[leg]
                    dist = float(np.hypot(moved[0], moved[1]))
                    sp = dist / dt
                    self.slip_m[leg] += dist
                    self.stance_s[leg] += dt
                    self.max_slip_speed = max(self.max_slip_speed, sp)
                    self.slip_speed[leg] = sp
                else:
                    self.slip_speed[leg] = 0.0
                self.prev_local[leg] = Rb.T @ (cen[leg] - pb)
                self.prev_world[leg] = cen[leg].copy()
            else:
                self.slip_speed[leg] = 0.0
                self.prev_local[leg] = self.prev_world[leg] = None
            if not self.airborne[leg]:
                if loads[leg] < self.unload:
                    self.airborne[leg] = True
                    self.air_start[leg] = self.t
                    self.air_peak[leg] = clear[leg]
                    self.liftoffs += 1
            else:
                self.air_peak[leg] = max(self.air_peak[leg], clear[leg])
                if loads[leg] > self.load:
                    self.airborne[leg] = False
                    air = self.t - self.air_start[leg]
                    if air >= self.min_air and self.air_peak[leg] >= self.min_clear:
                        self.steps += 1
                        self.new_step[leg] = True
                        self.step_clear.append(float(self.air_peak[leg]))
                        self.step_air.append(float(air))
                        self.step_legs.append(leg)
                        self.step_times.append(self.t)
                        if self.last_step_leg >= 0 and leg != self.last_step_leg:
                            self.alt_steps += 1
                            self.new_alt_step = True
                        self.last_step_leg = leg
        return loads, clear

    def summary(self):
        st = max(self.stance_s.sum(), 1e-9)
        n = self.steps
        return {'real_steps': float(n), 'alternating_steps': float(self.alt_steps),
                'alternating_share': self.alt_steps / max(n - 1, 1) if n > 1 else 0.0,
                'steps_left': float(sum(1 for l in self.step_legs if l == 0)),
                'steps_right': float(sum(1 for l in self.step_legs if l == 1)),
                'mean_step_clearance_mm': 1000 * float(np.mean(self.step_clear)) if n else 0.0,
                'min_step_clearance_mm': 1000 * float(np.min(self.step_clear)) if n else 0.0,
                'mean_airtime_s': float(np.mean(self.step_air)) if n else 0.0,
                'liftoffs': float(self.liftoffs),
                'stance_slip_m': float(self.slip_m.sum()),
                'mean_stance_slip_speed_mps': float(self.slip_m.sum() / st),
                'max_slip_speed_mps': float(self.max_slip_speed)}
