#!/usr/bin/env python3
"""V65 (12-13): build a TURN network (156 inputs) whose actor starts as a WALKER (147 inputs), e.g. V60.2 g1_2162k (SIMULATION ONLY).
Same policy class (AsymmetricActorCritic, mirror-symmetric by construction). Actor first layer: walker columns 0..115 -> turn 0..115 (the
deployable walker inputs, identical meaning), turn 116..124 (5 stop + 4 turn inputs) = 0 (the network starts by ignoring the turn command and
walks exactly like the walker; the heading target it already follows rotates with the plan), columns beyond 125 are masked for the actor
in both. Hidden / output layers and log_std = the walker's. Critic, masks and mirror maps = the template turn network's (V3 ckpt_15418k).
The template's _vecnormalize.pkl (return statistics only) is copied next to the new zip for train_v65.
    make_turn_from_walker.py WALKER_ZIP TEMPLATE_TURN_ZIP OUT_ZIP"""
import shutil
import sys
from pathlib import Path

import numpy as np
import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v65 as EV  # noqa: E402,F401  (paths)
import seq4  # noqa: E402

wz, tz, out = sys.argv[1:4]
W = seq4.pol(wz)
T = seq4.pol(tz)
ws, ts = W.policy.state_dict(), T.policy.state_dict()
new = {k: v.clone() for k, v in ts.items()}
w0 = ws['mlp_extractor.policy_net.0.weight']
n0 = th.zeros_like(ts['mlp_extractor.policy_net.0.weight'])
n0[:, :116] = w0[:, :116]
n0[:, 125:] = w0[:, 116:]
new['mlp_extractor.policy_net.0.weight'] = n0
for k in ('mlp_extractor.policy_net.0.bias', 'mlp_extractor.policy_net.2.weight', 'mlp_extractor.policy_net.2.bias', 'action_net.weight', 'action_net.bias', 'log_std'):
    new[k] = ws[k].clone()
assert np.array_equal(ws['pi_features_extractor.mask'].numpy()[:116], ts['pi_features_extractor.mask'].numpy()[:116])
assert np.array_equal(ws['act_perm'].numpy(), ts['act_perm'].numpy()) and np.array_equal(ws['act_sign'].numpy(), ts['act_sign'].numpy())
assert np.array_equal(ws['obs_perm'].numpy()[:116], ts['obs_perm'].numpy()[:116]) and np.array_equal(ws['obs_sign'].numpy()[:116], ts['obs_sign'].numpy()[:116])
T.policy.load_state_dict(new)
T.num_timesteps = 0
T.save(out)
shutil.copy2(tz[:-4] + '_vecnormalize.pkl', out[:-4] + '_vecnormalize.pkl')
# check: on random actor inputs the new turn actor == the walker actor (turn inputs set to anything)
rng = np.random.default_rng(0)
x = rng.normal(size=(64, 156)).astype(np.float32)
xw = np.delete(x, list(range(116, 125)), axis=1)
a_t = seq4.pol(out).predict(x, deterministic=True)[0]
a_w = W.predict(xw, deterministic=True)[0]
print('saved', out, '| max |a_turn - a_walker| on random inputs:', float(np.abs(a_t - a_w).max()))
