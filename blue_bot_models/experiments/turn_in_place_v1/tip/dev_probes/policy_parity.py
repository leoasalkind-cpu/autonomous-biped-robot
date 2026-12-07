import sys, numpy as np; sys.path.insert(0,'/Users/leo/Downloads/BlueBot_models_20261123/experiments/turn_in_place_v1/tip')
import tip_train as TT, tip_policy as TP
import torch as th, tempfile
from pathlib import Path
if __name__ == '__main__':
    model, venv = TT.build(1)
    with th.no_grad():
        model.policy.action_net.weight.normal_(0, 0.3); model.policy.action_net.bias.normal_(0, 0.1)
    d = Path(tempfile.mkdtemp())
    model.save(str(d/'m.zip')); TP.export_sb3(str(d/'m.zip'), str(d/'m.actor.npz'))
    npol = TP.load_turn_policy(str(d/'m.actor.npz'))
    x = np.random.default_rng(1).normal(0,1,(16, TP.N_ACTOR+TT.N_PRIV)).astype(np.float32)
    with th.no_grad(): mt = model.policy.get_distribution(th.as_tensor(x)).distribution.mean.numpy()
    mn = np.array([npol.mean(xi[:TP.N_ACTOR].astype(float)) for xi in x])
    print('mean |torch|', np.abs(mt).mean(), 'max diff', np.abs(mt-mn).max())
    perm, sign, aperm, asign = TP.mirror_maps(npol.walker)
    xm = x.copy(); xm[:, :TP.N_ACTOR] = x[:, perm] * sign
    with th.no_grad(): mtm = model.policy.get_distribution(th.as_tensor(xm)).distribution.mean.numpy()
    print('torch mirror symmetry max diff', np.abs(mtm - mt[:, aperm] * asign).max())
    venv.close()
