"""BlueBot Walk V13.2 'strait improved' (SIMULATION ONLY, Mac): child of V13 CL_straight 4000k.
Priority 1: complete 15 s unassisted walks (no forward fall / tilt stop); priority 2: straighter path. Paths, parent, seeds, shaping."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
for p in (str(HERE), str(PKG / 'experiments' / 'walk_v22' / 'v22')):
    if p not in sys.path:
        sys.path.insert(0, p)
import common22 as C22  # noqa: E402  (adds walk_v21 / walk_v13 / stack paths)

RUNS = EXP / 'runs'
RESULTS = EXP / 'results'
PARENT = PKG / 'experiments/walk_v13/runs/v13_20261203/CL_straight/checkpoints/checkpoint_4000k'      # stem: .zip + _vecnormalize.pkl
PARENT_SHA256 = 'e5bf6d770b7505978b36c56533d5872923efe883871a948ff58bdc1e0406b3ed'                      # trial_list.csv / Pi walker v13_cl_str_4000k
PHYS_REF = EXP / 'physical_ref' / 'ppo_floor_v13_cl_str_4000k_20261208_195322.json'
SEEDS = {'DEV': 26100000, 'TRAIN': 26300000, 'FINAL': 26500000}   # fresh blocks (V22 23.x, V23 24.x)
CMD = 0.025
STRIDE_S = 0.5135092091068567                                        # V13 reference gait period (both feet)

# forward-pitch shaping (user decision 2026-12-08 20:40): estimated forward pitch = simulated Pi pitch (atan2(g_x, -g_z), + = nose down)
# + the measured standing offset (robot 2.7 deg vs sim -0.5 deg at rest; reproduces the 19:53 trace's 0.98 s above 13 deg as 0.88 s).
# Cost per tick = k * max(0, est - 13)^3: zero through 13 deg, 1/8 of the 14-deg cost at 13.5, 8x at 15. k chosen so 14 deg costs half of
# the maximum per-tick forward-progress reward (share 0.268). The training STOP stays the plain simulated 15 deg total tilt (shaping only).
PITCH = {'offset_deg': 3.2, 'free_deg': 13.0, 'k': 0.134, 'power': 3}
# per-stride straightness credit, paid at each gait-cycle wrap after 1 s: forward-progress gate x (net heading back toward the start
# heading, lateral offset from the start line); never paid without forward progress
STRIDE = {'w': 0.25, 'head_free_deg': 2.0, 'head_full_deg': 10.0, 'lat_free_m': 0.01, 'lat_full_m': 0.05, 'prog_frac': 0.5}
THRESH = (13.0, 14.0, 15.0)
DIST_AT_S = 10.0                                                     # selection: forward distance at 10 s
RECOVER = {'below_deg': 14.0, 'strides_after': 3}
# experimental forward-only 15.5 deg profile: NOT on the Pi yet (floor_limits.json max_tilt_deg 15.0 total tilt); evaluation added
# only when the Pi rule exists, with that exact rule
EXPERIMENTAL_155 = None


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dumps(o):
    return json.dumps(o, indent=1, default=float)
