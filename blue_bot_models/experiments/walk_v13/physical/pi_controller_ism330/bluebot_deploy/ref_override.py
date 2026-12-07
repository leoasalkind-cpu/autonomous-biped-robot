"""Per-walker stepping-reference override (2026-12-05). NumPy-free, no hardware.

Operator approval 2026-12-05: the TRAINED 13 mm swing reference (reference_params.lift_m 0.013 instead of the shared 0.00857) may run on
hardware for the V18 L_ref13 walker ONLY. The override is scoped three ways:
  1. the bundle itself declares it (controller.json 'reference_override', part of the bundle hash);
  2. the walker name AND its exact bundle sha256 must be in APPROVED below (a re-exported or edited bundle no longer matches);
  3. only the keys in ALLOWED_KEYS, only the approved value, never above LIFT_MAX_M.
Every other walker, and the shared deploy_config.json, keep the shared reference (8.57 mm). The deploy_config of the walker must still
equal the shared one (the launcher's existing check runs BEFORE the override is applied). The effective value is returned for the log.
"""
import copy
import json
from pathlib import Path

ALLOWED_KEYS = ('lift_m',)
LIFT_MAX_M = 0.013
APPROVED = {
    # walker name: (bundle sha256 over controller.json + the four npz, approved values)
    'v18_lref13_1000k': ('8e926e29a0cad556fef8fe874cffd2682983789b38d685d4fad69f98a59c929d', {'lift_m': 0.013}),
}


class OverrideRefused(SystemExit):
    pass


def declared(walker_dir):
    p = Path(walker_dir) / 'controller.json'
    return json.loads(p.read_text()).get('reference_override') if p.exists() else None


def effective_config(walker, walker_dir, cfg, bundle_sha256):
    """-> (cfg to run with, record). Refuses (OverrideRefused) any override that is not exactly the approved one for this bundle."""
    shared_lift = float(cfg['reference_params']['lift_m'])
    ov = declared(walker_dir)
    if not ov:
        return cfg, {'override': None, 'effective_lift_m': shared_lift, 'shared_lift_m': shared_lift}
    bad = sorted(set(ov) - set(ALLOWED_KEYS))
    if bad:
        raise OverrideRefused(f'walker {walker}: reference override of {bad} refused (only {list(ALLOWED_KEYS)} may be overridden)')
    if walker not in APPROVED:
        raise OverrideRefused(f'walker {walker}: declares a reference override but is not an approved walker (refused)')
    sha, vals = APPROVED[walker]
    if bundle_sha256 != sha:
        raise OverrideRefused(f'walker {walker}: bundle {bundle_sha256[:12]} is not the approved bundle {sha[:12]} for the reference '
                              'override (refused)')
    for k, v in ov.items():
        if float(v) != float(vals.get(k, float('nan'))) or float(v) > LIFT_MAX_M or float(v) <= 0.0:
            raise OverrideRefused(f'walker {walker}: reference override {k}={v} differs from the approved {vals.get(k)} (max '
                                  f'{LIFT_MAX_M}) (refused)')
    out = copy.deepcopy(cfg)
    for k, v in ov.items():
        out['reference_params'][k] = float(v)
    return out, {'override': {k: float(v) for k, v in ov.items()}, 'effective_lift_m': float(out['reference_params']['lift_m']),
                 'shared_lift_m': shared_lift, 'approved_bundle_sha256': sha,
                 'approval': 'operator 2026-12-05: trained 13 mm swing reference on hardware for this walker only'}
