#!/usr/bin/env python3
"""V65 final-pick bundles (SIMULATION + EXPORT ONLY; nothing is sent to the Pi): a candidate from the final shared-seed comparison
(results/final/<cand>__<profile>.json) exported at that profile when its cycle bundle uses another profile (e.g. a 36 s-trained network
that scored best at 30 s). V60.2 walk + the candidate turn network + the deployed V17 stop, 0.025 m/s; the registry entry carries the
final-comparison numbers (40 sequences per test, same seeds for every candidate). Existing bundle folders are never overwritten.
    final_bundle_v65.py NAME CAND PROFILE [--cycle K]       then: prep_v65.py --sheet-only"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prep_v65 as P  # noqa: E402

if __name__ == '__main__':
    a = sys.argv[1:]
    name, cand, prof = a[0], a[1], a[2]
    k = int(a[a.index('--cycle') + 1]) if '--cycle' in a else 0
    d = json.loads((HERE / 'results' / 'final' / f'{cand}__{prof}.json').read_text())
    z, S = str((HERE / d['zip']).resolve()), d['summary']
    reg = P.load_reg()
    assert name not in reg, f'{name} is registered; choose a new name'
    vf = P.EXP / 'walk_v13' / 'physical' / 'work' / f'{name}.verify.json'
    desc = (f'V65 final pick: turn network {cand} ({Path(z).parent.parent.name}/{Path(z).stem}) at {prof} (best profile in the final '
            f'shared-seed comparison); V60.2 walk; V17 stop; {prof} profile, 0.025 m/s')
    if (HERE / 'pi_install' / name).exists():          # exported earlier, registry write failed: register from the exporter's verify file
        ver = json.loads(vf.read_text())
        out = {'bundle_sha256': ver['bundle_sha256'], 'parity': max(ver['open_loop_max_action_diff'].values())}
    else:
      r = subprocess.run([P.PY, str(HERE / 'bundle_v65.py'), name, P.V60_2, z, prof, '0.025', desc], cwd=str(HERE), capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
      if r.returncode != 0:
          print(f'{name}: export FAILED\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}')
          sys.exit(1)
      out = json.loads(r.stdout[r.stdout.rindex('{\n'):])
    sim = {te: P.sim_of({'x': S}, 'x', te) for te in ('L', 'R', 'FULL')}
    sim['source'] = f'final shared-seed comparison results/final/{cand}__{prof}.json (40 sequences per test: rug 24 / parquet 8 / fric8 8)'
    reg[name] = {'track': 'J', 'cycle': k, 'profile': prof, 'v_turn': 0.025, 'walker': 'V60.2',
                 'what': f'final pick: turn network {cand} re-exported at {prof} (its best profile in the final comparison); V60.2 walk, V17 stop',
                 'turn': f'{Path(z).parent.parent.name}/{Path(z).stem}', 'stop': 'V17 S_hybrid_res 3500k', 'checkpoint': str(Path(z).relative_to(P.EXP.parent)),
                 'ckpt_sha256': P.sha(z), 'sim': sim, 'bundle_sha256': out['bundle_sha256'], 'parity': out['parity']}
    P.REG.write_text(json.dumps(reg, indent=1, default=float) + '\n')
    print(json.dumps({'name': name, 'bundle_sha256': out['bundle_sha256'], 'parity': out['parity'],
                      'sim': {te: sim[te].get('rug') for te in ('L', 'R', 'FULL')}}, indent=1))
