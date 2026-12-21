#!/usr/bin/env python3
"""Build the Columbia 2026-12-09 Pi test package (MAC ONLY; nothing is sent anywhere).

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/columbia_20261209/build_package.py

Writes experiments/columbia_20261209/bluebot_columbia_20261209/ and bluebot_columbia_20261209.tar.gz (+ .sha256):
  walkers/<preset>/           the exported Pi bundles, byte copies of pi_controller_ism330/artifacts/walkers/<preset>/ (Pi layout)
  MANIFEST.json               per preset: walking-policy hash (npz + source checkpoint zip + normaliser) vs session/bundle hash (the launcher's
                              bundle_sha256, what the floor gate checks); parent; status; training and evaluation masses
  SHA256SUMS                  every file in the package (sha256sum -c / shasum -a 256 -c)
  pi_launcher_expected_sha256.txt   the launcher files these bundles were verified with on the Mac (install_on_pi.sh compares, never changes)
  reference_launcher_mac_mirror/    read-only copies of those files (NOT installed; for offline comparison only)
  verification/               Mac evidence: export verify records, deployed-vs-sim parity, fake-walker logs
  install_on_pi.sh, verify_on_pi.sh, README_COLUMBIA.md, OVERVIEW.md
Refuses to overwrite an existing package folder or archive.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
PI = PKG / 'experiments' / 'walk_v13' / 'physical' / 'pi_controller_ism330'
WALKERS = PI / 'artifacts' / 'walkers'
WORK = PKG / 'experiments' / 'walk_v13' / 'physical' / 'work'
NAME = 'bluebot_columbia_20261209'
OUT = HERE / NAME
SCR = Path(sys.argv[1]) if len(sys.argv) > 1 else None          # scratch folder with the Mac fake-walker logs

PRESETS = json.loads((HERE / 'presets.json').read_text())
LAUNCHER_FILES = ['ppo_suspended_test.py', 'bluebot_command.py', 'floor_limits.json', 'hardware_config.json', 'recovery_limits.json'] + \
    sorted(str(p.relative_to(PI)) for p in (PI / 'bluebot_deploy').glob('*.py'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if OUT.exists() or (HERE / f'{NAME}.tar.gz').exists():
        raise SystemExit(f'{OUT} or its archive exists - not overwriting')
    sys.path.insert(0, str(PI))
    from bluebot_deploy.stop import load_actor
    OUT.mkdir()
    (OUT / 'walkers').mkdir()
    ver = OUT / 'verification'
    ver.mkdir()
    man = {'package': NAME, 'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'pi_folder': '~/bluebot_walk_v13_ism330',
           'install': 'adds walkers/<preset>/ to ~/bluebot_walk_v13_ism330/artifacts/walkers/ only; no launcher file, default walker, config or existing bundle changes',
           'hash_kinds': {'walking_policy_npz_sha256': 'sha256 of the walking network file alone (residual_actor.npz for V13 composites, '
                                                       'walk_residual_actor.npz for V19 sessions) = the part each child changes',
                          'source_zip_sha256 / source_vecnormalize_sha256': 'the selected SB3 checkpoint and its normaliser file on the Mac '
                                                                            '(norm_obs False: observation scaling is fixed inside the bundle)',
                          'bundle_sha256': "the launcher's own bundle hash (sha256 over the per-file sha256 of controller.json + every network / "
                                           'normalisation file), printed by the launcher and checked by the floor gate',
                          'SHA256SUMS': 'per-file hashes of everything in this package'},
           'presets': {}}
    for name, P in PRESETS.items():
        src = WALKERS / name
        shutil.copytree(src, OUT / 'walkers' / name)
        a = load_actor(OUT / 'walkers' / name)
        ctl = json.loads((src / 'controller.json').read_text())
        session = ctl.get('type') == 'v19_session'
        walk_npz = 'walk_residual_actor.npz' if session else 'residual_actor.npz'
        stem = PKG / P['source_stem']
        entry = {**P, 'bundle_type': ctl.get('type'), 'bundle_sha256': a.bundle_sha256,
                 'walking_policy_npz': walk_npz, 'walking_policy_npz_sha256': sha(src / walk_npz),
                 'source_zip_sha256': sha(str(stem) + '.zip'), 'source_vecnormalize_sha256': sha(str(stem) + '_vecnormalize.pkl'),
                 'files_sha256': {f.name: sha(f) for f in sorted(src.iterdir()) if f.is_file()}}
        par = WALKERS / P['parent_preset']
        entry['parent_bundle_sha256'] = load_actor(par).bundle_sha256
        entry['same_as_parent_files'] = sorted(f.name for f in src.iterdir() if f.suffix == '.npz' and (par / f.name).exists() and sha(f) == sha(par / f.name))
        entry['differs_from_parent_files'] = sorted(f.name for f in src.iterdir() if f.suffix == '.npz' and f.name != 'test_vectors.npz'
                                                    and f.name not in entry['same_as_parent_files'])
        man['presets'][name] = entry
        v = WORK / f'{name}.verify.json'
        if v.exists():
            shutil.copy2(v, ver / v.name)
        for pat in (f'session_vs_sim_{name}_*.json', 'composite_vs_sim_20261209_*.json'):
            for f in sorted((PI / 'tests').glob(pat)):
                if f.name.startswith('composite') and name not in f.read_text()[:4000]:
                    continue
                shutil.copy2(f, ver / f.name)
    if SCR:
        for f in sorted(SCR.glob('fake_*.log')) + sorted(SCR.glob('svs_*.log')) + sorted(SCR.glob('cvs_*.log')):
            shutil.copy2(f, ver / f.name)
    for f in sorted((PI / 'logs').glob('ppo_rehearsal_v1*_2026120909*.json')) + sorted((PI / 'logs').glob('ppo_rehearsal_v1*_2026120910*.json')):
        shutil.copy2(f, ver / ('mac_fake_' + f.name))
    for f in ('verification_mac.json',):
        if (HERE / f).exists():
            shutil.copy2(HERE / f, ver / f)
    ref = OUT / 'reference_launcher_mac_mirror'
    lines = []
    for f in LAUNCHER_FILES:
        (ref / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PI / f, ref / f)
        lines.append(f'{sha(PI / f)} {f}\n')
    (OUT / 'pi_launcher_expected_sha256.txt').write_text(''.join(lines))
    (ref / 'NOT_INSTALLED.txt').write_text('Read-only copies of the Mac mirror of ~/bluebot_walk_v13_ism330 that the bundles were verified with.\n'
                                           'install_on_pi.sh never copies these; they are here only to compare offline.\n')
    for f in ('install_on_pi.sh', 'verify_on_pi.sh', 'README_COLUMBIA.md', 'OVERVIEW.md'):
        shutil.copy2(HERE / f, OUT / f)
    (OUT / 'MANIFEST.json').write_text(json.dumps(man, indent=1) + '\n')
    files = sorted(p for p in OUT.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (OUT / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT)}\n' for p in files))
    arc = HERE / f'{NAME}.tar.gz'
    with tarfile.open(arc, 'w:gz') as t:
        t.add(OUT, arcname=NAME, filter=lambda ti: None if '__pycache__' in ti.name or ti.name.endswith('.pyc') else ti)
    (HERE / f'{NAME}.tar.gz.sha256').write_text(f'{sha(arc)}  {arc.name}\n')
    print(json.dumps({'folder': str(OUT), 'archive': str(arc), 'archive_sha256': sha(arc), 'files': len(files),
                      'presets': {k: {'bundle_sha256': v['bundle_sha256'], 'walking_policy_npz_sha256': v['walking_policy_npz_sha256']}
                                  for k, v in man['presets'].items()}}, indent=1))


if __name__ == '__main__':
    main()
