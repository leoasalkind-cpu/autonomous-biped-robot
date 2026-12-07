#!/usr/bin/env python3
"""Rebuild the V11 Pi inputs tarball from this bundle (deterministic: identical bytes on any machine) and check it offline.

    .venv/bin/python tools/make_pi_inputs.py            # -> pi/BlueBot_V11_Pi_inputs_<stamp>.tar.gz, sha256 checked against models.json,
                                                         #    then extracted into a clean temporary folder and pi_check/verify_on_pi.py run there

Layout (same as the V10 / V11 Pi inputs): v11/ package, config11.json, runs/config_used.json, runs/<tag>/{config_used,parent}.json,
runs/<tag>/<branch>/checkpoints/checkpoint_<N>k{.zip,_vecnormalize.pkl,_config.json} (V11 walkers), runs/v9_B/... and runs/v10_B/... (the
two parent controls, already deployed on the Pi under v9_b_6500k / v10_b_6000k), pi_check/<walker>/ (NumPy actors + SB3 test vectors),
pi_check/verify_on_pi.py, pi_check/MANIFEST.json. Nothing here talks to the robot.
"""
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MTIME = 1796169600          # fixed member time (2026-12-02 00:00 UTC) so the archive bytes do not depend on when it was built


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def members(root):
    man = json.loads((root / 'models.json').read_text())
    pim = json.loads((root / 'pi' / 'walkers.json').read_text())
    v11 = root / 'experiments' / 'walk_v11'
    files = {}
    for p in sorted((v11 / 'v11').glob('*.py')):
        files[f'v11/{p.name}'] = p.read_bytes()
    files['config11.json'] = (v11 / 'config11.json').read_bytes()
    runs = pim['runs']
    files['runs/config_used.json'] = (v11 / 'runs' / runs[0] / 'config_used.json').read_bytes()
    for r in runs:
        for f in ('config_used.json', 'parent.json'):
            files[f'runs/{r}/{f}'] = (v11 / 'runs' / r / f).read_bytes()
    for w, x in pim['walkers'].items():
        stem = x['source_run'][:-4]
        rel = re.split(r'experiments/walk_v\d+/', stem, maxsplit=1)[1]
        for suf in ('.zip', '_vecnormalize.pkl', '_config.json'):
            files[rel + suf] = (root / (stem + suf)).read_bytes()
        pc = root / 'pi' / 'pi_check'
        for n in ('base_norm.npz', 'base_actor.npz', 'startup_actor.npz'):
            files[f'pi_check/{w}/{n}'] = (pc / '_shared' / n).read_bytes()
        for n in ('controller.json', 'residual_actor.npz', 'test_vectors.npz'):
            files[f'pi_check/{w}/{n}'] = (pc / w / n).read_bytes()
    files['pi_check/verify_on_pi.py'] = (root / 'pi' / 'pi_check' / 'verify_on_pi.py').read_bytes()
    mf = {'built': pim['built'], 'runs': runs, 'walkers': pim['walkers'], 'files_sha256': {k: sha_b(v) for k, v in sorted(files.items())}}
    files['pi_check/MANIFEST.json'] = (json.dumps(mf, indent=1) + '\n').encode()
    return man, pim, files


def build(root, check_dir=None, verify=True):
    root = Path(root)
    man, pim, files = members(root)
    dirs = sorted({str(Path(k).parents[i]) for k in files for i in range(len(Path(k).parents) - 1)})
    buf = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=buf, mtime=0, compresslevel=6) as gz:
        with tarfile.open(fileobj=gz, mode='w', format=tarfile.GNU_FORMAT) as tf:
            for d in dirs:
                ti = tarfile.TarInfo(d)
                ti.type, ti.mode, ti.mtime = tarfile.DIRTYPE, 0o755, MTIME
                tf.addfile(ti)
            for k in sorted(files):
                ti = tarfile.TarInfo(k)
                ti.size, ti.mode, ti.mtime = len(files[k]), 0o755 if k.endswith('verify_on_pi.py') else 0o644, MTIME
                tf.addfile(ti, io.BytesIO(files[k]))
    out = root / 'pi' / f"BlueBot_V11_Pi_inputs_{pim['built']}.tar.gz"
    out.write_bytes(buf.getvalue())
    info = {'n_files': len(files), 'sha256': sha_b(buf.getvalue())}
    if verify:
        d = Path(check_dir) if check_dir else Path(tempfile.mkdtemp(prefix='v11_pi_check_'))
        d.mkdir(parents=True, exist_ok=True)
        if any(d.iterdir()):
            raise SystemExit(f'{d} is not empty')
        with tarfile.open(out) as tf:
            tf.extractall(d, filter='data')
        r = subprocess.run([sys.executable, '-I', str(d / 'pi_check' / 'verify_on_pi.py')], capture_output=True, text=True)
        info['verify'] = {'exit': r.returncode, 'output': r.stdout.strip().splitlines()}
    return out, info


def main():
    man = json.loads((ROOT / 'models.json').read_text())
    out, info = build(ROOT)
    exp = man.get('pi_inputs', {}).get('sha256')
    ok_sha = info['sha256'] == exp
    print(f"{out.relative_to(ROOT)}: {out.stat().st_size / 1e6:.1f} MB, {info['n_files']} files, sha256 {info['sha256']}")
    print(f"[{'PASS' if ok_sha else 'FAIL'}] sha256 equals the Mac mini build ({exp})")
    print('\n'.join('    ' + x for x in info['verify']['output']))
    print(f"[{'PASS' if info['verify']['exit'] == 0 else 'FAIL'}] offline Pi check (extracted into a clean folder)")
    sys.exit(0 if ok_sha and info['verify']['exit'] == 0 else 1)


if __name__ == '__main__':
    main()
