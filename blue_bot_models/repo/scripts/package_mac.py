#!/usr/bin/env python3
"""Build the portable Mac training package blue_bot_rl_mac.zip from this project.

    python scripts/package_mac.py --out ../blue_bot_rl_mac.zip
Includes sources, models (training MJCF, source MJCF, verified calibration, build info), configuration,
requirements, launcher and docs, plus the Pi validation/smoke reports. Excludes .venv, runs/ (checkpoints)
and caches. Writes MANIFEST.sha256 inside the package. Reads only; never modifies the project's models.
"""
import argparse
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = 'blue_bot_rl_mac'
FILES = ['README_MAC.md', 'README_CONTINUE.md', 'README_20M.md', 'README.md', 'NOTICE', 'LICENSE-juan-Apache-2.0.txt', 'requirements-mac.txt',
         'requirements.txt', 'requirements-lock.txt', 'run_mac.sh', '.gitignore',
         'models/blue_bot_rl.xml', 'models/blue_bot_mujoco_calibration_model_verified.json',
         'models/source/blue_bot_juan_physical_limits.xml', 'models/build_info.json']
DIRS = ['blue_bot_rl', 'scripts']
REPORTS = {'results/validation_report.json': 'results/pi_validation_report.json',
           'results/smoke_report.json': 'results/pi_smoke_report.json'}


UPDATE_FILES = ['README_20M.md', 'README_CONTINUE.md', 'README_MAC.md', 'run_mac.sh']


def build_update(out):
    """Code-only overlay for an existing unpacked package: unzip over it; never contains runs/ or models/."""
    files = UPDATE_FILES + [str(p.relative_to(ROOT)) for d in DIRS for p in sorted((ROOT / d).glob('*.py'))]
    lines = []
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(ROOT / f, str(Path(NAME) / f))
            lines.append(f'{hashlib.sha256((ROOT / f).read_bytes()).hexdigest()}  {f}')
        z.writestr(str(Path(NAME) / 'UPDATE_MANIFEST.sha256'), '\n'.join(lines) + '\n')
    print(f'wrote {out} ({out.stat().st_size / 1024:.0f} KiB, {len(files) + 1} files, code only)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT.parent / f'{NAME}.zip')
    ap.add_argument('--update', action='store_true', help='build the code-only update overlay instead')
    a = ap.parse_args()
    if a.update:
        build_update(a.out)
        return
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / NAME
        for f in FILES:
            (stage / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / f, stage / f)
        for d in DIRS:
            shutil.copytree(ROOT / d, stage / d, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for src, dst in REPORTS.items():
            if (ROOT / src).exists():
                (stage / dst).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / src, stage / dst)
        (stage / 'runs').mkdir()
        files = sorted(p for p in stage.rglob('*') if p.is_file())
        manifest = ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(stage)}\n' for p in files)
        (stage / 'MANIFEST.sha256').write_text(manifest)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        if a.out.exists():
            a.out.unlink()
        with zipfile.ZipFile(a.out, 'w', zipfile.ZIP_DEFLATED) as z:
            for p in sorted(stage.rglob('*')):
                arc = Path(NAME) / p.relative_to(stage)
                if p.is_dir():
                    z.writestr(str(arc) + '/', '')
                else:
                    z.write(p, arc)
    print(f'wrote {a.out} ({a.out.stat().st_size / 1024:.0f} KiB, {len(files) + 1} files)')


if __name__ == '__main__':
    main()
