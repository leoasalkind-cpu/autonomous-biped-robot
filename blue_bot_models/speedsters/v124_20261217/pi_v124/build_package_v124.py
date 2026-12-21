#!/usr/bin/env python3
"""MAC ONLY: zip the V124 Pi package (every exported walker in pi/artifacts/walkers) -> ~/Desktop/BlueBot_V124_run_20261217/
(zip + .sha256 + COMMANDS_V124.md). Nothing is sent to the Pi.
    build_package_v124.py"""
import hashlib
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = 'bluebot_v124_run_20261217'
WALK = sorted(p.name for p in (HERE / 'pi' / 'artifacts' / 'walkers').iterdir() if (p / 'run_family.json').exists())
FILES = {'install_v124.sh': HERE / 'install_v124.sh',
         'files/ppo_run_v124.py': HERE / 'pi' / 'ppo_run_v124.py',
         'files/bluebot_deploy/family_ref.py': HERE / 'pi' / 'bluebot_deploy' / 'family_ref.py',
         'files/bluebot_deploy/speed_gov.py': HERE / 'pi' / 'bluebot_deploy' / 'speed_gov.py'}
for W in WALK:
    for f in sorted((HERE / 'pi' / 'artifacts' / 'walkers' / W).iterdir()):
        FILES[f'files/artifacts/walkers/{W}/{f.name}'] = f
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()   # noqa: E731
walkers_txt = ' '.join(WALK) + '\n'
sums = ''.join(f'{sha(p)}  {k}\n' for k, p in FILES.items() if k != 'install_v124.sh')
sums += f"{hashlib.sha256(walkers_txt.encode()).hexdigest()}  WALKERS\n"
D = Path.home() / 'Desktop' / 'BlueBot_V124_run_20261217'
D.mkdir(parents=True, exist_ok=True)
z = D / f'{ROOT}.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
    for k, p in FILES.items():
        info = zipfile.ZipInfo(f'{ROOT}/{k}')
        info.external_attr = (0o755 if k.endswith('.sh') else 0o644) << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        f.writestr(info, Path(p).read_bytes())
    f.writestr(f'{ROOT}/WALKERS', walkers_txt)
    f.writestr(f'{ROOT}/SHA256SUMS', sums)
(D / f'{z.name}.sha256').write_text(f'{sha(z)}  {z.name}\n')
if (HERE / 'package' / 'COMMANDS_V124.md').exists():
    shutil.copy2(HERE / 'package' / 'COMMANDS_V124.md', D / 'COMMANDS_V124.md')
print(z, sha(z))
print('walkers:', WALK)
