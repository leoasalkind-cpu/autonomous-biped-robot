#!/usr/bin/env python3
"""MAC ONLY (12-18): zip the V126 Pi package -> ~/Desktop/BlueBot_V126_friction_20261218/ (zip + .sha256 + COMMANDS_V126.md).
Nothing is sent to the Pi.
= speedsters/v124_20261217/pi_v124/build_package_v124.py, except:
  * walkers = every exported walker in pi_v126/pi/artifacts/walkers (V125 finals, the V125 pick, V126 friction walkers);
  * the Pi code (ppo_run_v124.py, bluebot_deploy/family_ref.py, bluebot_deploy/speed_gov.py) is the V124 package's, byte for byte
    (from speedsters/v124_20261217/pi_v124/pi); install_v126.sh installs it only if it is not on the Pi yet, and refuses if a different
    version is there.
    build_package_v126.py"""
import hashlib
import os
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PI124 = HERE.parent.parent / 'v124_20261217' / 'pi_v124' / 'pi'
ROOT = 'bluebot_v126_friction_20261218'
WALK = sorted(p.name for p in (HERE / 'pi' / 'artifacts' / 'walkers').iterdir() if (p / 'run_family.json').exists())
FILES = {'install_v126.sh': HERE / 'install_v126.sh',
         'files/ppo_run_v124.py': PI124 / 'ppo_run_v124.py',
         'files/bluebot_deploy/family_ref.py': PI124 / 'bluebot_deploy' / 'family_ref.py',
         'files/bluebot_deploy/speed_gov.py': PI124 / 'bluebot_deploy' / 'speed_gov.py'}
for W in WALK:
    for f in sorted((HERE / 'pi' / 'artifacts' / 'walkers' / W).iterdir()):
        FILES[f'files/artifacts/walkers/{W}/{f.name}'] = f
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()   # noqa: E731
walkers_txt = ' '.join(WALK) + '\n'
sums = ''.join(f'{sha(p)}  {k}\n' for k, p in FILES.items() if k != 'install_v126.sh')
sums += f"{hashlib.sha256(walkers_txt.encode()).hexdigest()}  WALKERS\n"
D = Path(os.environ.get('V126_PKG_DIR', str(Path.home() / 'Desktop' / 'BlueBot_V126_friction_20261218')))   # env: test builds elsewhere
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
if (HERE / 'package' / 'COMMANDS_V126.md').exists():
    shutil.copy2(HERE / 'package' / 'COMMANDS_V126.md', D / 'COMMANDS_V126.md')
print(z, sha(z))
print('walkers:', WALK)
