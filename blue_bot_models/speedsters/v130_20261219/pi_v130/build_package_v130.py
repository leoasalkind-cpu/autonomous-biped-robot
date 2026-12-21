#!/usr/bin/env python3
"""MAC ONLY (12-19 21:50): zip the V130 Pi package -> ~/Desktop/BlueBot_V130_stable_20261219/ (zip + .sha256 + COMMANDS_V130.md).
= ../../v127_20261218/pi_v127/build_package_v127.py with V130 names. V127 docstring:
Nothing is sent to the Pi.
= speedsters/v125_20261217/pi_v126/build_package_v126.py (itself = V124's), except:
  * walkers = every exported walker in pi_v127/pi/artifacts/walkers (V127 recovery walkers only; the V126 parents are in the V126 package);
  * the Pi code (ppo_run_v124.py, bluebot_deploy/family_ref.py, bluebot_deploy/speed_gov.py) is the V124 package's, byte for byte
    (from speedsters/v124_20261217/pi_v124/pi); install_v127.sh installs it only if it is not on the Pi yet, and refuses if a different
    version is there.
    build_package_v127.py"""
import hashlib
import os
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PI124 = HERE.parent.parent / 'v124_20261217' / 'pi_v124' / 'pi'
ROOT = 'bluebot_v130_stable_20261219'
WALK = sorted(p.name for p in (HERE / 'pi' / 'artifacts' / 'walkers').iterdir() if (p / 'run_family.json').exists())
FILES = {'install_v130.sh': HERE / 'install_v130.sh',
         'files/ppo_run_v124.py': PI124 / 'ppo_run_v124.py',
         'files/bluebot_deploy/family_ref.py': PI124 / 'bluebot_deploy' / 'family_ref.py',
         'files/bluebot_deploy/speed_gov.py': PI124 / 'bluebot_deploy' / 'speed_gov.py'}
for W in WALK:
    for f in sorted((HERE / 'pi' / 'artifacts' / 'walkers' / W).iterdir()):
        FILES[f'files/artifacts/walkers/{W}/{f.name}'] = f
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()   # noqa: E731
walkers_txt = ' '.join(WALK) + '\n'
sums = ''.join(f'{sha(p)}  {k}\n' for k, p in FILES.items() if k != 'install_v130.sh')
sums += f"{hashlib.sha256(walkers_txt.encode()).hexdigest()}  WALKERS\n"
D = Path(os.environ.get('V130_PKG_DIR', str(Path.home() / 'Desktop' / 'BlueBot_V130_stable_20261219')))   # env: test builds elsewhere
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
if (HERE / 'package' / 'COMMANDS_V130.md').exists():
    shutil.copy2(HERE / 'package' / 'COMMANDS_V130.md', D / 'COMMANDS_V130.md')
print(z, sha(z))
print('walkers:', WALK)
