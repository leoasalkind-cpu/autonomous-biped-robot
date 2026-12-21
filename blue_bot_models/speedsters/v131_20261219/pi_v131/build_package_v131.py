#!/usr/bin/env python3
"""MAC ONLY (12-20 05:20): zip the V131 Pi package -> ~/Desktop/BlueBot_V131_rug_20261220/ (zip + .sha256 + COMMANDS_V131.md).
= ../../v130_20261219/pi_v130/build_package_v130.py with V131 names (walkers = every exported walker in pi_v131/pi/artifacts/walkers;
the parent v130_b_20000k is in the V130 package). V127 docstring:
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
ROOT = 'bluebot_v131_rug_20261220'
WALK = sorted(p.name for p in (HERE / 'pi' / 'artifacts' / 'walkers').iterdir() if (p / 'run_family.json').exists())
FILES = {'install_v131.sh': HERE / 'install_v131.sh',
         'files/ppo_run_v124.py': PI124 / 'ppo_run_v124.py',
         'files/bluebot_deploy/family_ref.py': PI124 / 'bluebot_deploy' / 'family_ref.py',
         'files/bluebot_deploy/speed_gov.py': PI124 / 'bluebot_deploy' / 'speed_gov.py'}
for W in WALK:
    for f in sorted((HERE / 'pi' / 'artifacts' / 'walkers' / W).iterdir()):
        FILES[f'files/artifacts/walkers/{W}/{f.name}'] = f
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()   # noqa: E731
walkers_txt = ' '.join(WALK) + '\n'
sums = ''.join(f'{sha(p)}  {k}\n' for k, p in FILES.items() if k != 'install_v131.sh')
sums += f"{hashlib.sha256(walkers_txt.encode()).hexdigest()}  WALKERS\n"
D = Path(os.environ.get('V131_PKG_DIR', str(Path.home() / 'Desktop' / 'BlueBot_V131_rug_20261220')))   # env: test builds elsewhere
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
if (HERE / 'package' / 'COMMANDS_V131.md').exists():
    shutil.copy2(HERE / 'package' / 'COMMANDS_V131.md', D / 'COMMANDS_V131.md')
print(z, sha(z))
print('walkers:', WALK)
