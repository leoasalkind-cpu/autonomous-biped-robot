#!/usr/bin/env python3
"""MAC ONLY: zip the V122 Pi package -> ~/Desktop/BlueBot_V122_floor_test_20261217/ (zip + .sha256). Nothing is sent to the Pi."""
import hashlib
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = 'v122_run_52000k'
ROOT = 'bluebot_v122_run_20261217_r2'   # r2: rebuilt on the Pi's own launcher (12-17 11:39)
FILES = {'install_v122.sh': HERE / 'install_v122.sh',
         'files/ppo_run_v122.py': HERE / 'pi' / 'ppo_run_v122.py',
         'files/bluebot_deploy/table_ref.py': HERE / 'pi' / 'bluebot_deploy' / 'table_ref.py'}
for f in sorted((HERE / 'pi' / 'artifacts' / 'walkers' / W).iterdir()):
    FILES[f'files/artifacts/walkers/{W}/{f.name}'] = f
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()   # noqa: E731
sums = ''.join(f'{sha(p)}  {k}\n' for k, p in FILES.items() if k != 'install_v122.sh')
D = Path.home() / 'Desktop' / 'BlueBot_V122_floor_test_20261217'
D.mkdir(parents=True, exist_ok=True)
z = D / f'{ROOT}.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
    for k, p in FILES.items():
        info = zipfile.ZipInfo(f'{ROOT}/{k}')
        info.external_attr = (0o755 if k.endswith('.sh') else 0o644) << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        f.writestr(info, Path(p).read_bytes())
    f.writestr(f'{ROOT}/SHA256SUMS', sums)
(D / f'{z.name}.sha256').write_text(f'{sha(z)}  {z.name}\n')
shutil.copy2(HERE / 'package' / 'COMMANDS_V122.md', D / 'COMMANDS_V122.md') if (HERE / 'package' / 'COMMANDS_V122.md').exists() else None
print(z, sha(z))
print(sums)
