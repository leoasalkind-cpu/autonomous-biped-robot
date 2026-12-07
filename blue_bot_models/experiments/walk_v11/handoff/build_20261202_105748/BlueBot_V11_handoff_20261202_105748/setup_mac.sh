#!/bin/bash
# One-time setup on the MacBook (Apple Silicon, macOS 14+). Offline: uses the bundled Python 3.12 and wheels; no Homebrew, no internet.
#   cd <this folder> && ./setup_mac.sh
# Creates .runtime/python (standalone CPython 3.12) and .venv (exact package versions from the Mac mini). Rerunning is safe.
set -euo pipefail
cd "$(dirname "$0")"
if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "This offline setup is for Apple Silicon macOS. Otherwise install Python 3.12 and run:"
  echo "  python3.12 -m venv .venv && .venv/bin/pip install -r requirements-runner.txt"; exit 2
fi
MAJ=$(sw_vers -productVersion | cut -d. -f1)
if [ "$MAJ" -lt 14 ]; then echo "macOS $MAJ: the bundled torch 2.15.0 wheel needs macOS 14 or newer"; exit 2; fi
if [ ! -x .runtime/python/bin/python3.12 ]; then
  mkdir -p .runtime
  tar xzf runtime/cpython-3.12.*-aarch64-apple-darwin-install_only.tar.gz -C .runtime
  xattr -dr com.apple.quarantine .runtime 2>/dev/null || true
fi
if [ ! -x .venv/bin/python ]; then
  .runtime/python/bin/python3.12 -m venv .venv
fi
.venv/bin/python -m pip install --quiet --no-index --find-links wheels -r requirements-runner.txt
xattr -dr com.apple.quarantine .venv 2>/dev/null || true
.venv/bin/python -c "import mujoco, torch, stable_baselines3, gymnasium, numpy, PIL, imageio_ffmpeg; print('ready: python', __import__('sys').version.split()[0], '| mujoco', mujoco.__version__, '| torch', torch.__version__, '| sb3', stable_baselines3.__version__)"
