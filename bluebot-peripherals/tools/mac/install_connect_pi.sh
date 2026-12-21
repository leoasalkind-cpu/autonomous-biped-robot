#!/bin/bash
# Install connect_pi on this Mac. Run by the one-line installer in AGENT.md, which copies this file, connect_pi and
# the Pi's ~/.config/bluebot/connect_pi.conf into a temporary folder over one SSH session.
#   - connect_pi          -> ~/.local/bin/connect_pi
#   - connect_pi.conf     -> ~/.local/share/bluebot/connect_pi.conf (the Pi's name, user, folder and public host key)
#   - ~/.local/bin on PATH -> the same marked line open_agent_ui's installer uses
# (~/.local/share, not ~/.config: on some Macs ~/.config is owned by root after an earlier sudo install.)
set -e
fail() { echo "connect_pi install FAILED: $*"; exit 1; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
[ -f "$here/connect_pi" ] && [ -f "$here/connect_pi.conf" ] || fail "connect_pi or connect_pi.conf missing in $here"
share=$HOME/.local/share/bluebot
mkdir -p "$HOME/.local/bin" || fail "cannot create ~/.local/bin (ls -ld ~/.local shows its owner)"
mkdir -p "$share" || fail "cannot create $share (ls -ld ~/.local ~/.local/share shows the owner)"
install -m 755 "$here/connect_pi" "$HOME/.local/bin/connect_pi" || fail "cannot write ~/.local/bin/connect_pi"
install -m 600 "$here/connect_pi.conf" "$share/connect_pi.conf" || fail "cannot write $share/connect_pi.conf"
echo "Installed ~/.local/bin/connect_pi and $share/connect_pi.conf"
case $(basename "${SHELL:-/bin/zsh}") in
  bash) rc=$HOME/.bash_profile ;;
  *)    rc=$HOME/.zshrc ;;
esac
if ! grep -q 'open_agent_ui: ~/.local/bin' "$rc" 2>/dev/null; then
  printf '\nexport PATH="$HOME/.local/bin:$PATH"   # open_agent_ui: ~/.local/bin on PATH\n' >>"$rc"
  echo "Added ~/.local/bin to PATH in $rc"
fi
echo
echo "Done. Type:  connect_pi"
