#!/bin/bash
# Install open_agent_ui on this Mac. Run once per Mac with the one-line installer from AGENT.md, which copies this
# file, open_agent_ui and the Pi's ~/.config/bluebot/ssh_targets into a temporary folder over one SSH session.
#   - open_agent_ui        -> ~/.local/bin/open_agent_ui
#   - ssh_targets          -> ~/.config/bluebot/ssh_targets, or ~/.local/share/bluebot/ssh_targets if ~/.config is not
#                             writable (an existing, different file is kept as ssh_targets.bak)
#   - ~/.local/bin on PATH -> one marked line in ~/.zshrc (or ~/.bash_profile if your login shell is bash)
here=$(cd -- "$(dirname -- "$0")" && pwd)
[ -f "$here/open_agent_ui" ] && [ -f "$here/ssh_targets" ] || { echo "install.sh: open_agent_ui or ssh_targets missing in $here"; exit 1; }

fail() { echo "open_agent_ui install FAILED: $*"; exit 1; }
mkdir -p "$HOME/.local/bin" || fail "cannot create ~/.local/bin (ls -ld ~/.local shows its owner)"
install -m 755 "$here/open_agent_ui" "$HOME/.local/bin/open_agent_ui" || fail "cannot write ~/.local/bin/open_agent_ui"
echo "Installed ~/.local/bin/open_agent_ui"

# targets: ~/.config/bluebot, or ~/.local/share/bluebot where ~/.config is not writable (owned by root after an old sudo
# install); open_agent_ui reads the first that exists
dir=$HOME/.config/bluebot
if ! mkdir -p "$dir" 2>/dev/null || [ ! -w "$dir" ]; then
  dir=$HOME/.local/share/bluebot
  echo "~/.config is not writable on this Mac; keeping the SSH targets in ~/.local/share/bluebot instead"
  mkdir -p "$dir" || fail "cannot create $dir"
fi
t=$dir/ssh_targets
if [ -f "$t" ] && ! cmp -s "$t" "$here/ssh_targets"; then
  cp -p "$t" "$t.bak"; echo "Kept your previous targets as $t.bak"
fi
install -m 600 "$here/ssh_targets" "$t" || fail "cannot write $t"
echo "SSH targets (tried in this order, the last one that worked first):"
grep -v '^[[:space:]]*\(#\|$\)' "$t" | sed 's/^/  /'

case $(basename "${SHELL:-/bin/zsh}") in
  bash) rc=$HOME/.bash_profile ;;
  *)    rc=$HOME/.zshrc ;;
esac
if ! grep -q 'open_agent_ui: ~/.local/bin' "$rc" 2>/dev/null; then
  printf '\nexport PATH="$HOME/.local/bin:$PATH"   # open_agent_ui: ~/.local/bin on PATH\n' >>"$rc"
  echo "Added ~/.local/bin to PATH in $rc"
fi
echo
echo "Done. Open a new Terminal window, then type:  open_agent_ui"
