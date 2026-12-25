#!/bin/bash
# Installs Blender as a Python module (bpy, from PyPI) on a Linux machine without a graphics card.
set -u
cd "$(dirname "$0")/.." || exit 1
[ "$(uname -s)" = "Linux" ] || { echo "SETUP: only for Linux"; exit 1; }
V="${PROPS_VENV:-$HOME/.plain-props-venv}"; stamp="$V/.done"; want="$(cat setup/requirements.txt)"; t0=$(date +%s)
# a copy out of a cache has Blender but not the system libraries, so the import decides and not the stamp alone
have(){ [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$want" ] && "$V/bin/python" -c "import bpy" >/dev/null 2>&1; }
if have; then echo "SETUP: ready ($want)"; exit 0; fi
fail(){ echo "SETUP FAILED: $1"; exit 1; }
SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo"
LIBS="libx11-6 libxext6 libxrender1 libxfixes3 libxi6 libxkbcommon0 libsm6 libice6 libxt6t64 libgl1 libglx0 libopengl0 libegl1"
missing=""; for l in $LIBS; do dpkg -s "$l" >/dev/null 2>&1 || missing="$missing $l"; done
if [ -n "$missing" ]; then
  $SUDO apt-get update -qq >/dev/null 2>&1
  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends $missing >/tmp/apt.log 2>&1 || { tail -5 /tmp/apt.log; echo "SETUP: apt had trouble, going on; the import below decides"; }
fi
if have; then echo "SETUP: ready after the libraries, $(( $(date +%s) - t0 )) s"; exit 0; fi
# Python 3.13: bpy 5.2 exists for this version only
command -v uv >/dev/null 2>&1 || python3 -m pip install -q --user uv==0.14.0 || python3 -m pip install -q --user --break-system-packages uv==0.14.0 || fail "uv did not come"
export PATH="$HOME/.local/bin:$PATH"
[ -x "$V/bin/python" ] || uv venv -q --python 3.13 "$V" || fail "Python 3.13 did not come"
uv pip install -q --python "$V/bin/python" -r setup/requirements.txt || fail "bpy did not come"
"$V/bin/python" -c "import bpy; print('SETUP: Blender', bpy.app.version_string)" || fail "bpy is there but does not start: a system library is missing"
echo "$want" > "$stamp"; echo "SETUP: done in $(( $(date +%s) - t0 )) s"
