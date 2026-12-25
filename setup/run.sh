#!/bin/bash
# The Python that has Blender in it: bash setup/run.sh tools/family.py <family> <first seed> <count>
exec "${PROPS_VENV:-$HOME/.plain-props-venv}/bin/python" "$@"
