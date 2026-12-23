#!/usr/bin/env bash
# Open the editable Blender 4.5 powerline inspection scene in the Blender GUI.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BLENDER_BIN="${BLENDER_BIN:-blender}"
exec "$BLENDER_BIN" "$ROOT/sim_assets/powerline_scene.blend" "$@"
