#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="models/smpl"

if [ -d "$MODEL_DIR" ] && [ "$(ls -A "$MODEL_DIR" 2>/dev/null)" ]; then
  echo "✅ SMPL model files found in $MODEL_DIR"
  exit 0
fi

cat <<'EOF'
⚠️  SMPL model files not found.

To use SMPL for higher-quality meshes:
 1. Register and download model files from: https://smpl.is.tue.mpg.de/
 2. Place the following files into the project directory:
    models/smpl/SMPL_NEUTRAL.pkl
    models/smpl/SMPL_MALE.pkl
    models/smpl/SMPL_FEMALE.pkl

The project will fall back to a simplified body model if SMPL files are absent.
EOF

exit 1
