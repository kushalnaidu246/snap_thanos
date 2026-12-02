#!/bin/sh
# One-time setup: virtual environment, libraries, and the two MediaPipe models.
set -eu
cd "$(dirname "$0")"

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

mkdir -p models
base=https://storage.googleapis.com/mediapipe-models
fetch() {
  [ -f "models/$1" ] && return 0
  curl -fL --retry 3 -o "models/$1.part" "$2"
  mv "models/$1.part" "models/$1"
}
fetch hand_landmarker.task "$base/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
fetch pose_landmarker_full.task "$base/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"

echo "Setup complete. Start the app with: ./run.sh"
