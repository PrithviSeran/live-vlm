#!/usr/bin/env bash
# On the Mac: packs what the pod needs into one file. Leaves out the build folder, the Python environment, the vision
# weights fetched for Phase 1 (the pod downloads the whole model itself), the speech model's weights (the pod
# downloads those too) and the results of earlier runs, which stay on this Mac.
#
#     bash pod/pack.sh            # writes ../engine-for-pod.tgz, about 65 MB, most of it the made-up screens,
#                                 # and ../learn-for-pod.tar, the lessons for the training experiment
#     scp -P PORT ../engine-for-pod.tgz root@HOST:/workspace/      # PORT and HOST: the pod's "SSH over exposed TCP" line
set -euo pipefail
cd "$(dirname "$0")/.."
COPYFILE_DISABLE=1 tar --exclude=target --exclude=reference/.venv --exclude=assets/vision --exclude='assets/stt/*.safetensors' --exclude=assets/cases/pages --exclude=assets/tune --exclude=assets/changes --exclude=assets/sources --exclude=results --exclude=.DS_Store -czf ../engine-for-pod.tgz -C .. engine
# The lessons for the training experiment and the made-up pages it is tested on: pictures, packed apart and not
# squeezed again, and only needed for that. What the lessons were made from stays on this Mac.
COPYFILE_DISABLE=1 tar --exclude=sheet.png --exclude=.DS_Store -cf ../learn-for-pod.tar -C .. engine/assets/changes engine/assets/tune/unseen
ls -lh ../engine-for-pod.tgz ../learn-for-pod.tar
