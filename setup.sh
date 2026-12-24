#!/usr/bin/env bash
set -e

# Run from the repository's main folder.
# PyTorch should already be installed in the GPU environment.
python -m pip install -r requirments.txt

echo "Dependencies installed. Training has not started."