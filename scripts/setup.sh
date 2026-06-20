#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ ! -d vggt-omega ]]; then
  git clone https://github.com/facebookresearch/vggt-omega.git vggt-omega
fi

if [[ ! -d calvin ]]; then
  git clone --recurse-submodules https://github.com/mees/calvin.git calvin
fi

python -m pip install -e . --no-deps
python -m pip install -e ./vggt-omega --no-deps

echo "Setup complete in ${PROJECT_ROOT}"
