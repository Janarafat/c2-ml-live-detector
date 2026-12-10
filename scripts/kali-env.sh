#!/bin/bash
# Source from any terminal:  source scripts/kali-env.sh
# Sets project root and activates the Python venv.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT" || exit 1

if [[ ! -d .venv ]]; then
    echo "Creating venv..."
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
fi

# shellcheck disable=SC1091
source .venv/bin/activate

export PYTHONPATH="$PROJECT_ROOT"
echo "Project: $PROJECT_ROOT"
echo "Python:  $(which python)"
