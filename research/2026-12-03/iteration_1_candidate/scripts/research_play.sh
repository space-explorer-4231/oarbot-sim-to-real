#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$project/scripts/run.sh" play --task Oarbot-Iteration1-Research-Eval-v0 "$@"
