#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$project/scripts/run.sh" train --task Oarbot-Iteration1-Research-v0 "$@"
