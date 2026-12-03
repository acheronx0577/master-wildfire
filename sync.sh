#!/usr/bin/env bash
# Copy a new checkpoint from the MASTER working tree into this git repo.
# Never writes back to the source tree. Does not commit or push.
#
# Usage:
#   ./sync.sh [/path/to/master-fire]
#
# Then review, secret-scan, and (only with an explicit OK) commit + tag + push:
#   git status
#   git add -A
#   git commit -m "checkpoint-N: <short description>"
#   git tag cpN-<slug>
#   git push origin main --tags
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$DIR/sync.py" "${1:-/workspace/master-fire}" "$DIR"
