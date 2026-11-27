
set -eu
ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"
RESULTS="$ROOT/results"
mkdir -p "$RESULTS"
STAMP="$(date +%Y%m%d-%H%M%S)"
export BASE_URL="${BASE_URL:-http://localhost:8080}"
VUS="${VUS:-3}"
DURATION="${DURATION:-30s}"
k6 run --summary-export "$RESULTS/smoke-$STAMP.json" \
  -e "VUS=$VUS" \
  -e "DURATION=$DURATION" \
  "$(dirname "$0")/scenarios/smoke.js"
