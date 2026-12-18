#!/usr/bin/env bash
# Daily automated NBA simulation & post-game calibration runner.
# Usage:
#   ./scripts/daily_runner.sh pregame   # Run before daily NBA tipoffs (records predictions + dashboard)
#   ./scripts/daily_runner.sh postgame  # Run after games finish (fetches actuals + calibrates model)
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"

MODE="${1:-pregame}"
STAMP="$(date -u '+%Y-%m-%d_%H%M%SZ')"
LOG_FILE="${LOG_DIR}/${MODE}_${STAMP}.log"

cd "${PROJECT_DIR}"
if [[ "${MODE}" == "pregame" ]]; then
    echo "[${STAMP}] Starting daily NBA pre-game simulation & recording..." | tee -a "${LOG_FILE}"
    python3 -m nba_sim.cli pregame --sims 300 --force 2>&1 | tee -a "${LOG_FILE}"
elif [[ "${MODE}" == "postgame" ]]; then
    echo "[${STAMP}] Starting daily NBA post-game evaluation & calibration..." | tee -a "${LOG_FILE}"
    python3 -m nba_sim.cli postgame 2>&1 | tee -a "${LOG_FILE}"
    python3 -m nba_sim.cli status 2>&1 | tee -a "${LOG_FILE}"
else
    echo "Unknown mode: ${MODE}. Use 'pregame' or 'postgame'." >&2
    exit 1
fi
