#!/usr/bin/env bash
# Installs system crontab entries for automated daily NBA pre-game simulation & post-game calibration.
# Schedule (in US Eastern / America/New_York or UTC equivalent):
#   - 22:30 UTC (17:30 ET / 14:30 PT): Pre-game simulation & prediction recording before NBA evening tipoffs
#   - 14:30 UTC (09:30 ET / 06:30 PT): Post-game actual results sync, evaluation & model calibration iteration
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNNER="${PROJECT_DIR}/scripts/daily_runner.sh"
chmod +x "${RUNNER}"

CRON_PRE="30 22 * * * ${RUNNER} pregame # nba_sim_pregame"
CRON_POST="30 14 * * * ${RUNNER} postgame # nba_sim_postgame"

EXISTING="$(crontab -l 2>/dev/null || true)"
FILTERED="$(echo "${EXISTING}" | grep -v 'nba_sim_pregame' | grep -v 'nba_sim_postgame' || true)"

{
    [[ -n "${FILTERED}" ]] && echo "${FILTERED}"
    echo "${CRON_PRE}"
    echo "${CRON_POST}"
} | crontab -

echo "Installed daily NBA simulation & calibration cron jobs:"
crontab -l | grep 'nba_sim_'
