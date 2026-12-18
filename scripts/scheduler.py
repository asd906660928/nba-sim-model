#!/usr/bin/env python3
"""Pure-Python daily scheduler for NBA pre-game simulation & post-game calibration loop.

Runs:
  - 17:30 US/Eastern (22:30 UTC): Pre-game simulation & prediction recording (`cli pregame`)
  - 09:30 US/Eastern (14:30 UTC): Post-game actuals sync & model calibration (`cli postgame`)
"""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _run(cmd: list[str]) -> None:
    print(f"[{datetime.now(timezone.utc).isoformat()}] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(PROJECT_DIR), check=False)


def main() -> None:
    last_pregame_date = ""
    last_postgame_date = ""
    print("NBA Daily Scheduler started (Pre-game 17:30 ET | Post-game 09:30 ET).", flush=True)
    while True:
        now_et = datetime.now(timezone(timedelta(hours=-5)))
        today = now_et.strftime("%Y-%m-%d")
        hhmm = (now_et.hour, now_et.minute)

        if hhmm >= (9, 30) and hhmm < (10, 0) and last_postgame_date != today:
            last_postgame_date = today
            _run([sys.executable, "-m", "nba_sim.cli", "postgame"])

        if hhmm >= (17, 30) and hhmm < (18, 0) and last_pregame_date != today:
            last_pregame_date = today
            _run([sys.executable, "-m", "nba_sim.cli", "pregame", "--sims", "300", "--force"])

        time.sleep(60)


if __name__ == "__main__":
    main()
