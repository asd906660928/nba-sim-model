"""DST-aware US/Eastern dynamic scheduling planner for 30-min GitHub Actions cron (P0 #6)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from .models import ScheduledGame

ET_TZ = ZoneInfo("America/New_York")


def _parse_iso_utc(ts: str) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def decide_actions(
    now_utc: datetime,
    prev_date: str,
    prev_games: List[ScheduledGame],
    prev_calibrated: bool,
    today_date: str,
    today_games: List[ScheduledGame],
    main_pregame_done: bool,
    last_refreshed_utc: Dict[str, str],
    refresh_window_min: int = 100,
    refresh_cooldown_min: int = 35,
) -> Dict[str, Any]:
    """Decide strictly what actions should execute right now given DST-aware US/Eastern time & tipoffs.

    Rules (P0 #6):
      - postgame: previous ET day has games, ALL are completed, and not yet calibrated.
      - main_pregame: ET time >= 09:30, today has scheduled games, and main pregame not yet run.
      - refresh_game_ids: STATUS_SCHEDULED games with 0 < minutes_to_tipoff <= 100
        and (never refreshed or >= 35 min since last refresh).
    """
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    now_utc = now_utc.astimezone(timezone.utc)
    now_et = now_utc.astimezone(ET_TZ)
    et_hhmm = now_et.hour * 60 + now_et.minute

    # 1. Post-game calibration check (all yesterday games final + not yet calibrated)
    prev_all_final = bool(prev_games) and all(
        g.status in ("STATUS_FINAL", "STATUS_POSTPONED", "STATUS_CANCELED") for g in prev_games
    )
    prev_has_final = any(g.status == "STATUS_FINAL" for g in prev_games)
    do_postgame = bool(prev_all_final and prev_has_final and not prev_calibrated)

    # 2. Primary pre-game slate run (>= 09:30 ET after official referee release)
    has_scheduled = any(g.status == "STATUS_SCHEDULED" for g in today_games)
    do_main_pregame = bool(et_hhmm >= (9 * 60 + 30) and has_scheduled and not main_pregame_done)

    # 3. Per-game late injury/lineup/odds refresh (<= 100 min before tipoff, 35 min cooldown)
    refresh_ids: List[str] = []
    if not do_main_pregame:
        for g in today_games:
            if g.status != "STATUS_SCHEDULED":
                continue
            tip_dt = _parse_iso_utc(g.tipoff_utc)
            if tip_dt is None:
                continue
            mins_to_tip = (tip_dt - now_utc).total_seconds() / 60.0
            if not (0.0 < mins_to_tip <= refresh_window_min):
                continue
            last_ts = _parse_iso_utc(last_refreshed_utc.get(g.game_id, ""))
            if last_ts is None:
                refresh_ids.append(g.game_id)
            else:
                mins_since = (now_utc - last_ts).total_seconds() / 60.0
                if mins_since >= refresh_cooldown_min:
                    refresh_ids.append(g.game_id)

    has_work = bool(do_postgame or do_main_pregame or refresh_ids)
    return {
        "now_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "now_et": now_et.strftime("%Y-%m-%d %H:%M %Z"),
        "prev_date": prev_date,
        "today_date": today_date,
        "do_postgame": do_postgame,
        "do_main_pregame": do_main_pregame,
        "refresh_game_ids": refresh_ids,
        "has_work": has_work,
    }
