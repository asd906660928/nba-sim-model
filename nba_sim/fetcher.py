"""Live NBA data fetcher: ESPN JSON APIs + Official NBA Referee Assignments with disk caching."""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from bs4 import BeautifulSoup

from .config import (
    CACHE_DIR,
    CANONICAL_TEAMS,
    SEASON_END_YEAR,
    TEAM_COORDS,
    normalize_player_name,
    normalize_team,
)
from .models import ScheduledGame

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

ESPN_SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_WEB = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba"
ESPN_STANDINGS = f"https://site.api.espn.com/apis/v2/sports/basketball/nba/standings?season={SEASON_END_YEAR}"
NBA_REFEREES_URL = "https://official.nba.com/referee-assignments/"

GAMES_CACHE_DIR = CACHE_DIR / "games"
GAMES_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _http_get(url: str, timeout: int = 15, retries: int = 2) -> str:
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json, text/html, */*"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed GET {url}: {last_err}")


def _cached_json(cache_key: str, url: str, ttl_seconds: int = 1800, force: bool = False) -> Any:
    path = CACHE_DIR / f"{cache_key}.json"
    if not force and path.exists():
        age = time.time() - path.stat().st_mtime
        if age < ttl_seconds:
            return json.loads(path.read_text(encoding="utf-8"))
    raw = _http_get(url)
    data = json.loads(raw)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def _haversine_miles(c1: Tuple[float, float], c2: Tuple[float, float]) -> float:
    lat1, lon1 = math.radians(c1[0]), math.radians(c1[1])
    lat2, lon2 = math.radians(c2[0]), math.radians(c2[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 3958.8 * 2 * math.asin(min(1.0, math.sqrt(a)))


def _parse_made_att(val: str) -> Tuple[int, int]:
    if not val or "-" not in str(val):
        return 0, 0
    parts = str(val).split("-")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return 0, 0


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "" or val == "--":
            return default
        return float(str(val).replace("+", ""))
    except ValueError:
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or val == "" or val == "--":
            return default
        return int(float(str(val).replace("+", "")))
    except ValueError:
        return default


def parse_injury_availability(status: str, short_comment: str = "", long_comment: str = "") -> Tuple[float, float]:
    """Convert ESPN injury status + comment text into (play_probability, health_efficiency_factor)."""
    st = (status or "").strip().lower()
    text = f"{short_comment} {long_comment}".lower()

    if "out" in st or "suspended" in st or "ir" == st:
        return 0.0, 0.0
    if "doubtful" in st:
        return 0.12, 0.91
    if "probable" in st:
        return 0.88, 0.985
    if "questionable" in st or "day-to-day" in st or "gtd" in st:
        if any(k in text for k in ("will not play", "ruled out", "is out", "sidelined", "expected to miss", "weeks away", "surgery", "fracture", "re-evaluated")):
            return 0.05, 0.90
        if any(k in text for k in ("doubtful", "unlikely to play", "not expected to play")):
            return 0.18, 0.92
        if any(k in text for k in ("probable", "expected to play", "will play", "available", "cleared to play", "active")):
            return 0.85, 0.98
        return 0.50, 0.95
    return 1.0, 1.0


class NBADataFetcher:
    """Fetches and caches live 2026-27 NBA data across ESPN APIs and official.nba.com."""

    def __init__(self, max_workers: int = 16):
        self.max_workers = max_workers
        self._espn_team_ids: Dict[str, str] = {}

    def fetch_teams_metadata(self, force: bool = False) -> Dict[str, Dict[str, Any]]:
        """Fetch all 30 NBA teams' IDs, full names, rosters, coaches, depth charts, standings."""
        raw = _cached_json("espn_teams", f"{ESPN_SITE}/teams?limit=40", ttl_seconds=86400, force=force)
        teams_list = raw["sports"][0]["leagues"][0]["teams"]
        meta: Dict[str, Dict[str, Any]] = {}
        for item in teams_list:
            t = item["team"]
            code = normalize_team(t["abbreviation"])
            if code not in CANONICAL_TEAMS:
                continue
            self._espn_team_ids[code] = str(t["id"])
            meta[code] = {
                "team": code,
                "espn_id": str(t["id"]),
                "name": t["displayName"],
                "short_name": t.get("shortDisplayName", code),
                "color": t.get("color", "333333"),
                "wins": 0,
                "losses": 0,
                "coach": "Head Coach",
                "roster": [],
                "depth_chart": {},
                "schedule_events": [],
            }

        # Standings for W-L records
        try:
            st = _cached_json("espn_standings", ESPN_STANDINGS, ttl_seconds=3600, force=force)
            for conf in st.get("children", []):
                for entry in conf.get("standings", {}).get("entries", []):
                    code = normalize_team(entry["team"]["abbreviation"])
                    if code not in meta:
                        continue
                    smap = {s["name"]: s.get("value") for s in entry.get("stats", [])}
                    meta[code]["wins"] = int(smap.get("wins", 0) or 0)
                    meta[code]["losses"] = int(smap.get("losses", 0) or 0)
        except Exception:
            pass

        # Parallel fetch of roster (includes coach), depthchart, and season schedule per team
        def _fetch_team_bundle(code: str, espn_id: str) -> Tuple[str, Dict[str, Any]]:
            bundle: Dict[str, Any] = {}
            try:
                ros = _cached_json(
                    f"roster_{code}",
                    f"{ESPN_SITE}/teams/{espn_id}/roster",
                    ttl_seconds=3600,
                    force=force,
                )
                coaches = ros.get("coach", [])
                if coaches:
                    c0 = coaches[0]
                    bundle["coach"] = f"{c0.get('firstName', '')} {c0.get('lastName', '')}".strip()
                athletes = []
                for a in ros.get("athletes", []):
                    pos = (a.get("position") or {}).get("abbreviation", "SF")
                    if pos == "G":
                        pos = "SG"
                    elif pos == "F":
                        pos = "SF"
                    elif pos not in ("PG", "SG", "SF", "PF", "C"):
                        pos = "SF"
                    athletes.append(
                        {
                            "espn_id": str(a.get("id", "")),
                            "name": a.get("displayName", ""),
                            "norm_name": normalize_player_name(a.get("displayName", "")),
                            "position": pos,
                            "age": _safe_float(a.get("age"), 25.0),
                            "jersey": a.get("jersey", ""),
                            "status": (a.get("status") or {}).get("type", "active"),
                        }
                    )
                bundle["roster"] = athletes
            except Exception:
                bundle["roster"] = []

            try:
                dc = _cached_json(
                    f"depth_{code}",
                    f"{ESPN_SITE}/teams/{espn_id}/depthcharts",
                    ttl_seconds=3600,
                    force=force,
                )
                pos_ranks: Dict[str, int] = {}
                pos_map: Dict[str, List[str]] = {}
                for chart in dc.get("depthchart", []):
                    for pkey, pval in chart.get("positions", {}).items():
                        pos_up = pkey.upper()
                        names_at_pos = []
                        for idx, ath in enumerate(pval.get("athletes", []), start=1):
                            aid = str(ath.get("id", ""))
                            names_at_pos.append(aid)
                            if aid not in pos_ranks or idx < pos_ranks[aid]:
                                pos_ranks[aid] = idx
                        pos_map[pos_up] = names_at_pos
                bundle["depth_ranks"] = pos_ranks
                bundle["depth_chart"] = pos_map
                # Refine coarse G/F/C roster positions into exact PG/SG/SF/PF/C using official depth chart
                best_pos: Dict[str, Tuple[int, str]] = {}
                for pos_up, aid_list in pos_map.items():
                    if pos_up not in ("PG", "SG", "SF", "PF", "C"):
                        continue
                    for rank_idx, aid in enumerate(aid_list, start=1):
                        if aid not in best_pos or rank_idx < best_pos[aid][0]:
                            best_pos[aid] = (rank_idx, pos_up)
                for ath in bundle.get("roster", []):
                    if ath["espn_id"] in best_pos:
                        ath["position"] = best_pos[ath["espn_id"]][1]
            except Exception:
                bundle["depth_ranks"] = {}
                bundle["depth_chart"] = {}

            try:
                sch = _cached_json(
                    f"sched_{code}",
                    f"{ESPN_SITE}/teams/{espn_id}/schedule?season={SEASON_END_YEAR}&seasontype=2",
                    ttl_seconds=1800,
                    force=force,
                )
                bundle["schedule_events"] = sch.get("events", [])
            except Exception:
                bundle["schedule_events"] = []

            return code, bundle

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = [pool.submit(_fetch_team_bundle, c, m["espn_id"]) for c, m in meta.items()]
            for fut in as_completed(futs):
                code, bundle = fut.result()
                meta[code].update(bundle)

        return meta

    def fetch_injuries(self, force: bool = False) -> Dict[str, Dict[str, Any]]:
        """Fetch live ESPN NBA injury report keyed by ESPN athlete ID (and normalized name fallback)."""
        raw = _cached_json("espn_injuries", f"{ESPN_SITE}/injuries", ttl_seconds=600, force=force)
        by_id: Dict[str, Dict[str, Any]] = {}
        by_name: Dict[str, Dict[str, Any]] = {}
        for team_entry in raw.get("injuries", []):
            team_code = normalize_team(team_entry.get("displayName", ""))
            for inj in team_entry.get("injuries", []):
                ath = inj.get("athlete", {})
                aid = str(ath.get("id", ""))
                if not aid:
                    for lnk in ath.get("links", []):
                        m_id = re.search(r"/id/(\d+)", str(lnk.get("href", "")))
                        if m_id:
                            aid = m_id.group(1)
                            break
                name = ath.get("displayName", "")
                status = inj.get("status", "Questionable")
                short_c = inj.get("shortComment", "")
                long_c = inj.get("longComment", "")
                play_prob, health_factor = parse_injury_availability(status, short_c, long_c)
                rec = {
                    "espn_id": aid,
                    "name": name,
                    "team": team_code,
                    "status": status,
                    "short_comment": short_c,
                    "long_comment": long_c,
                    "play_prob": play_prob,
                    "health_factor": health_factor,
                }
                if aid:
                    by_id[aid] = rec
                if name:
                    by_name[normalize_player_name(name)] = rec
        return {"by_id": by_id, "by_name": by_name}

    def fetch_all_athlete_season_stats(self, force: bool = False) -> Dict[str, Dict[str, Any]]:
        """Fetch season stats for all ~500 active NBA players from ESPN byathlete API."""
        players_stats: Dict[str, Dict[str, Any]] = {}
        page = 1
        total_pages = 1
        while page <= total_pages and page <= 12:
            url = (
                f"{ESPN_WEB}/statistics/byathlete?region=us&lang=en&contentorigin=espn"
                f"&isqualified=false&page={page}&limit=100&season={SEASON_END_YEAR}&seasontype=2"
            )
            data = _cached_json(f"byathlete_p{page}", url, ttl_seconds=3600, force=force)
            pag = data.get("pagination", {})
            total_pages = int(pag.get("pages", 1))
            cat_names = {c["name"]: c["names"] for c in data.get("categories", [])}
            for entry in data.get("athletes", []):
                ath = entry.get("athlete", {})
                aid = str(ath.get("id", ""))
                if not aid:
                    continue
                stat_map: Dict[str, float] = {}
                for cat in entry.get("categories", []):
                    cname = cat.get("name", "")
                    names = cat_names.get(cname, [])
                    vals = cat.get("values", [])
                    for k, v in zip(names, vals):
                        stat_map[k] = _safe_float(v, 0.0)
                pos = (ath.get("position") or {}).get("abbreviation", "SF")
                team_code = ""
                if ath.get("teamShortName"):
                    team_code = normalize_team(ath["teamShortName"])
                elif ath.get("teams"):
                    team_code = normalize_team(ath["teams"][-1].get("abbreviation", ""))
                players_stats[aid] = {
                    "espn_id": aid,
                    "name": ath.get("displayName", ""),
                    "norm_name": normalize_player_name(ath.get("displayName", "")),
                    "team": team_code,
                    "position": pos,
                    "age": _safe_float(ath.get("age"), 25.0),
                    "stats": stat_map,
                }
            page += 1
        return players_stats

    def fetch_scoreboard(self, date_str: str, force: bool = False) -> List[ScheduledGame]:
        """Fetch NBA games for a specific date YYYY-MM-DD (US Eastern slate date) with official opening & current odds."""
        yyyymmdd = date_str.replace("-", "")
        # Short cache for today's live scoreboard; longer for past dates
        today_str = datetime.now(timezone(timedelta(hours=-5))).strftime("%Y-%m-%d")
        ttl = 300 if date_str >= today_str else 86400
        data = _cached_json(
            f"scoreboard_{yyyymmdd}",
            f"{ESPN_SITE}/scoreboard?dates={yyyymmdd}",
            ttl_seconds=ttl,
            force=force,
        )
        games: List[ScheduledGame] = []
        for ev in data.get("events", []):
            if ev.get("season", {}).get("type", 2) not in (2, 3):
                continue
            comp = ev["competitions"][0]
            home_c = next((c for c in comp["competitors"] if c.get("homeAway") == "home"), None)
            away_c = next((c for c in comp["competitors"] if c.get("homeAway") == "away"), None)
            if not home_c or not away_c:
                continue
            home_code = normalize_team(home_c["team"]["abbreviation"])
            away_code = normalize_team(away_c["team"]["abbreviation"])
            if home_code not in CANONICAL_TEAMS or away_code not in CANONICAL_TEAMS:
                continue
            status_name = comp["status"]["type"]["name"]
            completed = bool(comp["status"]["type"].get("completed"))
            h_score = _safe_int(home_c.get("score")) if completed else None
            a_score = _safe_int(away_c.get("score")) if completed else None

            odds_info = extract_sportsbook_odds(comp.get("odds", []))
            if odds_info["open_spread_home"] is None and odds_info["vegas_spread_home"] is None:
                raw_sum = self.fetch_game_summary_cached(str(ev["id"]), expected_completed=completed)
                if raw_sum and raw_sum.get("pickcenter"):
                    odds_info = extract_sportsbook_odds(raw_sum.get("pickcenter", []))
            venue = (comp.get("venue") or {}).get("fullName", "")
            games.append(
                ScheduledGame(
                    game_id=str(ev["id"]),
                    date=date_str,
                    tipoff_utc=ev.get("date", ""),
                    home_team=home_code,
                    away_team=away_code,
                    status=status_name,
                    home_score=h_score,
                    away_score=a_score,
                    sportsbook_provider=odds_info["provider"],
                    open_spread_home=odds_info["open_spread_home"],
                    open_over_under=odds_info["open_over_under"],
                    open_moneyline_home=odds_info["open_moneyline_home"],
                    open_moneyline_away=odds_info["open_moneyline_away"],
                    vegas_spread_home=odds_info["vegas_spread_home"],
                    vegas_over_under=odds_info["vegas_over_under"],
                    moneyline_home=odds_info["moneyline_home"],
                    moneyline_away=odds_info["moneyline_away"],
                    venue=venue,
                )
            )
        return games

    def fetch_official_referee_assignments(self, force: bool = False) -> Dict[Tuple[str, str], List[str]]:
        """Scrape today's official NBA 3-referee crew assignments from official.nba.com.

        Returns {(away_team, home_team): [crew_chief, referee, umpire]}.
        """
        cache_path = CACHE_DIR / "official_referees.json"
        if not force and cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 1800:
            raw_map = json.loads(cache_path.read_text(encoding="utf-8"))
            return {tuple(k.split("@")): v for k, v in raw_map.items()}  # type: ignore

        assignments: Dict[Tuple[str, str], List[str]] = {}
        try:
            html = _http_get(NBA_REFEREES_URL, timeout=15)
            soup = BeautifulSoup(html, "html.parser")
            for table in soup.find_all("table"):
                headers = [th.get_text(" ", strip=True).lower() for th in table.find_all("th")]
                if not any("crew chief" in h for h in headers):
                    continue
                for tr in table.find_all("tr"):
                    cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
                    if len(cells) < 4 or "@" not in cells[0]:
                        continue
                    away_raw, home_raw = [x.strip() for x in cells[0].split("@", 1)]
                    away_code = normalize_team(away_raw)
                    home_code = normalize_team(home_raw)
                    if away_code in CANONICAL_TEAMS and home_code in CANONICAL_TEAMS:
                        refs = []
                        for c in cells[1:4]:
                            cleaned = re.sub(r"\s*\(#?\d+\)", "", c).strip()
                            if cleaned:
                                refs.append(cleaned)
                        if refs:
                            assignments[(away_code, home_code)] = refs
                if assignments:
                    break
            cache_path.write_text(
                json.dumps({f"{a}@{h}": v for (a, h), v in assignments.items()}),
                encoding="utf-8",
            )
        except Exception:
            pass
        return assignments

    def collect_completed_game_ids(
        self, teams_meta: Dict[str, Dict[str, Any]], max_date: Optional[str] = None
    ) -> List[Tuple[str, str]]:
        """Collect unique completed regular-season (game_id, game_date_et) across all 30 teams."""
        seen: Dict[str, str] = {}
        for meta in teams_meta.values():
            for ev in meta.get("schedule_events", []):
                comp = ev.get("competitions", [{}])[0]
                if not comp.get("status", {}).get("type", {}).get("completed"):
                    continue
                gid = str(ev["id"])
                dt_utc = ev.get("date", "")
                try:
                    dt = datetime.fromisoformat(dt_utc.replace("Z", "+00:00"))
                    # Convert to US Eastern (UTC-5 in winter) for NBA slate date
                    et_date = (dt - timedelta(hours=5)).strftime("%Y-%m-%d")
                except Exception:
                    et_date = dt_utc[:10]
                if max_date and et_date > max_date:
                    continue
                seen[gid] = et_date
        return sorted(seen.items(), key=lambda x: (x[1], x[0]))

    def fetch_game_summary_cached(self, game_id: str, expected_completed: bool = True) -> Optional[Dict[str, Any]]:
        """Fetch an ESPN game summary and permanently cache completed games to disk."""
        p = GAMES_CACHE_DIR / f"{game_id}.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
        try:
            raw = _http_get(f"{ESPN_SITE}/summary?event={game_id}", timeout=15)
            data = json.loads(raw)
            is_comp = bool(
                data.get("header", {})
                .get("competitions", [{}])[0]
                .get("status", {})
                .get("type", {})
                .get("completed")
            )
            if is_comp or expected_completed:
                # Strip heavy unused media/news/videos keys to keep disk cache compact & fast!
                compact = {
                    "game_id": game_id,
                    "header": data.get("header", {}),
                    "boxscore": data.get("boxscore", {}),
                    "gameInfo": data.get("gameInfo", {}),
                    "pickcenter": data.get("pickcenter", []),
                    "plays": data.get("plays", []),
                }
                p.write_text(json.dumps(compact), encoding="utf-8")
                return compact
            return data
        except Exception:
            return None

    def fetch_all_completed_summaries(
        self, game_id_dates: List[Tuple[str, str]]
    ) -> List[Dict[str, Any]]:
        """Concurrently fetch & parse all completed 2026-27 game summaries (cached on disk)."""
        results: List[Tuple[str, str, Dict[str, Any]]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = {pool.submit(self.fetch_game_summary_cached, gid, True): (gid, dt) for gid, dt in game_id_dates}
            for fut in as_completed(futs):
                gid, dt = futs[fut]
                raw = fut.result()
                if raw:
                    parsed = parse_espn_game_summary(raw, fallback_date=dt)
                    if parsed:
                        results.append((parsed["game_date"], gid, parsed))
        results.sort(key=lambda x: (x[0], x[1]))
        return [r[2] for r in results]


def _parse_line_value(raw: Any) -> Optional[float]:
    """Parse spread or total line string such as '+3.5', '-13.5', 'PK', 'EVEN', 'o213.5', 'u224.5'."""
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if not s or s in ("--", "OFF", "N/A"):
        return None
    if s in ("PK", "EVEN", "EV"):
        return 0.0
    if s[0] in ("O", "U") and len(s) > 1:
        s = s[1:]
    try:
        return float(s.replace("+", ""))
    except ValueError:
        return None


def _parse_american_odds(raw: Any) -> Optional[int]:
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if not s or s in ("--", "OFF", "N/A"):
        return None
    if s in ("EVEN", "EV"):
        return 100
    try:
        return int(float(s.replace("+", "")))
    except ValueError:
        return None


def extract_sportsbook_odds(odds_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract official NBA sportsbook (DraftKings/ESPN) opening & current spread, total, and moneyline."""
    out: Dict[str, Any] = {
        "provider": "DraftKings",
        "open_spread_home": None,
        "open_over_under": None,
        "open_moneyline_home": None,
        "open_moneyline_away": None,
        "vegas_spread_home": None,
        "vegas_over_under": None,
        "moneyline_home": None,
        "moneyline_away": None,
    }
    if not odds_list:
        return out
    o0 = odds_list[0]
    prov = (o0.get("provider") or {}).get("name") or (o0.get("provider") or {}).get("displayName")
    if prov:
        out["provider"] = str(prov)

    ps_home = (o0.get("pointSpread") or {}).get("home") or {}
    tot_over = (o0.get("total") or {}).get("over") or {}
    ml = o0.get("moneyline") or {}

    cur_spread = _parse_line_value((ps_home.get("close") or {}).get("line"))
    if cur_spread is None and o0.get("spread") is not None:
        cur_spread = _parse_line_value(o0.get("spread"))
    open_spread = _parse_line_value((ps_home.get("open") or {}).get("line"))

    cur_ou = _parse_line_value((tot_over.get("close") or {}).get("line"))
    if cur_ou is None and o0.get("overUnder") is not None:
        cur_ou = _parse_line_value(o0.get("overUnder"))
    open_ou = _parse_line_value((tot_over.get("open") or {}).get("line"))

    open_ml_h = _parse_american_odds(((ml.get("home") or {}).get("open") or {}).get("odds"))
    cur_ml_h = _parse_american_odds(((ml.get("home") or {}).get("close") or {}).get("odds"))
    if cur_ml_h is None:
        cur_ml_h = _parse_american_odds((o0.get("homeTeamOdds") or {}).get("moneyLine"))

    open_ml_a = _parse_american_odds(((ml.get("away") or {}).get("open") or {}).get("odds"))
    cur_ml_a = _parse_american_odds(((ml.get("away") or {}).get("close") or {}).get("odds"))
    if cur_ml_a is None:
        cur_ml_a = _parse_american_odds((o0.get("awayTeamOdds") or {}).get("moneyLine"))

    out["open_spread_home"] = open_spread if open_spread is not None else cur_spread
    out["open_over_under"] = open_ou if open_ou is not None else cur_ou
    out["open_moneyline_home"] = open_ml_h if open_ml_h is not None else cur_ml_h
    out["open_moneyline_away"] = open_ml_a if open_ml_a is not None else cur_ml_a
    out["vegas_spread_home"] = cur_spread
    out["vegas_over_under"] = cur_ou
    out["moneyline_home"] = cur_ml_h
    out["moneyline_away"] = cur_ml_a
    return out


def parse_espn_game_summary(raw: Dict[str, Any], fallback_date: str = "") -> Optional[Dict[str, Any]]:
    """Parse an ESPN game summary into structured team box, player box, officials, odds, and PBP spatial shots."""
    try:
        comp = raw.get("header", {}).get("competitions", [{}])[0]
        if not comp.get("status", {}).get("type", {}).get("completed"):
            return None
        competitors = comp.get("competitors", [])
        home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home_c or not away_c:
            return None
        home_team = normalize_team(home_c["team"]["abbreviation"])
        away_team = normalize_team(away_c["team"]["abbreviation"])
        if home_team not in CANONICAL_TEAMS or away_team not in CANONICAL_TEAMS:
            return None

        home_score = _safe_int(home_c.get("score"))
        away_score = _safe_int(away_c.get("score"))
        if home_score == 0 and away_score == 0:
            return None

        dt_utc = comp.get("date", "")
        game_date = fallback_date
        if dt_utc:
            try:
                dt = datetime.fromisoformat(dt_utc.replace("Z", "+00:00"))
                game_date = (dt - timedelta(hours=5)).strftime("%Y-%m-%d")
            except Exception:
                pass

        # Quarter linescores
        home_q = [_safe_int(x.get("displayValue")) for x in home_c.get("linescores", [])]
        away_q = [_safe_int(x.get("displayValue")) for x in away_c.get("linescores", [])]
        ot_periods = max(0, len(home_q) - 4)

        # Officials
        officials = [
            o.get("fullName") or o.get("displayName", "")
            for o in raw.get("gameInfo", {}).get("officials", [])
            if o.get("fullName") or o.get("displayName")
        ]

        # Official NBA sportsbook opening & closing odds (DraftKings via pickcenter)
        odds_info = extract_sportsbook_odds(raw.get("pickcenter", []))
        vegas_spread_home = odds_info["vegas_spread_home"]
        vegas_ou = odds_info["vegas_over_under"]

        # Team boxscore stats
        team_box: Dict[str, Dict[str, float]] = {}
        for bt in raw.get("boxscore", {}).get("teams", []):
            code = normalize_team(bt["team"]["abbreviation"])
            smap = {s["name"]: s.get("displayValue", "") for s in bt.get("statistics", [])}
            fgm, fga = _parse_made_att(smap.get("fieldGoalsMade-fieldGoalsAttempted", "0-0"))
            fg3m, fg3a = _parse_made_att(smap.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted", "0-0"))
            ftm, fta = _parse_made_att(smap.get("freeThrowsMade-freeThrowsAttempted", "0-0"))
            orb = _safe_int(smap.get("offensiveRebounds"))
            drb = _safe_int(smap.get("defensiveRebounds"))
            ast = _safe_int(smap.get("assists"))
            stl = _safe_int(smap.get("steals"))
            blk = _safe_int(smap.get("blocks"))
            tov = _safe_int(smap.get("totalTurnovers") or smap.get("turnovers"))
            pf = _safe_int(smap.get("fouls"))
            pip = _safe_int(smap.get("pointsInPaint"))
            fbp = _safe_int(smap.get("fastBreakPoints"))
            pts_off_to = _safe_int(smap.get("turnoverPoints"))
            # Standard Dean Oliver possessions estimate
            poss = max(1.0, fga - orb + tov + 0.44 * fta)
            team_box[code] = {
                "pts": home_score if code == home_team else away_score,
                "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
                "ftm": ftm, "fta": fta, "orb": orb, "drb": drb, "reb": orb + drb,
                "ast": ast, "stl": stl, "blk": blk, "tov": tov, "pf": pf,
                "points_in_paint": pip, "fast_break_points": fbp,
                "turnover_points": pts_off_to, "poss": poss,
            }

        if home_team not in team_box or away_team not in team_box:
            return None
        avg_poss = 0.5 * (team_box[home_team]["poss"] + team_box[away_team]["poss"])
        game_minutes = 48.0 + 5.0 * ot_periods
        pace_48 = avg_poss * (48.0 / game_minutes)

        # Player boxscores + official DNP injury/rest reasons (P2 #13)
        player_box: List[Dict[str, Any]] = []
        dnp_out_ids: List[Dict[str, Any]] = []
        for bp in raw.get("boxscore", {}).get("players", []):
            code = normalize_team(bp["team"]["abbreviation"])
            if not bp.get("statistics"):
                continue
            stat_block = bp["statistics"][0]
            keys = stat_block.get("names", [])
            for ath in stat_block.get("athletes", []):
                a_info = ath.get("athlete", {})
                if ath.get("didNotPlay"):
                    reason = str(ath.get("reason") or "").strip()
                    reason_up = reason.upper()
                    # Distinguish real injury/illness/rest/suspension from healthy DNP-CD
                    if reason_up and "COACH" not in reason_up and "DECISION" not in reason_up:
                        dnp_out_ids.append({
                            "espn_id": str(a_info.get("id", "")),
                            "name": a_info.get("displayName", ""),
                            "team": code,
                            "reason": reason,
                        })
                    continue
                vals = ath.get("stats", [])
                if not vals:
                    continue
                row = dict(zip(keys, vals))
                mins = _safe_float(row.get("MIN"), 0.0)
                if mins <= 0:
                    continue
                fgm, fga = _parse_made_att(row.get("FG", "0-0"))
                fg3m, fg3a = _parse_made_att(row.get("3PT", "0-0"))
                ftm, fta = _parse_made_att(row.get("FT", "0-0"))
                player_box.append(
                    {
                        "espn_id": str(a_info.get("id", "")),
                        "name": a_info.get("displayName", ""),
                        "norm_name": normalize_player_name(a_info.get("displayName", "")),
                        "team": code,
                        "starter": bool(ath.get("starter")),
                        "min": mins,
                        "pts": _safe_int(row.get("PTS")),
                        "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
                        "ftm": ftm, "fta": fta,
                        "orb": _safe_int(row.get("OREB")),
                        "drb": _safe_int(row.get("DREB")),
                        "reb": _safe_int(row.get("REB")),
                        "ast": _safe_int(row.get("AST")),
                        "stl": _safe_int(row.get("STL")),
                        "blk": _safe_int(row.get("BLK")),
                        "tov": _safe_int(row.get("TO")),
                        "pf": _safe_int(row.get("PF")),
                        "plus_minus": _safe_int(row.get("+/-")),
                    }
                )

        # Parse spatial shot zones & foul types from Play-by-Play!
        # Rim center in ESPN coordinates is (x=25, y=0)
        pbp_shots: Dict[str, Dict[str, int]] = {}
        pbp_team_zones: Dict[str, Dict[str, int]] = {
            home_team: {"rim_a": 0, "rim_m": 0, "paint_a": 0, "paint_m": 0, "mid_a": 0, "mid_m": 0, "c3_a": 0, "c3_m": 0, "ab3_a": 0, "ab3_m": 0},
            away_team: {"rim_a": 0, "rim_m": 0, "paint_a": 0, "paint_m": 0, "mid_a": 0, "mid_m": 0, "c3_a": 0, "c3_m": 0, "ab3_a": 0, "ab3_m": 0},
        }
        shooting_fouls_total = 0
        non_shooting_fouls_total = 0

        # Map ESPN team ID -> canonical team code
        team_id_to_code: Dict[str, str] = {}
        for c in competitors:
            tid = str(c["team"].get("id", ""))
            if tid:
                team_id_to_code[tid] = normalize_team(c["team"]["abbreviation"])

        for play in raw.get("plays", []):
            ptype = (play.get("type") or {}).get("text", "").lower()
            text = (play.get("text") or "").lower()
            if "foul" in ptype:
                if "shooting" in ptype or "shooting foul" in text:
                    shooting_fouls_total += 1
                elif "personal" in ptype or "loose ball" in ptype or "offensive" in ptype:
                    non_shooting_fouls_total += 1
                continue

            if not play.get("shootingPlay") or "free throw" in ptype or "free throw" in text:
                continue

            parts = play.get("participants", [])
            if not parts:
                continue
            shooter_id = str((parts[0].get("athlete") or {}).get("id", ""))
            if not shooter_id:
                continue

            made = bool(play.get("scoringPlay"))
            is_three = ("three point" in text) or (play.get("scoreValue") == 3)
            coord = play.get("coordinate") or {}
            cx = coord.get("x")
            cy = coord.get("y")
            # Validate normal court coordinates (ESPN uses -214748340 for missing coords)
            valid_coord = (
                cx is not None and cy is not None and -5 <= cx <= 55 and -5 <= cy <= 50
            )
            dist = None
            if valid_coord:
                dist = math.hypot(cx - 25.0, max(0.0, cy))
            else:
                m_dist = re.search(r"(\d+)-foot", text)
                if m_dist:
                    dist = float(m_dist.group(1))

            if is_three:
                # Corner 3: near baseline (y <= 8) and wide (|x-25| >= 19)
                if valid_coord and cy <= 8.5 and abs(cx - 25.0) >= 18.5:
                    zone = "c3"
                else:
                    zone = "ab3"
            else:
                if "dunk" in text or "layup" in text or "tip" in text or (dist is not None and dist <= 4.0):
                    zone = "rim"
                elif "hook" in text or "floating" in text or (dist is not None and dist <= 10.5):
                    zone = "paint"
                else:
                    zone = "mid"

            ps = pbp_shots.setdefault(
                shooter_id,
                {
                    "rim_a": 0, "rim_m": 0, "paint_a": 0, "paint_m": 0,
                    "mid_a": 0, "mid_m": 0, "c3_a": 0, "c3_m": 0, "ab3_a": 0, "ab3_m": 0,
                    "ast_2m": 0, "unast_2m": 0, "ast_3m": 0, "unast_3m": 0, "dunk_m": 0,
                },
            )
            ps[f"{zone}_a"] += 1
            if made:
                ps[f"{zone}_m"] += 1
                is_assisted = ("assists)" in text) or (len(parts) >= 2 and "blocks" not in text)
                if is_three:
                    ps["ast_3m" if is_assisted else "unast_3m"] += 1
                else:
                    ps["ast_2m" if is_assisted else "unast_2m"] += 1
                if "dunk" in text:
                    ps["dunk_m"] += 1

            play_tid = str((play.get("team") or {}).get("id", ""))
            tcode = team_id_to_code.get(play_tid)
            if tcode in pbp_team_zones:
                pbp_team_zones[tcode][f"{zone}_a"] += 1
                if made:
                    pbp_team_zones[tcode][f"{zone}_m"] += 1

        return {
            "game_id": str(raw.get("game_id") or comp.get("id", "")),
            "game_date": game_date,
            "tipoff_utc": dt_utc,
            "home_team": home_team,
            "away_team": away_team,
            "home_score": home_score,
            "away_score": away_score,
            "home_quarters": home_q,
            "away_quarters": away_q,
            "overtime_periods": ot_periods,
            "possessions": round(avg_poss, 2),
            "pace_48": round(pace_48, 2),
            "officials": officials,
            "sportsbook_provider": odds_info["provider"],
            "open_spread_home": odds_info["open_spread_home"],
            "open_over_under": odds_info["open_over_under"],
            "open_moneyline_home": odds_info["open_moneyline_home"],
            "open_moneyline_away": odds_info["open_moneyline_away"],
            "vegas_spread_home": vegas_spread_home,
            "vegas_over_under": vegas_ou,
            "moneyline_home": odds_info["moneyline_home"],
            "moneyline_away": odds_info["moneyline_away"],
            "team_box": team_box,
            "player_box": player_box,
            "dnp_out": dnp_out_ids,
            "pbp_shots": pbp_shots,
            "pbp_team_zones": pbp_team_zones,
            "shooting_fouls": shooting_fouls_total,
            "non_shooting_fouls": non_shooting_fouls_total,
        }
    except Exception:
        return None


def compute_team_schedule_context(
    completed_games: List[Dict[str, Any]], target_date: str
) -> Dict[str, Dict[str, Any]]:
    """Compute each team's rest days, games in last 4 days, recent L10 net rating, and travel miles."""
    target_dt = datetime.strptime(target_date, "%Y-%m-%d")
    team_hist: Dict[str, List[Dict[str, Any]]] = {t: [] for t in CANONICAL_TEAMS}

    for g in completed_games:
        if g["game_date"] >= target_date:
            continue
        ht, at = g["home_team"], g["away_team"]
        poss = max(70.0, g["possessions"])
        h_ortg = 100.0 * g["home_score"] / poss
        a_ortg = 100.0 * g["away_score"] / poss
        team_hist[ht].append(
            {"date": g["game_date"], "venue": ht, "net": h_ortg - a_ortg}
        )
        team_hist[at].append(
            {"date": g["game_date"], "venue": ht, "net": a_ortg - h_ortg}
        )

    context: Dict[str, Dict[str, Any]] = {}
    for code, hist in team_hist.items():
        hist.sort(key=lambda x: x["date"])
        if not hist:
            context[code] = {
                "rest_days": 2, "games_in_last_4": 1, "last_venue": code, "recent_net_rtg_l10": 0.0
            }
            continue
        last_dt = datetime.strptime(hist[-1]["date"], "%Y-%m-%d")
        rest_days = max(0, (target_dt - last_dt).days - 1)
        games_4d = sum(
            1 for h in hist
            if 1 <= (target_dt - datetime.strptime(h["date"], "%Y-%m-%d")).days <= 4
        )
        l10 = hist[-10:]
        l10_net = sum(x["net"] for x in l10) / len(l10)
        context[code] = {
            "rest_days": min(rest_days, 5),
            "games_in_last_4": games_4d,
            "last_venue": hist[-1]["venue"],
            "recent_net_rtg_l10": round(l10_net, 2),
        }
    return context


def compute_travel_miles(from_team: str, to_team: str) -> float:
    if not from_team or not to_team or from_team == to_team:
        return 0.0
    c1 = TEAM_COORDS.get(from_team)
    c2 = TEAM_COORDS.get(to_team)
    if not c1 or not c2:
        return 0.0
    return round(_haversine_miles(c1, c2), 1)
