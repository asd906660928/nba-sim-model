"""Configuration, team normalization, arena metadata, and default model parameters."""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import Dict

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
REPORTS_DIR = BASE_DIR / "reports"
DB_PATH = DATA_DIR / "nba_sim.db"

for _d in (DATA_DIR, CACHE_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Current NBA season identifiers (2026-27 season -> end year 2027)
SEASON_END_YEAR = 2027
SEASON_LABEL = "2026-27"

# Canonical 30 NBA team abbreviations
CANONICAL_TEAMS = [
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
    "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
]

# Mapping from ESPN, BBRef, official.nba.com, city names, and full names -> canonical 3-letter code
TEAM_ALIAS_MAP: Dict[str, str] = {
    # Standard
    "ATL": "ATL", "BOS": "BOS", "BKN": "BKN", "CHA": "CHA", "CHI": "CHI",
    "CLE": "CLE", "DAL": "DAL", "DEN": "DEN", "DET": "DET", "GSW": "GSW",
    "HOU": "HOU", "IND": "IND", "LAC": "LAC", "LAL": "LAL", "MEM": "MEM",
    "MIA": "MIA", "MIL": "MIL", "MIN": "MIN", "NOP": "NOP", "NYK": "NYK",
    "OKC": "OKC", "ORL": "ORL", "PHI": "PHI", "PHX": "PHX", "POR": "POR",
    "SAC": "SAC", "SAS": "SAS", "TOR": "TOR", "UTA": "UTA", "WAS": "WAS",
    # BBRef differences
    "BRK": "BKN", "CHO": "CHA", "PHO": "PHX",
    # ESPN differences
    "GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS",
    # Cities / official.nba.com referee assignment labels
    "ATLANTA": "ATL", "ATLANTA HAWKS": "ATL", "HAWKS": "ATL",
    "BOSTON": "BOS", "BOSTON CELTICS": "BOS", "CELTICS": "BOS",
    "BROOKLYN": "BKN", "BROOKLYN NETS": "BKN", "NETS": "BKN",
    "CHARLOTTE": "CHA", "CHARLOTTE HORNETS": "CHA", "HORNETS": "CHA",
    "CHICAGO": "CHI", "CHICAGO BULLS": "CHI", "BULLS": "CHI",
    "CLEVELAND": "CLE", "CLEVELAND CAVALIERS": "CLE", "CAVALIERS": "CLE",
    "DALLAS": "DAL", "DALLAS MAVERICKS": "DAL", "MAVERICKS": "DAL",
    "DENVER": "DEN", "DENVER NUGGETS": "DEN", "NUGGETS": "DEN",
    "DETROIT": "DET", "DETROIT PISTONS": "DET", "PISTONS": "DET",
    "GOLDEN STATE": "GSW", "GOLDEN STATE WARRIORS": "GSW", "WARRIORS": "GSW",
    "HOUSTON": "HOU", "HOUSTON ROCKETS": "HOU", "ROCKETS": "HOU",
    "INDIANA": "IND", "INDIANA PACERS": "IND", "PACERS": "IND",
    "LA CLIPPERS": "LAC", "L.A. CLIPPERS": "LAC", "LOS ANGELES CLIPPERS": "LAC", "CLIPPERS": "LAC",
    "LA LAKERS": "LAL", "L.A. LAKERS": "LAL", "LOS ANGELES LAKERS": "LAL", "LAKERS": "LAL",
    "MEMPHIS": "MEM", "MEMPHIS GRIZZLIES": "MEM", "GRIZZLIES": "MEM",
    "MIAMI": "MIA", "MIAMI HEAT": "MIA", "HEAT": "MIA",
    "MILWAUKEE": "MIL", "MILWAUKEE BUCKS": "MIL", "BUCKS": "MIL",
    "MINNESOTA": "MIN", "MINNESOTA TIMBERWOLVES": "MIN", "TIMBERWOLVES": "MIN",
    "NEW ORLEANS": "NOP", "NEW ORLEANS PELICANS": "NOP", "PELICANS": "NOP",
    "NEW YORK": "NYK", "NEW YORK KNICKS": "NYK", "KNICKS": "NYK",
    "OKLAHOMA CITY": "OKC", "OKLAHOMA CITY THUNDER": "OKC", "THUNDER": "OKC",
    "ORLANDO": "ORL", "ORLANDO MAGIC": "ORL", "MAGIC": "ORL",
    "PHILADELPHIA": "PHI", "PHILADELPHIA 76ERS": "PHI", "76ERS": "PHI", "SIXERS": "PHI",
    "PHOENIX": "PHX", "PHOENIX SUNS": "PHX", "SUNS": "PHX",
    "PORTLAND": "POR", "PORTLAND TRAIL BLAZERS": "POR", "TRAIL BLAZERS": "POR", "BLAZERS": "POR",
    "SACRAMENTO": "SAC", "SACRAMENTO KINGS": "SAC", "KINGS": "SAC",
    "SAN ANTONIO": "SAS", "SAN ANTONIO SPURS": "SAS", "SPURS": "SAS",
    "TORONTO": "TOR", "TORONTO RAPTORS": "TOR", "RAPTORS": "TOR",
    "UTAH": "UTA", "UTAH JAZZ": "UTA", "JAZZ": "UTA",
    "WASHINGTON": "WAS", "WASHINGTON WIZARDS": "WAS", "WIZARDS": "WAS",
}

TEAM_FULL_NAMES: Dict[str, str] = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}

# Arena elevation in feet (for altitude fatigue / home-court advantage, notably DEN & UTA)
TEAM_ALTITUDE_FT: Dict[str, int] = {
    "DEN": 5280,
    "UTA": 4226,
    "PHX": 1086,
    "ATL": 1050,
    "OKC": 1201,
    "MIN": 830,
    "IND": 715,
    "SAS": 650,
    "CHA": 751,
    "CLE": 653,
    "MIL": 617,
    "DET": 600,
    "CHI": 594,
    "DAL": 430,
    "MEM": 337,
    "TOR": 249,
    "LAL": 285,
    "LAC": 130,
    "ORL": 82,
    "HOU": 50,
    "POR": 50,
    "NYK": 33,
    "BKN": 55,
    "PHI": 39,
    "WAS": 25,
    "SAC": 30,
    "BOS": 20,
    "GSW": 15,
    "MIA": 6,
    "NOP": 3,
}

# Arena coordinates (lat, lon) for travel distance / fatigue estimation
TEAM_COORDS: Dict[str, tuple[float, float]] = {
    "ATL": (33.757, -84.396), "BOS": (42.366, -71.062), "BKN": (40.683, -73.975),
    "CHA": (35.225, -80.839), "CHI": (41.881, -87.674), "CLE": (41.496, -81.688),
    "DAL": (32.790, -96.810), "DEN": (39.749, -105.008), "DET": (42.341, -83.055),
    "GSW": (37.768, -122.388), "HOU": (29.751, -95.362), "IND": (39.764, -86.156),
    "LAC": (33.944, -118.342), "LAL": (34.043, -118.267), "MEM": (35.138, -90.051),
    "MIA": (25.781, -80.188), "MIL": (43.045, -87.917), "MIN": (44.979, -93.276),
    "NOP": (29.949, -90.082), "NYK": (40.750, -73.993), "OKC": (35.463, -97.515),
    "ORL": (28.539, -81.384), "PHI": (39.901, -75.172), "PHX": (33.446, -112.071),
    "POR": (45.532, -122.667), "SAC": (38.580, -121.500), "SAS": (29.427, -98.438),
    "TOR": (43.643, -79.379), "UTA": (40.768, -111.901), "WAS": (38.898, -77.021),
}

# Known name aliases between ESPN and Basketball-Reference
PLAYER_NAME_ALIASES: Dict[str, str] = {
    "nic claxton": "nicolas claxton",
    "cam thomas": "cameron thomas",
    "herb jones": "herbert jones",
    "trey murphy": "trey murphy",
    "alex sarr": "alexandre sarr",
    "ron holland": "ronald holland",
    "bub carrington": "carlton carrington",
    "carlton carrington": "bub carrington",
    "gg jackson": "gregory jackson",
    "kj martin": "kenyon martin",
    "jrue holiday": "jrue holiday",
    "sga": "shai gilgeous alexander",
    "alperen sengun": "alperen sengun",
    "nah shon hyland": "bones hyland",
    "bones hyland": "bones hyland",
    "moe wagner": "moritz wagner",
    "svi mykhailiuk": "sviatoslav mykhailiuk",
    "kobe brown": "kobe brown",
    "bruce brown": "bruce brown",
    "wendell carter": "wendell carter",
    "gary trent": "gary trent",
    "tim hardaway": "tim hardaway",
    "jaren jackson": "jaren jackson",
    "jabari smith": "jabari smith",
    "keegan murray": "keegan murray",
    "derrick jones": "derrick jones",
    "kelly oubre": "kelly oubre",
    "michael porter": "michael porter",
    "kevin porter": "kevin porter",
    "otto porter": "otto porter",
    "larry nance": "larry nance",
    "lonnie walker": "lonnie walker",
    "nick smith": "nick smith",
    "andre jackson": "andre jackson",
    "scotty pippen": "scotty pippen",
    "jaime jaquez": "jaime jaquez",
    "dereck lively": "dereck lively",
    "trayce jackson davis": "trayce jackson davis",
    "kenyon martin": "kenyon martin",
    "troy brown": "troy brown",
    "marcus morris": "marcus morris",
    "dennis smith": "dennis smith",
    "patrick baldwin": "patrick baldwin",
    "tyty washington": "tyty washington",
    "naji marshall": "naji marshall",
    "da silva": "tristan da silva",
    "tristan da silva": "tristan da silva",
    "nikola topić": "nikola topic",
}


def normalize_team(raw: str | None) -> str:
    """Normalize any team abbreviation or display name into canonical 3-letter NBA code."""
    if not raw:
        return ""
    key = re.sub(r"\s+", " ", raw.strip().upper().replace("*", ""))
    if key in TEAM_ALIAS_MAP:
        return TEAM_ALIAS_MAP[key]
    # Substring fallback for strings like 'Portland @ Indiana' fragments
    for alias, code in TEAM_ALIAS_MAP.items():
        if len(alias) >= 4 and alias in key:
            return code
    return key


def normalize_player_name(name: str | None) -> str:
    """Normalize a player or referee name for reliable cross-source matching."""
    if not name:
        return ""
    # Strip accents (Jokić -> Jokic, Dončić -> Doncic, Şengün -> Sengun)
    s = unicodedata.normalize("NFKD", name)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().strip()
    # Remove referee numbers like '(#45)'
    s = re.sub(r"\(#?\d+\)", "", s)
    # Replace punctuation & hyphens with space
    s = re.sub(r"['’`.,\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Strip generational suffixes
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b$", "", s).strip()
    # Collapse separated initials like 'p j washington' -> 'pj washington'
    tokens = s.split()
    collapsed: list[str] = []
    i = 0
    while i < len(tokens):
        if len(tokens[i]) == 1 and i + 1 < len(tokens) and len(tokens[i + 1]) == 1:
            collapsed.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            collapsed.append(tokens[i])
            i += 1
    out = " ".join(collapsed)
    return PLAYER_NAME_ALIASES.get(out, out)


# Default 10 core calibrated global parameters (P1 #7: <= 10 free parameters).
# Every parameter in DEFAULT_CALIBRATION_PARAMS is updated strictly from PURE-model residuals
# (market weights updated via ridge-regularized OLS vs pure baseline & opening lines).
DEFAULT_CALIBRATION_PARAMS: Dict[str, float] = {
    "pace_cal_mult": 1.000,               # Scales possession duration to match NBA avg pace
    "fg2_cal_offset": 0.000,              # Additive calibration offset on 2PT make probability
    "fg3_cal_offset": 0.000,              # Additive calibration offset on 3PT make probability
    "three_rate_mult": 1.000,             # Scales 3PA attempt rate relative to 2PA
    "foul_cal_mult": 1.000,               # Scales shooting & non-shooting foul frequency
    "tov_cal_mult": 1.000,                # Scales turnover frequency
    "orb_cal_mult": 1.000,                # Scales offensive rebound capture probability
    "home_court_boost": 0.008,            # Unified HCA (home FG boost + away def drag)
    "market_spread_prior_weight": 0.350,  # Reset to 0.35 prior to re-learn after fixing pure total bias
    "market_total_prior_weight": 0.350,   # Reset to 0.35 prior to re-learn after fixing pure total bias
}

# Safe physical bounds for the 10 calibrated global parameters
PARAM_BOUNDS: Dict[str, tuple[float, float]] = {
    "pace_cal_mult": (0.88, 1.12),
    "fg2_cal_offset": (-0.05, 0.05),
    "fg3_cal_offset": (-0.04, 0.04),
    "three_rate_mult": (0.88, 1.15),
    "foul_cal_mult": (0.80, 1.20),
    "tov_cal_mult": (0.82, 1.20),
    "orb_cal_mult": (0.80, 1.20),
    "home_court_boost": (0.000, 0.025),
    "market_spread_prior_weight": (0.00, 0.80),
    "market_total_prior_weight": (0.00, 0.80),
}

# Fixed structural constants (not drifted daily by calibrator, preventing overfitting / identifiability drift)
FIXED_SIM_CONSTANTS: Dict[str, float] = {
    "referee_effect_weight": 0.85,
    "tactical_matchup_weight": 0.80,
    "defense_impact_weight": 0.55,
    "playmaking_boost_weight": 0.70,
    "recent_form_weight": 0.55,
    "fatigue_penalty_scale": 1.00,
    "b2b_penalty": 0.014,
    "altitude_penalty": 0.008,
    "team_residual_weight": 0.35,
    "team_system_weight": 0.35,
    "star_usage_concentration": 1.05,
}

# Default 2026-27 empirical league baseline constants (overridden dynamically from completed games)
DEFAULT_LEAGUE_BASELINES: Dict[str, float] = {
    "pts_per_team": 112.18,
    "poss": 100.81,
    "pace": 100.81,
    "ortg": 111.28,
    "drtg": 111.28,
    "opp_efg": 0.533,
    "pf": 21.25,
    "fta": 23.90,
    "tov": 15.03,
    "orb": 11.81,
    "three_pa": 37.40,
}

LEDGER_DIR = DATA_DIR / "ledger"


def merge_sim_params(cal_params: Dict[str, float] | None = None) -> Dict[str, float]:
    """Combine fixed structural constants + calibrated parameters + legacy compatibility aliases."""
    merged = dict(FIXED_SIM_CONSTANTS)
    merged.update(DEFAULT_CALIBRATION_PARAMS)
    if cal_params:
        for k, v in cal_params.items():
            if k in DEFAULT_CALIBRATION_PARAMS or k in FIXED_SIM_CONSTANTS:
                merged[k] = float(v)
        # Support legacy split HCA keys if loading an old v1.0.x snapshot
        if "home_court_boost" not in cal_params and ("home_court_fg_boost" in cal_params or "home_court_def_boost" in cal_params):
            merged["home_court_boost"] = 0.5 * (
                float(cal_params.get("home_court_fg_boost", 0.008))
                + float(cal_params.get("home_court_def_boost", 0.008))
            )
    return merged


def sanitize_calibrated_params(raw_params: Dict[str, float] | None = None) -> Dict[str, float]:
    """Return strictly the 10 calibrated parameters clipped inside PARAM_BOUNDS."""
    out = dict(DEFAULT_CALIBRATION_PARAMS)
    if raw_params:
        for k in DEFAULT_CALIBRATION_PARAMS:
            if k in raw_params:
                lo, hi = PARAM_BOUNDS[k]
                out[k] = round(max(lo, min(hi, float(raw_params[k]))), 5)
    return out

