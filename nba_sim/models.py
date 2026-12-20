"""Core data models for players, coaches, teams, referees, games, and simulation outputs."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class PlayerProfile:
    """Comprehensive NBA player profile: raw stats, 0-99 ratings, simulation parameters, form & injury."""

    player_id: str                 # Canonical normalized key (or ESPN ID if available)
    espn_id: str = ""
    name: str = ""
    team: str = ""                 # Canonical 3-letter code
    position: str = "SF"           # Primary position (PG, SG, SF, PF, C)
    pos_weights: Dict[str, float] = field(default_factory=lambda: {"PG": 0.0, "SG": 0.0, "SF": 1.0, "PF": 0.0, "C": 0.0})
    age: float = 25.0
    games_played: int = 0
    games_started: int = 0
    mpg: float = 12.0

    # --- 0-99 Human-Readable Multi-Dimensional Skill Ratings ---
    ovr: int = 72                  # Composite overall rating (55-99)
    rim_finishing: int = 72        # 0-3ft finishing & dunking
    paint_floater: int = 70        # 3-10ft touch / floater
    mid_range: int = 70            # 10-23ft mid-range shooting
    three_point: int = 72          # 3PT accuracy + volume + corner 3
    free_throw: int = 76           # FT shooting
    shot_creation: int = 70        # Unassisted scoring / isolation / PnR ball-handler
    playmaking: int = 68           # Passing & assist creation
    ball_security: int = 74        # Low turnover rate / handle security
    foul_drawing: int = 70         # Free throw rate & shooting fouls drawn
    perimeter_defense: int = 72    # Guard/wing on-ball & steal defense
    rim_protection: int = 68       # Paint deterrence & shot blocking
    def_impact: int = 72           # Overall defensive IQ / DBPM / versatility
    foul_discipline: int = 74      # Avoiding fouls per possession
    off_rebound: int = 66          # Offensive glass impact
    def_rebound: int = 70          # Defensive glass impact
    stamina: int = 76              # Conditioning / minute load tolerance

    # --- Physical / Probabilistic Simulation Parameters (Bayesian-shrunk) ---
    usg_rate: float = 0.185        # Share of team possessions ended while on floor (~0.10 - 0.36)
    tov_prob: float = 0.120        # Turnover probability per used possession (~0.06 - 0.22)
    ast_rate: float = 0.140        # Assist rate (AST% / 100)
    stl_rate: float = 0.014        # Steal rate per opp possession
    blk_rate: float = 0.015        # Block rate per opp 2PA
    pf_rate: float = 0.036         # Personal foul probability per defensive possession
    orb_rate: float = 0.045        # Offensive rebound rate (ORB% / 100)
    drb_rate: float = 0.145        # Defensive rebound rate (DRB% / 100)

    # Shot zone distribution (sums to 1.0)
    freq_rim: float = 0.28         # 0-3 ft
    freq_paint: float = 0.16       # 3-10 ft
    freq_mid: float = 0.16         # 10-23 ft
    freq_c3: float = 0.10          # Corner 3
    freq_ab3: float = 0.30         # Above-the-break 3

    # Shot zone true make probabilities (Bayesian-shrunk)
    fg_rim: float = 0.640
    fg_paint: float = 0.430
    fg_mid: float = 0.420
    fg_c3: float = 0.385
    fg_ab3: float = 0.350
    ft_pct: float = 0.785
    ftr: float = 0.250             # FTA / FGA tendency
    pct_unassisted_2p: float = 0.45
    pct_unassisted_3p: float = 0.18

    # Impact metrics (for reference & fine adjustments)
    obpm: float = 0.0
    dbpm: float = 0.0
    bpm: float = 0.0
    ts_pct: float = 0.565
    ppg: float = 8.0
    rpg: float = 3.5
    apg: float = 2.0

    # --- Dynamic Recent Form & Injury Status ---
    recent_games_n: int = 0
    recent_mpg: float = 0.0
    recent_ppg: float = 0.0
    recent_ts_pct: float = 0.565
    recent_3p_pct: float = 0.355
    recent_starts_l5: int = 0
    recent_form_off: float = 0.0   # Bounded offensive form delta (-0.06 to +0.06 FG/TS shift)
    recent_form_usg: float = 1.0   # Bounded recent usage multiplier (0.85 to 1.15)
    injury_status: str = "Healthy" # Healthy, Probable, Questionable, Day-To-Day, Doubtful, Out
    injury_detail: str = ""
    play_prob: float = 1.0         # Probability of playing (1.0=Healthy, 0.0=Out, 0.5=Q, etc.)
    health_factor: float = 1.0     # Efficiency/stamina multiplier if playing through injury (0.90-1.0)
    depth_rank: int = 3            # 1=starter on depth chart, 2=primary backup, 3+=deep bench

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PlayerProfile":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class CoachTactics:
    """Head coach tactical style, play-type distribution, defensive scheme, and rotation philosophy."""

    coach_name: str
    team: str
    # Offensive play-type distribution (sums to 1.0)
    play_pnr: float = 0.24         # Spread Pick & Roll
    play_motion: float = 0.20      # Motion / Off-Ball Screens / Split Action
    play_drive_kick: float = 0.20  # 5-Out / Drive & Kick
    play_transition: float = 0.16  # Early Offense / Transition
    play_iso: float = 0.11         # Isolation / Star Hunting
    play_post_hub: float = 0.09    # Post-up / High-Post / Elbow Hub

    # Primary & Secondary defensive schemes
    def_scheme: str = "drop"       # drop, switch, blitz, zone_pack, aggressive_deny
    def_scheme_alt: str = "switch" # Clutch / adjustment defensive scheme
    def_scheme_desc: str = ""
    off_style_label: str = "Balanced Spread"

    # Coaching tendencies
    pace_pref: float = 100.0       # Desired possessions per 48 min
    three_point_emphasis: float = 1.00 # Multiplier on team 3PA tendency
    orb_crash_rate: float = 1.00   # >1.0 crashes offensive glass; <1.0 sprints back on defense
    transition_push: float = 1.00  # Pushing tempo after live rebounds/steals
    rotation_size: int = 9         # Typical regular rotation size (8-11)
    starter_min_load: float = 1.00 # Thibodeau-style heavy starter mins (>1.05) vs deep bench (<0.95)
    stagger_stars: bool = True     # Keeps at least 1 primary creator on floor during bench stints
    clutch_iso_boost: float = 1.15 # Increases star iso/PnR in final 3 minutes of close games
    coach_iq_rating: int = 78      # Coaching execution & halftime/clutch adjustment rating (60-95)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CoachTactics":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class TeamProfile:
    """Complete team-level metrics, tactical identity, coach, recent context, and learned residuals."""

    team: str
    name: str
    wins: int = 0
    losses: int = 0
    pace: float = 99.5
    ortg: float = 114.5
    drtg: float = 114.5
    net_rtg: float = 0.0
    efg_pct: float = 0.545
    tov_pct: float = 13.0
    orb_pct: float = 24.5
    ftr: float = 0.215
    three_par: float = 0.415
    opp_efg_pct: float = 0.545
    opp_tov_pct: float = 13.0
    drb_pct: float = 75.5
    opp_ftr: float = 0.215
    ast_pct: float = 62.0
    altitude_ft: int = 300
    coach: CoachTactics = field(default_factory=lambda: CoachTactics("Head Coach", ""))

    # Dynamic schedule / recent form
    recent_net_rtg_l10: float = 0.0
    rest_days: int = 1             # 0 = Back-to-back, 1 = normal, 2+ = well rested
    games_in_last_4: int = 2
    travel_miles: float = 0.0
    is_home: bool = False

    # Calibration-learned residual corrections (team chemistry/system beyond player sum)
    off_residual: float = 0.0      # Additive adjustment to team shooting/offense (-0.025 to +0.025)
    def_residual: float = 0.0      # Additive adjustment to opponent shooting (-0.025 to +0.025, negative = better D)
    pace_residual: float = 0.0     # Additive adjustment to team pace (-4 to +4 poss/48m)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class RefereeProfile:
    """Individual NBA referee officiating tendencies (Empirical-Bayes shrunk)."""

    name: str
    norm_name: str
    games: int = 0
    pf_per_g: float = 40.0         # Total fouls called per game (both teams)
    pf_rel: float = 0.0            # Relative to league avg fouls/game
    fta_per_g: float = 44.0        # Total FTAs per game
    fta_rel: float = 0.0           # Relative to league avg FTA/game
    fga_rel: float = 0.0           # Relative to league avg FGA/game (pace/flow)
    pts_rel: float = 0.0           # Relative to league avg points/game
    home_win_pct: float = 0.55
    home_pf_diff_rel: float = 0.0  # (Home PF - Visitor PF) relative to league avg (negative = favors home)
    home_fta_diff_rel: float = 0.0 # (Home FTA - Visitor FTA) relative to league avg (positive = favors home)

    # Derived simulation multipliers (shrunk toward 1.0 / 0.0 by sample size)
    foul_rate_mult: float = 1.00   # >1.0 tighter whistle, <1.0 physical/"let them play"
    fta_rate_mult: float = 1.00    # >1.0 more shooting fouls / free throws
    pace_mult: float = 1.00        # >1.0 faster flow, <1.0 stop-start whistle game
    home_whistle_bias: float = 0.0 # Positive favors home team (fewer home fouls / more home FTAs)
    style_label: str = "Balanced"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RefereeProfile":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class RefereeCrew:
    """3-referee crew assigned to a specific NBA game."""

    crew_chief: Optional[RefereeProfile] = None
    referee: Optional[RefereeProfile] = None
    umpire: Optional[RefereeProfile] = None
    is_official: bool = False      # True if fetched from official.nba.com or ESPN officials
    foul_rate_mult: float = 1.00
    fta_rate_mult: float = 1.00
    pace_mult: float = 1.00
    home_whistle_bias: float = 0.0
    style_summary: str = "League Average Crew"

    def names(self) -> List[str]:
        return [r.name for r in (self.crew_chief, self.referee, self.umpire) if r is not None]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "names": self.names(),
            "is_official": self.is_official,
            "foul_rate_mult": round(self.foul_rate_mult, 4),
            "fta_rate_mult": round(self.fta_rate_mult, 4),
            "pace_mult": round(self.pace_mult, 4),
            "home_whistle_bias": round(self.home_whistle_bias, 4),
            "style_summary": self.style_summary,
        }


@dataclass
class ScheduledGame:
    """An NBA game scheduled (or completed) on a given date."""

    game_id: str
    date: str                      # YYYY-MM-DD (US/ET game date)
    tipoff_utc: str
    home_team: str
    away_team: str
    status: str = "STATUS_SCHEDULED"
    home_score: Optional[int] = None
    away_score: Optional[int] = None
    sportsbook_provider: str = "DraftKings"
    open_spread_home: Optional[float] = None   # Opening home spread (negative = home favored)
    open_over_under: Optional[float] = None    # Opening total points line
    open_moneyline_home: Optional[int] = None
    open_moneyline_away: Optional[int] = None
    vegas_spread_home: Optional[float] = None  # Current/closing home spread
    vegas_over_under: Optional[float] = None   # Current/closing total points line
    moneyline_home: Optional[int] = None
    moneyline_away: Optional[int] = None
    venue: str = ""
    officials: List[str] = field(default_factory=list)


@dataclass
class PlayerBoxLine:
    """Simulated or actual single-game player box score line."""

    player_id: str
    name: str
    team: str
    position: str
    is_starter: bool = False
    seconds: float = 0.0
    pts: int = 0
    fgm: int = 0
    fga: int = 0
    fg3m: int = 0
    fg3a: int = 0
    ftm: int = 0
    fta: int = 0
    orb: int = 0
    drb: int = 0
    ast: int = 0
    stl: int = 0
    blk: int = 0
    tov: int = 0
    pf: int = 0
    plus_minus: int = 0

    @property
    def reb(self) -> int:
        return self.orb + self.drb

    @property
    def minutes(self) -> float:
        return round(self.seconds / 60.0, 1)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["reb"] = self.reb
        d["minutes"] = self.minutes
        return d


@dataclass
class SingleGameSimResult:
    """Output of a single full possession-by-possession game simulation."""

    home_team: str
    away_team: str
    home_score: int
    away_score: int
    quarters_home: List[int]
    quarters_away: List[int]
    overtime_periods: int
    possessions_home: int
    possessions_away: int
    home_box: List[PlayerBoxLine]
    away_box: List[PlayerBoxLine]
    home_starters: List[str]
    away_starters: List[str]
    home_stats: Dict[str, Any]
    away_stats: Dict[str, Any]
    play_by_play: List[Dict[str, Any]]
    win_prob_timeline: List[Dict[str, Any]]
    tactical_summary: Dict[str, Any]


@dataclass
class MonteCarloResult:
    """Aggregated Monte Carlo ensemble forecast + representative play-by-play simulation."""

    game_id: str
    date: str
    home_team: str
    away_team: str
    n_sims: int
    model_version: str
    home_win_prob: float
    away_win_prob: float
    exp_home_score: float
    exp_away_score: float
    exp_margin_home: float         # home - away
    exp_total: float
    margin_std: float
    total_std: float
    home_score_p10: float
    home_score_p90: float
    away_score_p10: float
    away_score_p90: float
    ot_prob: float
    exp_possessions: float
    exp_home_pf: float
    exp_away_pf: float
    exp_home_fta: float
    exp_away_fta: float
    exp_home_3pa: float
    exp_away_3pa: float
    home_starters: List[str]
    away_starters: List[str]
    home_rotation: List[Dict[str, Any]]
    away_rotation: List[Dict[str, Any]]
    home_injuries: List[Dict[str, Any]]
    away_injuries: List[Dict[str, Any]]
    referee_crew: Dict[str, Any]
    tactical_matchup: Dict[str, Any]
    player_projections: Dict[str, List[Dict[str, Any]]]
    representative_game: Dict[str, Any]
    # Pure basketball baseline (before opening-line Bayesian prior)
    pure_exp_home_score: Optional[float] = None
    pure_exp_away_score: Optional[float] = None
    pure_home_win_prob: Optional[float] = None
    # Ensemble expected turnovers & offensive rebounds (eliminates representative-game sampling noise)
    exp_home_tov: Optional[float] = None
    exp_away_tov: Optional[float] = None
    exp_home_orb: Optional[float] = None
    exp_away_orb: Optional[float] = None
    # Pure basketball ensemble process diagnostics (for unbiased physical calibration)
    pure_exp_possessions: Optional[float] = None
    pure_exp_home_pf: Optional[float] = None
    pure_exp_away_pf: Optional[float] = None
    pure_exp_home_fta: Optional[float] = None
    pure_exp_away_fta: Optional[float] = None
    pure_exp_home_3pa: Optional[float] = None
    pure_exp_away_3pa: Optional[float] = None
    pure_exp_home_tov: Optional[float] = None
    pure_exp_away_tov: Optional[float] = None
    pure_exp_home_orb: Optional[float] = None
    pure_exp_away_orb: Optional[float] = None
    # Official NBA sportsbook odds (Opening & Current/Closing) + Market Edge analytics
    sportsbook_provider: str = "DraftKings"
    open_spread_home: Optional[float] = None
    open_over_under: Optional[float] = None
    open_moneyline_home: Optional[int] = None
    open_moneyline_away: Optional[int] = None
    vegas_spread_home: Optional[float] = None
    vegas_over_under: Optional[float] = None
    moneyline_home: Optional[int] = None
    moneyline_away: Optional[int] = None
    home_cover_open_prob: Optional[float] = None
    over_open_prob: Optional[float] = None
    home_cover_cur_prob: Optional[float] = None
    over_cur_prob: Optional[float] = None
    market_prior_applied: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
