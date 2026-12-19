"""SQLite persistence layer for players, teams, referees, daily predictions, actuals, and calibration history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import DB_PATH, DEFAULT_CALIBRATION_PARAMS
from .models import MonteCarloResult, PlayerProfile, RefereeProfile, TeamProfile


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SimulationDB:
    """Manages all persistent state for the NBA simulation & self-calibration loop."""

    def __init__(self, db_path: Path | str = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS model_versions (
                    version TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    team_residuals_json TEXT NOT NULL DEFAULT '{}',
                    notes TEXT DEFAULT '',
                    eval_games INTEGER DEFAULT 0,
                    score_mae REAL,
                    margin_mae REAL,
                    total_mae REAL,
                    win_acc REAL,
                    brier_score REAL
                );

                CREATE TABLE IF NOT EXISTS players (
                    player_id TEXT PRIMARY KEY,
                    espn_id TEXT,
                    name TEXT NOT NULL,
                    team TEXT NOT NULL,
                    position TEXT,
                    ovr INTEGER,
                    injury_status TEXT,
                    play_prob REAL,
                    updated_at TEXT NOT NULL,
                    profile_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_players_team ON players(team);

                CREATE TABLE IF NOT EXISTS teams (
                    team TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    coach_name TEXT,
                    pace REAL,
                    ortg REAL,
                    drtg REAL,
                    off_residual REAL DEFAULT 0.0,
                    def_residual REAL DEFAULT 0.0,
                    pace_residual REAL DEFAULT 0.0,
                    updated_at TEXT NOT NULL,
                    profile_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS referees (
                    norm_name TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    games INTEGER,
                    foul_rate_mult REAL,
                    fta_rate_mult REAL,
                    pace_mult REAL,
                    home_whistle_bias REAL,
                    style_label TEXT,
                    updated_at TEXT NOT NULL,
                    profile_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    game_id TEXT NOT NULL,
                    game_date TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    run_type TEXT NOT NULL DEFAULT 'pregame',
                    recorded_at TEXT NOT NULL,
                    home_team TEXT NOT NULL,
                    away_team TEXT NOT NULL,
                    home_win_prob REAL NOT NULL,
                    exp_home_score REAL NOT NULL,
                    exp_away_score REAL NOT NULL,
                    exp_margin_home REAL NOT NULL,
                    exp_total REAL NOT NULL,
                    exp_possessions REAL,
                    exp_home_pf REAL,
                    exp_away_pf REAL,
                    exp_home_fta REAL,
                    exp_away_fta REAL,
                    exp_home_3pa REAL,
                    exp_away_3pa REAL,
                    vegas_spread_home REAL,
                    vegas_over_under REAL,
                    open_spread_home REAL,
                    open_over_under REAL,
                    pure_exp_home_score REAL,
                    pure_exp_away_score REAL,
                    result_json TEXT NOT NULL,
                    PRIMARY KEY (game_id, model_version, run_type)
                );
                CREATE INDEX IF NOT EXISTS idx_pred_date ON predictions(game_date);

                CREATE TABLE IF NOT EXISTS actual_results (
                    game_id TEXT PRIMARY KEY,
                    game_date TEXT NOT NULL,
                    home_team TEXT NOT NULL,
                    away_team TEXT NOT NULL,
                    home_score INTEGER NOT NULL,
                    away_score INTEGER NOT NULL,
                    home_won INTEGER NOT NULL,
                    possessions REAL,
                    home_pf INTEGER,
                    away_pf INTEGER,
                    home_fta INTEGER,
                    away_fta INTEGER,
                    home_3pa INTEGER,
                    away_3pa INTEGER,
                    home_tov INTEGER,
                    away_tov INTEGER,
                    home_orb INTEGER,
                    away_orb INTEGER,
                    officials_json TEXT,
                    boxscore_json TEXT,
                    recorded_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_actual_date ON actual_results(game_date);

                CREATE TABLE IF NOT EXISTS calibration_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ran_at TEXT NOT NULL,
                    from_version TEXT NOT NULL,
                    to_version TEXT NOT NULL,
                    games_evaluated INTEGER NOT NULL,
                    score_mae_before REAL,
                    margin_mae_before REAL,
                    total_mae_before REAL,
                    win_acc_before REAL,
                    brier_before REAL,
                    bias_summary_json TEXT NOT NULL,
                    param_deltas_json TEXT NOT NULL,
                    notes TEXT DEFAULT ''
                );
                """
            )
            # Safe schema migration for existing databases
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()
            }
            for col in ("open_spread_home", "open_over_under", "pure_exp_home_score", "pure_exp_away_score"):
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE predictions ADD COLUMN {col} REAL")

            # Ensure initial v1.0.0 exists
            cur = conn.execute("SELECT COUNT(*) AS c FROM model_versions")
            if cur.fetchone()["c"] == 0:
                conn.execute(
                    """
                    INSERT INTO model_versions (version, created_at, params_json, team_residuals_json, notes)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        "v1.0.0",
                        _utc_now(),
                        json.dumps(DEFAULT_CALIBRATION_PARAMS, sort_keys=True),
                        "{}",
                        "Initial physical & statistical baseline prior to empirical calibration",
                    ),
                )

    # --- Model Versions & Calibration Parameters ---

    def get_latest_model_version(self) -> Tuple[str, Dict[str, float], Dict[str, Dict[str, float]]]:
        """Return (version, params_dict, team_residuals_dict) for the latest model version."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT version, params_json, team_residuals_json FROM model_versions ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            if not row:
                return "v1.0.0", dict(DEFAULT_CALIBRATION_PARAMS), {}
            params = dict(DEFAULT_CALIBRATION_PARAMS)
            params.update(json.loads(row["params_json"]))
            residuals = json.loads(row["team_residuals_json"] or "{}")
            return row["version"], params, residuals

    def save_model_version(
        self,
        version: str,
        params: Dict[str, float],
        team_residuals: Dict[str, Dict[str, float]],
        notes: str = "",
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        m = metrics or {}
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO model_versions
                (version, created_at, params_json, team_residuals_json, notes,
                 eval_games, score_mae, margin_mae, total_mae, win_acc, brier_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version,
                    _utc_now(),
                    json.dumps(params, sort_keys=True),
                    json.dumps(team_residuals, sort_keys=True),
                    notes,
                    int(m.get("eval_games", 0)),
                    m.get("score_mae"),
                    m.get("margin_mae"),
                    m.get("total_mae"),
                    m.get("win_acc"),
                    m.get("brier_score"),
                ),
            )

    def next_version_name(self, current: str) -> str:
        """Bump semantic minor/patch version: v1.0.0 -> v1.0.1."""
        raw = current.lstrip("v")
        parts = raw.split(".")
        try:
            major, minor, patch = int(parts[0]), int(parts[1]), int(parts[2])
            return f"v{major}.{minor}.{patch + 1}"
        except Exception:
            return f"v1.0.{int(datetime.now(timezone.utc).timestamp()) % 10000}"

    def list_model_versions(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_versions ORDER BY rowid DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Players, Teams, Referees ---

    def save_players(self, players: List[PlayerProfile]) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute("DELETE FROM players")
            conn.executemany(
                """
                INSERT OR REPLACE INTO players
                (player_id, espn_id, name, team, position, ovr, injury_status, play_prob, updated_at, profile_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p.player_id,
                        p.espn_id,
                        p.name,
                        p.team,
                        p.position,
                        p.ovr,
                        p.injury_status,
                        p.play_prob,
                        now,
                        json.dumps(p.to_dict()),
                    )
                    for p in players
                ],
            )

    def load_players(self, team: Optional[str] = None) -> List[PlayerProfile]:
        with self._connect() as conn:
            if team:
                rows = conn.execute("SELECT profile_json FROM players WHERE team = ?", (team,)).fetchall()
            else:
                rows = conn.execute("SELECT profile_json FROM players").fetchall()
            return [PlayerProfile.from_dict(json.loads(r["profile_json"])) for r in rows]

    def save_teams(self, teams: Dict[str, TeamProfile]) -> None:
        now = _utc_now()
        with self._connect() as conn:
            for code, t in teams.items():
                conn.execute(
                    """
                    INSERT OR REPLACE INTO teams
                    (team, name, coach_name, pace, ortg, drtg, off_residual, def_residual, pace_residual, updated_at, profile_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        code,
                        t.name,
                        t.coach.coach_name,
                        t.pace,
                        t.ortg,
                        t.drtg,
                        t.off_residual,
                        t.def_residual,
                        t.pace_residual,
                        now,
                        json.dumps(t.to_dict()),
                    ),
                )

    def load_teams(self) -> Dict[str, TeamProfile]:
        from .models import CoachTactics

        out: Dict[str, TeamProfile] = {}
        with self._connect() as conn:
            rows = conn.execute("SELECT team, profile_json FROM teams").fetchall()
            for r in rows:
                d = json.loads(r["profile_json"])
                coach_d = d.pop("coach", {})
                coach = CoachTactics.from_dict(coach_d)
                valid = {k: v for k, v in d.items() if k in TeamProfile.__dataclass_fields__}
                out[r["team"]] = TeamProfile(coach=coach, **valid)
        return out

    def save_referees(self, referees: Dict[str, RefereeProfile]) -> None:
        now = _utc_now()
        with self._connect() as conn:
            for norm, ref in referees.items():
                conn.execute(
                    """
                    INSERT OR REPLACE INTO referees
                    (norm_name, name, games, foul_rate_mult, fta_rate_mult, pace_mult, home_whistle_bias, style_label, updated_at, profile_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        norm,
                        ref.name,
                        ref.games,
                        ref.foul_rate_mult,
                        ref.fta_rate_mult,
                        ref.pace_mult,
                        ref.home_whistle_bias,
                        ref.style_label,
                        now,
                        json.dumps(ref.to_dict()),
                    ),
                )

    def load_referees(self) -> Dict[str, RefereeProfile]:
        out: Dict[str, RefereeProfile] = {}
        with self._connect() as conn:
            rows = conn.execute("SELECT norm_name, profile_json FROM referees").fetchall()
            for r in rows:
                out[r["norm_name"]] = RefereeProfile.from_dict(json.loads(r["profile_json"]))
        return out

    # --- Predictions & Actual Results ---

    def save_prediction(self, pred: MonteCarloResult, run_type: str = "pregame") -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO predictions
                (game_id, game_date, model_version, run_type, recorded_at,
                 home_team, away_team, home_win_prob, exp_home_score, exp_away_score,
                 exp_margin_home, exp_total, exp_possessions, exp_home_pf, exp_away_pf,
                 exp_home_fta, exp_away_fta, exp_home_3pa, exp_away_3pa,
                 vegas_spread_home, vegas_over_under,
                 open_spread_home, open_over_under, pure_exp_home_score, pure_exp_away_score,
                 result_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pred.game_id,
                    pred.date,
                    pred.model_version,
                    run_type,
                    _utc_now(),
                    pred.home_team,
                    pred.away_team,
                    pred.home_win_prob,
                    pred.exp_home_score,
                    pred.exp_away_score,
                    pred.exp_margin_home,
                    pred.exp_total,
                    pred.exp_possessions,
                    pred.exp_home_pf,
                    pred.exp_away_pf,
                    pred.exp_home_fta,
                    pred.exp_away_fta,
                    pred.exp_home_3pa,
                    pred.exp_away_3pa,
                    pred.vegas_spread_home,
                    pred.vegas_over_under,
                    pred.open_spread_home,
                    pred.open_over_under,
                    pred.pure_exp_home_score,
                    pred.pure_exp_away_score,
                    json.dumps(pred.to_dict()),
                ),
            )

    def get_predictions_by_date(self, game_date: str, run_type: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if run_type:
                rows = conn.execute(
                    "SELECT * FROM predictions WHERE game_date = ? AND run_type = ? ORDER BY recorded_at DESC",
                    (game_date, run_type),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM predictions WHERE game_date = ? ORDER BY recorded_at DESC",
                    (game_date,),
                ).fetchall()
            # Keep latest per game_id
            seen = set()
            out = []
            for r in rows:
                if r["game_id"] not in seen:
                    seen.add(r["game_id"])
                    out.append(dict(r))
            return out

    def get_existing_pregame_prediction(self, game_id: str) -> Optional[Dict[str, Any]]:
        """Return the best existing pre-game prediction dict (preferring records with opening lines)."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT result_json FROM predictions
                WHERE game_id = ? AND run_type = 'pregame'
                ORDER BY (open_spread_home IS NOT NULL) DESC, recorded_at DESC
                LIMIT 1
                """,
                (game_id,),
            ).fetchone()
            return json.loads(row["result_json"]) if row else None

    def has_calibrated_date(self, game_date: str) -> bool:
        """Check whether a calibration run has already been logged for the given game_date."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM calibration_runs WHERE notes LIKE ? OR notes LIKE ? LIMIT 1",
                (f"%({game_date})%", f"%after {game_date}%"),
            ).fetchone()
            return bool(row)

    def save_actual_result(self, actual: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO actual_results
                (game_id, game_date, home_team, away_team, home_score, away_score, home_won,
                 possessions, home_pf, away_pf, home_fta, away_fta, home_3pa, away_3pa,
                 home_tov, away_tov, home_orb, away_orb, officials_json, boxscore_json, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    actual["game_id"],
                    actual["game_date"],
                    actual["home_team"],
                    actual["away_team"],
                    int(actual["home_score"]),
                    int(actual["away_score"]),
                    1 if int(actual["home_score"]) > int(actual["away_score"]) else 0,
                    actual.get("possessions"),
                    actual.get("home_pf"),
                    actual.get("away_pf"),
                    actual.get("home_fta"),
                    actual.get("away_fta"),
                    actual.get("home_3pa"),
                    actual.get("away_3pa"),
                    actual.get("home_tov"),
                    actual.get("away_tov"),
                    actual.get("home_orb"),
                    actual.get("away_orb"),
                    json.dumps(actual.get("officials", [])),
                    json.dumps(actual.get("boxscore", {})),
                    _utc_now(),
                ),
            )

    def get_matched_predictions_and_actuals(
        self,
        run_types: Tuple[str, ...] = ("pregame", "backtest"),
        since_date: Optional[str] = None,
        limit: int = 300,
    ) -> List[Dict[str, Any]]:
        """Join latest prediction per game_id with actual completed game results."""
        placeholders = ",".join("?" for _ in run_types)
        params: List[Any] = list(run_types)
        date_clause = ""
        if since_date:
            date_clause = "AND a.game_date >= ?"
            params.append(since_date)
        params.append(limit)
        sql = f"""
            SELECT p.*,
                   a.home_score AS act_home_score,
                   a.away_score AS act_away_score,
                   a.home_won AS act_home_won,
                   a.possessions AS act_possessions,
                   a.home_pf AS act_home_pf,
                   a.away_pf AS act_away_pf,
                   a.home_fta AS act_home_fta,
                   a.away_fta AS act_away_fta,
                   a.home_3pa AS act_home_3pa,
                   a.away_3pa AS act_away_3pa,
                   a.home_tov AS act_home_tov,
                   a.away_tov AS act_away_tov,
                   a.home_orb AS act_home_orb,
                   a.away_orb AS act_away_orb,
                   a.officials_json AS act_officials_json
            FROM predictions p
            INNER JOIN actual_results a ON p.game_id = a.game_id
            WHERE p.run_type IN ({placeholders}) {date_clause}
            ORDER BY a.game_date DESC, p.recorded_at DESC
            LIMIT ?
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            seen = set()
            matched = []
            for r in rows:
                if r["game_id"] not in seen:
                    seen.add(r["game_id"])
                    matched.append(dict(r))
            return matched

    def log_calibration_run(
        self,
        from_version: str,
        to_version: str,
        games_evaluated: int,
        metrics_before: Dict[str, float],
        bias_summary: Dict[str, Any],
        param_deltas: Dict[str, Any],
        notes: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO calibration_runs
                (ran_at, from_version, to_version, games_evaluated,
                 score_mae_before, margin_mae_before, total_mae_before, win_acc_before, brier_before,
                 bias_summary_json, param_deltas_json, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _utc_now(),
                    from_version,
                    to_version,
                    games_evaluated,
                    metrics_before.get("score_mae"),
                    metrics_before.get("margin_mae"),
                    metrics_before.get("total_mae"),
                    metrics_before.get("win_acc"),
                    metrics_before.get("brier_score"),
                    json.dumps(bias_summary),
                    json.dumps(param_deltas),
                    notes,
                ),
            )

    def get_calibration_history(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM calibration_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_summary_counts(self) -> Dict[str, int]:
        with self._connect() as conn:
            out = {}
            for tbl in ("players", "teams", "referees", "predictions", "actual_results", "model_versions", "calibration_runs"):
                out[tbl] = conn.execute(f"SELECT COUNT(*) AS c FROM {tbl}").fetchone()["c"]
            return out
