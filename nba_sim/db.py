"""SQLite persistence layer for players, teams, referees, daily predictions, actuals, and calibration history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import DB_PATH, DEFAULT_CALIBRATION_PARAMS, LEDGER_DIR, PARAM_BOUNDS, sanitize_calibrated_params
from .models import MonteCarloResult, PlayerProfile, RefereeProfile, TeamProfile


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SimulationDB:
    """Manages all persistent state for the NBA simulation & self-calibration loop."""

    def __init__(self, db_path: Path | str = DB_PATH, auto_import_ledger: bool = False):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        existed = self.db_path.exists()
        self._init_schema()
        if auto_import_ledger and not existed and Path(LEDGER_DIR).exists():
            self.import_ledger(LEDGER_DIR)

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
                    source TEXT NOT NULL DEFAULT 'live',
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
            # Safe schema migrations for existing databases
            existing_pred_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()
            }
            for col in ("open_spread_home", "open_over_under", "pure_exp_home_score", "pure_exp_away_score"):
                if col not in existing_pred_cols:
                    conn.execute(f"ALTER TABLE predictions ADD COLUMN {col} REAL")

            existing_ver_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(model_versions)").fetchall()
            }
            if "source" not in existing_ver_cols:
                conn.execute("ALTER TABLE model_versions ADD COLUMN source TEXT NOT NULL DEFAULT 'live'")
                conn.execute(
                    "UPDATE model_versions SET source = 'backtest' WHERE notes LIKE 'Walk-forward%'"
                )

            # Ensure initial v1.0.0 exists
            cur = conn.execute("SELECT COUNT(*) AS c FROM model_versions")
            if cur.fetchone()["c"] == 0:
                conn.execute(
                    """
                    INSERT INTO model_versions (version, source, created_at, params_json, team_residuals_json, notes)
                    VALUES (?, 'live', ?, ?, ?, ?)
                    """,
                    (
                        "v1.0.0",
                        _utc_now(),
                        json.dumps(DEFAULT_CALIBRATION_PARAMS, sort_keys=True),
                        "{}",
                        "Initial 10-param physical baseline (market weights reset to 0.35)",
                    ),
                )

    # --- Model Versions & Calibration Parameters ---

    def get_latest_model_version(self, source: str = "live") -> Tuple[str, Dict[str, float], Dict[str, Dict[str, float]]]:
        """Return (version, params_dict, team_residuals_dict) strictly for the given source ('live' or 'backtest')."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT version, params_json, team_residuals_json FROM model_versions
                WHERE source = ?
                ORDER BY rowid DESC LIMIT 1
                """,
                (source,),
            ).fetchone()
            if not row:
                return "v1.0.0", dict(DEFAULT_CALIBRATION_PARAMS), {}
            raw_params = json.loads(row["params_json"])
            params = sanitize_calibrated_params(raw_params)
            residuals = json.loads(row["team_residuals_json"] or "{}")
            return row["version"], params, residuals

    def save_model_version(
        self,
        version: str,
        params: Dict[str, float],
        team_residuals: Dict[str, Dict[str, float]],
        notes: str = "",
        metrics: Optional[Dict[str, Any]] = None,
        source: str = "live",
    ) -> None:
        m = metrics or {}
        clean_params = sanitize_calibrated_params(params)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO model_versions
                (version, source, created_at, params_json, team_residuals_json, notes,
                 eval_games, score_mae, margin_mae, total_mae, win_acc, brier_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version,
                    source,
                    _utc_now(),
                    json.dumps(clean_params, sort_keys=True),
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
        """Bump semantic patch version: v1.0.0 -> v1.0.1."""
        raw = current.lstrip("v")
        parts = raw.split(".")
        try:
            major, minor, patch = int(parts[0]), int(parts[1]), int(parts[2])
            return f"v{major}.{minor}.{patch + 1}"
        except Exception:
            return f"v1.0.{int(datetime.now(timezone.utc).timestamp()) % 10000}"

    def list_model_versions(self, limit: int = 20, source: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if source:
                rows = conn.execute(
                    "SELECT * FROM model_versions WHERE source = ? ORDER BY rowid DESC LIMIT ?",
                    (source, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM model_versions ORDER BY rowid DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]

    def get_boundary_alerts(self, threshold_frac: float = 0.05, streak_days: int = 5) -> List[Dict[str, Any]]:
        """Flag any calibrated parameter within 5% of either bound for `streak_days` consecutive live versions."""
        rows = self.list_model_versions(limit=streak_days, source="live")
        if len(rows) < streak_days:
            return []
        alerts: List[Dict[str, Any]] = []
        param_history = [sanitize_calibrated_params(json.loads(r["params_json"])) for r in rows]
        for k, (lo, hi) in PARAM_BOUNDS.items():
            span = max(1e-9, hi - lo)
            margin = threshold_frac * span
            near_lo = all((ph[k] - lo) <= margin for ph in param_history)
            near_hi = all((hi - ph[k]) <= margin for ph in param_history)
            if near_lo or near_hi:
                alerts.append({
                    "param": k,
                    "value": param_history[0][k],
                    "bound": lo if near_lo else hi,
                    "side": "lower" if near_lo else "upper",
                    "streak": streak_days,
                })
        return alerts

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
        version_prefix: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Join latest prediction per game_id with actual completed game results."""
        placeholders = ",".join("?" for _ in run_types)
        params: List[Any] = list(run_types)
        extra_clauses = []
        if since_date:
            extra_clauses.append("AND a.game_date >= ?")
            params.append(since_date)
        if version_prefix:
            extra_clauses.append("AND p.model_version LIKE ?")
            params.append(f"{version_prefix}%")
        extra_sql = " ".join(extra_clauses)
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
            WHERE p.run_type IN ({placeholders}) {extra_sql}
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

    # --- Scheduler Queries (P0 #6) ---

    def get_last_refresh_times(self, game_date: str) -> Dict[str, str]:
        """Return {game_id: latest_recorded_at_utc} for pregame predictions on `game_date`."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT game_id, MAX(recorded_at) AS last_at
                FROM predictions
                WHERE game_date = ? AND run_type = 'pregame'
                GROUP BY game_id
                """,
                (game_date,),
            ).fetchall()
            return {r["game_id"]: r["last_at"] for r in rows}

    def has_main_pregame_done(self, game_date: str, expected_game_ids: Optional[List[str]] = None) -> bool:
        """True if all expected scheduled games on `game_date` already have at least one pregame record."""
        last_map = self.get_last_refresh_times(game_date)
        if not last_map:
            return False
        if expected_game_ids is None:
            return True
        return all(gid in last_map for gid in expected_game_ids)

    # --- Text Ledger Export / Import (P0 #5: keep binary SQLite out of Git) ---

    def export_ledger(self, ledger_dir: Path | str = LEDGER_DIR) -> Dict[str, int]:
        """Export model_versions, calibration_runs, predictions, and actual_results as compact text JSON/JSONL."""
        ldir = Path(ledger_dir)
        pred_dir = ldir / "predictions"
        act_dir = ldir / "actuals"
        pred_dir.mkdir(parents=True, exist_ok=True)
        act_dir.mkdir(parents=True, exist_ok=True)

        counts: Dict[str, int] = {"model_versions": 0, "calibration_runs": 0, "prediction_dates": 0, "actual_dates": 0}
        with self._connect() as conn:
            # 1. model_versions.jsonl (sorted deterministically by rowid)
            mrows = conn.execute("SELECT * FROM model_versions ORDER BY rowid ASC").fetchall()
            mv_lines = []
            for r in mrows:
                mv_lines.append(json.dumps(dict(r), ensure_ascii=False, sort_keys=True))
            (ldir / "model_versions.jsonl").write_text("\n".join(mv_lines) + ("\n" if mv_lines else ""), encoding="utf-8")
            counts["model_versions"] = len(mv_lines)

            # 2. calibration_runs.jsonl
            crows = conn.execute("SELECT * FROM calibration_runs ORDER BY id ASC").fetchall()
            cal_lines = [json.dumps(dict(r), ensure_ascii=False, sort_keys=True) for r in crows]
            (ldir / "calibration_runs.jsonl").write_text("\n".join(cal_lines) + ("\n" if cal_lines else ""), encoding="utf-8")
            counts["calibration_runs"] = len(cal_lines)

            # 3. predictions/YYYY-MM-DD.json (strip bulky PBP/boxscore from ledger to keep repo tiny)
            prows = conn.execute(
                "SELECT * FROM predictions ORDER BY game_date ASC, game_id ASC, model_version ASC, run_type ASC"
            ).fetchall()
            by_date: Dict[str, List[Dict[str, Any]]] = {}
            for r in prows:
                d = dict(r)
                try:
                    rj = json.loads(d.get("result_json") or "{}")
                    rj.pop("representative_game", None)
                    rj.pop("player_projections", None)
                    d["result_json"] = json.dumps(rj, ensure_ascii=False, sort_keys=True)
                except Exception:
                    pass
                by_date.setdefault(d["game_date"], []).append(d)
            for dt, items in by_date.items():
                (pred_dir / f"{dt}.json").write_text(
                    json.dumps(items, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8"
                )
            counts["prediction_dates"] = len(by_date)

            # 4. actuals/YYYY-MM-DD.json
            arows = conn.execute("SELECT * FROM actual_results ORDER BY game_date ASC, game_id ASC").fetchall()
            act_by_date: Dict[str, List[Dict[str, Any]]] = {}
            for r in arows:
                d = dict(r)
                act_by_date.setdefault(d["game_date"], []).append(d)
            for dt, items in act_by_date.items():
                (act_dir / f"{dt}.json").write_text(
                    json.dumps(items, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8"
                )
            counts["actual_dates"] = len(act_by_date)
        return counts

    def import_ledger(self, ledger_dir: Path | str = LEDGER_DIR) -> Dict[str, int]:
        """Rebuild SQLite tables idempotently from compact JSON/JSONL files under `ledger_dir`."""
        ldir = Path(ledger_dir)
        counts: Dict[str, int] = {"model_versions": 0, "calibration_runs": 0, "predictions": 0, "actual_results": 0}
        if not ldir.exists():
            return counts

        with self._connect() as conn:
            mv_path = ldir / "model_versions.jsonl"
            if mv_path.exists():
                rows = [json.loads(ln) for ln in mv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if rows:
                    conn.execute("DELETE FROM model_versions")
                    for r in rows:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO model_versions
                            (version, source, created_at, params_json, team_residuals_json, notes,
                             eval_games, score_mae, margin_mae, total_mae, win_acc, brier_score)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                r["version"], r.get("source", "live"), r["created_at"], r["params_json"],
                                r.get("team_residuals_json", "{}"), r.get("notes", ""),
                                int(r.get("eval_games", 0)), r.get("score_mae"), r.get("margin_mae"),
                                r.get("total_mae"), r.get("win_acc"), r.get("brier_score"),
                            ),
                        )
                    counts["model_versions"] = len(rows)

            cal_path = ldir / "calibration_runs.jsonl"
            if cal_path.exists():
                rows = [json.loads(ln) for ln in cal_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if rows:
                    conn.execute("DELETE FROM calibration_runs")
                    for r in rows:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO calibration_runs
                            (id, ran_at, from_version, to_version, games_evaluated,
                             score_mae_before, margin_mae_before, total_mae_before, win_acc_before, brier_before,
                             bias_summary_json, param_deltas_json, notes)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                r.get("id"), r["ran_at"], r["from_version"], r["to_version"], int(r["games_evaluated"]),
                                r.get("score_mae_before"), r.get("margin_mae_before"), r.get("total_mae_before"),
                                r.get("win_acc_before"), r.get("brier_before"),
                                r.get("bias_summary_json", "{}"), r.get("param_deltas_json", "{}"), r.get("notes", ""),
                            ),
                        )
                    counts["calibration_runs"] = len(rows)

            pred_dir = ldir / "predictions"
            if pred_dir.exists():
                for fp in sorted(pred_dir.glob("*.json")):
                    items = json.loads(fp.read_text(encoding="utf-8"))
                    for r in items:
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
                                r["game_id"], r["game_date"], r["model_version"], r.get("run_type", "pregame"),
                                r["recorded_at"], r["home_team"], r["away_team"], r["home_win_prob"],
                                r["exp_home_score"], r["exp_away_score"], r["exp_margin_home"], r["exp_total"],
                                r.get("exp_possessions"), r.get("exp_home_pf"), r.get("exp_away_pf"),
                                r.get("exp_home_fta"), r.get("exp_away_fta"), r.get("exp_home_3pa"), r.get("exp_away_3pa"),
                                r.get("vegas_spread_home"), r.get("vegas_over_under"),
                                r.get("open_spread_home"), r.get("open_over_under"),
                                r.get("pure_exp_home_score"), r.get("pure_exp_away_score"),
                                r.get("result_json", "{}"),
                            ),
                        )
                        counts["predictions"] += 1

            act_dir = ldir / "actuals"
            if act_dir.exists():
                for fp in sorted(act_dir.glob("*.json")):
                    items = json.loads(fp.read_text(encoding="utf-8"))
                    for r in items:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO actual_results
                            (game_id, game_date, home_team, away_team, home_score, away_score, home_won,
                             possessions, home_pf, away_pf, home_fta, away_fta, home_3pa, away_3pa,
                             home_tov, away_tov, home_orb, away_orb, officials_json, boxscore_json, recorded_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                r["game_id"], r["game_date"], r["home_team"], r["away_team"],
                                int(r["home_score"]), int(r["away_score"]), int(r["home_won"]),
                                r.get("possessions"), r.get("home_pf"), r.get("away_pf"),
                                r.get("home_fta"), r.get("away_fta"), r.get("home_3pa"), r.get("away_3pa"),
                                r.get("home_tov"), r.get("away_tov"), r.get("home_orb"), r.get("away_orb"),
                                r.get("officials_json", "[]"), r.get("boxscore_json", "{}"), r["recorded_at"],
                            ),
                        )
                        counts["actual_results"] += 1
        return counts

