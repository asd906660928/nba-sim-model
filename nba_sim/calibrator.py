"""Post-game evaluation, regularized parameter calibration, and walk-forward backtesting engine."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import DEFAULT_CALIBRATION_PARAMS, PARAM_BOUNDS
from .db import SimulationDB
from .fetcher import compute_team_schedule_context, compute_travel_miles
from .ratings import build_all_player_profiles
from .simulator import run_monte_carlo_game
from .tactics import build_referee_crew, build_referee_profiles, build_team_profiles


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def evaluate_matched_games(matched: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute comprehensive accuracy, calibration, and physical process residual diagnostics."""
    if not matched:
        return {"eval_games": 0}

    score_errs = []
    margin_errs = []
    total_errs = []
    win_hits = []
    briers = []

    vegas_margin_errs = []
    vegas_total_errs = []
    vegas_win_hits = []
    open_margin_errs = []
    open_total_errs = []
    open_win_hits = []
    pure_margin_errs = []
    pure_total_errs = []
    ats_open_hits = []
    ou_open_hits = []
    ats_close_hits = []
    ou_close_hits = []

    poss_res = []
    pts_res = []
    home_margin_res = []
    pf_res = []
    fta_res = []
    three_pa_res = []
    tov_res = []
    orb_res = []

    pred_margins = []
    act_margins = []

    for r in matched:
        ph, pa = float(r["exp_home_score"]), float(r["exp_away_score"])
        ah, aa = float(r["act_home_score"]), float(r["act_away_score"])
        pm = ph - pa
        am = ah - aa
        pt = ph + pa
        at = ah + aa
        hwp = float(r["home_win_prob"])
        hw = float(r["act_home_won"])

        score_errs.extend([abs(ph - ah), abs(pa - aa)])
        margin_errs.append(abs(pm - am))
        total_errs.append(abs(pt - at))
        win_hits.append(1.0 if ((hwp >= 0.5 and hw == 1.0) or (hwp < 0.5 and hw == 0.0)) else 0.0)
        briers.append((hwp - hw) ** 2)

        pred_margins.append(pm)
        act_margins.append(am)
        home_margin_res.append(am - pm)
        pts_res.append((at - pt) / 2.0)  # per-team actual - predicted points

        if r.get("pure_exp_home_score") is not None and r.get("pure_exp_away_score") is not None:
            pure_h, pure_a = float(r["pure_exp_home_score"]), float(r["pure_exp_away_score"])
            pure_margin_errs.append(abs((pure_h - pure_a) - am))
            pure_total_errs.append(abs((pure_h + pure_a) - at))

        if r.get("act_possessions") and r.get("exp_possessions"):
            poss_res.append(float(r["act_possessions"]) - float(r["exp_possessions"]))
        if r.get("act_home_pf") is not None and r.get("exp_home_pf") is not None:
            pf_res.append(((r["act_home_pf"] + r["act_away_pf"]) - (r["exp_home_pf"] + r["exp_away_pf"])) / 2.0)
        if r.get("act_home_fta") is not None and r.get("exp_home_fta") is not None:
            fta_res.append(((r["act_home_fta"] + r["act_away_fta"]) - (r["exp_home_fta"] + r["exp_away_fta"])) / 2.0)
        if r.get("act_home_3pa") is not None and r.get("exp_home_3pa") is not None:
            three_pa_res.append(((r["act_home_3pa"] + r["act_away_3pa"]) - (r["exp_home_3pa"] + r["exp_away_3pa"])) / 2.0)
        if r.get("act_home_tov") is not None:
            try:
                rj = json.loads(r["result_json"])
                rep = rj.get("representative_game", {})
                if rep and "home_stats" in rep:
                    etov = 0.5 * (rep["home_stats"]["tov"] + rep["away_stats"]["tov"])
                    atov = 0.5 * (r["act_home_tov"] + r["act_away_tov"])
                    tov_res.append(atov - etov)
                    eorb = 0.5 * (rep["home_stats"]["orb"] + rep["away_stats"]["orb"])
                    aorb = 0.5 * (r["act_home_orb"] + r["act_away_orb"])
                    orb_res.append(aorb - eorb)
            except Exception:
                pass

        # Opening line benchmark + ATS / O-U vs Opening Line
        o_sp = r.get("open_spread_home")
        o_ou = r.get("open_over_under")
        if o_sp is not None:
            om = -float(o_sp)
            open_margin_errs.append(abs(om - am))
            open_win_hits.append(1.0 if ((om >= 0 and hw == 1.0) or (om < 0 and hw == 0.0)) else 0.0)
            # ATS against opening spread (exclude exact pushes)
            if abs(am + float(o_sp)) > 1e-6 and abs(pm - om) >= 0.5:
                pick_home_ats = pm > om
                home_covered = (am + float(o_sp)) > 0
                ats_open_hits.append(1.0 if (pick_home_ats == home_covered) else 0.0)
        if o_ou is not None:
            open_total_errs.append(abs(float(o_ou) - at))
            if abs(at - float(o_ou)) > 1e-6 and abs(pt - float(o_ou)) >= 0.5:
                pick_over = pt > float(o_ou)
                went_over = at > float(o_ou)
                ou_open_hits.append(1.0 if (pick_over == went_over) else 0.0)

        # Closing / current line benchmark + ATS / O-U vs Closing Line
        c_sp = r.get("vegas_spread_home")
        c_ou = r.get("vegas_over_under")
        if c_sp is not None:
            v_margin = -float(c_sp)
            vegas_margin_errs.append(abs(v_margin - am))
            vegas_win_hits.append(1.0 if ((v_margin >= 0 and hw == 1.0) or (v_margin < 0 and hw == 0.0)) else 0.0)
            if abs(am + float(c_sp)) > 1e-6 and abs(pm - v_margin) >= 0.5:
                ats_close_hits.append(1.0 if ((pm > v_margin) == ((am + float(c_sp)) > 0)) else 0.0)
        if c_ou is not None:
            vegas_total_errs.append(abs(float(c_ou) - at))
            if abs(at - float(c_ou)) > 1e-6 and abs(pt - float(c_ou)) >= 0.5:
                ou_close_hits.append(1.0 if ((pt > float(c_ou)) == (at > float(c_ou))) else 0.0)

    # Spread calibration slope (cov / var): 1.0 is perfectly calibrated spread magnitude
    spread_slope = 1.0
    if len(pred_margins) >= 8:
        pm_arr = np.array(pred_margins)
        am_arr = np.array(act_margins)
        var_p = float(np.var(pm_arr))
        if var_p > 4.0:
            spread_slope = float(np.cov(pm_arr, am_arr, ddof=0)[0, 1] / var_p)

    out: Dict[str, Any] = {
        "eval_games": len(matched),
        "score_mae": round(float(np.mean(score_errs)), 3),
        "margin_mae": round(float(np.mean(margin_errs)), 3),
        "total_mae": round(float(np.mean(total_errs)), 3),
        "win_acc": round(float(np.mean(win_hits)), 4),
        "brier_score": round(float(np.mean(briers)), 4),
        "spread_slope": round(spread_slope, 3),
        "bias": {
            "team_pts_bias": round(float(np.mean(pts_res)), 3),
            "home_margin_bias": round(float(np.mean(home_margin_res)), 3),
            "possessions_bias": round(float(np.mean(poss_res)), 3) if poss_res else 0.0,
            "pf_bias": round(float(np.mean(pf_res)), 3) if pf_res else 0.0,
            "fta_bias": round(float(np.mean(fta_res)), 3) if fta_res else 0.0,
            "three_pa_bias": round(float(np.mean(three_pa_res)), 3) if three_pa_res else 0.0,
            "tov_bias": round(float(np.mean(tov_res)), 3) if tov_res else 0.0,
            "orb_bias": round(float(np.mean(orb_res)), 3) if orb_res else 0.0,
        },
    }
    if pure_margin_errs:
        out["pure_basketball"] = {
            "pure_margin_mae": round(float(np.mean(pure_margin_errs)), 3),
            "pure_total_mae": round(float(np.mean(pure_total_errs)), 3),
        }
    if open_margin_errs:
        out["opening_line_benchmark"] = {
            "games_with_open": len(open_margin_errs),
            "open_margin_mae": round(float(np.mean(open_margin_errs)), 3),
            "open_total_mae": round(float(np.mean(open_total_errs)), 3) if open_total_errs else None,
            "open_win_acc": round(float(np.mean(open_win_hits)), 4),
            "model_ats_open_acc": round(float(np.mean(ats_open_hits)), 4) if ats_open_hits else None,
            "model_ats_open_n": len(ats_open_hits),
            "model_ou_open_acc": round(float(np.mean(ou_open_hits)), 4) if ou_open_hits else None,
            "model_ou_open_n": len(ou_open_hits),
        }
    if vegas_margin_errs:
        out["vegas_benchmark"] = {
            "games_with_odds": len(vegas_margin_errs),
            "vegas_margin_mae": round(float(np.mean(vegas_margin_errs)), 3),
            "vegas_total_mae": round(float(np.mean(vegas_total_errs)), 3) if vegas_total_errs else None,
            "vegas_win_acc": round(float(np.mean(vegas_win_hits)), 4),
            "model_ats_close_acc": round(float(np.mean(ats_close_hits)), 4) if ats_close_hits else None,
            "model_ats_close_n": len(ats_close_hits),
            "model_ou_close_acc": round(float(np.mean(ou_close_hits)), 4) if ou_close_hits else None,
            "model_ou_close_n": len(ou_close_hits),
        }
    return out


def calibrate_model_parameters(
    current_params: Dict[str, float],
    current_team_residuals: Dict[str, Dict[str, float]],
    matched_games: List[Dict[str, Any]],
    learning_rate: float = 0.65,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], Dict[str, Any], Dict[str, Any]]:
    """Compute regularized physical parameter updates, optimal opening-line prior weights & team residuals."""
    metrics = evaluate_matched_games(matched_games)
    n = metrics.get("eval_games", 0)
    if n == 0:
        return dict(current_params), dict(current_team_residuals), metrics, {}

    bias = metrics["bias"]
    # Sample-size damping prevents chasing single-night noise while converging fast over 20-80 games
    damp = learning_rate * (n / (n + 14.0))

    new_params = dict(DEFAULT_CALIBRATION_PARAMS)
    new_params.update(current_params)
    deltas: Dict[str, Any] = {}

    def _apply(key: str, raw_delta: float, max_step: float) -> None:
        step = _clip(raw_delta * damp, -max_step, max_step)
        lo, hi = PARAM_BOUNDS[key]
        old_v = new_params[key]
        new_v = round(_clip(old_v + step, lo, hi), 5)
        new_params[key] = new_v
        if abs(new_v - old_v) >= 1e-4:
            deltas[key] = {"old": round(old_v, 5), "new": new_v, "delta": round(new_v - old_v, 5)}

    # 1. Pace calibration (1 possession bias ≈ 1.0% pace multiplier)
    poss_b = bias["possessions_bias"]
    _apply("pace_cal_mult", poss_b / 100.0, max_step=0.045)

    # 2. Scoring efficiency calibration (remove points attributable to pace & FTA bias first!)
    pts_from_pace = poss_b * 1.14
    pts_from_fta = bias["fta_bias"] * 0.78
    net_fg_pts_bias = bias["team_pts_bias"] - pts_from_pace - pts_from_fta
    # ~1.0% FG shift across ~88 FGA (~1.95 pts/make avg) ≈ 1.72 pts/team
    fg_shift = net_fg_pts_bias / 172.0
    _apply("fg2_cal_offset", fg_shift * 0.95, max_step=0.018)
    _apply("fg3_cal_offset", fg_shift * 0.70, max_step=0.014)

    # 3. 3PA volume calibration (league avg ~38 3PA/team)
    _apply("three_rate_mult", bias["three_pa_bias"] / 38.0, max_step=0.045)

    # 4. Foul & Free Throw calibration (weighted blend of PF & FTA residual)
    foul_signal = 0.55 * (bias["pf_bias"] / 20.5) + 0.45 * (bias["fta_bias"] / 23.0)
    _apply("foul_cal_mult", foul_signal, max_step=0.060)

    # 5. Turnover & Offensive Rebound calibration
    if abs(bias["tov_bias"]) > 0.25:
        _apply("tov_cal_mult", bias["tov_bias"] / 14.0, max_step=0.045)
    if abs(bias["orb_bias"]) > 0.25:
        _apply("orb_cal_mult", bias["orb_bias"] / 11.0, max_step=0.050)

    # 6. Home-Court Advantage calibration (1% home FG boost + 1% def boost ≈ 3.4 pts home margin)
    hca_shift = bias["home_margin_bias"] / 340.0
    _apply("home_court_fg_boost", hca_shift * 0.60, max_step=0.006)
    _apply("home_court_def_boost", hca_shift * 0.40, max_step=0.005)

    # 7. Spread slope calibration
    slope = metrics.get("spread_slope", 1.0)
    if n >= 12 and abs(slope - 1.0) > 0.08:
        slope_err = _clip(slope - 1.0, -0.35, 0.35)
        _apply("defense_impact_weight", slope_err * 0.25, max_step=0.08)
        _apply("team_residual_weight", slope_err * 0.22, max_step=0.08)

    # 8. Optimal Bayesian Opening-Line Prior Weight Calibration (OLS projection shrunk toward prior)
    sp_pairs = [
        (float(r["pure_exp_home_score"]) - float(r["pure_exp_away_score"]),
         -float(r["open_spread_home"]),
         float(r["act_home_score"]) - float(r["act_away_score"]))
        for r in matched_games
        if r.get("pure_exp_home_score") is not None and r.get("open_spread_home") is not None
    ]
    if len(sp_pairs) >= 15:
        diffs = np.array([o - p for p, o, _ in sp_pairs])
        resids = np.array([a - p for p, _, a in sp_pairs])
        denom = float(np.dot(diffs, diffs)) + 80.0  # Ridge penalty prevents overreacting on small samples
        if denom > 100.0:
            w_opt_sp = _clip(float(np.dot(resids, diffs) / denom), 0.10, 0.80)
            _apply("market_spread_prior_weight", (w_opt_sp - new_params["market_spread_prior_weight"]) * 0.50, max_step=0.08)

    ou_pairs = [
        (float(r["pure_exp_home_score"]) + float(r["pure_exp_away_score"]),
         float(r["open_over_under"]),
         float(r["act_home_score"]) + float(r["act_away_score"]))
        for r in matched_games
        if r.get("pure_exp_home_score") is not None and r.get("open_over_under") is not None
    ]
    if len(ou_pairs) >= 15:
        diffs_t = np.array([o - p for p, o, _ in ou_pairs])
        resids_t = np.array([a - p for p, _, a in ou_pairs])
        denom_t = float(np.dot(diffs_t, diffs_t)) + 120.0
        if denom_t > 140.0:
            w_opt_ou = _clip(float(np.dot(resids_t, diffs_t) / denom_t), 0.10, 0.80)
            _apply("market_total_prior_weight", (w_opt_ou - new_params["market_total_prior_weight"]) * 0.50, max_step=0.08)

    # 9. Per-Team Residual Off/Def/Pace EWMA Correction (with L2 decay toward 0)
    new_team_res: Dict[str, Dict[str, float]] = {}
    for code, vals in current_team_residuals.items():
        # Mild L2 decay each calibration cycle so stale residuals fade automatically
        new_team_res[code] = {
            "off_residual": vals.get("off_residual", 0.0) * 0.88,
            "def_residual": vals.get("def_residual", 0.0) * 0.88,
            "pace_residual": vals.get("pace_residual", 0.0) * 0.88,
        }

    team_errs: Dict[str, Dict[str, List[float]]] = {}
    for r in matched_games:
        ht, at = r["home_team"], r["away_team"]
        h_off_err = float(r["act_home_score"]) - float(r["exp_home_score"])
        a_off_err = float(r["act_away_score"]) - float(r["exp_away_score"])
        p_err = (
            float(r["act_possessions"]) - float(r["exp_possessions"])
            if (r.get("act_possessions") and r.get("exp_possessions"))
            else 0.0
        )
        team_errs.setdefault(ht, {"off": [], "def": [], "pace": []})
        team_errs.setdefault(at, {"off": [], "def": [], "pace": []})
        team_errs[ht]["off"].append(h_off_err)
        team_errs[ht]["def"].append(a_off_err)  # positive => opponent scored more than expected (worse D)
        team_errs[ht]["pace"].append(p_err)
        team_errs[at]["off"].append(a_off_err)
        team_errs[at]["def"].append(h_off_err)
        team_errs[at]["pace"].append(p_err)

    for code, errs in team_errs.items():
        g_cnt = len(errs["off"])
        if g_cnt == 0:
            continue
        w_t = g_cnt / (g_cnt + 10.0)
        mean_off_pts = float(np.mean(errs["off"])) - bias["team_pts_bias"]
        mean_def_pts = float(np.mean(errs["def"])) - bias["team_pts_bias"]
        mean_pace_err = float(np.mean(errs["pace"])) - bias["possessions_bias"]

        cur = new_team_res.setdefault(code, {"off_residual": 0.0, "def_residual": 0.0, "pace_residual": 0.0})
        # 1% FG shift ≈ 1.75 pts -> scale conservatively
        cur["off_residual"] = round(_clip(cur["off_residual"] + w_t * (mean_off_pts / 340.0), -0.022, 0.022), 5)
        cur["def_residual"] = round(_clip(cur["def_residual"] + w_t * (mean_def_pts / 340.0), -0.022, 0.022), 5)
        cur["pace_residual"] = round(_clip(cur["pace_residual"] + w_t * (mean_pace_err * 0.35), -3.5, 3.5), 3)

    return new_params, new_team_res, metrics, deltas


def run_walk_forward_backtest(
    db: SimulationDB,
    teams_meta: Dict[str, Dict[str, Any]],
    completed_games: List[Dict[str, Any]],
    days: int = 10,
    n_sims: int = 80,
    calibrate_daily: bool = True,
    use_market_prior: bool = True,
) -> Dict[str, Any]:
    """Chronological day-by-day walk-forward backtest with ZERO data leakage + daily calibration iterations.

    For each historical day D in the last `days` game days:
    1. Rebuilds all player ratings, team tactics, and referee profiles strictly from games BEFORE D.
    2. Simulates all games on day D using the current model version (+ opening spread/total prior if enabled).
    3. Records actual game results for day D into `actual_results`.
    4. Evaluates day D & rolling window, updates calibration parameters into a new model version!
    """
    unique_dates = sorted({g["game_date"] for g in completed_games})
    if len(unique_dates) < 3:
        return {"error": "Not enough completed dates for backtesting"}

    test_dates = unique_dates[-days:]
    daily_logs: List[Dict[str, Any]] = []
    all_matched_rolling: List[Dict[str, Any]] = []

    version, params, team_residuals = db.get_latest_model_version()

    for day_idx, game_date in enumerate(test_dates, start=1):
        day_games = [g for g in completed_games if g["game_date"] == game_date]
        if not day_games:
            continue

        # 1. Build strictly pre-game state (as_of_date = game_date -> ZERO lookahead!)
        players = build_all_player_profiles(
            teams_meta, completed_games, as_of_date=game_date, apply_injuries=False
        )
        players_by_team: Dict[str, List[Any]] = {}
        for p in players:
            players_by_team.setdefault(p.team, []).append(p)

        teams = build_team_profiles(
            teams_meta, completed_games, team_residuals=team_residuals, as_of_date=game_date
        )
        sched_ctx = compute_team_schedule_context(completed_games, target_date=game_date)
        ref_db = build_referee_profiles(completed_games, as_of_date=game_date)

        day_matched_rows: List[Dict[str, Any]] = []

        for g in day_games:
            ht, at = g["home_team"], g["away_team"]
            if ht not in teams or at not in teams:
                continue
            h_team = teams[ht]
            a_team = teams[at]

            # Apply rest, travel & L10 momentum
            h_ctx = sched_ctx.get(ht, {})
            a_ctx = sched_ctx.get(at, {})
            h_team.rest_days = h_ctx.get("rest_days", 1)
            h_team.games_in_last_4 = h_ctx.get("games_in_last_4", 2)
            h_team.recent_net_rtg_l10 = h_ctx.get("recent_net_rtg_l10", 0.0)
            h_team.is_home = True
            a_team.rest_days = a_ctx.get("rest_days", 1)
            a_team.games_in_last_4 = a_ctx.get("games_in_last_4", 2)
            a_team.recent_net_rtg_l10 = a_ctx.get("recent_net_rtg_l10", 0.0)
            a_team.travel_miles = compute_travel_miles(a_ctx.get("last_venue", at), ht)
            a_team.is_home = False

            # Pre-game known active roster & starters (analogous to 30-min pre-tipoff confirmed lineups)
            h_active = {pb["espn_id"] for pb in g["player_box"] if pb["team"] == ht}
            a_active = {pb["espn_id"] for pb in g["player_box"] if pb["team"] == at}
            h_starters = [pb["espn_id"] for pb in g["player_box"] if pb["team"] == ht and pb["starter"]]
            a_starters = [pb["espn_id"] for pb in g["player_box"] if pb["team"] == at and pb["starter"]]

            crew = build_referee_crew(g.get("officials", []), ref_db, is_official=bool(g.get("officials")))

            mc = run_monte_carlo_game(
                game_id=g["game_id"],
                game_date=game_date,
                home_team=h_team,
                away_team=a_team,
                home_roster=players_by_team.get(ht, []),
                away_roster=players_by_team.get(at, []),
                ref_crew=crew,
                params=params,
                model_version=version,
                n_sims=n_sims,
                base_seed=int(g["game_id"][-6:]) if g["game_id"][-6:].isdigit() else 42,
                vegas_spread_home=g.get("vegas_spread_home"),
                vegas_over_under=g.get("vegas_over_under"),
                open_spread_home=g.get("open_spread_home"),
                open_over_under=g.get("open_over_under"),
                open_moneyline_home=g.get("open_moneyline_home"),
                open_moneyline_away=g.get("open_moneyline_away"),
                moneyline_home=g.get("moneyline_home"),
                moneyline_away=g.get("moneyline_away"),
                sportsbook_provider=g.get("sportsbook_provider", "DraftKings"),
                use_market_prior=use_market_prior,
                forced_home_starters=h_starters if len(h_starters) == 5 else None,
                forced_away_starters=a_starters if len(a_starters) == 5 else None,
                forced_home_active=h_active if len(h_active) >= 7 else None,
                forced_away_active=a_active if len(a_active) >= 7 else None,
                include_pbp=False,
            )
            db.save_prediction(mc, run_type="backtest")

            # Record actual result
            tb = g["team_box"]
            actual_rec = {
                "game_id": g["game_id"],
                "game_date": game_date,
                "home_team": ht,
                "away_team": at,
                "home_score": g["home_score"],
                "away_score": g["away_score"],
                "possessions": g["possessions"],
                "home_pf": tb[ht]["pf"],
                "away_pf": tb[at]["pf"],
                "home_fta": tb[ht]["fta"],
                "away_fta": tb[at]["fta"],
                "home_3pa": tb[ht]["fg3a"],
                "away_3pa": tb[at]["fg3a"],
                "home_tov": tb[ht]["tov"],
                "away_tov": tb[at]["tov"],
                "home_orb": tb[ht]["orb"],
                "away_orb": tb[at]["orb"],
                "officials": g.get("officials", []),
                "boxscore": {"home": tb[ht], "away": tb[at]},
            }
            db.save_actual_result(actual_rec)

            matched_row = {
                "game_id": g["game_id"],
                "game_date": game_date,
                "home_team": ht,
                "away_team": at,
                "home_win_prob": mc.home_win_prob,
                "exp_home_score": mc.exp_home_score,
                "exp_away_score": mc.exp_away_score,
                "pure_exp_home_score": mc.pure_exp_home_score,
                "pure_exp_away_score": mc.pure_exp_away_score,
                "exp_possessions": mc.exp_possessions,
                "exp_home_pf": mc.exp_home_pf,
                "exp_away_pf": mc.exp_away_pf,
                "exp_home_fta": mc.exp_home_fta,
                "exp_away_fta": mc.exp_away_fta,
                "exp_home_3pa": mc.exp_home_3pa,
                "exp_away_3pa": mc.exp_away_3pa,
                "open_spread_home": mc.open_spread_home,
                "open_over_under": mc.open_over_under,
                "vegas_spread_home": mc.vegas_spread_home,
                "vegas_over_under": mc.vegas_over_under,
                "result_json": json.dumps(mc.to_dict()),
                "act_home_score": g["home_score"],
                "act_away_score": g["away_score"],
                "act_home_won": 1 if g["home_score"] > g["away_score"] else 0,
                "act_possessions": g["possessions"],
                "act_home_pf": tb[ht]["pf"],
                "act_away_pf": tb[at]["pf"],
                "act_home_fta": tb[ht]["fta"],
                "act_away_fta": tb[at]["fta"],
                "act_home_3pa": tb[ht]["fg3a"],
                "act_away_3pa": tb[at]["fg3a"],
                "act_home_tov": tb[ht]["tov"],
                "act_away_tov": tb[at]["tov"],
                "act_home_orb": tb[ht]["orb"],
                "act_away_orb": tb[at]["orb"],
            }
            day_matched_rows.append(matched_row)
            all_matched_rolling.append(matched_row)

        day_eval = evaluate_matched_games(day_matched_rows)
        roll_window = all_matched_rolling[-60:]

        # Daily calibration iteration after day D's games finish!
        param_deltas = {}
        next_ver = version
        if calibrate_daily and day_matched_rows:
            new_params, new_res, roll_metrics, param_deltas = calibrate_model_parameters(
                params, team_residuals, roll_window, learning_rate=0.55
            )
            next_ver = db.next_version_name(version)
            db.save_model_version(
                version=next_ver,
                params=new_params,
                team_residuals=new_res,
                notes=f"Walk-forward calibration after {game_date} ({len(day_matched_rows)} games; rolling={len(roll_window)})",
                metrics=roll_metrics,
            )
            db.log_calibration_run(
                from_version=version,
                to_version=next_ver,
                games_evaluated=len(day_matched_rows),
                metrics_before=day_eval,
                bias_summary=day_eval.get("bias", {}),
                param_deltas=param_deltas,
                notes=f"Backtest daily update after {game_date}",
            )
            version, params, team_residuals = next_ver, new_params, new_res

        daily_logs.append({
            "date": game_date,
            "games": len(day_matched_rows),
            "version_used": version if not calibrate_daily else daily_logs[-1]["version_after"] if daily_logs else "v1.0.0",
            "version_after": next_ver,
            "day_metrics": day_eval,
            "param_deltas": param_deltas,
        })

    overall = evaluate_matched_games(all_matched_rolling)
    # Compare first half vs second half of walk-forward backtest to verify calibration convergence
    mid = len(all_matched_rolling) // 2
    first_half = evaluate_matched_games(all_matched_rolling[:mid]) if mid >= 5 else {}
    second_half = evaluate_matched_games(all_matched_rolling[mid:]) if mid >= 5 else {}

    return {
        "dates": test_dates,
        "final_version": version,
        "final_params": params,
        "overall": overall,
        "first_half": first_half,
        "second_half": second_half,
        "daily_logs": daily_logs,
    }
