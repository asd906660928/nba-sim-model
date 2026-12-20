"""Post-game evaluation, unbiased pure-model calibration, statistical inference & isolated backtesting."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import DEFAULT_CALIBRATION_PARAMS, PARAM_BOUNDS, sanitize_calibrated_params
from .db import SimulationDB
from .fetcher import compute_team_schedule_context, compute_travel_miles
from .ratings import build_all_player_profiles
from .simulator import run_monte_carlo_game
from .tactics import (
    build_referee_crew,
    build_referee_profiles,
    build_referee_profiles_legacy,
    build_team_profiles,
    compute_league_baselines,
)

BREAKEVEN_110 = round(110.0 / 210.0, 4)  # 0.5238 (standard -110 vig)
MIN_RELIABLE_SAMPLE = 300


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def wilson_ci_95(hits: int, n: int) -> Tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def rate_summary(hits: int, n: int, include_breakeven: bool = False) -> Dict[str, Any]:
    """Format hit rate with sample count, 95% Wilson CI, optional -110 breakeven, and sample caveat."""
    if n <= 0:
        return {"hits": 0, "n": 0, "acc": None, "ci95": None, "sample_note": "样本太小，不能说明有优势"}
    lo, hi = wilson_ci_95(hits, n)
    out: Dict[str, Any] = {
        "hits": int(hits),
        "n": int(n),
        "acc": round(hits / n, 4),
        "ci95": [lo, hi],
        "sample_note": "样本太小，不能说明有优势" if n < MIN_RELIABLE_SAMPLE else "样本量充足",
    }
    if include_breakeven:
        out["breakeven_110"] = BREAKEVEN_110
    return out


def paired_bootstrap_pvalue(err_a: List[float], err_b: List[float], n_boot: int = 2000, seed: int = 42) -> Optional[float]:
    """Two-sided paired bootstrap p-value testing H0: mean(err_a - err_b) == 0."""
    if len(err_a) < 8 or len(err_a) != len(err_b):
        return None
    diffs = np.asarray(err_a, dtype=np.float64) - np.asarray(err_b, dtype=np.float64)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    obs = float(np.mean(diffs))
    centered = diffs - obs
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(centered[idx], axis=1)
    p = float(np.mean(np.abs(boot_means) >= abs(obs)))
    return round(p, 4)


def evaluate_matched_games(matched: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute rigorous accuracy, Wilson CIs, pure-vs-close bootstrap tests, and line-movement metrics."""
    if not matched:
        return {"eval_games": 0}

    score_errs, margin_errs, total_errs, briers = [], [], [], []
    win_hits = 0

    vegas_margin_errs, vegas_total_errs = [], []
    vegas_win_hits, vegas_win_n = 0, 0
    open_margin_errs, open_total_errs = [], []
    open_win_hits, open_win_n = 0, 0

    pure_margin_errs, pure_total_errs, pure_briers = [], [], []
    pure_win_hits, pure_win_n = 0, 0
    pure_vs_close_m_a, pure_vs_close_m_b = [], []
    pure_vs_close_t_a, pure_vs_close_t_b = [], []

    ats_open_hits, ats_open_n = 0, 0
    ou_open_hits, ou_open_n = 0, 0
    ats_close_hits, ats_close_n = 0, 0
    ou_close_hits, ou_close_n = 0, 0

    move_sp_hits, move_sp_n = 0, 0
    move_ou_hits, move_ou_n = 0, 0

    # Pure-model physical residuals (used strictly for unbiased calibration!)
    poss_res, pts_res, home_margin_res = [], [], []
    pf_res, fta_res, three_pa_res, tov_res, orb_res = [], [], [], [], []
    # Also keep fused residuals for diagnostics
    fused_pts_res = []
    pred_margins, act_margins = [], []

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
        win_hits += 1 if ((hwp >= 0.5 and hw == 1.0) or (hwp < 0.5 and hw == 0.0)) else 0
        briers.append((hwp - hw) ** 2)
        fused_pts_res.append((at - pt) / 2.0)

        pred_margins.append(pm)
        act_margins.append(am)

        # Parse extended result_json if present for pure ensemble process stats
        rj: Dict[str, Any] = {}
        try:
            rj = json.loads(r.get("result_json") or "{}")
        except Exception:
            pass

        has_pure = (r.get("pure_exp_home_score") is not None and r.get("pure_exp_away_score") is not None)
        if has_pure:
            pure_h, pure_a = float(r["pure_exp_home_score"]), float(r["pure_exp_away_score"])
            pure_m = pure_h - pure_a
            pure_t = pure_h + pure_a
            pure_margin_errs.append(abs(pure_m - am))
            pure_total_errs.append(abs(pure_t - at))
            pure_win_n += 1
            pure_win_hits += 1 if ((pure_m >= 0 and hw == 1.0) or (pure_m < 0 and hw == 0.0)) else 0
            pwp = rj.get("pure_home_win_prob")
            if pwp is not None:
                pure_briers.append((float(pwp) - hw) ** 2)
            # Unbiased physical residuals computed against PURE model!
            pts_res.append((at - pure_t) / 2.0)
            home_margin_res.append(am - pure_m)
        else:
            pure_m = pm
            pure_t = pt
            pts_res.append((at - pt) / 2.0)
            home_margin_res.append(am - pm)

        # Pure process residuals (fallback to fused ensemble means only on legacy rows without pure_exp_*)
        e_poss = rj.get("pure_exp_possessions") or r.get("exp_possessions")
        if r.get("act_possessions") and e_poss:
            poss_res.append(float(r["act_possessions"]) - float(e_poss))

        e_hpf = rj.get("pure_exp_home_pf") if rj.get("pure_exp_home_pf") is not None else r.get("exp_home_pf")
        e_apf = rj.get("pure_exp_away_pf") if rj.get("pure_exp_away_pf") is not None else r.get("exp_away_pf")
        if r.get("act_home_pf") is not None and e_hpf is not None and e_apf is not None:
            pf_res.append(((r["act_home_pf"] + r["act_away_pf"]) - (float(e_hpf) + float(e_apf))) / 2.0)

        e_hfta = rj.get("pure_exp_home_fta") if rj.get("pure_exp_home_fta") is not None else r.get("exp_home_fta")
        e_afta = rj.get("pure_exp_away_fta") if rj.get("pure_exp_away_fta") is not None else r.get("exp_away_fta")
        if r.get("act_home_fta") is not None and e_hfta is not None and e_afta is not None:
            fta_res.append(((r["act_home_fta"] + r["act_away_fta"]) - (float(e_hfta) + float(e_afta))) / 2.0)

        e_h3 = rj.get("pure_exp_home_3pa") if rj.get("pure_exp_home_3pa") is not None else r.get("exp_home_3pa")
        e_a3 = rj.get("pure_exp_away_3pa") if rj.get("pure_exp_away_3pa") is not None else r.get("exp_away_3pa")
        if r.get("act_home_3pa") is not None and e_h3 is not None and e_a3 is not None:
            three_pa_res.append(((r["act_home_3pa"] + r["act_away_3pa"]) - (float(e_h3) + float(e_a3))) / 2.0)

        # Ensemble expected TOV/ORB (NO noisy single representative_game!)
        e_htov = rj.get("pure_exp_home_tov") if rj.get("pure_exp_home_tov") is not None else rj.get("exp_home_tov")
        e_atov = rj.get("pure_exp_away_tov") if rj.get("pure_exp_away_tov") is not None else rj.get("exp_away_tov")
        if r.get("act_home_tov") is not None and e_htov is not None and e_atov is not None:
            tov_res.append(((r["act_home_tov"] + r["act_away_tov"]) - (float(e_htov) + float(e_atov))) / 2.0)

        e_horb = rj.get("pure_exp_home_orb") if rj.get("pure_exp_home_orb") is not None else rj.get("exp_home_orb")
        e_aorb = rj.get("pure_exp_away_orb") if rj.get("pure_exp_away_orb") is not None else rj.get("exp_away_orb")
        if r.get("act_home_orb") is not None and e_horb is not None and e_aorb is not None:
            orb_res.append(((r["act_home_orb"] + r["act_away_orb"]) - (float(e_horb) + float(e_aorb))) / 2.0)

        # Opening line benchmark (fused vs open)
        o_sp = r.get("open_spread_home")
        o_ou = r.get("open_over_under")
        if o_sp is not None:
            om = -float(o_sp)
            open_margin_errs.append(abs(om - am))
            open_win_n += 1
            open_win_hits += 1 if ((om >= 0 and hw == 1.0) or (om < 0 and hw == 0.0)) else 0
            if abs(am + float(o_sp)) > 1e-6 and abs(pm - om) >= 0.5:
                ats_open_n += 1
                ats_open_hits += 1 if ((pm > om) == ((am + float(o_sp)) > 0)) else 0
        if o_ou is not None:
            open_total_errs.append(abs(float(o_ou) - at))
            if abs(at - float(o_ou)) > 1e-6 and abs(pt - float(o_ou)) >= 0.5:
                ou_open_n += 1
                ou_open_hits += 1 if ((pt > float(o_ou)) == (at > float(o_ou))) else 0

        # Closing line benchmark (strictly compare PURE model vs closing line + paired bootstrap!)
        c_sp = r.get("vegas_spread_home")
        c_ou = r.get("vegas_over_under")
        if c_sp is not None:
            cm = -float(c_sp)
            vegas_margin_errs.append(abs(cm - am))
            vegas_win_n += 1
            vegas_win_hits += 1 if ((cm >= 0 and hw == 1.0) or (cm < 0 and hw == 0.0)) else 0
            if has_pure:
                pure_vs_close_m_a.append(abs(pure_m - am))
                pure_vs_close_m_b.append(abs(cm - am))
            if abs(am + float(c_sp)) > 1e-6 and abs(pm - cm) >= 0.5:
                ats_close_n += 1
                ats_close_hits += 1 if ((pm > cm) == ((am + float(c_sp)) > 0)) else 0
            # Line movement alignment: did closing line move from opening toward our PURE model?
            if o_sp is not None and abs(float(c_sp) - float(o_sp)) >= 0.5 and abs(pure_m - (-float(o_sp))) >= 0.5:
                move_sp_n += 1
                move_dir = (-float(c_sp)) - (-float(o_sp))
                model_dir = pure_m - (-float(o_sp))
                move_sp_hits += 1 if (move_dir * model_dir > 0) else 0
        if c_ou is not None:
            vegas_total_errs.append(abs(float(c_ou) - at))
            if has_pure:
                pure_vs_close_t_a.append(abs(pure_t - at))
                pure_vs_close_t_b.append(abs(float(c_ou) - at))
            if abs(at - float(c_ou)) > 1e-6 and abs(pt - float(c_ou)) >= 0.5:
                ou_close_n += 1
                ou_close_hits += 1 if ((pt > float(c_ou)) == (at > float(c_ou))) else 0
            if o_ou is not None and abs(float(c_ou) - float(o_ou)) >= 0.5 and abs(pure_t - float(o_ou)) >= 0.5:
                move_ou_n += 1
                move_ou_hits += 1 if ((float(c_ou) - float(o_ou)) * (pure_t - float(o_ou)) > 0) else 0

    spread_slope = 1.0
    if len(pred_margins) >= 8:
        pm_arr = np.array(pred_margins)
        am_arr = np.array(act_margins)
        var_p = float(np.var(pm_arr))
        if var_p > 4.0:
            spread_slope = float(np.cov(pm_arr, am_arr, ddof=0)[0, 1] / var_p)

    n = len(matched)
    win_stat = rate_summary(win_hits, n)
    out: Dict[str, Any] = {
        "eval_games": n,
        "score_mae": round(float(np.mean(score_errs)), 3),
        "margin_mae": round(float(np.mean(margin_errs)), 3),
        "total_mae": round(float(np.mean(total_errs)), 3),
        "win_acc": win_stat["acc"],
        "win_stats": win_stat,
        "brier_score": round(float(np.mean(briers)), 4),
        "spread_slope": round(spread_slope, 3),
        "bias": {
            "team_pts_bias": round(float(np.mean(pts_res)), 3),
            "fused_team_pts_bias": round(float(np.mean(fused_pts_res)), 3),
            "home_margin_bias": round(float(np.mean(home_margin_res)), 3),
            "possessions_bias": round(float(np.mean(poss_res)), 3) if poss_res else 0.0,
            "pf_bias": round(float(np.mean(pf_res)), 3) if pf_res else 0.0,
            "fta_bias": round(float(np.mean(fta_res)), 3) if fta_res else 0.0,
            "three_pa_bias": round(float(np.mean(three_pa_res)), 3) if three_pa_res else 0.0,
            "tov_bias": round(float(np.mean(tov_res)), 3) if tov_res else 0.0,
            "orb_bias": round(float(np.mean(orb_res)), 3) if orb_res else 0.0,
        },
        "sample_caveat": "样本太小，不能说明有优势" if n < MIN_RELIABLE_SAMPLE else "样本量充足",
    }
    if pure_margin_errs:
        out["pure_basketball"] = {
            "pure_margin_mae": round(float(np.mean(pure_margin_errs)), 3),
            "pure_total_mae": round(float(np.mean(pure_total_errs)), 3),
            "pure_total_bias": round(float(-2.0 * np.mean(pts_res)), 3),  # pure - actual
            "pure_brier": round(float(np.mean(pure_briers)), 4) if pure_briers else None,
            "pure_win_stats": rate_summary(pure_win_hits, pure_win_n),
            "pure_vs_close_margin_p": paired_bootstrap_pvalue(pure_vs_close_m_a, pure_vs_close_m_b),
            "pure_vs_close_total_p": paired_bootstrap_pvalue(pure_vs_close_t_a, pure_vs_close_t_b),
        }
    if open_margin_errs:
        ats_o = rate_summary(ats_open_hits, ats_open_n, include_breakeven=True)
        ou_o = rate_summary(ou_open_hits, ou_open_n, include_breakeven=True)
        open_w = rate_summary(open_win_hits, open_win_n)
        out["opening_line_benchmark"] = {
            "games_with_open": len(open_margin_errs),
            "open_margin_mae": round(float(np.mean(open_margin_errs)), 3),
            "open_total_mae": round(float(np.mean(open_total_errs)), 3) if open_total_errs else None,
            "open_win_acc": open_w["acc"],
            "open_win_stats": open_w,
            "model_ats_open_acc": ats_o["acc"],
            "model_ats_open_n": ats_o["n"],
            "model_ats_open_stats": ats_o,
            "model_ou_open_acc": ou_o["acc"],
            "model_ou_open_n": ou_o["n"],
            "model_ou_open_stats": ou_o,
        }
    if vegas_margin_errs:
        ats_c = rate_summary(ats_close_hits, ats_close_n, include_breakeven=True)
        ou_c = rate_summary(ou_close_hits, ou_close_n, include_breakeven=True)
        veg_w = rate_summary(vegas_win_hits, vegas_win_n)
        out["vegas_benchmark"] = {
            "games_with_odds": len(vegas_margin_errs),
            "vegas_margin_mae": round(float(np.mean(vegas_margin_errs)), 3),
            "vegas_total_mae": round(float(np.mean(vegas_total_errs)), 3) if vegas_total_errs else None,
            "vegas_win_acc": veg_w["acc"],
            "vegas_win_stats": veg_w,
            "model_ats_close_acc": ats_c["acc"],
            "model_ats_close_n": ats_c["n"],
            "model_ats_close_stats": ats_c,
            "model_ou_close_acc": ou_c["acc"],
            "model_ou_close_n": ou_c["n"],
            "model_ou_close_stats": ou_c,
        }
    out["line_movement_alignment"] = {
        "spread": rate_summary(move_sp_hits, move_sp_n),
        "total": rate_summary(move_ou_hits, move_ou_n),
    }
    return out


def calibrate_model_parameters(
    current_params: Dict[str, float],
    current_team_residuals: Dict[str, Dict[str, float]],
    matched_games: List[Dict[str, Any]],
    learning_rate: float = 0.55,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], Dict[str, Any], Dict[str, Any]]:
    """Update strictly the 10 calibrated parameters from PURE-model residuals + ridge OLS market weights."""
    metrics = evaluate_matched_games(matched_games)
    n = metrics.get("eval_games", 0)
    if n == 0:
        return sanitize_calibrated_params(current_params), dict(current_team_residuals), metrics, {}

    bias = metrics["bias"]
    damp = learning_rate * (n / (n + 14.0))
    new_params = sanitize_calibrated_params(current_params)
    deltas: Dict[str, Any] = {}

    def _apply(key: str, raw_delta: float, max_step: float) -> None:
        step = _clip(raw_delta * damp, -max_step, max_step)
        lo, hi = PARAM_BOUNDS[key]
        old_v = new_params[key]
        new_v = round(_clip(old_v + step, lo, hi), 5)
        new_params[key] = new_v
        if abs(new_v - old_v) >= 1e-4:
            deltas[key] = {"old": round(old_v, 5), "new": new_v, "delta": round(new_v - old_v, 5)}

    # 1. Direct league-average alignment: possessions & scoring per possession (P0 #2)
    poss_b = bias["possessions_bias"]
    _apply("pace_cal_mult", poss_b / 100.8, max_step=0.040)

    # Remove points explained by pace & FTA bias before adjusting shooting offsets
    pts_from_pace = poss_b * 1.113
    pts_from_fta = bias["fta_bias"] * 0.785
    net_fg_pts_bias = bias["team_pts_bias"] - pts_from_pace - pts_from_fta
    fg_shift = net_fg_pts_bias / 172.0
    _apply("fg2_cal_offset", fg_shift * 0.90, max_step=0.016)
    _apply("fg3_cal_offset", fg_shift * 0.70, max_step=0.013)

    # 2. 3PA volume, fouls/FTA, TOV, ORB (from pure ensemble means)
    _apply("three_rate_mult", bias["three_pa_bias"] / 37.4, max_step=0.040)
    foul_signal = 0.55 * (bias["pf_bias"] / 21.25) + 0.45 * (bias["fta_bias"] / 23.9)
    _apply("foul_cal_mult", foul_signal, max_step=0.055)
    if abs(bias["tov_bias"]) > 0.25:
        _apply("tov_cal_mult", bias["tov_bias"] / 15.0, max_step=0.040)
    if abs(bias["orb_bias"]) > 0.20:
        _apply("orb_cal_mult", bias["orb_bias"] / 11.8, max_step=0.045)

    # 3. Unified home-court boost
    hca_shift = bias["home_margin_bias"] / 340.0
    _apply("home_court_boost", hca_shift * 0.55, max_step=0.005)

    # 4. Optimal market prior weights via ridge-regularized OLS (pure vs opening line -> actual)
    sp_pairs = [
        (
            float(r["pure_exp_home_score"]) - float(r["pure_exp_away_score"]),
            -float(r["open_spread_home"]),
            float(r["act_home_score"]) - float(r["act_away_score"]),
        )
        for r in matched_games
        if r.get("pure_exp_home_score") is not None and r.get("open_spread_home") is not None
    ]
    if len(sp_pairs) >= 15:
        diffs = np.array([o - p for p, o, _ in sp_pairs])
        resids = np.array([a - p for p, _, a in sp_pairs])
        denom = float(np.dot(diffs, diffs)) + 80.0
        if denom > 100.0:
            w_opt_sp = _clip(float(np.dot(resids, diffs) / denom), 0.05, 0.78)
            _apply("market_spread_prior_weight", (w_opt_sp - new_params["market_spread_prior_weight"]) * 0.50, max_step=0.08)

    ou_pairs = [
        (
            float(r["pure_exp_home_score"]) + float(r["pure_exp_away_score"]),
            float(r["open_over_under"]),
            float(r["act_home_score"]) + float(r["act_away_score"]),
        )
        for r in matched_games
        if r.get("pure_exp_home_score") is not None and r.get("open_over_under") is not None
    ]
    if len(ou_pairs) >= 15:
        diffs_t = np.array([o - p for p, o, _ in ou_pairs])
        resids_t = np.array([a - p for p, _, a in ou_pairs])
        denom_t = float(np.dot(diffs_t, diffs_t)) + 120.0
        if denom_t > 140.0:
            w_opt_ou = _clip(float(np.dot(resids_t, diffs_t) / denom_t), 0.05, 0.78)
            _apply("market_total_prior_weight", (w_opt_ou - new_params["market_total_prior_weight"]) * 0.50, max_step=0.08)

    # 5. Per-team EWMA residuals computed against PURE predictions
    new_team_res: Dict[str, Dict[str, float]] = {
        code: {
            "off_residual": vals.get("off_residual", 0.0) * 0.88,
            "def_residual": vals.get("def_residual", 0.0) * 0.88,
            "pace_residual": vals.get("pace_residual", 0.0) * 0.88,
        }
        for code, vals in current_team_residuals.items()
    }
    team_errs: Dict[str, Dict[str, List[float]]] = {}
    for r in matched_games:
        ht, at = r["home_team"], r["away_team"]
        ph = float(r["pure_exp_home_score"] if r.get("pure_exp_home_score") is not None else r["exp_home_score"])
        pa = float(r["pure_exp_away_score"] if r.get("pure_exp_away_score") is not None else r["exp_away_score"])
        h_off_err = float(r["act_home_score"]) - ph
        a_off_err = float(r["act_away_score"]) - pa
        p_err = (
            float(r["act_possessions"]) - float(r["exp_possessions"])
            if (r.get("act_possessions") and r.get("exp_possessions"))
            else 0.0
        )
        for code, oe, de in ((ht, h_off_err, a_off_err), (at, a_off_err, h_off_err)):
            b = team_errs.setdefault(code, {"off": [], "def": [], "pace": []})
            b["off"].append(oe)
            b["def"].append(de)
            b["pace"].append(p_err)

    for code, errs in team_errs.items():
        g_cnt = len(errs["off"])
        if g_cnt == 0:
            continue
        w_t = g_cnt / (g_cnt + 10.0)
        mean_off_pts = float(np.mean(errs["off"])) - bias["team_pts_bias"]
        mean_def_pts = float(np.mean(errs["def"])) - bias["team_pts_bias"]
        mean_pace_err = float(np.mean(errs["pace"])) - bias["possessions_bias"]
        cur = new_team_res.setdefault(code, {"off_residual": 0.0, "def_residual": 0.0, "pace_residual": 0.0})
        cur["off_residual"] = round(_clip(cur["off_residual"] + w_t * (mean_off_pts / 340.0), -0.022, 0.022), 5)
        cur["def_residual"] = round(_clip(cur["def_residual"] + w_t * (mean_def_pts / 340.0), -0.022, 0.022), 5)
        cur["pace_residual"] = round(_clip(cur["pace_residual"] + w_t * (mean_pace_err * 0.35), -3.5, 3.5), 3)

    return new_params, new_team_res, metrics, deltas


def evaluate_referee_models(completed_games: List[Dict[str, Any]], test_days: int = 14) -> Dict[str, Any]:
    """Compare Ridge vs Legacy referee FTA multipliers against next-day actual FTA (P1 #8)."""
    dates = sorted({g["game_date"] for g in completed_games if g.get("officials") and g.get("team_box")})
    if len(dates) < 10:
        return {"pairs": 0}
    target_dates = dates[-test_days:]
    ridge_preds, legacy_preds, actual_ftas = [], [], []
    for dt in target_dates:
        r_prof = build_referee_profiles(completed_games, as_of_date=dt)
        l_prof = build_referee_profiles_legacy(completed_games, as_of_date=dt)
        for g in completed_games:
            if g["game_date"] != dt or not g.get("officials"):
                continue
            ht, at = g["home_team"], g["away_team"]
            if ht not in g["team_box"] or at not in g["team_box"]:
                continue
            sc48 = 48.0 / (48.0 + 5.0 * g.get("overtime_periods", 0))
            tot_fta = (g["team_box"][ht]["fta"] + g["team_box"][at]["fta"]) * sc48
            rc = build_referee_crew(g["officials"], r_prof)
            lc = build_referee_crew(g["officials"], l_prof)
            ridge_preds.append(rc.fta_rate_mult)
            legacy_preds.append(lc.fta_rate_mult)
            actual_ftas.append(tot_fta)
    if len(actual_ftas) < 10:
        return {"pairs": len(actual_ftas)}
    rr = float(np.corrcoef(ridge_preds, actual_ftas)[0, 1]) if np.std(ridge_preds) > 1e-8 else 0.0
    lr = float(np.corrcoef(legacy_preds, actual_ftas)[0, 1]) if np.std(legacy_preds) > 1e-8 else 0.0
    return {
        "games_evaluated": len(actual_ftas),
        "ridge_next_day_fta_corr": round(rr, 4),
        "legacy_next_day_fta_corr": round(lr, 4),
        "delta": round(rr - lr, 4),
    }


def run_walk_forward_backtest(
    db: Optional[SimulationDB],
    teams_meta: Dict[str, Dict[str, Any]],
    completed_games: List[Dict[str, Any]],
    days: int = 13,
    n_sims: int = 1000,
    calibrate_daily: bool = True,
    use_market_prior: bool = True,
    start_params: Optional[Dict[str, float]] = None,
    use_tactical_matrix: bool = False,
    use_coach_blueprints: bool = False,
    isolated_db: bool = True,
) -> Dict[str, Any]:
    """STRICT zero-leakage chronological walk-forward backtest (P0 #1).

    - Always starts from explicit `start_params` (default: DEFAULT_CALIBRATION_PARAMS),
      NEVER from the live latest calibrated DB version.
    - When `isolated_db=True` (default), writes strictly to a temporary SQLite DB so
      production `model_versions`, `predictions`, and `calibration_runs` are untouched.
    - Uses official boxscore DNP injury/illness/rest exclusions (P2 #13) when available.
    """
    unique_dates = sorted({g["game_date"] for g in completed_games})
    if len(unique_dates) < 3:
        return {"error": "Not enough completed dates for backtesting"}

    test_dates = unique_dates[-days:]
    daily_logs: List[Dict[str, Any]] = []
    all_matched_rolling: List[Dict[str, Any]] = []

    version = "bt-v1.0.0"
    params = sanitize_calibrated_params(start_params or DEFAULT_CALIBRATION_PARAMS)
    team_residuals: Dict[str, Dict[str, float]] = {}

    tmp_ctx = tempfile.TemporaryDirectory() if (isolated_db or db is None) else None
    bt_db = SimulationDB(Path(tmp_ctx.name) / "backtest.db") if tmp_ctx else db
    assert bt_db is not None

    try:
        for game_date in test_dates:
            day_games = [g for g in completed_games if g["game_date"] == game_date]
            if not day_games:
                continue

            # Strictly pre-game state (as_of_date = game_date -> ZERO lookahead!)
            players = build_all_player_profiles(
                teams_meta, completed_games, as_of_date=game_date, apply_injuries=False
            )
            players_by_team: Dict[str, List[Any]] = {}
            for p in players:
                players_by_team.setdefault(p.team, []).append(p)

            lg_base = compute_league_baselines(completed_games, as_of_date=game_date)
            teams = build_team_profiles(
                teams_meta, completed_games, team_residuals=team_residuals,
                as_of_date=game_date, use_coach_blueprints=use_coach_blueprints,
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

                # P2 #13: Use official DNP injury/illness/rest/suspension list instead of blind apply_injuries=False
                dnp_out_ids = {d["espn_id"] for d in g.get("dnp_out", []) if d.get("espn_id")}
                h_roster_g = [p for p in players_by_team.get(ht, []) if p.espn_id not in dnp_out_ids]
                a_roster_g = [p for p in players_by_team.get(at, []) if p.espn_id not in dnp_out_ids]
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
                    home_roster=h_roster_g,
                    away_roster=a_roster_g,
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
                    league_baselines=lg_base,
                    use_tactical_matrix=use_tactical_matrix,
                    pilot_n=max(1000, n_sims // 2) if n_sims >= 200 else n_sims,
                )
                bt_db.save_prediction(mc, run_type="backtest")

                tb = g["team_box"]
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

            param_deltas = {}
            ver_used = version
            next_ver = version
            if calibrate_daily and day_matched_rows:
                new_params, new_res, roll_metrics, param_deltas = calibrate_model_parameters(
                    params, team_residuals, roll_window, learning_rate=0.55
                )
                next_ver = bt_db.next_version_name(version)
                bt_db.save_model_version(
                    version=next_ver,
                    params=new_params,
                    team_residuals=new_res,
                    notes=f"Walk-forward calibration after {game_date} ({len(day_matched_rows)}g; rolling={len(roll_window)})",
                    metrics=roll_metrics,
                    source="backtest",
                )
                bt_db.log_calibration_run(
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
                "version_used": ver_used,
                "version_after": next_ver,
                "day_metrics": day_eval,
                "param_deltas": param_deltas,
            })

        overall = evaluate_matched_games(all_matched_rolling)
        mid = len(all_matched_rolling) // 2
        first_half = evaluate_matched_games(all_matched_rolling[:mid]) if mid >= 5 else {}
        second_half = evaluate_matched_games(all_matched_rolling[mid:]) if mid >= 5 else {}

        return {
            "config": {
                "start_params": sanitize_calibrated_params(start_params or DEFAULT_CALIBRATION_PARAMS),
                "use_market_prior": use_market_prior,
                "use_tactical_matrix": use_tactical_matrix,
                "use_coach_blueprints": use_coach_blueprints,
                "n_sims": n_sims,
                "isolated_db": isolated_db,
            },
            "dates": test_dates,
            "final_version": version,
            "final_params": params,
            "overall": overall,
            "first_half": first_half,
            "second_half": second_half,
            "daily_logs": daily_logs,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def run_ablation_study(
    teams_meta: Dict[str, Dict[str, Any]],
    completed_games: List[Dict[str, Any]],
    days: int = 14,
    n_sims: int = 1000,
) -> List[Dict[str, Any]]:
    """Run zero-leakage ablation comparing tactical matrix & coach blueprints (P1 #9)."""
    configs = [
        ("Both ON (Baseline)", True, True),
        ("No Tactical Matrix", False, True),
        ("No Coach Blueprints", True, False),
        ("Neither (Pure Empirical)", False, False),
    ]
    rows: List[Dict[str, Any]] = []
    for label, use_tac, use_bp in configs:
        res = run_walk_forward_backtest(
            db=None,
            teams_meta=teams_meta,
            completed_games=completed_games,
            days=days,
            n_sims=n_sims,
            calibrate_daily=True,
            use_market_prior=False,  # pure basketball signal for clean ablation!
            start_params=DEFAULT_CALIBRATION_PARAMS,
            use_tactical_matrix=use_tac,
            use_coach_blueprints=use_bp,
            isolated_db=True,
        )
        ov = res.get("overall", {})
        pb = ov.get("pure_basketball", {})
        rows.append({
            "variant": label,
            "use_tactical_matrix": use_tac,
            "use_coach_blueprints": use_bp,
            "eval_games": ov.get("eval_games", 0),
            "win_acc": ov.get("win_acc"),
            "margin_mae": ov.get("margin_mae"),
            "total_mae": ov.get("total_mae"),
            "pure_total_bias": pb.get("pure_total_bias"),
            "brier": ov.get("brier_score"),
        })
    return rows
