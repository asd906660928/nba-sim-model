"""Empirical-Bayes multi-dimensional NBA player rating & recent-form engine."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from .config import normalize_player_name
from .models import PlayerProfile

# Positional league baseline priors (2026-27 modern NBA environment)
POS_PRIORS: Dict[str, Dict[str, float]] = {
    "PG": {
        "freq_rim": 0.25, "freq_paint": 0.17, "freq_mid": 0.15, "freq_c3": 0.07, "freq_ab3": 0.36,
        "fg_rim": 0.605, "fg_paint": 0.425, "fg_mid": 0.425, "fg_c3": 0.390, "fg_ab3": 0.358,
        "ft_pct": 0.835, "ftr": 0.240, "usg": 0.215, "tov": 0.135, "ast": 0.250,
        "stl": 0.017, "blk": 0.006, "pf": 0.032, "orb": 0.022, "drb": 0.105,
        "unast_2p": 0.62, "unast_3p": 0.34,
    },
    "SG": {
        "freq_rim": 0.24, "freq_paint": 0.14, "freq_mid": 0.14, "freq_c3": 0.12, "freq_ab3": 0.36,
        "fg_rim": 0.625, "fg_paint": 0.425, "fg_mid": 0.420, "fg_c3": 0.392, "fg_ab3": 0.360,
        "ft_pct": 0.815, "ftr": 0.225, "usg": 0.195, "tov": 0.115, "ast": 0.150,
        "stl": 0.016, "blk": 0.008, "pf": 0.033, "orb": 0.028, "drb": 0.115,
        "unast_2p": 0.48, "unast_3p": 0.20,
    },
    "SF": {
        "freq_rim": 0.28, "freq_paint": 0.14, "freq_mid": 0.13, "freq_c3": 0.14, "freq_ab3": 0.31,
        "fg_rim": 0.645, "fg_paint": 0.430, "fg_mid": 0.415, "fg_c3": 0.390, "fg_ab3": 0.352,
        "ft_pct": 0.785, "ftr": 0.235, "usg": 0.180, "tov": 0.112, "ast": 0.120,
        "stl": 0.015, "blk": 0.012, "pf": 0.035, "orb": 0.042, "drb": 0.140,
        "unast_2p": 0.42, "unast_3p": 0.14,
    },
    "PF": {
        "freq_rim": 0.33, "freq_paint": 0.16, "freq_mid": 0.12, "freq_c3": 0.13, "freq_ab3": 0.26,
        "fg_rim": 0.665, "fg_paint": 0.435, "fg_mid": 0.415, "fg_c3": 0.382, "fg_ab3": 0.342,
        "ft_pct": 0.760, "ftr": 0.260, "usg": 0.180, "tov": 0.115, "ast": 0.110,
        "stl": 0.013, "blk": 0.019, "pf": 0.039, "orb": 0.065, "drb": 0.180,
        "unast_2p": 0.38, "unast_3p": 0.10,
    },
    "C": {
        "freq_rim": 0.50, "freq_paint": 0.22, "freq_mid": 0.09, "freq_c3": 0.05, "freq_ab3": 0.14,
        "fg_rim": 0.690, "fg_paint": 0.455, "fg_mid": 0.410, "fg_c3": 0.360, "fg_ab3": 0.330,
        "ft_pct": 0.720, "ftr": 0.310, "usg": 0.180, "tov": 0.125, "ast": 0.105,
        "stl": 0.011, "blk": 0.036, "pf": 0.046, "orb": 0.105, "drb": 0.230,
        "unast_2p": 0.34, "unast_3p": 0.06,
    },
}


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _to_rating(value: float, mean: float, std: float, base: float = 73.0, scale: float = 8.0, lo: int = 45, hi: int = 99) -> int:
    z = (value - mean) / max(1e-6, std)
    return int(round(_clip(base + z * scale, lo, hi)))


def _shrink_pct(made: float, att: float, prior: float, k: float) -> float:
    return (made + k * prior) / (att + k)


def _pos_weights_from_primary(pos: str) -> Dict[str, float]:
    base = {
        "PG": {"PG": 0.78, "SG": 0.22, "SF": 0.00, "PF": 0.00, "C": 0.00},
        "SG": {"PG": 0.20, "SG": 0.62, "SF": 0.18, "PF": 0.00, "C": 0.00},
        "SF": {"PG": 0.00, "SG": 0.20, "SF": 0.58, "PF": 0.22, "C": 0.00},
        "PF": {"PG": 0.00, "SG": 0.00, "SF": 0.20, "PF": 0.60, "C": 0.20},
        "C":  {"PG": 0.00, "SG": 0.00, "SF": 0.00, "PF": 0.20, "C": 0.80},
    }
    return dict(base.get(pos, base["SF"]))


def build_all_player_profiles(
    teams_meta: Dict[str, Dict[str, Any]],
    completed_games: List[Dict[str, Any]],
    athlete_season_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    injuries: Optional[Dict[str, Dict[str, Any]]] = None,
    as_of_date: Optional[str] = None,
    apply_injuries: bool = True,
) -> List[PlayerProfile]:
    """Build multi-dimensional ratings, physical sim params, and recent form for all ~500 NBA players.

    When `as_of_date` is provided (YYYY-MM-DD), only completed games strictly BEFORE `as_of_date`
    are used so walk-forward backtests have zero data leakage.
    """
    athlete_season_stats = athlete_season_stats or {}
    inj_by_id = (injuries or {}).get("by_id", {})
    inj_by_name = (injuries or {}).get("by_name", {})

    # 1. Aggregate game-by-game box scores & spatial PBP shot zones before as_of_date
    p_games: Dict[str, List[Dict[str, Any]]] = {}
    p_zones: Dict[str, Dict[str, int]] = {}
    team_totals: Dict[str, Dict[str, float]] = {}

    for g in completed_games:
        if as_of_date and g["game_date"] >= as_of_date:
            continue
        for tcode, tb in g.get("team_box", {}).items():
            tt = team_totals.setdefault(
                tcode,
                {"games": 0, "poss": 0.0, "fga": 0.0, "fta": 0.0, "tov": 0.0, "fgm": 0.0, "orb": 0.0, "drb": 0.0, "opp_orb": 0.0, "opp_drb": 0.0},
            )
            opp_code = g["away_team"] if tcode == g["home_team"] else g["home_team"]
            opp_tb = g.get("team_box", {}).get(opp_code, {})
            tt["games"] += 1
            tt["poss"] += tb["poss"]
            tt["fga"] += tb["fga"]
            tt["fta"] += tb["fta"]
            tt["tov"] += tb["tov"]
            tt["fgm"] += tb["fgm"]
            tt["orb"] += tb["orb"]
            tt["drb"] += tb["drb"]
            tt["opp_orb"] += opp_tb.get("orb", 10.0)
            tt["opp_drb"] += opp_tb.get("drb", 33.0)

        for pb in g.get("player_box", []):
            aid = pb["espn_id"]
            if not aid:
                continue
            row = dict(pb)
            row["game_date"] = g["game_date"]
            row["game_poss"] = g["possessions"]
            p_games.setdefault(aid, []).append(row)

        for aid, zs in g.get("pbp_shots", {}).items():
            agg = p_zones.setdefault(
                aid,
                {
                    "rim_a": 0, "rim_m": 0, "paint_a": 0, "paint_m": 0,
                    "mid_a": 0, "mid_m": 0, "c3_a": 0, "c3_m": 0, "ab3_a": 0, "ab3_m": 0,
                    "ast_2m": 0, "unast_2m": 0, "ast_3m": 0, "unast_3m": 0, "dunk_m": 0,
                },
            )
            for k, v in zs.items():
                agg[k] += v

    # 2. Collect unified roster universe from all 30 current NBA teams
    roster_map: Dict[str, Dict[str, Any]] = {}
    for code, tmeta in teams_meta.items():
        depth_ranks = tmeta.get("depth_ranks", {})
        for ath in tmeta.get("roster", []):
            aid = ath["espn_id"]
            if not aid:
                continue
            roster_map[aid] = {
                "espn_id": aid,
                "name": ath["name"],
                "norm_name": ath["norm_name"],
                "team": code,
                "position": ath["position"],
                "age": ath.get("age", 25.0),
                "depth_rank": depth_ranks.get(aid, 3),
            }

    # Include any player who played in 2026-27 games (e.g. recently traded/waived or two-way)
    for aid, games in p_games.items():
        if aid not in roster_map and games:
            last = games[-1]
            st_info = athlete_season_stats.get(aid, {})
            pos = st_info.get("position", "SF")
            if pos not in ("PG", "SG", "SF", "PF", "C"):
                pos = "SF"
            roster_map[aid] = {
                "espn_id": aid,
                "name": last["name"],
                "norm_name": last["norm_name"],
                "team": last["team"],
                "position": pos,
                "age": st_info.get("age", 25.0),
                "depth_rank": 3,
            }

    profiles: List[PlayerProfile] = []

    for aid, info in roster_map.items():
        name = info["name"]
        norm_name = info["norm_name"] or normalize_player_name(name)
        team = info["team"]
        pos = info["position"]
        if pos not in POS_PRIORS:
            pos = "SF"
        prior = POS_PRIORS[pos]
        age = float(info.get("age", 25.0) or 25.0)
        depth_rank = int(info.get("depth_rank", 3))

        games = sorted(p_games.get(aid, []), key=lambda x: x["game_date"])
        gp = len(games)
        gs = sum(1 for x in games if x["starter"])
        tot_min = sum(x["min"] for x in games)
        tot_pts = sum(x["pts"] for x in games)
        tot_fgm = sum(x["fgm"] for x in games)
        tot_fga = sum(x["fga"] for x in games)
        tot_3pm = sum(x["fg3m"] for x in games)
        tot_3pa = sum(x["fg3a"] for x in games)
        tot_ftm = sum(x["ftm"] for x in games)
        tot_fta = sum(x["fta"] for x in games)
        tot_orb = sum(x["orb"] for x in games)
        tot_drb = sum(x["drb"] for x in games)
        tot_reb = sum(x["reb"] for x in games)
        tot_ast = sum(x["ast"] for x in games)
        tot_stl = sum(x["stl"] for x in games)
        tot_blk = sum(x["blk"] for x in games)
        tot_tov = sum(x["tov"] for x in games)
        tot_pf = sum(x["pf"] for x in games)
        tot_pm = sum(x["plus_minus"] for x in games)

        # Fallback to ESPN season aggregates only if no as_of_date cutoff and missing game logs
        if gp == 0 and not as_of_date and aid in athlete_season_stats:
            sm = athlete_season_stats[aid].get("stats", {})
            gp = int(sm.get("gamesPlayed", 0))
            tot_min = sm.get("minutes", gp * sm.get("avgMinutes", 0.0))
            tot_pts = sm.get("points", gp * sm.get("avgPoints", 0.0))
            tot_fgm = sm.get("fieldGoalsMade", 0.0)
            tot_fga = sm.get("fieldGoalsAttempted", 0.0)
            tot_3pm = sm.get("threePointFieldGoalsMade", 0.0)
            tot_3pa = sm.get("threePointFieldGoalsAttempted", 0.0)
            tot_ftm = sm.get("freeThrowsMade", 0.0)
            tot_fta = sm.get("freeThrowsAttempted", 0.0)
            tot_reb = sm.get("rebounds", gp * sm.get("avgRebounds", 0.0))
            tot_orb = tot_reb * 0.24
            tot_drb = tot_reb * 0.76
            tot_ast = sm.get("assists", 0.0)
            tot_stl = sm.get("steals", 0.0)
            tot_blk = sm.get("blocks", 0.0)
            tot_tov = sm.get("turnovers", 0.0)
            tot_pf = sm.get("fouls", 0.0)

        mpg = (tot_min / gp) if gp > 0 else (10.0 if depth_rank <= 2 else 6.0)
        ppg = (tot_pts / gp) if gp > 0 else 4.5
        rpg = (tot_reb / gp) if gp > 0 else 2.0
        apg = (tot_ast / gp) if gp > 0 else 1.0

        # Estimate possessions played (approx 2.08 possessions per minute on court)
        poss_played = max(1.0, tot_min * 2.08)

        # Rate statistics with Empirical-Bayes shrinkage by minutes played
        w_min = tot_min / (tot_min + 180.0)  # 50% empirical at 180 mins (~6 starter games)

        raw_usg = (tot_fga + 0.44 * tot_fta + tot_tov) / poss_played if tot_min > 0 else prior["usg"]
        usg_rate = _clip(w_min * raw_usg + (1.0 - w_min) * prior["usg"], 0.095, 0.385)

        used_poss = tot_fga + 0.44 * tot_fta + tot_tov
        tov_prob = _clip(_shrink_pct(tot_tov, used_poss, prior["tov"], k=45.0), 0.055, 0.240)

        # Assist rate: share of teammate makes assisted while on floor (~0.415 team FGM per poss)
        tm_fgm_on_floor = max(1.0, poss_played * 0.415 - tot_fgm)
        raw_ast = tot_ast / tm_fgm_on_floor if tot_min > 0 else prior["ast"]
        ast_rate = _clip(w_min * raw_ast + (1.0 - w_min) * prior["ast"], 0.035, 0.480)

        # Defensive event rates per opponent possession
        raw_stl = tot_stl / poss_played if tot_min > 0 else prior["stl"]
        stl_rate = _clip(w_min * raw_stl + (1.0 - w_min) * prior["stl"], 0.004, 0.038)

        # Blocks per opponent 2PA (~0.50 2PAs per opp poss)
        raw_blk = tot_blk / max(1.0, poss_played * 0.50) if tot_min > 0 else prior["blk"]
        blk_rate = _clip(w_min * raw_blk + (1.0 - w_min) * prior["blk"], 0.002, 0.115)

        raw_pf = tot_pf / poss_played if tot_min > 0 else prior["pf"]
        pf_rate = _clip(w_min * raw_pf + (1.0 - w_min) * prior["pf"], 0.015, 0.080)

        # Rebounding rates (share of available missed shots ~0.46 misses per poss)
        avail_reb = max(1.0, poss_played * 0.46)
        raw_orb = tot_orb / avail_reb if tot_min > 0 else prior["orb"]
        raw_drb = tot_drb / avail_reb if tot_min > 0 else prior["drb"]
        orb_rate = _clip(w_min * raw_orb + (1.0 - w_min) * prior["orb"], 0.008, 0.185)
        drb_rate = _clip(w_min * raw_drb + (1.0 - w_min) * prior["drb"], 0.055, 0.340)

        # Free throw percentage & FTr (FTA/FGA)
        ft_pct = _clip(_shrink_pct(tot_ftm, tot_fta, prior["ft_pct"], k=32.0), 0.48, 0.945)
        ftr = _clip(_shrink_pct(tot_fta, tot_fga, prior["ftr"], k=50.0), 0.06, 0.72)

        # Spatial Shot-Zone Profile from ESPN Play-by-Play!
        zs = p_zones.get(aid, {})
        z_rim_a = zs.get("rim_a", 0)
        z_paint_a = zs.get("paint_a", 0)
        z_mid_a = zs.get("mid_a", 0)
        z_c3_a = zs.get("c3_a", 0)
        z_ab3_a = zs.get("ab3_a", 0)
        z_tot_a = z_rim_a + z_paint_a + z_mid_a + z_c3_a + z_ab3_a

        # Shrink shot frequencies toward positional prior (k_freq = 35 FGA)
        k_freq = 35.0
        if z_tot_a > 0:
            freq_rim = (z_rim_a + k_freq * prior["freq_rim"]) / (z_tot_a + k_freq)
            freq_paint = (z_paint_a + k_freq * prior["freq_paint"]) / (z_tot_a + k_freq)
            freq_mid = (z_mid_a + k_freq * prior["freq_mid"]) / (z_tot_a + k_freq)
            freq_c3 = (z_c3_a + k_freq * prior["freq_c3"]) / (z_tot_a + k_freq)
            freq_ab3 = (z_ab3_a + k_freq * prior["freq_ab3"]) / (z_tot_a + k_freq)
        else:
            # Fallback using boxscore 3PAr if PBP missing
            emp_3par = _shrink_pct(tot_3pa, tot_fga, prior["freq_c3"] + prior["freq_ab3"], k=35.0)
            prior_3 = max(0.01, prior["freq_c3"] + prior["freq_ab3"])
            prior_2 = max(0.01, 1.0 - prior_3)
            freq_c3 = emp_3par * (prior["freq_c3"] / prior_3)
            freq_ab3 = emp_3par * (prior["freq_ab3"] / prior_3)
            rem2 = 1.0 - emp_3par
            freq_rim = rem2 * (prior["freq_rim"] / prior_2)
            freq_paint = rem2 * (prior["freq_paint"] / prior_2)
            freq_mid = rem2 * (prior["freq_mid"] / prior_2)

        fsum = freq_rim + freq_paint + freq_mid + freq_c3 + freq_ab3
        freq_rim, freq_paint, freq_mid, freq_c3, freq_ab3 = (
            freq_rim / fsum, freq_paint / fsum, freq_mid / fsum, freq_c3 / fsum, freq_ab3 / fsum
        )

        # Zone FG% with Empirical-Bayes shrinkage (note: 3PT has higher variance so larger k!)
        fg_rim = _clip(_shrink_pct(zs.get("rim_m", 0), z_rim_a, prior["fg_rim"], k=35.0), 0.48, 0.80)
        fg_paint = _clip(_shrink_pct(zs.get("paint_m", 0), z_paint_a, prior["fg_paint"], k=32.0), 0.30, 0.62)
        fg_mid = _clip(_shrink_pct(zs.get("mid_m", 0), z_mid_a, prior["fg_mid"], k=35.0), 0.28, 0.56)

        # Pool overall 3PT accuracy into corner 3 & above-the-break 3 with realistic corner boost (+3.2%)
        overall_3p = _shrink_pct(tot_3pm, tot_3pa, 0.358, k=70.0)
        fg_c3_emp = _shrink_pct(zs.get("c3_m", 0), z_c3_a, min(0.47, overall_3p + 0.032), k=45.0)
        fg_ab3_emp = _shrink_pct(zs.get("ab3_m", 0), z_ab3_a, max(0.26, overall_3p - 0.008), k=65.0)
        fg_c3 = _clip(fg_c3_emp, 0.25, 0.49)
        fg_ab3 = _clip(fg_ab3_emp, 0.22, 0.45)

        # Self-creation (% unassisted)
        m2 = zs.get("ast_2m", 0) + zs.get("unast_2m", 0)
        m3 = zs.get("ast_3m", 0) + zs.get("unast_3m", 0)
        pct_unast_2p = _shrink_pct(zs.get("unast_2m", 0), m2, prior["unast_2p"], k=22.0)
        pct_unast_3p = _shrink_pct(zs.get("unast_3m", 0), m3, prior["unast_3p"], k=18.0)

        # True Shooting % & Estimated BPM / OBPM / DBPM
        tsa = tot_fga + 0.44 * tot_fta
        ts_pct = _shrink_pct(tot_pts, 2.0 * tsa, 0.565, k=45.0) if tsa > 0 else 0.550

        # Box-score BPM approximation (calibrated to NBA OBPM/DBPM scale: avg=0, star=+6, MVP=+10)
        pts_36 = (tot_pts / tot_min * 36.0) if tot_min > 15 else 11.0
        ast_36 = (tot_ast / tot_min * 36.0) if tot_min > 15 else 2.5
        reb_36 = (tot_reb / tot_min * 36.0) if tot_min > 15 else 4.5
        stl_36 = (tot_stl / tot_min * 36.0) if tot_min > 15 else 0.9
        blk_36 = (tot_blk / tot_min * 36.0) if tot_min > 15 else 0.6
        tov_36 = (tot_tov / tot_min * 36.0) if tot_min > 15 else 1.8
        pm_36 = (tot_pm / tot_min * 36.0) if tot_min > 60 else 0.0

        raw_obpm = (
            0.22 * (pts_36 - 15.0)
            + 26.0 * (ts_pct - 0.568) * (usg_rate / 0.20)
            + 0.48 * (ast_36 - 3.6)
            - 0.65 * (tov_36 - 2.0)
            + 0.28 * (orb_rate * 100.0 - 4.5)
            + 0.10 * _clip(pm_36, -12.0, 12.0)
        )
        raw_dbpm = (
            1.15 * (stl_36 - 1.05)
            + 0.85 * (blk_36 - 0.65)
            + 0.16 * (drb_rate * 100.0 - 14.5)
            - 0.22 * (pf_rate * 100.0 - 3.6)
            + 0.12 * _clip(pm_36, -12.0, 12.0)
        )
        # Shrink BPM by minutes played toward bench prior (-1.8)
        w_bpm = tot_min / (tot_min + 220.0)
        obpm = _clip(w_bpm * raw_obpm + (1.0 - w_bpm) * (-1.0), -6.5, 10.5)
        dbpm = _clip(w_bpm * raw_dbpm + (1.0 - w_bpm) * (-0.5), -4.5, 5.5)
        bpm = obpm + dbpm

        # --- Recent Form (Last 5 & Last 10 games) ---
        l10 = games[-10:]
        l5 = games[-5:]
        recent_n = len(l10)
        recent_starts_l5 = sum(1 for x in l5 if x["starter"])
        recent_mpg = (sum(x["min"] for x in l5) / len(l5)) if l5 else mpg
        recent_ppg = (sum(x["pts"] for x in l5) / len(l5)) if l5 else ppg

        rec_pts = sum(x["pts"] for x in l10)
        rec_fga = sum(x["fga"] for x in l10)
        rec_fta = sum(x["fta"] for x in l10)
        rec_3pm = sum(x["fg3m"] for x in l10)
        rec_3pa = sum(x["fg3a"] for x in l10)
        rec_min = sum(x["min"] for x in l10)
        rec_tov = sum(x["tov"] for x in l10)

        rec_tsa = rec_fga + 0.44 * rec_fta
        recent_ts = (rec_pts / (2.0 * rec_tsa)) if rec_tsa >= 12 else ts_pct
        recent_3p = (rec_3pm / rec_3pa) if rec_3pa >= 8 else overall_3p

        # Shrink recent form deviation to avoid chasing 1-game noise!
        form_w = rec_tsa / (rec_tsa + 85.0)
        # Convert TS% deviation into FG% shift (approx 0.5x TS delta, bounded)
        recent_form_off = _clip(form_w * (recent_ts - ts_pct) * 0.52, -0.042, 0.042)

        rec_usg = ((rec_fga + 0.44 * rec_fta + rec_tov) / max(1.0, rec_min * 2.08)) if rec_min >= 30 else usg_rate
        usg_w = rec_min / (rec_min + 120.0)
        recent_form_usg = _clip(1.0 + usg_w * ((rec_usg / max(0.08, usg_rate)) - 1.0) * 0.65, 0.88, 1.12)

        # --- Multi-Dimensional 0-99 Skill Ratings ---
        dunk_bonus = min(0.04, zs.get("dunk_m", 0) / max(40.0, tot_fga) * 0.12)
        rim_finishing = _to_rating(fg_rim + dunk_bonus + 0.06 * freq_rim, 0.66, 0.055, base=75, scale=8.5)
        paint_floater = _to_rating(fg_paint + 0.05 * freq_paint, 0.44, 0.050, base=73, scale=8.5)
        mid_range = _to_rating(fg_mid + 0.06 * freq_mid, 0.425, 0.050, base=73, scale=8.5)
        three_vol_score = (0.65 * fg_ab3 + 0.35 * fg_c3) + 0.055 * (freq_c3 + freq_ab3)
        three_point = _to_rating(three_vol_score, 0.378, 0.036, base=75, scale=8.5)
        free_throw = _to_rating(ft_pct, 0.785, 0.075, base=77, scale=8.0)

        creation_metric = usg_rate * (0.55 + 0.70 * pct_unast_2p + 0.45 * pct_unast_3p)
        shot_creation = _to_rating(creation_metric, 0.175, 0.065, base=74, scale=8.5)
        playmaking = _to_rating(ast_rate, 0.145, 0.078, base=73, scale=8.5)
        ball_security = _to_rating(-tov_prob, -0.118, 0.030, base=75, scale=8.0)
        foul_drawing = _to_rating(ftr + 0.25 * usg_rate, 0.295, 0.095, base=74, scale=8.0)

        perim_d_score = stl_rate * 42.0 + 0.30 * dbpm + (0.25 if pos in ("PG", "SG", "SF") else -0.15)
        perimeter_defense = _to_rating(perim_d_score, 0.62, 0.45, base=74, scale=7.5)

        rim_d_score = blk_rate * 36.0 + 0.28 * dbpm + (0.35 if pos in ("C", "PF") else -0.25)
        rim_protection = _to_rating(rim_d_score, 0.65, 0.65, base=72, scale=8.0)

        def_impact = _to_rating(dbpm, 0.0, 1.45, base=74, scale=8.0)
        foul_discipline = _to_rating(-pf_rate, -0.036, 0.011, base=75, scale=7.5)
        off_rebound = _to_rating(orb_rate, 0.048, 0.034, base=71, scale=8.5)
        def_rebound = _to_rating(drb_rate, 0.148, 0.052, base=73, scale=8.5)

        # Stamina based on workload tolerance & age curve
        age_factor = 1.0 - max(0.0, age - 31.0) * 0.025
        stamina = _to_rating(mpg * age_factor, 24.0, 8.5, base=78, scale=7.0, lo=58, hi=98)

        # Composite OVR (MVP ~95-98, All-Star ~87-93, Quality Starter ~79-85, Rotation ~73-78, Bench ~64-72)
        ovr_signal = (
            1.45 * bpm
            + 0.28 * (mpg - 22.0)
            + 18.0 * (ts_pct - 0.568)
            + 14.0 * (usg_rate - 0.185)
        )
        ovr = int(round(_clip(76.0 + ovr_signal * 1.65, 60, 98)))

        # Injury status lookup
        inj = inj_by_id.get(aid) or inj_by_name.get(norm_name)
        if apply_injuries and inj:
            inj_status = inj["status"]
            inj_detail = inj.get("short_comment") or inj.get("long_comment", "")
            play_prob = float(inj["play_prob"])
            health_factor = float(inj["health_factor"])
        else:
            inj_status = "Healthy"
            inj_detail = ""
            play_prob = 1.0
            health_factor = 1.0

        profiles.append(
            PlayerProfile(
                player_id=aid,
                espn_id=aid,
                name=name,
                team=team,
                position=pos,
                pos_weights=_pos_weights_from_primary(pos),
                age=round(age, 1),
                games_played=gp,
                games_started=gs,
                mpg=round(mpg, 1),
                ovr=ovr,
                rim_finishing=rim_finishing,
                paint_floater=paint_floater,
                mid_range=mid_range,
                three_point=three_point,
                free_throw=free_throw,
                shot_creation=shot_creation,
                playmaking=playmaking,
                ball_security=ball_security,
                foul_drawing=foul_drawing,
                perimeter_defense=perimeter_defense,
                rim_protection=rim_protection,
                def_impact=def_impact,
                foul_discipline=foul_discipline,
                off_rebound=off_rebound,
                def_rebound=def_rebound,
                stamina=stamina,
                usg_rate=round(usg_rate, 4),
                tov_prob=round(tov_prob, 4),
                ast_rate=round(ast_rate, 4),
                stl_rate=round(stl_rate, 4),
                blk_rate=round(blk_rate, 4),
                pf_rate=round(pf_rate, 4),
                orb_rate=round(orb_rate, 4),
                drb_rate=round(drb_rate, 4),
                freq_rim=round(freq_rim, 4),
                freq_paint=round(freq_paint, 4),
                freq_mid=round(freq_mid, 4),
                freq_c3=round(freq_c3, 4),
                freq_ab3=round(freq_ab3, 4),
                fg_rim=round(fg_rim, 4),
                fg_paint=round(fg_paint, 4),
                fg_mid=round(fg_mid, 4),
                fg_c3=round(fg_c3, 4),
                fg_ab3=round(fg_ab3, 4),
                ft_pct=round(ft_pct, 4),
                ftr=round(ftr, 4),
                pct_unassisted_2p=round(pct_unast_2p, 4),
                pct_unassisted_3p=round(pct_unast_3p, 4),
                obpm=round(obpm, 2),
                dbpm=round(dbpm, 2),
                bpm=round(bpm, 2),
                ts_pct=round(ts_pct, 4),
                ppg=round(ppg, 1),
                rpg=round(rpg, 1),
                apg=round(apg, 1),
                recent_games_n=recent_n,
                recent_mpg=round(recent_mpg, 1),
                recent_ppg=round(recent_ppg, 1),
                recent_ts_pct=round(recent_ts, 4),
                recent_3p_pct=round(recent_3p, 4),
                recent_starts_l5=recent_starts_l5,
                recent_form_off=round(recent_form_off, 4),
                recent_form_usg=round(recent_form_usg, 4),
                injury_status=inj_status,
                injury_detail=inj_detail[:220],
                play_prob=round(play_prob, 3),
                health_factor=round(health_factor, 3),
                depth_rank=depth_rank,
            )
        )

    profiles.sort(key=lambda p: (p.team, -p.ovr, -p.mpg))
    return profiles
