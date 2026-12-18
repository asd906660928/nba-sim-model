"""Possession-by-possession 5v5 NBA simulation engine & Monte Carlo forecaster."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import DEFAULT_CALIBRATION_PARAMS
from .lineups import POSITIONS, POS_COMPAT, RotationPlan, build_rotation_plan
from .models import (
    MonteCarloResult,
    PlayerBoxLine,
    PlayerProfile,
    RefereeCrew,
    SingleGameSimResult,
    TeamProfile,
)
from .tactics import TACTICAL_MATRIX, compute_tactical_matchup

PLAY_TYPES = ("pnr", "motion", "drive_kick", "transition", "iso", "post_hub")
PLAY_LABELS_CN = {
    "pnr": "高位挡拆",
    "motion": "传切跑动",
    "drive_kick": "突破分球",
    "transition": "转换快攻",
    "iso": "球星单打",
    "post_hub": "低位/高位策应",
}
ZONE_LABELS_CN = {
    "rim": "篮下终结",
    "paint": "油漆区抛投",
    "mid": "中距离跳投",
    "c3": "底角三分",
    "ab3": "弧顶/侧翼三分",
}


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _format_clock(seconds_left: float) -> str:
    s = max(0, int(round(seconds_left)))
    return f"{s // 60}:{s % 60:02d}"


def _weighted_choice(items: List[Any], weights: List[float], rng: random.Random) -> Any:
    total = sum(weights)
    if total <= 0:
        return items[0]
    r = rng.random() * total
    acc = 0.0
    for item, w in zip(items, weights):
        acc += w
        if r <= acc:
            return item
    return items[-1]


def _select_lineup(
    plan: RotationPlan,
    quarter: int,
    clock_left: float,
    score_diff: int,
    played_sec: Dict[str, float],
    fatigue: Dict[str, float],
    fouls: Dict[str, int],
    current_on_court: List[PlayerProfile],
    stagger_stars: bool,
) -> List[PlayerProfile]:
    """Choose the 5 active players on the court according to quarter, score, foul trouble, fatigue & target minutes."""
    elapsed_game_min = (quarter - 1) * 12.0 + (720.0 - clock_left) / 60.0 if quarter <= 4 else 48.0
    frac_elapsed = _clip(elapsed_game_min / 48.0, 0.02, 1.0)

    # Foul trouble thresholds by quarter
    def _in_foul_trouble(pid: str) -> bool:
        pf = fouls[pid]
        if pf >= 6:
            return True
        if quarter == 1 and pf >= 2:
            return True
        if quarter == 2 and pf >= 3:
            return True
        if quarter == 3 and pf >= 4:
            return True
        if quarter == 4 and clock_left > 270.0 and pf >= 5:
            return True
        return False

    eligible = [p for p in plan.active_players if fouls[p.player_id] < 6]
    if len(eligible) < 5:
        eligible = list(plan.active_players)

    starter_ids = {p.player_id for p in plan.starters}
    deep_ids = {p.player_id for p in plan.deep_bench}
    current_ids = {p.player_id for p in current_on_court}

    is_garbage_time = (quarter == 4 and clock_left <= 300.0 and abs(score_diff) >= 22)
    is_clutch = ((quarter == 4 and clock_left <= 330.0 and abs(score_diff) <= 13) or quarter >= 5)
    is_opener = (quarter in (1, 3) and clock_left >= 690.0)

    # Opening tip of Q1 and Q3: play healthy Starting 5 (unless in severe foul trouble in Q3)
    if is_opener:
        picks = [p for p in plan.starters if fouls[p.player_id] < (4 if quarter == 3 else 6)]
        if len(picks) == 5:
            return picks

    # Garbage time: pull starters, play bench + deep bench
    if is_garbage_time:
        non_starters = [p for p in eligible if p.player_id not in starter_ids]
        if len(non_starters) >= 5:
            non_starters.sort(key=lambda p: (played_sec[p.player_id], -p.ovr))
            return non_starters[:5]

    # Clutch time: prioritize closing 5 (starters / top 5 OVR) unless fouled out
    if is_clutch:
        clutch_pool = [p for p in eligible if p.player_id not in deep_ids]
        if len(clutch_pool) < 5:
            clutch_pool = eligible
        # Assign best 5 across positions
        selected: List[PlayerProfile] = []
        used: set[str] = set()
        for slot in ("C", "PG", "PF", "SG", "SF"):
            cands = [p for p in clutch_pool if p.player_id not in used]
            if not cands:
                break
            best = max(
                cands,
                key=lambda p: (
                    (18.0 if p.player_id in starter_ids else 0.0)
                    + (p.ovr - 70) * 1.4
                    - fatigue[p.player_id] * 14.0
                    + 12.0 * POS_COMPAT[slot].get(p.position, 0.2)
                ),
            )
            selected.append(best)
            used.add(best.player_id)
        return selected[:5]

    # Regular rotation minutes-tracking selection
    rot_pool = [p for p in eligible if p.player_id not in deep_ids]
    if len(rot_pool) < 5:
        rot_pool = eligible

    # Identify top 2 primary creators for star staggering
    sorted_creators = sorted(plan.starters, key=lambda p: p.usg_rate + 0.5 * p.ast_rate, reverse=True)
    primary_creators = {p.player_id for p in sorted_creators[:2]}

    scores: Dict[str, float] = {}
    for p in rot_pool:
        pid = p.player_id
        tgt_min = max(4.0, plan.target_minutes.get(pid, 6.0))
        played_min = played_sec[pid] / 60.0
        expected_by_now = tgt_min * frac_elapsed
        # Positive deficit => player is behind target minutes and should be on floor
        min_deficit = expected_by_now - played_min

        # Penalize heavily if already over target or exhausted or in foul trouble
        ft_pen = -38.0 if _in_foul_trouble(pid) else 0.0
        over_pen = -15.0 if played_min > tgt_min + 2.5 else 0.0
        fat_pen = -fatigue[pid] * 26.0
        # Small hysteresis bonus to prevent unrealistic 30-second hockey-line subbing
        stay_bonus = 2.2 if (pid in current_ids and fatigue[pid] < 0.42 and not _in_foul_trouble(pid)) else 0.0

        # Quarter rhythm: starters favored early Q1/Q3 and late Q2/Q4; bench favored late Q1/early Q2 & late Q3/early Q4
        is_bench_window = (
            (quarter in (1, 3) and clock_left < 240.0)
            or (quarter in (2, 4) and clock_left > 390.0)
        )
        window_adj = 0.0
        if is_bench_window:
            window_adj = -3.8 if pid in starter_ids else +3.5
        else:
            window_adj = +3.2 if pid in starter_ids else -2.2

        scores[pid] = min_deficit * 2.4 + fat_pen + ft_pen + over_pen + stay_bonus + window_adj

    # Pick 5 players with positional balance + optional star staggering
    selected = []
    used = set()
    for slot in ("C", "PG", "PF", "SG", "SF"):
        cands = [p for p in rot_pool if p.player_id not in used]
        if not cands:
            break
        best = max(
            cands,
            key=lambda p: scores[p.player_id] + 9.5 * POS_COMPAT[slot].get(p.position, 0.2),
        )
        selected.append(best)
        used.add(best.player_id)

    # Star staggering: ensure at least 1 of the team's top 2 creators is on court if rested & not in foul trouble
    if stagger_stars and not any(p.player_id in primary_creators for p in selected):
        avail_stars = [
            p for p in rot_pool
            if p.player_id in primary_creators and p.player_id not in used and not _in_foul_trouble(p.player_id) and fatigue[p.player_id] < 0.55
        ]
        if avail_stars:
            star = max(avail_stars, key=lambda p: scores[p.player_id])
            # Replace the lowest-scoring guard/wing in selected
            rep_idx = min(
                range(len(selected)),
                key=lambda i: scores[selected[i].player_id] + (8.0 if selected[i].position == "C" else 0.0),
            )
            selected[rep_idx] = star

    return selected[:5]


def _match_defender(shooter: PlayerProfile, defenders: List[PlayerProfile], rng: random.Random) -> PlayerProfile:
    """Match shooter to a realistic on-court defender (primary positional match + switching/help)."""
    weights = [
        max(0.08, POS_COMPAT[shooter.position].get(d.position, 0.15) ** 2 + 0.10)
        for d in defenders
    ]
    return _weighted_choice(defenders, weights, rng)


def simulate_single_game(
    home_team: TeamProfile,
    away_team: TeamProfile,
    home_plan: RotationPlan,
    away_plan: RotationPlan,
    ref_crew: RefereeCrew,
    params: Optional[Dict[str, float]] = None,
    seed: Optional[int] = None,
    record_pbp: bool = False,
    market_prior: Optional[Dict[str, float]] = None,
) -> SingleGameSimResult:
    """Run one complete 48-minute (+OT) possession-by-possession 5v5 basketball simulation."""
    rng = random.Random(seed)
    p_cfg = dict(DEFAULT_CALIBRATION_PARAMS)
    if params:
        p_cfg.update(params)

    mp = market_prior or {}
    mp_pace_delta = float(mp.get("pace_delta", 0.0))
    mp_fg_home = float(mp.get("home_fg_delta", 0.0))
    mp_fg_away = float(mp.get("away_fg_delta", 0.0))

    # Precompute team-level modifiers
    pace_cal = p_cfg["pace_cal_mult"]
    fg2_off = p_cfg["fg2_cal_offset"]
    fg3_off = p_cfg["fg3_cal_offset"]
    three_rate_m = p_cfg["three_rate_mult"]
    foul_cal = p_cfg["foul_cal_mult"]
    tov_cal = p_cfg["tov_cal_mult"]
    orb_cal = p_cfg["orb_cal_mult"]
    hca_fg = p_cfg["home_court_fg_boost"]
    hca_def = p_cfg["home_court_def_boost"]
    ref_w = p_cfg["referee_effect_weight"]
    tac_w = p_cfg["tactical_matchup_weight"]
    def_w = p_cfg["defense_impact_weight"]
    playm_w = p_cfg["playmaking_boost_weight"]
    form_w = p_cfg["recent_form_weight"]
    fat_scale = p_cfg["fatigue_penalty_scale"]
    b2b_pen = p_cfg["b2b_penalty"]
    alt_pen = p_cfg["altitude_penalty"]
    res_w = p_cfg["team_residual_weight"]
    sys_w = p_cfg["team_system_weight"]
    usg_exp = p_cfg["star_usage_concentration"]

    # Referee crew scaled effects
    crew_foul_m = 1.0 + ref_w * (ref_crew.foul_rate_mult - 1.0)
    crew_fta_m = 1.0 + ref_w * (ref_crew.fta_rate_mult - 1.0)
    crew_pace_m = 1.0 + ref_w * (ref_crew.pace_mult - 1.0)
    crew_home_bias = ref_w * ref_crew.home_whistle_bias  # >0 favors home

    # Rest / B2B / Altitude / Travel context
    home_rest_pen = b2b_pen if home_team.rest_days == 0 else (0.004 if home_team.games_in_last_4 >= 3 else 0.0)
    away_rest_pen = b2b_pen if away_team.rest_days == 0 else (0.004 if away_team.games_in_last_4 >= 3 else 0.0)
    if away_team.travel_miles >= 1800 and away_team.rest_days == 0:
        away_rest_pen += 0.005

    visitor_alt_pen = 0.0
    if home_team.altitude_ft >= 4000:
        visitor_alt_pen = alt_pen * (1.2 if home_team.altitude_ft >= 5000 else 0.9)

    # Expected game pace -> base seconds per possession cycle
    raw_pace = (
        0.5 * (home_team.pace + away_team.pace)
        + 0.5 * (home_team.pace_residual + away_team.pace_residual)
        + mp_pace_delta
    ) * crew_pace_m * pace_cal
    raw_pace = _clip(raw_pace, 88.0, 113.0)
    # Account for ~11.2% offensive rebound extra shot cycles within possessions
    base_poss_sec = (2880.0 / (2.0 * raw_pace)) / 1.115

    # Initialize player box lines, played time, fatigue, fouls
    teams_arr = [away_team, home_team]  # index 0 = away, 1 = home
    plans_arr = [away_plan, home_plan]
    box_maps: List[Dict[str, PlayerBoxLine]] = [{}, {}]
    played_sec: List[Dict[str, float]] = [{}, {}]
    fatigue_map: List[Dict[str, float]] = [{}, {}]
    fouls_map: List[Dict[str, int]] = [{}, {}]

    for side in (0, 1):
        starter_ids = {p.player_id for p in plans_arr[side].starters}
        for p in plans_arr[side].active_players:
            box_maps[side][p.player_id] = PlayerBoxLine(
                player_id=p.player_id,
                name=p.name,
                team=teams_arr[side].team,
                position=p.position,
                is_starter=p.player_id in starter_ids,
            )
            played_sec[side][p.player_id] = 0.0
            fatigue_map[side][p.player_id] = 0.05 if teams_arr[side].rest_days == 0 else 0.0
            fouls_map[side][p.player_id] = 0

    scores = [0, 0]
    poss_counts = [0, 0]
    quarters_scores: List[List[int]] = [[], []]
    play_counts = [
        {pt: 0 for pt in PLAY_TYPES},
        {pt: 0 for pt in PLAY_TYPES},
    ]
    pbp_log: List[Dict[str, Any]] = []
    wp_timeline: List[Dict[str, Any]] = []

    # Opening tip: slightly favor team with taller/higher-rebounding center
    c_away = plans_arr[0].starters[-1].def_rebound
    c_home = plans_arr[1].starters[-1].def_rebound
    jump_home_prob = _clip(0.50 + (c_home - c_away) * 0.008, 0.35, 0.65)
    opening_winner = 1 if rng.random() < jump_home_prob else 0

    on_court: List[List[PlayerProfile]] = [list(plans_arr[0].starters), list(plans_arr[1].starters)]

    quarter = 1
    while True:
        period_len = 720.0 if quarter <= 4 else 300.0
        clock = period_len
        q_start_scores = [scores[0], scores[1]]
        team_fouls_q = [0, 0]
        since_sub_sec = 0.0

        # Quarter opening possession arrow
        if quarter == 1:
            off_side = opening_winner
        elif quarter in (2, 3):
            off_side = 1 - opening_winner
        elif quarter == 4:
            off_side = opening_winner
        else:
            off_side = 1 if rng.random() < jump_home_prob else 0

        # Refresh starting lineups at start of Q1/Q3/OT
        if quarter in (1, 3) or quarter >= 5:
            for side in (0, 1):
                on_court[side] = _select_lineup(
                    plans_arr[side], quarter, clock,
                    scores[side] - scores[1 - side],
                    played_sec[side], fatigue_map[side], fouls_map[side],
                    on_court[side], teams_arr[side].coach.stagger_stars,
                )

        prev_live_turnover = False
        prev_def_rebound = False

        while clock > 0.5:
            def_side = 1 - off_side
            off_t = teams_arr[off_side]
            def_t = teams_arr[def_side]
            off_5 = on_court[off_side]
            def_5 = on_court[def_side]

            # Substitution check periodically (~35-45s or foul-out)
            if since_sub_sec >= 36.0 or any(fouls_map[s][p.player_id] >= 6 for s in (0, 1) for p in on_court[s]):
                for side in (0, 1):
                    on_court[side] = _select_lineup(
                        plans_arr[side], quarter, clock,
                        scores[side] - scores[1 - side],
                        played_sec[side], fatigue_map[side], fouls_map[side],
                        on_court[side], teams_arr[side].coach.stagger_stars,
                    )
                off_5 = on_court[off_side]
                def_5 = on_court[def_side]
                since_sub_sec = 0.0

            is_clutch = (quarter >= 4 and clock <= 180.0 and abs(scores[1] - scores[0]) <= 8)
            is_end_foul_situation = (
                quarter >= 4 and clock <= 42.0 and 2 <= (scores[off_side] - scores[def_side]) <= 7
            )

            # Intentional foul by trailing team in final 42 seconds
            if is_end_foul_situation:
                dur = min(clock, rng.uniform(2.5, 5.5))
                clock = max(0.0, clock - dur)
                since_sub_sec += dur
                for s in (0, 1):
                    for pl in on_court[s]:
                        box_maps[s][pl.player_id].seconds += dur
                        played_sec[s][pl.player_id] += dur

                fouler = rng.choice(def_5)
                fouls_map[def_side][fouler.player_id] += 1
                box_maps[def_side][fouler.player_id].pf += 1
                team_fouls_q[def_side] += 1
                # Trailing team tries to foul weakest FT shooter or primary ball handler
                shooter = max(off_5, key=lambda p: p.usg_rate + 0.02 * rng.random())
                poss_counts[off_side] += 1
                pts_gained = 0
                made_last = False
                for ft_i in range(2):
                    box_maps[off_side][shooter.player_id].fta += 1
                    if rng.random() < shooter.ft_pct:
                        box_maps[off_side][shooter.player_id].ftm += 1
                        box_maps[off_side][shooter.player_id].pts += 1
                        pts_gained += 1
                        made_last = (ft_i == 1)
                scores[off_side] += pts_gained
                for pl in off_5:
                    box_maps[off_side][pl.player_id].plus_minus += pts_gained
                for pl in def_5:
                    box_maps[def_side][pl.player_id].plus_minus -= pts_gained
                if record_pbp:
                    pbp_log.append({
                        "q": quarter, "clock": _format_clock(clock),
                        "team": off_t.team, "play": "战术犯规",
                        "text": f"{def_t.team} {fouler.name}战术犯规，{shooter.name} 2罚{pts_gained}中",
                        "home_score": scores[1], "away_score": scores[0],
                    })
                if not made_last:
                    # Live rebound on missed 2nd FT
                    orb_w = sum(p.orb_rate for p in off_5) * 0.55
                    drb_w = sum(p.drb_rate for p in def_5)
                    if rng.random() < orb_w / (orb_w + drb_w):
                        rebber = _weighted_choice(off_5, [p.orb_rate for p in off_5], rng)
                        box_maps[off_side][rebber.player_id].orb += 1
                        continue
                    else:
                        rebber = _weighted_choice(def_5, [p.drb_rate for p in def_5], rng)
                        box_maps[def_side][rebber.player_id].drb += 1
                off_side = def_side
                prev_live_turnover = False
                prev_def_rebound = False
                continue

            # Start a new possession (may have multiple shot cycles if offensive rebounds occur)
            poss_counts[off_side] += 1
            is_orb_reset = False

            # Select coach offensive play-call
            c_off = off_t.coach
            c_def = def_t.coach
            active_def_scheme = c_def.def_scheme_alt if is_clutch else c_def.def_scheme

            p_weights = [
                c_off.play_pnr * (c_off.clutch_iso_boost if is_clutch else 1.0),
                c_off.play_motion * (0.85 if is_clutch else 1.0),
                c_off.play_drive_kick,
                c_off.play_transition * (
                    2.6 * c_off.transition_push if prev_live_turnover
                    else (1.35 * c_off.transition_push if prev_def_rebound else 0.55)
                ) * (0.65 if is_clutch else 1.0),
                c_off.play_iso * (c_off.clutch_iso_boost * 1.35 if is_clutch else 1.0),
                c_off.play_post_hub,
            ]
            play_type = _weighted_choice(list(PLAY_TYPES), p_weights, rng)
            play_counts[off_side][play_type] += 1
            prev_live_turnover = False
            prev_def_rebound = False

            tac = TACTICAL_MATRIX.get((play_type, active_def_scheme), {})

            # Possession loop (repeats on offensive rebounds or non-bonus fouls)
            cycle_guard = 0
            while clock > 0.5 and cycle_guard < 5:
                cycle_guard += 1
                # Determine possession duration
                if is_orb_reset:
                    dur = rng.gauss(8.5, 2.5)
                    dur = _clip(dur, 3.0, 14.0)
                elif play_type == "transition":
                    dur = rng.gauss(base_poss_sec * 0.62, 2.2)
                    dur = _clip(dur, 4.0, 13.0)
                elif is_clutch:
                    dur = rng.gauss(base_poss_sec * 1.18, 3.2)
                    dur = _clip(dur, 7.0, 23.0)
                else:
                    dur = rng.gauss(base_poss_sec * 1.04, 3.4)
                    dur = _clip(dur, 5.5, 23.5)

                if dur > clock:
                    dur = clock
                clock = max(0.0, clock - dur)
                since_sub_sec += dur

                # Update played seconds and dynamic fatigue/recovery for all players
                for s in (0, 1):
                    on_ids = {pl.player_id for pl in on_court[s]}
                    alt_fat_mult = 1.18 if (s == 0 and home_team.altitude_ft >= 4000) else 1.0
                    b2b_fat_mult = 1.15 if teams_arr[s].rest_days == 0 else 1.0
                    for pl in plans_arr[s].active_players:
                        pid = pl.player_id
                        if pid in on_ids:
                            box_maps[s][pid].seconds += dur
                            played_sec[s][pid] += dur
                            # Stamina 95 drains ~0.022/min, stamina 65 drains ~0.042/min
                            drain_rate = (0.048 - 0.00028 * pl.stamina) * (dur / 60.0) * alt_fat_mult * b2b_fat_mult
                            fatigue_map[s][pid] = min(1.0, fatigue_map[s][pid] + drain_rate)
                        else:
                            # Bench recovery (~0.068/min)
                            fatigue_map[s][pid] = max(0.0, fatigue_map[s][pid] - 0.068 * (dur / 60.0))

                # 1. Turnover check
                avg_tov = sum(p.tov_prob * p.usg_rate for p in off_5) / max(0.01, sum(p.usg_rate for p in off_5))
                def_stl_sum = sum(p.stl_rate for p in def_5)
                # League avg 5-man stl_rate sum ~ 0.074 + team forced-turnover scheme factor
                stl_pressure = 1.0 + def_w * ((def_stl_sum / 0.074) - 1.0) * 0.42
                sys_tov_pressure = 1.0 + sys_w * _clip((def_t.opp_tov_pct - 13.5) / 28.0, -0.15, 0.18)
                tac_tov = 1.0 + tac_w * (tac.get("tov_mult", 1.0) - 1.0)
                avg_off_fat = sum(fatigue_map[off_side][p.player_id] for p in off_5) / 5.0
                tov_prob = _clip(
                    avg_tov * stl_pressure * sys_tov_pressure * tac_tov * tov_cal * (1.0 + 0.14 * avg_off_fat * fat_scale),
                    0.04, 0.28,
                )
                if rng.random() < tov_prob:
                    # Turnover! Pick offending player weighted by usage * tov_prob
                    tov_player = _weighted_choice(off_5, [p.usg_rate * p.tov_prob for p in off_5], rng)
                    box_maps[off_side][tov_player.player_id].tov += 1
                    is_steal = rng.random() < 0.58
                    if is_steal:
                        stealer = _weighted_choice(def_5, [p.stl_rate for p in def_5], rng)
                        box_maps[def_side][stealer.player_id].stl += 1
                        prev_live_turnover = True
                        if record_pbp:
                            pbp_log.append({
                                "q": quarter, "clock": _format_clock(clock),
                                "team": off_t.team, "play": PLAY_LABELS_CN[play_type],
                                "text": f"{tov_player.name}失误，{def_t.team} {stealer.name}完成抢断！",
                                "home_score": scores[1], "away_score": scores[0],
                            })
                    else:
                        if record_pbp:
                            pbp_log.append({
                                "q": quarter, "clock": _format_clock(clock),
                                "team": off_t.team, "play": PLAY_LABELS_CN[play_type],
                                "text": f"{tov_player.name}传球/进攻失误",
                                "home_score": scores[1], "away_score": scores[0],
                            })
                    break

                # 2. Non-shooting defensive foul check (bonus free throws if >=5 team fouls in quarter!)
                # Home whistle bias: if off_side==1 (home on offense), away defends -> more fouls on away!
                bias_mult = (1.0 + crew_home_bias) if off_side == 1 else (1.0 - crew_home_bias)
                def_pf_ratio = (sum(p.pf_rate for p in def_5) / 5.0) / 0.036
                tac_foul = 1.0 + tac_w * (tac.get("foul_mult", 1.0) - 1.0)
                non_shoot_foul_prob = _clip(
                    0.070 * def_pf_ratio * crew_foul_m * bias_mult * tac_foul * foul_cal,
                    0.020, 0.16,
                )
                if rng.random() < non_shoot_foul_prob:
                    fouler = _weighted_choice(def_5, [p.pf_rate for p in def_5], rng)
                    fouls_map[def_side][fouler.player_id] += 1
                    box_maps[def_side][fouler.player_id].pf += 1
                    team_fouls_q[def_side] += 1
                    in_bonus = team_fouls_q[def_side] >= 5 or (clock <= 120.0 and team_fouls_q[def_side] >= 2)
                    if in_bonus:
                        shooter = _weighted_choice(off_5, [p.usg_rate * (0.6 + p.ftr) for p in off_5], rng)
                        pts_ft = 0
                        made_last = False
                        for fi in range(2):
                            box_maps[off_side][shooter.player_id].fta += 1
                            if rng.random() < shooter.ft_pct:
                                box_maps[off_side][shooter.player_id].ftm += 1
                                box_maps[off_side][shooter.player_id].pts += 1
                                pts_ft += 1
                                made_last = (fi == 1)
                        scores[off_side] += pts_ft
                        for pl in off_5:
                            box_maps[off_side][pl.player_id].plus_minus += pts_ft
                        for pl in def_5:
                            box_maps[def_side][pl.player_id].plus_minus -= pts_ft
                        if record_pbp:
                            pbp_log.append({
                                "q": quarter, "clock": _format_clock(clock),
                                "team": off_t.team, "play": "Bonus罚球",
                                "text": f"{def_t.team} {fouler.name}犯规进入罚球红利(第{team_fouls_q[def_side]}犯)，{shooter.name} 2罚{pts_ft}中",
                                "home_score": scores[1], "away_score": scores[0],
                            })
                        if not made_last:
                            orb_w = sum(p.orb_rate for p in off_5) * 0.50 * orb_cal
                            drb_w = sum(p.drb_rate for p in def_5)
                            if rng.random() < orb_w / (orb_w + drb_w):
                                rebber = _weighted_choice(off_5, [p.orb_rate for p in off_5], rng)
                                box_maps[off_side][rebber.player_id].orb += 1
                                is_orb_reset = True
                                continue
                            else:
                                rebber = _weighted_choice(def_5, [p.drb_rate for p in def_5], rng)
                                box_maps[def_side][rebber.player_id].drb += 1
                                prev_def_rebound = True
                        break
                    else:
                        # Side out of bounds — continue possession on short clock
                        is_orb_reset = True
                        continue

                # 3. Select Shooter weighted by usage, play-type fit, recent form & stamina
                shooter_weights: List[float] = []
                for pl in off_5:
                    base_u = (pl.usg_rate ** usg_exp) * (1.0 + form_w * (pl.recent_form_usg - 1.0))
                    fat_u = 1.0 - 0.12 * fatigue_map[off_side][pl.player_id] * fat_scale
                    # Play-type affinity
                    if play_type == "iso":
                        aff = 0.55 + 0.014 * max(0, pl.shot_creation - 55) + (0.25 if is_clutch and pl.ovr >= 84 else 0.0)
                    elif play_type == "pnr":
                        aff = 0.75 + 0.010 * max(0, pl.shot_creation - 60) + (0.20 if pl.position == "C" else 0.0)
                    elif play_type == "motion":
                        aff = 0.75 + 0.012 * max(0, pl.three_point - 60)
                    elif play_type == "post_hub":
                        aff = 1.45 if pl.position in ("C", "PF") else 0.75
                    elif play_type == "transition":
                        aff = 0.80 + 0.008 * max(0, pl.rim_finishing - 60) + (0.15 if pl.position in ("PG", "SG", "SF") else 0.0)
                    else:
                        aff = 1.0
                    shooter_weights.append(max(0.02, base_u * fat_u * aff))

                shooter = _weighted_choice(off_5, shooter_weights, rng)
                defender = _match_defender(shooter, def_5, rng)

                # 4. Select Shot Zone (rim, paint, mid, c3, ab3)
                tac_3m = 1.0 + tac_w * (tac.get("three_freq_mult", 1.0) - 1.0)
                tac_rm = 1.0 + tac_w * (tac.get("rim_freq_mult", 1.0) - 1.0)
                t_3_emph = c_off.three_point_emphasis * three_rate_m * tac_3m
                if is_orb_reset:
                    # Putbacks happen much more often at the rim
                    z_weights = [
                        shooter.freq_rim * 1.95 * tac_rm,
                        shooter.freq_paint * 1.35,
                        shooter.freq_mid * 0.55,
                        shooter.freq_c3 * 0.85 * t_3_emph,
                        shooter.freq_ab3 * 0.70 * t_3_emph,
                    ]
                else:
                    z_weights = [
                        shooter.freq_rim * tac_rm,
                        shooter.freq_paint,
                        shooter.freq_mid,
                        shooter.freq_c3 * t_3_emph,
                        shooter.freq_ab3 * t_3_emph,
                    ]
                zone = _weighted_choice(["rim", "paint", "mid", "c3", "ab3"], z_weights, rng)
                is_three = zone in ("c3", "ab3")

                # 5. Compute True Make Probability before shooting foul
                if zone == "rim":
                    base_fg = shooter.fg_rim
                    tac_fg = tac.get("rim_fg", 0.0)
                elif zone == "paint":
                    base_fg = shooter.fg_paint
                    tac_fg = 0.6 * tac.get("rim_fg", 0.0) + 0.4 * tac.get("mid_fg", 0.0)
                elif zone == "mid":
                    base_fg = shooter.fg_mid
                    tac_fg = tac.get("mid_fg", 0.0)
                elif zone == "c3":
                    base_fg = shooter.fg_c3
                    tac_fg = tac.get("three_fg", 0.0)
                else:
                    base_fg = shooter.fg_ab3
                    tac_fg = tac.get("three_fg", 0.0)

                # Teammate playmaking boost on assisted-type looks
                teammates = [p for p in off_5 if p.player_id != shooter.player_id]
                tm_ast_avg = sum(p.ast_rate for p in teammates) / 4.0
                assist_share = (1.0 - shooter.pct_unassisted_3p) if is_three else (1.0 - shooter.pct_unassisted_2p)
                playmaking_delta = playm_w * (tm_ast_avg - 0.145) * 0.24 * assist_share

                # 5-man Defense impact
                if zone in ("rim", "paint"):
                    # Rim protection comes from top 2 interior defenders + primary defender
                    rim_prot_avg = max(d.rim_protection for d in def_5) * 0.55 + (sum(d.rim_protection for d in def_5) / 5.0) * 0.45
                    def_dbpm_avg = sum(d.dbpm for d in def_5) / 5.0
                    def_delta = -def_w * ((rim_prot_avg - 72.0) * 0.0022 + def_dbpm_avg * 0.0085)
                else:
                    perim_avg = defender.perimeter_defense * 0.60 + (sum(d.perimeter_defense for d in def_5) / 5.0) * 0.40
                    def_dbpm_avg = sum(d.dbpm for d in def_5) / 5.0
                    def_delta = -def_w * ((perim_avg - 74.0) * 0.0018 + def_dbpm_avg * 0.0070)

                # 5-man team offensive & defensive system execution (captures spacing, help rotations & coaching)
                team_sys_delta = sys_w * (
                    ((off_t.ortg - 114.5) + (def_t.drtg - 114.5)) * 0.0018
                    + (def_t.opp_efg_pct - 0.545) * 0.35
                    + (off_t.coach.coach_iq_rating - def_t.coach.coach_iq_rating) * 0.00035
                )

                # Team learned residual chemistry/system corrections
                team_res_delta = res_w * (off_t.off_residual + def_t.def_residual)

                # Mild NBA score-effect focus (prevents unrealistic runaway variance; aligns margin_std ~13.5)
                score_gap = scores[off_side] - scores[def_side]
                score_effect_delta = 0.0
                if abs(score_gap) >= 10:
                    eff_mag = min(18.0, abs(score_gap) - 10.0) * 0.00075
                    score_effect_delta = -eff_mag if score_gap > 0 else eff_mag

                # Form, Fatigue, Rest/B2B, Altitude, Home-Court Advantage
                form_delta = form_w * shooter.recent_form_off
                fat_val = fatigue_map[off_side][shooter.player_id]
                fat_delta = -0.055 * max(0.0, fat_val - 0.22) * fat_scale - (1.0 - shooter.health_factor) * 0.35
                rest_delta = -(home_rest_pen if off_side == 1 else away_rest_pen)
                alt_delta = -visitor_alt_pen if off_side == 0 else 0.0
                hca_delta = hca_fg if off_side == 1 else -hca_def
                cal_delta = fg3_off if is_three else fg2_off
                market_fg_delta = mp_fg_home if off_side == 1 else mp_fg_away

                make_prob = _clip(
                    base_fg
                    + tac_w * tac_fg
                    + playmaking_delta
                    + def_delta
                    + team_sys_delta
                    + team_res_delta
                    + score_effect_delta
                    + form_delta
                    + fat_delta
                    + rest_delta
                    + alt_delta
                    + hca_delta
                    + cal_delta
                    + market_fg_delta,
                    0.12,
                    0.85,
                )

                # 6. Shooting Foul check (heavily influenced by referee crew + shooter FTr + zone!)
                base_sf = {"rim": 0.178, "paint": 0.125, "mid": 0.068, "c3": 0.016, "ab3": 0.022}[zone]
                shooter_ftr_m = _clip(shooter.ftr / 0.245, 0.45, 2.25)
                def_foul_m = _clip(defender.pf_rate / 0.036, 0.60, 1.65)
                sf_prob = _clip(
                    base_sf * shooter_ftr_m * def_foul_m * crew_foul_m * crew_fta_m * bias_mult * tac_foul * foul_cal,
                    0.005, 0.46,
                )

                if rng.random() < sf_prob:
                    fouls_map[def_side][defender.player_id] += 1
                    box_maps[def_side][defender.player_id].pf += 1
                    team_fouls_q[def_side] += 1

                    # And-1 check
                    and1_prob = make_prob * (0.42 if zone == "rim" else (0.30 if not is_three else 0.24))
                    is_and1 = rng.random() < and1_prob
                    pts_scored = 0
                    ft_count = 1 if is_and1 else (3 if is_three else 2)

                    if is_and1:
                        box_maps[off_side][shooter.player_id].fga += 1
                        box_maps[off_side][shooter.player_id].fgm += 1
                        if is_three:
                            box_maps[off_side][shooter.player_id].fg3a += 1
                            box_maps[off_side][shooter.player_id].fg3m += 1
                        fg_pts = 3 if is_three else 2
                        box_maps[off_side][shooter.player_id].pts += fg_pts
                        pts_scored += fg_pts
                        # Possible assist on And-1
                        if rng.random() < assist_share * 0.75:
                            assister = _weighted_choice(teammates, [p.ast_rate for p in teammates], rng)
                            box_maps[off_side][assister.player_id].ast += 1

                    ft_made = 0
                    made_last_ft = False
                    for fi in range(ft_count):
                        box_maps[off_side][shooter.player_id].fta += 1
                        if rng.random() < shooter.ft_pct:
                            box_maps[off_side][shooter.player_id].ftm += 1
                            box_maps[off_side][shooter.player_id].pts += 1
                            ft_made += 1
                            pts_scored += 1
                            made_last_ft = (fi == ft_count - 1)

                    scores[off_side] += pts_scored
                    for pl in off_5:
                        box_maps[off_side][pl.player_id].plus_minus += pts_scored
                    for pl in def_5:
                        box_maps[def_side][pl.player_id].plus_minus -= pts_scored

                    if record_pbp:
                        tag = "打成2+1" if (is_and1 and not is_three) else ("打成3+1" if is_and1 else f"{ft_count}罚{ft_made}中")
                        pbp_log.append({
                            "q": quarter, "clock": _format_clock(clock),
                            "team": off_t.team, "play": PLAY_LABELS_CN[play_type],
                            "text": f"{shooter.name}{ZONE_LABELS_CN[zone]}造{defender.name}投篮犯规，{tag} (+{pts_scored})",
                            "home_score": scores[1], "away_score": scores[0],
                        })

                    if not made_last_ft:
                        orb_w = sum(p.orb_rate for p in off_5) * 0.48 * orb_cal
                        drb_w = sum(p.drb_rate for p in def_5)
                        if rng.random() < orb_w / (orb_w + drb_w):
                            rebber = _weighted_choice(off_5, [p.orb_rate for p in off_5], rng)
                            box_maps[off_side][rebber.player_id].orb += 1
                            is_orb_reset = True
                            continue
                        else:
                            rebber = _weighted_choice(def_5, [p.drb_rate for p in def_5], rng)
                            box_maps[def_side][rebber.player_id].drb += 1
                            prev_def_rebound = True
                    break

                # 7. Normal Field Goal Attempt (with block check)
                box_maps[off_side][shooter.player_id].fga += 1
                if is_three:
                    box_maps[off_side][shooter.player_id].fg3a += 1

                # Shot block check (mainly on rim/paint shots)
                blk_mult = {"rim": 1.35, "paint": 0.90, "mid": 0.30, "c3": 0.12, "ab3": 0.10}[zone]
                blk_prob = _clip(sum(d.blk_rate for d in def_5) * 0.65 * blk_mult, 0.002, 0.16)
                is_blocked = rng.random() < blk_prob

                if not is_blocked and rng.random() < make_prob:
                    box_maps[off_side][shooter.player_id].fgm += 1
                    if is_three:
                        box_maps[off_side][shooter.player_id].fg3m += 1
                    fg_pts = 3 if is_three else 2
                    box_maps[off_side][shooter.player_id].pts += fg_pts
                    scores[off_side] += fg_pts
                    for pl in off_5:
                        box_maps[off_side][pl.player_id].plus_minus += fg_pts
                    for pl in def_5:
                        box_maps[def_side][pl.player_id].plus_minus -= fg_pts

                    ast_prob = _clip(assist_share * (0.85 + 1.15 * tm_ast_avg), 0.15, 0.92)
                    assister_name = ""
                    if rng.random() < ast_prob:
                        assister = _weighted_choice(teammates, [p.ast_rate for p in teammates], rng)
                        box_maps[off_side][assister.player_id].ast += 1
                        assister_name = assister.name

                    if record_pbp:
                        ast_txt = f" ({assister_name}助攻)" if assister_name else ""
                        pbp_log.append({
                            "q": quarter, "clock": _format_clock(clock),
                            "team": off_t.team, "play": PLAY_LABELS_CN[play_type],
                            "text": f"{shooter.name}{ZONE_LABELS_CN[zone]}命中{ast_txt} (+{fg_pts})",
                            "home_score": scores[1], "away_score": scores[0],
                        })
                    break
                else:
                    # Missed shot (or blocked!)
                    blocker_name = ""
                    if is_blocked:
                        blocker = _weighted_choice(def_5, [d.blk_rate for d in def_5], rng)
                        box_maps[def_side][blocker.player_id].blk += 1
                        blocker_name = blocker.name

                    # Rebound battle
                    orb_w = sum(p.orb_rate for p in off_5) * c_off.orb_crash_rate * orb_cal
                    drb_w = sum(p.drb_rate for p in def_5)
                    # Long 3PT rebounds bounce slightly more randomly toward offense
                    if is_three:
                        orb_w *= 1.06
                    if rng.random() < orb_w / max(0.01, orb_w + drb_w):
                        rebber = _weighted_choice(off_5, [p.orb_rate for p in off_5], rng)
                        box_maps[off_side][rebber.player_id].orb += 1
                        if record_pbp and is_blocked:
                            pbp_log.append({
                                "q": quarter, "clock": _format_clock(clock),
                                "team": off_t.team, "play": PLAY_LABELS_CN[play_type],
                                "text": f"{shooter.name}{ZONE_LABELS_CN[zone]}被{blocker_name}封盖，{rebber.name}抢下前场篮板",
                                "home_score": scores[1], "away_score": scores[0],
                            })
                        is_orb_reset = True
                        continue
                    else:
                        rebber = _weighted_choice(def_5, [p.drb_rate for p in def_5], rng)
                        box_maps[def_side][rebber.player_id].drb += 1
                        prev_def_rebound = True
                        if record_pbp and is_blocked:
                            pbp_log.append({
                                "q": quarter, "clock": _format_clock(clock),
                                "team": off_t.team, "play": PLAY_LABELS_CN[play_type],
                                "text": f"{shooter.name}{ZONE_LABELS_CN[zone]}遭{blocker_name}大帽，{rebber.name}收下后场篮板",
                                "home_score": scores[1], "away_score": scores[0],
                            })
                        break

            # Track win probability snapshot every ~2 minutes of game clock for PBP report
            if record_pbp and (len(wp_timeline) == 0 or (quarter <= 4 and abs(clock - wp_timeline[-1]["_clock"]) >= 120.0) or quarter != wp_timeline[-1]["q"]):
                rem_min = (max(0, 4 - quarter) * 12.0 + clock / 60.0) if quarter <= 4 else (clock / 60.0)
                margin_now = scores[1] - scores[0]
                sd_rem = max(1.8, 12.2 * math.sqrt(max(0.02, rem_min / 48.0)))
                wp_home = 0.5 * (1.0 + math.erf(margin_now / (sd_rem * math.sqrt(2.0))))
                wp_timeline.append({
                    "q": quarter,
                    "clock": _format_clock(clock),
                    "elapsed_min": round((quarter - 1) * 12.0 + (period_len - clock) / 60.0 if quarter <= 4 else 48.0 + (quarter - 5) * 5.0 + (300.0 - clock) / 60.0, 1),
                    "home_score": scores[1],
                    "away_score": scores[0],
                    "home_win_prob": round(wp_home, 4),
                    "_clock": clock,
                })

            off_side = def_side

        quarters_scores[0].append(scores[0] - q_start_scores[0])
        quarters_scores[1].append(scores[1] - q_start_scores[1])

        if quarter >= 4 and scores[0] != scores[1]:
            break
        quarter += 1
        if quarter > 8:  # Safety cap at 4OT
            if scores[0] == scores[1]:
                scores[1] += 2
            break

    # Finalize box scores & team stat summaries
    def _agg_team(side: int) -> Tuple[List[PlayerBoxLine], Dict[str, Any]]:
        lines = [b for b in box_maps[side].values() if b.seconds > 0]
        lines.sort(key=lambda b: (not b.is_starter, -b.seconds, -b.pts))
        fgm = sum(b.fgm for b in lines)
        fga = sum(b.fga for b in lines)
        fg3m = sum(b.fg3m for b in lines)
        fg3a = sum(b.fg3a for b in lines)
        ftm = sum(b.ftm for b in lines)
        fta = sum(b.fta for b in lines)
        orb = sum(b.orb for b in lines)
        drb = sum(b.drb for b in lines)
        ast = sum(b.ast for b in lines)
        stl = sum(b.stl for b in lines)
        blk = sum(b.blk for b in lines)
        tov = sum(b.tov for b in lines)
        pf = sum(b.pf for b in lines)
        return lines, {
            "pts": scores[side],
            "fgm": fgm, "fga": fga, "fg_pct": round(fgm / max(1, fga), 3),
            "fg3m": fg3m, "fg3a": fg3a, "fg3_pct": round(fg3m / max(1, fg3a), 3),
            "ftm": ftm, "fta": fta, "ft_pct": round(ftm / max(1, fta), 3),
            "orb": orb, "drb": drb, "reb": orb + drb,
            "ast": ast, "stl": stl, "blk": blk, "tov": tov, "pf": pf,
            "possessions": poss_counts[side],
            "play_distribution": play_counts[side],
        }

    away_box, away_stats = _agg_team(0)
    home_box, home_stats = _agg_team(1)

    # Clean internal key from wp_timeline and add final point
    clean_wp = [{k: v for k, v in pt.items() if not k.startswith("_")} for pt in wp_timeline]
    if record_pbp:
        clean_wp.append({
            "q": quarter, "clock": "0:00",
            "elapsed_min": round(48.0 + max(0, quarter - 4) * 5.0, 1),
            "home_score": scores[1], "away_score": scores[0],
            "home_win_prob": 1.0 if scores[1] > scores[0] else 0.0,
        })

    return SingleGameSimResult(
        home_team=home_team.team,
        away_team=away_team.team,
        home_score=scores[1],
        away_score=scores[0],
        quarters_home=quarters_scores[1],
        quarters_away=quarters_scores[0],
        overtime_periods=max(0, quarter - 4),
        possessions_home=poss_counts[1],
        possessions_away=poss_counts[0],
        home_box=home_box,
        away_box=away_box,
        home_starters=[p.name for p in home_plan.starters],
        away_starters=[p.name for p in away_plan.starters],
        home_stats=home_stats,
        away_stats=away_stats,
        play_by_play=pbp_log,
        win_prob_timeline=clean_wp,
        tactical_summary={
            "home_off_vs_away_def": compute_tactical_matchup(home_team, away_team),
            "away_off_vs_home_def": compute_tactical_matchup(away_team, home_team),
        },
    )


def _cover_prob(values: np.ndarray, threshold: float) -> float:
    """Compute probability of beating a line (pushes count as 0.5)."""
    wins = float(np.sum(values > threshold))
    pushes = float(np.sum(values == threshold))
    return round((wins + 0.5 * pushes) / max(1, len(values)), 4)


def run_monte_carlo_game(
    game_id: str,
    game_date: str,
    home_team: TeamProfile,
    away_team: TeamProfile,
    home_roster: List[PlayerProfile],
    away_roster: List[PlayerProfile],
    ref_crew: RefereeCrew,
    params: Dict[str, float],
    model_version: str = "v1.0.0",
    n_sims: int = 200,
    base_seed: int = 42,
    vegas_spread_home: Optional[float] = None,
    vegas_over_under: Optional[float] = None,
    open_spread_home: Optional[float] = None,
    open_over_under: Optional[float] = None,
    open_moneyline_home: Optional[int] = None,
    open_moneyline_away: Optional[int] = None,
    moneyline_home: Optional[int] = None,
    moneyline_away: Optional[int] = None,
    sportsbook_provider: str = "DraftKings",
    use_market_prior: bool = True,
    forced_home_starters: Optional[List[str]] = None,
    forced_away_starters: Optional[List[str]] = None,
    forced_home_active: Optional[set[str]] = None,
    forced_away_active: Optional[set[str]] = None,
    include_pbp: bool = True,
) -> MonteCarloResult:
    """Run N possession-by-possession simulations with stochastic injury sampling & optional opening-line Bayesian prior."""
    p_cfg = dict(DEFAULT_CALIBRATION_PARAMS)
    if params:
        p_cfg.update(params)

    # Deterministic expected Starting 5 & rotation for display & injury report
    det_home_plan = build_rotation_plan(
        home_roster, home_team.coach, deterministic=True,
        forced_starter_ids=forced_home_starters, forced_active_ids=forced_home_active,
    )
    det_away_plan = build_rotation_plan(
        away_roster, away_team.coach, deterministic=True,
        forced_starter_ids=forced_away_starters, forced_active_ids=forced_away_active,
    )

    # Check whether either team has uncertain (Questionable/Day-To-Day/Doubtful) players
    home_uncertain = any(0.001 < p.play_prob < 0.999 for p in home_roster) and forced_home_active is None
    away_uncertain = any(0.001 < p.play_prob < 0.999 for p in away_roster) and forced_away_active is None

    # Resolve opening lines (fallback to current line only if opening line unavailable)
    eff_open_spread = open_spread_home if open_spread_home is not None else vegas_spread_home
    eff_open_ou = open_over_under if open_over_under is not None else vegas_over_under

    w_spread = float(p_cfg.get("market_spread_prior_weight", 0.45)) if use_market_prior else 0.0
    w_total = float(p_cfg.get("market_total_prior_weight", 0.45)) if use_market_prior else 0.0

    # Stage 1: Pure Basketball Pilot Ensemble (measures pure 5v5 expectation before opening-line prior)
    pure_exp_h: Optional[float] = None
    pure_exp_a: Optional[float] = None
    pure_home_wp: Optional[float] = None
    market_prior: Dict[str, float] = {}

    if use_market_prior and ((eff_open_spread is not None and w_spread > 1e-4) or (eff_open_ou is not None and w_total > 1e-4)):
        pilot_n = min(40, max(25, n_sims // 2))
        ph_arr = np.empty(pilot_n, dtype=np.float64)
        pa_arr = np.empty(pilot_n, dtype=np.float64)
        for pi in range(pilot_n):
            ps = base_seed + 104729 + pi * 6151
            rng_p = random.Random(ps ^ 0x3C3C3C)
            hp_p = build_rotation_plan(home_roster, home_team.coach, rng=rng_p, deterministic=False) if home_uncertain else det_home_plan
            ap_p = build_rotation_plan(away_roster, away_team.coach, rng=rng_p, deterministic=False) if away_uncertain else det_away_plan
            pres = simulate_single_game(
                home_team, away_team, hp_p, ap_p, ref_crew, params=p_cfg, seed=ps, record_pbp=False, market_prior=None
            )
            ph_arr[pi] = pres.home_score
            pa_arr[pi] = pres.away_score

        pure_exp_h = round(float(np.mean(ph_arr)), 2)
        pure_exp_a = round(float(np.mean(pa_arr)), 2)
        pure_home_wp = round(float(np.mean(ph_arr > pa_arr)), 4)

        pure_margin = pure_exp_h - pure_exp_a
        pure_total = pure_exp_h + pure_exp_a

        half_margin_fg = 0.0
        if eff_open_spread is not None and w_spread > 0:
            # Spread convention: negative means home favored -> implied home margin = -open_spread_home
            margin_gap = (-eff_open_spread) - pure_margin
            # ~3.2 pts margin shift per +-0.01 symmetric FG% adjustment
            half_margin_fg = _clip((w_spread * margin_gap) / 320.0, -0.032, 0.032)

        pace_delta = 0.0
        total_fg = 0.0
        if eff_open_ou is not None and w_total > 0:
            total_gap = eff_open_ou - pure_total
            # Decompose total prior: 45% game tempo (pace), 55% shooting/defensive efficiency
            pace_delta = _clip((0.45 * w_total * total_gap) / 2.28, -5.5, 5.5)
            total_fg = _clip((0.55 * w_total * total_gap) / 340.0, -0.025, 0.025)

        market_prior = {
            "pace_delta": round(pace_delta, 4),
            "home_fg_delta": round(total_fg + half_margin_fg, 5),
            "away_fg_delta": round(total_fg - half_margin_fg, 5),
            "w_spread": round(w_spread, 4),
            "w_total": round(w_total, 4),
        }

    # Stage 2: Full Possession-by-Possession Monte Carlo Ensemble (with physical opening-line prior if enabled)
    home_scores = np.empty(n_sims, dtype=np.float64)
    away_scores = np.empty(n_sims, dtype=np.float64)
    poss_arr = np.empty(n_sims, dtype=np.float64)
    home_pf_arr = np.empty(n_sims, dtype=np.float64)
    away_pf_arr = np.empty(n_sims, dtype=np.float64)
    home_fta_arr = np.empty(n_sims, dtype=np.float64)
    away_fta_arr = np.empty(n_sims, dtype=np.float64)
    home_3pa_arr = np.empty(n_sims, dtype=np.float64)
    away_3pa_arr = np.empty(n_sims, dtype=np.float64)
    ot_count = 0

    # Accumulate player stat projections across all simulations
    p_proj: Dict[str, Dict[str, Dict[str, float]]] = {home_team.team: {}, away_team.team: {}}
    sim_seeds = [base_seed + i * 7919 for i in range(n_sims)]

    for idx, s in enumerate(sim_seeds):
        rng_inj = random.Random(s ^ 0x5A5A5A)
        h_plan = (
            build_rotation_plan(home_roster, home_team.coach, rng=rng_inj, deterministic=False)
            if home_uncertain else det_home_plan
        )
        a_plan = (
            build_rotation_plan(away_roster, away_team.coach, rng=rng_inj, deterministic=False)
            if away_uncertain else det_away_plan
        )
        res = simulate_single_game(
            home_team, away_team, h_plan, a_plan, ref_crew,
            params=p_cfg, seed=s, record_pbp=False, market_prior=market_prior or None,
        )
        home_scores[idx] = res.home_score
        away_scores[idx] = res.away_score
        poss_arr[idx] = 0.5 * (res.possessions_home + res.possessions_away)
        home_pf_arr[idx] = res.home_stats["pf"]
        away_pf_arr[idx] = res.away_stats["pf"]
        home_fta_arr[idx] = res.home_stats["fta"]
        away_fta_arr[idx] = res.away_stats["fta"]
        home_3pa_arr[idx] = res.home_stats["fg3a"]
        away_3pa_arr[idx] = res.away_stats["fg3a"]
        if res.overtime_periods > 0:
            ot_count += 1

        for tcode, box in ((home_team.team, res.home_box), (away_team.team, res.away_box)):
            bucket = p_proj[tcode]
            for bl in box:
                rec = bucket.setdefault(
                    bl.player_id,
                    {
                        "name": bl.name, "pos": bl.position, "is_starter": 0.0,
                        "apps": 0.0, "min": 0.0, "pts": 0.0, "reb": 0.0, "ast": 0.0,
                        "stl": 0.0, "blk": 0.0, "tov": 0.0, "pf": 0.0,
                        "fgm": 0.0, "fga": 0.0, "fg3m": 0.0, "fg3a": 0.0, "ftm": 0.0, "fta": 0.0,
                    },
                )
                rec["apps"] += 1.0
                rec["is_starter"] += 1.0 if bl.is_starter else 0.0
                rec["min"] += bl.seconds / 60.0
                rec["pts"] += bl.pts
                rec["reb"] += bl.reb
                rec["ast"] += bl.ast
                rec["stl"] += bl.stl
                rec["blk"] += bl.blk
                rec["tov"] += bl.tov
                rec["pf"] += bl.pf
                rec["fgm"] += bl.fgm
                rec["fga"] += bl.fga
                rec["fg3m"] += bl.fg3m
                rec["fg3a"] += bl.fg3a
                rec["ftm"] += bl.ftm
                rec["fta"] += bl.fta

    margins = home_scores - away_scores
    totals = home_scores + away_scores
    exp_h = float(np.mean(home_scores))
    exp_a = float(np.mean(away_scores))
    exp_margin = float(np.mean(margins))
    exp_total = float(np.mean(totals))
    home_wp = float(np.mean(home_scores > away_scores))

    if pure_exp_h is None:
        pure_exp_h = round(exp_h, 2)
        pure_exp_a = round(exp_a, 2)
        pure_home_wp = round(home_wp, 4)

    # Compute exact Monte Carlo ATS & Over/Under cover probabilities
    home_cover_open_prob = _cover_prob(margins + eff_open_spread, 0.0) if eff_open_spread is not None else None
    over_open_prob = _cover_prob(totals, eff_open_ou) if eff_open_ou is not None else None
    home_cover_cur_prob = _cover_prob(margins + vegas_spread_home, 0.0) if vegas_spread_home is not None else None
    over_cur_prob = _cover_prob(totals, vegas_over_under) if vegas_over_under is not None else None

    # Pick the simulation closest to expected score & expected margin as the Representative Play-by-Play Game!
    rep_dict: Dict[str, Any] = {}
    if include_pbp:
        dist = (home_scores - exp_h) ** 2 + (away_scores - exp_a) ** 2 + 1.5 * (margins - exp_margin) ** 2
        best_idx = int(np.argmin(dist))
        rep_seed = sim_seeds[best_idx]
        rep_sim = simulate_single_game(
            home_team, away_team, det_home_plan, det_away_plan, ref_crew,
            params=p_cfg, seed=rep_seed, record_pbp=True, market_prior=market_prior or None,
        )
        rep_dict = {
            "home_score": rep_sim.home_score,
            "away_score": rep_sim.away_score,
            "quarters_home": rep_sim.quarters_home,
            "quarters_away": rep_sim.quarters_away,
            "overtime_periods": rep_sim.overtime_periods,
            "home_stats": rep_sim.home_stats,
            "away_stats": rep_sim.away_stats,
            "home_box": [b.to_dict() for b in rep_sim.home_box],
            "away_box": [b.to_dict() for b in rep_sim.away_box],
            "win_prob_timeline": rep_sim.win_prob_timeline,
            "play_by_play_highlights": _extract_key_pbp(rep_sim.play_by_play),
            "total_pbp_events": len(rep_sim.play_by_play),
        }

    # Format averaged player projections (conditional on playing)
    player_projections: Dict[str, List[Dict[str, Any]]] = {}
    for tcode in (home_team.team, away_team.team):
        rows = []
        for pid, r in p_proj[tcode].items():
            apps = max(1.0, r["apps"])
            if apps < n_sims * 0.10:
                continue
            rows.append({
                "player_id": pid,
                "name": r["name"],
                "pos": r["pos"],
                "start_pct": round(100.0 * r["is_starter"] / n_sims, 1),
                "play_pct": round(100.0 * apps / n_sims, 1),
                "min": round(r["min"] / apps, 1),
                "pts": round(r["pts"] / apps, 1),
                "reb": round(r["reb"] / apps, 1),
                "ast": round(r["ast"] / apps, 1),
                "stl": round(r["stl"] / apps, 1),
                "blk": round(r["blk"] / apps, 1),
                "tov": round(r["tov"] / apps, 1),
                "pf": round(r["pf"] / apps, 1),
                "fg_pct": round(100.0 * r["fgm"] / max(1.0, r["fga"]), 1),
                "fg3_pct": round(100.0 * r["fg3m"] / max(1.0, r["fg3a"]), 1),
                "fg3m": round(r["fg3m"] / apps, 1),
                "fta": round(r["fta"] / apps, 1),
            })
        rows.sort(key=lambda x: (-x["start_pct"], -x["min"], -x["pts"]))
        player_projections[tcode] = rows

    def _inj_list(roster: List[PlayerProfile]) -> List[Dict[str, Any]]:
        out = []
        for p in roster:
            if p.injury_status != "Healthy":
                out.append({
                    "name": p.name, "pos": p.position, "ovr": p.ovr, "mpg": p.mpg,
                    "status": p.injury_status, "play_prob": p.play_prob, "detail": p.injury_detail,
                })
        out.sort(key=lambda x: (-x["ovr"], -x["mpg"]))
        return out

    return MonteCarloResult(
        game_id=game_id,
        date=game_date,
        home_team=home_team.team,
        away_team=away_team.team,
        n_sims=n_sims,
        model_version=model_version,
        home_win_prob=round(home_wp, 4),
        away_win_prob=round(1.0 - home_wp, 4),
        exp_home_score=round(exp_h, 2),
        exp_away_score=round(exp_a, 2),
        exp_margin_home=round(exp_margin, 2),
        exp_total=round(exp_total, 2),
        margin_std=round(float(np.std(margins)), 2),
        total_std=round(float(np.std(totals)), 2),
        home_score_p10=round(float(np.percentile(home_scores, 10)), 1),
        home_score_p90=round(float(np.percentile(home_scores, 90)), 1),
        away_score_p10=round(float(np.percentile(away_scores, 10)), 1),
        away_score_p90=round(float(np.percentile(away_scores, 90)), 1),
        ot_prob=round(ot_count / n_sims, 4),
        exp_possessions=round(float(np.mean(poss_arr)), 2),
        exp_home_pf=round(float(np.mean(home_pf_arr)), 2),
        exp_away_pf=round(float(np.mean(away_pf_arr)), 2),
        exp_home_fta=round(float(np.mean(home_fta_arr)), 2),
        exp_away_fta=round(float(np.mean(away_fta_arr)), 2),
        exp_home_3pa=round(float(np.mean(home_3pa_arr)), 2),
        exp_away_3pa=round(float(np.mean(away_3pa_arr)), 2),
        home_starters=[p.name for p in det_home_plan.starters],
        away_starters=[p.name for p in det_away_plan.starters],
        home_rotation=det_home_plan.summary_rows(),
        away_rotation=det_away_plan.summary_rows(),
        home_injuries=_inj_list(home_roster),
        away_injuries=_inj_list(away_roster),
        referee_crew=ref_crew.to_dict(),
        tactical_matchup={
            "home_off_vs_away_def": compute_tactical_matchup(home_team, away_team),
            "away_off_vs_home_def": compute_tactical_matchup(away_team, home_team),
            "home_context": {
                "coach": home_team.coach.coach_name,
                "rest_days": home_team.rest_days,
                "altitude_ft": home_team.altitude_ft,
                "l10_net_rtg": home_team.recent_net_rtg_l10,
                "record": f"{home_team.wins}-{home_team.losses}",
            },
            "away_context": {
                "coach": away_team.coach.coach_name,
                "rest_days": away_team.rest_days,
                "travel_miles": away_team.travel_miles,
                "l10_net_rtg": away_team.recent_net_rtg_l10,
                "record": f"{away_team.wins}-{away_team.losses}",
            },
        },
        player_projections=player_projections,
        representative_game=rep_dict,
        pure_exp_home_score=pure_exp_h,
        pure_exp_away_score=pure_exp_a,
        pure_home_win_prob=pure_home_wp,
        sportsbook_provider=sportsbook_provider,
        open_spread_home=eff_open_spread,
        open_over_under=eff_open_ou,
        open_moneyline_home=open_moneyline_home,
        open_moneyline_away=open_moneyline_away,
        vegas_spread_home=vegas_spread_home,
        vegas_over_under=vegas_over_under,
        moneyline_home=moneyline_home,
        moneyline_away=moneyline_away,
        home_cover_open_prob=home_cover_open_prob,
        over_open_prob=over_open_prob,
        home_cover_cur_prob=home_cover_cur_prob,
        over_cur_prob=over_cur_prob,
        market_prior_applied=market_prior,
    )


def _extract_key_pbp(pbp: List[Dict[str, Any]], max_events: int = 36) -> List[Dict[str, Any]]:
    """Extract representative game highlights across Q1-Q3 + full clutch sequence in Q4/OT."""
    if len(pbp) <= max_events:
        return pbp
    early = [e for e in pbp if e["q"] < 4]
    late = [e for e in pbp if e["q"] >= 4]
    # Sample ~14 key plays from Q1-Q3 (scoring/steals/blocks/and-1s) + last ~22 plays of Q4/OT
    step = max(1, len(early) // 14)
    sampled_early = early[::step][:14]
    sampled_late = late[-22:] if len(late) > 22 else late
    return sampled_early + sampled_late
