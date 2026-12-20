"""ctypes wrapper around the compiled C99 Monte Carlo kernel (`_sim_core.c`).

Compiles automatically on first import via `gcc -O3 -shared -fPIC` in ~0.2s.
Enables 4,000+ full 5v5 possession-by-possession simulations in ~0.15-0.25s.
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import DEFAULT_LEAGUE_BASELINES, merge_sim_params
from .lineups import RotationPlan
from .models import PlayerProfile, RefereeCrew, TeamProfile
from .tactics import TACTICAL_MATRIX

_DIR = Path(__file__).resolve().parent
_C_SRC = _DIR / "_sim_core.c"
_SO_PATH = _DIR / "_sim_core.so"

_POS_MAP = {"PG": 0, "SG": 1, "SF": 2, "PF": 3, "C": 4}
_PLAY_ORDER = ("pnr", "motion", "drive_kick", "transition", "iso", "post_hub")
_DEF_MAP = {"drop": 0, "switch": 1, "blitz": 2, "zone_pack": 3, "aggressive_deny": 4}

_LIB: Optional[ctypes.CDLL] = None
_TAC_ARRAY: Optional[np.ndarray] = None


def _build_tac_array() -> np.ndarray:
    arr = np.zeros(6 * 5 * 7, dtype=np.float64)
    for pi, ptype in enumerate(_PLAY_ORDER):
        for dscheme, di in _DEF_MAP.items():
            m = TACTICAL_MATRIX.get((ptype, dscheme), {})
            base = (pi * 5 + di) * 7
            arr[base + 0] = float(m.get("rim_fg", 0.0))
            arr[base + 1] = float(m.get("mid_fg", 0.0))
            arr[base + 2] = float(m.get("three_fg", 0.0))
            arr[base + 3] = float(m.get("tov_mult", 1.0))
            arr[base + 4] = float(m.get("foul_mult", 1.0))
            arr[base + 5] = float(m.get("three_freq_mult", 1.0))
            arr[base + 6] = float(m.get("rim_freq_mult", 1.0))
    return np.ascontiguousarray(arr, dtype=np.float64)


def load_fast_kernel() -> Optional[ctypes.CDLL]:
    """Compile (if needed) and load `_sim_core.so`. Returns None if compiler unavailable."""
    global _LIB, _TAC_ARRAY
    if _LIB is not None:
        return _LIB
    try:
        needs_build = (not _SO_PATH.exists()) or (_SO_PATH.stat().st_mtime < _C_SRC.stat().st_mtime)
        if needs_build:
            subprocess.run(
                ["gcc", "-O3", "-shared", "-fPIC", str(_C_SRC), "-lm", "-o", str(_SO_PATH)],
                check=True,
                capture_output=True,
            )
        lib = ctypes.CDLL(str(_SO_PATH))
        dp = ctypes.POINTER(ctypes.c_double)
        ip = ctypes.POINTER(ctypes.c_int)
        lib.run_batch_sim.argtypes = [
            ctypes.c_int, ctypes.c_uint64, dp, dp, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, dp, dp, dp, ip,
            ctypes.c_int, dp, dp, dp, ip,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, ip,
        ]
        lib.run_batch_sim.restype = None
        _TAC_ARRAY = _build_tac_array()
        _LIB = lib
        return _LIB
    except Exception:
        return None


def _pack_team(
    team: TeamProfile,
    roster: List[PlayerProfile],
    plan: RotationPlan,
    stochastic_injuries: bool,
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Order players: starters first, bench rotation next, deep bench next (cap 16)
    starter_ids = {p.player_id for p in plan.starters}
    deep_ids = {p.player_id for p in plan.deep_bench}
    active_ids = {p.player_id for p in plan.active_players}

    ordered: List[PlayerProfile] = list(plan.starters) + list(plan.bench_rotation) + list(plan.deep_bench)
    seen = {p.player_id for p in ordered}
    if stochastic_injuries:
        for p in sorted(roster, key=lambda x: (-x.play_prob, -x.ovr)):
            if p.player_id not in seen and p.play_prob > 0.001:
                ordered.append(p)
                seen.add(p.player_id)
    ordered = ordered[:16]
    n = len(ordered)

    p_arr = np.zeros(n * 29, dtype=np.float64)
    px_arr = np.zeros(n * 9, dtype=np.float64)

    for i, pl in enumerate(ordered):
        b = i * 29
        p_arr[b + 0] = float(_POS_MAP.get(pl.position, 2))
        p_arr[b + 1] = 1.0 if pl.player_id in starter_ids else 0.0
        p_arr[b + 2] = 1.0 if pl.player_id in deep_ids else 0.0
        p_arr[b + 3] = float(pl.ovr)
        p_arr[b + 4] = float(plan.target_minutes.get(pl.player_id, 6.0 if pl.player_id in active_ids else 0.0))
        p_arr[b + 5] = float(pl.play_prob if stochastic_injuries else (1.0 if pl.player_id in active_ids else 0.0))
        p_arr[b + 6] = float(pl.health_factor)
        p_arr[b + 7] = float(pl.usg_rate)
        p_arr[b + 8] = float(pl.tov_prob)
        p_arr[b + 9] = float(pl.ast_rate)
        p_arr[b + 10] = float(pl.stl_rate)
        p_arr[b + 11] = float(pl.blk_rate)
        p_arr[b + 12] = float(pl.pf_rate)
        p_arr[b + 13] = float(pl.orb_rate)
        p_arr[b + 14] = float(pl.drb_rate)
        p_arr[b + 15] = float(pl.freq_rim)
        p_arr[b + 16] = float(pl.freq_paint)
        p_arr[b + 17] = float(pl.freq_mid)
        p_arr[b + 18] = float(pl.freq_c3)
        p_arr[b + 19] = float(pl.freq_ab3)
        p_arr[b + 20] = float(pl.fg_rim)
        p_arr[b + 21] = float(pl.fg_paint)
        p_arr[b + 22] = float(pl.fg_mid)
        p_arr[b + 23] = float(pl.fg_c3)
        p_arr[b + 24] = float(pl.fg_ab3)
        p_arr[b + 25] = float(pl.ft_pct)
        p_arr[b + 26] = float(pl.ftr)
        p_arr[b + 27] = float(pl.pct_unassisted_2p)
        p_arr[b + 28] = float(pl.pct_unassisted_3p)

        bx = i * 9
        px_arr[bx + 0] = float(pl.stamina)
        px_arr[bx + 1] = float(pl.shot_creation)
        px_arr[bx + 2] = float(pl.three_point)
        px_arr[bx + 3] = float(pl.rim_finishing)
        px_arr[bx + 4] = float(pl.perimeter_defense)
        px_arr[bx + 5] = float(pl.rim_protection)
        px_arr[bx + 6] = float(pl.dbpm)
        px_arr[bx + 7] = float(pl.recent_form_off)
        px_arr[bx + 8] = float(pl.recent_form_usg)

    c = team.coach
    scalars = np.array([
        team.pace, team.pace_residual, team.off_residual, team.def_residual,
        team.ortg, team.drtg, team.opp_efg_pct, team.opp_tov_pct, float(c.coach_iq_rating),
        c.play_pnr, c.play_motion, c.play_drive_kick, c.play_transition, c.play_iso, c.play_post_hub,
        c.three_point_emphasis, c.orb_crash_rate, c.transition_push, c.clutch_iso_boost,
        team.travel_miles,
    ], dtype=np.float64)

    # Top 2 primary creators among starters
    st_scores = [(i, ordered[i].usg_rate + 0.5 * ordered[i].ast_rate) for i in range(min(5, n))]
    st_scores.sort(key=lambda x: -x[1])
    ca = st_scores[0][0] if len(st_scores) > 0 else 0
    cb = st_scores[1][0] if len(st_scores) > 1 else ca

    ints = np.array([
        _DEF_MAP.get(c.def_scheme, 0),
        _DEF_MAP.get(c.def_scheme_alt, 1),
        1 if c.stagger_stars else 0,
        int(team.rest_days),
        int(team.games_in_last_4),
        int(team.altitude_ft),
        int(ca),
        int(cb),
    ], dtype=np.int32)

    return n, p_arr, px_arr, scalars, ints


def run_fast_batch(
    home_team: TeamProfile,
    away_team: TeamProfile,
    home_roster: List[PlayerProfile],
    away_roster: List[PlayerProfile],
    home_plan: RotationPlan,
    away_plan: RotationPlan,
    ref_crew: RefereeCrew,
    params: Dict[str, float],
    n_sims: int,
    base_seed: int,
    market_prior: Optional[Dict[str, float]] = None,
    league_baselines: Optional[Dict[str, float]] = None,
    use_tactical_matrix: bool = True,
    stochastic_injuries: bool = True,
) -> Optional[Dict[str, np.ndarray]]:
    """Run `n_sims` full 5v5 simulations in C. Returns dict of NumPy arrays, or None if unavailable."""
    lib = load_fast_kernel()
    if lib is None or _TAC_ARRAY is None:
        return None

    p_cfg = merge_sim_params(params)
    lg = league_baselines or DEFAULT_LEAGUE_BASELINES
    mp = market_prior or {}

    cfg = np.array([
        p_cfg["pace_cal_mult"],
        p_cfg["fg2_cal_offset"],
        p_cfg["fg3_cal_offset"],
        p_cfg["three_rate_mult"],
        p_cfg["foul_cal_mult"],
        p_cfg["tov_cal_mult"],
        p_cfg["orb_cal_mult"],
        p_cfg["home_court_boost"],
        p_cfg["referee_effect_weight"],
        p_cfg["tactical_matchup_weight"],
        p_cfg["defense_impact_weight"],
        p_cfg["playmaking_boost_weight"],
        p_cfg["recent_form_weight"],
        p_cfg["fatigue_penalty_scale"],
        p_cfg["b2b_penalty"],
        p_cfg["altitude_penalty"],
        p_cfg["team_residual_weight"],
        p_cfg["team_system_weight"],
        p_cfg["star_usage_concentration"],
        float(lg.get("ortg", 111.28)),
        float(lg.get("drtg", 111.28)),
        float(lg.get("opp_efg", 0.533)),
        float(lg.get("tov_pct", 14.9)),
    ], dtype=np.float64)

    hn, hp, hpx, hsc, hin = _pack_team(home_team, home_roster, home_plan, stochastic_injuries)
    an, ap, apx, asc, ain = _pack_team(away_team, away_roster, away_plan, stochastic_injuries)

    out_h = np.empty(n_sims, dtype=np.float64)
    out_a = np.empty(n_sims, dtype=np.float64)
    out_poss = np.empty(n_sims, dtype=np.float64)
    out_h_pf = np.empty(n_sims, dtype=np.float64)
    out_a_pf = np.empty(n_sims, dtype=np.float64)
    out_h_fta = np.empty(n_sims, dtype=np.float64)
    out_a_fta = np.empty(n_sims, dtype=np.float64)
    out_h_3pa = np.empty(n_sims, dtype=np.float64)
    out_a_3pa = np.empty(n_sims, dtype=np.float64)
    out_h_tov = np.empty(n_sims, dtype=np.float64)
    out_a_tov = np.empty(n_sims, dtype=np.float64)
    out_h_orb = np.empty(n_sims, dtype=np.float64)
    out_a_orb = np.empty(n_sims, dtype=np.float64)
    out_ot = np.empty(n_sims, dtype=np.int32)

    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int)

    lib.run_batch_sim(
        int(n_sims), int(base_seed),
        cfg.ctypes.data_as(dp), _TAC_ARRAY.ctypes.data_as(dp),
        1 if use_tactical_matrix else 0,
        1 if stochastic_injuries else 0,
        hn, hp.ctypes.data_as(dp), hpx.ctypes.data_as(dp), hsc.ctypes.data_as(dp), hin.ctypes.data_as(ip),
        an, ap.ctypes.data_as(dp), apx.ctypes.data_as(dp), asc.ctypes.data_as(dp), ain.ctypes.data_as(ip),
        float(ref_crew.foul_rate_mult), float(ref_crew.fta_rate_mult),
        float(ref_crew.pace_mult), float(ref_crew.home_whistle_bias),
        float(mp.get("pace_delta", 0.0)), float(mp.get("home_fg_delta", 0.0)), float(mp.get("away_fg_delta", 0.0)),
        out_h.ctypes.data_as(dp), out_a.ctypes.data_as(dp), out_poss.ctypes.data_as(dp),
        out_h_pf.ctypes.data_as(dp), out_a_pf.ctypes.data_as(dp),
        out_h_fta.ctypes.data_as(dp), out_a_fta.ctypes.data_as(dp),
        out_h_3pa.ctypes.data_as(dp), out_a_3pa.ctypes.data_as(dp),
        out_h_tov.ctypes.data_as(dp), out_a_tov.ctypes.data_as(dp),
        out_h_orb.ctypes.data_as(dp), out_a_orb.ctypes.data_as(dp),
        out_ot.ctypes.data_as(ip),
    )

    return {
        "home_scores": out_h,
        "away_scores": out_a,
        "poss": out_poss,
        "home_pf": out_h_pf,
        "away_pf": out_a_pf,
        "home_fta": out_h_fta,
        "away_fta": out_a_fta,
        "home_3pa": out_h_3pa,
        "away_3pa": out_a_3pa,
        "home_tov": out_h_tov,
        "away_tov": out_a_tov,
        "home_orb": out_h_orb,
        "away_orb": out_a_orb,
        "ot": out_ot,
    }
