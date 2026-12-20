"""Comprehensive unit & integration tests for NBA 5v5 simulation engine, isolation, anchoring, scheduling & stats."""

from __future__ import annotations

import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nba_sim.calibrator import (
    BREAKEVEN_110,
    calibrate_model_parameters,
    paired_bootstrap_pvalue,
    rate_summary,
    run_walk_forward_backtest,
    wilson_ci_95,
)
from nba_sim.config import DEFAULT_CALIBRATION_PARAMS, DEFAULT_LEAGUE_BASELINES, PARAM_BOUNDS, normalize_player_name, normalize_team
from nba_sim.db import SimulationDB
from nba_sim.fetcher import extract_sportsbook_odds
from nba_sim.lineups import build_rotation_plan
from nba_sim.models import CoachTactics, PlayerProfile, RefereeCrew, ScheduledGame, TeamProfile
from nba_sim.ratings import build_all_player_profiles
from nba_sim.scheduler import decide_actions
from nba_sim.simulator import run_monte_carlo_game, simulate_single_game
from nba_sim.tactics import build_referee_profiles, build_team_profiles, compute_league_baselines, compute_tactical_matchup


def _make_roster(team: str, boost: float = 0.0) -> list[PlayerProfile]:
    positions = ["PG", "SG", "SF", "PF", "C", "PG", "SG", "SF", "PF", "C", "SG", "PF"]
    roster = []
    for idx, pos in enumerate(positions):
        is_starter = idx < 5
        ovr = int((80 if is_starter else 72) + boost * 100)
        roster.append(
            PlayerProfile(
                player_id=f"{team}_{idx}",
                espn_id=f"{team}_{idx}",
                name=f"{team} Player {idx+1}",
                team=team,
                position=pos,
                games_played=20,
                games_started=20 if is_starter else 0,
                mpg=32.0 if is_starter else 15.0,
                ovr=max(60, min(98, ovr)),
                rim_finishing=76, paint_floater=73, mid_range=74, three_point=75, free_throw=78,
                shot_creation=75 if is_starter else 69, playmaking=74 if pos == "PG" else 69,
                ball_security=75, foul_drawing=74, perimeter_defense=76,
                rim_protection=88 if pos == "C" else 72, def_impact=74, foul_discipline=75,
                off_rebound=75 if pos == "C" else 68, def_rebound=78 if pos == "C" else 72,
                stamina=82 if is_starter else 75,
                usg_rate=0.22 if is_starter else 0.17,
                tov_prob=0.1264, ast_rate=0.1576, pf_rate=0.0407,
                fg_rim=0.63 + boost, fg_paint=0.435 + boost, fg_mid=0.40 + boost,
                fg_c3=0.39 + boost, fg_ab3=0.358 + boost, ft_pct=0.785,
                depth_rank=1 if is_starter else 2,
                recent_starts_l5=5 if is_starter else 0,
                recent_mpg=32.0 if is_starter else 15.0,
            )
        )
    return roster


def _make_lg_avg_team(code: str, coach_name: str = "Head Coach", def_scheme: str = "drop") -> TeamProfile:
    return TeamProfile(
        team=code, name=f"{code} Team",
        pace=DEFAULT_LEAGUE_BASELINES["pace"],
        ortg=DEFAULT_LEAGUE_BASELINES["ortg"],
        drtg=DEFAULT_LEAGUE_BASELINES["drtg"],
        opp_efg_pct=DEFAULT_LEAGUE_BASELINES["opp_efg"],
        coach=CoachTactics(coach_name=coach_name, team=code, def_scheme=def_scheme),
    )


def _make_fake_game(gid: str, date_str: str, ht: str, at: str, h_pts: int, a_pts: int, officials: list[str]) -> dict:
    return {
        "game_id": gid,
        "game_date": date_str,
        "home_team": ht,
        "away_team": at,
        "home_score": h_pts,
        "away_score": a_pts,
        "overtime_periods": 0,
        "possessions": 100.0,
        "pace_48": 100.0,
        "officials": officials,
        "dnp_out": [],
        "pbp_shots": {},
        "team_box": {
            ht: {"pts": h_pts, "fgm": 40, "fga": 87, "fg3m": 13, "fg3a": 37, "ftm": 18, "fta": 24, "orb": 11, "drb": 33, "ast": 25, "tov": 15, "pf": 21, "poss": 100.0},
            at: {"pts": a_pts, "fgm": 39, "fga": 87, "fg3m": 12, "fg3a": 37, "ftm": 18, "fta": 24, "orb": 11, "drb": 33, "ast": 24, "tov": 15, "pf": 21, "poss": 100.0},
        },
        "player_box": [
            {"espn_id": f"{ht}_{i}", "name": f"{ht} P{i}", "norm_name": f"{ht.lower()} p{i}", "team": ht, "starter": i < 5, "min": 28.0 if i < 5 else 20.0, "pts": 15 if i < 5 else 7, "fgm": 5, "fga": 11, "fg3m": 2, "fg3a": 5, "ftm": 2, "fta": 3, "orb": 1, "drb": 4, "reb": 5, "ast": 3, "stl": 1, "blk": 1, "tov": 2, "pf": 2, "plus_minus": h_pts - a_pts}
            for i in range(8)
        ] + [
            {"espn_id": f"{at}_{i}", "name": f"{at} P{i}", "norm_name": f"{at.lower()} p{i}", "team": at, "starter": i < 5, "min": 28.0 if i < 5 else 20.0, "pts": 14 if i < 5 else 7, "fgm": 5, "fga": 11, "fg3m": 2, "fg3a": 5, "ftm": 2, "fta": 3, "orb": 1, "drb": 4, "reb": 5, "ast": 3, "stl": 1, "blk": 1, "tov": 2, "pf": 2, "plus_minus": a_pts - h_pts}
            for i in range(8)
        ],
    }


class TestNBASimulator(unittest.TestCase):
    def test_normalizers(self) -> None:
        self.assertEqual(normalize_team("BRK"), "BKN")
        self.assertEqual(normalize_team("GS"), "GSW")
        self.assertEqual(normalize_team("Portland"), "POR")
        self.assertEqual(normalize_team("LA Clippers"), "LAC")
        self.assertEqual(normalize_player_name("Nikola Jokić"), "nikola jokic")
        self.assertEqual(normalize_player_name("Brian Forte (#45)"), "brian forte")
        self.assertEqual(normalize_player_name("P.J. Washington Jr."), "pj washington")

    def test_rotation_plan_and_injury_exclusion(self) -> None:
        roster = _make_roster("BOS")
        roster[0].injury_status = "Out"
        roster[0].play_prob = 0.0
        coach = CoachTactics(coach_name="Joe Mazzulla", team="BOS", rotation_size=9)
        plan = build_rotation_plan(roster, coach, deterministic=True)
        self.assertEqual(len(plan.starters), 5)
        self.assertNotIn(roster[0].player_id, [p.player_id for p in plan.starters])
        self.assertAlmostEqual(sum(plan.target_minutes.values()), 240.0, delta=0.2)

    def test_single_game_physics_and_referee_effect(self) -> None:
        r_home = _make_roster("DEN", boost=0.025)
        r_away = _make_roster("ATL", boost=-0.015)
        t_home = _make_lg_avg_team("DEN", "David Adelman", "drop")
        t_home.altitude_ft = 5280
        t_away = _make_lg_avg_team("ATL", "Quin Snyder", "blitz")
        p_home = build_rotation_plan(r_home, t_home.coach, deterministic=True)
        p_away = build_rotation_plan(r_away, t_away.coach, deterministic=True)

        tight_crew = RefereeCrew(is_official=True, foul_rate_mult=1.14, fta_rate_mult=1.14, pace_mult=1.0, home_whistle_bias=0.04)
        loose_crew = RefereeCrew(is_official=True, foul_rate_mult=0.88, fta_rate_mult=0.88, pace_mult=1.0, home_whistle_bias=0.0)

        sim = simulate_single_game(t_home, t_away, p_home, p_away, tight_crew, seed=123, record_pbp=True)
        self.assertNotEqual(sim.home_score, sim.away_score)
        self.assertGreater(sim.possessions_home, 80)
        self.assertGreater(len(sim.play_by_play), 50)

        mc_tight = run_monte_carlo_game("g1", "2026-12-17", t_home, t_away, r_home, r_away, tight_crew, DEFAULT_CALIBRATION_PARAMS, n_sims=500, base_seed=7, include_pbp=False)
        mc_loose = run_monte_carlo_game("g2", "2026-12-17", t_home, t_away, r_home, r_away, loose_crew, DEFAULT_CALIBRATION_PARAMS, n_sims=500, base_seed=7, include_pbp=False)
        self.assertGreater(mc_tight.exp_home_pf + mc_tight.exp_away_pf, mc_loose.exp_home_pf + mc_loose.exp_away_pf)
        self.assertGreater(mc_tight.exp_home_fta + mc_tight.exp_away_fta, mc_loose.exp_home_fta + mc_loose.exp_away_fta)
        self.assertGreater(mc_tight.home_win_prob, 0.55)

    def test_pure_league_average_total_within_3pts(self) -> None:
        """P0 #2 acceptance: league-avg matchup pure total must sit within ±3 pts of real 2026-27 avg."""
        from nba_sim.ratings import POS_PRIORS
        def _lg_roster(team: str) -> list[PlayerProfile]:
            positions = ["PG", "SG", "SF", "PF", "C", "PG", "SG", "SF", "PF", "C", "SG", "PF"]
            out = []
            for idx, pos in enumerate(positions):
                pr = POS_PRIORS[pos]
                st = idx < 5
                out.append(PlayerProfile(
                    player_id=f"{team}_{idx}", espn_id=f"{team}_{idx}", name=f"{team} {idx}", team=team, position=pos,
                    games_played=20, games_started=20 if st else 0, mpg=32.0 if st else 15.0, ovr=78 if st else 72,
                    rim_protection=88 if pos == "C" else 72, perimeter_defense=76, stamina=82,
                    usg_rate=pr["usg"], tov_prob=pr["tov"], ast_rate=pr["ast"], stl_rate=pr["stl"],
                    blk_rate=pr["blk"], pf_rate=0.0407, orb_rate=pr["orb"], drb_rate=pr["drb"],
                    freq_rim=pr["freq_rim"], freq_paint=pr["freq_paint"], freq_mid=pr["freq_mid"],
                    freq_c3=pr["freq_c3"], freq_ab3=pr["freq_ab3"],
                    fg_rim=pr["fg_rim"], fg_paint=pr["fg_paint"], fg_mid=pr["fg_mid"],
                    fg_c3=pr["fg_c3"], fg_ab3=pr["fg_ab3"], ft_pct=pr["ft_pct"], ftr=pr["ftr"],
                    pct_unassisted_2p=pr["unast_2p"], pct_unassisted_3p=pr["unast_3p"],
                    depth_rank=1 if st else 2, recent_starts_l5=5 if st else 0, recent_mpg=32.0 if st else 15.0,
                ))
            return out
        t_h = _make_lg_avg_team("BOS", "Head Coach", "drop")
        t_a = _make_lg_avg_team("MIA", "Head Coach", "drop")
        mc = run_monte_carlo_game(
            "lg_avg", "2026-12-20", t_h, t_a, _lg_roster("BOS"), _lg_roster("MIA"), RefereeCrew(),
            DEFAULT_CALIBRATION_PARAMS, n_sims=4000, base_seed=42,
            use_market_prior=False, include_pbp=False, league_baselines=DEFAULT_LEAGUE_BASELINES,
        )
        expected_total = 2.0 * DEFAULT_LEAGUE_BASELINES["pts_per_team"]
        self.assertLessEqual(abs(mc.exp_total - expected_total), 3.0, f"got {mc.exp_total} vs {expected_total}")

    def test_fast_kernel_4k_vs_20k_and_speed(self) -> None:
        """P0 #3 acceptance: 4,000 sims < 5s and |margin_4k - margin_20k| < 0.35 pts."""
        r_h = _make_roster("BOS", boost=0.01)
        r_a = _make_roster("MIA", boost=0.0)
        t_h = _make_lg_avg_team("BOS")
        t_a = _make_lg_avg_team("MIA")
        t0 = time.perf_counter()
        mc4 = run_monte_carlo_game("s4", "2026-12-20", t_h, t_a, r_h, r_a, RefereeCrew(), DEFAULT_CALIBRATION_PARAMS, n_sims=4000, base_seed=99, use_market_prior=False, include_pbp=False)
        elapsed = time.perf_counter() - t0
        mc20 = run_monte_carlo_game("s20", "2026-12-20", t_h, t_a, r_h, r_a, RefereeCrew(), DEFAULT_CALIBRATION_PARAMS, n_sims=20000, base_seed=99, use_market_prior=False, include_pbp=False)
        self.assertLess(elapsed, 5.0, f"4k sims took {elapsed:.2f}s")
        self.assertLess(abs(mc4.exp_margin_home - mc20.exp_margin_home), 0.35)

    def test_iterative_market_anchoring_within_0_3pts(self) -> None:
        """P0 #4 acceptance: under ±10 pt gaps, final mean margin & total hit target within ±0.3 pts."""
        r_h = _make_roster("BOS", boost=0.0)
        r_a = _make_roster("MIA", boost=0.0)
        t_h = _make_lg_avg_team("BOS")
        t_a = _make_lg_avg_team("MIA")
        for sp, ou in [(-10.5, 236.5), (10.5, 210.5)]:
            mc = run_monte_carlo_game(
                "anc", "2026-12-20", t_h, t_a, r_h, r_a, RefereeCrew(),
                DEFAULT_CALIBRATION_PARAMS, n_sims=4000, base_seed=77,
                open_spread_home=sp, open_over_under=ou, use_market_prior=True, include_pbp=False,
            )
            mp = mc.market_prior_applied
            self.assertIn("target_margin", mp)
            self.assertLessEqual(abs(mc.exp_margin_home - mp["target_margin"]), 0.30)
            self.assertLessEqual(abs(mc.exp_total - mp["target_total"]), 0.30)

    def test_tactical_matchup_and_calibration_loop(self) -> None:
        self.assertLessEqual(len(DEFAULT_CALIBRATION_PARAMS), 10)
        t1 = TeamProfile(team="BOS", name="Boston Celtics", coach=CoachTactics("Joe Mazzulla", "BOS", def_scheme="switch"))
        t2 = TeamProfile(team="MIA", name="Miami Heat", coach=CoachTactics("Erik Spoelstra", "MIA", def_scheme="zone_pack"))
        m = compute_tactical_matchup(t1, t2)
        self.assertGreater(m["deltas"]["three_freq_mult"], 1.05)

        fake_matched = [
            {
                "home_team": "BOS", "away_team": "MIA",
                "home_win_prob": 0.65, "exp_home_score": 106.0, "exp_away_score": 102.0,
                "pure_exp_home_score": 106.0, "pure_exp_away_score": 102.0,
                "exp_possessions": 96.0, "exp_home_pf": 18.0, "exp_away_pf": 18.0,
                "exp_home_fta": 20.0, "exp_away_fta": 20.0, "exp_home_3pa": 34.0, "exp_away_3pa": 34.0,
                "act_home_score": 118, "act_away_score": 112, "act_home_won": 1,
                "act_possessions": 101.0, "act_home_pf": 21, "act_away_pf": 21,
                "act_home_fta": 24, "act_away_fta": 24, "act_home_3pa": 40, "act_away_3pa": 40,
                "result_json": "{}",
            }
            for _ in range(20)
        ]
        new_params, _, metrics, _ = calibrate_model_parameters(DEFAULT_CALIBRATION_PARAMS, {}, fake_matched)
        self.assertGreater(new_params["pace_cal_mult"], DEFAULT_CALIBRATION_PARAMS["pace_cal_mult"])
        self.assertGreater(new_params["foul_cal_mult"], DEFAULT_CALIBRATION_PARAMS["foul_cal_mult"])
        self.assertGreater(new_params["three_rate_mult"], DEFAULT_CALIBRATION_PARAMS["three_rate_mult"])
        for k, v in new_params.items():
            lo, hi = PARAM_BOUNDS[k]
            self.assertTrue(lo <= v <= hi)
        self.assertGreater(metrics["eval_games"], 0)

    def test_backtest_isolation_does_not_mutate_live_db(self) -> None:
        """P0 #1 acceptance: running backtest leaves live DB version, params & tables untouched."""
        with tempfile.TemporaryDirectory() as td:
            live_db = SimulationDB(Path(td) / "live.db")
            v_before, p_before, _ = live_db.get_latest_model_version(source="live")
            c_before = live_db.get_summary_counts()

            teams_meta = {
                "BOS": {"team": "BOS", "name": "Boston Celtics", "coach": "Joe Mazzulla", "roster": [{"espn_id": f"BOS_{i}", "name": f"BOS P{i}", "norm_name": f"bos p{i}", "position": ["PG","SG","SF","PF","C","PG","SG","SF"][i]} for i in range(8)], "depth_ranks": {}},
                "MIA": {"team": "MIA", "name": "Miami Heat", "coach": "Erik Spoelstra", "roster": [{"espn_id": f"MIA_{i}", "name": f"MIA P{i}", "norm_name": f"mia p{i}", "position": ["PG","SG","SF","PF","C","PG","SG","SF"][i]} for i in range(8)], "depth_ranks": {}},
            }
            games = [
                _make_fake_game(f"g{d}", f"2026-12-0{d}", "BOS", "MIA", 112 + (d % 3), 108, ["Ref A", "Ref B", "Ref C"])
                for d in range(1, 6)
            ]
            res = run_walk_forward_backtest(
                db=live_db, teams_meta=teams_meta, completed_games=games,
                days=3, n_sims=40, calibrate_daily=True, isolated_db=True,
            )
            self.assertIn("overall", res)
            v_after, p_after, _ = live_db.get_latest_model_version(source="live")
            c_after = live_db.get_summary_counts()
            self.assertEqual(v_before, v_after)
            self.assertEqual(p_before, p_after)
            self.assertEqual(c_before, c_after)

    def test_zero_leakage_future_game_ignored(self) -> None:
        """P2 #12 acceptance: injecting a wild future game after as_of_date changes ZERO pre-game features."""
        teams_meta = {
            "BOS": {"team": "BOS", "name": "Boston Celtics", "coach": "Joe Mazzulla", "roster": [{"espn_id": f"BOS_{i}", "name": f"BOS P{i}", "norm_name": f"bos p{i}", "position": ["PG","SG","SF","PF","C","PG","SG","SF"][i]} for i in range(8)], "depth_ranks": {}},
            "MIA": {"team": "MIA", "name": "Miami Heat", "coach": "Erik Spoelstra", "roster": [{"espn_id": f"MIA_{i}", "name": f"MIA P{i}", "norm_name": f"mia p{i}", "position": ["PG","SG","SF","PF","C","PG","SG","SF"][i]} for i in range(8)], "depth_ranks": {}},
        }
        base_games = [_make_fake_game("g1", "2026-12-10", "BOS", "MIA", 112, 108, ["Ref A", "Ref B", "Ref C"])]
        future_game = _make_fake_game("g_future", "2026-12-15", "BOS", "MIA", 220, 50, ["Ref X", "Ref Y", "Ref Z"])
        with_future = base_games + [future_game]

        p1 = build_all_player_profiles(teams_meta, base_games, as_of_date="2026-12-12", apply_injuries=False)
        p2 = build_all_player_profiles(teams_meta, with_future, as_of_date="2026-12-12", apply_injuries=False)
        self.assertEqual([x.to_dict() for x in p1], [x.to_dict() for x in p2])

        t1 = build_team_profiles(teams_meta, base_games, as_of_date="2026-12-12")
        t2 = build_team_profiles(teams_meta, with_future, as_of_date="2026-12-12")
        self.assertEqual(t1["BOS"].ortg, t2["BOS"].ortg)

        l1 = compute_league_baselines(base_games, as_of_date="2026-12-12")
        l2 = compute_league_baselines(with_future, as_of_date="2026-12-12")
        self.assertEqual(l1, l2)

        r1 = build_referee_profiles(base_games, as_of_date="2026-12-12")
        r2 = build_referee_profiles(with_future, as_of_date="2026-12-12")
        self.assertEqual(set(r1.keys()), set(r2.keys()))

    def test_scheduler_decisions(self) -> None:
        """P0 #6 acceptance: assert exact scheduler plan across ET morning, pregame windows & tipoff."""
        prev_final = [ScheduledGame(game_id="p1", date="2026-12-19", tipoff_utc="2026-12-20T00:00Z", home_team="BOS", away_team="MIA", status="STATUS_FINAL")]
        # Today game tips off at 2026-12-21T00:00Z = 2026-12-20 19:00 EST
        today_g = [ScheduledGame(game_id="t1", date="2026-12-20", tipoff_utc="2026-12-21T00:00:00Z", home_team="LAL", away_team="DEN", status="STATUS_SCHEDULED")]

        # 08:00 EST (13:00 UTC): postgame due, main pregame NOT due yet
        pl = decide_actions(datetime(2026, 12, 20, 13, 0, tzinfo=timezone.utc), "2026-12-19", prev_final, False, "2026-12-20", today_g, False, {})
        self.assertTrue(pl["do_postgame"])
        self.assertFalse(pl["do_main_pregame"])
        self.assertEqual(pl["refresh_game_ids"], [])

        # 09:45 EST (14:45 UTC): main pregame due
        pl = decide_actions(datetime(2026, 12, 20, 14, 45, tzinfo=timezone.utc), "2026-12-19", prev_final, True, "2026-12-20", today_g, False, {})
        self.assertFalse(pl["do_postgame"])
        self.assertTrue(pl["do_main_pregame"])

        # T-150 min (16:30 EST = 21:30 UTC): outside 100-min refresh window
        pl = decide_actions(datetime(2026, 12, 20, 21, 30, tzinfo=timezone.utc), "2026-12-19", prev_final, True, "2026-12-20", today_g, True, {"t1": "2026-12-20T14:45:00Z"})
        self.assertFalse(pl["has_work"])

        # T-90 min (17:30 EST = 22:30 UTC): inside window & cooled down -> refresh!
        pl = decide_actions(datetime(2026, 12, 20, 22, 30, tzinfo=timezone.utc), "2026-12-19", prev_final, True, "2026-12-20", today_g, True, {"t1": "2026-12-20T14:45:00Z"})
        self.assertEqual(pl["refresh_game_ids"], ["t1"])

        # T-30 min (18:30 EST = 23:30 UTC), last refreshed 10 min ago -> skip cooldown!
        pl = decide_actions(datetime(2026, 12, 20, 23, 30, tzinfo=timezone.utc), "2026-12-19", prev_final, True, "2026-12-20", today_g, True, {"t1": "2026-12-20T23:20:00Z"})
        self.assertEqual(pl["refresh_game_ids"], [])

        # T-30 min, last refreshed 60 min ago -> refresh again!
        pl = decide_actions(datetime(2026, 12, 20, 23, 30, tzinfo=timezone.utc), "2026-12-19", prev_final, True, "2026-12-20", today_g, True, {"t1": "2026-12-20T22:30:00Z"})
        self.assertEqual(pl["refresh_game_ids"], ["t1"])

        # After tipoff (STATUS_IN_PROGRESS) -> no refresh!
        started = [ScheduledGame(game_id="t1", date="2026-12-20", tipoff_utc="2026-12-21T00:00:00Z", home_team="LAL", away_team="DEN", status="STATUS_IN_PROGRESS")]
        pl = decide_actions(datetime(2026, 12, 21, 0, 15, tzinfo=timezone.utc), "2026-12-19", prev_final, True, "2026-12-20", started, True, {"t1": "2026-12-20T22:30:00Z"})
        self.assertFalse(pl["has_work"])

    def test_ledger_roundtrip_and_boundary_alerts(self) -> None:
        """P0 #5 & P1 #7 acceptance: text ledger export/import round-trips & detects 5-day bound streaks."""
        with tempfile.TemporaryDirectory() as td:
            p_db1 = Path(td) / "db1.db"
            p_db2 = Path(td) / "db2.db"
            ldir = Path(td) / "ledger"
            db1 = SimulationDB(p_db1)
            for d in range(1, 6):
                ps = dict(DEFAULT_CALIBRATION_PARAMS)
                ps["three_rate_mult"] = 1.148  # within 5% of upper bound 1.15
                db1.save_model_version(f"v2.0.{d}", ps, {}, notes=f"live day {d}", source="live")
            alerts = db1.get_boundary_alerts(threshold_frac=0.05, streak_days=5)
            self.assertTrue(any(a["param"] == "three_rate_mult" and a["side"] == "upper" for a in alerts))

            db1.export_ledger(ldir)
            db2 = SimulationDB(p_db2)
            imp = db2.import_ledger(ldir)
            self.assertEqual(imp["model_versions"], db1.get_summary_counts()["model_versions"])
            self.assertEqual(db2.get_latest_model_version(source="live")[0], "v2.0.5")

    def test_wilson_ci_and_paired_bootstrap(self) -> None:
        lo, hi = wilson_ci_95(41, 60)
        self.assertAlmostEqual(41 / 60, 0.6833, places=3)
        self.assertTrue(0.55 < lo < 0.60 and 0.77 < hi < 0.80)
        st = rate_summary(41, 60, include_breakeven=True)
        self.assertEqual(st["breakeven_110"], BREAKEVEN_110)
        self.assertIn("样本太小", st["sample_note"])
        p_same = paired_bootstrap_pvalue([10.0] * 30, [10.0] * 30)
        self.assertIsNotNone(p_same)
        p_diff = paired_bootstrap_pvalue([5.0 + (i % 3) * 0.2 for i in range(40)], [12.0 + (i % 2) * 0.2 for i in range(40)])
        self.assertLess(p_diff, 0.01)

    def test_db_persistence_and_pregame_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = SimulationDB(Path(td) / "test_lock.db")
            r_home = _make_roster("BOS")
            r_away = _make_roster("MIA")
            t_home = _make_lg_avg_team("BOS")
            t_away = _make_lg_avg_team("MIA")
            crew = RefereeCrew()

            mc_open = run_monte_carlo_game("g_lock", "2026-12-18", t_home, t_away, r_home, r_away, crew, DEFAULT_CALIBRATION_PARAMS, model_version="v1.0.13", n_sims=40, base_seed=5, open_spread_home=-4.5, open_over_under=222.5, use_market_prior=True, include_pbp=False)
            db.save_prediction(mc_open, run_type="pregame")
            mc_no = run_monte_carlo_game("g_lock", "2026-12-18", t_home, t_away, r_home, r_away, crew, DEFAULT_CALIBRATION_PARAMS, model_version="v1.0.14", n_sims=40, base_seed=5, open_spread_home=None, open_over_under=None, use_market_prior=False, include_pbp=False)
            db.save_prediction(mc_no, run_type="pregame")
            existing = db.get_existing_pregame_prediction("g_lock")
            self.assertEqual(existing["model_version"], "v1.0.13")
            self.assertEqual(existing["open_spread_home"], -4.5)

            db.log_calibration_run("v1.0.13", "v1.0.14", 12, {}, {}, {}, notes="Daily post-game calibration (2026-12-18)")
            self.assertTrue(db.has_calibrated_date("2026-12-18"))
            self.assertFalse(db.has_calibrated_date("2026-12-19"))

    def test_opening_odds_extraction(self) -> None:
        sample_odds = [{
            "provider": {"name": "DraftKings"},
            "spread": -7.5, "overUnder": 226.5,
            "pointSpread": {"home": {"open": {"line": "-5.5"}, "close": {"line": "-7.5"}}},
            "total": {"over": {"open": {"line": "o224.5"}, "close": {"line": "o226.5"}}},
            "moneyline": {"home": {"open": {"odds": "-220"}, "close": {"odds": "-300"}}, "away": {"open": {"odds": "+180"}, "close": {"odds": "+245"}}},
        }]
        parsed = extract_sportsbook_odds(sample_odds)
        self.assertEqual(parsed["open_spread_home"], -5.5)
        self.assertEqual(parsed["vegas_spread_home"], -7.5)
        self.assertEqual(parsed["open_over_under"], 224.5)


if __name__ == "__main__":
    unittest.main()
