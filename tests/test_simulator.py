"""Unit and integration tests for NBA simulation engine, ratings, lineups, tactics, and calibration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nba_sim.calibrator import calibrate_model_parameters, evaluate_matched_games
from nba_sim.config import DEFAULT_CALIBRATION_PARAMS, normalize_player_name, normalize_team
from nba_sim.db import SimulationDB
from nba_sim.lineups import build_rotation_plan
from nba_sim.models import CoachTactics, PlayerProfile, RefereeCrew, RefereeProfile, TeamProfile
from nba_sim.simulator import run_monte_carlo_game, simulate_single_game
from nba_sim.tactics import build_referee_crew, compute_tactical_matchup


def _make_roster(team: str, boost: float = 0.0) -> list[PlayerProfile]:
    positions = ["PG", "SG", "SF", "PF", "C", "PG", "SG", "SF", "PF", "C", "SG", "PF"]
    roster = []
    for idx, pos in enumerate(positions):
        is_starter = idx < 5
        ovr = int((85 if is_starter else 74) + boost * 100)
        roster.append(
            PlayerProfile(
                player_id=f"{team}_{idx}",
                espn_id=f"{team}_{idx}",
                name=f"{team} Player {idx+1}",
                team=team,
                position=pos,
                games_played=20,
                games_started=20 if is_starter else 0,
                mpg=33.0 if is_starter else 15.0,
                ovr=max(60, min(98, ovr)),
                rim_finishing=78,
                paint_floater=74,
                mid_range=75,
                three_point=77,
                free_throw=80,
                shot_creation=78 if is_starter else 70,
                playmaking=76 if pos == "PG" else 70,
                ball_security=76,
                foul_drawing=75,
                perimeter_defense=76,
                rim_protection=82 if pos == "C" else 70,
                def_impact=76,
                foul_discipline=75,
                off_rebound=80 if pos == "C" else 68,
                def_rebound=84 if pos == "C" else 72,
                stamina=84 if is_starter else 76,
                usg_rate=0.23 if is_starter else 0.17,
                fg_rim=0.65 + boost,
                fg_paint=0.44 + boost,
                fg_mid=0.43 + boost,
                fg_c3=0.39 + boost,
                fg_ab3=0.36 + boost,
                ft_pct=0.80,
                depth_rank=1 if is_starter else 2,
                recent_starts_l5=5 if is_starter else 0,
                recent_mpg=33.0 if is_starter else 15.0,
            )
        )
    return roster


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
        # Mark starting PG as Out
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
        t_home = TeamProfile(
            team="DEN", name="Denver Nuggets", pace=100.0, altitude_ft=5280,
            coach=CoachTactics(coach_name="David Adelman", team="DEN", def_scheme="drop"),
        )
        t_away = TeamProfile(
            team="ATL", name="Atlanta Hawks", pace=101.0,
            coach=CoachTactics(coach_name="Quin Snyder", team="ATL", def_scheme="blitz"),
        )
        p_home = build_rotation_plan(r_home, t_home.coach, deterministic=True)
        p_away = build_rotation_plan(r_away, t_away.coach, deterministic=True)

        tight_crew = RefereeCrew(is_official=True, foul_rate_mult=1.14, fta_rate_mult=1.14, pace_mult=1.0, home_whistle_bias=0.04)
        loose_crew = RefereeCrew(is_official=True, foul_rate_mult=0.88, fta_rate_mult=0.88, pace_mult=1.0, home_whistle_bias=0.0)

        sim = simulate_single_game(t_home, t_away, p_home, p_away, tight_crew, seed=123, record_pbp=True)
        self.assertNotEqual(sim.home_score, sim.away_score)
        self.assertGreater(sim.home_score, 75)
        self.assertLess(sim.home_score, 175)
        self.assertGreater(sim.possessions_home, 80)
        self.assertGreater(len(sim.play_by_play), 50)

        # Verify tighter whistle increases expected fouls & FTAs over Monte Carlo
        mc_tight = run_monte_carlo_game("g1", "2026-12-17", t_home, t_away, r_home, r_away, tight_crew, DEFAULT_CALIBRATION_PARAMS, n_sims=40, base_seed=7, include_pbp=False)
        mc_loose = run_monte_carlo_game("g2", "2026-12-17", t_home, t_away, r_home, r_away, loose_crew, DEFAULT_CALIBRATION_PARAMS, n_sims=40, base_seed=7, include_pbp=False)
        self.assertGreater(mc_tight.exp_home_pf + mc_tight.exp_away_pf, mc_loose.exp_home_pf + mc_loose.exp_away_pf)
        self.assertGreater(mc_tight.exp_home_fta + mc_tight.exp_away_fta, mc_loose.exp_home_fta + mc_loose.exp_away_fta)
        # Stronger home team with altitude should win > 55% of sims
        self.assertGreater(mc_tight.home_win_prob, 0.55)

    def test_tactical_matchup_and_calibration_loop(self) -> None:
        t1 = TeamProfile(team="BOS", name="Boston Celtics", coach=CoachTactics("Joe Mazzulla", "BOS", def_scheme="switch"))
        t2 = TeamProfile(team="MIA", name="Miami Heat", coach=CoachTactics("Erik Spoelstra", "MIA", def_scheme="zone_pack"))
        m = compute_tactical_matchup(t1, t2)
        self.assertIn("deltas", m)
        self.assertGreater(m["deltas"]["three_freq_mult"], 1.05)

        # Test calibration direction when simulated scores are systematically too low
        fake_matched = [
            {
                "home_team": "BOS", "away_team": "MIA",
                "home_win_prob": 0.65, "exp_home_score": 106.0, "exp_away_score": 102.0,
                "exp_possessions": 96.0, "exp_home_pf": 18.0, "exp_away_pf": 18.0,
                "exp_home_fta": 20.0, "exp_away_fta": 20.0, "exp_home_3pa": 34.0, "exp_away_3pa": 34.0,
                "act_home_score": 118, "act_away_score": 112, "act_home_won": 1,
                "act_possessions": 101.0, "act_home_pf": 21, "act_away_pf": 21,
                "act_home_fta": 24, "act_away_fta": 24, "act_home_3pa": 40, "act_away_3pa": 40,
                "result_json": "{}",
            }
            for _ in range(20)
        ]
        new_params, new_res, metrics, deltas = calibrate_model_parameters(DEFAULT_CALIBRATION_PARAMS, {}, fake_matched)
        self.assertGreater(new_params["pace_cal_mult"], DEFAULT_CALIBRATION_PARAMS["pace_cal_mult"])
        self.assertGreater(new_params["foul_cal_mult"], DEFAULT_CALIBRATION_PARAMS["foul_cal_mult"])
        self.assertGreater(new_params["three_rate_mult"], DEFAULT_CALIBRATION_PARAMS["three_rate_mult"])
        self.assertGreater(metrics["eval_games"], 0)

    def test_db_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = SimulationDB(Path(td) / "test.db")
            v, params, res = db.get_latest_model_version()
            self.assertEqual(v, "v1.0.0")
            self.assertIn("pace_cal_mult", params)
            self.assertIn("market_spread_prior_weight", params)
            self.assertEqual(db.next_version_name(v), "v1.0.1")

    def test_pregame_lock_and_calibration_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = SimulationDB(Path(td) / "test_lock.db")
            self.assertIsNone(db.get_existing_pregame_prediction("g_lock"))
            self.assertFalse(db.has_calibrated_date("2026-12-18"))

            r_home = _make_roster("BOS", boost=0.0)
            r_away = _make_roster("MIA", boost=0.0)
            t_home = TeamProfile(team="BOS", name="Boston Celtics", pace=100.0, coach=CoachTactics("Joe Mazzulla", "BOS"))
            t_away = TeamProfile(team="MIA", name="Miami Heat", pace=100.0, coach=CoachTactics("Erik Spoelstra", "MIA"))
            crew = RefereeCrew()

            # Save a prediction WITH opening odds first
            mc_open = run_monte_carlo_game(
                "g_lock", "2026-12-18", t_home, t_away, r_home, r_away, crew, DEFAULT_CALIBRATION_PARAMS,
                model_version="v1.0.13", n_sims=20, base_seed=5,
                open_spread_home=-4.5, open_over_under=222.5,
                vegas_spread_home=-4.5, vegas_over_under=222.5, use_market_prior=True, include_pbp=False,
            )
            db.save_prediction(mc_open, run_type="pregame")

            # Save a later prediction WITHOUT opening odds under a newer version
            mc_no_open = run_monte_carlo_game(
                "g_lock", "2026-12-18", t_home, t_away, r_home, r_away, crew, DEFAULT_CALIBRATION_PARAMS,
                model_version="v1.0.14", n_sims=20, base_seed=5,
                open_spread_home=None, open_over_under=None,
                vegas_spread_home=None, vegas_over_under=None, use_market_prior=False, include_pbp=False,
            )
            db.save_prediction(mc_no_open, run_type="pregame")

            existing = db.get_existing_pregame_prediction("g_lock")
            self.assertIsNotNone(existing)
            self.assertEqual(existing["model_version"], "v1.0.13")
            self.assertEqual(existing["open_spread_home"], -4.5)

            db.log_calibration_run(
                from_version="v1.0.13", to_version="v1.0.14", games_evaluated=12,
                metrics_before={}, bias_summary={}, param_deltas={},
                notes="Daily post-game calibration (2026-12-18)",
            )
            self.assertTrue(db.has_calibrated_date("2026-12-18"))
            self.assertFalse(db.has_calibrated_date("2026-12-19"))

    def test_opening_odds_extraction_and_market_prior(self) -> None:
        from nba_sim.fetcher import extract_sportsbook_odds

        sample_odds = [{
            "provider": {"name": "DraftKings"},
            "spread": -7.5,
            "overUnder": 226.5,
            "pointSpread": {
                "home": {"open": {"line": "-5.5", "odds": "-110"}, "close": {"line": "-7.5", "odds": "-115"}},
            },
            "total": {
                "over": {"open": {"line": "o224.5"}, "close": {"line": "o226.5"}},
            },
            "moneyline": {
                "home": {"open": {"odds": "-220"}, "close": {"odds": "-300"}},
                "away": {"open": {"odds": "+180"}, "close": {"odds": "+245"}},
            },
        }]
        parsed = extract_sportsbook_odds(sample_odds)
        self.assertEqual(parsed["provider"], "DraftKings")
        self.assertEqual(parsed["open_spread_home"], -5.5)
        self.assertEqual(parsed["vegas_spread_home"], -7.5)
        self.assertEqual(parsed["open_over_under"], 224.5)
        self.assertEqual(parsed["vegas_over_under"], 226.5)
        self.assertEqual(parsed["open_moneyline_home"], -220)

        # Verify opening-line prior shifts simulation smoothly toward opening spread & total
        r_home = _make_roster("BOS", boost=0.0)
        r_away = _make_roster("MIA", boost=0.0)
        t_home = TeamProfile(team="BOS", name="Boston Celtics", pace=100.0, coach=CoachTactics("Joe Mazzulla", "BOS"))
        t_away = TeamProfile(team="MIA", name="Miami Heat", pace=100.0, coach=CoachTactics("Erik Spoelstra", "MIA"))
        crew = RefereeCrew()

        mc_hi = run_monte_carlo_game(
            "g_hi", "2026-12-18", t_home, t_away, r_home, r_away, crew, DEFAULT_CALIBRATION_PARAMS,
            n_sims=40, base_seed=11, open_spread_home=-10.5, open_over_under=238.5,
            vegas_spread_home=-10.5, vegas_over_under=238.5, use_market_prior=True, include_pbp=False,
        )
        mc_lo = run_monte_carlo_game(
            "g_lo", "2026-12-18", t_home, t_away, r_home, r_away, crew, DEFAULT_CALIBRATION_PARAMS,
            n_sims=40, base_seed=11, open_spread_home=+8.5, open_over_under=208.5,
            vegas_spread_home=+8.5, vegas_over_under=208.5, use_market_prior=True, include_pbp=False,
        )
        self.assertGreater(mc_hi.exp_margin_home, mc_lo.exp_margin_home)
        self.assertGreater(mc_hi.exp_total, mc_lo.exp_total)
        self.assertIsNotNone(mc_hi.pure_exp_home_score)
        self.assertIsNotNone(mc_hi.home_cover_open_prob)
        self.assertIsNotNone(mc_hi.over_open_prob)


if __name__ == "__main__":
    unittest.main()
