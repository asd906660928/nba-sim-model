"""Command-line interface for NBA simulation, dynamic ET scheduling, calibration & isolated backtesting."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from .calibrator import (
    calibrate_model_parameters,
    evaluate_matched_games,
    evaluate_referee_models,
    run_ablation_study,
    run_walk_forward_backtest,
)
from .config import DEFAULT_CALIBRATION_PARAMS, REPORTS_DIR, normalize_team
from .db import SimulationDB
from .fetcher import (
    NBADataFetcher,
    compute_team_schedule_context,
    compute_travel_miles,
    parse_espn_game_summary,
)
from .ratings import build_all_player_profiles
from .report import generate_dashboard_html, generate_pregame_markdown
from .scheduler import ET_TZ, decide_actions
from .simulator import run_monte_carlo_game
from .tactics import (
    build_referee_crew,
    build_referee_profiles,
    build_team_profiles,
    compute_league_baselines,
)


def _eastern_today() -> str:
    return datetime.now(ET_TZ).strftime("%Y-%m-%d")


def _eastern_yesterday() -> str:
    return (datetime.now(ET_TZ) - timedelta(days=1)).strftime("%Y-%m-%d")


def sync_live_world(
    db: SimulationDB,
    fetcher: NBADataFetcher,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Fetch all 30 teams, ~535 players, live injuries, completed games, and rebuild DB profiles."""
    print("[Sync] Fetching 30 NBA teams, rosters, coaches, depth charts, and schedules...")
    teams_meta = fetcher.fetch_teams_metadata(force=force_refresh)
    print(f"[Sync] Loaded {len(teams_meta)} teams.")

    print("[Sync] Fetching live ESPN injury reports & season stats...")
    injuries = fetcher.fetch_injuries(force=force_refresh)
    athlete_stats = fetcher.fetch_all_athlete_season_stats(force=force_refresh)
    print(f"[Sync] Active injury entries: {len(injuries['by_name'])} (id-matched: {len(injuries['by_id'])}) | ESPN season stat players: {len(athlete_stats)}")

    game_ids = fetcher.collect_completed_game_ids(teams_meta)
    print(f"[Sync] Syncing {len(game_ids)} completed 2026-27 regular-season game summaries (cached on disk)...")
    completed_games = fetcher.fetch_all_completed_summaries(game_ids)
    print(f"[Sync] Parsed {len(completed_games)} completed games with spatial PBP, DNP reasons & officials.")

    version, params, team_residuals = db.get_latest_model_version(source="live")
    lg_base = compute_league_baselines(completed_games)

    players = build_all_player_profiles(
        teams_meta, completed_games, athlete_season_stats=athlete_stats, injuries=injuries, apply_injuries=True
    )
    teams = build_team_profiles(teams_meta, completed_games, team_residuals=team_residuals)
    referees = build_referee_profiles(completed_games)

    db.save_players(players)
    db.save_teams(teams)
    db.save_referees(referees)

    print(
        f"[Sync] Saved {len(players)} players, {len(teams)} teams, {len(referees)} referees (live model {version}, lg_ortg={lg_base['ortg']:.2f})."
    )
    return {
        "teams_meta": teams_meta,
        "injuries": injuries,
        "athlete_stats": athlete_stats,
        "completed_games": completed_games,
        "league_baselines": lg_base,
        "players": players,
        "teams": teams,
        "referees": referees,
    }


def _fmt_rate_stat(st: Optional[Dict[str, Any]]) -> str:
    if not st or st.get("acc") is None:
        return "—"
    lo, hi = st["ci95"]
    return f"{st['acc']*100:.1f}% ({st['hits']}/{st['n']}, 95%CI [{lo*100:.1f}%,{hi*100:.1f}%])"


def _run_pregame_games(
    db: SimulationDB,
    fetcher: NBADataFetcher,
    target_date: str,
    n_sims: int,
    force_refresh: bool = False,
    pure_only: bool = False,
    overwrite_started: bool = False,
    only_game_ids: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    world = sync_live_world(db, fetcher, force_refresh=force_refresh)
    version, params, _ = db.get_latest_model_version(source="live")
    lg_base = world["league_baselines"]

    games = fetcher.fetch_scoreboard(target_date, force=True)
    ref_assignments = fetcher.fetch_official_referee_assignments(force=True)
    sched_ctx = compute_team_schedule_context(world["completed_games"], target_date=target_date)

    players_by_team: Dict[str, List[Any]] = {}
    for p in world["players"]:
        players_by_team.setdefault(p.team, []).append(p)

    teams = world["teams"]
    ref_db = world["referees"]

    scope_lbl = f"{len(only_game_ids)} selected games" if only_game_ids is not None else f"{len(games)} games"
    print(f"\n[Pre-Game] Simulating {scope_lbl} on {target_date} with live model {version} ({n_sims} sims/game)...")
    preds_dicts: List[Dict[str, Any]] = []

    for g in games:
        ht, at = g.home_team, g.away_team
        if ht not in teams or at not in teams:
            continue

        # When doing selective late refresh, keep existing predictions for untouched games
        if only_game_ids is not None and g.game_id not in only_game_ids:
            existing = db.get_existing_pregame_prediction(g.game_id)
            if existing is not None:
                preds_dicts.append(existing)
            continue

        if g.status != "STATUS_SCHEDULED" and not overwrite_started:
            existing = db.get_existing_pregame_prediction(g.game_id)
            if existing is not None:
                print(
                    f"  [Locked] {at} @ {ht} status={g.status}; "
                    f"preserving pre-tipoff prediction ({existing.get('model_version')})."
                )
                preds_dicts.append(existing)
                continue

        h_team, a_team = teams[ht], teams[at]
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

        official_names = ref_assignments.get((at, ht), [])
        crew = build_referee_crew(official_names, ref_db, is_official=bool(official_names))

        mc = run_monte_carlo_game(
            game_id=g.game_id,
            game_date=target_date,
            home_team=h_team,
            away_team=a_team,
            home_roster=players_by_team.get(ht, []),
            away_roster=players_by_team.get(at, []),
            ref_crew=crew,
            params=params,
            model_version=version,
            n_sims=n_sims,
            base_seed=int(g.game_id[-6:]) if g.game_id[-6:].isdigit() else 2027,
            vegas_spread_home=g.vegas_spread_home,
            vegas_over_under=g.vegas_over_under,
            open_spread_home=g.open_spread_home,
            open_over_under=g.open_over_under,
            open_moneyline_home=g.open_moneyline_home,
            open_moneyline_away=g.open_moneyline_away,
            moneyline_home=g.moneyline_home,
            moneyline_away=g.moneyline_away,
            sportsbook_provider=g.sportsbook_provider,
            use_market_prior=not pure_only,
            include_pbp=True,
            league_baselines=lg_base,
        )
        db.save_prediction(mc, run_type="pregame")
        preds_dicts.append(mc.to_dict())
        open_txt = (
            f"Open {ht} {mc.open_spread_home:+.1f} / O/U {mc.open_over_under:.1f}"
            if (mc.open_spread_home is not None and mc.open_over_under is not None)
            else "Open TBD"
        )
        pure_txt = (
            f"Pure {mc.pure_exp_away_score:.1f}-{mc.pure_exp_home_score:.1f}"
            if mc.pure_exp_home_score is not None else ""
        )
        anc = mc.market_prior_applied or {}
        anc_txt = f" | ancErr m={anc['margin_err']:+.2f}/t={anc['total_err']:+.2f}" if "margin_err" in anc else ""
        print(
            f"  {at} @ {ht}: {mc.exp_away_score:.1f} - {mc.exp_home_score:.1f} ({pure_txt} | {open_txt}{anc_txt} | "
            f"HomeWin {mc.home_win_prob*100:.1f}% | Refs: {', '.join(crew.names()) or 'TBD'})"
        )

    alerts = db.get_boundary_alerts()
    md_text = generate_pregame_markdown(target_date, version, preds_dicts, boundary_alerts=alerts)
    md_path = REPORTS_DIR / f"pregame_{target_date}.md"
    md_path.write_text(md_text, encoding="utf-8")

    json_path = REPORTS_DIR / f"pregame_{target_date}.json"
    json_path.write_text(json.dumps(preds_dicts, ensure_ascii=False, indent=2), encoding="utf-8")

    bt_path = REPORTS_DIR / "latest_backtest.json"
    bt_summary = json.loads(bt_path.read_text(encoding="utf-8")) if bt_path.exists() else {}
    top_players = [p.to_dict() for p in sorted(world["players"], key=lambda x: (-x.ovr, -x.mpg))[:150]]
    teams_sum = [t.to_dict() for t in sorted(teams.values(), key=lambda x: -x.net_rtg)]
    refs_sum = [r.to_dict() for r in sorted(ref_db.values(), key=lambda x: -x.games)]
    dash_path = REPORTS_DIR / "dashboard.html"
    generate_dashboard_html(
        db,
        today_date=target_date,
        today_predictions=preds_dicts,
        backtest_summary=bt_summary,
        top_players=top_players,
        teams_summary=teams_sum,
        referees_summary=refs_sum,
        out_path=dash_path,
    )
    db.export_ledger()
    print(f"\n[Pre-Game] Recorded {len(preds_dicts)} simulations & exported text ledger.")
    print(f"[Pre-Game] Markdown report: {md_path}")
    print(f"[Pre-Game] Interactive dashboard: {dash_path}")
    return preds_dicts


def cmd_pregame(args: argparse.Namespace) -> None:
    db = SimulationDB(auto_import_ledger=True)
    fetcher = NBADataFetcher()
    target_date = args.date or _eastern_today()
    _run_pregame_games(
        db, fetcher, target_date,
        n_sims=args.sims,
        force_refresh=args.force,
        pure_only=getattr(args, "pure_only", False),
        overwrite_started=getattr(args, "overwrite_started", False),
    )


def _run_postgame(
    db: SimulationDB,
    fetcher: NBADataFetcher,
    target_date: str,
    lr: float = 0.55,
    force_calibrate: bool = False,
) -> Optional[Dict[str, Any]]:
    print(f"[Post-Game] Fetching actual completed NBA results for {target_date}...")
    games = fetcher.fetch_scoreboard(target_date, force=True)
    recorded = 0
    for g in games:
        if g.home_score is None or g.away_score is None:
            continue
        raw = fetcher.fetch_game_summary_cached(g.game_id, expected_completed=True)
        parsed = parse_espn_game_summary(raw, fallback_date=target_date) if raw else None
        if not parsed:
            continue
        ht, at = parsed["home_team"], parsed["away_team"]
        tb = parsed["team_box"]
        db.save_actual_result({
            "game_id": parsed["game_id"],
            "game_date": target_date,
            "home_team": ht,
            "away_team": at,
            "home_score": parsed["home_score"],
            "away_score": parsed["away_score"],
            "possessions": parsed["possessions"],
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
            "officials": parsed["officials"],
            "boxscore": {"home": tb[ht], "away": tb[at]},
        })
        recorded += 1
        print(f"  Recorded actual: {at} {parsed['away_score']} @ {ht} {parsed['home_score']} (Poss {parsed['possessions']:.1f})")

    version, params, team_res = db.get_latest_model_version(source="live")
    major_prefix = f"{version.split('.')[0]}." if "." in version else None
    all_matched = db.get_matched_predictions_and_actuals(
        run_types=("pregame",), limit=80, version_prefix=major_prefix
    )
    if not all_matched:
        all_matched = db.get_matched_predictions_and_actuals(run_types=("pregame",), limit=80)
    if len(all_matched) < 10 and major_prefix is None:
        all_matched = db.get_matched_predictions_and_actuals(run_types=("pregame", "backtest"), limit=80)
    day_matched = [r for r in all_matched if r["game_date"] == target_date]
    day_eval = evaluate_matched_games(day_matched)
    roll_eval = evaluate_matched_games(all_matched[:60])

    print(f"\n[Post-Game] Recorded {recorded} completed games for {target_date}.")
    if day_matched:
        print(
            f"[Post-Game] {target_date} ({len(day_matched)}g): Win={_fmt_rate_stat(day_eval.get('win_stats'))} | "
            f"MarginMAE={day_eval['margin_mae']:.2f} | TotalMAE={day_eval['total_mae']:.2f} | Brier={day_eval['brier_score']:.4f}"
        )

    if recorded == 0 or not all_matched:
        print(f"[Post-Game] Skipping calibration (recorded={recorded}, matched={len(all_matched)}).")
        db.export_ledger()
        return None

    if not force_calibrate and db.has_calibrated_date(target_date):
        print(f"[Post-Game] Model already calibrated for {target_date}; skipping duplicate version bump.")
        db.export_ledger()
        return None

    new_params, new_res, metrics_used, deltas = calibrate_model_parameters(
        params, team_res, all_matched[:60], learning_rate=lr
    )
    next_ver = db.next_version_name(version)
    db.save_model_version(
        version=next_ver,
        params=new_params,
        team_residuals=new_res,
        notes=f"Post-game calibration for {target_date} (series={major_prefix or 'all'}, day={len(day_matched)}, rolling={len(all_matched[:60])})",
        metrics=metrics_used,
        source="live",
    )
    db.log_calibration_run(
        from_version=version,
        to_version=next_ver,
        games_evaluated=len(day_matched) or len(all_matched[:60]),
        metrics_before=day_eval if day_matched else roll_eval,
        bias_summary=metrics_used.get("bias", {}),
        param_deltas=deltas,
        notes=f"Daily post-game calibration ({target_date})",
    )
    alerts = db.get_boundary_alerts()
    db.export_ledger()

    report_out = {
        "date": target_date,
        "recorded_actuals": recorded,
        "from_version": version,
        "to_version": next_ver,
        "day_evaluation": day_eval,
        "rolling_evaluation": roll_eval,
        "param_deltas": deltas,
        "boundary_alerts": alerts,
    }
    rep_path = REPORTS_DIR / f"postgame_calibration_{target_date}.json"
    rep_path.write_text(json.dumps(report_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Calibration] Live model updated: {version} -> {next_ver}")
    if alerts:
        print(f"[Calibration] WARNING boundary alerts: {json.dumps(alerts, ensure_ascii=False)}")
    print(f"[Calibration] Parameter updates: {json.dumps(deltas, ensure_ascii=False)}")
    print(f"[Calibration] Saved log to {rep_path} & exported text ledger.")
    return report_out


def cmd_postgame(args: argparse.Namespace) -> None:
    db = SimulationDB(auto_import_ledger=True)
    fetcher = NBADataFetcher()
    target_date = args.date or _eastern_yesterday()
    _run_postgame(db, fetcher, target_date, lr=args.lr, force_calibrate=getattr(args, "force_calibrate", False))


def cmd_auto(args: argparse.Namespace) -> None:
    """Smart DST-aware US/Eastern orchestrator for 30-min GitHub Actions cron (P0 #6)."""
    db = SimulationDB(auto_import_ledger=True)
    fetcher = NBADataFetcher()
    now_utc = datetime.now(timezone.utc)
    today_date = _eastern_today()
    prev_date = _eastern_yesterday()

    prev_games = fetcher.fetch_scoreboard(prev_date, force=True)
    today_games = fetcher.fetch_scoreboard(today_date, force=True)
    prev_calibrated = db.has_calibrated_date(prev_date)
    sched_ids = [g.game_id for g in today_games if g.status == "STATUS_SCHEDULED"]
    main_done = db.has_main_pregame_done(today_date, expected_game_ids=sched_ids or None)
    last_ref = db.get_last_refresh_times(today_date)

    plan = decide_actions(
        now_utc=now_utc,
        prev_date=prev_date,
        prev_games=prev_games,
        prev_calibrated=prev_calibrated,
        today_date=today_date,
        today_games=today_games,
        main_pregame_done=main_done,
        last_refreshed_utc=last_ref,
    )
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if args.plan:
        return

    if not plan["has_work"]:
        print("[Auto] Nothing due right now; exiting cleanly.")
        return

    if plan["do_postgame"]:
        _run_postgame(db, fetcher, prev_date, lr=0.55)
    if plan["do_main_pregame"]:
        _run_pregame_games(db, fetcher, today_date, n_sims=args.sims, force_refresh=True)
    elif plan["refresh_game_ids"]:
        _run_pregame_games(
            db, fetcher, today_date, n_sims=args.sims, force_refresh=True,
            only_game_ids=set(plan["refresh_game_ids"]),
        )


def cmd_backtest(args: argparse.Namespace) -> None:
    db = SimulationDB(auto_import_ledger=True)
    fetcher = NBADataFetcher()
    world = sync_live_world(db, fetcher, force_refresh=args.force)

    use_mkt = not args.pure_only
    mode_lbl = "Opening-Line-Informed 5v5 Sim" if use_mkt else "Pure Basketball 5v5 Sim"
    print(
        f"\n[Backtest] Running ISOLATED {args.days}-day zero-leakage walk-forward [{mode_lbl}] "
        f"from DEFAULT_CALIBRATION_PARAMS ({args.sims} sims/game)..."
    )
    summary = run_walk_forward_backtest(
        db=None,
        teams_meta=world["teams_meta"],
        completed_games=world["completed_games"],
        days=args.days,
        n_sims=args.sims,
        calibrate_daily=not args.no_calibrate,
        use_market_prior=use_mkt,
        start_params=DEFAULT_CALIBRATION_PARAMS,
        isolated_db=True,
    )

    if getattr(args, "ref_eval", False):
        summary["referee_model_comparison"] = evaluate_referee_models(world["completed_games"], test_days=args.days)
        print(f"[Ref Eval] {summary['referee_model_comparison']}")

    if getattr(args, "ablation", False):
        print(f"\n[Ablation] Running tactical matrix & coach blueprint ablation ({args.days}d, pure)...")
        summary["ablation"] = run_ablation_study(
            world["teams_meta"], world["completed_games"], days=args.days, n_sims=max(400, args.sims // 2)
        )
        for row in summary["ablation"]:
            print(
                f"  {row['variant']:26s} | Win={row['win_acc']*100:.1f}% | MarginMAE={row['margin_mae']:.2f} | "
                f"TotalMAE={row['total_mae']:.2f} | PureBias={row['pure_total_bias']:+.2f} | Brier={row['brier']:.4f}"
            )

    bt_path = REPORTS_DIR / "latest_backtest.json"
    bt_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    ov = summary["overall"]
    pb = ov.get("pure_basketball", {})
    print(f"\n=== Isolated Zero-Leakage Backtest ({summary['dates'][0]} -> {summary['dates'][-1]}) [{mode_lbl}] ===")
    print(
        f"Overall ({ov['eval_games']}g): Win={_fmt_rate_stat(ov.get('win_stats'))} | "
        f"MarginMAE={ov['margin_mae']:.2f} | TotalMAE={ov['total_mae']:.2f} | Brier={ov['brier_score']:.4f}"
    )
    if pb:
        print(
            f"Pure Basketball: MarginMAE={pb['pure_margin_mae']:.2f} | TotalMAE={pb['pure_total_mae']:.2f} | "
            f"PureTotalBias={pb['pure_total_bias']:+.2f} | vs Close p(M/T)={pb.get('pure_vs_close_margin_p')}/{pb.get('pure_vs_close_total_p')}"
        )
    if "opening_line_benchmark" in ov:
        ob = ov["opening_line_benchmark"]
        print(
            f"vs Open ({ob['games_with_open']}g): OpenWin={_fmt_rate_stat(ob.get('open_win_stats'))} | "
            f"OpenMAE(M/T)={ob['open_margin_mae']:.2f}/{ob['open_total_mae']} | "
            f"ATS={_fmt_rate_stat(ob.get('model_ats_open_stats'))} | O/U={_fmt_rate_stat(ob.get('model_ou_open_stats'))}"
        )
    if "vegas_benchmark" in ov:
        vb = ov["vegas_benchmark"]
        print(
            f"vs Close ({vb['games_with_odds']}g): CloseMAE(M/T)={vb['vegas_margin_mae']:.2f}/{vb['vegas_total_mae']} | "
            f"ATS={_fmt_rate_stat(vb.get('model_ats_close_stats'))} | O/U={_fmt_rate_stat(vb.get('model_ou_close_stats'))}"
        )
    lm = ov.get("line_movement_alignment", {})
    print(f"Line Movement Alignment: Spread={_fmt_rate_stat(lm.get('spread'))} | Total={_fmt_rate_stat(lm.get('total'))}")
    print(f"Final Params: {json.dumps(summary['final_params'])}")
    print(f"Saved backtest summary to {bt_path} (live DB untouched!)")


def cmd_simulate(args: argparse.Namespace) -> None:
    db = SimulationDB(auto_import_ledger=True)
    teams = db.load_teams()
    players = db.load_players()
    ref_db = db.load_referees()
    if not teams or not players:
        fetcher = NBADataFetcher()
        world = sync_live_world(db, fetcher)
        teams, players, ref_db = world["teams"], world["players"], world["referees"]

    away = normalize_team(args.away)
    home = normalize_team(args.home)
    if away not in teams or home not in teams:
        print(f"Invalid teams: {away} @ {home}")
        sys.exit(1)

    version, params, _ = db.get_latest_model_version(source="live")
    h_roster = [p for p in players if p.team == home]
    a_roster = [p for p in players if p.team == away]
    ref_names = [x.strip() for x in args.refs.split(",") if x.strip()] if args.refs else []
    crew = build_referee_crew(ref_names, ref_db, is_official=bool(ref_names))

    mc = run_monte_carlo_game(
        game_id=f"custom_{away}_{home}",
        game_date=_eastern_today(),
        home_team=teams[home],
        away_team=teams[away],
        home_roster=h_roster,
        away_roster=a_roster,
        ref_crew=crew,
        params=params,
        model_version=version,
        n_sims=args.sims,
        open_spread_home=args.open_spread,
        open_over_under=args.open_total,
        vegas_spread_home=args.open_spread,
        vegas_over_under=args.open_total,
        use_market_prior=not args.pure_only,
        include_pbp=True,
    )
    print(generate_pregame_markdown(_eastern_today(), version, [mc.to_dict()]))


def cmd_status(_args: argparse.Namespace) -> None:
    db = SimulationDB(auto_import_ledger=True)
    version, params, _ = db.get_latest_model_version(source="live")
    counts = db.get_summary_counts()
    alerts = db.get_boundary_alerts()
    print(f"Live Model Version: {version}")
    print(f"Database Counts: {json.dumps(counts)}")
    print("Latest Calibrated Params (10 core params):")
    for k, v in sorted(params.items()):
        print(f"  {k:28s}: {v:.5f}")
    if alerts:
        print(f"Boundary Alerts: {json.dumps(alerts, ensure_ascii=False)}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="NBA Basketball Simulation & Self-Calibration Engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="Sync live NBA rosters, stats, injuries, coaches, and referees")
    p_sync.add_argument("--force", action="store_true")

    p_auto = sub.add_parser("auto", help="DST-aware US/ET dynamic scheduler entry point")
    p_auto.add_argument("--plan", action="store_true", help="Only print action plan JSON without executing")
    p_auto.add_argument("--sims", type=int, default=4000, help="Monte Carlo simulations per game")

    p_pre = sub.add_parser("pregame", help="Run daily pre-game simulations & record predictions")
    p_pre.add_argument("--date", type=str, default=None, help="Game date YYYY-MM-DD (default: today US/ET)")
    p_pre.add_argument("--sims", type=int, default=4000, help="Monte Carlo simulations per game (default: 4000)")
    p_pre.add_argument("--pure-only", action="store_true", help="Disable opening-line Bayesian prior")
    p_pre.add_argument("--overwrite-started", action="store_true", help="Re-simulate even if game already started")
    p_pre.add_argument("--force", action="store_true", help="Bypass HTTP cache")

    p_post = sub.add_parser("postgame", help="Fetch actual results, evaluate predictions & calibrate live model")
    p_post.add_argument("--date", type=str, default=None, help="Completed game date YYYY-MM-DD (default: yesterday US/ET)")
    p_post.add_argument("--lr", type=float, default=0.55, help="Calibration learning rate")
    p_post.add_argument("--force-calibrate", action="store_true", help="Force calibration even if date already calibrated")

    p_bt = sub.add_parser("backtest", help="Run ISOLATED zero-leakage walk-forward backtest (never modifies live DB)")
    p_bt.add_argument("--days", type=int, default=13, help="Number of recent game days to backtest")
    p_bt.add_argument("--sims", type=int, default=1000, help="Simulations per game during backtest")
    p_bt.add_argument("--no-calibrate", action="store_true", help="Disable daily calibration updates")
    p_bt.add_argument("--pure-only", action="store_true", help="Disable opening-line Bayesian prior")
    p_bt.add_argument("--ablation", action="store_true", help="Also run tactical matrix & coach blueprint ablation")
    p_bt.add_argument("--ref-eval", action="store_true", help="Also compare Ridge vs Legacy referee next-day FTA corr")
    p_bt.add_argument("--force", action="store_true")

    p_sim = sub.add_parser("simulate", help="Simulate any specific matchup on demand")
    p_sim.add_argument("--away", required=True, help="Away team abbreviation (e.g. DAL)")
    p_sim.add_argument("--home", required=True, help="Home team abbreviation (e.g. PHI)")
    p_sim.add_argument("--sims", type=int, default=4000)
    p_sim.add_argument("--refs", type=str, default="", help="Comma-separated referee names")
    p_sim.add_argument("--open-spread", type=float, default=None, help="Opening home spread (e.g. -4.5)")
    p_sim.add_argument("--open-total", type=float, default=None, help="Opening over/under total (e.g. 224.5)")
    p_sim.add_argument("--pure-only", action="store_true", help="Disable opening-line Bayesian prior")

    sub.add_parser("status", help="Show live model version, DB counts, and current calibrated parameters")

    args = parser.parse_args()
    if args.command == "sync":
        sync_live_world(SimulationDB(auto_import_ledger=True), NBADataFetcher(), force_refresh=args.force)
    elif args.command == "auto":
        cmd_auto(args)
    elif args.command == "pregame":
        cmd_pregame(args)
    elif args.command == "postgame":
        cmd_postgame(args)
    elif args.command == "backtest":
        cmd_backtest(args)
    elif args.command == "simulate":
        cmd_simulate(args)
    elif args.command == "status":
        cmd_status(args)


if __name__ == "__main__":
    main()
