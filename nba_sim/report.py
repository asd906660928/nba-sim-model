"""Markdown report and interactive standalone HTML dashboard generator for daily NBA simulations & calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import REPORTS_DIR, TEAM_FULL_NAMES
from .db import SimulationDB


def generate_pregame_markdown(
    game_date: str,
    model_version: str,
    predictions: List[Dict[str, Any]],
    boundary_alerts: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Generate a rich Chinese pre-game simulation & tactical scouting report."""
    # Check pure model total bias vs opening lines for transparent warning banner (P1 #11)
    bias_diffs = [
        (p["pure_exp_home_score"] + p["pure_exp_away_score"]) - p["open_over_under"]
        for p in predictions
        if p.get("pure_exp_home_score") is not None and p.get("pure_exp_away_score") is not None and p.get("open_over_under") is not None
    ]
    avg_pure_bias = (sum(bias_diffs) / len(bias_diffs)) if bias_diffs else 0.0

    lines = [
        f"# 🏀 NBA 赛前比赛模拟与官方盘口融合预测报告 ({game_date})",
        f"> **模型版本**: `{model_version}` | **场次**: {len(predictions)} 场 | **模拟方式**: C99 逐回合 5v5 蒙特卡洛引擎（纯基准≥2000次，主模拟默认4000次）+ 官方初盘迭代锚定",
        "> **免责声明**：本报告中的所有盘口数据（DraftKings）仅用于模型评估与对照基准，**不构成任何投注建议**。",
    ]
    if bias_diffs and abs(avg_pure_bias) >= 3.0:
        lines.append(
            f"> ⚠️ **偏差提示**：当日纯模型总分相对官方初盘均值偏差 `{avg_pure_bias:+.2f}` 分（总分存在已知偏差，解读大分%/让分覆盖%请谨慎；请结合校准日志核查）。"
        )
    if boundary_alerts:
        alert_txt = ", ".join(
            f"`{a['param']}={a['value']}`（连续{a['streak']}天贴近{a['side']}边界 `{a['bound']}`）"
            for a in boundary_alerts
        )
        lines.append(f"> ⚠️ **参数贴边报警（需优先排查结构问题）**：{alert_txt}")
    lines.extend([
        "",
        "## 今日比赛预测与官方盘口总览",
        "",
        "| 客队 @ 主队 | 融合模型比分 (纯篮球) | 主队胜率 | 模型让分/总分 | 官方初盘 (让分/总分) | 即时盘 (让分/总分) | 让分覆盖% / 大分% | 裁判尺度 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for p in predictions:
        vs = f"{p['away_team']} @ **{p['home_team']}**"
        pure_h = p.get("pure_exp_home_score")
        pure_a = p.get("pure_exp_away_score")
        pure_str = f" ({pure_a:.0f}-{pure_h:.0f})" if (pure_h is not None and pure_a is not None) else ""
        score = f"**{p['exp_away_score']:.1f}-{p['exp_home_score']:.1f}**{pure_str}"
        wp = f"{p['home_win_prob']*100:.1f}%"
        model_line = f"{p['home_team']} {-p['exp_margin_home']:+.1f} / {p['exp_total']:.1f}"
        open_str = (
            f"{p['open_spread_home']:+.1f} / {p['open_over_under']:.1f}"
            if (p.get("open_spread_home") is not None and p.get("open_over_under") is not None)
            else "—"
        )
        cur_str = (
            f"{p['vegas_spread_home']:+.1f} / {p['vegas_over_under']:.1f}"
            if (p.get("vegas_spread_home") is not None and p.get("vegas_over_under") is not None)
            else "—"
        )
        ats_p = p.get("home_cover_open_prob")
        ou_p = p.get("over_open_prob")
        edge_str = (
            f"主盘 {ats_p*100:.0f}% / 大 {ou_p*100:.0f}%"
            if (ats_p is not None and ou_p is not None)
            else "—"
        )
        ref_style = p.get("referee_crew", {}).get("style_summary", "默认")
        lines.append(f"| {vs} | {score} | {wp} | {model_line} | {open_str} | {cur_str} | {edge_str} | {ref_style} |")

    for p in predictions:
        ht, at = p["home_team"], p["away_team"]
        tm = p.get("tactical_matchup", {})
        ref = p.get("referee_crew", {})
        rep = p.get("representative_game", {})
        mp = p.get("market_prior_applied") or {}
        odds_line = "暂无官方盘口"
        if p.get("open_spread_home") is not None and p.get("open_over_under") is not None:
            sp_move = (
                f" → 即时 `{p['vegas_spread_home']:+.1f}`"
                if (p.get("vegas_spread_home") is not None and p["vegas_spread_home"] != p["open_spread_home"])
                else ""
            )
            ou_move = (
                f" → 即时 `{p['vegas_over_under']:.1f}`"
                if (p.get("vegas_over_under") is not None and p["vegas_over_under"] != p["open_over_under"])
                else ""
            )
            ml_txt = (
                f" | 独赢初盘 `{ht} {p['open_moneyline_home']:+d}` / `{at} {p['open_moneyline_away']:+d}`"
                if (p.get("open_moneyline_home") is not None and p.get("open_moneyline_away") is not None)
                else ""
            )
            odds_line = (
                f"{p.get('sportsbook_provider', 'DraftKings')} 初盘让分 `{ht} {p['open_spread_home']:+.1f}`{sp_move} | "
                f"初盘大小分 `{p['open_over_under']:.1f}`{ou_move}{ml_txt}"
            )
            if p.get("home_cover_open_prob") is not None and p.get("over_open_prob") is not None:
                odds_line += f" | 模拟击穿初盘主让 `{p['home_cover_open_prob']*100:.1f}%` / 大分 `{p['over_open_prob']*100:.1f}%`"
        pure_note = ""
        if p.get("pure_exp_home_score") is not None and mp:
            anc_txt = ""
            if mp.get("target_margin") is not None:
                anc_txt = (
                    f", 迭代锚定 {mp.get('iterations', 0)}轮 误差 分差`{mp.get('margin_err', 0):+.2f}`/总分`{mp.get('total_err', 0):+.2f}`"
                )
            pure_note = (
                f" (纯篮球基准 `{at} {p['pure_exp_away_score']:.1f}` - `{ht} {p['pure_exp_home_score']:.1f}`，"
                f"初盘先验: 节奏 `{mp.get('pace_delta', 0):+.2f}`, 主/客投篮 `{mp.get('home_fg_delta', 0)*100:+.2f}%/{mp.get('away_fg_delta', 0)*100:+.2f}%`{anc_txt})"
            )
        lines.extend([
            "",
            f"---",
            f"## {at} ({TEAM_FULL_NAMES.get(at, at)}) @ {ht} ({TEAM_FULL_NAMES.get(ht, ht)})",
            "",
            f"- **蒙特卡洛预期 ({p['n_sims']} 次模拟)**: `{at} {p['exp_away_score']:.1f}` - `{ht} {p['exp_home_score']:.1f}` | 主队胜率 **{p['home_win_prob']*100:.1f}%** | 分差标准差 `±{p['margin_std']:.1f}` | 加时概率 `{p['ot_prob']*100:.1f}%`{pure_note}",
            f"- **NBA 官方盘口 ({p.get('sportsbook_provider', 'DraftKings')})**: {odds_line}",
            f"- **裁判组 (Ridge 去球队效应)**: {', '.join(ref.get('names', [])) or '待公布'} — {ref.get('style_summary', '')} (犯规x{ref.get('foul_rate_mult', 1.0):.2f}, 罚球x{ref.get('fta_rate_mult', 1.0):.2f}, 主哨偏移 {ref.get('home_whistle_bias', 0.0):+.3f})",
            f"- **主帅战术博弈**:",
            f"  - **{ht} 主帅 {tm.get('home_context', {}).get('coach', '')}** ({tm.get('home_context', {}).get('record', '')}, 休息{tm.get('home_context', {}).get('rest_days', 1)}天): {tm.get('home_off_vs_away_def', {}).get('off_style', '')} | 防守: {tm.get('away_off_vs_home_def', {}).get('def_scheme_desc', '')}",
            f"  - **{at} 主帅 {tm.get('away_context', {}).get('coach', '')}** ({tm.get('away_context', {}).get('record', '')}, 休息{tm.get('away_context', {}).get('rest_days', 1)}天, 旅途{tm.get('away_context', {}).get('travel_miles', 0):.0f}英里): {tm.get('away_off_vs_home_def', {}).get('off_style', '')} | 防守: {tm.get('home_off_vs_away_def', {}).get('def_scheme_desc', '')}",
            f"  - **克制分析**: {'; '.join(tm.get('home_off_vs_away_def', {}).get('notes', []) + tm.get('away_off_vs_home_def', {}).get('notes', []))}",
        ])

        # Injuries
        h_injs = [f"{i['name']}({i['status']},{int(i['play_prob']*100)}%)" for i in p.get("home_injuries", [])[:6]]
        a_injs = [f"{i['name']}({i['status']},{int(i['play_prob']*100)}%)" for i in p.get("away_injuries", [])[:6]]
        lines.append(f"- **伤病名单**: `{ht}`: {', '.join(h_injs) or '全员健康'} | `{at}`: {', '.join(a_injs) or '全员健康'}")
        lines.append(f"- **预计首发五人**: `{ht}`: {', '.join(p['home_starters'])} | `{at}`: {', '.join(p['away_starters'])}")

        if rep:
            qh = " / ".join(str(x) for x in rep.get("quarters_home", []))
            qa = " / ".join(str(x) for x in rep.get("quarters_away", []))
            lines.append(f"- **代表场次单场模拟过程**: `{at} {rep['away_score']}` ({qa}) — `{ht} {rep['home_score']}` ({qh})")

        # Top projected players
        lines.extend(["", f"### {at} & {ht} 核心轮换模拟数据预测", ""])
        lines.append("| 球队 | 球员 | 角色 | 预计时间 | 得分 | 篮板 | 助攻 | 抢断 | 盖帽 | 犯规 | 命中% | 3分% |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for tcode in (at, ht):
            for pr in p.get("player_projections", {}).get(tcode, [])[:8]:
                role = "首发" if pr["start_pct"] >= 50 else "替补"
                lines.append(
                    f"| {tcode} | {pr['name']} ({pr['pos']}) | {role} | {pr['min']:.1f} | **{pr['pts']:.1f}** | {pr['reb']:.1f} | {pr['ast']:.1f} | {pr['stl']:.1f} | {pr['blk']:.1f} | {pr['pf']:.1f} | {pr['fg_pct']:.1f}% | {pr['fg3_pct']:.1f}% |"
                )

    return "\n".join(lines) + "\n"


def generate_dashboard_html(
    db: SimulationDB,
    today_date: str,
    today_predictions: List[Dict[str, Any]],
    backtest_summary: Optional[Dict[str, Any]] = None,
    top_players: Optional[List[Dict[str, Any]]] = None,
    teams_summary: Optional[List[Dict[str, Any]]] = None,
    referees_summary: Optional[List[Dict[str, Any]]] = None,
    out_path: Optional[Path] = None,
) -> str:
    """Generate a rich, self-contained, theme-adaptive HTML dashboard showcasing all model components."""
    version, params, team_res = db.get_latest_model_version()
    cal_history = db.get_calibration_history(limit=20)
    versions = db.list_model_versions(limit=20)
    matched_recent = db.get_matched_predictions_and_actuals(limit=60)

    payload = {
        "today_date": today_date,
        "model_version": version,
        "params": params,
        "predictions": today_predictions,
        "backtest": backtest_summary or {},
        "cal_history": list(reversed(cal_history)),
        "versions": list(reversed(versions)),
        "recent_eval": [
            {
                "date": r["game_date"],
                "matchup": f"{r['away_team']} @ {r['home_team']}",
                "pred": f"{r['exp_away_score']:.1f}-{r['exp_home_score']:.1f}",
                "actual": f"{r['act_away_score']}-{r['act_home_score']}",
                "pred_margin": round(r["exp_home_score"] - r["exp_away_score"], 1),
                "act_margin": r["act_home_score"] - r["act_away_score"],
                "home_wp": round(r["home_win_prob"] * 100, 1),
                "hit": (r["home_win_prob"] >= 0.5 and r["act_home_won"] == 1) or (r["home_win_prob"] < 0.5 and r["act_home_won"] == 0),
                "vegas_spread": r.get("vegas_spread_home"),
            }
            for r in matched_recent[:40]
        ],
        "players": (top_players or [])[:150],
        "teams": teams_summary or [],
        "referees": (referees_summary or [])[:60],
        "counts": db.get_summary_counts(),
    }

    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NBA 智能比赛模拟与每日自校准系统 ({today_date})</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-0 m-0">
  <div class="max-w-7xl mx-auto px-4 sm:px-6 py-5 space-y-5 min-w-0">
    <!-- Header -->
    <div class="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-[var(--border)]">
      <div>
        <div class="flex items-center gap-2.5 flex-wrap">
          <h1 class="text-xl font-bold tracking-tight">NBA 逐回合比赛模拟与自校准系统</h1>
          <span id="badge-ver" class="px-2.5 py-0.5 text-xs font-mono font-semibold rounded-full bg-[var(--primary)] text-[var(--primary-foreground)]"></span>
          <span class="px-2.5 py-0.5 text-xs font-mono rounded-full border border-[var(--border)] text-[var(--muted-foreground)]">{today_date} 赛程</span>
        </div>
        <p class="text-xs text-[var(--muted-foreground)] mt-1">
          全联盟 500+ 球员 17 维能力值 · 30 支球队主帅战术克制矩阵 · 官方裁判吹罚尺度 · 实时伤病与近期状态 · 赛后自动校准迭代
        </p>
      </div>
      <div id="kpi-strip" class="flex flex-wrap gap-2 text-xs"></div>
    </div>

    <!-- Navigation Tabs -->
    <div class="flex gap-1.5 overflow-x-auto whitespace-nowrap pb-1 border-b border-[var(--border)]" id="nav-tabs">
      <button data-tab="slate" class="tab-btn px-3.5 py-2 text-xs font-medium rounded-t-md border-b-2 border-[var(--primary)] text-[var(--foreground)]">今日比赛模拟</button>
      <button data-tab="pbp" class="tab-btn px-3.5 py-2 text-xs font-medium rounded-t-md border-b-2 border-transparent text-[var(--muted-foreground)]">单场过程与球星数据</button>
      <button data-tab="calibration" class="tab-btn px-3.5 py-2 text-xs font-medium rounded-t-md border-b-2 border-transparent text-[var(--muted-foreground)]">模型校准与回测迭代</button>
      <button data-tab="players" class="tab-btn px-3.5 py-2 text-xs font-medium rounded-t-md border-b-2 border-transparent text-[var(--muted-foreground)]">全联盟球员能力库</button>
      <button data-tab="tactics" class="tab-btn px-3.5 py-2 text-xs font-medium rounded-t-md border-b-2 border-transparent text-[var(--muted-foreground)]">球队战术与教练布置</button>
      <button data-tab="referees" class="tab-btn px-3.5 py-2 text-xs font-medium rounded-t-md border-b-2 border-transparent text-[var(--muted-foreground)]">裁判吹罚尺度库</button>
    </div>

    <!-- Tab Panels -->
    <section id="tab-slate" class="space-y-4"></section>
    <section id="tab-pbp" class="hidden space-y-4"></section>
    <section id="tab-calibration" class="hidden space-y-4"></section>
    <section id="tab-players" class="hidden space-y-4"></section>
    <section id="tab-tactics" class="hidden space-y-4"></section>
    <section id="tab-referees" class="hidden space-y-4"></section>
  </div>

  <script>
    const DATA = {data_json};
    let selectedGameIdx = 0;
    let playerSearch = "";
    let playerTeamFilter = "ALL";

    function el(tag, cls, html) {{
      const d = document.createElement(tag);
      if (cls) d.className = cls;
      if (html !== undefined) d.innerHTML = html;
      return d;
    }}

    function fmtNum(v, d = 1) {{
      return (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d);
    }}

    function initHeader() {{
      document.getElementById("badge-ver").textContent = DATA.model_version;
      const bt = DATA.backtest.overall || {{}};
      const strip = document.getElementById("kpi-strip");
      const kpis = [
        ["活跃球员库", DATA.counts.players + " 人"],
        ["裁判尺度库", DATA.counts.referees + " 名"],
        ["回测胜率", bt.win_acc ? (bt.win_acc * 100).toFixed(1) + "%" : "—"],
        ["分差 MAE", bt.margin_mae ? bt.margin_mae.toFixed(1) + " 分" : "—"],
        ["校准迭代", DATA.counts.calibration_runs + " 次"],
      ];
      strip.innerHTML = kpis.map(([k, v]) => `
        <div class="px-3 py-1.5 rounded-lg bg-[var(--card)] border border-[var(--border)]">
          <div class="text-[var(--muted-foreground)] text-xs">${{k}}</div>
          <div class="font-mono font-bold text-sm tabular-nums">${{v}}</div>
        </div>
      `).join("");
    }}

    function renderSlate() {{
      const root = document.getElementById("tab-slate");
      if (!DATA.predictions.length) {{
        root.innerHTML = `<div class="p-6 rounded-xl bg-[var(--card)] border border-[var(--border)] text-sm text-[var(--muted-foreground)]">今日暂无安排 NBA 常规赛，可切换查看「模型校准与回测迭代」或「全联盟球员能力库」。</div>`;
        return;
      }}
      root.innerHTML = "";
      const grid = el("div", "grid grid-cols-1 lg:grid-cols-2 gap-4");
      DATA.predictions.forEach((g, idx) => {{
        const tm = g.tactical_matchup || {{}};
        const ref = g.referee_crew || {{}};
        const hc = tm.home_context || {{}};
        const ac = tm.away_context || {{}};
        const hwp = (g.home_win_prob * 100).toFixed(1);
        const awp = (g.away_win_prob * 100).toFixed(1);
        const spreadTxt = `${{g.home_team}} ${{-g.exp_margin_home >= 0 ? "+" : ""}}${{(-g.exp_margin_home).toFixed(1)}}`;
        const openTxt = (g.open_spread_home !== null && g.open_spread_home !== undefined)
          ? `初盘 ${{g.home_team}} ${{g.open_spread_home > 0 ? "+" : ""}}${{g.open_spread_home}} / ${{g.open_over_under}}`
          : "初盘待定";
        const curTxt = (g.vegas_spread_home !== null && g.vegas_spread_home !== undefined)
          ? `即时 ${{g.vegas_spread_home > 0 ? "+" : ""}}${{g.vegas_spread_home}} / ${{g.vegas_over_under}}`
          : "";
        const pureTxt = (g.pure_exp_away_score !== null && g.pure_exp_home_score !== null && g.pure_exp_away_score !== undefined)
          ? `纯篮球 ${{fmtNum(g.pure_exp_away_score,1)}}-${{fmtNum(g.pure_exp_home_score,1)}}`
          : "";
        const edgeTxt = (g.home_cover_open_prob !== null && g.over_open_prob !== null && g.home_cover_open_prob !== undefined)
          ? `击穿初盘主让 ${{(g.home_cover_open_prob*100).toFixed(0)}}% · 大分 ${{(g.over_open_prob*100).toFixed(0)}}%`
          : "";
        const hInj = (g.home_injuries || []).filter(i => i.play_prob < 0.9).slice(0, 4).map(i => `<span class="px-1.5 py-0.5 rounded bg-[var(--background)] border border-[var(--border)]">${{i.name}} (${{i.status}})</span>`).join(" ");
        const aInj = (g.away_injuries || []).filter(i => i.play_prob < 0.9).slice(0, 4).map(i => `<span class="px-1.5 py-0.5 rounded bg-[var(--background)] border border-[var(--border)]">${{i.name}} (${{i.status}})</span>`).join(" ");

        const card = el("div", "rounded-xl bg-[var(--card)] border border-[var(--border)] p-4 space-y-3.5 hover:border-[var(--primary)] transition-colors");
        card.innerHTML = `
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div class="text-xs font-mono text-[var(--muted-foreground)]">${{g.date}} · ${{g.n_sims}}次模拟 ${{pureTxt ? "· " + pureTxt : ""}}</div>
            <div class="text-xs font-mono text-[var(--muted-foreground)]">${{openTxt}} ${{curTxt ? "→ " + curTxt : ""}}</div>
          </div>

          <div class="grid grid-cols-3 items-center gap-2 py-1">
            <div>
              <div class="text-lg font-bold">${{g.away_team}} <span class="text-xs font-normal text-[var(--muted-foreground)]">客 ${{ac.record || ""}}</span></div>
              <div class="text-xs text-[var(--muted-foreground)]">${{ac.coach || ""}} · 休${{ac.rest_days ?? 1}}天</div>
              <div class="text-2xl font-mono font-bold tabular-nums mt-1">${{fmtNum(g.exp_away_score, 1)}}</div>
              <div class="text-xs text-[var(--muted-foreground)] font-mono">胜率 ${{awp}}%</div>
            </div>
            <div class="text-center space-y-1">
              <div class="text-xs font-mono px-2 py-1 rounded bg-[var(--background)] border border-[var(--border)]">${{spreadTxt}}</div>
              <div class="text-xs font-mono text-[var(--muted-foreground)]">总分 ${{fmtNum(g.exp_total, 1)}}</div>
              <div class="text-xs font-mono text-[var(--muted-foreground)]">回合 ${{fmtNum(g.exp_possessions, 1)}}</div>
            </div>
            <div class="text-right">
              <div class="text-lg font-bold"><span class="text-xs font-normal text-[var(--muted-foreground)]">主 ${{hc.record || ""}}</span> ${{g.home_team}}</div>
              <div class="text-xs text-[var(--muted-foreground)]">${{hc.coach || ""}} · 休${{hc.rest_days ?? 1}}天</div>
              <div class="text-2xl font-mono font-bold tabular-nums mt-1">${{fmtNum(g.exp_home_score, 1)}}</div>
              <div class="text-xs text-[var(--muted-foreground)] font-mono">胜率 ${{hwp}}%</div>
            </div>
          </div>

          ${{edgeTxt ? `<div class="text-xs font-mono text-center py-1 rounded bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]">${{g.sportsbook_provider || "DraftKings"}} · ${{edgeTxt}}</div>` : ""}}

          <!-- Win prob bar -->
          <div class="w-full h-2.5 rounded-full overflow-hidden flex bg-[var(--background)]">
            <div style="width:${{awp}}%; background: var(--chart-2)"></div>
            <div style="width:${{hwp}}%; background: var(--chart-1)"></div>
          </div>

          <!-- Starting 5 -->
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs pt-1 border-t border-[var(--border)]">
            <div>
              <div class="font-semibold text-[var(--muted-foreground)] mb-1">${{g.away_team}} 预计首发五人</div>
              <div class="leading-relaxed">${{(g.away_starters || []).join(" · ")}}</div>
            </div>
            <div>
              <div class="font-semibold text-[var(--muted-foreground)] mb-1">${{g.home_team}} 预计首发五人</div>
              <div class="leading-relaxed">${{(g.home_starters || []).join(" · ")}}</div>
            </div>
          </div>

          <!-- Referee & Tactics -->
          <div class="text-xs space-y-1.5 pt-2 border-t border-[var(--border)]">
            <div><span class="font-semibold text-[var(--muted-foreground)]">裁判组:</span> ${{(ref.names || []).join(", ") || "待定"}} · <span class="text-[var(--foreground)]">${{ref.style_summary || ""}}</span> (预计犯规 ${{fmtNum(g.exp_away_pf + g.exp_home_pf, 1)}} / 罚球 ${{fmtNum(g.exp_away_fta + g.exp_home_fta, 1)}})</div>
            <div><span class="font-semibold text-[var(--muted-foreground)]">战术博弈:</span> ${{((tm.home_off_vs_away_def || {{}}).notes || []).concat((tm.away_off_vs_home_def || {{}}).notes || []).slice(0, 2).join("；")}}</div>
            <div class="flex flex-wrap gap-1 pt-0.5"><span class="font-semibold text-[var(--muted-foreground)]">主要伤病:</span> ${{aInj || "客队健康"}} / ${{hInj || "主队健康"}}</div>
          </div>

          <div class="pt-1 flex justify-end">
            <button onclick="openGameDetail(${{idx}})" class="px-3 py-1.5 text-xs font-medium rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] hover:opacity-90">
              查看单场过程 / 轮换 / 球员数据 →
            </button>
          </div>
        `;
        grid.appendChild(card);
      }});
      root.appendChild(grid);
    }}

    function openGameDetail(idx) {{
      selectedGameIdx = idx;
      switchTab("pbp");
      renderPbp();
    }}

    function renderPbp() {{
      const root = document.getElementById("tab-pbp");
      if (!DATA.predictions.length) {{
        root.innerHTML = `<div class="p-6 rounded-xl bg-[var(--card)] border border-[var(--border)] text-sm text-[var(--muted-foreground)]">暂无今日模拟场次。</div>`;
        return;
      }}
      const g = DATA.predictions[selectedGameIdx] || DATA.predictions[0];
      const rep = g.representative_game || {{}};
      const wp = rep.win_prob_timeline || [];

      // Game selector buttons
      const selectorHtml = DATA.predictions.map((item, i) => `
        <button onclick="openGameDetail(${{i}})" class="px-3 py-1.5 rounded-lg text-xs font-mono border ${{i === selectedGameIdx ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]' : 'bg-[var(--card)] border-[var(--border)] text-[var(--muted-foreground)]'}}">
          ${{item.away_team}} @ ${{item.home_team}} (${{fmtNum(item.exp_away_score,0)}}-${{fmtNum(item.exp_home_score,0)}})
        </button>
      `).join("");

      // Build Win Probability SVG chart
      let svgHtml = "";
      if (wp.length >= 2) {{
        const W = 720, H = 190, padL = 42, padR = 16, padT = 16, padB = 26;
        const maxMin = Math.max(48, wp[wp.length - 1].elapsed_min || 48);
        const pts = wp.map(pt => {{
          const x = padL + (pt.elapsed_min / maxMin) * (W - padL - padR);
          const y = padT + (1 - pt.home_win_prob) * (H - padT - padB);
          return `${{x.toFixed(1)}},${{y.toFixed(1)}}`;
        }}).join(" ");
        const midY = padT + 0.5 * (H - padT - padB);
        svgHtml = `
          <svg viewBox="0 0 ${{W}} ${{H}}" class="w-full h-44">
            <line x1="${{padL}}" y1="${{midY}}" x2="${{W-padR}}" y2="${{midY}}" stroke="var(--border)" stroke-dasharray="4 4" />
            ${{[12,24,36,48].map(m => {{
              const x = padL + (m / maxMin) * (W - padL - padR);
              return `<line x1="${{x}}" y1="${{padT}}" x2="${{x}}" y2="${{H-padB}}" stroke="var(--border)" opacity="0.5"/><text x="${{x}}" y="${{H-6}}" text-anchor="middle" fill="var(--muted-foreground)" font-size="12">Q${{m/12}}</text>`;
            }}).join("")}}
            <text x="6" y="${{padT+8}}" fill="var(--muted-foreground)" font-size="12">${{g.home_team}} 100%</text>
            <text x="6" y="${{midY+4}}" fill="var(--muted-foreground)" font-size="12">50%</text>
            <text x="6" y="${{H-padB}}" fill="var(--muted-foreground)" font-size="12">${{g.away_team}} 100%</text>
            <polyline fill="none" stroke="var(--chart-1)" stroke-width="2.5" points="${{pts}}" />
          </svg>
        `;
      }}

      const qh = rep.quarters_home || [];
      const qa = rep.quarters_away || [];
      const qHeaders = qh.map((_, i) => i < 4 ? `Q${{i+1}}` : `OT${{i-3}}`);

      function projTable(teamCode) {{
        const rows = (g.player_projections || {{}})[teamCode] || [];
        return `
          <div class="rounded-xl bg-[var(--card)] border border-[var(--border)] p-4 overflow-x-auto">
            <h3 class="text-sm font-bold mb-2">${{teamCode}} 首发五人与轮换模拟数据 (蒙特卡洛均值)</h3>
            <table class="w-full text-xs font-mono">
              <thead>
                <tr class="text-[var(--muted-foreground)] border-b border-[var(--border)]">
                  <th class="text-left py-1.5 font-sans">球员</th>
                  <th class="text-center py-1.5">首发%</th>
                  <th class="text-right py-1.5">MIN</th>
                  <th class="text-right py-1.5">PTS</th>
                  <th class="text-right py-1.5">REB</th>
                  <th class="text-right py-1.5">AST</th>
                  <th class="text-right py-1.5">STL</th>
                  <th class="text-right py-1.5">BLK</th>
                  <th class="text-right py-1.5">PF</th>
                  <th class="text-right py-1.5">FG%</th>
                  <th class="text-right py-1.5">3P%</th>
                </tr>
              </thead>
              <tbody>
                ${{rows.slice(0, 10).map(r => `
                  <tr class="border-b border-[var(--border)]/50">
                    <td class="py-1.5 font-sans ${{r.start_pct >= 50 ? 'font-semibold' : ''}}">${{r.name}} <span class="text-[var(--muted-foreground)]">(${{r.pos}})</span></td>
                    <td class="text-center py-1.5">${{r.start_pct >= 50 ? '首发' : '替补'}}</td>
                    <td class="text-right py-1.5">${{fmtNum(r.min)}}</td>
                    <td class="text-right py-1.5 font-bold">${{fmtNum(r.pts)}}</td>
                    <td class="text-right py-1.5">${{fmtNum(r.reb)}}</td>
                    <td class="text-right py-1.5">${{fmtNum(r.ast)}}</td>
                    <td class="text-right py-1.5">${{fmtNum(r.stl)}}</td>
                    <td class="text-right py-1.5">${{fmtNum(r.blk)}}</td>
                    <td class="text-right py-1.5">${{fmtNum(r.pf)}}</td>
                    <td class="text-right py-1.5">${{fmtNum(r.fg_pct)}}%</td>
                    <td class="text-right py-1.5">${{fmtNum(r.fg3_pct)}}%</td>
                  </tr>
                `).join("")}}
              </tbody>
            </table>
          </div>
        `;
      }}

      const pbpRows = (rep.play_by_play_highlights || []).map(ev => `
        <div class="flex items-start justify-between gap-3 py-1.5 border-b border-[var(--border)]/40 text-xs">
          <div class="flex items-center gap-2 shrink-0 font-mono">
            <span class="px-1.5 py-0.5 rounded bg-[var(--background)] border border-[var(--border)]">Q${{ev.q}} ${{ev.clock}}</span>
            <span class="px-1.5 py-0.5 rounded bg-[var(--secondary)] text-[var(--secondary-foreground)]">${{ev.play}}</span>
          </div>
          <div class="flex-1">${{ev.text}}</div>
          <div class="font-mono font-semibold shrink-0 tabular-nums">${{g.away_team}} ${{ev.away_score}} - ${{ev.home_score}} ${{g.home_team}}</div>
        </div>
      `).join("");

      root.innerHTML = `
        <div class="flex flex-wrap gap-2">${{selectorHtml}}</div>
        <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div class="lg:col-span-2 rounded-xl bg-[var(--card)] border border-[var(--border)] p-4">
            <div class="flex items-center justify-between mb-2">
              <h3 class="text-sm font-bold">代表场次胜率走势曲线 (${{g.away_team}} ${{rep.away_score ?? "—"}} - ${{rep.home_score ?? "—"}} ${{g.home_team}})</h3>
              <span class="text-xs font-mono text-[var(--muted-foreground)]">共模拟 ${{rep.total_pbp_events || 0}} 个关键回合</span>
            </div>
            ${{svgHtml}}
          </div>
          <div class="rounded-xl bg-[var(--card)] border border-[var(--border)] p-4 space-y-3">
            <h3 class="text-sm font-bold">单节比分模拟</h3>
            <table class="w-full text-xs font-mono">
              <thead>
                <tr class="text-[var(--muted-foreground)] border-b border-[var(--border)]">
                  <th class="text-left py-1">球队</th>
                  ${{qHeaders.map(h => `<th class="text-right py-1">${{h}}</th>`).join("")}}
                  <th class="text-right py-1 font-bold">总分</th>
                </tr>
              </thead>
              <tbody>
                <tr class="border-b border-[var(--border)]/50">
                  <td class="py-1.5 font-bold">${{g.away_team}}</td>
                  ${{qa.map(v => `<td class="text-right py-1.5">${{v}}</td>`).join("")}}
                  <td class="text-right py-1.5 font-bold">${{rep.away_score ?? "—"}}</td>
                </tr>
                <tr>
                  <td class="py-1.5 font-bold">${{g.home_team}}</td>
                  ${{qh.map(v => `<td class="text-right py-1.5">${{v}}</td>`).join("")}}
                  <td class="text-right py-1.5 font-bold">${{rep.home_score ?? "—"}}</td>
                </tr>
              </tbody>
            </table>
            <div class="text-xs text-[var(--muted-foreground)] space-y-1 pt-2 border-t border-[var(--border)]">
              <div>80% 置信区间 (${{g.away_team}}): <span class="font-mono text-[var(--foreground)]">${{g.away_score_p10}} - ${{g.away_score_p90}}</span></div>
              <div>80% 置信区间 (${{g.home_team}}): <span class="font-mono text-[var(--foreground)]">${{g.home_score_p10}} - ${{g.home_score_p90}}</span></div>
              <div>加时赛概率: <span class="font-mono text-[var(--foreground)]">${{(g.ot_prob * 100).toFixed(1)}}%</span></div>
            </div>
          </div>
        </div>
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
          ${{projTable(g.away_team)}}
          ${{projTable(g.home_team)}}
        </div>
        <div class="rounded-xl bg-[var(--card)] border border-[var(--border)] p-4">
          <h3 class="text-sm font-bold mb-2">比赛过程关键回合与决胜时刻实录 (Play-by-Play)</h3>
          <div class="max-h-96 overflow-y-auto pr-1">${{pbpRows}}</div>
        </div>
      `;
    }}

    function renderCalibration() {{
      const root = document.getElementById("tab-calibration");
      const bt = DATA.backtest || {{}};
      const ov = bt.overall || {{}};
      const h1 = bt.first_half || {{}};
      const h2 = bt.second_half || {{}};
      const vb = ov.vegas_benchmark || {{}};

      // Calibration trend SVG across daily versions
      const logs = bt.daily_logs || [];
      let chartSvg = "";
      if (logs.length >= 2) {{
        const W = 720, H = 180, pL = 44, pR = 16, pT = 18, pB = 28;
        const maes = logs.map(d => (d.day_metrics || {{}}).margin_mae || 10);
        const maxV = Math.max(18, ...maes) * 1.1;
        const pts = logs.map((d, i) => {{
          const x = pL + (i / Math.max(1, logs.length - 1)) * (W - pL - pR);
          const y = pT + (1 - maes[i] / maxV) * (H - pT - pB);
          return `${{x.toFixed(1)}},${{y.toFixed(1)}}`;
        }}).join(" ");
        chartSvg = `
          <svg viewBox="0 0 ${{W}} ${{H}}" class="w-full h-44">
            <line x1="${{pL}}" y1="${{H-pB}}" x2="${{W-pR}}" y2="${{H-pB}}" stroke="var(--border)" />
            <text x="6" y="${{pT+8}}" fill="var(--muted-foreground)" font-size="12">${{maxV.toFixed(0)}}分</text>
            <text x="6" y="${{H-pB}}" fill="var(--muted-foreground)" font-size="12">0分</text>
            <polyline fill="none" stroke="var(--chart-3)" stroke-width="2.5" points="${{pts}}" />
            ${{logs.map((d, i) => {{
              const x = pL + (i / Math.max(1, logs.length - 1)) * (W - pL - pR);
              const y = pT + (1 - maes[i] / maxV) * (H - pT - pB);
              return `<circle cx="${{x}}" cy="${{y}}" r="3.5" fill="var(--chart-1)" /><text x="${{x}}" y="${{H-8}}" text-anchor="middle" fill="var(--muted-foreground)" font-size="11">${{d.date.slice(5)}}</text>`;
            }}).join("")}}
          </svg>
        `;
      }}

      const paramRows = Object.entries(DATA.params || {{}}).map(([k, v]) => `
        <div class="flex items-center justify-between py-1 px-2 rounded bg-[var(--background)] border border-[var(--border)] text-xs font-mono">
          <span class="text-[var(--muted-foreground)]">${{k}}</span>
          <span class="font-semibold">${{Number(v).toFixed(4)}}</span>
        </div>
      `).join("");

      const evalRows = (DATA.recent_eval || []).map(r => `
        <tr class="border-b border-[var(--border)]/50">
          <td class="py-1.5 font-mono">${{r.date}}</td>
          <td class="py-1.5 font-semibold">${{r.matchup}}</td>
          <td class="py-1.5 font-mono text-center">${{r.pred}}</td>
          <td class="py-1.5 font-mono text-center font-bold">${{r.actual}}</td>
          <td class="py-1.5 font-mono text-right">${{r.home_wp}}%</td>
          <td class="py-1.5 text-center">${{r.hit ? '<span class="text-[var(--success)] font-bold">命中</span>' : '<span class="text-[var(--error)]">未中</span>'}}</td>
          <td class="py-1.5 font-mono text-right">${{Math.abs(r.pred_margin - r.act_margin).toFixed(1)}}</td>
        </tr>
      `).join("");

      root.innerHTML = `
        <div class="grid grid-cols-2 sm:grid-cols-5 gap-3">
          <div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)]">
            <div class="text-xs text-[var(--muted-foreground)]">回测总场次</div>
            <div class="text-xl font-mono font-bold mt-1">${{ov.eval_games || 0}} 场</div>
          </div>
          <div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)]">
            <div class="text-xs text-[var(--muted-foreground)]">胜负预测准确度</div>
            <div class="text-xl font-mono font-bold mt-1">${{ov.win_acc ? (ov.win_acc*100).toFixed(1) + "%" : "—"}}</div>
            <div class="text-xs text-[var(--muted-foreground)]">盘口基准 ${{vb.vegas_win_acc ? (vb.vegas_win_acc*100).toFixed(1) + "%" : "—"}}</div>
          </div>
          <div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)]">
            <div class="text-xs text-[var(--muted-foreground)]">分差 MAE (前→后半段)</div>
            <div class="text-xl font-mono font-bold mt-1">${{fmtNum(ov.margin_mae)}} 分</div>
            <div class="text-xs text-[var(--muted-foreground)]">${{fmtNum(h1.margin_mae)}} → ${{fmtNum(h2.margin_mae)}} (盘口 ${{fmtNum(vb.vegas_margin_mae)}})</div>
          </div>
          <div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)]">
            <div class="text-xs text-[var(--muted-foreground)]">总分 MAE (前→后半段)</div>
            <div class="text-xl font-mono font-bold mt-1">${{fmtNum(ov.total_mae)}} 分</div>
            <div class="text-xs text-[var(--muted-foreground)]">${{fmtNum(h1.total_mae)}} → ${{fmtNum(h2.total_mae)}} (盘口 ${{fmtNum(vb.vegas_total_mae)}})</div>
          </div>
          <div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)]">
            <div class="text-xs text-[var(--muted-foreground)]">Brier 概率校准分</div>
            <div class="text-xl font-mono font-bold mt-1">${{fmtNum(ov.brier_score, 4)}}</div>
            <div class="text-xs text-[var(--muted-foreground)]">越低越准 (&lt;0.25 优于随机)</div>
          </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div class="rounded-xl bg-[var(--card)] border border-[var(--border)] p-4">
            <h3 class="text-sm font-bold mb-2">每日滚动回测分差 MAE 趋势 (Walk-Forward Calibration)</h3>
            ${{chartSvg || '<div class="text-xs text-[var(--muted-foreground)]">暂无足够回测天数</div>'}}
          </div>
          <div class="rounded-xl bg-[var(--card)] border border-[var(--border)] p-4">
            <h3 class="text-sm font-bold mb-2">当前校准后物理参数 (${{DATA.model_version}})</h3>
            <div class="grid grid-cols-1 sm:grid-cols-2 gap-1.5 max-h-48 overflow-y-auto">${{paramRows}}</div>
          </div>
        </div>

        <div class="rounded-xl bg-[var(--card)] border border-[var(--border)] p-4 overflow-x-auto">
          <h3 class="text-sm font-bold mb-2">近期真实赛果 vs 模型赛前模拟复盘</h3>
          <table class="w-full text-xs">
            <thead>
              <tr class="text-[var(--muted-foreground)] border-b border-[var(--border)]">
                <th class="text-left py-1.5">日期</th>
                <th class="text-left py-1.5">对阵</th>
                <th class="text-center py-1.5">模型模拟</th>
                <th class="text-center py-1.5">实际赛果</th>
                <th class="text-right py-1.5">主胜预测</th>
                <th class="text-center py-1.5">赛果命中</th>
                <th class="text-right py-1.5">分差误差</th>
              </tr>
            </thead>
            <tbody>${{evalRows}}</tbody>
          </table>
        </div>
      `;
    }}

    function renderPlayers() {{
      const root = document.getElementById("tab-players");
      const teams = ["ALL", ...Array.from(new Set(DATA.players.map(p => p.team))).sort()];
      const filtered = DATA.players.filter(p => {{
        const okTeam = playerTeamFilter === "ALL" || p.team === playerTeamFilter;
        const okText = !playerSearch || p.name.toLowerCase().includes(playerSearch.toLowerCase());
        return okTeam && okText;
      }}).slice(0, 60);

      root.innerHTML = `
        <div class="flex flex-wrap items-center gap-3">
          <input id="p-search" value="${{playerSearch}}" placeholder="搜索球员姓名 (如 Doncic, Jokic)..." class="px-3 py-1.5 text-xs rounded-lg bg-[var(--card)] border border-[var(--border)] w-60" />
          <select id="p-team" class="px-3 py-1.5 text-xs rounded-lg bg-[var(--card)] border border-[var(--border)]">
            ${{teams.map(t => `<option value="${{t}}" ${{t === playerTeamFilter ? 'selected' : ''}}>${{t === "ALL" ? "全部球队" : t}}</option>`).join("")}}
          </select>
          <span class="text-xs text-[var(--muted-foreground)]">展示排名前 ${{filtered.length}} / 库内共 ${{DATA.counts.players}} 名 NBA 球员 (17 项细分能力值)</span>
        </div>
        <div class="rounded-xl bg-[var(--card)] border border-[var(--border)] p-4 overflow-x-auto">
          <table class="w-full text-xs font-mono">
            <thead>
              <tr class="text-[var(--muted-foreground)] border-b border-[var(--border)]">
                <th class="text-left py-1.5 font-sans">球员</th>
                <th class="text-center py-1.5">队/位</th>
                <th class="text-right py-1.5">OVR</th>
                <th class="text-right py-1.5">篮下</th>
                <th class="text-right py-1.5">中投</th>
                <th class="text-right py-1.5">三分</th>
                <th class="text-right py-1.5">持球</th>
                <th class="text-right py-1.5">组织</th>
                <th class="text-right py-1.5">造犯</th>
                <th class="text-right py-1.5">外防</th>
                <th class="text-right py-1.5">护筐</th>
                <th class="text-right py-1.5">篮板</th>
                <th class="text-right py-1.5">近期状态</th>
                <th class="text-left py-1.5 pl-2 font-sans">健康</th>
              </tr>
            </thead>
            <tbody>
              ${{filtered.map(p => `
                <tr class="border-b border-[var(--border)]/50">
                  <td class="py-1.5 font-sans font-semibold">${{p.name}}</td>
                  <td class="text-center py-1.5">${{p.team}} · ${{p.position}}</td>
                  <td class="text-right py-1.5 font-bold text-[var(--primary)]">${{p.ovr}}</td>
                  <td class="text-right py-1.5">${{p.rim_finishing}}</td>
                  <td class="text-right py-1.5">${{p.mid_range}}</td>
                  <td class="text-right py-1.5">${{p.three_point}}</td>
                  <td class="text-right py-1.5">${{p.shot_creation}}</td>
                  <td class="text-right py-1.5">${{p.playmaking}}</td>
                  <td class="text-right py-1.5">${{p.foul_drawing}}</td>
                  <td class="text-right py-1.5">${{p.perimeter_defense}}</td>
                  <td class="text-right py-1.5">${{p.rim_protection}}</td>
                  <td class="text-right py-1.5">${{p.def_rebound}}</td>
                  <td class="text-right py-1.5 ${{p.recent_form_off > 0.005 ? 'text-[var(--success)]' : (p.recent_form_off < -0.005 ? 'text-[var(--error)]' : '')}}">${{p.recent_form_off >= 0 ? '+' : ''}}${{(p.recent_form_off*100).toFixed(1)}}%</td>
                  <td class="py-1.5 pl-2 font-sans text-[var(--muted-foreground)]">${{p.injury_status}}</td>
                </tr>
              `).join("")}}
            </tbody>
          </table>
        </div>
      `;
      document.getElementById("p-search").oninput = (e) => {{ playerSearch = e.target.value; renderPlayers(); }};
      document.getElementById("p-team").onchange = (e) => {{ playerTeamFilter = e.target.value; renderPlayers(); }};
    }}

    function renderTactics() {{
      const root = document.getElementById("tab-tactics");
      root.innerHTML = `
        <div class="rounded-xl bg-[var(--card)] border border-[var(--border)] p-4 overflow-x-auto">
          <h3 class="text-sm font-bold mb-2">全联盟 30 支球队战术风格与主教练体系 (2026-27 实时数据)</h3>
          <table class="w-full text-xs">
            <thead>
              <tr class="text-[var(--muted-foreground)] border-b border-[var(--border)]">
                <th class="text-left py-1.5">球队 (战绩)</th>
                <th class="text-left py-1.5">主教练</th>
                <th class="text-left py-1.5">进攻体系</th>
                <th class="text-left py-1.5">防守策略</th>
                <th class="text-right py-1.5 font-mono">节奏</th>
                <th class="text-right py-1.5 font-mono">ORtg</th>
                <th class="text-right py-1.5 font-mono">DRtg</th>
                <th class="text-right py-1.5 font-mono">Net</th>
                <th class="text-right py-1.5 font-mono">3PAr</th>
                <th class="text-right py-1.5 font-mono">轮换</th>
              </tr>
            </thead>
            <tbody>
              ${{DATA.teams.map(t => `
                <tr class="border-b border-[var(--border)]/50">
                  <td class="py-1.5 font-semibold">${{t.team}} <span class="text-[var(--muted-foreground)] font-mono">(${{t.wins}}-${{t.losses}})</span></td>
                  <td class="py-1.5">${{t.coach.coach_name}}</td>
                  <td class="py-1.5">${{t.coach.off_style_label}}</td>
                  <td class="py-1.5 text-[var(--muted-foreground)]">${{t.coach.def_scheme}}</td>
                  <td class="text-right py-1.5 font-mono">${{fmtNum(t.pace)}}</td>
                  <td class="text-right py-1.5 font-mono">${{fmtNum(t.ortg)}}</td>
                  <td class="text-right py-1.5 font-mono">${{fmtNum(t.drtg)}}</td>
                  <td class="text-right py-1.5 font-mono font-bold ${{t.net_rtg >= 0 ? 'text-[var(--success)]' : 'text-[var(--error)]'}}">${{t.net_rtg >= 0 ? '+' : ''}}${{fmtNum(t.net_rtg)}}</td>
                  <td class="text-right py-1.5 font-mono">${{(t.three_par*100).toFixed(1)}}%</td>
                  <td class="text-right py-1.5 font-mono">${{t.coach.rotation_size}}人</td>
                </tr>
              `).join("")}}
            </tbody>
          </table>
        </div>
      `;
    }}

    function renderReferees() {{
      const root = document.getElementById("tab-referees");
      root.innerHTML = `
        <div class="rounded-xl bg-[var(--card)] border border-[var(--border)] p-4 overflow-x-auto">
          <h3 class="text-sm font-bold mb-2">NBA 裁判吹罚尺度与主场倾向实测库 (Empirical-Bayes 收缩估计)</h3>
          <table class="w-full text-xs font-mono">
            <thead>
              <tr class="text-[var(--muted-foreground)] border-b border-[var(--border)]">
                <th class="text-left py-1.5 font-sans">裁判姓名</th>
                <th class="text-right py-1.5">执裁场次</th>
                <th class="text-right py-1.5">场均犯规</th>
                <th class="text-right py-1.5">场均罚球</th>
                <th class="text-right py-1.5">犯规倍率</th>
                <th class="text-right py-1.5">罚球倍率</th>
                <th class="text-right py-1.5">节奏倍率</th>
                <th class="text-right py-1.5">主哨偏移</th>
                <th class="text-left py-1.5 pl-3 font-sans">吹罚风格标签</th>
              </tr>
            </thead>
            <tbody>
              ${{DATA.referees.map(r => `
                <tr class="border-b border-[var(--border)]/50">
                  <td class="py-1.5 font-sans font-semibold">${{r.name}}</td>
                  <td class="text-right py-1.5">${{r.games}}</td>
                  <td class="text-right py-1.5">${{fmtNum(r.pf_per_g)}}</td>
                  <td class="text-right py-1.5">${{fmtNum(r.fta_per_g)}}</td>
                  <td class="text-right py-1.5 ${{r.foul_rate_mult >= 1.03 ? 'text-[var(--warning)] font-bold' : ''}}">x${{r.foul_rate_mult.toFixed(3)}}</td>
                  <td class="text-right py-1.5">x${{r.fta_rate_mult.toFixed(3)}}</td>
                  <td class="text-right py-1.5">x${{r.pace_mult.toFixed(3)}}</td>
                  <td class="text-right py-1.5">${{r.home_whistle_bias >= 0 ? '+' : ''}}${{(r.home_whistle_bias*100).toFixed(2)}}%</td>
                  <td class="py-1.5 pl-3 font-sans">${{r.style_label}}</td>
                </tr>
              `).join("")}}
            </tbody>
          </table>
        </div>
      `;
    }}

    function switchTab(name) {{
      document.querySelectorAll(".tab-btn").forEach(b => {{
        const active = b.dataset.tab === name;
        b.className = `tab-btn px-3.5 py-2 text-xs font-medium rounded-t-md border-b-2 ${{active ? 'border-[var(--primary)] text-[var(--foreground)] font-semibold' : 'border-transparent text-[var(--muted-foreground)]'}}`;
      }});
      ["slate", "pbp", "calibration", "players", "tactics", "referees"].forEach(id => {{
        document.getElementById("tab-" + id).classList.toggle("hidden", id !== name);
      }});
    }}

    document.querySelectorAll(".tab-btn").forEach(b => {{
      b.onclick = () => switchTab(b.dataset.tab);
    }});

    initHeader();
    renderSlate();
    renderPbp();
    renderCalibration();
    renderPlayers();
    renderTactics();
    renderReferees();
  </script>
</body>
</html>
"""
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html, encoding="utf-8")
    return html
