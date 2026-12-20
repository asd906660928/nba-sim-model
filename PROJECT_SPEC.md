# 🏀 NBA 5v5 逐回合比赛模拟与自校准系统 — 独立项目工程规范文档

> **用途说明**：本文档完整沉淀了一套已上线运行的 NBA 比赛模拟、官方盘口（DraftKings）初盘先验融合与赛后自校准闭环系统的全部架构、公式、参数、数据结构、接口避坑点与自动化护栏。可将本文档直接交给 GPT / Codex 等 AI 编程助手，让其从零搭建一个功能等效、规则一致的独立项目。
>
> **基准版本**：`v1.0.15`（2026-27 赛季，`SEASON_END_YEAR = 2027`）

---

## 1. 项目定位与核心设计原则

构建一个**可解释、零未来数据泄漏、每天自动迭代**的 NBA 模拟预测系统：

1. **逐回合 5v5 物理模拟（非黑盒回归）**：模拟真实篮球过程（跳球、轮换换人、体力衰减、犯规麻烦、罚球红利 Bonus、战术克制、垃圾时间、关键时刻、战术犯规、加时赛），输出比分分布、首发五人与轮换预测、球员基础数据（PTS/REB/AST/STL/BLK/TOV/PF/命中率）、代表场次逐回合文字直播（PBP）与胜率曲线。
2. **全维度实时输入**：
   - 所有 NBA 球员的多维度 0–99 能力值、5 投篮热区分布与命中率、L5/L10 近期状态、实时伤病出战概率。
   - 30 队主帅战术簿（6 类进攻战术 × 5 类防守策略）与本赛季实证数据融合。
   - NBA 官方当日 3 人裁判组及其经验贝叶斯吹罚尺度、罚球倾向、节奏与主客偏哨。
   - 赛程疲劳上下文（背靠背 B2B、4 天 3 战、跨城飞行英里、高原主场如 DEN/UTA）。
   - NBA 官方合作博彩口（DraftKings）的让分初盘/即时盘、大小分初盘/即时盘与独赢赔率。
3. **两阶段贝叶斯初盘先验融合**：先跑纯篮球基准模拟（Pure Pilot），再按可校准权重将官方初盘分差与总分差额转化为物理量（比赛节奏 `pace_delta` 与对称/非对称命中率偏移 `home_fg_delta` / `away_fg_delta`）注入正式蒙特卡洛引擎，既保持球员技术统计自洽，又同时输出**纯篮球基准**、**融合预测**与 **ATS 让分 / O-U 大小分覆盖概率**。
4. **严格零泄漏回测（Zero Data Leakage）**：历史回测任何日期 `D` 时，球员能力值、球队攻防效率、裁判倾向与赛程状态**严格仅使用 `game_date < D` 的完赛数据**。
5. **工程防护与幂等性**：
   - **赛前锁定 `[Locked]`**：比赛状态不是 `STATUS_SCHEDULED` 且数据库已有赛前预测时，严禁覆盖（优先保留含初盘记录）。
   - **赛后幂等**：同一比赛日仅校准一次版本，重复运行自动跳过，防止重复 bump 版本号与过度拟合。
   - **完赛缓存隔离**：未完赛/进行中比赛禁止写入永久完赛磁盘缓存。

---

## 2. 推荐项目目录与依赖

```text
nba_sim_model/
├── .github/workflows/
│   └── daily_nba_sim.yml      # GitHub Actions 云端定时自动化
├── data/
│   ├── cache/                 # 短期 HTTP 缓存 & cache/games/{game_id}.json（完赛永久缓存，gitignored）
│   └── nba_sim.db             # SQLite 核心数据库（建议纳入 git 追踪）
├── nba_sim/
│   ├── __init__.py            # __version__ = "1.0.0"
│   ├── config.py              # 球队/球员标准化、球馆海拔/坐标、22 个可校准参数与边界
│   ├── models.py              # 核心 dataclass 数据结构
│   ├── fetcher.py             # ESPN JSON APIs + official.nba.com 并发抓取与磁盘缓存
│   ├── ratings.py             # 经验贝叶斯球员能力值、5 热区、BPM、L5/L10 状态引擎
│   ├── tactics.py             # 30 队主帅蓝图、战术克制矩阵、裁判吹罚建模
│   ├── lineups.py             # 首发五人、常规轮换、位置兼容与伤病抽样
│   ├── simulator.py           # 单场 5v5 逐回合引擎 & 两阶段蒙特卡洛/盘口融合
│   ├── db.py                  # SQLite 持久化层、迁移与锁/幂等查询
│   ├── calibrator.py          # 赛后评估、正则化参数更新、球队残差、滚动回测
│   ├── report.py              # 中文 Markdown 战报 & 单文件交互式 HTML 仪表盘
│   └── cli.py                 # 命令行入口（sync/pregame/postgame/backtest/simulate/status）
├── reports/                   # 每日 pregame_*.{md,json}、postgame_calibration_*.json、dashboard.html
├── tests/
│   └── test_simulator.py      # 7 项核心单元测试
├── requirements.txt
├── .gitignore
└── README.md
```

**`requirements.txt`**（Python 3.12+）：
```text
numpy>=1.26
scipy>=1.11
requests>=2.31
beautifulsoup4>=4.12
lxml>=5.0
```
> 其余仅使用 Python 标准库（`sqlite3`, `urllib.request`, `concurrent.futures`, `dataclasses`, `json`, `argparse`, `math`, `random`, `unicodedata`）。

---

## 3. 实时数据源规范与已验证避坑清单

### 3.1 推荐可用免费数据源（无需 API Key）

| 数据类型 | URL / 端点 | 缓存 TTL | 关键解析要点 |
| :--- | :--- | :---: | :--- |
| 30 队列表与 ID | `https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams?limit=40` | 24h | 获取 ESPN team `id`、简称与全名 |
| 战绩排名 | `https://site.api.espn.com/apis/v2/sports/basketball/nba/standings?season={SEASON_END_YEAR}` | 1h | 读取各队 `wins` / `losses` |
| 球队名单与主教练 | `.../teams/{espn_id}/roster` | 1h | `coach[0]` 获取现任主帅姓名；`athletes` 获取名单 |
| 官方深度图 | `.../teams/{espn_id}/depthcharts` | 1h | 获取位置顺位 `depth_rank`，**用于将粗粒度 `G/F/C` 细化为 `PG/SG/SF/PF/C`** |
| 球队赛季赛程 | `.../teams/{espn_id}/schedule?season={SEASON_END_YEAR}&seasontype=2` | 30m | 遍历 30 队并按 `game_id` 去重，汇总全部已完赛常规赛 |
| 实时伤病报告 | `https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries` | 10m | 用 `play_prob` + `health_factor` 映射出战概率（详见 §3.2） |
| 全联盟球员赛季统计 | `https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/statistics/byathlete?region=us&lang=en&contentorigin=espn&isqualified=false&page={p}&limit=100&season={SEASON_END_YEAR}&seasontype=2` | 1h | 最多翻 12 页，作为无比赛日志球员的兜底 |
| 每日赛程与赔率 | `.../scoreboard?dates={YYYYMMDD}` | 当天5m / 历史24h | 获取当日比赛状态与 `competitions[0].odds[0]` 初盘/即时盘 |
| 单场详细摘要（Box/PBP/裁判/盘口） | `.../summary?event={game_id}` | 完赛永久缓存 | 精简保留 `header`, `boxscore`, `gameInfo`, `pickcenter`, `plays` 落盘 |
| 官方裁判指派 | `https://official.nba.com/referee-assignments/` | 30m | 用 BeautifulSoup 解析含 `crew chief` 表头的表格，提取 `(away, home) -> [ref1, ref2, ref3]` |

### 3.2 关键踩坑与必须实现的规避规则

1. **不可用站点**：`stats.nba.com`（超时）、`cdn.nba.com`（403）、Basketball-Reference（403），**不要依赖它们作为主数据源**。
2. **禁止使用 ESPN 日期区间查询**：`scoreboard?dates=YYYYMMDD-YYYYMMDD` 会返回 HTTP 400。正确做法是**并发拉取 30 队各自 `/schedule` 并按 `game_id` 去重**。
3. **伤病接口缺少 `athlete.id`**：ESPN `/injuries` 的条目经常不含 `athlete.id`，必须从 `athlete.links[].href` 中用正则 `r"/id/(\d+)"` 提取 ID，同时保留 `normalize_player_name(name)` 作为回退键。
4. **伤病状态 → `(play_prob, health_factor)` 映射**：
   - `out` / `suspended` / `ir` → `(0.0, 0.0)`
   - `doubtful` → `(0.12, 0.91)`
   - `probable` → `(0.88, 0.985)`
   - `questionable` / `day-to-day` / `gtd`：根据 `shortComment + longComment` 关键词细分：
     - 含 `will not play` / `ruled out` / `is out` / `sidelined` / `expected to miss` / `weeks away` / `surgery` / `fracture` / `re-evaluated` → `(0.05, 0.90)`
     - 含 `doubtful` / `unlikely to play` / `not expected to play` → `(0.18, 0.92)`
     - 含 `probable` / `expected to play` / `will play` / `available` / `cleared to play` / `active` → `(0.85, 0.98)`
     - 其他默认 → `(0.50, 0.95)`
   - 健康 → `(1.0, 1.0)`
5. **盘口提取兜底（关键！）**：比赛开始或结束后，`/scoreboard` 往往不再返回 `odds`。此时必须回退拉取 `/summary?event={game_id}` 并从 `pickcenter[0]` 提取 DraftKings 开盘与即时/终盘：
   - 盘口解析器须支持 `"+3.5"`, `"-13.5"`, `"PK"`, `"EVEN"`, `"o213.5"`, `"u224.5"`。
   - **让分符号约定**：`open_spread_home` / `vegas_spread_home` 均为主队让分（**负数表示主队受让方/热门方**，例如 `DEN -2.5` 表示掘金让 2.5 分，隐含主队净胜分 `= -spread = +2.5`）。
   - `open_*` 缺失时回退用对应 `close/current` 值填充。
6. **完赛缓存保护**：`fetch_game_summary_cached(game_id, expected_completed)` 仅在 `is_completed or expected_completed` 时写入 `data/cache/games/{game_id}.json`，防止未完赛数据被永久冻结。缓存 JSON 时剥离冗余视频/新闻字段，仅保留 `game_id/header/boxscore/gameInfo/pickcenter/plays`。
7. **比赛日期统一采用美东时间 (US/ET)**：冬令时 `UTC - 5h`（`datetime - timedelta(hours=5)`），确保晚场 UTC 跨日比赛（如 `02:00Z`）仍归入正确比赛日。
8. **PBP 坐标异常值过滤**：ESPN 对缺失坐标使用 `-214748340` 等哨兵值，须校验 `-5 <= cx <= 55 and -5 <= cy <= 50` 才作为有效球场坐标（篮筐位于 `(25, 0)`）。

---

## 4. 全局配置与标准化 (`config.py`)

### 4.1 球队代码与别名归一化
- 统一使用 30 个标准 3 字母代码：`ATL, BOS, BKN, CHA, CHI, CLE, DAL, DEN, DET, GSW, HOU, IND, LAC, LAL, MEM, MIA, MIL, MIN, NOP, NYK, OKC, ORL, PHI, PHX, POR, SAC, SAS, TOR, UTA, WAS`。
- 必须映射常见跨源差异：
  - ESPN：`GS→GSW`, `NO→NOP`, `NY→NYK`, `SA→SAS`, `UTAH→UTA`, `WSH→WAS`
  - BBRef：`BRK→BKN`, `CHO→CHA`, `PHO→PHX`
  - `official.nba.com` 城市名/全名（如 `L.A. CLIPPERS→LAC`, `LA LAKERS→LAL`, `NEW YORK KNICKS→NYK` 等）。
- **球馆海拔（英尺）**（高海拔对客队生效）：`DEN=5280`, `UTA=4226`（其余 ≤1201ft）。
- **球馆经纬度**：30 队球馆 `(lat, lon)`，用于 Haversine 公式计算客队上一场球馆到本场球馆的飞行英里数。

### 4.2 球员与裁判姓名归一化 (`normalize_player_name`)
1. `unicodedata.normalize("NFKD")` 去除重音符号（`Jokić→jokic`, `Dončić→doncic`, `Şengün→sengun`）。
2. 转小写，移除裁判编号 `(#45)`。
3. 将 `'`/`’`/`` ` ``/`.`/`,`/`-` 替换为空格并压缩空白。
4. 去除结尾代际后缀 `\b(jr|sr|ii|iii|iv|v)\b$`。
5. **合并连续单字母首字母**：如 `p j washington → pj washington`、`j b bickerstaff → jb bickerstaff`（注意：别名表不要写反向覆盖条目）。
6. 查询已知别名表（如 `nic claxton→nicolas claxton`, `alex sarr→alexandre sarr`, `sga→shai gilgeous alexander`, `bub carrington→carlton carrington` 等）。

### 4.3 22 个可校准物理参数与安全边界

| 参数名 | 默认初始值 (`v1.0.0`) | 安全边界 `(lo, hi)` | 当前实证参考 (`v1.0.15`) | 物理含义 |
| :--- | :---: | :---: | :---: | :--- |
| `pace_cal_mult` | `1.000` | `(0.86, 1.16)` | `0.99659` | 全局节奏乘子（缩放单回合时长） |
| `fg2_cal_offset` | `0.000` | `(-0.06, 0.06)` | `0.03072` | 两分命中率加性校准偏移 |
| `fg3_cal_offset` | `0.000` | `(-0.05, 0.05)` | `0.02262` | 三分命中率加性校准偏移 |
| `three_rate_mult` | `1.000` | `(0.85, 1.18)` | `1.14772` | 全局三分出手倾向乘子 |
| `foul_cal_mult` | `1.000` | `(0.75, 1.30)` | `0.98858` | 投篮与非投篮犯规概率乘子 |
| `tov_cal_mult` | `1.000` | `(0.78, 1.25)` | `0.93295` | 失误概率乘子 |
| `orb_cal_mult` | `1.000` | `(0.75, 1.30)` | `0.90314` | 前场篮板争抢权重乘子 |
| `home_court_fg_boost` | `0.011` | `(-0.005, 0.030)` | `0.00703` | 主场进攻命中率加成 |
| `home_court_def_boost` | `0.008` | `(-0.005, 0.025)` | `0.00533` | 客场进攻受主场防守压制扣减 |
| `referee_effect_weight` | `0.850` | `(0.20, 1.50)` | `0.85000` | 裁判组犯规/罚球/节奏/偏哨影响强度 |
| `tactical_matchup_weight` | `0.800` | `(0.25, 1.40)` | `0.80000` | 教练攻防战术克制矩阵权重 |
| `defense_impact_weight` | `0.850` | `(0.30, 1.50)` | `0.42774` | 场上五人防守对投篮/失误影响权重 |
| `playmaking_boost_weight` | `0.700` | `(0.25, 1.30)` | `0.70000` | 队友组织能力对受助攻出手增益 |
| `recent_form_weight` | `0.550` | `(0.10, 1.20)` | `0.55000` | 球员 L5/L10 近期状态偏移权重 |
| `fatigue_penalty_scale` | `1.000` | `(0.40, 1.60)` | `1.00000` | 局内体力衰减惩罚缩放 |
| `b2b_penalty` | `0.014` | `(0.000, 0.035)` | `0.01400` | 背靠背（休息0天）投篮扣减 |
| `altitude_penalty` | `0.008` | `(0.000, 0.025)` | `0.00800` | 高原客场惩罚基数（DEN×1.2, UTA×0.9） |
| `team_residual_weight` | `0.650` | `(0.00, 1.20)` | `0.27840` | 球队化学反应残差修正权重 |
| `team_system_weight` | `0.450` | `(0.00, 0.90)` | `0.45000` | 球队实证攻防体系效率权重 |
| `market_spread_prior_weight` | `0.450` | `(0.00, 0.85)` | `0.76743` | 官方初盘让分贝叶斯先验权重 |
| `market_total_prior_weight` | `0.450` | `(0.00, 0.85)` | `0.77447` | 官方初盘大小分贝叶斯先验权重 |
| `star_usage_concentration` | `1.050` | `(0.90, 1.25)` | `1.05000` | 球权指数 `usg_rate ** usg_exp` |

---

## 5. 核心数据结构 (`models.py`)

全部使用 Python `@dataclass`（带 `to_dict` / `from_dict` 序列化）：

1. **`PlayerProfile`**：
   - 标识与基础：`player_id`, `espn_id`, `name`, `team`, `position` (`PG/SG/SF/PF/C`), `pos_weights`, `age`, `games_played`, `games_started`, `mpg`, `depth_rank`。
   - **17 项 0–99 能力值**：`ovr`, `rim_finishing`, `paint_floater`, `mid_range`, `three_point`, `free_throw`, `shot_creation`, `playmaking`, `ball_security`, `foul_drawing`, `perimeter_defense`, `rim_protection`, `def_impact`, `foul_discipline`, `off_rebound`, `def_rebound`, `stamina`。
   - **物理概率参数**：`usg_rate`, `tov_prob`, `ast_rate`, `stl_rate`, `blk_rate`, `pf_rate`, `orb_rate`, `drb_rate`, 5 热区频率（`freq_rim/paint/mid/c3/ab3`，和为 1）, 5 热区命中率（`fg_rim/paint/mid/c3/ab3`）, `ft_pct`, `ftr`, `pct_unassisted_2p`, `pct_unassisted_3p`。
   - **高阶与动态状态**：`obpm`, `dbpm`, `bpm`, `ts_pct`, `ppg`, `rpg`, `apg`, `recent_games_n`, `recent_mpg`, `recent_ppg`, `recent_ts_pct`, `recent_3p_pct`, `recent_starts_l5`, `recent_form_off`, `recent_form_usg`, `injury_status`, `injury_detail`, `play_prob`, `health_factor`。
2. **`CoachTactics`**：6 类进攻战术分布（`play_pnr/motion/drive_kick/transition/iso/post_hub`，和为 1）、主/备防守策略（`def_scheme`, `def_scheme_alt`）、`pace_pref`, `three_point_emphasis`, `orb_crash_rate`, `transition_push`, `rotation_size` (8–11), `starter_min_load`, `stagger_stars`, `clutch_iso_boost`, `coach_iq_rating` (60–95)。
3. **`TeamProfile`**：基础战绩与四要素（`pace`, `ortg`, `drtg`, `net_rtg`, `efg_pct`, `tov_pct`, `orb_pct`, `ftr`, `three_par`, `opp_efg_pct`, `opp_tov_pct`, `drb_pct`, `opp_ftr`, `ast_pct`）、`altitude_ft`, `coach`, 赛程上下文（`recent_net_rtg_l10`, `rest_days`, `games_in_last_4`, `travel_miles`, `is_home`）、学到的球队残差（`off_residual`, `def_residual`, `pace_residual`）。
4. **`RefereeProfile` & `RefereeCrew`**：样本场次、48 分钟归一化犯规/罚球/节奏/得分相对差、主客犯规/罚球差、`foul_rate_mult`, `fta_rate_mult`, `pace_mult`, `home_whistle_bias`, `style_label`；`RefereeCrew` 含主裁/副裁/边裁及 `is_official`。
5. **`ScheduledGame`**：比赛元数据 + 开盘与即时/终盘让分、大小分、独赢赔率（`sportsbook_provider`, `open_spread_home`, `open_over_under`, `open_moneyline_*`, `vegas_spread_home`, `vegas_over_under`, `moneyline_*`）。
6. **`PlayerBoxLine` & `SingleGameSimResult`**：单场逐人技术统计（秒数、PTS/FGM/FGA/3PM/3PA/FTM/FTA/ORB/DRB/AST/STL/BLK/TOV/PF/+/-）、各节比分、加时数、双方回合数、战术总结、PBP 列表与胜率时间线。
7. **`MonteCarloResult`**：集成预期比分/分差/总分/标准差/P10/P90/OT 概率、纯篮球基准（`pure_exp_*`, `pure_home_win_prob`）、开盘/即时盘与覆盖率（`home_cover_open_prob`, `over_open_prob`, `home_cover_cur_prob`, `over_cur_prob`）、`market_prior_applied`、首发与轮换表、伤病表、裁判组、战术对位、球员场均预测及代表场次 PBP。

---

## 6. 经验贝叶斯球员能力值与 5 热区引擎 (`ratings.py`)

### 6.1 回合估算与位置先验
- Dean Oliver 比赛回合数：`poss = max(1.0, FGA - ORB + TOV + 0.44 * FTA)`，48 分钟节奏 `pace_48 = avg_poss * (48 / (48 + 5 * OT))`。
- 球员在场回合估算：`poss_played = max(1.0, tot_min * 2.08)`。
- 位置先验均值（`POS_PRIORS`）：

| 位置 | `freq_rim/paint/mid/c3/ab3` | `fg_rim/paint/mid/c3/ab3` | `ft_pct` | `ftr` | `usg` | `tov` | `ast` | `stl` | `blk` | `pf` | `orb` | `drb` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PG | `.25/.17/.15/.07/.36` | `.605/.425/.425/.390/.358` | `.835` | `.240` | `.215` | `.135` | `.250` | `.017` | `.006` | `.032` | `.022` | `.105` |
| SG | `.24/.14/.14/.12/.36` | `.625/.425/.420/.392/.360` | `.815` | `.225` | `.195` | `.115` | `.150` | `.016` | `.008` | `.033` | `.028` | `.115` |
| SF | `.28/.14/.13/.14/.31` | `.645/.430/.415/.390/.352` | `.785` | `.235` | `.180` | `.112` | `.120` | `.015` | `.012` | `.035` | `.042` | `.140` |
| PF | `.33/.16/.12/.13/.26` | `.665/.435/.415/.382/.342` | `.760` | `.260` | `.180` | `.115` | `.110` | `.013` | `.019` | `.039` | `.065` | `.180` |
| C  | `.50/.22/.09/.05/.14` | `.690/.455/.410/.360/.330` | `.720` | `.310` | `.180` | `.125` | `.105` | `.011` | `.036` | `.046` | `.105` | `.230` |

### 6.2 5 投篮热区分类（PBP 坐标）
以篮筐 `(25, 0)` 计算欧氏距离 `dist = hypot(cx - 25, max(0, cy))`（无有效坐标时正则提取 `(\d+)-foot`）：
- 三分球：若有效坐标满足 `cy <= 8.5` 且 `|cx - 25| >= 18.5` → **`c3`（底角三分）**，否则 **`ab3`（弧顶/侧翼三分）**。
- 两分球：文本含 `dunk/layup/tip` 或 `dist <= 4.0` → **`rim`（篮下）**；含 `hook/floating` 或 `dist <= 10.5` → **`paint`（油漆区抛投）**；其余 → **`mid`（中距离）**。

### 6.3 经验贝叶斯收缩公式
统一使用 $\text{shrink}(m, a, \text{prior}, k) = \frac{m + k \cdot \text{prior}}{a + k}$ 与分钟权重 $w_{\min} = \frac{\text{min}}{\text{min} + 180}$：
- 热区频率 `k=35`（缺 PBP 时用 Box `3PAr` 按位置比例拆解）；
- `fg_rim k=35`, `fg_paint k=32`, `fg_mid k=35`, `ft_pct k=32`, `ftr k=50`, `tov_prob k=45`；
- 三分命中率方差较大，先收缩总体三分 `overall_3p`（先验 `0.358`, `k=70`），再分别收缩 `c3`（先验 `overall_3p + 0.032`, `k=45`）和 `ab3`（先验 `overall_3p - 0.008`, `k=65`）；
- 非受助攻率：`unast_2p k=22`, `unast_3p k=18`。

### 6.4 BPM 近似、近期状态与 OVR
- **Box-score OBPM / DBPM**（按分钟数 `w_bpm = min / (min + 220)` 向替补先验 `-1.0 / -0.5` 收缩）：
  - `raw_obpm = 0.22*(pts36-15) + 26*(ts-0.568)*(usg/0.20) + 0.48*(ast36-3.6) - 0.65*(tov36-2.0) + 0.28*(orb_pct-4.5) + 0.10*clip(pm36, -12, 12)`
  - `raw_dbpm = 1.15*(stl36-1.05) + 0.85*(blk36-0.65) + 0.16*(drb_pct-14.5) - 0.22*(pf_pct-3.6) + 0.12*clip(pm36, -12, 12)`
- **近期状态（L5 / L10）**：
  - `form_w = rec_tsa / (rec_tsa + 85)`，`recent_form_off = clip(form_w * (recent_ts - ts_pct) * 0.52, -0.042, +0.042)`
  - `usg_w = rec_min / (rec_min + 120)`，`recent_form_usg = clip(1 + usg_w * (rec_usg / usg_rate - 1) * 0.65, 0.88, 1.12)`
- **综合评分 OVR**（限幅 `[60, 98]`）：
  - `ovr_signal = 1.45*bpm + 0.28*(mpg-22) + 18*(ts_pct-0.568) + 14*(usg_rate-0.185)`
  - `ovr = round(clip(76 + ovr_signal * 1.65, 60, 98))`
- 其余 16 项能力值通过 z-score 映射 `_to_rating(val, mean, std, base, scale)` 到 `[45, 99]`（体力考虑年龄衰减 `1 - max(0, age - 31) * 0.025`）。

---

## 7. 球队战术风格、主帅战术簿与裁判建模 (`tactics.py`)

### 7.1 6 类进攻战术 × 5 类防守策略交互矩阵 (`TACTICAL_MATRIX`)
每次进攻先按教练概率抽取 `play_type`，对照防守方策略（常规时间 `def_scheme`，关键时刻 `def_scheme_alt`）查表获取增量：

| 进攻 \ 防守 | `drop` (沉退护筐) | `switch` (无限换防) | `blitz` (延误夹击) | `zone_pack` (联防收缩) | `aggressive_deny` (压迫绕前) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`pnr`** | rim `-2.2%`, mid `+2.0%`, 3pt `+1.2%`, tov `×0.95`, foul `×0.96`, 3freq `×1.06`, rfreq `×0.90` | rim `-1.0%`, mid `-1.0%`, 3pt `-0.8%`, tov `×1.02`, foul `×1.02`, 3freq `×0.96`, rfreq `×0.98` | rim `+1.5%`, mid `-1.2%`, 3pt `+1.8%`, tov `×1.18`, foul `×1.08`, 3freq `×1.10`, rfreq `×0.96` | rim `-2.5%`, mid `+0.5%`, 3pt `+1.6%`, tov `×1.04`, foul `×0.92`, 3freq `×1.15`, rfreq `×0.85` | rim `+1.2%`, mid `-0.8%`, 3pt `-1.2%`, tov `×1.14`, foul `×1.10`, 3freq `×0.94`, rfreq `×1.06` |
| **`motion`** | rim `-0.8%`, mid `+0.8%`, 3pt `+1.5%`, tov `×0.98`, foul `×0.97`, 3freq `×1.08`, rfreq `×0.96` | rim `-0.6%`, mid `-0.8%`, 3pt `-1.4%`, tov `×1.06`, foul `×1.00`, 3freq `×0.92`, rfreq `×0.96` | rim `+1.8%`, mid `+0.4%`, 3pt `+1.4%`, tov `×1.10`, foul `×1.05`, 3freq `×1.06`, rfreq `×1.04` | rim `-1.6%`, mid `+1.0%`, 3pt `+2.0%`, tov `×1.00`, foul `×0.93`, 3freq `×1.14`, rfreq `×0.88` | rim `+2.2%`, mid `-0.5%`, 3pt `-1.5%`, tov `×1.12`, foul `×1.09`, 3freq `×0.92`, rfreq `×1.08` |
| **`drive_kick`** | rim `-1.5%`, mid `+0.6%`, 3pt `+1.6%`, tov `×0.96`, foul `×1.02`, 3freq `×1.10`, rfreq `×0.95` | rim `+0.4%`, mid `-0.6%`, 3pt `-1.0%`, tov `×1.01`, foul `×1.05`, 3freq `×0.96`, rfreq `×1.04` | rim `+1.2%`, mid `-0.8%`, 3pt `+1.6%`, tov `×1.14`, foul `×1.08`, 3freq `×1.10`, rfreq `×0.98` | rim `-2.2%`, mid `+0.2%`, 3pt `+2.2%`, tov `×0.98`, foul `×0.94`, 3freq `×1.18`, rfreq `×0.84` | rim `+1.6%`, mid `-0.6%`, 3pt `-1.0%`, tov `×1.12`, foul `×1.12`, 3freq `×0.95`, rfreq `×1.08` |
| **`transition`** | rim `+1.8%`, mid `+0.4%`, 3pt `+1.0%`, tov `×1.06`, foul `×1.08`, 3freq `×1.02`, rfreq `×1.14` | rim `+1.5%`, mid `+0.2%`, 3pt `+0.6%`, tov `×1.08`, foul `×1.06`, 3freq `×1.00`, rfreq `×1.12` | rim `+2.4%`, mid `+0.4%`, 3pt `+1.2%`, tov `×1.12`, foul `×1.10`, 3freq `×1.04`, rfreq `×1.16` | rim `+1.0%`, mid `+0.5%`, 3pt `+1.4%`, tov `×1.04`, foul `×1.02`, 3freq `×1.08`, rfreq `×1.08` | rim `+2.6%`, mid `+0.2%`, 3pt `+0.4%`, tov `×1.16`, foul `×1.12`, 3freq `×0.98`, rfreq `×1.16` |
| **`iso`** | rim `-1.4%`, mid `+1.2%`, 3pt `+0.6%`, tov `×0.92`, foul `×1.04`, 3freq `×1.02`, rfreq `×0.95` | rim `+1.0%`, mid `+0.8%`, 3pt `+0.4%`, tov `×0.94`, foul `×1.08`, 3freq `×0.98`, rfreq `×1.04` | rim `-1.0%`, mid `-1.4%`, 3pt `+1.2%`, tov `×1.16`, foul `×1.04`, 3freq `×1.08`, rfreq `×0.90` | rim `-2.4%`, mid `+0.4%`, 3pt `+1.0%`, tov `×1.00`, foul `×0.94`, 3freq `×1.10`, rfreq `×0.84` | rim `+1.4%`, mid `-0.4%`, 3pt `-0.8%`, tov `×1.08`, foul `×1.12`, 3freq `×0.94`, rfreq `×1.06` |
| **`post_hub`** | rim `+0.4%`, mid `+1.0%`, 3pt `+0.8%`, tov `×0.98`, foul `×1.06`, 3freq `×0.94`, rfreq `×1.08` | rim `+2.6%`, mid `+1.4%`, 3pt `+0.8%`, tov `×0.95`, foul `×1.14`, 3freq `×0.92`, rfreq `×1.14` | rim `-0.6%`, mid `-0.6%`, 3pt `+2.0%`, tov `×1.14`, foul `×1.04`, 3freq `×1.12`, rfreq `×0.92` | rim `-1.8%`, mid `+1.4%`, 3pt `+1.6%`, tov `×1.02`, foul `×0.96`, 3freq `×1.06`, rfreq `×0.92` | rim `+1.2%`, mid `+0.6%`, 3pt `-0.6%`, tov `×1.10`, foul `×1.12`, 3freq `×0.94`, rfreq `×1.06` |

### 7.2 教练蓝图与实证融合
- 维护 30 位现役主帅蓝图字典 `COACH_BLUEPRINTS`（如 Joe Mazzulla 5-Out High-3PA、Steve Kerr Motion Split-Action、Erik Spoelstra Heat Zone、Mark Daigneault Aggressive Deny、David Adelman High-Post Hub & DHO 等）。
- **融合比例**：命中蓝图时 **55% 教练先验 + 45% 当季实证战术倾向**；新帅/未收录教练则 100% 从实证指标（`fast_break_points`, `points_in_paint`, `three_par`, `ast_pct`, `opp_tov_pct`, `opp_ftr`, `opp_3par`）自动推断。

### 7.3 裁判吹罚建模（经验贝叶斯）
- 从所有已完赛比赛提取双方犯规/罚球/得分，**乘以 `scale_48 = 48 / (48 + 5 * OT)` 归一化到 48 分钟常规时间**，消除加时赛偏差。
- 收缩先验 `k_shrink = 14` 场，权重 $w = \frac{g}{g + 14}$：
  - `foul_rate_mult = clip(1 + w * (pf_rel / max(25, mean_pf)), 0.86, 1.16)`
  - `fta_rate_mult = clip(1 + w * (fta_rel / max(25, mean_fta)), 0.85, 1.18)`
  - `pace_mult = clip(1 + w * (pace_rel / max(80, mean_pace)) * 0.70, 0.965, 1.035)`
  - `home_whistle_bias = clip(w * 0.5 * (-h_pf_diff_rel / 18 + h_fta_diff_rel / 26), -0.075, +0.075)`（正值偏向主队）
- **3 人裁判组加权合成**：主裁（Crew Chief）**40%**、副裁（Referee）**30%**、边裁（Umpire）**30%**（缺失样本裁判默认均衡 1.0 / 0.0）。

---

## 8. 首发五人与常规轮换构建 (`lineups.py`)

- **位置兼容矩阵 `POS_COMPAT`**：
  - `PG`: `{PG:1.00, SG:0.65, SF:0.25, PF:0.05, C:0.00}`
  - `SG`: `{PG:0.68, SG:1.00, SF:0.70, PF:0.15, C:0.00}`
  - `SF`: `{PG:0.20, SG:0.72, SF:1.00, PF:0.72, C:0.12}`
  - `PF`: `{PG:0.05, SG:0.18, SF:0.70, PF:1.00, C:0.72}`
  - `C` : `{PG:0.00, SG:0.02, SF:0.12, PF:0.68, C:1.00}`
- **出战判定**：
  - 确定性模式（用于报告展示与代表场次）：`play_prob >= 0.45` 出战。
  - 随机蒙特卡洛模式：每个球员按 `play_prob` 伯努利抽样出战（伤病波动真实反映在方差和胜率里）。
  - 兜底保证至少 **8** 人穿球衣登场。
- **首发五人选取**：
  - 首发评分 = `recent_starts_l5*7.5 + depth_bonus(24/8/0) + start_ratio*22 + mpg*0.95 + (ovr-70)*1.15 + (recent_mpg-mpg)*0.35`
  - 按最稀缺位置顺序 **`C → PG → PF → SG → SF`** 挑选，兼容加权 `_starter_score * (0.45 + 0.55*compat) + 18*compat`。
- **目标分钟数分配**：
  - 常规轮换规模 `clip(coach.rotation_size - 5, 3, 6)` 名替补（总共 8–11 人），其余进 `deep_bench`（垃圾时间登场）。
  - 首发限制在 `[23.0, 39.0]`，替补 `[6.0, 28.0]`，受 `starter_min_load` 与 `health_factor` 缩放，最终**严格重归一化至总和 `240.0` 分钟**。

---

## 9. 5v5 逐回合物理模拟引擎与初盘融合 (`simulator.py`)

### 9.1 单场模拟核心流程 (`simulate_single_game`)
1. **赛前修正准备**：
   - 裁判系数经 `ref_w` 缩放；`bias_mult = (1 + crew_home_bias)` 当主队进攻，`(1 - crew_home_bias)` 当客队进攻。
   - 疲劳/环境：背靠背 `rest_days == 0` 惩罚 `b2b_penalty`（若客队飞行 `≥1800mi` 再加 `0.005`）；4 天 3 战加 `0.004`；高原客场 `DEN(≥5000ft) → 1.2*alt_pen`，`UTA(≥4000ft) → 0.9*alt_pen`。
   - **基础单回合秒数**：`raw_pace = clip((0.5*(h.pace+a.pace) + 0.5*(h.pace_res+a.pace_res) + mp_pace_delta) * crew_pace_m * pace_cal, 88, 113)`；考虑前场板二次进攻周期，`base_poss_sec = (2880 / (2 * raw_pace)) / 1.115`。
2. **动态换人与比赛阶段**：
   - 每 **36 秒**（或有人 6 犯离场）执行一次 `_select_lineup`。
   - **犯规麻烦保护**：Q1≥2 犯 / Q2≥3 犯 / Q3≥4 犯 / Q4(>4:30)≥5 犯 / 6 犯罚下。
   - **垃圾时间**：`Q4 且 clock <= 300s 且 |分差| >= 22` → 换下首发上替补与边缘球员。
   - **关键时刻 (Clutch)**：`Q4 且 clock <= 330s 且 |分差| <= 13` 或加时 → 派最优五人终结阵容；且 `<=180s & |分差|<=8` 时切换备选防守策略 `def_scheme_alt`，提高 `iso/pnr` 比重。
   - **球星错峰 (Stagger Stars)**：常规时间若 `stagger_stars=True`，保证队内前 2 持球核心至少 1 人在场。
   - **体力消耗/恢复**：在场消耗 `(0.048 - 0.00028 * stamina) * (dur/60) * alt_mult * b2b_mult`（高原客队 `×1.18`，B2B `×1.15`）；板凳每秒按 `0.068/min` 恢复。
3. **末段战术犯规**：`Q4/OT 且 clock <= 42s 且 落后 2–7 分` 时触发故意犯规送 2 罚，投丢第 2 罚进入活球争抢篮板。
4. **单回合结算序列**（遇前场板或未进 Bonus 犯规可循环最多 5 次）：
   1. **失误/抢断**：受进攻方加权 `tov_prob`、防守五人 `stl_rate` 总和、球队强迫失误率、战术 `tov_mult`、`tov_cal_mult`、疲劳影响；58% 失误记为防守抢断并提高下回合转换快攻权重（`×2.6`）。
   2. **非投篮犯规 & Bonus 罚球**：基数 `0.070`，单节犯规 `≥5`（或最后 2 分钟 `≥2`）进入 2 罚红利。
   3. **选择出手人与匹配防守人**：出手权重按 `(usg_rate ** usg_exp) * form_usg * fatigue * play_type_affinity` 加权；防守人**必须用 `POS_COMPAT**2 + 0.10` 概率加权抽样**（切忌用确定性 `max()`，否则会导致单名防守球员犯规异常集中）。
   4. **选择 5 区域**：根据射手频率 × 教练三分强调 × `three_rate_mult` × 战术频率乘子抽样（前场板二次进攻 `rim` 权重 `×1.95`）。
   5. **完整命中率叠加公式**（限幅 `[0.12, 0.85]`）：
      ```text
      make_prob = base_zone_fg
                + tac_w * tac_fg_delta
                + playm_w * (tm_ast_avg - 0.145) * 0.24 * assist_share
                + def_delta              # 禁区看护筐TOP2+均值&DBPM；外线看对位+外线均值&DBPM
                + sys_w * (((off.ortg-114.5)+(def.drtg-114.5))*0.0018 + (def.opp_efg-0.545)*0.35 + (off.ciq-def.ciq)*0.00035)
                + res_w * (off.off_residual + def.def_residual)
                + score_effect_delta     # |分差|>=10 时温和回归，避免极端夸张分差
                + form_w * shooter.recent_form_off
                - 0.055 * max(0, fatigue - 0.22) * fat_scale - (1 - health_factor) * 0.35
                - rest_delta - alt_delta + hca_delta + cal_delta + market_fg_delta
      ```
   6. **投篮犯规与 And-1**：基础概率 `{rim:0.178, paint:0.125, mid:0.068, c3:0.016, ab3:0.022}` × 造犯规率 × 防守犯规率 × 裁判尺度 × `bias_mult` × `tac_foul` × `foul_cal`；And-1 概率为 `make_prob * {rim:0.42, 2pt:0.30, 3pt:0.24}`。
   7. **正常投篮、盖帽、助攻与篮板**：盖帽基础权重 `{rim:1.35, paint:0.90, mid:0.30, c3:0.12, ab3:0.10}`；命中后按 `assist_share * (0.85 + 1.15 * tm_ast_avg)` 分配助攻；打铁后按 `sum(orb_rate) * orb_crash_rate * orb_cal` vs `sum(drb_rate)` 争抢（三分长篮板攻方权重 `×1.06`）。
5. **加时赛**：四节打平进 5 分钟加时，安全上限 4OT。

### 9.2 两阶段蒙特卡洛与官方初盘贝叶斯先验 (`run_monte_carlo_game`)
- **Stage 1（纯篮球基准试跑）**：无市场先验下运行 `pilot_n = min(40, max(25, n_sims // 2))` 次，得 `pure_exp_h`, `pure_exp_a`, `pure_margin`, `pure_total`, `pure_home_wp`。
- **计算物理先验偏移**：
  - 让分差额：`margin_gap = (-eff_open_spread) - pure_margin` → `half_margin_fg = clip((w_spread * margin_gap) / 320.0, -0.032, +0.032)`（每 ±1% 投篮差约等于 3.2 分净胜分差）。
  - 总分差额：`total_gap = eff_open_ou - pure_total` → **45% 分配给节奏，55% 分配给投篮效率**：
    - `pace_delta = clip((0.45 * w_total * total_gap) / 2.28, -5.5, +5.5)`
    - `total_fg   = clip((0.55 * w_total * total_gap) / 340.0, -0.025, +0.025)`
  - 最终注入：`home_fg_delta = total_fg + half_margin_fg`，`away_fg_delta = total_fg - half_margin_fg`。
- **Stage 2（正式 `n_sims` 次蒙特卡洛）**：携带 `market_prior` 与随机伤病抽样运行 `n_sims` 次（默认 `300` 次），汇总：
  - 期望比分/分差/总分、标准差、P10/P90、OT 概率、主胜率；
  - 精确覆盖概率（平局 Push 计 `0.5`）：`home_cover_open_prob = P(margin + open_spread_home > 0)`、`over_open_prob = P(total > open_over_under)`（即时盘同理）；
  - 挑选离 `(exp_h, exp_a, exp_margin)` 欧氏距离最近的场次重放一次 `record_pbp=True` 作为代表场次。

---

## 10. SQLite 持久化层 (`db.py`)

7 张核心表（主数据库 `data/nba_sim.db`，并内置安全 `ALTER TABLE` 迁移逻辑）：

1. **`model_versions`**: `version (PK), created_at, params_json, team_residuals_json, notes, eval_games, score_mae, margin_mae, total_mae, win_acc, brier_score`（初始化自动写入 `v1.0.0`）
2. **`players`**: `player_id (PK), espn_id, name, team, position, ovr, injury_status, play_prob, updated_at, profile_json`
3. **`teams`**: `team (PK), name, coach_name, pace, ortg, drtg, off_residual, def_residual, pace_residual, updated_at, profile_json`
4. **`referees`**: `norm_name (PK), name, games, foul_rate_mult, fta_rate_mult, pace_mult, home_whistle_bias, style_label, updated_at, profile_json`
5. **`predictions`**: `(game_id, model_version, run_type) (复合 PK), game_date, recorded_at, home_team, away_team, home_win_prob, exp_home_score, exp_away_score, exp_margin_home, exp_total, exp_possessions, exp_home_pf, exp_away_pf, exp_home_fta, exp_away_fta, exp_home_3pa, exp_away_3pa, vegas_spread_home, vegas_over_under, open_spread_home, open_over_under, pure_exp_home_score, pure_exp_away_score, result_json`
6. **`actual_results`**: `game_id (PK), game_date, home_team, away_team, home_score, away_score, home_won, possessions, home_pf, away_pf, home_fta, away_fta, home_3pa, away_3pa, home_tov, away_tov, home_orb, away_orb, officials_json, boxscore_json, recorded_at`
7. **`calibration_runs`**: `id (AI PK), ran_at, from_version, to_version, games_evaluated, score_mae_before, margin_mae_before, total_mae_before, win_acc_before, brier_before, bias_summary_json, param_deltas_json, notes`

**两个关键安全查询函数（必须实现）**：
- `get_existing_pregame_prediction(game_id)`：按 `ORDER BY (open_spread_home IS NOT NULL) DESC, recorded_at DESC LIMIT 1`，确保永远优先锁定带初盘的干净赛前预测。
- `has_calibrated_date(game_date)`：检查 `calibration_runs.notes` 是否已包含 `({game_date})` 或 `after {game_date}`，确保赛后校准幂等。

---

## 11. 评估、正则化校准与滚动回测 (`calibrator.py`)

### 11.1 评估指标
- 核心精度：`ScoreMAE`, `MarginMAE`, `TotalMAE`, `WinAcc`, `Brier Score`, `spread_slope = Cov(pred_m, act_m) / Var(pred_m)`。
- 基准对比：纯篮球基准（`pure_margin_mae`, `pure_total_mae`）、DraftKings 初盘（`open_*`）与终盘（`vegas_*`）。
- 盘口击穿率（剔除 Push 及模型与盘口分歧 `< 0.5` 的场次）：`model_ats_open_acc`, `model_ou_open_acc`, `model_ats_close_acc`, `model_ou_close_acc`。

### 11.2 参数校准更新规则（滑动窗口最近 60 场）
阻尼系数：`damp = learning_rate * (n / (n + 14.0))`（默认 `lr = 0.55`–`0.65`），每步截断至 `[-max_step, +max_step]` 并约束在 `PARAM_BOUNDS` 内：
1. **节奏**：`poss_bias / 100.0` → `pace_cal_mult` (`max_step=0.045`)
2. **投篮效率（先剔除节奏与罚球贡献）**：`net_fg_pts = team_pts_bias - poss_bias*1.14 - fta_bias*0.78`，`fg_shift = net_fg_pts / 172.0` → `fg2_cal_offset` (`×0.95`), `fg3_cal_offset` (`×0.70`)
3. **三分出手率**：`three_pa_bias / 38.0` → `three_rate_mult`
4. **犯规与罚球**：`0.55*(pf_bias/20.5) + 0.45*(fta_bias/23.0)` → `foul_cal_mult`
5. **失误与前板**：误差 `>0.25` 时分别按 `tov_bias/14.0` 与 `orb_bias/11.0` 更新
6. **主场优势**：`home_margin_bias / 340.0` → `home_court_fg_boost` (`×0.60`), `home_court_def_boost` (`×0.40`)
7. **分差斜率**：`n>=12` 且 `|slope-1|>0.08` 时微调 `defense_impact_weight` 与 `team_residual_weight`
8. **盘口先验权重（带岭惩罚的解析 OLS 投影）**：`n>=15` 时，
   - 让分权重：`diffs = open_m - pure_m`, `resids = act_m - pure_m`，`w_opt = clip((resids · diffs) / (diffs · diffs + 80.0), 0.10, 0.80)`，按 `0.5 * (w_opt - cur_w)` 步进。
   - 总分权重：同理，岭惩罚 `+120.0`。
9. **球队残差 EWMA**：每轮旧残差先乘 `0.88` 衰减，再按 $w_t = \frac{g}{g + 10}$ 累加扣除全局偏差后的队级净误差（`off/def` 限幅 `±0.022`，`pace` 限幅 `±3.5`）。

---

## 12. CLI 接口规范与报告输出 (`cli.py`, `report.py`)

| 子命令 | 常用参数 | 职责 |
| :--- | :--- | :--- |
| `sync` | `--force` | 全量同步 30 队、~535 球员、伤病、裁判库与完赛缓存 |
| `pregame` | `--date`, `--sims 300`, `--pure-only`, `--overwrite-started`, `--force` | 执行当日模拟，**非 `STATUS_SCHEDULED` 且已有记录时 `[Locked]` 跳过**；导出 `pregame_{date}.{md,json}` 与 `dashboard.html` |
| `postgame` | `--date`, `--lr 0.55`, `--force-calibrate` | 抓取完赛赛果并评估，**无新完赛场次或 `has_calibrated_date(date)` 时跳过版本升级**；导出 `postgame_calibration_{date}.json` |
| `backtest` | `--days 10`, `--sims 80`, `--no-calibrate`, `--pure-only`, `--force` | 严格无泄漏按日滚动回测并输出前后半段收敛对比 |
| `simulate` | `--away`, `--home`, `--sims 200`, `--refs`, `--open-spread`, `--open-total`, `--pure-only` | 任意单场定制推演 |
| `status` | — | 打印当前版本号、各表记录数与全部 22 个校准参数 |

**报告输出**：
- `reports/pregame_{date}.md`：中文总览表（融合比分/纯篮球基准/主胜率/模型让分总分/初盘/即时盘/覆盖%/裁判尺度）+ 逐场战术博弈、伤病名单、预计首发、核心轮换预测数据表与代表场次单场各节比分。
- `reports/dashboard.html`：单文件自包含交互式 HTML 仪表盘（可离线打开，展示当日比赛卡片、胜率曲线、历史校准曲线、球队/球员/裁判排行榜）。

---

## 13. GitHub Actions 云端自动化规范

```yaml
on:
  schedule:
    # 错开整点/半点降低排队延迟（UTC 时间）
    - cron: '17 11 * * *'   # 06:17 EST -> postgame 赛后校准
    - cron: '23 16 * * *'   # 11:23 EST -> pregame 主运行（官方裁判 09:00 EST 公布后）
    - cron: '11 21 * * *'   # 16:11 EST -> pregame 晚场伤病/阵容刷新（已开打场次自动 [Locked]）
  workflow_dispatch:        # 支持手动指定 mode (pregame/postgame/both/backtest)、game_date、sims
permissions:
  contents: write
```

- **缓存策略**：`data/cache/games` 不入 git，通过 `actions/cache@v4`（`restore-keys: nba-games-2027-`）跨运行持久化；`data/nba_sim.db` 与 `reports/` 每次跑完自动 commit & push 回 `main`。
- **延迟提醒**：GitHub Actions 免费版 cron 普遍存在 2–4 小时排队延迟（偶发跳过）；如需分钟级准点，可配合 `cron-job.org` 定时调用 GitHub `workflow_dispatch` REST API，或在已有 `postgame` 幂等 + `pregame` `[Locked]` 保护下安全兜底。

---

## 14. 单元测试验收清单与参考基准

### 14.1 必写 7 项单元测试 (`tests/test_simulator.py`)
1. `test_normalizers`：验证球队简称、重音字符、裁判编号、首字母合并（`P.J. Washington → pj washington`）。
2. `test_rotation_plan_and_injury_exclusion`：`Out` 球员排除、首发恰好 5 人、目标时间总和严格 `= 240.0`。
3. `test_single_game_physics_and_referee_effect`：比分/回合/犯规合理，且紧哨裁判组显著提升犯规/罚球次数。
4. `test_tactical_matchup_and_calibration_loop`：战术克制有物理方向差异，校准更新后参数落在 `PARAM_BOUNDS` 内。
5. `test_db_persistence`：模型版本、球员、球队、裁判、预测与赛果读写一致。
6. `test_opening_odds_extraction_and_market_prior`：DraftKings 初盘/即时盘解析正确，`market_prior` 能把预期分差/总分向初盘收敛且保留纯篮球基准。
7. `test_pregame_lock_and_calibration_idempotency`：`get_existing_pregame_prediction` 优先返回含初盘记录，`has_calibrated_date` 准确识别已校准日期。

### 14.2 实证基准参考（用于核对复现质量）
- **13 天零泄漏回测**（74 场，2026-12-04 → 2026-12-17）：前半段 → 后半段收敛 `MarginMAE 13.16 → 10.78`、`TotalMAE 15.34 → 10.45`、`WinAcc 59.5% → 64.9%`、`Brier 0.2405 → 0.2259`。
- **最新 60 场滚动基准 (`v1.0.15`)**：`WinAcc 68.3%`（追平 DraftKings 终盘，高于初盘 `61.7%`）、`MarginMAE 10.22`、`TotalMAE 12.72`（同时优于初盘 `12.97` 与终盘 `12.88`）、`O/U vs Open 61.8%`、`ATS vs Open 46.9%`。

---

## 附：可直接复制给 GPT 的启动指令

> 请严格按照上述《NBA 5v5 逐回合比赛模拟与自校准系统 — 独立项目工程规范文档》，用 Python 3.12 从零创建一个完整、可独立运行的项目 `nba_sim_model`。要求：
> 1. 完整实现 `config.py`、`models.py`、`fetcher.py`、`ratings.py`、`tactics.py`、`lineups.py`、`simulator.py`、`db.py`、`calibrator.py`、`report.py`、`cli.py` 与 `.github/workflows/daily_nba_sim.yml`；
> 2. 严格落实所有 API 避坑点（ESPN `/teams/{id}/schedule` 汇总去重、伤病正则提 ID、深度图细化位置、DraftKings `pickcenter` 兜底、未完赛禁入永久缓存）；
> 3. 实现两阶段贝叶斯初盘先验融合、`[Locked]` 赛前锁定、赛后幂等校准与 7 项单元测试；
> 4. 先完成全部代码与 `unittest` 验证（确保 7/7 通过），再运行 `sync`、`backtest --days 10` 和当日 `pregame` 输出中文报告与 HTML 仪表盘。
