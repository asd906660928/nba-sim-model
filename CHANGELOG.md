# 更新日志（CHANGELOG）

> 针对 `asd906660928/nba-sim-model`（基准 `4965854` / `v1.0.15`）全量审查任务书（P0 #1–#6、P1 #7–#11、P2 #12–#14）的完整优化记录。所有改动均仅作用于本仓库。

---

## v2.0.0（2026-12-20）— 零泄漏隔离、C99 加速、纯模型偏差根治与工程加固

### P0 #1：回测彻底隔离 + `source` 字段区分线上/回测
- **改了什么**：
  - `nba_sim/db.py`：`model_versions` 表新增 `source TEXT NOT NULL DEFAULT 'live'` 字段（安全 `ALTER TABLE` 迁移，历史 `Walk-forward%` 版本 `v1.0.1..v1.0.13` 自动标记为 `source='backtest'`）；`get_latest_model_version(source='live')` 仅读取线上版本。
  - `nba_sim/calibrator.py`：`run_walk_forward_backtest` 改为始终从显式 `start_params`（默认 `DEFAULT_CALIBRATION_PARAMS`）起步，且默认 `isolated_db=True` 使用临时 SQLite 数据库，绝不写入线上 `model_versions` / `predictions` / `calibration_runs`。
  - 线上重置为干净的 **`v2.0.0`**（10 个核心参数，市场权重重置为 `0.35`）。
- **测试结果**：新增 `test_backtest_isolation_does_not_mutate_live_db` 通过（跑完回测后线上版本号、参数、各表行数完全不变）。
- **样本外影响**：彻底消除历史版本污染，后续所有回测与线上迭代可信可复现。

### P0 #2：根治纯模型总分 `+16~20` 分系统性偏差
- **根因诊断**：
  1. 历史回测 `v1.0.1..v1.0.13` 用**融合预测**而非**纯模型**计算残差，导致 `market_total_prior_weight` 升至 `0.77` 掩盖偏差。
  2. 模拟器中存在 3 处结构性基准偏移：硬编码 `114.5 / 0.545`（2026-27 真实 415 场均值为 `111.28 / 0.533`，总分 `224.36`）；真实中锋 `rim_protection=87.89`（五人均值 `80.5`）却按 `72.0` 扣减；**经验热区 `fg_rim` 已包含盖帽失手，代码却在 `make_prob` 前额外判定一次盖帽导致双重扣减**；真实轮换球员 `pf_rate=0.0407` 却按 `0.036` 归一化。
- **改了什么**：
  - `nba_sim/tactics.py`：新增 `compute_league_baselines()` 动态计算当季真实 48 分钟联盟基准。
  - `nba_sim/_sim_core.c` 与 `nba_sim/simulator.py`：改用动态联盟基准、居中 `rim_prot=80.5` / `perim_d=76.0` / `pf_rate=0.0407`、将盖帽改为仅在投失后归因（消除双重扣减），对齐 `pace`/`PF`/`FTA`/`3PA`/`ORB` 基础常数。
  - `nba_sim/calibrator.py`：全部物理参数与球队残差严格改用**纯模型**残差（`act - pure_exp`）及集成均值（不再从单场 `representative_game` 读 TOV/ORB）。
  - 市场权重重置为 `0.35` 从零重新学习。
- **测试结果**：`test_pure_league_average_total_within_3pts` 通过；10 场真实对阵未校准纯模型均值总分 **`224.78`** vs 真实 **`224.36`**（误差仅 `+0.42` 分）。
- **样本外影响**：15 天零泄漏 90 场回测中，**纯模型总分偏差从 `+16~20` 分降至 `+0.28` 分**，纯模型 `TotalMAE` 从 **`15.28` 降至 `13.52`（-1.76 分）**，与 DraftKings 收盘线总分 MAE（`13.29`）配对 bootstrap `p = 0.724`（无显著差异）。

### P0 #3：C99 回合核重写 + 模拟次数提升至 `2,000+ / 4,000+`
- **改了什么**：
  - 新增 `nba_sim/_sim_core.c`（`xoshiro256**` PRNG，`gcc -O3 -shared -fPIC` 自动编译为 `_sim_core.so`，零额外 Python 依赖）及 `nba_sim/fast_sim.py` 封装；保留纯 Python 版本用于 PBP 文字回放与降级兜底。
  - Stage 1 纯基准默认至少 `2,000` 次，Stage 2 主模拟默认 `4,000` 次。
- **测试结果**：`test_fast_kernel_4k_vs_20k_and_speed` 通过——单场 **4,000 次耗时 ~0.8 秒**（远优于 `< 5s` 要求），与 20,000 次平均分差差异 `< 0.35` 分。
- **样本外影响**：模拟均值噪声从 `±2.1` 分（40 次试跑）压低至 `< ±0.3` 分，不再把随机噪声误作盘口信号。

### P0 #4：迭代式盘口锚定取代一次性线性换算
- **改了什么**：`nba_sim/simulator.py` 在 `base_seed` 上执行最多 14 轮阻尼迭代（每次 1,000–1,500 次 C 模拟）并在最终 Stage-2 集成上复核微调，放宽截断至 `pace_delta ∈ [-12, 12]`、`fg_delta ∈ [-0.08, 0.08]`；输出 `target_margin/total`、`achieved_margin/total`、`margin_err/total_err`、`iterations`。
- **测试结果**：`test_iterative_market_anchoring_within_0_3pts` 通过（`±10.5` 分大差距下分差与总分误差均 `≤ 0.30` 分）。

### P0 #5：二进制 SQLite 移出 Git 历史 + 推送失败重试并报错
- **改了什么**：
  - `.gitignore` 排除 `data/nba_sim.db` 与 `nba_sim/_sim_core.so`（执行 `git rm --cached data/nba_sim.db`）。
  - `nba_sim/db.py` 新增 `export_ledger()` / `import_ledger()`，按日期导出/重建紧凑文本账本 `data/ledger/`（`model_versions.jsonl`, `calibration_runs.jsonl`, `predictions/*.json`, `actuals/*.json`，全量 16 天仅 **`1.2 MB`**）。
  - `daily_nba_sim.yml` 改为 `git pull --rebase origin main && git push origin HEAD:main` **最多重试 3 次，失败直接 `exit 1` 报错**，绝不吞掉错误。
- **测试结果**：`test_ledger_roundtrip_and_boundary_alerts` 通过。

### P0 #6：美东夏令时感知 + 每 30 分钟动态调度
- **改了什么**：
  - 新增 `nba_sim/scheduler.py`（基于 `zoneinfo.ZoneInfo("America/New_York")` 自动处理 EST/EDT）：
    - `postgame`：前一日全部完场且未校准时触发；
    - `main_pregame`：美东 `09:30` 后首次触发；
    - `refresh_game_ids`：距开赛 `0 < Δt ≤ 100` 分钟且 35 分钟内未刷新时触发单场临场刷新。
  - `nba_sim/cli.py` 新增 `auto [--plan]`；无待办任务时直接退出，节省 Actions 分钟数。
  - `daily_nba_sim.yml` 改为 `cron: '7,37 * * * *'`（非整点降低排队延迟）。
- **测试结果**：`test_scheduler_decisions` 覆盖 `08:00`、`09:45`、`T-150m`、`T-90m`、`T-30m`（冷却跳过/允许）、开赛后 6 个时间点全部通过。

### P1 #7：参数精简至 10 个 + 连续 5 天贴边报警
- **改了什么**：`nba_sim/config.py` 将可校准全局参数从 22 个精简至 **10 个**（`pace_cal_mult`, `fg2_cal_offset`, `fg3_cal_offset`, `three_rate_mult`, `foul_cal_mult`, `tov_cal_mult`, `orb_cal_mult`, `home_court_boost`, `market_spread_prior_weight`, `market_total_prior_weight`），其余转为固定结构常数 `FIXED_SIM_CONSTANTS`。`db.py` 新增 `get_boundary_alerts(threshold_frac=0.05, streak_days=5)` 并在日报/校准日志/status 中报警。
- **样本外结果**：最新 15 天回测中 9/10 参数均位于内部安全区间（如 `three_rate_mult=1.016`, `foul_cal_mult=0.917`, `tov_cal_mult=0.941`, `fg2/fg3=-0.017/-0.014`, `home_court_boost=0.00677`）；仅 `orb_cal_mult=0.80` 贴边，待后续日更持续监控。

### P1 #8：Ridge 回归分离球队与裁判效应
- **改了什么**：`nba_sim/tactics.py` 用纯 NumPy Ridge 回归（默认 `lambda_team=25.0, lambda_ref=70.0`）联合回归主队、客队与 3 名裁判对 48 分钟归一化 `PF/FTA/Pace/主客差` 的影响，保留 `build_referee_profiles_legacy` 供对照。
- **验证结果（90 场次日实际 FTA 相关性）**：Ridge 从 `lt=8/lr=18` 的 `+0.1164` 提升至 `lt=25/lr=70` 的 **`+0.1412`**（对比旧版 `+0.1466`，差距 `-0.0054`；样本 90 场内统计接近，但成功消除了球队犯规倾向混杂）。

### P1 #9：战术矩阵与教练蓝图消融实验 → 默认关闭未验证先验
- **消融结果（15 天零泄漏纯模型，90 场）**：

| 变体 | 胜率 | MarginMAE | TotalMAE | PureBias | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Both ON（手写战术矩阵 + 教练蓝图） | `52.2%` | `12.22` | `13.99` | `+4.57` | `0.2470` |
| No Tactical Matrix | `55.6%` | `12.08` | `13.80` | `+3.08` | `0.2454` |
| No Coach Blueprints | **`56.7%`** | **`12.07`** | `14.08` | `+4.33` | `0.2409` |
| **Neither（纯实证，已设为默认）** | `55.6%` | `12.12` | **`13.73`** | **`+2.93`** | **`0.2395`** |

- **决策**：两个手写先验均未带来样本外提升，已将 `use_tactical_matrix` 与 `use_coach_blueprints` 默认设为 `False`（保留开关便于后续基于 PBP 数据重新估计）。

### P1 #10 & #11：Wilson 95% 区间、纯模型 vs 收盘配对 bootstrap、盘口移动与免责声明
- **改了什么**：
  - `nba_sim/calibrator.py` 新增 `wilson_ci_95()`、`rate_summary()`（含 `-110` 打平线 `52.38%` 与 `n < 300` 样本量提示）、`paired_bootstrap_pvalue()`（纯模型 vs 收盘线）以及初盘→收盘向模型方向移动比例 `line_movement_alignment`。
  - `nba_sim/report.py` 添加免责声明（“盘口数据仅用于模型评估与对照，不构成投注建议”）、`|pure_total_bias| ≥ 3.0` 自动偏差警示条、迭代锚定误差展示与参数贴边报警。

### P2 #12–#14：CI 拆分、官方 DNP 伤停与依赖精简
- **#12 测试拆分与新增**：新增 `.github/workflows/ci_tests.yml`（push/PR 跑全量 14 项单元测试），`daily_nba_sim.yml` 仅跑 2 项快速冒烟测试；新增防泄漏测试 `test_zero_leakage_future_game_ignored` 等共 14 项全部通过。
- **#13 回测伤停**：`fetcher.py` 解析 ESPN `boxscore.players[].didNotPlay` 的 `reason` 字段（区分 `COACH'S DECISION` 与真实伤病/生病/轮休/停赛），并在 `run_walk_forward_backtest` 中排除真实伤停球员。
- **#14 依赖精简**：`requirements.txt` 移除未使用的 `scipy` 与 `lxml`（`BeautifulSoup` 改用标准库 `html.parser`），仅保留 `numpy`, `beautifulsoup4`, `requests`。

---

## 新旧回测并列对比（15 天零泄漏）

| 指标 | 旧版 (`v1.0.13`, 74g, 有泄漏/旧偏差) | 新版 (`v2.0.0`, 90g, 严格隔离+纯实证) | 变化说明 |
| :--- | :---: | :---: | :--- |
| **纯模型总分偏差** | `+16.3 ~ +19.7` | **`+0.28`** | 根治核心偏差 |
| **纯模型 TotalMAE** | `15.28` | **`13.52`** | **-1.76 分**（vs 收盘 `p=0.724`） |
| **纯模型 MarginMAE** | `12.66` | **`12.11`** | **-0.55 分**（vs 收盘 `p=0.029`） |
| **融合 Brier Score** | `0.2332` | **`0.2323`** | 略有改善 |
| **融合 WinAcc** | `62.2%` | `60.0%` (`[49.7%, 69.5%]`) | 样本太小（n=90），不可宣称优劣 |
| **融合 TotalMAE** | `12.89` | `13.24` (初盘 `13.21`) | 去除泄漏后与初盘持平 |
| **ATS vs Open** | `49.2%` | `48.4%` (`31/64`, `[36.6%, 60.4%]`) | 低于 `-110` 打平线 `52.38%`，样本太小 |
| **O/U vs Open** | `62.3%` | `54.8%` (`40/73`, `[43.4%, 65.7%]`) | 去除大分偏置后回归合理区间，样本太小 |
| **盘口移动同向率** | 未统计 | Spread `50.9%` / Total `51.3%` | 新增指标（样本太小） |
| **市场权重 (sp / ou)** | `0.767 / 0.774` | `0.736 / 0.689` | 总分市场权重下降 0.085 |
| **模拟次数 / 单场耗时** | `40` / `300` (Python) | **`2,000` / `4,000` (C99, ~0.8s)** | 精度大幅提升且更快 |
| **Git 数据存储** | `3.4 MB` 二进制 DB/次 | **`1.2 MB` 全量文本账本** | 彻底避免仓库膨胀与冲突 |
