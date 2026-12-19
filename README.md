# NBA 逐回合篮球比赛模拟与每日自校准迭代系统 (`nba_sim`)

一个基于 **实时 2026-27 NBA 数据** 的全联盟 5v5 逐回合篮球比赛模拟引擎与每日自动预测-复盘-校准闭环系统。

## 核心模块

1. **全联盟球员 17 维能力值与近期状态引擎 (`nba_sim/ratings.py`)**
   - 自动抓取全联盟 30 支球队、~500+ 名现役 NBA 球员实时数据、逐场 Box Score 与 ESPN Play-by-Play 空间投篮坐标。
   - 使用按位置先验的 **经验贝叶斯收缩 (Empirical-Bayes Shrinkage)** 估计每个球员的 5 区域投篮分布与命中率（篮下 `0-3ft`、油漆区 `3-10ft`、中距离 `10-23ft`、底角三分、弧顶/侧翼三分）、自主持球创造率（非受助攻占比）、造犯规率、抢断/盖帽/篮板率及 0–99 评分体系。
   - 自动拉取 ESPN 实时伤病报告（`Out` / `Doubtful` / `Questionable` / `Day-To-Day` / `Probable`）并解析文本评论转化为出场概率与健康折扣；在蒙特卡洛模拟中按概率随机采样出战状态。
   - 自动计算每位球员近 5 场 / 近 10 场的近期状态（热手/冷手收缩偏移、近期球权变化、近期首发次数）。

2. **球队战术风格、主帅体系与克制矩阵 (`nba_sim/tactics.py`)**
   - 结合 30 位现役主帅的战术知识库与球队本赛季实测数据（节奏、三分比重、禁区得分、快攻得分、助攻率、造失误率、前板率），生成六类进攻战术比重（高位挡拆、传切跑动、5-Out 突破分球、转换快攻、球星单打、低位/高位策应）与五类防守体系（护筐沉退 `Drop`、无限换防 `Switch`、延误夹击 `Blitz`、联防收缩 `Zone/Pack`、全场压迫 `Aggressive Deny`）。
   - 通过攻防战术交互矩阵（`TACTICAL_MATRIX`）逐回合动态调整篮下/中距/三分命中率、失误率、造犯规率与三分出手比重；决胜时刻教练自动切换备用防守策略并提高核心球星单打/挡拆权重。

3. **裁判吹罚风格与尺度建模 (`nba_sim/tactics.py`, `nba_sim/fetcher.py`)**
   - 从本赛季全部已完赛 NBA 比赛的官方裁判名单与技术统计中，计算每位裁判的经验贝叶斯收缩吹罚指标：场均犯规倍率（紧哨 vs 鼓励对抗）、罚球倍率、比赛流畅节奏倍率、主客场哨偏置。
   - 赛前自动抓取 `official.nba.com/referee-assignments/` 当日官方 3 人裁判组（主裁 40% + 裁判 30% + 副裁 30% 加权），实时作用于每个回合的投篮犯规、非投篮 Bonus 罚球、球员犯规麻烦与 6 犯离场。

4. **首发五人、常规轮换与 5v5 逐回合模拟器 (`nba_sim/lineups.py`, `nba_sim/simulator.py`)**
   - 综合近 5 场真实首发记录、ESPN 官方深度表、伤病名单自动生成健康首发五人与 8–10 人常规轮换（自动按位置再分配缺阵主力的 240 分钟）。
   - 完整模拟 48 分钟（含 5 分钟加时赛）：实时计时钟、14 秒前场板重置、体能消耗与替补席恢复、背靠背（B2B）与高海拔主场（丹佛 5280ft / 犹他 4226ft）衰减、犯规麻烦自动保护轮换（Q1 2犯 / Q2 3犯 / Q3 4犯 / Q4 5犯）、单节 5 犯 Bonus 罚球、垃圾时间替补收官、决胜时刻收官五人与最后 42 秒战术犯规。

5. **NBA 官方合作博彩初盘先验融合与盘口分析 (`nba_sim/fetcher.py`, `nba_sim/simulator.py`, `nba_sim/calibrator.py`)**
   - 自动采集 NBA 官方合作博彩机构（DraftKings）的 **初盘让分 (`open_spread_home`)、初盘大小分 (`open_over_under`)、初盘独赢赔率** 以及即时盘/终盘与盘口变动。
   - 采用**两阶段物理贝叶斯先验机制**：第一阶段先跑纯篮球 5v5 基准模拟，第二阶段将纯篮球预期与官方初盘的分差/总分差按可校准权重（`market_spread_prior_weight`、`market_total_prior_weight`）分解为比赛节奏与攻防执行先验注入逐回合引擎，使球员个人数据、单节过程与最终比分保持完全物理自洽。
   - 输出纯篮球比分 vs 融合初盘最终比分、蒙特卡洛击穿初盘/即时盘的 **让分覆盖率 (ATS%)** 与 **大分概率 (Over%)**，并在赛后自动用岭回归校准最优初盘权重。

6. **每日赛前记录 + 赛后实际赛果自校准迭代引擎 (`nba_sim/db.py`, `nba_sim/calibrator.py`)**
   - 所有模型版本参数、每日赛前预测快照、赛后真实赛果与每次校准日志均持久化存储于 SQLite (`data/nba_sim.db`)。
   - 赛后自动对比预测与实际赛果的多维误差（得分 MAE、分差 MAE、总分 MAE、胜负准确度、Brier 概率分、ATS/大小分胜率，以及回合数/犯规/罚球/三分出手/失误/前板/主场优势等物理过程残差），使用带样本量阻尼与安全边界的正则化更新迭代物理参数与各队攻防体系残差，生成新模型版本（`v1.0.x`）。

## 常用命令

```bash
# 1. 同步全联盟最新球员、球队、主帅、裁判、伤病与已完赛记录
python3 -m nba_sim.cli sync

# 2. 每日开赛前：采集伤病/状态/官方裁判与官方初盘，模拟当日全部比赛并入库
python3 -m nba_sim.cli pregame --sims 300 --force
python3 -m nba_sim.cli pregame --sims 300 --pure-only   # 仅纯篮球模式（不融合初盘）

# 3. 每日赛后：抓取实际赛果，评估前一日预测并执行模型参数与初盘权重校准迭代
python3 -m nba_sim.cli postgame

# 4. 零数据泄露滚动回测（按时间顺序逐日预测 + 每日赛后校准迭代，输出纯篮球 vs 融合初盘 vs 初盘/终盘对比）
python3 -m nba_sim.cli backtest --days 13 --sims 80

# 5. 按需模拟任意两支球队对阵（支持自定义初盘让分/大小分与裁判组）
python3 -m nba_sim.cli simulate --away LAL --home MIN --sims 250 --open-spread -1.5 --open-total 224.5

# 6. 查看当前模型版本、数据库统计与最新校准参数
python3 -m nba_sim.cli status

# 7. 云端 / 本地自动化每日调度
# GitHub Actions: .github/workflows/daily_nba_sim.yml (错峰防延迟：赛后 11:17 UTC / 赛前 16:23 & 21:11 UTC，已开赛场次自动锁定)
./scripts/daily_runner.sh pregame      # 单次执行赛前流程
./scripts/daily_runner.sh postgame     # 单次执行赛后校准流程
./scripts/install_cron.sh              # 在支持 cron 的主机上自动注册每日定时任务
python3 scripts/scheduler.py           # 无依赖纯 Python 每日定时守护进程
```


