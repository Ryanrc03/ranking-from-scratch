# 指标解读、环境清单与第一步基线方案（2026-10-14）

前置：数据结论见 [EDA.zh-CN.md](EDA.zh-CN.md)，评估协议见 [PLAN §4](PLAN.zh-CN.md)。
本文回答三个问题：看什么指标、本机还缺什么、第一个基线怎么做。

## 1. 指标怎么看

### 1.1 主指标：GAUC

定义：对每个用户单独算 AUC，再按该用户在评估集中的样本数加权平均；只统计正负样本都有的用户。

```text
GAUC = Σ_u n_u · AUC_u / Σ_u n_u      （u 遍历同时有正负样本的用户）
```

- 衡量的是"同一个用户面前，模型能否把他会点的视频排到不会点的前面"，这正是排序模型线上要做的事。
- 为什么不用全局 AUC：本数据用户个人点击率 p5–p95 为 0.17–0.79。一个只输出"该用户平均点击率"的模型全局 AUC 会很高，但对任何一个用户的排序毫无贡献。GAUC 对用户级的常数偏移完全不敏感。
- 怎么读：0.5 = 用户内随机排序。文献里 KuaiRand 上的落点（§4）：有偏测试集 click GAUC 约 0.58–0.67、long_view GAUC 约 0.62–0.70；AUC 比 GAUC 高约 0.10 是各论文一致的规律，可作实现正确性的检查。
- 加权口径：文献实现分三种（按样本数、按正例数、不加权）。`kurec/metrics.py` 带 `weighting` 参数，默认按样本数（与 FuxiCTR / TWIN / HoME 一致），实验日志同时给出按正例数加权的值，便于和 TechJam starter kit 的 FM 基线对比。
- 差异多大才算数：test 有 413 万行、997 个用户，GAUC 差 0.002 以上基本可信；random 只有 4.3 万行、849 个用户（每用户中位 22 条），必须按用户 bootstrap（1,000 次重采样）给 95% 区间，差异小于 0.005–0.01 不下结论。

### 1.2 有偏 vs 无偏：同一指标两列并排

| 列 | 评估集 | 回答的问题 |
| --- | --- | --- |
| test | 4/29–5/08 常规日志（建议主列用 tab 1 子集，全量作次列） | 在"推荐系统已经筛选过"的曝光上，模型排序得好不好；与线上 A/B 前的离线评估一致 |
| test-random | 4/22–5/08 随机曝光（43,028 行，99% 在 tab 1） | 去掉推荐策略的选择后，模型是否真的学到用户偏好；流行度/曝光偏差会在这一列暴露 |

解读时的两个注意点（EDA §5）：
- random 的视频池只有 7,388 个，且比常规曝光更老（年龄中位 23 天 vs 2 天）、70% 在 train 出现过。test 与 test-random 的分数差既含策略偏差，也含视频池差异，Day 5 要分开分析。
- random 上只有 is_click（7,492 正样本）和 long_view（3,621）可靠；is_like 239 个正样本勉强，is_follow 8 个不能用。

### 1.3 辅助指标

| 指标 | 定义 | 怎么读 | 本数据的参照值 |
| --- | --- | --- | --- |
| 全局 AUC | 随机取一正一负，正样本分更高的概率 | 只用于和论文对照 | — |
| LogLoss | −mean[y·log p + (1−y)·log(1−p)] | 同时反映区分度和概率准确性；是训练目标本身 | 预测常数（基率）的 LogLoss：click 0.662、long_view 0.575（test）；click 0.462、long_view 0.291（random）。模型必须低于这些值 |
| 校准比 | mean(p) / mean(y) | 理想 1.0；>1 高估 | 在 standard 上训练的模型放到 random 上预测，校准比预计约 2（0.377/0.174），这本身就是曝光偏差的量化；random 上的 LogLoss 会被这个偏移主导（常数 0.38 在 random 上的 LogLoss 为 0.563，比基率常数还差），所以 random 列以 GAUC 为主 |
| ECE | 按预测分 10 桶，各桶 |mean(p) − mean(y)| 的加权和 | 多目标融合、出价依赖校准 | — |
| 按 tab 的 GAUC | 在每个 tab 内单独算 | is_click 在 tab 0 是真点击、在 tab 1 是有效播放，混算没有意义 | tab 1 占 66%，是主场景 |
| 多目标 | 每个标签各自 GAUC；融合分 = Σ w_i·p_i | Day 4 用；跷跷板效应看主任务是否被拖累 | — |
| Recall@K / NDCG@K | 下一视频预测，候选池 = 同期有曝光的视频 | 序列/生成式模型用 | 之后 |

### 1.4 实验日志怎么填

每次运行固定报：GAUC(click) test-tab1 / test-all / random，GAUC(long_view) 同三列，LogLoss(click) test，校准比 random，random 列附 95% 区间。
同一特征集内比模型，特征集变化单独标注（PLAN 的 F0/F1/F2 命名）。

## 2. 本机环境清单（2026-10-14 实测）

conda `rec`（`D:/code/miniconda3/envs/rec/python.exe`）：

| 包 | 版本 | 用途 | 状态 |
| --- | --- | --- | --- |
| Python | 3.11.17 | | 就绪 |
| polars | 2.0.0 | 数据管道、滚动特征 | 就绪 |
| pyarrow | 26.0.0 | parquet | 就绪 |
| lightgbm | 4.7.0 | GBDT 基线 | 就绪 |
| torch | 2.5.1+cu121 | 深度模型；CUDA 可用，RTX 3060 12 GB | 就绪 |
| scikit-learn | 1.9.1 | AUC 对照、校准 | 就绪 |
| numpy / pandas / scipy | 2.4.6 / 3.0.6 / 1.17.1 | | 就绪 |
| pytest | 9.1.1 | 测试 | 就绪 |
| matplotlib | 3.11.2 | 图 | 就绪 |
| pyyaml / tqdm | 6.0.3 / 4.70.1 | 配置、进度 | 就绪 |
| kaggle | 2.2.4，`~/.kaggle/credentials.json` 存在 | 27K scale-up | 就绪 |
| tensorboard / wandb | 未装 | 训练曲线 | 可选，Day 2 再装 tensorboard |
| xgboost / catboost / seaborn / hydra | 未装 | | 不需要 |

硬件：16 GB 内存（检查时空闲 4.7 GB）、RTX 3060 12 GB（驱动 595.95）、C: 剩 46 GB（SSD）、D: 剩 301 GB（HDD）。
备用环境 `dl`（py3.9, torch 2.5.1+cu121）也能用。

Day 1–2 不需要安装任何东西。注意事项：
- Windows 控制台默认 GBK，脚本打印中文要加 `-X utf8` 或设 `PYTHONUTF8=1`。
- polars 2.0 把 `Series.is_in(Series)` 标记为弃用，要写 `is_in(other.implode())`。
- pandas 3.0 默认字符串 dtype 变了，LightGBM 直接喂 numpy 数组最省事。
- 原始 CSV 在 HDD 上读一次约 40 秒，转成 parquet 后秒级；parquet 放 D: 即可，读成瓶颈再挪到 C:。
- EDA 全量加载 1,171 万行约 1 GB，训练前关闭浏览器可以留出 8–10 GB。

## 3. 第一步基线：LightGBM（前面加一个无学习基线）

### 3.1 为什么第一个模型是 GBDT 而不是 DeepFM/DIN

1. 冷启动是常态：有偏 test 上 85% 的曝光是 train 没见过的视频（EDA §5）。深度 CTR 模型最大的武器 id embedding 在这里几乎失效，而 GBDT 吃的正是泛化特征和滚动统计。
2. 特征异构：tab 语义不同、时长缺失 8%、哨兵值、强非线性（时长偏差）。GBDT 对缺失和尺度不敏感，不需要分桶和归一化。
3. 迭代快：train 506 万行 × 约 45 个特征，12 核 CPU 几分钟一轮，一天能跑十几组特征消融；同时给出特征重要性，直接回答"哪些信号有用"。
4. 它是后面所有模型要打败的标尺。工业界 CTR 的叙事就是 GBDT → DNN 的增益；没有 GBDT 基线，深度模型的分数没有参照。

### 3.2 B0：无学习基线（半天）

| 打分器 | 说明 | 预期 |
| --- | --- | --- |
| 按 tab 常数 | 每个 tab 的训练集点击率 | tab 内 GAUC = 0.5，是地板 |
| 视频滚动点击率 | 该视频在 `time_ms` 之前的 (clicks + a·prior)/(n + a)，a = 20，prior = 该 tab 基率 | 有偏 test 上应明显高于 0.5（流行度），random 上弱很多：第一个"偏差"数字 |
| 作者滚动点击率 | 同上，按 author_id | 覆盖率比视频高（74% vs 15%），random 上可能反超视频 |
| 用户×作者历史点击率 | 该用户对该作者过去的点击率 | 个性化信号的强度 |

每个单独作为分数算 GAUC（test-tab1 / test-all / random），填进实验日志第一批行。

### 3.3 B1：LightGBM + 特征集 F1

全部特征只用 `time < time_ms` 的数据（严格小于，同一请求内的其它曝光不可见）。
输入长什么样的可视化（数据流、一条真实样本的 84 个值、时间窗机制）：[figures/input_overview.html](figures/input_overview.html)，在线版 https://claude.ai/artifact/XNqgMKfMMY1iaybKwnjdTh ；表格版 `python -X utf8 scripts/peek_data.py`。
LightGBM 原理讲解（论文风格：目标函数与梯度、一轮迭代、直方图与 leaf-wise、真实第一棵树、同一条样本的 407 步轨迹与特征贡献、六条样本手算例子）：[figures/lightgbm_explained.html](figures/lightgbm_explained.html)，在线版 https://claude.ai/artifact/WvdWiCAwJSbRf9132B7TFh 。
提升树训练实验台（16 个点的玩具数据，逐轮长树看残差与 LogLoss 下降，GBDT / XGBoost / LightGBM 的叶子值、切分候选、生长顺序做成开关）：[figures/boosting_lab.html](figures/boosting_lab.html)，在线版 https://claude.ai/artifact/3dHv5BvzDjHq1YUzisckCd 。

| 组 | 特征 | 备注 |
| --- | --- | --- |
| 上下文 | tab、小时、星期、距该用户上一次请求的秒数（log1p） | tab 为类别 |
| 用户静态 | user_active_degree、follow/fans/friend 数（log1p）、register_days、is_video_author、is_live_streamer（−124 → 未知）、onehot_feat0–17 | 只有 1,000 个用户，这组近似 user_id，GAUC 不受影响但要防过拟合 |
| 视频静态 | duration_ms（≤0 → 缺失）、视频年龄天数（date − upload_dt）、upload_type、video_type、tag 第一个值（58 类）、tag 个数、music_type、宽高比 | 来自 `video_features_basic` |
| 视频滚动 | 过去 1 天 / 7 天 / 全部：曝光数、点击数、长播数、平滑点击率、平滑长播率 | 跨全部用户统计 |
| 作者滚动 | 同视频滚动的口径 | |
| 用户滚动 | 过去 1 天 / 7 天：曝光数、点击率、长播率、平均播放时长；用户在该 tab 的点击率 | |
| 交叉滚动 | 用户×作者：历史曝光数、点击数；用户×tag 第一值：历史点击率；用户是否看过该视频 | 最接近"个性化"的特征 |

约 45 个特征。实现要点：
- 按 `time_ms` 排序后，用 polars `rolling_sum_by(time, window="7d", closed="left").over(key)` 得到窗口内严格早于当前时间的累计量；`closed="left"` 自动排除同一时间戳的行。全历史累计用按 (key, time_ms) 聚合后 cum_sum 再 shift(1)。
- author_id（141 万）和 video_id 不作为类别特征直接喂给 GBDT，只通过滚动统计进入。
- 平滑点击率：(clicks + a·prior)/(n + a)，a = 20。

训练：`objective=binary`，`num_leaves=127`，`learning_rate=0.05`，`min_data_in_leaf=200`，`feature_fraction=0.8`，`bagging_fraction=0.8`，最多 2,000 轮，valid AUC 早停 50 轮。is_click 和 long_view 各训一个模型。保存模型、特征重要性（gain）、预测分。

评估输出（写入 `runs/<id>/metrics.json` 与实验日志）：GAUC 三列 × 两个标签、AUC、LogLoss、校准比、按 tab 的 GAUC、random 列的 bootstrap 区间。

### 3.4 Day 1 要回答的问题

1. 随机曝光的点击率比常规低多少？——EDA 已答：46%（tab 1 内 40%）。
2. GBDT 在无偏集上掉多少？分数差中有多少来自视频池差异？（在 random 池视频上单独算一次 test 指标）
3. 哪些特征最重要？视频滚动点击率（流行度）是否在 test 上重要、在 random 上失效？

### 3.5 验收标准

- `kurec/metrics.py`：GAUC 手算小例子、单类用户剔除、加权、bootstrap 的测试通过。
- `kurec/features.py`：合成数据的泄漏测试通过（某时刻的特征只随更早的行变化）。
- `kurec/data.py`：去重后行数 = 11,661,848（standard 11,713,045 + random 43,028 − 94,225 条完全重复行），dtype 紧凑，parquet 可一次性加载（实测 37 秒，log.parquet 186 MB）。
- 每次运行一个 `runs/` 目录 + 实验日志一行；B0 四行、B1 两行（click、long_view）。

### 3.6 执行顺序（先写失败的测试）

1. `kurec/data.py`：csv → parquet（dtype、去重、并入 author_id / duration / upload_dt / upload_type / tag）。
2. `kurec/split.py`：按日期打 split 标签；random 整体为 test-random。
3. `kurec/metrics.py`：auc、gauc、logloss、calibration、bootstrap_ci。
4. `kurec/features.py`：滚动统计（严格早于）、平滑率、交叉统计。
5. `kurec/models/lgbm.py` + `kurec/train.py` + `scripts/run_experiment.py` + `configs/b0_*.json`、`configs/b1_lgbm_f1.json`。
6. 跑 B0、B1，填实验日志。

## 4. 文献对照

完整调研见 [reports/KuaiRand models survey.md](reports/KuaiRand%20models%20survey.md)（33 篇核验过的论文、协议对照表、分数锚点表、可用代码），原始笔记在 `research_notes/`。对本方案直接有用的结论：

| 问题 | 文献结论 | 对本项目的含义 |
| --- | --- | --- |
| 官方基线 / 协议 | KuaiRand 论文与官网没有任何基线、leaderboard 或切分协议 | 协议只能自己定；PLAN §4 已经比多数论文严格 |
| 版本 | 33 篇中 Pure 约 21、1K 约 8、27K 仅 4；1K 用于特征丰富的 CTR/MTL（STEM、SMES、RMTL、Crocodile） | 1K 是对的选择；27K 的价值在超长序列 |
| CTR 常用模型 | FM / DeepFM / DIN / DCNv2 / AutoInt，2025 年起 HSTU 作对照；HSTU 在 KuaiRand 上并不稳定领先 | Day 2 锚点选 DIN + DCNv2；序列线用 SASRec，HSTU 作可选对照 |
| 多任务 | Shared-Bottom / MMoE / PLE 三件套；PLE ≳ MMoE 差距很小（HoME、SMES） | Day 4 按三件套走，不预期大差异 |
| 去偏 | IPS / DR 在 KuaiRand 随机测试集上普遍劣于裸 MF；利用少量随机数据（KD-label / AutoDebias / InterD）更有效 | Day 5 优先"随机集微调 / 蒸馏"，IPS 只作对照 |
| 同切分的外部锚点 | TechJam 2026 starter kit 用与 PLAN §4 一字不差的切分（Pure、long_view、GAUC 按正例数加权）：random 0.4996、popularity 0.6308、FM 0.6610 | B0 的 popularity 与 B1 可对照量级（Pure 候选池小，GAUC 会高于 1K） |
| 分数区间 | 1K 时间切分：click AUC 0.70–0.78 / GAUC 0.58–0.67；long_view AUC 0.74–0.80 / GAUC 0.62–0.70；随机集 AUC 0.60–0.70 | click AUC > 0.80 或 GAUC > 0.70 先怀疑泄漏 |
| GBDT | 没有任何公开论文或仓库报过 LightGBM 在 KuaiRand 上的 AUC/GAUC | B1 是文献空白，只能靠内部一致性校验 |
| 增益来源 | 多个独立来源：静态特征和模型容量收益极小，用户序列与用户内 pairwise 损失才是主要增量 | GBDT 与深度 CTR 差距预计很小；Day 3 序列与 pairwise 损失值得多投入 |
| 新增特征文件 | 2026-01 官方新增 `kuairand_video_captions.csv` / `kuairand_video_categories.csv`（Zenodo 18159199） | 之后可作低成本语义特征 |

协议上需要补的口径注释（PLAN §4 不改）：主有偏列附 test 的 tab 1 子集；实验日志写明去重、`time_ms` 并列的稳定排序、GAUC 加权方式；random 列用按用户重采样的 bootstrap 区间。
