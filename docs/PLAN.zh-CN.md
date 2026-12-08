# KuaiRand-1K 推荐系统学习项目：5 日计划

写于 2026-10-13。目标：(1) 做一个放在简历上有辨识度的推荐系统项目；(2) 系统理解工业推荐/广告排序的建模方法；(3) 为之后的生成式推荐（HSTU / OneRec 一类序列生成模型）铺路。

## 1. 为什么选 KuaiRand-1K

| 特点 | 对学习目标的意义 |
| --- | --- |
| 真实短视频 App 的**曝光级日志**：每行是一次曝光，带 is_click / is_like / long_view / play_time 等反馈 | 负样本是"曝光未点击"，可以训练真正的 CTR / 多目标排序模型，和工业界一致 |
| 含**随机曝光**子集（`is_rand=1`，43,028 条）：推荐位被等概率替换成随机视频 | 唯一能做**无偏评估**和去偏实验的公开数据，这是简历上的差异化点 |
| 1,000 个用户、437 万视频、1,171 万交互，4 周时间跨度 | 单用户平均 1.1 万条行为，非常适合长序列建模（DIN → SASRec/HSTU） |
| 用户特征、视频基础特征（作者、类目、标签、时长、上传类型等）、15 个 tab 场景 | 可做特征交叉、冷启动、多场景实验 |
| 解压 4.3 GB，核心日志约 850 MB | 本地 16 GB 内存跑得动 |

数据细节见 [kuairand.com](https://kuairand.com/)。本地文件：`D:/sideProjects/kuairank/data/raw/data/`。

| 文件 | 大小 | 内容 |
| --- | --- | --- |
| `log_standard_4_08_to_4_21_1k.csv` | 374 MB | 常规推荐曝光，4/08–4/21 |
| `log_standard_4_22_to_5_08_1k.csv` | 492 MB | 常规推荐曝光，4/22–5/08 |
| `log_random_4_22_to_5_08_1k.csv` | 3 MB | 随机曝光，4/22–5/08（无偏评估集） |
| `user_features_1k.csv` | 0.1 MB | 用户属性（匿名化） |
| `video_features_basic_1k.csv` | 377 MB | 视频基础属性 |
| `video_features_statistic_1k.csv` | 3.4 GB | 视频一个月内日均统计量。**含评估期信息，主线不用**，只在明确标注的消融里当静态特征 |

## 2. 机器可行性（2026-10-13 实测）

| 项目 | 配置 | 结论 |
| --- | --- | --- |
| CPU | i7-12700，12 核 20 线程 | polars 特征工程、LightGBM 训练充裕 |
| 内存 | 16 GB（当时仅 1.7 GB 空闲） | 够用但要**关掉浏览器等大进程再训练**；峰值预算 8–10 GB |
| GPU | RTX 3060 12 GB，torch 2.5 + cu121 可用 | CTR / 序列模型绰绰有余：视频 id embedding 437 万 × 16 维约 0.3 GB，含 Adam 状态约 1 GB |
| 磁盘 | D: 是 1 TB **机械盘**，C: 238 GB SSD（47 GB 空闲） | 数据一次性加载进内存，HDD 可接受；若读取成瓶颈把 parquet 放到 C: |
| 环境 | conda `rec`（py3.11、torch cu121、polars、lightgbm、sklearn） | `D:/code/miniconda3/envs/rec/python.exe` |

内存控制的两个关键设计：
- 全部日志转 parquet 并压 dtype（id → uint32，标签 → uint8，时间 → int64），1,171 万行 × 约 25 列 ≈ 1.5 GB。
- 用户行为序列**不要物化**成 (样本数 × 50) 的矩阵（那是 2.3 GB 起步）。只有 1,000 个用户，把每个用户的完整时间序列存成数组，样本只记 (user, 在该用户序列中的位置)，DataLoader 的 collate 里按位置切最近 N 条。

## 3. 项目结构

```text
D:/sideProjects/kuairank/
  kurec/            数据管道、特征、指标、模型、训练循环（核心逻辑，有 pytest）
    data.py         csv → parquet，统一 schema
    split.py        时间切分 + 无偏评估集
    features.py     滚动统计（只用过去）、类别编码、序列索引
    metrics.py      AUC / GAUC / LogLoss / 校准 / Recall@K
    models/         lgbm.py, dnn.py, deepfm.py, dcn.py, din.py, mmoe.py, sasrec.py
    train.py        统一训练循环：config → 训练 → 评估 → runs/<run_id>/metrics.json
  scripts/          eda.py, run_experiment.py
  configs/          每个实验一个 yaml/json
  runs/             运行归档（git 忽略）
  docs/             PLAN、EXPERIMENT_LOG、最终 write-up
  tests/
```

沿用 OTTO 项目的约定：逻辑进包、先写测试、每次运行一个目录、实验日志一行一条。

## 4. 评估协议（先定死，再做模型）

**时间切分**（严格按时间，不打乱）：

| 集合 | 范围 | 用途 |
| --- | --- | --- |
| train | 4/08–4/21 常规日志 | 训练 |
| valid | 4/22–4/28 常规日志 | 早停、调参 |
| test | 4/29–5/08 常规日志 | 报告"有偏"指标 |
| test-random | 4/22–5/08 随机曝光日志（43k 条） | 报告"无偏"指标 |

所有特征只能用样本时间戳之前的数据算（滚动统计、历史序列）。`video_features_statistic` 是月均值，默认排除。

**指标**：

| 指标 | 定义 | 为什么看 |
| --- | --- | --- |
| **GAUC** | 按用户分别算 AUC，再按该用户曝光数加权平均 | 工业排序的主指标；AUC 会被"用户之间的差异"虚高，GAUC 只衡量同一用户内的排序能力 |
| AUC / LogLoss | 全局 | 与论文对照；LogLoss 反映概率质量 |
| 校准 | 预测均值 / 实际率，分桶 ECE | 广告出价和多目标融合都依赖校准概率 |
| 无偏 GAUC | 同上，但在 test-random 上算 | 常规日志上的分数受推荐系统自身曝光偏差影响，随机集才是"真实偏好" |
| 多目标 | 每个目标各自 GAUC，再按业务权重合成一个分 | 对应快手/抖音的多目标排序 |
| Recall@K / NDCG@K | 序列模型做下一视频预测时用，候选池为该时段有曝光的视频 | 生成式/召回阶段的指标 |

主指标是 **is_click 的 GAUC** 和 **long_view 的 GAUC**，每个实验同时报 test 与 test-random 两列。

## 5. 五天计划

每天假设 4–6 小时。前三天是核心，第四、五天是加分项。

### Day 1：数据、评估框架、两个基线

- csv → parquet，EDA 脚本：每日曝光量、各反馈率（click / like / long_view / hate）、tab 分布、用户活跃度分布、视频长尾（出现次数直方图）、**常规 vs 随机曝光的点击率差异**（曝光偏差的直接证据）。
- 实现切分与指标模块（含单元测试：GAUC 手算小例子、校准）。
- 基线 1：全局点击率 / 按 tab 的点击率 / 视频与作者的滚动点击率（只用过去）。
- 基线 2：LightGBM，特征 = 用户属性 + 视频基础属性 + 上下文（tab、小时、星期）+ 滚动统计（用户近 1/7 天曝光数与点击率、视频/作者近 1/7 天曝光数与点击率、用户对该作者的历史交互）。
- 产出：`docs/EXPERIMENT_LOG.md` 第一张表，含 test / test-random 两列。

要回答的问题：随机曝光下的点击率比常规低多少？GBDT 在无偏集上掉多少？哪些特征最重要？

### Day 2：深度 CTR 模型

- 特征管道输出张量：类别特征（user_id、video_id 做 hash 到 100 万桶或直接 437 万、author_id、tab、hour、视频类目/标签）、数值特征（时长、滚动统计做 log1p）。
- 模型：Embedding + MLP → DeepFM → DCN-v2。batch 4096，11.7M 行约 2,900 步/epoch，3060 上 1–3 分钟一个 epoch。
- 实验：(a) 与 LightGBM 对比；(b) 去掉 video_id embedding 的消融（437 万视频、大多只出现几次，id 记忆 vs 泛化）；(c) embedding 维度 8/16/32；(d) 观察"one-epoch 现象"（第二个 epoch 过拟合）。

要回答的问题：特征交叉比 GBDT 强在哪？id embedding 对无偏集是帮助还是伤害？

### Day 3：用户行为序列（DIN）

- 构建"样本时刻之前"的用户序列索引（按 2 节的设计，不物化）。
- 模型：均值池化序列 → DIN（target attention）→ 可选 GRU 池化。序列元素 = (video_id, author_id, 类目, 反馈类型)。
- 实验：历史长度 N ∈ {10, 50, 200}；历史只用正反馈（click/long_view）vs 全部曝光；按用户活跃度分桶看 GAUC 提升。

要回答的问题：target attention 比池化多多少？长序列的边际收益在哪里饱和？

### Day 4：多目标排序

- 目标：is_click、long_view、is_like（稀疏）、is_follow（更稀疏）。
- 模型：单任务 × 4 → shared-bottom → MMoE → PLE；ESMM 式条件概率（like | click）。
- 融合：score = w·p 的加权和，用 test-random 上的 Recall@K / 加权收益选 w。
- 实验：多任务是否伤害主任务（跷跷板效应）、稀疏目标受益多少。

### Day 5：无偏评估、去偏、写总结

- 把 Day 1–4 的全部模型在 test-random 上重新评估，画"有偏分数 vs 无偏分数"散点图，分析排名是否变化。
- 流行度偏差分析：模型 top 预测的视频流行度 vs 随机集中用户真实喜欢的视频流行度。
- 去偏方法任选其一：IPS 加权（用视频曝光频率估计倾向性）、在随机集上微调、或加 position/tab bias tower。
- 写 `docs/WRITEUP.zh-CN.md`（可直接改成博客或简历项目描述）：问题定义、数据、协议、结果表、三个最重要的发现、失败的尝试。

### 之后（通向生成式推荐）

- SASRec / HSTU 风格的 Transformer 在每个用户 1 万条的长序列上训练：(a) 作为序列编码器替换 DIN 的 attention，比较 GAUC；(b) 作为下一视频预测（sampled softmax，候选池为同期曝光视频），用 Recall@K / NDCG@K 评估。
- 这一步把"判别式排序"和"生成式序列模型"放在同一数据、同一指标下对比，正是 HSTU 论文的论证方式；之后再换到 Yambda / TencentGR 做大规模版本。
- 相关论文（召回 / 粗排 / 精排 / 重排 / 混排 / 生成式）的阅读清单：[PAPERS](PAPERS.zh-CN.md)。

## 6. 简历上怎么写（预期产出）

- 在真实短视频曝光日志（1,171 万曝光、437 万视频）上搭建工业式排序流水线：时间切分、无泄漏滚动特征、GAUC/校准评估。
- 复现并对比 LightGBM、DeepFM、DCN-v2、DIN、MMoE/PLE，报告有偏与**随机曝光无偏**两套指标，量化曝光偏差对模型选择的影响。
- 长序列建模与多目标融合的消融结论；去偏方法的效果。
- 全部实验可一键复现（配置文件 + 运行归档 + 实验日志）。

## 7. 风险与对策

| 风险 | 对策 |
| --- | --- |
| 内存不够（当前空闲仅 1.7 GB） | 训练前关闭浏览器/IDE 多余进程；parquet 压 dtype；序列不物化；必要时抽 50% 曝光开发 |
| 437 万视频 id 过稀疏，id embedding 学不到东西 | 用 author_id、类目、标签等泛化特征为主，id 只做消融；或 hash 到 100 万桶 |
| 随机集只有 43k 条、7,388 个视频，指标方差大 | 报告 bootstrap 置信区间；只对 ≥0.005 的差异下结论 |
| `video_features_statistic` 泄漏 | 主线不用；用时单独标注 |
| 只有 1,000 个用户，用户侧泛化结论有限 | 结论聚焦在"同一用户内排序"（GAUC），不做用户冷启动 |

## 8. 范围与算力决定（2026-10-14）

**只做精排这一段，不做独立的召回与重排。** 理由见 [EDA §8](EDA.zh-CN.md) 与 [BASELINE §4](BASELINE.zh-CN.md)：

- 日志每行是一次真实曝光，负样本是"曝光未点击"，这正是精排的训练数据；随机曝光子集也只对精排的无偏评估有意义。
- 召回：没有全库负样本，437 万视频 65% 只出现一次，全库 next-item 指标会低到无法解释；随机集只覆盖 7.4k 个池内视频，评不了召回。只在 Day 5 之后用 SASRec / HSTU 做"同期曝光池内的下一视频预测"，作为通向生成式推荐的一步。
- 重排：日志没有位置信息，同一请求内 9–20 条曝光顺序不可恢复，PRM / DLCM 一类模型训不了也评不了。请求内 pairwise / listwise 损失在精排里做（Day 3）。
- 多目标融合（Day 4）承担工业里"融合"这一步。

**算力：1K 全部在本机跑，Kaggle 只用于 27K 和峰值内存超过 8 GB 的任务。** 本机 20 线程的 LightGBM 比 Kaggle 的 4 vCPU 快数倍，RTX 3060 12 GB 与 Kaggle 的 T4/P100 同档；代价是内存紧（开发环境本身占约 7.5 GB），所以管道按峰值 ≤4 GB 设计：polars lazy + streaming sink、float32、紧凑 dtype、序列不物化。训练前关掉 Edge WebView、Parsec、有道词典等约 1.4 GB 的进程。
