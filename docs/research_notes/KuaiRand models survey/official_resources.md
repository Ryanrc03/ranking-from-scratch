# KuaiRand 官方资源与作者系（KuaiSim / EasyRL4Rec / DORL / CIRS）的模型与评估调研

> 调研日期：2026-10-14。范围仅限 KuaiRand 家族（KuaiRand-27K / -1K / -Pure），KuaiRec 只在与之区分时提及。
> 凡标注「本地校验」的条目，是在本项目 `data/raw/data/*_1k.csv`（KuaiRand-1K 官方 CSV）上用 polars 直接计算得到的，不是网络来源。
> 凡标注「未验证」的条目，是没有找到一手来源或来源之间互相矛盾。

## 关键问题 0：KuaiRand 的版本、文件、字段与标签定义（官方口径）

### Takeaway
官方（论文 + kuairand.com + GitHub README + tarball 内 README）给出的信息完全一致：三个版本（27K / 1K / Pure）、三份日志（standard 4/08–4/21、standard 4/22–5/08、random 4/22–5/08）、12 种反馈信号；`is_click` 在单列 UI 下其实是 *valid_play*（播放 ≥7s 或播完），`long_view` 是播放 ≥18s 或播完。官方没有发布任何 loader 以外的代码，`load_data_1k.py` 只是 `pd.read_csv(nrows=10000)` 的演示脚本。

### Cited Findings
- 论文：Gao, Li, Zhang, Chen, Li, Lei, Jiang, He, "KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos", CIKM '22 Resource Paper, pp. 3953–3957, DOI 10.1145/3511808.3557624, arXiv 2208.08696（v1 2022-08-18，v2 2022-08-23）— [arXiv abs](https://arxiv.org/abs/2208.08696); [kuairand.com](https://kuairand.com/)
- 统计表（三处来源一致）：27K 15 policies 27,285 users / 32,038,725 items / 322,278,385 interactions；27K random 27,285 / 7,583 / 1,186,059；1K 15 policies 1,000 / 4,369,953 / 11,713,045；1K random 1,000 / 7,388 / 43,028；Pure 15 policies 27,285 / 7,551 / 1,436,609；Pure random 27,285 / 7,583 / 1,186,059；均为 30 个用户特征、62 个物品特征、12 个反馈信号、带时间戳 — [kuairand.com](https://kuairand.com/); [GitHub README](https://github.com/chongminggao/KuaiRand); [ar5iv 全文 Table 1](https://ar5iv.labs.arxiv.org/html/2208.08696)
- 体积：27K = 23GB logs + 23GB features（压缩 9.21GB，解压 46GB）；1K = 829MB logs + 3.5GB features（压缩 1GB，解压 4.3GB）；Pure = 184MB logs + 10MB features（压缩 45.2MB，解压 194MB）— [本地 tarball README](D:/sideProjects/kuairank/data/raw/README.md); [kuairand.com](https://kuairand.com/)
- 随机曝光的采集机制（论文原文）：每次下发推荐列表时以一个固定概率（具体数值未公开）决定是否插入随机项；若插入，则把列表中一个视频替换为从 7,583 个候选视频中均匀采样的一个；采集期 2022-04-22 至 2022-05-08（两周），另附同一批用户 2022-04-08 至 04-21 的无干预历史日志；曝光随机视频少于 10 次的用户被删除，剩 27,285 用户；7,583 个候选视频每个至少被插入一次，共 1,186,059 次随机干预 — [ar5iv 全文](https://ar5iv.labs.arxiv.org/html/2208.08696); [KuaiSim 附录 A.1 的复述](https://papers.neurips.cc/paper_files/paper/2023/file/8c7f8f98f9a8f5650922dd4545254f28-Supplemental-Datasets_and_Benchmarks.pdf)
- 「约 0.37% 的交互被替换为随机视频」这一数字出现在官网和 README，但 ar5iv 抓取到的论文正文里没有这个数字 — [kuairand.com](https://kuairand.com/); [GitHub README](https://github.com/chongminggao/KuaiRand); 未在 [ar5iv 全文](https://ar5iv.labs.arxiv.org/html/2208.08696) 中找到
- 15 个 policy = 15 个场景各自的推荐策略（不同 UI、桌面网页、微信小程序等），对应日志字段 `tab ∈ [0,14]`；官方只说 tab 表示「推荐页或 App 主页等场景」，没有给值到场景的映射 — [ar5iv 全文](https://ar5iv.labs.arxiv.org/html/2208.08696); [本地 tarball README](D:/sideProjects/kuairank/data/raw/README.md)
- `is_click` 官方定义：双列 UI 下表示点击；单列 UI 下表示 *valid_play*：`play_duration >= video_duration if video_duration <= 7s, else play_duration > 7s` — [本地 tarball README](D:/sideProjects/kuairank/data/raw/README.md); [GitHub README](https://github.com/chongminggao/KuaiRand)
- `long_view` 官方定义：`play_duration >= video_duration if video_duration <= 18s, else play_duration >= 18s` — [本地 tarball README](D:/sideProjects/kuairank/data/raw/README.md)
- 日志其余字段：`user_id, video_id, date(YYYYMMDD), hourmin, time_ms, is_like, is_follow, is_comment, is_forward, is_hate, play_time_ms, duration_ms, profile_stay_time, comment_stay_time, is_profile_enter, is_rand, tab` — [本地 tarball README](D:/sideProjects/kuairank/data/raw/README.md)
- 用户特征：`user_active_degree ∈ {high_active, full_active, middle_active, UNKNOWN}`（官方文档只列这 4 个）、`is_lowactive_period, is_live_streamer, is_video_author, follow/fans/friend_user_num(+_range), register_days(+_range), onehot_feat0..17`（加密类别特征，取值范围已给出，如 onehot_feat3 ∈ {0..1470}）— [本地 tarball README](D:/sideProjects/kuairank/data/raw/README.md)
- 视频基础特征：`author_id, video_type(NORMAL/AD), upload_dt, upload_type, visible_status, video_duration, server_width/height, music_id, music_type, tag(逗号分隔类别列表)` — [本地 tarball README](D:/sideProjects/kuairank/data/raw/README.md)
- `video_features_statistic.csv` 是「整个一月（4/08–5/08）内每天、每场景的平均统计」（show_cnt, play_cnt, valid_play_cnt, long_time_play_cnt, like_cnt, …），即按整月聚合，不分日期 — [本地 tarball README](D:/sideProjects/kuairank/data/raw/README.md)
- 官方 loader `load_data_1k.py` 内容仅是 `pd.read_csv(..., nrows=10000)` 读 6 个 CSV 并 print，没有任何预处理或 split 逻辑 — [本地 load_data_1k.py](D:/sideProjects/kuairank/data/raw/load_data_1k.py)
- 版本选择建议（官方）：需要严格序列日志（OPE、RL、长序列）用 27K/1K；不需要序列或可接受不完整序列（CF 去偏、多任务）或模型只能跑小数据用 Pure — [kuairand.com](https://kuairand.com/)
- 下载：Zenodo record 10439422；中科大镜像 rec.ustc.edu.cn/share/7f5a44c0-...；旧 README 还给出 chongming.myds.me:61364 的 wget 地址与 Google Drive；MD5：Pure 0820331067a3784d9691136f772b35a7，1K 6b0b9c8222d67fcd4c676218edca3f1f，27K 3e3c799a24e2d23a4d2c757fbf9adf59 — [kuairand.com](https://kuairand.com/); [Zenodo](https://zenodo.org/records/10439422)
- 2026-01-06 新增补充文件（Zenodo 18159199，按 `final_video_id` 关联）：`kuairand_video_captions.csv`（caption, show_cover_text, duration）和 `kuairand_video_categories.csv`（最多四级层次类别 + 概率；缺失层级的 ID 为 -124、名称为 "UNKNOWN"）— [kuairand.com](https://kuairand.com/); [Zenodo 18159199](https://zenodo.org/records/18159199)
- 许可证 CC BY-SA 4.0 — [GitHub README](https://github.com/chongminggao/KuaiRand)
- 本地校验：`log_random_4_22_to_5_08_1k.csv` = 43,028 行 / 1,000 用户 / 7,388 视频 / 日期 20220422–20220508；`log_standard_4_08_to_4_21_1k.csv` = 5,055,984 行；`log_standard_4_22_to_5_08_1k.csv` = 6,657,061 行；两者之和 11,713,045 与官方「1K 15 policies」数字完全一致 — [本地校验（probe.py 对 data/raw/data）](D:/sideProjects/kuairank/data/raw/data/)

### Inferences
- 「KuaiRand-1K 15 policies = 11,713,045」就是两份 standard 日志的行数之和，不包含 log_random；也就是说官方统计里 random 子集是独立计数的，不是 standard 的子集（本地校验也证实二者无重叠，见关键问题 4）。
- `is_click` 在单列 UI 下的语义（valid_play ≥7s）与 `long_view`（≥18s）是同一个连续量 `play_time_ms` 的两个阈值，因此两者高度相关（KuaiSim 附录关联矩阵中 click–long_view 条件频率 0.9959/0.7190）。把它们作为两个「不同任务」做多任务学习时要意识到这一点。
- `video_features_statistic` 是整月平均，对任何按 `time_ms` 严格切分的方案都是未来信息泄漏，本项目 CLAUDE.md 把它排除在主线之外是正确的。

### Gaps
- 随机插入的固定概率值论文明确说「隐藏」，无法得知每次请求被干预的概率。
- `tab` 值到 15 个场景的官方映射不存在（见关键问题 4）。
- `onehot_feat*` 的语义被加密，无官方解释。

## 关键问题 1：KuaiRand 论文本身与官方站点报告了哪些 baseline 模型、指标和数字？

### Takeaway
没有。CIKM'22 资源论文（5 页）只有数据集描述、与其他随机曝光数据集的对比和「潜在研究方向」，没有任何实验、baseline、指标或结果表；kuairand.com 和 GitHub README 也没有 leaderboard 或 baseline 结果。作者系唯一公布的「在 KuaiRand 上的预测精度数字」是 KuaiSim 论文里各模拟器响应模型对 click 信号的 AUC（KuaiSim 0.7234）。

### Cited Findings
- 论文全文没有 experiments 节、没有模型、没有指标、没有结果表、没有 train/test split 描述；第 4 节「Potential Research Directions」只列出 debiasing、off-policy evaluation、interactive recommendation、long sequential behavior modeling、multi-task learning 五个方向，并引用 DIN、DIEN 等作为相关工作而非在 KuaiRand 上运行 — [ar5iv 全文](https://ar5iv.labs.arxiv.org/html/2208.08696)
- 论文与其他数据集对比的论据：Yahoo!R3 只有 54,000 条随机策略评分、无时间戳、无特征；Coat 4,640 条随机评分、无时间戳；Open Bandit 约 2.69M 随机点击但只有 80 个物品且去掉了 user ID；Yahoo!R6A/B 无 user ID；KuaiRec 是「fully-observed」但「inevitably biased towards popular items due to its extremely high density」 — [ar5iv 全文](https://ar5iv.labs.arxiv.org/html/2208.08696)
- kuairand.com：「Leaderboards and Baselines: None are listed on the page」 — [kuairand.com](https://kuairand.com/)
- GitHub README：无 baseline 结果；仓库 51 次提交、3–4 个 issue、无 release — [GitHub README](https://github.com/chongminggao/KuaiRand)
- 作者系唯一的预测精度数字（KuaiSim 论文 Table 6，在 KuaiRand-Pure 上用各模拟器的用户响应模型预测 click 的 AUC，并用 DDPG 训练 agent 后的 whole-session 指标）：RL4RS depth 14.39±0.02 / avg reward 0.640±0.015 / total reward 9.235±0.122 / AUC 0.6929±0.0019；RecoGym 13.55 / 0.535 / 7.194 / 0.6729；RecSim 14.05 / 0.588 / 9.347 / 0.6842；VirtualTaobao 14.45 / 0.646 / 9.570 / 0.6866；KuaiSim 14.86* / 0.679* / 10.081* / 0.7234*（* 为 two-sided t-test p<0.05）— [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2)
- 第三方（非作者）在 KuaiRand-1K 上的指标：一篇 2025 跨域序列推荐论文用 music_type 作为域、报 NDCG/Recall；一篇 2026 可解释性 benchmark 用 KuaiRand-1k 做 long_view 二分类、下采样到 100 个用户、报 AUC-ROC；一篇 2023 EBR 论文报 SASRec+ 相对 SASRec 在 KuaiRand 上提升 42.7%（检索指标）。均未报 GAUC，也没有 DIN 结果 — [WebSearch 结果](https://arxiv.org/pdf/2505.21811); [arXiv 2609.27201](https://arxiv.org/pdf/2609.27201); [arXiv 2302.02657](https://arxiv.org/pdf/2302.02657)

### Inferences
- 本项目的 GBDT → DIN → 序列 → 多任务的 GAUC(is_click)/GAUC(long_view) 结果没有任何「官方数字」可以直接对标；写报告时只能和自己的基线比，或和 KuaiSim Table 6 的 click-AUC 0.67–0.72（KuaiRand-Pure、50-core 过滤、8:2 随机切分）做量级上的、带大量限定条件的参考。
- 作者本人对 KuaiRand 的使用全部是 RL/交互式推荐范式（累计奖励、轨迹长度），不是 CTR 排序范式；因此「作者推荐的 ranking baseline」这个问题没有答案。

### Gaps
- 未查到 Papers with Code（已停运）或 Semantic Scholar 上的 KuaiRand 数据集页是否有 leaderboard；未验证。
- 没有任何作者系来源给出 GAUC、NDCG@K、Recall@K 等排序指标数字。

## 关键问题 2：作者如何建议用 log_random 做无偏评估？有无官方 protocol？

### Takeaway
论文只说随机日志「enable unbiased offline evaluation」并引用 Yang et al. 2018 / Saito et al. 2020，没有给 split 或协议。作者自己代码中的事实标准（DORL / EasyRL4Rec，均用 KuaiRand-Pure）是：训练 = `log_standard_4_08_to_4_21_pure.csv`，测试 = `log_random_4_22_to_5_08_pure.csv`，奖励 = `is_click`，并用在测试集上训练的 MF 把 27,285×7,583 的随机曝光矩阵补全为「伪全观测」矩阵做 RL 环境。KuaiSim 则对 KuaiRand-Pure 做 50-core 过滤后 8:2 切分，不单独使用 log_random。

### Cited Findings
- 论文原文只说明随机日志支持无偏离线评估并引用 Yang et al. (2018) 与 Saito et al. (2020)，「doesn't say how KuaiRand is split for that purpose」，也没有 time split 或 leave-one-out 的描述 — [ar5iv 全文](https://ar5iv.labs.arxiv.org/html/2208.08696)
- DORL 论文（SIGIR'23）：「KuaiRand-Pure is a video dataset that inserted 1,186,059 random recommendations involving 7,583 items into 27,285 users' standard recommendation streams. These randomly exposed data can reflect users' unbiased preferences, from which we can complete the matrix to emulate the fully-observed matrix in KuaiRec. … We use the 'is_click' signal to indicate users' ground-truth interest, i.e., as the online reward.」；Table 1：KuaiRand Train 27,285 users / 7,551 items / 1,436,609 interactions / 46 categories；Test 27,285 / 7,583 / 1,186,059 / 46 — [DORL arXiv PDF](https://arxiv.org/pdf/2307.04571)
- DORL 官方预处理脚本 `preprocessing_kuairand.py`：读 `environments/KuaiRand_Pure/data/log_standard_4_08_to_4_21_pure.csv` 作 `df_train`，读 `log_random_4_22_to_5_08_pure.csv` 作 `df_val`（实际存为 `test_processed.csv`）；计算 `watch_ratio = play_time_ms / duration_ms`，`inf → 1`；`duration_normed`、`watch_ratio_normed` 按 `--method gaussian`（默认）或 `maxmin` 在 train+test 合并上做逐视频标准化，gaussian 分支对 train 的 `watch_ratio_normed > 10` 截断为 10，NaN → 0；不做任何过滤，不处理 tag；输出 `train_processed.csv` / `test_processed.csv` — [raw preprocessing_kuairand.py](https://raw.githubusercontent.com/chongminggao/DORL-codes/main/preprocessing_kuairand.py)
- EasyRL4Rec 论文（SIGIR'24）Table 2：KuaiRand Train 26,210 users / 7,538 items / 1141.6k interactions；Test 27,285 / 7,583 / 1186.1k；离线评估「we employ an MF model trained on the test set to predict the rating/reward of vacant user-item pairs」 — [EasyRL4Rec arXiv HTML](https://arxiv.org/html/2402.15164)
- EasyRL4Rec 代码 `KuaiRandData.py`：读 `data/KuaiRand_Pure/data_raw/train_processed.csv` 与 `test_processed.csv`、`user_features_pure.csv`、`video_features_basic_pure.csv`；ground-truth 矩阵来自 `MF_results_GT/kuairand_{is_click,is_like,long_view,watchratio}.csv`，`load_mat` 断言 `num_user == 27285`、`num_item == 7583`；代码注释「hard coded! Because there are 7583 items in the test data while there are 7538 items in the training data」；`get_df` 使用列 `user_id, item_id, time_ms, is_like, is_click, long_view, duration_normed, watch_ratio_normed` 并按 `["user_id","time_ms"]` 排序；`tab`、`is_rand` 未被使用 — [raw KuaiRandData.py](https://raw.githubusercontent.com/chongminggao/EasyRL4Rec/main/src/core/envs/KuaiRand_Pure/KuaiRandData.py)
- EasyRL4Rec 代码 `KuaiRandEnv.py`：`yname` 默认 `"is_click"`；退出机制默认 `num_leave_compute=5, leave_threshold=1, max_turn=100`，窗口内（最近 5 个 action）候选物品的任一类别出现次数 `> leave_threshold` 即退出 — [raw KuaiRandEnv.py](https://raw.githubusercontent.com/chongminggao/EasyRL4Rec/main/src/core/envs/KuaiRand_Pure/KuaiRandEnv.py)
- DORL 评估设定：退出参数 M=0、N=4（最近 N 轮内同类别超过 M 个即终止）、最大轮数 30、每 epoch 评估 100 条轨迹、200 epochs 取平均；同一物品在一条轨迹内不会被推荐两次 — [DORL arXiv PDF](https://arxiv.org/pdf/2307.04571)
- KuaiSim：「We specifically choose the KuaiRand-Pure version」；50-core 过滤（出现 <50 次的视频删除）；按天切 session；「We divide the dataset as training set and test set with a ratio of 8:2」；结果 Table 2：KuaiRand-Pure 27,077 users / 7,551 items / 1,436,609 interactions / 246,738 sessions / density 0.70% — [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2); [NeurIPS 补充材料](https://papers.neurips.cc/paper_files/paper/2023/file/8c7f8f98f9a8f5650922dd4545254f28-Supplemental-Datasets_and_Benchmarks.pdf)
- 本地校验：`log_random_4_22_to_5_08_1k.csv` 中 `is_rand` 全为 1；两份 standard 日志中 `is_rand` 之和为 0；以 `(user_id, video_id, time_ms)` 做内连接，log_random 的 43,028 行在 `log_standard_4_22_to_5_08_1k.csv` 中的命中数为 0 — [本地校验（probe.py）](D:/sideProjects/kuairank/data/raw/data/)

### Inferences
- 作者系「标准 → 随机」的切分天然是时间切分（standard 4/08–4/21 在前，random 4/22–5/08 在后），与本项目 PLAN §4 的 time split 思路一致；但作者只用 Pure 且只把 random 当测试，没有像本项目那样再保留一份 standard 测试集做 test / test-random 并列对比。
- DORL（1,436,609）和 EasyRL4Rec（1141.6k）对「同一个」KuaiRand-Pure 训练集给出不同行数：1141.6k 更像只用 `log_standard_4_08_to_4_21_pure.csv`（预处理脚本就是这样），1,436,609 是两份 standard 日志之和（官方表）。两篇论文的 Table 可能分别引用了不同口径，使用时要注明。
- random 子集与 standard 子集完全无重叠且 standard 中 `is_rand≡0`，所以本项目的「test（standard 4/29–5/08）」和「test-random（log_random）」是两个不相交的曝光集合，不需要去重，但也意味着两者的 tab/UI 组成不同（见关键问题 4 的 tab 分布）。
- 作者用 MF 在 random 日志上补全矩阵作为 RL 环境 ground truth，这是 RL 范式特有的做法；对 CTR 排序的 GAUC 评估，直接在 log_random 原始曝光上算即可，不需要补全。

### Gaps
- 未找到作者对 27K / 1K 版本的任何评估协议（作者代码全部用 Pure）。
- `MF_results_GT` 的生成脚本未查看（EasyRL4Rec 论文只说「MF trained on the test set」），具体 MF 超参与是否过滤未验证。

## 关键问题 3：KuaiSim / EasyRL4Rec / DORL / CIRS 在 KuaiRand 上实现了什么（模型、标签、序列长度、预处理）？

### Takeaway
三个作者系仓库都用 **KuaiRand-Pure**，不是 1K（任务书里「KuaiSim on KuaiRand-1K」的说法与来源不符）；它们实现的都是 RL agent（DDPG/TD3/A2C/HAC/CEM/RLUR；BCQ/CQL/CRR/SQN/MBPO/MOPO/IPS/DORL；DQN/C51/PG/PPO）加序列状态编码器（Average/GRU/Caser/SASRec/NextItNet）和 DeepFM/Transformer 用户模型，评估指标是累计奖励、轨迹长度、深度、覆盖率、ILD、留存天数等，而不是 CTR 排序指标。CIRS 完全不用 KuaiRand（用 KuaiRec + VirtualTaobao）。

### Cited Findings

#### KuaiSim（Zhao, Liu, Cai, Zhao, Liu, Zheng, Jiang, Gai；arXiv 2309.12645；NeurIPS 2023 Datasets & Benchmarks）
- 仓库在 `Applied-Machine-Learning-Lab/KuaiSim`（内部名 KRLBenchmark，Apache-2.0），`chongminggao/KuaiSim` 不存在（404）；数据文件夹名 `kuairand-Pure`；预处理 notebook 路径 README 写 `preprocess/KuaiRandDataset.ipynb`、补充材料写 `code/preprocess/KuaiRandDataset.ipynb`，两条路径经 GitHub 页面和 API 都返回 404 — [KuaiSim GitHub](https://github.com/Applied-Machine-Learning-Lab/KuaiSim); [NeurIPS 补充材料](https://papers.neurips.cc/paper_files/paper/2023/file/8c7f8f98f9a8f5650922dd4545254f28-Supplemental-Datasets_and_Benchmarks.pdf)
- 论文元信息：arXiv v1 2023-09-22、v2 2023-10-19；补充材料托管在 papers.neurips.cc 2023 Datasets_and_Benchmarks 目录下，佐证其为 NeurIPS 2023 D&B track 论文 — [arXiv abs](https://arxiv.org/abs/2309.12645); [NeurIPS 补充材料](https://papers.neurips.cc/paper_files/paper/2023/file/8c7f8f98f9a8f5650922dd4545254f28-Supplemental-Datasets_and_Benchmarks.pdf)
- 数据版本与标签：KuaiRand-Pure；12 个信号中选 6 个正向（click, view time[=long_view], like, comment, follow, forward）+ 2 个负向（hate, leave），其余「occur infrequently」被排除；原始交互字段 `session_id, request_id, user_id, video_id, date, time, is_click, is_like, is_comment, is_forward, is_follow, is_hate, long_view` — [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2); [KuaiSim GitHub](https://github.com/Applied-Machine-Learning-Lab/KuaiSim)
- 预处理：50-core 过滤（视频出现 <50 次删除）；每天一个 session；记录格式 (user features, user history, exposed items, user feedback, timestamp)；8:2 train/test；用户特征只取 `user_active_degree, is_live_streamer, is_video_author, follow/fans/friend_user_num_range, register_days_range` + onehot_feat 中的 [0, 1, 6, 9, 10, 11]；物品特征 `video_type, upload_type, music_type, log_duration, tag` — [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2); [NeurIPS 补充材料](https://papers.neurips.cc/paper_files/paper/2023/file/8c7f8f98f9a8f5650922dd4545254f28-Supplemental-Datasets_and_Benchmarks.pdf); [KuaiSim GitHub](https://github.com/Applied-Machine-Learning-Lab/KuaiSim)
- 用户即时响应模型（UIRM，Algorithm 1）：`h_t ← Transformer(U, H_{:t-1})`；`s_t ← h_t ⊕ U`；行为注意力 `w_t ← DNN(s_t)`；`p(y|s_t) ← w_t ⊙ A_t − ρ·item_correlation(A_t)`；各行为 BCE 逐点训练；Transformer/DNN 2 层、2 头、dropout 0.2、embedding ∈ {32, 64, 128}；即时奖励权重：所有正向信号 +1、hate −1，故 KuaiRand 上 r ∈ [−1, 6]（ML-1m 上 [−1, 2]）— [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2); [NeurIPS 补充材料](https://papers.neurips.cc/paper_files/paper/2023/file/8c7f8f98f9a8f5650922dd4545254f28-Supplemental-Datasets_and_Benchmarks.pdf)
- 离开模型：temper 初始 = max time step ∈ {5,10,15,20,25,30}，每步减去即时奖励（decrease rate 1），temper ≤ 阈值 1 即离开；留存模型：`p_ret = b_u + λ1·r_t + λ2·b`，λ1=0.5、λ2=0.75，返回天数 ~ Geometric(p_ret)，截断到 D=10 天 — [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2); [NeurIPS 补充材料](https://papers.neurips.cc/paper_files/paper/2023/file/8c7f8f98f9a8f5650922dd4545254f28-Supplemental-Datasets_and_Benchmarks.pdf)
- 三个任务与 baseline：request-level list-wise：CF、ListCVAE、PRM；whole-session：A2C、SA2C、DDPG、TD3、HAC；cross-session retention：CEM、TD3（以 return time 为奖励）、RLUR — [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2)
- 指标定义：L-reward（列表内 item 即时奖励均值，报 avg 与 max）、Coverage（mini-batch 内曝光去重物品数）、ILD（基于 item embedding 的列表内差异）；whole-session：Total reward（每 session 即时奖励之和的均值）、Average reward（每 request 均值）、Depth（离开前交互数）；cross-session：Return day（↓）、User retention（↑，再次访问比例）；主表为 5 次运行均值±标准差（附录 B 却写「average of three replicate experiments」，两处不一致）— [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2); [NeurIPS 补充材料](https://papers.neurips.cc/paper_files/paper/2023/file/8c7f8f98f9a8f5650922dd4545254f28-Supplemental-Datasets_and_Benchmarks.pdf)
- Table 3（request-level，KuaiRand-Pure，avg L-reward / max L-reward / Coverage / ILD）：CF 2.253±0.024 / 4.039±0.001 / 100.969±7.193 / 0.543±0.007；ListCVAE 2.075±0.039 / 4.042±0.001 / 446.100±15.648 / 0.565±0.004；PRM 2.174±0.017 / 3.811±0.003 / 27.520±3.210 / 0.538±0.004 — [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2)
- Table 4（whole-session，KuaiRand-Pure，Depth / Avg reward / Total reward / Coverage / ILD）：TD3 14.63±0.03 / 0.6476±0.0028 / 9.4326±0.0756 / 24.20±2.55 / 0.9864±0.0004；A2C 14.02±0.02 / 0.5950±0.0019 / 8.3905±0.1026 / 27.41±1.08 / 0.9870±0.0002；SA2C 14.34±0.02 / 0.6251±0.0014 / 8.9547±0.0241 / 27.14±2.01 / 0.9872±0.0002；DDPG 14.89±0.04 / 0.6841±0.0013 / 10.0873±0.0571 / 20.95±3.27 / 0.9850±0.0006；HAC 14.98±0.03 / 0.6895±0.0017 / 10.1742±0.0634 / 35.70±1.22 / 0.9874±0.0004 — [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2)
- Table 5（cross-session，Return day ↓ / User retention ↑）：CEM 3.573±0.012 / 0.572±0.002；TD3 3.556±0.010 / 0.581±0.001；RLUR 3.481±0.010 / 0.607±0.002 — [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2)
- Table 7（whole-session，ML-1m）：TD3 13.50 / 0.5388 / 7.4035 / 44.18 / 0.9866；A2C 13.55 / 0.5468 / 7.4487 / 27.31 / 0.9870；DDPG 13.64 / 0.5476 / 7.5333 / 61.03 / 0.9871；HAC 13.70 / 0.5482 / 7.5791 / 29.85 / 0.9872 — [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2)
- 参数敏感性：TD3 的 max time step ∈ {5..30} 中 20 最优；slate size ∈ {5..30} 中 20 最优 — [KuaiSim arXiv PDF v2](https://arxiv.org/pdf/2309.12645v2)
- 附录 A.2 七种反馈的关联矩阵（行给定、列条件频率）：给定 is_click 时 long_view=0.7190；给定 long_view 时 is_click=0.9959；给定 is_hate 时 is_click=0.4507、long_view=0.2465；给定 is_comment 时 is_click=0.9721、long_view=0.8832；forward 与其他正向信号关联最弱 — [NeurIPS 补充材料](https://papers.neurips.cc/paper_files/paper/2023/file/8c7f8f98f9a8f5650922dd4545254f28-Supplemental-Datasets_and_Benchmarks.pdf)
- 运行脚本：`train_multi_behavior_user_response.sh`（训练响应模型）、`generate_session_data.sh`（生成 session 数据，用 `KRMB_MODEL_KEY` 选响应模型）、`train_{model}_krpure_{requestlevel|wholesession|crosssession}.sh`、`train_ddpg_krpure_wholesession_{simulator}.sh`（对比其他模拟器）、`train_ddpg_krpure_wholesession_ml.sh`（ML-1M）；环境 Python 3.8、torch 2.0.0+、CUDA 11.8+；NVIDIA Tesla V100S — [KuaiSim GitHub](https://github.com/Applied-Machine-Learning-Lab/KuaiSim); [NeurIPS 补充材料](https://papers.neurips.cc/paper_files/paper/2023/file/8c7f8f98f9a8f5650922dd4545254f28-Supplemental-Datasets_and_Benchmarks.pdf)
- README 未列出 SAC、DQN、PPO、SlateQ、SASRec、GRU4Rec、DIN、CrossDQN、DT4Rec（任务书中猜测的这些模型在 KuaiSim 中没有出现）— [KuaiSim GitHub](https://github.com/Applied-Machine-Learning-Lab/KuaiSim)

#### EasyRL4Rec（Yu, Gao(通讯), Chen, Tang, Sun, Chen, Ma, Zhang；SIGIR '24，DOI 10.1145/3626772.3657868；arXiv 2402.15164，不是任务书写的 2402.17714）
- 数据集：Coat、MovieLens、YahooR3、KuaiRec、KuaiRand；环境 ID `CoatEnv-v0, Yahoo-v0, MovieLensEnv-v0, KuaiEnv-v0, KuaiRand-v0`；代码目录 `src/core/envs/KuaiRand_Pure/`；`data.tar.gz` 解压约 8.6GB — [EasyRL4Rec GitHub](https://github.com/chongminggao/EasyRL4Rec); [EasyRL4Rec 文档](https://yuyq18.github.io/EasyRL4Rec-doc)
- 策略：Batch RL：BCQ、CQL、CRR、SQN；off-policy：DQN、C51、DDPG、TD3；on-policy：PG、A2C、PPO；RS 专用：DORL（去偏 A2C）、Intrinsic；README 另列 MOPO、A2C-IPS；基于 Tianshou fork（`yuyq18/tianshou`），含连续动作→离散物品的映射；未提及 SAC、DiscreteBCQ — [EasyRL4Rec arXiv HTML](https://arxiv.org/html/2402.15164); [EasyRL4Rec GitHub](https://github.com/chongminggao/EasyRL4Rec)
- 状态编码器（StateTracker）：Average、GRU、Caser、SASRec、NextItNet — [EasyRL4Rec arXiv HTML](https://arxiv.org/html/2402.15164)
- 用户模型：DeepFM（文档列出 Ensemble、MMoE、Pairwise、Variance、Pairwise-Variance 变体；示例脚本含 DeepFM ensemble / IPS、LinUCB、epsilon-greedy）— [EasyRL4Rec GitHub](https://github.com/chongminggao/EasyRL4Rec); [EasyRL4Rec 文档](https://yuyq18.github.io/EasyRL4Rec-doc)
- 评估模式：FreeB（允许重复推荐 + 退出机制）、NX_0（禁止重复 + 退出机制）、NX_X（禁止重复、固定 X 轮无退出）；指标 `R_cumu = Σ_t r_t`、`R_avg`、`Length`，另有 MAE/MSE/RMSE、Recall/Precision/NDCG/HitRate/MAP/MRR、Coverage/Diversity/Novelty — [EasyRL4Rec arXiv HTML](https://arxiv.org/html/2402.15164)
- 论文结果表不含 KuaiRand（只有 Coat、MovieLens、KuaiRec）；KuaiRec 上 Table 4（R_cumu / R_avg / Length）：DQN 12.6543 / 0.7935 / 15.9480；A2C 25.2442 / 0.8437 / 29.9196；PPO 19.0767 / 0.6359 / 30.0000；DORL 22.5246 / 0.7533 / 29.9016；Table 5 batch RL：BCQ 4.34 / 0.83 / 5.24；CQL 5.28 / 1.03 / 5.12；CRR 8.57 / 0.87 / 9.83；SQN 6.82 / 0.77 / 8.92；Table 7 StateTracker 对 A2C 影响很小（GRU 最佳 R_cumu 19.1353）— [EasyRL4Rec arXiv HTML](https://arxiv.org/html/2402.15164)
- KuaiRand 环境用户特征处理：`is_userinfo=True` 时用 `user_active_degree, is_live_streamer, is_video_author, follow/fans/friend_user_num_range, register_days_range, onehot_feat0..17`，类别列 label-encode，`'UNKNOWN' → chr(0)`，缺失 one-hot 填 −124；物品特征 `feat0..feat2`（由 `tag` 经 `eval(f"[{x}]")` 展开、补 −1 后整体 +1）+ `duration_normed`（逐物品平均时长，缓存到 `video_duration_normed.csv`）— [raw KuaiRandData.py](https://raw.githubusercontent.com/chongminggao/EasyRL4Rec/main/src/core/envs/KuaiRand_Pure/KuaiRandData.py)

#### DORL（Gao, Huang, Chen 等；SIGIR '23，DOI 10.1145/3539618.3591636；arXiv 2307.04571）
- 仓库 `chongminggao/DORL-codes` 含四个环境 `CoatEnv-v0, Yahoo-v0, KuaiEnv-v0(KuaiRec), KuaiRand-v0`；解压约 12GB；先训练静态用户模型 DeepFM（`run_worldModel_ensemble.py` / `run_worldModel_IPS.py`，`pointneg` loss）再训练策略；KuaiRand 上 `lambda_variance 0.01, lambda_entropy 0.05` — [DORL GitHub](https://github.com/chongminggao/DORL-codes)
- 论文 §3 用 KuaiRand-27K（23GB、27,285 用户、322,278,385 交互、32,038,725 视频，2022-04-08 至 05-08）做 Matthew 效应实证：以 Day-1 Retention（今天看完后明天回访的概率）对 video-level / category-level repeat rate 作图，按用户日活跃度（0~20, 20~50, …, 2000~19793）分组后，repeat rate 越高 Day-1 Retention 越低；并指出「in KuaiRand, video-level overexposure rarely appears because … the same video will not be recommended twice」 — [DORL arXiv PDF](https://arxiv.org/pdf/2307.04571)
- Baseline：ε-greedy、UCB（DeepFM 骨干）；model-free offline RL：SQN、BCQ（discrete）、CQL、CRR；model-based：MBPO、IPS、MOPO、DORL（均用同一固定 DeepFM 用户模型）；λ1、λ2 在 {0.001,…,100} 网格搜索，KuaiRand 取 λ1=0.01、λ2=0.05 — [DORL arXiv PDF](https://arxiv.org/pdf/2307.04571)
- 指标：R_tra（轨迹累计奖励）、R_each（单轮奖励）、Length（轨迹长度）、MCD（majority category domination）— [DORL arXiv PDF](https://arxiv.org/pdf/2307.04571)
- Table 2 KuaiRand 列（R_tra / R_each / Length / MCD，200 epochs 平均）：UCB 1.651±0.152 / 0.372±0.028 / 4.431±0.212 / 0.789±0.024；ε-greedy 1.711±0.126 / 0.351±0.025 / 4.880±0.270 / 0.773±0.024；SQN 0.912±0.929 / 0.182±0.058 / 4.601±3.712 / 0.621±0.187；CRR 1.481±0.124 / 0.226±0.015 / 6.561±0.352 / 0.733±0.019；CQL 2.032±0.107 / 0.226±0.012 / 9.000±0.000 / 0.778±0.000；BCQ 0.852±0.052 / 0.425±0.016 / 2.005±0.071 / 0.998±0.024；MBPO 10.933±0.946 / 0.431±0.021 / 25.345±1.819 / 0.306±0.040；IPS 3.629±0.676 / 0.216±0.014 / 16.821±3.182 / 0.201±0.116；MOPO 10.934±0.963 / 0.437±0.019 / 25.002±1.891 / 0.343±0.029；DORL 11.850±1.036 / 0.428±0.022 / 27.609±2.121 / 0.296±0.036 — [DORL arXiv PDF](https://arxiv.org/pdf/2307.04571)
- RQ3：固定 M=10、改变窗口 N∈[1,10]，N>3 时 DORL 在 KuaiRand 上优于所有策略 — [DORL arXiv PDF](https://arxiv.org/pdf/2307.04571)

#### CIRS（Gao 等；TOIS 2023, vol. 42, no. 1, art. 14, DOI 10.1145/3594871）
- 仓库 `chongminggao/CIRS-codes` 的两个环境是 VirtualTaobao（修改版）和 KuaishouEnv（基于 KuaiRec 的 big matrix / fully-observed small matrix）；「KuaiRand: Not mentioned anywhere in the README」；用户模型脚本基于修改版 DeepCTR-Torch（含 `DeepFM-IPS-pairwise.py`），策略基于修改版 Tianshou，README 未给指标与数字 — [CIRS GitHub](https://github.com/chongminggao/CIRS-codes)
- KuaiRec 与 KuaiRand 的区别（作者原话）：KuaiRec 是 1,411 用户 × 3,327 视频的 fully-observed 矩阵，KuaiRand 是在标准推荐流中插入随机曝光；KuaiRand 论文称 KuaiRec「inevitably biased towards popular items due to its extremely high density」 — [DORL arXiv PDF](https://arxiv.org/pdf/2307.04571); [ar5iv 全文](https://ar5iv.labs.arxiv.org/html/2208.08696)

### Inferences
- 作者系代码对本项目直接可复用的只有三点：(1) `is_click` 作为主奖励/标签的选择；(2) `watch_ratio = play_time_ms/duration_ms`、inf→1、逐视频 gaussian 标准化并截断的连续标签处理（DORL 脚本）；(3) 用户/物品特征列的取舍（KuaiSim 只用 onehot_feat [0,1,6,9,10,11]，EasyRL4Rec 用全部 18 个）。
- 作者系没有任何序列长度（history length）的明确设置：KuaiSim 用 Transformer 编码 `H_{:t-1}` 但未在论文/README 给出截断长度；EasyRL4Rec 的 StateTracker 长度在代码配置里，论文未报。任务书要求的「sequence lengths」在一手来源中缺失。
- 「DT4Rec」「SlateQ」「GRU4Rec」「DIN」「MMoE」在这些仓库里都没有出现（EasyRL4Rec 文档的用户模型变体列表里有一个 "MMoE"，但那是 DeepFM 用户模型的多任务变体，不是推荐 baseline）。

### Gaps
- KuaiSim 的 `KuaiRandDataset.ipynb` 无法从 GitHub 访问（两条路径均 404），预处理细节（session 切分代码、history 长度、各行为正例率）无法核对。
- EasyRL4Rec 的 `MF_results_GT` 生成方式、KuaiRand 环境的具体 StateTracker 长度与 KuaiRand 上的结果数字均未找到（论文根本没报 KuaiRand）。
- DORL 论文中「KuaiRand-27K … with 62 categories」与 Table 1「46 categories」不一致，62 更像是官方表的「62 item features」被误写；未验证。

## 关键问题 4：有哪些已记录（或可直接验证）的数据问题：重复行、时间戳并列、−124 哨兵值、tab 语义等？

### Takeaway
官方文档几乎不记录数据质量问题，GitHub 只有 4 个 issue（tab 映射、单/双列区分、原始 ID、time_ms 粒度），其中 time_ms 粒度和原始 ID 两个 issue 至今无人回答。对本地 1K 数据的校验表明：`time_ms` 在 standard 日志中大量并列（4.18M/5.06M 行与同一用户的另一行共享 time_ms），说明它是请求级而非曝光级时间戳；`is_live_streamer` 用 −124 表示「否/未知」（782/1000 用户）；`user_active_degree` 实际有 7 个取值而文档只列 4 个；standard 日志有 0.7–0.9% 的完全重复行；20% 行 `play_time_ms<=0`、8% 行 `duration_ms<=0`；random 子集 99% 来自 tab=1（单列）。

### Cited Findings
- Issue #1「关于tab字段的疑问」（2023-11-20，已关闭）：作者 chongminggao 回复：出现最多的 tab 值是快手主界面单列视图，第二多的是主界面双列视图；其余 13 个场景（桌面网页、微信小程序等）的具体映射他本人不确定 — [Issue #1](https://github.com/chongminggao/KuaiRand/issues/1)
- Issue #3「怎么区分双列和单列」（2025-01-17）：作者回复：用 `log_xxx.csv` 的 `tab` 字段过滤，最多的值是单列数据，第二多的值是双列数据，其余是子场景可忽略 — [Issue #3](https://github.com/chongminggao/KuaiRand/issues/3)
- Issue #4「时间戳的问题」（2025-03-25，open）：提问 `time_ms` 是单次请求的时间戳还是单次曝光的时间戳；无回复 — [Issue #4](https://github.com/chongminggao/KuaiRand/issues/4)
- Issue #2「user id 和 video id 的原始 id 还有保存吗」（2024-04-15，open）：无回复 — [KuaiRand issues 列表](https://github.com/chongminggao/KuaiRand/issues?q=is%3Aissue)
- 官方文档内部的不一致：日志表中 `user_id` 的描述写成「The ID of the video」；`hourmin` 格式写成「HHSS」；`valid_play_user_num` 的描述复制了 complete play 的文字；Pure 的物品数在表中为 7,551、正文写候选池 7,583（README 又写 7582）；Pure 体积一处 184MB 一处 194MB — [kuairand.com](https://kuairand.com/); [GitHub README](https://github.com/chongminggao/KuaiRand); [本地 tarball README](D:/sideProjects/kuairank/data/raw/README.md)
- −124 的官方记录仅限 `kuairand_video_categories.csv`（缺失层级 ID = −124，名称 "UNKNOWN"）；官网/README 对用户特征没有说明任何缺失值约定 — [kuairand.com](https://kuairand.com/)
- KuaiSim 补充材料 Figure 2(b)「Is live streamer」的取值轴只有 `-124` 和 `1` 两档，正文写「the vast majority of users (-124) are not live streamers」；Figure 2(a) `user_active_degree` 的取值包括 full_active, high_active, middle_active, 2_14_day_new, low_active, single_low_active, 30day_retention, day_new, UNKNOWN（9 个，远多于官方文档的 4 个）；Figure 2(g) register_days_range 还有官方未列的 `8-14`；Figure 3(b) music_type 含 `nan` — [NeurIPS 补充材料](https://papers.neurips.cc/paper_files/paper/2023/file/8c7f8f98f9a8f5650922dd4545254f28-Supplemental-Datasets_and_Benchmarks.pdf)
- EasyRL4Rec 代码把用户 one-hot 特征的缺失值填为 −124（`'UNKNOWN' → chr(0)`，missing one-hot → −124）；物品 `tag` 缺失用 −1 占位后整体 +1 — [raw KuaiRandData.py](https://raw.githubusercontent.com/chongminggao/EasyRL4Rec/main/src/core/envs/KuaiRand_Pure/KuaiRandData.py)
- 本地校验 `user_features_1k.csv`（1,000 行 × 31 列）：`is_live_streamer` 取值 {−124: 782, 1: 218}（没有 0）；`is_lowactive_period` 全为 0；`user_active_degree` = full_active 640、high_active 233、middle_active 83、2_14_day_new 23、low_active 17、30day_retention 2、single_low_active 2；`onehot_feat4, 12, 13, 14, 15, 16, 17` 各有 33 个空值；其余数值列无 −124 — [本地校验（probe.py）](D:/sideProjects/kuairank/data/raw/data/user_features_1k.csv)
- 本地校验 `log_standard_4_08_to_4_21_1k.csv`（5,055,984 行）：完全重复行 34,562（0.68%）；(user_id, video_id) 重复 133,707；**(user_id, time_ms) 重复 4,177,786（82.6%）**；`play_time_ms<=0` 1,039,033 行（20.5%）；`duration_ms<=0` 410,438 行（8.1%）；tab 分布：1 → 3,286,302（65.0%）、0 → 1,066,194（21.1%）、4 → 402,534、2 → 183,556、6 → 66,045、3 → 19,720、11 → 10,344、8 → 7,712、5 → 6,991、12 → 3,164、7 → 1,696、9 → 1,132、10 → 588、14 → 6；正例率 is_click 0.3793、long_view 0.2635、is_like 0.0151、is_comment 0.0025、is_profile_enter 0.0179、is_hate 0.0017、is_follow 0.0011、is_forward 0.0008 — [本地校验（probe.py）](D:/sideProjects/kuairank/data/raw/data/log_standard_4_08_to_4_21_1k.csv)
- 本地校验 `log_standard_4_22_to_5_08_1k.csv`（6,657,061 行）：完全重复行 59,662（0.90%）；(user_id, video_id) 重复 187,917；(user_id, time_ms) 重复 5,504,543（82.7%）；`play_time_ms<=0` 1,299,243（19.5%）；`duration_ms<=0` 527,205（7.9%）；tab：1 → 4,431,299、0 → 1,341,158、4 → 492,851、2 → 218,737、6 → 117,358、3 → 17,698、8 → 9,718、5 → 9,433、12 → 7,843、11 → 7,230、7 → 2,137、9 → 779、14 → 439、10 → 364、13 → 17；正例率 is_click 0.3773、long_view 0.2610、is_like 0.0160、is_hate 0.0003 — [本地校验（probe.py）](D:/sideProjects/kuairank/data/raw/data/log_standard_4_22_to_5_08_1k.csv)
- 本地校验 `log_random_4_22_to_5_08_1k.csv`（43,028 行）：tab 分布 1 → 42,636（99.1%）、11 → 304、2 → 73、14 → 15（**没有 tab=0 的双列数据**）；完全重复行 1；(user_id, video_id) 重复 2；(user_id, time_ms) 重复 1；`play_time_ms<=0` 371、`duration_ms<=0` 1,310（3.0%）；正例率 is_click 0.1741、long_view 0.0842、is_like 0.0056、is_profile_enter 0.0046、is_hate 0.0008、is_forward 0.0007、is_comment 0.0003、is_follow 0.0002 — [本地校验（probe.py）](D:/sideProjects/kuairank/data/raw/data/log_random_4_22_to_5_08_1k.csv)
- 本地校验：log_random 与 log_standard_4_22_to_5_08 在 (user_id, video_id, time_ms) 上零重叠；standard 日志 `is_rand` 之和为 0 — [本地校验（probe.py）](D:/sideProjects/kuairank/data/raw/data/)

### Inferences
- 结合 Issue #1/#3 的「最多 = 单列、第二多 = 双列」和本地 tab 频次：**tab=1 是单列、tab=0 是双列**（1K 上两份 standard 日志的排序一致）。random 子集 99.1% 是 tab=1，几乎没有双列数据，因此 log_random 上的 `is_click` 实际上就是 valid_play（≥7s 或播完），而 standard test 上约 21% 行的 `is_click` 是双列点击语义。本项目「test vs test-random」的 GAUC 差异里混入了 UI/标签语义的分布偏移，不纯粹是曝光偏差；建议报告时对 standard test 附一个 tab=1 子集的结果，或在 notes 里注明。
- (user_id, time_ms) 82% 并列，强烈暗示 `time_ms` 是一次请求（下发一整页/一个列表）的时间戳，同一请求内多条曝光共享同一 time_ms（与 Issue #4 的猜测一致，但作者未确认）。后果：(1) 「只用严格早于 time_ms 的数据」在同一请求内不会泄漏（同请求的行被整体排除），这是安全侧；(2) 同一 time_ms 内的曝光顺序不可恢复，序列模型的「最近 N 条历史」在请求边界处的顺序是任意的，需要用稳定排序并在实验记录中说明；(3) 请求级粒度也支持 KuaiSim 原始字段里有 `request_id` 的做法（可能由作者按 time_ms 分组派生，未验证）。
- random 子集正例率显著低于 standard（is_click 17.4% vs 37.9%，long_view 8.4% vs 26.4%），与「随机曝光更不相关」的预期一致，也意味着 test-random 上的 LogLoss 不能与 test 直接比较，GAUC 是更合适的横向指标。
- 20% 行 `play_time_ms<=0`、8% 行 `duration_ms<=0` 使得 `watch_ratio` 有大量 0/inf/NaN；DORL 脚本的 inf→1、NaN→0 是作者的处理方式。`long_view`/`is_click` 是平台侧已算好的标签，不受这些异常值影响，但若自造 watch-ratio 标签需同样处理。
- 0.7–0.9% 的完全重复行在作者的所有预处理脚本中都未被去重（DORL 脚本明确不做任何过滤）；是否去重应在本项目实验记录中说明。

### Gaps
- `time_ms` 的真实粒度没有官方答复（Issue #4 未回复）；上面的「请求级」判断只是从并列率推断。
- 重复行的产生原因（同一曝光被双重记录还是真实重复曝光）无来源说明。
- `onehot_feat4/12–17` 的 33 个空值对应哪些用户、是否与 −124 同义，无官方说明。
- 文档未列出的 `user_active_degree` 取值（2_14_day_new 等）的语义无官方说明。
- 以上本地数字只在 KuaiRand-1K 上验证，27K / Pure 未检查。
