# KuaiRand 排序模型调研：开源仓库 / 框架 / Kaggle 工作 / 工业技术报告

> 调研日期：2026-10-14。范围：(a) 能加载 KuaiRand 的开源框架与仓库及其预处理约定、指标与数字；(b) 作为"目标"的工业报告（OneRec 系列、HSTU、TWIN、D2Q/TPM/CREAD、HoME 等）是否开源、是否在 KuaiRand 或可比公开数据上评测；(c) GBDT/CTR 基线与 GAUC 计算的实践。
> 术语提醒：**KuaiRand**（CIKM'22，随机曝光日志，27K/1K/Pure 三个版本）≠ **KuaiRec**（WWW/CIKM'22 全观测矩阵，7,176 用户 × 10,728 视频）≠ **KuaiSAR**（搜索+推荐）。下文凡是框架只带 KuaiRec 不带 KuaiRand 的，都单独标明。
> 标注约定：`[未验证]` = 仅见于搜索摘要或二手页面、未打开原文核对；`[自报]` = 仓库 README 自报数字，无第三方复现。

## 数据集本身的事实（所有结论的基准）

### Takeaway
KuaiRand 官方只提供数据、`load_data_*.py` 和列定义，不提供基线代码或官方切分；`is_click` 在单列 UI 下是"有效播放"（7 秒阈值），`long_view` 是 18 秒阈值；许可 CC BY-SA 4.0。

### Cited Findings
- 三个版本与文件：KuaiRand-27K（46GB，27,285 用户、约 3,200 万视频，`log_random_4_22_to_5_08_27k.csv`、`log_standard_4_08_to_4_21_27k_part1/2.csv`、`log_standard_4_22_to_5_08_27k_part1/2.csv`）；KuaiRand-1K（4.3GB，1,000 用户，`log_random_4_22_to_5_08_1k.csv`、`log_standard_4_08_to_4_21_1k.csv`、`log_standard_4_22_to_5_08_1k.csv`、`user_features_1k.csv`、`video_features_basic_1k.csv`、`video_features_statistic_1k.csv`）；KuaiRand-Pure（194MB，仅候选池 7,583 个视频的日志）；补充文件 `kuairand_video_captions.csv`、`kuairand_video_categories.csv` — [kuairand.com](https://kuairand.com/)
- 日志列：`user_id, video_id, date, hourmin, time_ms, tab(0–14)`；反馈 `is_click, is_like, is_follow, is_comment, is_forward, is_hate, long_view, is_profile_enter`；时长 `play_time_ms, duration_ms, profile_stay_time, comment_stay_time`；干预标记 `is_rand` — [kuairand.com](https://kuairand.com/)
- `is_click` 定义：双列 UI 下为点击；单列 UI 下为"有效播放"，视频 ≤7 秒需播完、>7 秒需播放超过 7 秒。`long_view`：18 秒阈值，同样逻辑 — [github.com/chongminggao/KuaiRand](https://github.com/chongminggao/KuaiRand)
- 规模表：27K 全策略 27,285 用户 / 32,038,725 视频 / 322,278,385 交互，随机 1,186,059 交互；1K 全策略 1,000 / 4,369,953 / 11,713,045，随机 1,000 / 7,388 / 43,028；Pure 全策略 27,285 / 7,551 / 1,436,609，随机 1,186,059 — [kuairand.com](https://kuairand.com/)
- 随机曝光机制：每次下发列表时以固定概率（商业原因未公开）决定是否干预，若干预则把列表中一个视频替换为从 7,583 个候选池中均匀抽取的视频；随机期 2022-04-22 至 05-08，前两周（04-08 至 04-21）为无干预历史日志；随机曝光约替换 0.37% 的交互 — [ar5iv 2208.08696](https://ar5iv.labs.arxiv.org/html/2208.08696); [GitHub README](https://github.com/chongminggao/KuaiRand)
- 论文的版本使用建议（附录 A）：严格序列/OPE/RL 用 27K；算力受限用 1K；CF 去偏、域适应、多任务且不需要序列信息用 Pure；论文本身**没有任何实验、基线或指标** — [ar5iv 2208.08696](https://ar5iv.labs.arxiv.org/html/2208.08696)
- 许可 CC BY-SA 4.0；数据托管于 Zenodo record 10439422，补充元数据 Zenodo 18159199；官方 GitHub 仓库只是网站与文档（167 stars，无 loader 代码，`load_data_27k/1k/pure.py` 在数据压缩包内） — [github.com/chongminggao/KuaiRand](https://github.com/chongminggao/KuaiRand)
- 引用：Gao et al., "KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos", CIKM '22, pp. 3953–3957, DOI 10.1145/3511808.3557624 — [kuairand.com](https://kuairand.com/)

### Inferences
- 本项目"train 4/08–4/21 / valid 4/22–4/28 / test 4/29–5/08，无偏测试 = log_random"的协议，与 TechJam 2026 官方 starter kit 的切分完全一致（见下文），可以直接对标其 FM/popularity 基线。

### Gaps
- 官方页面未列出任何使用 KuaiRand 的论文或代码清单，需要靠 GitHub 代码搜索与 arXiv 反查（本文已做）。

## 问题 1：哪些框架能开箱加载 KuaiRand，预处理约定是什么？

### Takeaway
主流 CTR/推荐框架（RecBole、FuxiCTR/BARS、Torch-RecHub、ReChorus、RecStudio、DeepCTR）**都不带 KuaiRand**（也不带 KuaiRec）；能开箱加载 KuaiRand 的是 RL/模拟器系（KuaiSim、EasyRL4Rec、DORL，均用 KuaiRand-Pure）、HSTU 官方仓库的 DLRM-v3 路径（KuaiRand-1K/27K，纯序列、无时间切分）、UniRank 基准（27K，六反馈、时间切分）、Scenario-Wise-Rec（1K，`is_click`，随机切分）以及 NVIDIA recsys-examples 的 OneRec 示例（Pure）。没有任何框架把 `log_random` 当作测试集。

### Cited Findings
**不带 KuaiRand 的框架**
- RecBole 官方数据集列表（Amazon、Criteo、Avazu、MovieLens、Yelp、MIND 等 30 余个）中没有 KuaiRand、KuaiRec、KuaiSAR 或任何快手数据集 — [recbole.io/dataset_list.html](https://recbole.io/dataset_list.html)；用 `gh search code` 在 `RUCAIBox/RecBole` 与 `RUCAIBox/RecSysDatasets` 中搜索 "KuaiRand" 与 "KuaiRec" 均无命中（2026-10-14 本机 gh CLI 查询）
- FuxiCTR/BARS 的数据集仓库 `reczoo/Datasets` 有两个快手相关数据集 `KuaiVideo_x1`（KuaiShou/KuaiVideo_x1，多模态微视频 CTR）和 `MicroVideo1.7M_x1`，**没有 KuaiRand 或 KuaiRec**；Reranking/Multitask/Multidomain 板块标 TODO — [github.com/reczoo/Datasets](https://github.com/reczoo/Datasets)；`gh search code` 在 `reczoo/FuxiCTR`、`reczoo/BARS`、`shenweichen/DeepCTR` 中搜 KuaiRand/KuaiRec 均无命中（本机查询）
- Torch-RecHub README 数据集列表为 MovieLens、Amazon、Criteo、Avazu、Census-Income、BookCrossing、Ali-ccp、Yidian，不含 KuaiRand/KuaiRec；模型含 Ranking 12 个（DeepFM、DCN-v2、DIN、DIEN、BST…）、Matching 10 个、多任务 ESMM/MMoE/PLE/AITM/SharedBottom、生成式 HSTU/HLLM/TIGER；MIT；1.2k stars；README 标 "Last updated 2026-08-03" — [github.com/datawhalechina/torch-rechub](https://github.com/datawhalechina/torch-rechub)
- ReChorus `data/README.md` 只有 Grocery_and_Gourmet_Food、MIND-Large、MovieLens-1M；无 KuaiRand/KuaiRec；MIT；648 stars — [ReChorus data README](https://raw.githubusercontent.com/THUwangcy/ReChorus/master/data/README.md); [github.com/THUwangcy/ReChorus](https://github.com/THUwangcy/ReChorus)
- RecStudio README 只提到 ml-100k、ml-1m；无快手数据集；MIT；201 stars — [github.com/ustcml/RecStudio](https://github.com/ustcml/RecStudio)

**带 KuaiRand 的仓库/框架**
- **KuaiSim**（NeurIPS 2023 D&B，快手 + 港城大）：数据路径 `dataset/kuairand/kuairand-Pure`，预处理在 `preprocess/KuaiRandDataset.ipynb`；反馈列 `is_click … long_view` 七种 + session/request/日期；提供多行为用户响应模型（作为"真实"状态转移）、留存模型；基线：listwise CF/ListCVAE/PRM，whole-session TD3/A2C/DDPG/HAC，留存 CEM/TD3/RLUR；指标为 L-reward、R-NDCG、R-MRR、coverage、ILD、depth、return time、retention；Apache-2.0；38 stars — [github.com/Applied-Machine-Learning-Lab/KuaiSim](https://github.com/Applied-Machine-Learning-Lab/KuaiSim); [arXiv 2309.12645](https://arxiv.org/abs/2309.12645v2)
- **EasyRL4Rec**（高崇铭组）：建于五个公开数据集 Coat、MovieLens、Yahoo、KuaiRec、KuaiRand；环境名 `KuaiEnv-v0`（KuaiRec）与 `KuaiRand-v0`；代码路径 `src/core/envs/KuaiRand_Pure/preprocessing_kuairand.py`（即用 Pure 版）；策略 SQN/CRR/CQL/BCQ（离线）、A2C/A2C_IPS/DQN（在线+用户模型）、MOPO/DORL/Intrinsic；状态编码 Average/GRU/Caser/SASRec/NextItNet；评估模式 FreeB/NX_0/NX_X；MIT；126 stars — [github.com/chongminggao/EasyRL4Rec](https://github.com/chongminggao/EasyRL4Rec); [arXiv 2402.15164](https://arxiv.org/pdf/2402.15164)
- **DORL-codes**（SIGIR '23 "Alleviating Matthew Effect of Offline RL"）：环境 CoatEnv-v0、Yahoo-v0、KuaiEnv-v0、KuaiRand-v0，根目录有 `preprocessing_kuairand.py`；MIT — [DORL-codes README](https://raw.githubusercontent.com/chongminggao/DORL-codes/main/README.md)
- **facebookresearch/generative-recommenders（HSTU 官方）**：README 的 DLRM-v3 / HSTU Ultra 章节使用"public KuaiRand-1K"：`python3 generative_recommenders/dlrm_v3/preprocess_public_data.py --dataset kuairand-1k`，训练 `train_ranker --dataset kuairand-1k --mode train --hstu-ultra`，推理用 mlcommons/inference 的 LoadGen；只报 QPS、延迟分位、显存，**不报 AUC/NE**；Apache-2.0；2.0k stars，426 commits — [README](https://raw.githubusercontent.com/facebookresearch/generative-recommenders/main/README.md); [repo](https://github.com/facebookresearch/generative-recommenders)
- 其 `preprocess_public_data.py` 的 KuaiRand 约定：只读 `log_standard_*`（**不读 `log_random`**）和 `user_features_*`，不读视频特征；八个反馈列按位权重合成 `action_weights`：`is_click=1, is_like=2, is_follow=4, is_comment=8, is_forward=16, is_hate=32, long_view=64, is_profile_enter=128`；`play_time_ms, duration_ms` 原样保留；按 `user_id` groupby 成列表（按文件顺序，**不按 time_ms 排序**）；两段日志 inner join 后拼接；**无时间切分、无长度过滤**；输出 `processed_seqs.csv`（每用户一行）；支持 27K（四个 part 文件） — [preprocess_public_data.py](https://raw.githubusercontent.com/facebookresearch/generative-recommenders/main/generative_recommenders/dlrm_v3/preprocess_public_data.py)
- **UniRank**（arXiv 2607.19987，安徽大学/中科大/腾讯；Apache-2.0）：五个工业数据集之一 `KuaiRand_Video_Action` = 27K 全量（323,464,444 实例、27,285 用户、32,038,725 物品、平均序列 11,855、最长 228,030）；六个反馈任务 click/follow/like/comment/forward/long-view；按用户内时间顺序 80/10/10 切分；主基准序列长度固定 100；指标 global AUC 与 Logloss；预处理数据发布在 HF `salmon1802/KuaiRand`；仓库内 `data/KuaiRand/preprocess_Kuairand_seq_action.py` — [UniRank README](https://raw.githubusercontent.com/salmon1802/UniRank/main/README.md); [arXiv 2607.19987](https://arxiv.org/html/2607.19987)
- **Scenario-Wise-Rec**（多场景基准，arXiv 2412.17374，MIT）：`scripts/data/kuairand/load_data_1k.py` 只读 `log_standard_4_22_to_5_08_1k.csv` + `user_features_1k.csv` + `video_features_basic_1k.csv`（随机日志、前两周日志、统计特征文件均被注释掉）；**标签 `is_click`**，不用 `long_view`；`tab` 作为场景 ID，取交互最多的五个 tab；丢弃 `upload_dt, upload_type, tag, video_duration, music_type, music_id, author_id`；行级 shuffle，8:1:1 随机切分；embedding 16，KuaiRand batch 9,048 — [load_data_1k.py](https://raw.githubusercontent.com/Xiaopengli1/Scenario-Wise-Rec/main/scripts/data/kuairand/load_data_1k.py); [arXiv 2412.17374](https://arxiv.org/html/2412.17374)
- **NVIDIA/recsys-examples** `corelib/talos/examples/onerec/`：OneRec 家族（历史编码器 + shift-right semantic-ID 解码器 + 约束 token 分类 + reward/LTV value heads）的紧凑 PyTorch 训练示例；`--dataset kuairand-pure`；loader 读标准 KuaiRand-Pure 日志、按时间戳排序、构造 history→next-video 样本，用 `is_click, long_view`、like/follow/comment/forward、watch ratio、hate 构造 reward 与 LTV 标签；视频 id 映射为确定性层级 SID（`sid_depth=4, num_classes=32`），说明"论文级复现应换成 OpenOneRec 的 residual-kmeans tokenizer"；上游参考 `Kuaishou-OneRec/OpenOneRec` 与 `Applied-Machine-Learning-Lab/KDD2026-HRPO` — [onerec/README.md](https://github.com/NVIDIA/recsys-examples/blob/main/corelib/talos/examples/onerec/README.md)
- **KDD2026-HRPO**（AML Lab）：OneRec SFT、S-DPO、SPRec、ReRE-GRPO、HRPO；RL 基线 A2C/DDPG/TD3/HAC 跑在 KuaiSim whole-session 环境；另有 Decision Transformer、GRU4Rec、SASRec、TIGER；唯一数据集 KuaiRand-Pure（KuaiSim 格式，`code/preprocess/KuaiRandDataset.ipynb` 构建 user-day session）；SID 4 层 × codebook 32；Apache-2.0；5 stars；README 无指标与数字 — [github.com/Applied-Machine-Learning-Lab/KDD2026-HRPO](https://github.com/Applied-Machine-Learning-Lab/KDD2026-HRPO)
- **RecJourney**（colorblank）：有 `docs/dataset/KuaiRand-1K.md` 与 `preprocess/kuairand_preprocess.py`，按数值/类别/多值(tag)/布尔/ID/时间分类列，`is_click` 为主预测目标 — [KuaiRand-1K.md](https://github.com/colorblank/RecJourney/blob/main/docs/dataset/KuaiRand-1K.md)
- 其他含 KuaiRand loader 的论文代码（gh 代码搜索 `log_random_4_22_to_5_08` 命中）：`CrazyDumpling/CDR_CIKM2023`（`data/kuairand/load_data_pure.py`）、`LZR-S/GFN4Retention`、`ArronDZhang/ROLeR`、`Zhangcx19/IJCAI-24-FedPA`、`Ahad-Codes/PRISM`、`OranAi-Ltd/oransim` — 本机 `gh search code` 结果，各仓库内容未逐一打开 `[未验证]`

**Kaggle 镜像**
- Kaggle 上的 KuaiRand 数据集（`kaggle datasets list -s kuairand`，2026-10-14）：`annanet/kuairand-1000`（1.16GB 压缩，更新 2025-02-10，92 次下载，usability 0.24；文件为完整 KuaiRand-1K：三份日志、`user_features_1k.csv`、`video_features_basic_1k.csv`、`video_features_statistic_1k.csv`(3.37GB)、`load_data_1k.py`、LICENSE）；`shovaok/kuairand-1k-parquet`（2026-05-06，六个 parquet，983MB）；`santisemi/kuairand-1k`（2025-11-05，统计特征拆成 7 个 part）；`arashnic/an-unbiased-sequential-recommendation-dataset`（实为 **KuaiRand-Pure**，2024-02-06，220 次下载，usability 0.94）；`limitiao/kuairand-pure`；`aadithyakumar/kuairand`（50MB，疑为 Pure `[未验证]`） — [kaggle.com/datasets/annanet/kuairand-1000](https://www.kaggle.com/datasets/annanet/kuairand-1000); [shovaok/kuairand-1k-parquet](https://www.kaggle.com/datasets/shovaok/kuairand-1k-parquet); [arashnic](https://www.kaggle.com/datasets/arashnic/an-unbiased-sequential-recommendation-dataset)
- Kaggle 公开 notebook（`kaggle kernels list -s kuairand`）：`romantishin/nfarec-kuairand`（2025-01-19，1 票）、`limitiao/mf-sample`、`kongxinss/shadowrec-v2/v4`、`santisemi/20251105`、`quctrngprrty/kuaisim-kuairand-pure-task1-eda` 等三个 KuaiSim 相关（2026-09）、`haoranwinter/notebook89c0cf3185`、`xuankkk/unirank-*-preprocessed`（UniRank 其他数据集）；Kaggle 页面经 WebFetch 只返回标题，notebook 内容无法核对 — [kaggle.com/code/romantishin/nfarec-kuairand](https://www.kaggle.com/code/romantishin/nfarec-kuairand)

### Inferences
- 对本项目而言，没有可以"直接 import"的 KuaiRand 排序 pipeline；最接近的可复用件是 HSTU 仓库的 `preprocess_public_data.py`（序列 + 位掩码多反馈）和 UniRank 的 `preprocess_Kuairand_seq_action.py`（时间切分 + 六反馈），但两者都不处理 `log_random`，也不做"特征只用 time_ms 之前"的滚动统计，这部分必须自建。
- 各仓库对"标签"的选择分裂：CTR/多场景类用 `is_click`；TechJam 官方任务与 UniRank/HoME 把 `long_view` 当独立任务；watch-time 类用 `play_time_ms`。本项目同时报 GAUC(is_click) 与 GAUC(long_view) 与这两条线都能对齐。
- HSTU 仓库把 KuaiRand-1K 当作**效率基准**（HSTU Ultra/DLRM-v3 推理）而非精度基准，所以不存在"官方 HSTU 在 KuaiRand 上的 HR/NDCG"。

### Gaps
- `gh search code` 对 `shenweichen/DeepCTR-Torch`、`datawhalechina/torch-rechub`、`THUwangcy/ReChorus`、`ustcml/RecStudio`、`alibaba/EasyRec`、`facebookresearch/generative-recommenders`、`NVIDIA/recsys-examples` 的逐仓库检索因 GitHub API 限流（5,000/h）未完成；上述"不带 KuaiRand"的结论来自 README/docs 而非全文代码搜索。EasyRec（阿里）是否带 KuaiRand 完全未查。
- UniRank 的 long-view 阈值与任务定义在论文附录 A.1，正文抓取被截断未读到。
- MLPerf：搜索只找到一篇评论称 DLRMv3 是 MLPerf **Inference** 的生成式推荐基准（HSTU 架构，模型 1TB），未能确认其数据集是否为 KuaiRand `[未验证]` — [winzheng.com review](https://www.winzheng.com/en/review/dlrmv3-mlperf-generative-recommendation-benchmark)

## 问题 2：这些仓库在 KuaiRand 上报了什么数字（AUC / GAUC / NDCG）？

### Takeaway
可引用的"KuaiRand 数字"分三类：(1) 论文基准——Scenario-Wise-Rec（1K，`is_click`，随机切分）AUC 约 0.777–0.782；UniRank（27K，时间切分，序列 100）click AUC 0.767–0.799、long-view AUC 最高 0.8157；(2) TechJam 2026 官方 starter kit（Pure，`long_view`，时间切分 = 本项目切分）FM 基线 GAUC 0.6610 / nDCG@5 0.5282；(3) 个人仓库自报——KuaiRand-1K test GAUC(is_click) 从 DIN 0.5769 提到 0.6054。三类之间因数据版本、标签、切分不同**不可横向比较**。

### Cited Findings
- Scenario-Wise-Rec Table 3（KuaiRand，AUC / Logloss）：SharedBottom 0.7793/0.5483，MMoE 0.7794/0.5477，PLE 0.7796/0.5495，STAR 0.7806/0.5404，SAR-Net 0.7816/0.5393，M2M 0.7821/0.5397，AdaSparse 0.7816/0.5399，ADL 0.7773/0.5436，EPNet 0.7801/0.5411，PPNet 0.7800/0.5408，HAMUR 0.7820/0.5397，M3oE 0.7812/0.5399；场景统计 Domain0–4 交互 2,407,352 / 7,760,237 / 895,385 / 402,366 / 183,403 — [arXiv 2412.17374](https://arxiv.org/html/2412.17374); [README](https://github.com/Xiaopengli1/Scenario-Wise-Rec)
- UniRank KuaiRand（27K，seq len 100）Click 任务 AUC/Logloss：TokenFormer **0.7990/0.5222**（最佳）、LONGER 0.7962/0.5226、UniMixer 0.7935/0.5253、SSR 0.7872/0.5330、HeMix 0.7858/0.5351、OneTrans 0.7818/0.5531、HyFormer 0.7817/0.5412、Zenith 0.7816/0.5389、RankMixer 0.7810/0.5408、MixFormer 0.7795/0.5453、HiFormer 0.7782/0.5400、TokenMixer 0.7778/0.5440、UltraHSTU 0.7744/0.5729、EST 0.7719/0.5747、INFNet 0.7669/0.5677；Long View：TokenFormer 0.8157/0.4387、RankMixer 0.8002/0.4539、UltraHSTU 0.7985/0.4654；EST 的 Follow AUC 0.8921、Like AUC 0.9301；训练 1 epoch、per-GPU batch 8192、embedding 16；DIN 被明确排除在基准外 — [arXiv 2607.19987](https://arxiv.org/html/2607.19987)
- TechJam 2026 KuaiRand-Pure Starter Kit（任务口径"写死"）：用户内排序；标签 `long_view`；指标 GAUC 与 nDCG@5，主分 = 两者平均；切分 train 20220408–20220421 / valid 20220422–20220428 / test 20220429–20220508；GAUC 只统计 `0 < 正例数 < 曝光数` 的用户并按正例数加权，nDCG 对零正例用户记 0；test 分数：random GAUC 0.4996 / nDCG@5 0.4511 / primary 0.4753；item popularity 0.6308 / 0.5121 / 0.5715；**FM（官方基线）0.6610 / 0.5282 / 0.5946**；test 23,875 个用户中 27.1% 全负、9.2% 全正，故 nDCG@5 的 oracle 上限 0.7289、primary 上限 0.8645；FM 5 个种子 std 0.0008；仅依赖 numpy，FM 单核 40 秒 — [avinazz3/kuairand-starter-kit](https://github.com/avinazz3/kuairand-starter-kit)
- 同一 starter kit 的"已实测无收益"记录：接入 13 个静态特征域（`music_id/video_type/upload_type` + 6 个用户粗桶）primary 0.5940 vs 5 域 0.5950；embedding k=8/16/32 → 0.5895/0.5902/0.5887；"纯用户侧特征的一阶项对用户内排序贡献恒为 0"；未探索方向：pairwise/listwise 损失、用户历史序列（DIN/SIM）、多目标 — [avinazz3/kuairand-starter-kit](https://github.com/avinazz3/kuairand-starter-kit)
- Govin8 的自动化研究 agent 在同一口径下 test primary **0.5976 vs FM 0.5946（+0.0030）**，36 次实验覆盖七类架构，结论"数据集在基线之外 headroom 很小"；依赖 numpy/torch/lightgbm — [Govin8/kuairand-research-agent](https://github.com/Govin8/kuairand-research-agent)
- Devpost 上另一队（TacoRank）称官方 FM 基线 0.60147（GAUC 0.66713，nDCG@5 0.53580），自己 0.60385（GAUC 0.67037，nDCG@5 0.53733）——与 starter kit 的 test 数字不一致，疑为 valid 切分 `[未验证，Devpost 页面 403]` — [devpost.com/software/tacorank](https://devpost.com/software/tacorank)
- TommyYoungtc/kuairand-longseq-rec（KuaiRand-1K test GAUC，`[自报]`，1 star）：DIN（短序列 200，纯 ID）0.5769 → + caption 语义（bge+PCA 冻结）0.5943（+1.7pt，冷启动 item 上 +1.6pt AUC）→ + 细粒度长序列检索（GSU@二级类目）0.5976 → + 用户内 pairwise 损失 **0.6054**（消融称增益几乎全部来自 BPR 辅助损失）；MMoE 三任务下 long_view GAUC 0.615；在随机曝光日志上做无偏评估 — [TommyYoungtc/kuairand-longseq-rec](https://github.com/TommyYoungtc/kuairand-longseq-rec)
- ChengYu2002/kuairand-multistage-recsys（1K 开发、27K 抽样 2–3k 用户为主实验；全局时间切分；T-1 特征快照）：召回 Protocol A（`train_freq>=5`）候选 194,310 个、有效 request 66,536、覆盖率 12.1%；Popularity Recall@100 0.00490 > ItemCF-50 0.00150（解释为极稀疏共现下余弦退化成冷门偏置，每 item 平均 6.2 个用户）；数据集 72.6% 视频在 31 天窗口内上传；排序侧 AUC/GAUC/PCOC/校准已实现但 MMoE/PLE 与 test 评估未完成；MIT — [ChengYu2002/kuairand-multistage-recsys](https://github.com/ChengYu2002/kuairand-multistage-recsys)
- 快手自家 EXUM 论文（arXiv 2504.07575，作者全部 Kuaishou Technology）在 KuaiRand（Pure 与 1K，按日期 14 天训练 / 10 天测试，目标 watch time）的 Table 2（MAE↓ / XAUC↑）：WLR 25.1255/0.6091；TPM 24.2229/0.6363；DML 21.1419/0.6439；D2Q 23.6171/0.6268；D2Q-EXUM 23.3522/0.6349；CREAD 22.2938/0.6375；CREAD-EXUM 18.5399/0.6526；数据规模 27,077 用户、7,551 物品 — [arXiv 2504.07575](https://arxiv.org/html/2504.07575)
- "Beyond a Scalar: Distributional Serving Interfaces for Watch-Time Prediction"（arXiv 2609.28383）用 KuaiRand-1K、KuaiRec、WeChat21；指标 MAE、XAUC 与时长感知检索指标；称 DSI 在三个数据集上 MAE 最低，比最强基线好 1.9%–8.5%；未见代码 — [arXiv 2609.28383](https://arxiv.org/abs/2609.28383)
- FlowTime（arXiv 2606.01352）在 KuaiRand 标准时间切分上比较 D2Q/TPM/CREAD，其 D2Q MAE 19.4258，与 EXUM 的 23.6171 差异大，说明各论文预处理不一致 `[未验证，来自搜索摘要]` — [arXiv 2606.01352](https://arxiv.org/pdf/2606.01352)
- HSTU 官方仓库在 KuaiRand-1K 上只给 kernel 计时（8 层 `hstu_ultra_semi_local` seq 512：BF16 6.036 ms、FP8 5.325 ms），**无精度数字** — [README](https://raw.githubusercontent.com/facebookresearch/generative-recommenders/main/README.md)

### Inferences
- 对本项目最有参考价值的"地板"是 starter kit 的 Pure 口径：同切分下 popularity GAUC(long_view) ≈ 0.63、FM ≈ 0.66。1K 的 GAUC 会低于 Pure（1K 候选是 437 万视频的长尾全集，Pure 只有 7.5k 热门候选），TommyYoungtc 自报的 1K GAUC(is_click) 0.58–0.61 与此一致。
- 多个独立来源（starter kit、Govin8、TommyYoungtc）都指向同一结论：在 KuaiRand 上静态特征和模型容量收益小，**损失函数与评估指标对齐（pairwise/listwise）和用户序列**是最大的增量来源；这对本项目"GBDT → 深度 CTR → 序列"的路线是直接的实验优先级依据。

### Gaps
- ShiningBrightLike/Recommendation_KuaiRand（17 stars，Pure，多任务 is_click/is_like/is_follow/is_comment，train 4/08–4/15 / val 4/16–4/21 / test 4/22–5/08，行数 950,310/190,802/295,497，GAUC/NDCG@K/MAP@K/ECE + 用户 bootstrap CI）的具体数字在 `docs/experiments.md`，未抓取 — [仓库](https://github.com/ShiningBrightLike/Recommendation_KuaiRand)
- wmyh-0416（Pure，train date≤20220424 / val 0425–0430 / test ≥0501，行数 1,208,280/94,784/133,545，LightGBM 粗排 + DIN 多任务精排）README 无指标数字 — [仓库](https://github.com/wmyh-0416/kuairand-short-video-recommender)
- UniRank 仓库 `benchmark/` 目录的完整表未能抓取（raw README 404）；上面的数字来自论文 HTML。

## 问题 3：哪些工业报告是"北极星"，它们是否开源或在可比公开数据上评测？

### Takeaway
快手的 OneRec 系列（OneRec → Technical Report → V2 → Think → OpenOneRec）、TWIN/TWIN-V2、HoME、GRADE 全部只在快手内部数据上评测且（除 OpenOneRec 外）不开源；watch-time 线（D2Q、TPM、CREAD）有公开数据实验但用的是 **KuaiRec/CIKM16 而非 KuaiRand**，只有后续的 EXUM（Kuaishou）在 KuaiRand 上跑了 D2Q/TPM/CREAD；Meta HSTU 开源且在 ML-1M/ML-20M/Books 上报 HR/NDCG，KuaiRand-1K 仅用于效率基准。

### Cited Findings
**生成式推荐（OneRec 系列、HSTU）**
- OneRec（arXiv 2502.18965，v1 2025-02-26）：encoder-decoder 统一召回与排序，sparse MoE（24 experts、top-2，推理激活约 13% 参数），session-wise 生成（m=5 目标、n=256 历史），Iterative Preference Alignment 用 DPO + reward model；tokenizer 为 residual K-means（平衡 K-means，K=8192、L=3 层）；**仅快手工业数据，无公开数据集**；基线 SASRec、BERT4Rec、FDSA、TIGER(0.1B/1B)；指标为 reward-model 的 swt/vtr/wtr/ltr 均值/最大值，无 Recall/NDCG；1% 主页流量 A/B：OneRec-0.1B 总观看时长 +0.57%、1B +1.21%、1B+IPA +1.68%（摘要写 1.6%）；A800 训练 — [arXiv 2502.18965 HTML](https://arxiv.org/html/2502.18965); [abs](https://arxiv.org/abs/2502.18965)
- OneRec Technical Report（arXiv 2506.13695，v1 2025-06-16，v4 2025-09-16，65 位作者）：训练 MFU 23.7%、推理 28.8%；OPEX 约为传统 pipeline 的 10.6%；承接 25% 总 QPS；App Stay Time 快手 +0.54%、快手极速版 +1.24%；页面未声明代码或公开数据 — [arXiv 2506.13695](https://arxiv.org/abs/2506.13695)
- OneRec-V2（arXiv 2508.20900，v1 2025-08-28，v4 2025-10-28）：Lazy Decoder-Only（V1 中 97.66% 计算耗在编码上下文），总计算 −94%、训练资源 −90%，扩展到 8B；Duration-Aware Reward Shaping 与 Adaptive Ratio Clipping；A/B App Stay Time +0.467% / +0.741%；服务 4 亿 DAU；无公开数据或代码声明 — [arXiv 2508.20900](https://arxiv.org/abs/2508.20900)
- OneRec-Think（arXiv 2510.11639，v2 2025-11）：item-text 对齐、reasoning scaffolding、面向多有效偏好的推荐奖励；"Think-Ahead" 上线 App Stay Time +0.159%；声称"public benchmarks SOTA"但 abs 页未列数据集；ACL 2026 收录（搜索结果所示）`[未验证]`；另一篇快手摘要称"包括 OneRec-Think 在内的初步研究中 thinking 模式未优于 non-thinking"`[未验证]` — [arXiv 2510.11639](https://arxiv.org/abs/2510.11639v2); [chatpaper 295692](https://chatpaper.com/paper/295692)
- OpenOneRec（Kuaishou-OneRec/OpenOneRec，"OpenOneRec Technical Report" arXiv 2512.24762）：Qwen3 底座 1.7B/8B，Standard 版用开源数据（约 33B tokens）训练，Pro 版加入快手工业语料（约 130B tokens）；"Itemic Tokens"层级 VQ；三阶段后训练 SFT → on-policy 蒸馏 → RL；RecIF-Bench 八任务、约 1 亿交互、20 万用户（短视频/广告/商品）；代码 Apache 2.0，权重另有许可；950 stars；**页面未提及 KuaiRand 或 KuaiRec**；数字：Short Video Rec Recall@32 OneRec-8B-Pro 0.0369 vs LC-Rec 0.0180，Label Prediction AUC 0.6912 vs TIGER 0.6675；跨域 Amazon 10 个数据集平均 Recall@10 +26.8%；README 同时写"code release and detailed usage coming soon" — [github.com/Kuaishou-OneRec/OpenOneRec](https://github.com/Kuaishou-OneRec/OpenOneRec)
- HSTU（arXiv 2402.17152，ICML'24，v3 2024-05-06）：Generative Recommenders 框架 + HSTU 架构；摘要称 NDCG 最高 +65.8%、8192 长度下比 FlashAttention2 Transformer 快 5.3–15.2×、1.5T 参数、线上 +12.4%；代码 facebookresearch/generative-recommenders — [arXiv 2402.17152](https://arxiv.org/abs/2402.17152)
- 官方仓库公开数据集结果（HR@10 / NDCG@10）：ML-1M SASRec 0.2853/0.1603 → HSTU 0.3097/0.1720 → HSTU-large 0.3294/0.1893；ML-20M 0.2889/0.1621 → 0.3273/0.1895 → 0.3556/0.2098；Amazon Books 0.0306/0.0164 → 0.0416/0.0227 → 0.0478/0.0262；并报 HR/NDCG@50、@200；SASRec 用 sampled softmax 而非原 BCE；KuaiRec 未提及 — [github.com/facebookresearch/generative-recommenders](https://github.com/facebookresearch/generative-recommenders)

**长序列（TWIN 系列）**
- TWIN（arXiv 2302.02352，KDD'23，Kuaishou Technology）：GSU/ESU 相关性度量一致化；**仅工业数据**（345.5M 用户、45.1M 视频、46.2B 样本，人均 14.5K 行为、最长 100K）；离线 AUC/GAUC（5 日均值）：Avg-Pooling 0.7855/0.7168、DIN 0.7873/0.7191、SIM Hard 0.7901/0.7224、ETA 0.7910/0.7243、SIM Cluster 0.7915/0.7253、SDIM 0.7919/0.7267、SIM Cluster+ 0.7927/0.7275、SIM Soft 0.7939/0.7299、**TWIN 0.7962/0.7336**；线上观看时长 vs SIM Hard +4.893%/+3.712%/+6.249%（精选/发现/滑动页）；未提代码 — [ar5iv 2302.02352](https://ar5iv.labs.arxiv.org/html/2302.02352); [abs](https://arxiv.org/abs/2302.02352)
- TWIN-V2（arXiv 2407.16357，CIKM 2024，v2 2024-08-16）：离线层级聚类把生命周期行为压缩成定容簇 + cluster-aware target attention；"multi-billion-scale industrial dataset"，无公开数据、无代码声明 — [arXiv 2407.16357](https://arxiv.org/abs/2407.16357)

**观看时长预测（D2Q / TPM / CREAD）**
- D2Q（arXiv 2206.06003，KDD'22，快手）：时长作为混杂因子，按时长分组预测组内分位数；**仅快手工业数据**（训练 1,211,885,691 / 测试 134,653,965 样本，47.3M 用户，15.2M 视频）；指标 MAE、XAUC、XGAUC（按用户加权）；VR 0.6843/0.6380/28.24，WLR 0.6940/0.6436/65.65，Res-D2Q(30 组) 0.7145/0.6693/26.51；线上 WatchTime +0.746%；脚注给出复现代码 github.com/MorganSQ/Ks-D2Q `[链接存在性未验证]` — [ar5iv 2206.06003](https://ar5iv.labs.arxiv.org/html/2206.06003)
- TPM（arXiv 2306.03392，KDD'23，Kuaishou Technology）：观看时长视为序数，树状条件分类 + 方差正则 + 后门调整；**公开数据集 KuaiRec**（7,176 用户、10,728 物品、12,530,806 曝光）与 CIKM16；MAE/XAUC：KuaiRec WLR 6.047/0.525、D2Q 5.426/0.565、OR 5.321/0.558、**TPM 4.741/0.599**；代码 github.com/jackielinxiao/TPM — [ar5iv 2306.03392](https://ar5iv.labs.arxiv.org/html/2306.03392)
- CREAD（arXiv 2401.07521，2024-01-15，Kuaishou Technology）：分桶分类 + 误差自适应离散化 + 连续值恢复；公开数据 **KuaiRec** 与 CIKM，工业数据约 60 亿/日曝光；KuaiRec XAUC WLR 0.5483 / D2Q 0.5677 / CREAD 0.6009，MAE 3.5722/3.3090/3.2150；工业 XAUC 0.6323/0.6423/0.6459；线上观看时长 +0.29%；页面无代码、无会议信息（AAAI 2024 `[未验证]`） — [arXiv 2401.07521 HTML](https://arxiv.org/html/2401.07521); [abs](https://arxiv.org/abs/2401.07521)
- 唯一在 **KuaiRand** 上横向比较 D2Q/TPM/CREAD 的快手论文是 EXUM（见问题 2） — [arXiv 2504.07575](https://arxiv.org/html/2504.07575)

**多任务排序与融合（HoME / GRADE）**
- HoME（arXiv 2408.05430，2024-08-10，"work in progress"，快手）：针对 MoE 的 expert collapse / degradation / underfitting，提出层级多门专家；**仅快手内部数据流**（4 亿用户、每日 500 亿日志）；指标 AUC 与 GAUC（按用户日志占比加权，作者称"最重要的离线指标"）；Table 1 GAUC(%)：MMoE Click 69.38 / Long-view 77.04 / Eff-view 71.90 / Like 84.85 / Comment 78.55 / Collect 80.12 / Forward 76.75 / Follow 84.30；PLE* 69.92 / 77.24 / 72.14 / 85.15 / 78.82 / 80.57 / 77.22 / 84.80；**HoME 69.98 / 77.42 / 72.34 / 85.23 / 79.03 / 80.77 / 77.42 / 84.87**；线上人均播放时长 +0.311%（快手单列）/ +0.474%（极速版）/ +0.169%（双列）；无代码 — [arXiv 2408.05430 HTML](https://arxiv.org/html/2408.05430v1); [abs](https://arxiv.org/abs/2408.05430)
- GRADE（arXiv 2510.07919，2025-10-09，快手商城搜索）：critic-free GRPO + Dirichlet 探索做个性化多任务融合权重；仅线上 A/B：CTR +0.595%、CVR +1.193%、OPM +1.788%、订单 +1.568%；无公开数据、无代码 — [arXiv 2510.07919](https://arxiv.org/abs/2510.07919)
- 常被引用的多任务融合公式 f(o|α)=Σ αᵢ log(oᵢ+βᵢ) + batch RL 来自**腾讯**的 RL-MTF（arXiv 2208.04560），不是快手 — [arXiv 2208.04560](https://arxiv.org/pdf/2208.04560)

### Inferences
- "北极星"分层建议：排序精度口径（AUC/GAUC、多任务 GAUC 表）看 TWIN 与 HoME——它们的 GAUC 定义（按用户样本数加权）就是本项目 `kurec/metrics.py` 应采用的工业约定；观看时长回归看 D2Q→TPM→CREAD→EXUM 的 MAE/XAUC 线，EXUM 是唯一给出 KuaiRand 数字的快手论文；生成式路线看 HSTU（有开源与公开数据数字）与 OpenOneRec（有开源权重与 benchmark，但没有 KuaiRand）。
- 快手主线论文（OneRec/TWIN/HoME/GRADE）无法在 KuaiRand 上复现其绝对数字，只能复现"相对结论"（如 PLE > MMoE 的 GAUC 排序、长序列 > 短序列）。

### Gaps
- OneRec-Think 所谓"public benchmarks"具体是哪些数据集未从 abs 页得到。
- HoME 的会议归属（搜索摘要称 KDD 2025）和 CREAD 的会议（AAAI 2024）均未从 arXiv 页面确认。
- D2Q 的代码仓库 github.com/MorganSQ/Ks-D2Q 是否仍存在未验证。
- Kuaishou 多任务融合的"ranking formula"原文（DataFunTalk 2024 分享）只有摘要，无公开论文。

## 问题 4：有没有在 KuaiRand-1K 上做 GBDT / CTR 基线的 Kaggle 或 GitHub 工作，发现了什么？

### Takeaway
没有任何"框架级"的 KuaiRand GBDT 基线；Kaggle 上只有数据镜像和零星个人 notebook（内容不可读）。GitHub 上 2025–2026 年涌现出一批个人/黑客松仓库（TikTok/ByteDance TechJam 2026 以 KuaiRand-Pure 为赛题），其中用 LightGBM 的有 wmyh-0416（Pure 粗排）与 ChengYu2002（1K/27K，LightGBM 为可选粗排）；它们和 starter kit 的共同发现是：静态特征与容量收益极小，用户内排序指标下用户侧特征无效，序列建模与排序损失才是增量来源。

### Cited Findings
- GitHub `gh search repos KuaiRand`（2026-10-14）返回 40+ 个仓库，绝大多数更新于 2026-08 至 2026-10，星数 0–17；明确标注 TechJam 的有 `yurunzzz/ByteRush--TechJam`、`rbrishi15/kuairand-agent`、`7brayden/kuairand-agent`、`OwenWen00/bytedance-techjam-2026-kuairand`、`wushi2333/techjam2026-recsys-agent`、`heyitsjshere/techjam26` 等，均围绕 KuaiRand-Pure 的"autonomous ML research agent"赛道 — 本机 gh CLI 结果；示例 [Govin8/kuairand-research-agent](https://github.com/Govin8/kuairand-research-agent)
- TechJam 赛道的官方基线为 **FM（numpy 实现）**，而非 GBDT；starter kit 明确"要打败的是 FM 这一行"（test primary 0.5946） — [avinazz3/kuairand-starter-kit](https://github.com/avinazz3/kuairand-starter-kit)
- wmyh-0416/kuairand-short-video-recommender（8 stars）：KuaiRand-Pure；多路召回（popular/itemcf/twotower/graph_emb/FAISS）→ **LightGBM 预排序**（`scripts/04_train_prerank.py`，`configs/prerank.yaml`）→ DIN 多任务精排 → 规则重排 → FastAPI 服务 + 离线 A/B 模拟 + 冷启动分析；严格时间切分（train ≤20220424 / val 0425–0430 / test ≥0501）与"point-in-time feature"原则；README 不含指标数字 — [仓库](https://github.com/wmyh-0416/kuairand-short-video-recommender)
- ChengYu2002/kuairand-multistage-recsys：1K 开发 / 27K 抽样主实验；按**用户**抽样（禁止按行随机抽样）；Global Temporal Split；Day T 样本只用 Day T-1 及更早日志的 user/item/author/tag 聚合特征；官方每日统计文件不直接作特征；LightGBM 粗排标为 P1 可选；排序指标 AUC/GAUC/PCOC/校准 — [仓库](https://github.com/ChengYu2002/kuairand-multistage-recsys)
- TommyYoungtc/kuairand-longseq-rec：KuaiRand-1K（Pure 调试）；双塔召回 + SIM 式长序列精排 + caption 语义 + MMoE；自报 GAUC 见问题 2；BPR 辅助损失贡献 +0.8pt — [仓库](https://github.com/TommyYoungtc/kuairand-longseq-rec)
- peihhss-blip/KuaiRankLab：KuaiRand-1K；计划 LR 基线 → DeepFM/DCN/DIN/MMoE；README 无结果 — [仓库](https://github.com/peihhss-blip/KuaiRankLab)
- Overthemoonzz/KuaiRand-MultiTask-Ranking：`task_name=kuairand_1k`；六任务 `is_click is_like is_comment is_follow is_forward long_view`，`pos_weight 1/10/20/40/40/1`，Focal Loss 处理稀疏行为，OPE（Optimized Private Expert）+ aWELv 式可学习融合权重；无结果数字 — [仓库](https://github.com/Overthemoonzz/KuaiRand-MultiTask-Ranking)
- ShiningBrightLike/Recommendation_KuaiRand（17 stars，中文）：Pure；TensorFlow 2.19；`mlp/dcn/senet × mmoe/shared_bottom/ple_cgc/single_task/logistic`；当前候选冠军 `mmoe+senet`；默认流程**不接入 `log_random`**；候选比较只读 val，test 仅用于锁定后确认 — [仓库](https://github.com/ShiningBrightLike/Recommendation_KuaiRand)
- Scenario-Wise-Rec 在 1K 上的做法（`is_click`，仅用 4/22–5/08 日志，随机 8:1:1）是目前唯一有论文背书的 1K CTR 数字（AUC≈0.78），但其随机切分与本项目时间切分不可比 — [load_data_1k.py](https://raw.githubusercontent.com/Xiaopengli1/Scenario-Wise-Rec/main/scripts/data/kuairand/load_data_1k.py)
- Kaggle：`annanet/kuairand-1000` 的 usability 仅 0.24、92 次下载，`arashnic` 的 Pure 镜像 220 次下载；notebook 搜索未见任何标题含 LightGBM/CTR/GBDT 的 KuaiRand 工作（见问题 1 的 kernel 列表） — Kaggle CLI 结果；[annanet/kuairand-1000](https://www.kaggle.com/datasets/annanet/kuairand-1000)

### Inferences
- 本项目"LightGBM 滚动/目标编码特征 → 深度 CTR → 序列 → 多任务 → 无偏评估"的主线在公开仓库里没有完整先例；最接近的两个（ChengYu2002、wmyh-0416）都没有把 `log_random` 纳入评估，也没有发布 GBDT 数字，因此本项目能填补的空白是：同一时间切分下 GBDT vs 深度 vs 序列的 GAUC 对照 + test-random 并排。
- 各仓库都独立重新发明了"T-1 特征快照 / point-in-time"原则，说明 KuaiRand 的 `video_features_statistic` 日统计文件存在泄漏风险，本项目 CLAUDE.md 排除它是合理的。

### Gaps
- 没有任何来源给出 KuaiRand-1K 上 LightGBM 的 AUC/GAUC 数字；Govin8 安装了 lightgbm 但 README 未写 GBDT 结果（其 RESULTS.md 未抓取）。
- Kaggle notebook 正文（`romantishin/nfarec-kuairand`、`kongxinss/shadowrec-*`、`limitiao/mf-sample`）经 WebFetch 只返回标题，无法确认模型与指标。
- TechJam 2026 官方赛题页（Devpost）返回 403，赛道规则与官方基线只能从参赛仓库复制的 starter kit 反推。

## 问题 5（对应目标 c）：GAUC 计算库与曝光日志 CTR 基线的实践配方

### Takeaway
GAUC 没有统一实现：FuxiCTR、EasyRec、Elliot、TechJam `evaluate.py`、TWIN/HoME 论文在"跳过全正/全负用户"上一致，但在加权方式上分为按样本数（FuxiCTR、TWIN、HoME）、按正例数（TechJam）、简单平均（Elliot、FuxiCTR 的 avgAUC；EasyRec 三种可选）。本项目 `kurec/metrics.py` 需要显式写明口径并在实验日志中标注。

### Cited Findings
- FuxiCTR `fuxictr/metrics.py`：`gAUC` 按 `group_id` 分组，`if np.sum(y_true) > 0 and np.sum(y_true) < len(y_true)` 才计算，否则返回 `(0, 0)`（权重 0）；返回 `(auc * n_samples, n_samples)`，最终 Σ(auc·n)/Σn 即**按样本数加权**；`avgAUC` 同样跳过但等权；`AUC`/`logloss` 为 sklearn 全局；`NDCG@k` 通过 `eval(metric)` 解析名字，`"NDCG@5"` 会被当作矩阵乘法报错（实现缺陷） — [metrics.py](https://raw.githubusercontent.com/reczoo/FuxiCTR/main/fuxictr/metrics.py)
- EasyRec `easy_rec.python.core.metrics.gauc`：按 user id 分组，`reduction` 支持 `mean`、`mean_by_sample_num`、`mean_by_positive_num` 三种 — [easyrec metrics](https://easyrec.readthedocs.io/en/latest/_modules/easy_rec/python/core/metrics.html)
- Elliot `GAUC`：按 DIN 论文（Zhou et al., KDD'18）定义，逐用户算 AUC 后在有相关物品的用户上平均 — [elliot gauc](https://elliot.readthedocs.io/en/stable/_modules/elliot/evaluation/metrics/accuracy/AUC/gauc.html)
- TechJam `evaluate.py` 口径：GAUC 只统计 `0 < 正例数 < 曝光数` 的用户并**按正例数加权**；nDCG@5 的零正例用户记 0 并计入平均；gain `2^rel − 1`；`(user_id, video_id)` 在 test 中有 3.06% 重复（最多 12 次），故提交必须带 `row_id` — [avinazz3/kuairand-starter-kit](https://github.com/avinazz3/kuairand-starter-kit)
- TWIN 论文：GAUC = 逐用户 AUC 按该用户样本数加权平均；HoME：GAUC 按用户日志占比加权，并称其为"最重要的离线指标" — [ar5iv 2302.02352](https://ar5iv.labs.arxiv.org/html/2302.02352); [arXiv 2408.05430](https://arxiv.org/html/2408.05430v1)
- ShiningBrightLike 仓库在 GAUC/NDCG@K/Recall@K/MAP@K/ECE 之外提供**以用户为重采样单位的 bootstrap 置信区间**，并规定 test 指标不得回流到调参 — [仓库](https://github.com/ShiningBrightLike/Recommendation_KuaiRand)
- starter kit 的实证：用户内排序下，用户侧特征的一阶项对分数贡献恒为 0（`item_pop × 用户偏置` 与纯 `item_pop` 分数一位不差），用户特征只能通过与物品侧的交叉项起作用；FM 五种子 std 0.0008，收敛判据 ε=0.002、N=3 — [avinazz3/kuairand-starter-kit](https://github.com/avinazz3/kuairand-starter-kit)
- 各仓库的时间切分实践：starter kit 4/08–4/21 / 4/22–4/28 / 4/29–5/08；wmyh-0416 ≤4/24 / 4/25–4/30 / ≥5/01；ShiningBrightLike 4/08–4/15 / 4/16–4/21 / 4/22–5/08；UniRank 用户内 80/10/10；EXUM 14 天/10 天；Scenario-Wise-Rec 随机 8:1:1 — 见各条目链接
- HSTU 仓库的多反馈编码（位掩码 1/2/4/…/128）是把八个反馈压成一个整数列的可复用技巧，适合在 collate 里按位还原多任务标签 — [preprocess_public_data.py](https://raw.githubusercontent.com/facebookresearch/generative-recommenders/main/generative_recommenders/dlrm_v3/preprocess_public_data.py)

### Inferences
- 建议 `kurec/metrics.py` 实现一个带 `weighting ∈ {sample, positive, none}` 参数的 GAUC，默认 `sample`（与 FuxiCTR/TWIN/HoME 一致），并在实验日志里同时给出 `positive` 加权值以便与 TechJam 基线对比；单元测试应覆盖全正/全负用户被跳过的情形。
- 由于 test 中 `(user_id, video_id)` 对不唯一，GAUC 分组必须按 `user_id`（而不是去重后的 pair），且样本顺序要稳定。

### Gaps
- 未找到 Torch-RecHub、DeepCTR-Torch 自带的 GAUC 实现是否存在及其口径 `[未查]`。
- 没有找到任何公开的"LightGBM + 滚动/目标编码特征在 KuaiRand 上"的具体特征清单或数字；所有 LightGBM 使用者（wmyh-0416、ChengYu2002、Govin8）都未公布 GBDT 单独的 GAUC。
