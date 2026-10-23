# KuaiRand 作为实验基准的学术论文调研（2022–2026，按任务分类）

> 调研方法：以 Semantic Scholar 对 KuaiRand 原始论文（arXiv 2208.08696）的前 200 篇引用为种子，逐篇抓取 arXiv 全文核验"是否真的在 KuaiRand 上跑了实验"，并提取版本 / 标签 / 切分 / 指标 / 数字 / 代码。
> 共核验 **33 篇确实使用 KuaiRand 做实验**的论文；另有 **8 篇只引用未使用**（已单列，避免误收）。KuaiRec / KuaiSAR 已排除。
> 标注约定：**[已核验]** = 从论文正文/表格直接读到；**[推断]** = 根据论文给出的统计量反推（如用户数 27,285 → Pure/27K）；**[未核验]** = 仅见于引用列表、未能打开全文。

---

## KQ1：各任务上最常用的模型是什么？哪个版本（1K / Pure / 27K）最常用、为什么？

### Takeaway
在 33 篇已核验论文中，**KuaiRand-Pure 占绝对多数（约 21 篇）**，KuaiRand-1K 约 8 篇，KuaiRand-27K 仅 4 篇。按任务看：CTR/MTL 线上最常见的骨干是 **MMoE / PLE / Shared-Bottom（各约 9 篇）**，单任务骨干以 **DIN、DCN(v2)、DeepFM、AutoInt、FM** 为主，**HSTU 在 2025 年后开始作为统一 baseline 出现**；序列推荐线以 **SASRec（6 篇）、BERT4Rec、GRU4Rec、HSTU、Mamba4Rec** 为主；去偏线以 **IPS / DR / AutoDebias / KD-label / InterD** 为主；watch-time 线以 **D2Q / PCR / WTG(DVR) / D2Co / CWM** 为主。

### Cited Findings

#### 官方数据集定义（用于后文对照）
- KuaiRand 三个版本的官方统计：KuaiRand-27K 常规策略 27,285 用户 / 32,038,725 视频 / 322,278,385 交互，随机策略 27,285 用户 / 7,583 视频 / 1,186,059 交互；KuaiRand-1K 常规 1,000 用户 / 4,369,953 视频 / 11,713,045 交互，随机 1,000 用户 / 7,388 视频 / 43,028 交互；KuaiRand-Pure 常规 27,285 用户 / 7,551 视频 / 1,436,609 交互，随机 27,285 / 7,583 / 1,186,059。 — [kuairand.com](https://kuairand.com/)
- 官方字段定义：`is_click` 在单列 UI 下等于 valid play（duration_ms ≤ 7,000 时 play_time_ms ≥ duration_ms，否则 play_time_ms > 7,000）；`long_view` 同样规则但阈值 18,000 ms；另有 `is_like / is_follow / is_comment / is_forward / is_hate / play_time_ms / duration_ms / is_rand / tab(0–14)` 等；日志文件为 `log_standard_4_08_to_4_21`、`log_standard_4_22_to_5_08`、`log_random_4_22_to_5_08`，官方代码库 https://github.com/chongminggao/KuaiRand。 — [kuairand.com](https://kuairand.com/)
- KuaiRand 原始论文（CIKM 2022 资源论文）：两周内插入 1,186,059 次随机干预、7,583 个随机池视频，记录 12 种反馈。 — [arXiv 2208.08696](https://arxiv.org/abs/2208.08696)

#### 任务 (1)：CTR / 单任务排序（含多场景 CTR）

- **INFNet: A Task-aware Information Flow Network for Large-Scale Recommendation Systems**（arXiv 2025-08，venue 未确认）— [arXiv 2508.11565](https://arxiv.org/abs/2508.11565)。版本：**KuaiRand-Pure 与 KuaiRand-27K 同时使用 [已核验]**。标签：click / like / long-view 三个二分类目标（未写列名，但与官方 `is_click / is_like / long_view` 对应 [推断]）。切分：仅说明在 validation 上选 checkpoint、早停 5 次评估，未说明时间/随机。指标：AUC、gAUC（无 LogLoss），3 seeds 平均。基线：FM, DIN, DIEN, DCNv2, GDCN, WuKong, HSTU, Shared-Bottom, MMoE, OMoE, PLE, STEM。框架：FuxiCTR。**这是目前唯一在 Pure 与 27K 上同时报 DIN/DIEN/DCNv2/HSTU 的 click/long-view AUC+gAUC 完整表**（数字见 KQ3）。代码：未给 INFNet 仓库（用 https://github.com/reczoo/FuxiCTR）。
- **UniRank: Benchmarking Ranking Models for Unified Sequential Modeling and Feature Interaction**（arXiv 2026-07，venue 未确认）— [arXiv 2607.19987](https://arxiv.org/abs/2607.19987)。版本：未注明（描述为"4/08–5/08 随机化日志"）**[未核验版本]**。标签：六个任务 click / follow / like / comment / forward / long view，未给阈值。切分：**按时间排序 80/10/10**，并明确与 user-disjoint 切分对比。指标：AUC、LogLoss（无 GAUC）。模型：15 个"统一序列建模+特征交叉"模型：HiFormer, RankMixer, Zenith, TokenMixer, UniMixer, HeMix, SSR, OneTrans, LONGER, HyFormer, MixFormer, INFNet, EST, TokenFormer, UltraHSTU；DeepFM/DCNv2 仅作为传统基线提及，DIN/DIEN/AutoInt 未跑。click AUC 范围 0.7669（INFNet）–0.7990（TokenFormer），long view AUC 0.7758–0.8157。代码：https://github.com/salmon1802/UniRank。
- **Scenario-Wise Rec: A Multi-Scenario Recommendation Benchmark**（CIKM 2024）— [arXiv 2412.17374](https://arxiv.org/abs/2412.17374)。版本：描述为"1 千用户、4 百万视频、1,100 万交互" → **KuaiRand-1K [推断]**。标签：未说明。切分：多数数据集 8:1:1（未单独说明 KuaiRand）；场景 = 曝光位置（取样本量前 5 的场景）。指标：AUC / Logloss。模型（12 个）：SharedBottom, MMoE, PLE, STAR, SAR-Net, M2M, AdaSparse, ADL, EPNet, PPNet, HAMUR, M3oE。总体 AUC 0.7773（ADL）–0.7821（M2M），Logloss 0.539–0.550。代码：https://github.com/Xiaopengli1/Scenario-Wise-Rec。
- **Crocodile: Cross Experts Covariance for Disentangled Learning in Multi-Domain Recommendation**（CIKM 2024）— [arXiv 2405.12706](https://arxiv.org/abs/2405.12706)。版本：**Kuairand1k [已核验]**。标签：未说明（BCE，报 AUC/gAUC）。域：取样本最多的 5 个域 S0,S1,S2,S4,S6（2.4M/7.8M/0.4M/0.9M/0.2M 曝光）。切分：未说明；去除曝光 < 10 的特征。基线：SharedBottom, MMoE, PLE, ME-MMoE, ME-PLE, STEM, PEPNet, HiNet, STAR, AdaSparse。总体 AUC：Crocodile 0.78683 / gAUC 0.66373；MMoE 0.78594 / 0.66057；PLE 0.78565 / 0.66093；STAR 0.78336 / 0.65652（6 次平均）。代码：未给。
- **LENS: A Staged Design for Interaction Granularity in Sequential CTR Prediction**（arXiv 2026-05，venue 未确认）— [arXiv 2605.25583](https://arxiv.org/abs/2605.25583)。版本：未注明；训练 5.06M 样本，评估 43K 样本（43K 与 KuaiRand-1K 随机策略的 43,028 条完全吻合 → **很可能是 KuaiRand-1K，standard 日志训练、random 日志评估 [推断]**）。标签：未明确列名；评估集正例率 17.41%；历史行为分四类（exposed/non-click、click/valid-play、strong engagement、hate）。**明确指出 standard-log 训练集与 random-log 评估集正例率不同，体现曝光选择偏差。** 指标：仅 AUC。基线：DIN 0.6511, MixFormer 0.6629, OneTrans 0.6622, HyFormer 0.6698, LENS 0.6945（3 seeds）。代码：未给。
- **Beyond Positive Signals: Unlocking Implicit Negative Behaviors for Enhanced Sequential User Modeling**（arXiv 2026-06，venue 未确认）— [arXiv 2606.15252](https://arxiv.org/abs/2606.15252)。版本：未注明。标签：正例 = click / 高完播，负例 = skip / 低完播；KuaiRand 正例率 37.9%（与 `is_click` 均值一致 [推断]）。切分：**KuaiRand 按时间切分**。指标：AUC（5 seeds）。基线（仅正序列 → 混合序列+TAPF）：DIN .6094→.6655, Transformer .6113→.6698, OneTrans .6209→.6623, HyFormer .6201→.6762, MixFormer .6162→.6667；序列长 100，1 epoch。代码：未给。
- **Understanding and Counteracting Feature-Level Bias in Click-Through Rate Prediction**（WWW 2024）— [arXiv 2402.03600](https://arxiv.org/abs/2402.03600)。版本：未注明；16.7k 用户 / 5.1k 物品 / 46 个 tag 组，debiased test 360k 条随机曝光 → **Pure 的过滤子集 [推断]**。标签：**`is_click = 1` 为正例，其余为负**。切分：**按时间顺序切 train/valid/test，并从随机曝光数据中采样 ~10k 作为 debiased validation**；规模 1,036k train / 107k biased valid / 10k debiased valid / 98.2k biased test / 360k debiased test。骨干：FM、NFM。指标：UAUC、NDCG@5、REO@5（无 AUC/LogLoss）。基线：IPW, DecRS, FairGo, Finetune, InterD。debiased test UAUC：Basemodel 0.5748（FM）/0.5735（NFM），Reconstruction 0.5999/0.6003；biased test UAUC 0.6337/0.6359。代码：https://github.com/mitao-cat/feature-level_bias.git。

#### 任务 (2)：多任务 / 多行为排序

- **Touch the Core: Exploring Task Dependence Among Hybrid Targets for Recommendation (HTLNet)**（RecSys 2024）— [arXiv 2403.17442](https://arxiv.org/abs/2403.17442)。版本：**KuaiRand-Pure [已核验]**。任务：click、long view（二分类）+ watch time（回归），未写列名/阈值。切分：**按时间 8:1:1**。指标：AUC/LogLoss（click、long view），NRMSE/NMAE（watch time），10 次平均。基线：DNN, Shared-Bottom, MMoE, PLE, AdaTT, ESMM, AITM, MetaBalance。click AUC：DNN 0.7512, Shared-Bottom 0.7399, MMoE 0.7379, PLE 0.7409, AdaTT 0.7396, ESMM 0.7303, AITM 0.7391, MetaBalance 0.7541, HTLNet 0.7574；long view AUC：0.7540（ESMM）–0.7787（HTLNet），MMoE 0.7645、PLE 0.7694。代码：anonymous.4open.science/r/HTLNet-8B21。
- **Multi-Task Recommendations with Reinforcement Learning (RMTL)**（WWW 2023）— [arXiv 2302.03328](https://arxiv.org/abs/2302.03328)（KDD 2024 "Residual Multi-Task Learner for Applied Ranking" [arXiv 2411.09705](https://arxiv.org/abs/2411.09705) 为同系列）。版本：**Kuairand-1K [已核验]**。任务：CTR / CTCVR（"click 与 convert 二值标签"，未映射到具体列）。切分：**按 timestamp 排序 6:2:2**。指标：AUC、Logloss、session-Logloss。基线：Single, Shared-Bottom, ESMM, MMoE, PLE, D-PLE（DDPG）。CTR AUC：Single 0.7003, Shared-Bottom 0.7018, ESMM 0.7009, MMoE 0.7014, PLE 0.7026, RMTL-PLE 0.7053；CTCVR AUC 0.7310–0.7377。代码：https://github.com/Applied-Machine-Learning-Lab/RMTL（基线库 https://github.com/easezyc/Multitask-Recommendation-Library）。
- **M3oE: Multi-Domain Multi-Task Mixture-of-Experts Recommendation Framework**（SIGIR 2024）— [arXiv 2404.18465](https://arxiv.org/abs/2404.18465)。版本：**KuaiRand-Pure [已核验]**。任务：click、long-view（未定义阈值）。域：按 `tab` 字段分 3 域（7.10% / 89.18% / 3.72%）。切分：8:1:1（未说明随机/时间）。指标：AUC / LogLoss，5 seeds。基线：MLP, Shared-Bottom, MMoE, PLE, AdaTT(-sp) 的 MTL/MDL/MDMT 变体, STAR, M2M。总体 AUC：MLP 62.05, MMOE-MTL 65.05, PLE-MTL 62.74, STAR 64.72, M2M 61.74, M3oE 66.37（×10⁻²）。代码：https://github.com/Applied-Machine-Learning-Lab/M3oE。
- **STEM: Unleashing the Power of Embeddings for Multi-Task Recommendation**（AAAI 2024）— [arXiv 2308.13537](https://arxiv.org/abs/2308.13537)。版本：**KuaiRand1K [已核验]**（1K 用户 / 189K 物品 / 32 字段 / 12 任务；样本 10.9M / 0.39M / 0.42M，合计 11.71M = 1K 全量 [推断]）。任务：8 个任务 A–H，正例率 37.76 / 1.54 / 0.10 / 0.26 / 0.08 / 0.10 / 26.17 / 1.78 %（A ≈ `is_click`，G ≈ `long_view` [推断]）。切分：未说明方式；训练集中出现 < 10 次的特征置默认值。指标：各任务 AUC 与平均 AUC。基线：Single-Task, Shared-Bottom, OMoE, MMoE, PLE, ME-MMoE, ME-PLE, STEM-Net。任务 A AUC 0.7523–0.7555，任务 G 0.7637–0.7658；平均 AUC Single 0.8433, MMoE 0.8437, PLE 0.8435, STEM 0.8480。代码：https://github.com/LiangcaiSu/STEM。
- **SMES: Towards Scalable Multi-Task Recommendation via Expert Sparsity**（KDD 2026）— [arXiv 2602.09386](https://arxiv.org/abs/2602.09386)。版本：**KuaiRand-1K [已核验]**（1,000 用户 / 4,369,953 物品 / ~1.17×10⁷ 样本 / 92 特征 / 12 任务）。任务：**Effective-view（= `valid_play`）、Like、Follow、Comment**。切分：未说明。指标：**AUC 与 GAUC（GAUC 为主指标）**。基线：MMoE, PLE, MoME, HoME, RankMixer。Effective-view AUC/GAUC：MMoE 0.7657/0.6355, PLE 0.7670/0.6363, HoME 0.7672/0.6417, RankMixer 0.7699/0.6419, SMES-L 0.7741/0.6448；Like AUC 0.838–0.918。代码：未给。
- **xMTF: A Formula-Free Model for Reinforcement-Learning-Based Multi-Task Fusion**（WWW 2025）— [arXiv 2504.05669](https://arxiv.org/abs/2504.05669)。版本：27,285 用户 / 32,038,725 物品 → **KuaiRand-27K [推断]**。任务：融合 click / long view / like / follow / comment / share 六路 MMoE 预估分（click 稀疏率 37.93%，share 0.09%）。切分：未说明，用离线模拟器做会话级评估，20 trials。指标：会话总观看时长（秒）。基线：CEM, TD3, BatchRL-MTF, TSCAC, MR-MPL（各两种公式），xMTF 1279.7 vs 最佳基线 TSCAC-2 1194.7。代码：github.com/zxcvbnm678122/xMTF。
- **Sequential Recommendation for Optimizing Both Immediate Feedback and Long-term Retention (DT4IER)**（SIGIR 2024）— [arXiv 2404.03637](https://arxiv.org/abs/2404.03637)。版本：**Kuairand-Pure [已核验]**。标签：即时反馈 = 会话 CTR，留存 = 回访频率；负例 = 两个奖励均 < 0.6。切分：未说明（轨迹长 20，序列 30）。指标：BLEU、ROUGE、HR、NDCG、SB-URS。基线：MMoE, PLE, RMTL-PLE, BERT4Rec, SASRec, DT4Rec。NDCG：MMoE 0.531, PLE 0.534, SASRec 0.732, DT4Rec 0.754, DT4IER 0.852。代码：anonymous.4open.science/r/DT4IER-5837。
- （INFNet、Scenario-Wise Rec、Crocodile 同时包含 Shared-Bottom / MMoE / PLE / STEM 等 MTL 基线，见任务 (1)。）

#### 任务 (3)：序列 / 下一物品推荐（含 HSTU 类生成式、LLM 类）

- **Revisiting Self-attention for Cross-domain Sequential Recommendation (AutoCDSR)**（KDD 2025）— [arXiv 2505.21811](https://arxiv.org/abs/2505.21811)。版本：**KuaiRand-1K [已核验]**。域：按 music type（Type A = "9"，Type B = "4"，其余 Others）。序列：超长序列切成 ≤ 800 的子序列，每段视作一个用户（Type A 5,101 用户）。正例定义：未说明。切分：**leave-one-out**；评估用 50,000 随机负样本。指标：NDCG@10/20、Recall@10/20。基线：SASRec, BERT4Rec（及 _cd 变体）。Type A NDCG@10：SASRec 0.019, BERT4Rec 0.024, BERT4Rec_cd+AutoCDSR+ 0.033。代码：https://github.com/snap-research/AutoCDSR。
- **FuXi-γ: Efficient Sequential Recommendation with Exponential-Power Temporal Encoder and Diagonal-Sparse Positional Mechanism**（KDD 2026）— [arXiv 2512.12740](https://arxiv.org/abs/2512.12740)。版本：25,634 用户 / 7,550 物品 / 1,432,897 行为 / 平均长度 55.9 → **KuaiRand-Pure 过滤后 [推断]**。正例：未说明（"沿用常见做法"）。切分：未说明。训练：sampled softmax，128 负样本。指标：HR@10/50、NDCG@10/50、MRR。基线：LinRec, FLASH, GRU4Rec, SASRec, LRURec, Mamba4Rec, LLaMa, HSTU, FuXi-α, FuXi-β。HR@10：GRU4Rec 0.0954, SASRec 0.1003, HSTU 0.1050, LLaMa 0.1071, FuXi-α 0.1108, FuXi-γ 0.1118（FuXi-γ-Large 0.1137）。代码：https://github.com/Yeedzhi/FuXi-gamma。
- **FuXi-Linear: Unleashing the Power of Linear Attention in Long-term Time-aware Sequential Recommendation**（KDD 2026）— [arXiv 2602.23671](https://arxiv.org/abs/2602.23671)。版本：**Kuairand 27k [已核验]**（27,284 用户 / 131,090 物品 / 97,010,279 交互 / 平均长度 3,555.57）。正例：仅保留无负反馈记录，物品交互 > 100。切分：未说明。指标：NG@10/50、HR@10/50、MRR，全量物品排序。基线：SASRec, RecBLR, Mamba4Rec, TTT4Rec, RetNet, TiM4Rec, HSTU, FuXi-α, FuXi-β。NG@10：SASRec 0.0472, HSTU 0.0534, FuXi-α 0.0543, FuXi-Linear 0.0609。代码：https://github.com/USTC-StarTeam/fuxi-linear。
- **Uncovering Selective State Space Model's Capabilities in Lifelong Sequential Recommendation (RecMamba)**（arXiv 2024-03，venue 未确认）— [arXiv 2403.16371](https://arxiv.org/abs/2403.16371)。版本：平均交互长度 11,811（= 322,278,385 / 27,285）→ **KuaiRand-27K [推断]**。序列：最长 2k / 5k；用户、物品交互 < 3 过滤。切分：**leave-one-out**（n-2 训练目标、n-1 验证、n 测试）。指标：Recall@5/10/20、NDCG@5/10/20。基线：GRU4Rec, LinRec, SASRec。2k：SASRec R@10 0.7857 / N@10 0.6126，RecMamba 0.7652 / 0.5828；5k：SASRec 0.7370 / 0.5468，RecMamba 0.7733 / 0.5951。代码：https://github.com/nancheng58/RecMamba。
- **Improving Sequential Recommenders through Counterfactual Augmentation of System Exposure (CaseRec)**（SIGIR 2025）— [arXiv 2504.13482](https://arxiv.org/abs/2504.13482)。版本：**KuaiRand-Pure [已核验]**。正例：**clicked = 交互，非 click = 曝光未交互**。切分：8:1:1 + "cross-validation"；去偏实验 **在 KuaiRand-15policies 训练、KuaiRand-Random 作 valid/test**。指标：Recall@5/10/20、NDCG@5/10/20。基线：GRU4Rec, SASRec, BERT4Rec, CORE, FEARec, IPS, RelMF, DRO, DT, SQN。15policies 上 NG@10：GRU4Rec 0.0566, SASRec 0.0499, BERT4Rec 0.0423, CaseRec-S 0.1350；Random 上 NG@10：SASRec 0.0011, CaseRec-R 0.0077。代码：https://github.com/ZiqiZhao1/CaseRec。
- **LLM4Rerank: LLM-based Auto-Reranking Framework for Recommendations**（WWW 2025）— [arXiv 2406.12433](https://arxiv.org/abs/2406.12433)。版本：**KuaiRand-Pure [已核验]**（过滤后 102,433 交互 / 10,494 用户 / 7,583 物品）。正例：未说明。切分：**leave-one-out**；GMF 产生 20 候选。指标：HR、NDCG、α-NDCG（多样性用 `upload_type`）、MAD（公平性按时长 60,000 ms 切）。基线：GMF, DLCM, PRM, MMR, FastDPP, FairRec, RankGPT, GoT；LLM 骨干 Llama-2-13B。NDCG：PRM 0.3904, RankGPT 0.2910, GoT 0.3198, LLM4Rerank-A 0.4229。代码：anonymous.4open.science/r/LLM4Rerank-5EA2。
- （UniRank 的 UltraHSTU、INFNet 的 HSTU 基线、FuXi 系列的 HSTU 为目前 KuaiRand 上的 HSTU 类结果。）

#### 任务 (4)：去偏 / 无偏学习 / 离线策略评估（利用随机曝光子集）

- **ConAlign: Conditional Alignment Framework for Balancing Biased and Unbiased Recommendation**（RecSys 2026）— [arXiv 2607.24092](https://arxiv.org/abs/2607.24092)。版本：自称 **KuaiRand-Pure**，但描述为"1,000 用户与 7,388 视频"——7,388 恰为 1K 随机策略物品数，**版本存疑 [已核验描述，推断矛盾]**。标签：预测 **`is_click`**（单列 UI 即 valid_play，7,000 ms 阈值）。切分：**按时间：4/22–5/08 共 17 天，前 14 天训练（biased + unbiased 同时训练）、第 15 天验证、最后 2 天测试**。指标：UAUC、NDCG@5（分别在 biased 与 unbiased 测试集上报告）。基线：MF, MF-IPS, MF-DR, CausE, KD-label, AutoDebias, InterD, KD-Debias。unbiased UAUC：MF 0.5622, MF-IPS 0.5418, MF-DR 0.4664, CausE 0.5422, KD-label 0.6010, AutoDebias 0.5958, InterD 0.6251, KD-Debias 0.5675, ConAlign 0.6372；biased UAUC 0.5627–0.6190。代码：https://github.com/JcZhangzz/ConAlign。
- **Off-Policy Evaluation for Semantic ID Recommenders: Does the Model's Own Code Hierarchy Help?**（arXiv 2026-08，venue 未确认）— [arXiv 2608.28905](https://arxiv.org/abs/2608.28905)。版本：**KuaiRand-Pure 的随机曝光切片 [已核验]**（~1.19M 交互、~7.6K 物品，取每半边 ≥ 20 次曝光的 7,339 物品）。用法：**把随机日志对半分，一半估各物品点击率定义策略，一半作评估真值；奖励 Bernoulli(q_eval)，上下文无关 bandit**；oracle 价值 0.499。估计器：IPS, SNIPS（item 级）；MIPS, SNIPS, DM, OffCEM（code-cluster 级）；Policy Convolution。指标：相对 oracle 的 RMSE（200 seeds）。M=5000 时 RMSE：IPS_item 1.57, SNIPS_item 0.155, SNIPS_hier 0.087, DM_hier 0.087, PC(h=0.1) 0.076。代码：未给。
- **Mitigating Dual Latent Confounding Biases in Recommender Systems (IViDR)**（arXiv 2024-10，venue 未确认）— [arXiv 2410.12451](https://arxiv.org/abs/2410.12451)。版本：23,533 用户 / 6,712 物品 / 1,413,574 有偏 + 954,814 无偏交互 → **KuaiRand-Pure 过滤后 [推断]**。标签：二值反馈 r_ui（BCE）。切分：见附录 E.1（未读到）。指标：NDCG@5、RECALL@5（10 次平均）。基线：MF, MF-WF, IPS, RD-IPS, InvPref, DDCF-MF, IV4R-MF, iDCF。NDCG@5：MF 0.3732, IPS 0.3698, iDCF 0.4080, IViDR 0.4161。代码：未给。
- **Not All Videos Become Outdated: Short-Video Recommendation by Learning to Deconfound Release Interval Bias (LDRI)**（RecSys 2024）— [arXiv 2408.17332](https://arxiv.org/abs/2408.17332)。版本：**KuaiRand-Pure 与 KuaiRand-1K 同时使用 [已核验]**。标签：二值"正反馈"，未写列名。切分：**Pure 随机 6:1:3；1K 按日期——前 20 天训练、随后 3 天验证、其余测试**。骨干：DeepFM, NFM, AFM。基线：TCCM, TaFR, DCR-MoE。指标：Recall/MAP/NDCG/HR@K（Pure K∈{5,10}，1K K∈{300,500}），无 AUC。Pure Top-5 NDCG：NFM 0.2171 → NFM+LDRI 0.2237。代码：https://github.com/ECNU-Text-Computing/LDRI。
- （CaseRec、feature-level bias（WWW 2024）、LENS 也直接用 random 日志评估，见上。）

#### 任务 (5)：强化学习 / 长期参与 / 留存

- **KuaiSim: A Comprehensive Simulator for Recommender Systems**（NeurIPS 2023 Datasets & Benchmarks）— [arXiv 2309.12645](https://arxiv.org/abs/2309.12645)。版本：**KuaiRand-Pure [已核验]**。用户响应模型：对每种即时反馈用 point-wise BCE 预训练；正反馈 click / view time / like / comment / follow / forward，负反馈 hate（/leave），论文对信号数（7 或 8）表述不一致。三级任务与基线：请求级 CF, ListCVAE, PRM；会话级 A2C, SA2C, DDPG, TD3, HAC；跨会话留存 CEM, TD3, RLUR。指标：depth、avg/total reward、coverage、ILD；return day、retention。会话级 total reward：A2C 8.39, SA2C 8.95, TD3 9.43, DDPG 10.09, HAC 10.17；留存：CEM retention 0.572, TD3 0.581, RLUR 0.607。代码：https://github.com/Applied-Machine-Learning-Lab/KuaiSim。
- **Modeling User Retention through Generative Flow Networks (GFN4Retention)**（KDD 2024）— [arXiv 2406.06043](https://arxiv.org/abs/2406.06043)。版本：**Kuairand-Pure [已核验]**（27,285 用户 / 7,551 物品 / 1,436,609 交互）。模拟器：KuaiSim 留存模拟器。奖励：即时奖励 = 反馈加权和；留存奖励 = 回访频率。指标：Return Time、Retention、Click/Long View/Like Rate。基线：CEM, DIN, TD3, SAC, RLUR。Return Time：TD3 2.382, SAC 2.373, DIN 1.947, CEM 1.889, RLUR 1.786, GFN4Retention 1.496；Retention 0.150–0.163。代码：https://github.com/Applied-Machine-Learning-Lab/GFN4Retention。
- **EasyRL4Rec: An Easy-to-use Library for Reinforcement Learning Based Recommender Systems**（SIGIR 2024）— [arXiv 2402.15164](https://arxiv.org/abs/2402.15164)。版本：库内置 KuaiRand 环境，Table 2 统计 train 26,210 用户 / 7,538 物品 / 1141.6k，test 27,285 / 7,583 / 1186.1k（即 **15policies 训练、random 测试的 Pure [推断]**）；但论文主实验（§7.1.1）只在 Coat / MovieLens / KuaiRec 上跑，**未报 KuaiRand 数字 [已核验]**。代码：https://github.com/chongminggao/EasyRL4Rec。
- （RMTL、xMTF、DT4IER 亦属 RL 路线，见任务 (2)。）

#### 任务 (6)：watch-time / play-time 预测与时长偏差

- **Uncovering User Interest from Biased and Noised Watch Time (D2Co)**（RecSys 2023）— [arXiv 2308.08120](https://arxiv.org/abs/2308.08120)。版本：**KuaiRand-pure [已核验]**；视频时长 ≤ 4 min，26,988 用户 / 6,598 视频 / 1,266,560 交互。标签：评估用兴趣标签 r = 1 当 (d ≤ 18 s 且 w = d) 或 (d > 18 s 且 w > 18 s)（与官方 `long_view` 规则一致 [推断]）；D2Q 用 60 个等频时长桶。切分：**前 14 天训练 / 中 7 天验证 / 后 10 天测试**。骨干：FM, DeepFM, AutoInt。基线：Watch Time, PCR, D2Q, WTG(DVR), -denoise 变体, Oracle。指标：**GAUC**、nDCG@1/3/5。DeepFM GAUC：Watch Time 0.593, PCR 0.628, D2Q 0.635, WTG 0.635, D2Co(S) 0.656, Oracle 0.666。代码：https://github.com/hyz20/D2Co.git。
- **Counteracting Duration Bias in Video Recommendation via Counterfactual Watch Time (CWM)**（KDD 2024）— [arXiv 2406.07932](https://arxiv.org/abs/2406.07932)。版本：**KuaiRand-pure [已核验]**，视频 ≤ 400 s，完播率 17.5%。切分：**14 / 7 / 10 天**。骨干：FM, DCN, AutoInt。基线：VR, PCR, WLR, D2Q, WTG, D2Co, NDT, VLDRec, DCR, CVRDD。指标：MAE、XAUC（watch time）；AUC、nDCG@3（相关性排序）。DCN 骨干：MAE D2Q 18.131 / CWM 17.420，XAUC 0.649 / 0.715；排序 AUC D2Co 0.730 / CWM 0.735 / Oracle 0.745。代码：https://github.com/hyz20/CWM.git。
- **Conditional Quantile Estimation for Uncertain Watch Time in Short-Video Recommendation (CQE)**（arXiv 2024-07，venue 未确认）— [arXiv 2407.12223](https://arxiv.org/abs/2407.12223)。版本：**KuaiRand-pure [已核验]**（同 D2Co 统计量）。标签：同 D2Co 的 18 s 规则；PCR/WTG 标签中 < 5 s 视为 0。骨干：DeepFM, AutoInt。基线：MSE、加权 CE（PCR/WTG/D2Co 三种标签）。指标：GAUC、nDCG@1/3/5。DeepFM+D2Co 标签：CE 0.656 → CDE-CQE 0.662 GAUC。代码：未给。
- **Relative Advantage Debiasing for Watch-Time Prediction in Short-Video Recommendation (RAD)**（AAAI 2026）— [arXiv 2508.11086](https://arxiv.org/abs/2508.11086)。版本：**KuaiRand-Pure [已核验]**。切分：**按时间滑动切点 79.6% / 8.7% / 11.6%**，valid/test 用户须在 train 出现；26,592 用户 / 7,146 物品 / 1,384,425 交互。骨干：MLP, DCN, DCN-V2, GDCN。基线：VR, PCR, WLR, WTG, D2Co, D2Q, CWM, CQE（TPM/CREAD 仅在 related work）。指标：MAE、XAUC、XGAUC。MLP 骨干 XAUC：VR 0.6781, D2Q 0.6888, D2Co 0.6978, CWM 0.7096, CQE 0.7000, RAD-UV 0.7178；MAE D2Q 19.763 / RAD 18.050。代码：未给。
- **FlowTime: Towards Continuous Generative Watch Time Prediction via Flow-based Personalized Priors**（KDD 2026）— [arXiv 2606.01352](https://arxiv.org/abs/2606.01352)。版本：**KuaiRand-Pure [已核验]**（27,285 用户 / 7,583 物品 / 1,186,059 曝光，即随机策略切片）。特征沿用 EasyRL4Rec（user_id, onehot_feat0~17, item_id, duration, feat0~3）。切分："原始工作提供的标准时间切分"。指标：MAE、XAUC、PDF-U、PDF-I。**基线含 TPM 与 CREAD**：VR 22.15/0.6429, D2Q 19.43/0.6715, D2Co 20.79/0.6547, CWM 19.64/0.6668, EGMN 19.32/0.6682, DIFL 19.32/0.6708, **TPM 22.60/0.6303, CREAD 19.81/0.6678**, PTPM 20.66/0.6679, SWaT 22.34/0.6515, GR 19.27/0.6682, FlowTime 19.10/0.6751（MAE/XAUC，5 次平均）。代码：https://github.com/snailma0229/TimeRec.git。
- **Exploiting Fine-Grained Skip Behaviors for Micro-Video Recommendation**（AAAI 2025）— [arXiv 2504.03107](https://arxiv.org/abs/2504.03107)。版本：**KuaiRand-Pure [已核验]**（Table 1 标为 Random policy）。标签：y=1 完播，y=0 跳过；5 s 内跳过视为负例。切分：**按用户随机 6:2:2**，7 次重复。指标：P/R/MAP/NDCG@3/5。基线：FRAME, LightGT, BM3。NDCG@5：BM3 0.495, FRAME 0.604, LightGT 0.402, Proposed 0.637。代码：未给。
- （HTLNet 同时把 watch time 作为回归任务，NRMSE 0.894–0.898。）

#### 只引用、未在 KuaiRand 上做实验（已核验，应排除）
- Debias Can Be Unreliable（WWW 2025）仅在 Yahoo!R3 与 KuaiRec 上实验。 — [arXiv 2409.04810](https://arxiv.org/abs/2409.04810)
- Generative Regression Based Watch Time Prediction（WWW 2025）使用 KuaiRec、CIKM16 与工业数据，基线 VR/WLR/D2Q/TPM/CREAD。 — [arXiv 2412.20211](https://arxiv.org/abs/2412.20211)
- Scaling New Frontiers: Insights into Large Recommendation Models（2024）在 §5.1.1 列出 KuaiRand-27k，但结果表只有 ML-1M / ML-20M / AMZ-Books / CIKM / IJCAI / AMZ-MD。 — [arXiv 2412.00714](https://arxiv.org/abs/2412.00714)
- Multi-Granularity Distribution Modeling for Watch Time (EGMN)（RecSys 2025）用 KuaiRec / WeChat / CIKM / Indust。 — [arXiv 2508.12665](https://arxiv.org/abs/2508.12665)
- Enhancing Sequential Recommendation with World Knowledge from LLMs（2025）用 Amazon Beauty/Fashion。 — [arXiv 2511.20177](https://arxiv.org/abs/2511.20177)
- Where to Explore（2025）用 Tubi 平台自有随机数据。 — [arXiv 2512.14733](https://arxiv.org/abs/2512.14733)
- From Click Modeling to Offline and Off-Policy Evaluation in Carousel Recommendation（RecSys 2026）用 RecGaze 眼动数据。 — [arXiv 2608.22022](https://arxiv.org/abs/2608.22022)
- On the Reliability of Sampling Strategies in Offline Recommender Evaluation（RecSys 2025）摘要页未提 KuaiRand（"fully observed dataset" 更可能是 KuaiRec）；全文 HTML 404，**未核验**。 — [arXiv 2508.05398](https://arxiv.org/abs/2508.05398)

#### GitHub 上的 KuaiRand 代码库（搜索 "KuaiRand"，共 77 个匹配，按 star 排序前 18）
- 官方 chongminggao/KuaiRand（167★）；ShiningBrightLike/Recommendation_KuaiRand（17★，中文推荐算法练习）；wmyh-0416/kuairand-short-video-recommender（8★，ANN 召回 + 排序 + FastAPI + A/B 模拟）；hamzaakmal98/Pareto-Multi-Objective-RecSys（3★，多任务 + Pareto 重排）；chendi-Shi/kuairand-offline-rl（离线 contextual bandit on KuaiRand-Pure）；TommyYoungtc/kuairand-longseq-rec 等。 — [GitHub API search](https://api.github.com/search/repositories?q=KuaiRand&sort=stars&order=desc&per_page=40)
- ChengYu2002/kuairand-multistage-recsys：全局时间切分、T-1 特征快照、双塔召回 + MMoE/PLE 排序，但结果表为空。 — [GitHub](https://github.com/ChengYu2002/kuairand-multistage-recsys)

### Inferences
- **版本选择的逻辑**：Pure（1.4M 常规 + 1.2M 随机，27K 用户全量随机切片）体量小、随机曝光覆盖所有用户，因而被 CF/去偏/watch-time/RL-模拟器路线一致采用（KuaiSim 明确"specifically choose KuaiRand-Pure"，RAD 称"as recommended by prior work"）；1K 保留 92 个特征与完整 12 种反馈，适合特征丰富的 CTR/MTL（STEM、SMES、RMTL、Crocodile）；27K 只在需要超长序列（RecMamba 平均 11,811、FuXi-Linear 平均 3,556）或超大物品集（xMTF 3,200 万物品）时使用。
- **MTL 论文几乎没有一篇与另一篇可直接对比**：同为 KuaiRand-Pure + click/long-view，HTLNet（时间 8:1:1）MMoE click AUC 0.738，INFNet MMoE click AUC 0.764，M3oE 总体 AUC 0.65——差异来自切分方式、特征集与是否加序列特征，而非模型。
- HSTU 类模型在 KuaiRand 上的表现并不稳定优于传统模型：INFNet 表中 HSTU 在 Pure 上 click AUC 0.7709（第二梯队），在 27K 上仅 0.7293（低于 MMoE 0.7686）；UniRank 的 UltraHSTU click AUC 0.7744 排在 15 个模型中后段。
- LENS 与 Beyond Positive Signals 两篇 2026 年工作都把 DIN 作为"序列 CTR"锚点基线，且 DIN 在 random-log 评估上 AUC 仅 0.65，远低于 standard-log 评估（0.72–0.78），印证随机曝光评估显著更难。

### Gaps
- UniRank、Beyond Positive Signals、Scenario-Wise Rec、Crocodile、IViDR 均未注明 KuaiRand 版本，部分只能靠统计量反推。
- STEM 的 8 个任务 A–H 与 SMES 之外的多数 MTL 论文都没有给出具体反馈列名，"long view" 阈值是否沿用官方 18 s 规则无法确认。
- Semantic Scholar 引用列表中还有大量疑似使用 KuaiRand 但本次未能打开全文的论文：ROLeR（CIKM 2024, arXiv 2407.13163）、DARLR（SIGIR 2025, arXiv 2505.07257）、EDT4Rec（KDD 2024, arXiv 2406.00725）、Reward Balancing Revisited（WWW 2025, arXiv 2506.22112）、Policy-Guided Causal State（WWW 2025, arXiv 2502.02327）、TiM4Rec（arXiv 2409.16182）、DP-Rec（RecSys 2026, arXiv 2609.32215）、MARS（arXiv 2610.07505）、HierRec（CIKM 2024）、AutoMTL-NAS（KDD 2024）、Structured Task Alignment（KDD 2026）、SCOPE（SIGIR 2026）、Multi-teacher KD for debiasing with uniform data（ESWA 2025, DOI 10.1016/j.eswa.2025.126808）、Meta-Learning for Debiasing using Simulated Uniform Data（BigData 2024）、Debiased Recommendation via Wasserstein Causal Balancing（TOIS 2025）、A Novel Shadow Variable Catcher（ICDM 2024）、Mitigating Latent Confounding Bias（CIKM 2025）、SELF（CIKM 2024, arXiv 2412.08516）、Segment-level User Dynamic Interests（SIGIR 2025, arXiv 2504.04237）、User Immersion-aware Short Video Rec（TOIS 2025）、HyperZero（KDD 2025）、SIGformer（SIGIR 2024）、LIME（arXiv 2510.18239）、DADF（arXiv 2605.17863）、DiffoR（KDD 2026）。这些均 **[未核验]**。 — [Semantic Scholar citations of 2208.08696](https://api.semanticscholar.org/graph/v1/paper/arXiv:2208.08696/citations?fields=title,year,venue,externalIds&limit=200)
- Papers with Code 的 KuaiRand 数据集页已下线（302 跳转到 HuggingFace trending），无法获得其 benchmark 汇总。

---

## KQ2：典型的标签定义与切分协议是什么？是否存在"事实标准"？

### Takeaway
不存在统一协议。可归纳出三类主流做法：(a) **watch-time 路线的"14 / 7 / 10 天"时间切分 + 18 s 兴趣标签**（D2Co 首创，CWM、CQE 沿用）；(b) **CTR/MTL 路线的按时间 8:1:1 或 6:2:2**（HTLNet、UniRank、RMTL）；(c) **去偏路线的"15policies 训练 → random 评估"**（CaseRec、ConAlign、feature-level bias、LENS、EasyRL4Rec 内置环境）。序列推荐路线则沿用 leave-one-out（AutoCDSR、RecMamba、LLM4Rerank）。正样本定义上，**凡明确写出的几乎都是 `is_click`**（feature-level bias、ConAlign、CaseRec）；long_view 多数论文直接用列名未复述阈值。

### Cited Findings
- 官方 `is_click` 在单列 UI = valid play（7 s 规则），`long_view` = 18 s 规则。 — [kuairand.com](https://kuairand.com/)
- D2Co 的兴趣标签 r=1 ⇔ (d ≤ 18 s 且 w = d) 或 (d > 18 s 且 w > 18 s)，"接近 Valid Viewing"；切分前 14 / 中 7 / 后 10 天；视频 ≤ 4 min。 — [arXiv 2308.08120](https://arxiv.org/abs/2308.08120)
- CWM 沿用 14/7/10 天切分，视频 ≤ 400 s；兴趣标签改用 70 分位数规则。 — [arXiv 2406.07932](https://arxiv.org/abs/2406.07932)
- CQE 沿用 D2Co 的 18 s 规则与数据统计。 — [arXiv 2407.12223](https://arxiv.org/abs/2407.12223)
- RAD 按时间滑动切点 79.6/8.7/11.6%，并要求 valid/test 用户出现在 train。 — [arXiv 2508.11086](https://arxiv.org/abs/2508.11086)
- HTLNet：按时间 8:1:1，click + long view + watch time。 — [arXiv 2403.17442](https://arxiv.org/abs/2403.17442)
- UniRank：按时间 80/10/10，并明确反对 user-disjoint 切分。 — [arXiv 2607.19987](https://arxiv.org/abs/2607.19987)
- RMTL：按 timestamp 6:2:2。 — [arXiv 2302.03328](https://arxiv.org/abs/2302.03328)
- M3oE：8:1:1（未说明随机/时间），域 = `tab`。 — [arXiv 2404.18465](https://arxiv.org/abs/2404.18465)
- Feature-level bias：`is_click = 1` 为正；时间切分 + 从随机曝光采样 10k 作 debiased valid，360k 作 debiased test。 — [arXiv 2402.03600](https://arxiv.org/abs/2402.03600)
- ConAlign：预测 `is_click`；4/22–5/08 共 17 天，前 14 天训练、第 15 天验证、最后 2 天测试，biased/unbiased 分别报指标。 — [arXiv 2607.24092](https://arxiv.org/abs/2607.24092)
- CaseRec：clicked = 交互；去偏实验 15policies 训练、Random 作 valid/test。 — [arXiv 2504.13482](https://arxiv.org/abs/2504.13482)
- LENS：standard-log 训练（5.06M）、random-log 评估（43K，正例率 17.41%），并指出两者正例率差异反映曝光选择偏差。 — [arXiv 2605.25583](https://arxiv.org/abs/2605.25583)
- LDRI：Pure 随机 6:1:3；1K 前 20 天 / 3 天 / 其余。 — [arXiv 2408.17332](https://arxiv.org/abs/2408.17332)
- Skip 论文：按用户随机 6:2:2。 — [arXiv 2504.03107](https://arxiv.org/abs/2504.03107)
- AutoCDSR、RecMamba、LLM4Rerank：leave-one-out。 — [arXiv 2505.21811](https://arxiv.org/abs/2505.21811)；[arXiv 2403.16371](https://arxiv.org/abs/2403.16371)；[arXiv 2406.12433](https://arxiv.org/abs/2406.12433)
- SMES 把 `valid_play` 映射为 Effective-view 任务，GAUC 为主指标。 — [arXiv 2602.09386](https://arxiv.org/abs/2602.09386)
- EasyRL4Rec 内置 KuaiRand 环境：train 26,210 用户 / 1141.6k，test 27,285 用户 / 1186.1k（即 15policies → random）。 — [arXiv 2402.15164](https://arxiv.org/abs/2402.15164)

### Inferences
- 本项目 PLAN §4 的协议（train 4/08–4/21、valid 4/22–4/28、test 4/29–5/08、unbiased test = `log_random`）与 ConAlign / feature-level bias / LENS / EasyRL4Rec 的"时间切分 + random 日志无偏测试"思路一致，且比多数论文更严格（多数论文未说明随机日志是否参与训练）。
- 文献中对 `long_view` 的直接 AUC 报告（HTLNet、INFNet、UniRank、M3oE）均未复述阈值，默认沿用官方列；本项目直接使用官方 `long_view` 列即可与之对齐。
- 同时报 test 与 test-random 的论文（ConAlign、feature-level bias、CaseRec）一致显示 random 侧指标显著更低（UAUC 低 0.03–0.10，NDCG 大幅下降），是本项目预期的正常现象。

### Gaps
- 没有任何论文公开"以 `log_standard_4_08_to_4_21` 训练、`log_standard_4_22_to_5_08` 验证/测试、`log_random` 无偏测试"这种与官方文件边界严格对齐的协议细节；多数只说"按时间 8:1:1"。
- 多数 MTL 论文未说明随机曝光样本是否混入训练集。

---

## KQ3：KuaiRand 上 click / long-view 预测的 AUC / GAUC 范围（用于 baseline sanity-check）

### Takeaway
在常规（biased）测试集上：**click AUC 约 0.70–0.80，gAUC 约 0.63–0.68；long-view AUC 约 0.70–0.82，gAUC 约 0.62–0.72**；具体落点强烈依赖版本、特征集与切分。在随机曝光（unbiased）测试集上：**click AUC/UAUC 仅约 0.57–0.70**。基于 watch-time 派生兴趣标签的 GAUC 约 0.58–0.66。

### Cited Findings
- **KuaiRand-Pure（INFNet 表，AUC / gAUC）** click：FM 0.7206/0.6367, DIN 0.7526/0.6570, DIEN 0.7252/0.6441, DCNv2 0.7649/0.6669, GDCN 0.7652/0.6655, WuKong 0.7706/0.6704, HSTU 0.7709/0.6674, Shared-Bottom 0.7644/0.6634, MMoE 0.7639/0.6624, PLE 0.7648/0.6633, STEM 0.7714/0.6728, INFNet 0.7736/0.6757；long-view：FM 0.6973/0.6206, DIN 0.7532/0.6630, DCNv2 0.7556/0.6669, HSTU 0.7698/0.6713, MMoE 0.7623/0.6688, PLE 0.7648/0.6716, INFNet 0.7727/0.6784；like AUC 0.70–0.90、gAUC 0.49–0.65。 — [arXiv 2508.11565](https://arxiv.org/abs/2508.11565)
- **KuaiRand-27K（INFNet 表）** click：FM 0.7311/0.6383, DIN 0.7438/0.6475, DCNv2 0.7365/0.6452, HSTU 0.7293/0.6390, MMoE 0.7686/0.6641, PLE 0.7667/0.6603, INFNet 0.7820/0.6826；long-view：FM 0.7647/0.6824, DIN 0.7808/0.6968, MMoE 0.7945/0.7034, INFNet 0.8038/0.7203。 — [arXiv 2508.11565](https://arxiv.org/abs/2508.11565)
- **KuaiRand-Pure，时间 8:1:1（HTLNet）** click AUC 0.7303（ESMM）–0.7574（HTLNet），MMoE 0.7379、PLE 0.7409，LogLoss 0.40–0.43；long view AUC 0.7540–0.7787，LogLoss 0.25–0.28。 — [arXiv 2403.17442](https://arxiv.org/abs/2403.17442)
- **版本未注明，时间 80/10/10（UniRank）** click AUC 0.7669–0.7990，LogLoss 0.522–0.575；long view AUC 0.7758–0.8157，LogLoss 0.439–0.505；like AUC 0.919–0.930；follow 0.870–0.892。 — [arXiv 2607.19987](https://arxiv.org/abs/2607.19987)
- **KuaiRand-1K，时间 6:2:2（RMTL）** CTR AUC 0.7003–0.7053，Logloss 0.609–0.613；CTCVR AUC 0.7310–0.7377。 — [arXiv 2302.03328](https://arxiv.org/abs/2302.03328)
- **KuaiRand-1K（STEM）** 任务 A（正例率 37.76%）AUC 0.7523–0.7555；任务 G（26.17%）AUC 0.7637–0.7658。 — [arXiv 2308.13537](https://arxiv.org/abs/2308.13537)
- **KuaiRand-1K（SMES）** Effective-view（valid_play）AUC 0.7657–0.7741，GAUC 0.6313–0.6448；Like AUC 0.838–0.918，GAUC 0.612–0.631；Follow AUC 0.797–0.816；Comment AUC 0.786–0.850。 — [arXiv 2602.09386](https://arxiv.org/abs/2602.09386)
- **KuaiRand-1K，多场景（Scenario-Wise Rec）** 总体 AUC 0.7773–0.7821，Logloss 0.539–0.550（标签未说明）。 — [arXiv 2412.17374](https://arxiv.org/abs/2412.17374)
- **KuaiRand-1K，多域（Crocodile）** 总体 AUC 0.7834–0.7868，gAUC 0.6565–0.6637（标签未说明）。 — [arXiv 2405.12706](https://arxiv.org/abs/2405.12706)
- **KuaiRand-Pure，click+long-view 联合（M3oE）** 总体 AUC 0.6174–0.6637（×10⁻²：61.74–66.37），LogLoss 0.4376–0.5405。 — [arXiv 2404.18465](https://arxiv.org/abs/2404.18465)
- **随机曝光测试集**：feature-level bias debiased test UAUC 0.5748（FM 基模）–0.5999（提出法），biased test UAUC 0.6337。 — [arXiv 2402.03600](https://arxiv.org/abs/2402.03600)
- **随机曝光测试集**：ConAlign unbiased UAUC 0.4664（MF-DR）–0.6372（ConAlign），MF 0.5622；biased UAUC 0.5627–0.6190。 — [arXiv 2607.24092](https://arxiv.org/abs/2607.24092)
- **随机曝光测试集**：LENS DIN AUC 0.6511，HyFormer 0.6698，LENS 0.6945。 — [arXiv 2605.25583](https://arxiv.org/abs/2605.25583)
- **时间切分（Beyond Positive Signals）** DIN AUC 0.6094（仅正序列）→ 0.6655（混合序列）。 — [arXiv 2606.15252](https://arxiv.org/abs/2606.15252)
- **watch-time 派生兴趣标签 GAUC（Pure，14/7/10 天）**：DeepFM 骨干 0.593（Watch Time）–0.656（D2Co），Oracle 0.666；CQE 最高 0.662。 — [arXiv 2308.08120](https://arxiv.org/abs/2308.08120)；[arXiv 2407.12223](https://arxiv.org/abs/2407.12223)
- KuaiSim 用 DDPG 做模拟器对比时报 AUC 0.7234（RL4RS 0.6929）。 — [arXiv 2309.12645](https://arxiv.org/abs/2309.12645)

### Inferences
- 对本项目（KuaiRand-1K，时间切分，click / long_view），合理的 sanity-check 区间：**click AUC 0.70–0.78、GAUC 0.63–0.67；long_view AUC 0.74–0.80、GAUC 0.65–0.70**；随机曝光测试集上 AUC 落到 0.60–0.70 属正常。若 click AUC > 0.80 或 GAUC > 0.70 应怀疑特征泄漏（如使用了 `time_ms` 之后的统计量或 `video_features_statistic`）。
- AUC 与 GAUC 之差（约 0.10）在所有报 gAUC 的论文中高度一致（INFNet、SMES、Crocodile），可作为实现正确性的辅助检查。
- RMTL 的 0.70 与 INFNet/SMES 的 0.77 同为 KuaiRand-1K，差距主要来自 RMTL 的基线库特征较少（无序列特征）。

### Gaps
- 没有论文在 KuaiRand-1K 上同时报 click 与 long_view 的 AUC+GAUC+LogLoss 且使用官方日志边界切分；INFNet 的切分方式未公开，UniRank 版本未公开。
- GBDT（LightGBM/XGBoost）在 KuaiRand 上的 AUC 未在任何已核验论文中出现。

---

## KQ4：哪些论文专门利用随机曝光日志做无偏评估？具体怎么用？

### Takeaway
共找到 **7 篇**直接把 `log_random`（或 Pure 的 random 切片）当作评估集/真值：ConAlign、CaseRec、feature-level bias（WWW 2024）、LENS、OPE for Semantic ID、IViDR、以及 EasyRL4Rec 的内置环境（KuaiSim 则用 Pure 全量训练响应模型）。用法分三种：(a) **直接作 test（可选少量作 valid）**；(b) **biased + unbiased 同时参与训练，再分别在两种测试集上报指标**（ConAlign）；(c) **把随机日志当作上下文无关 bandit 的真值做 OPE 估计器对比**（OPE-SID）。

### Cited Findings
- ConAlign：biased 与 unbiased 数据的前 14 天同时训练，分别在 biased/unbiased 测试集报 UAUC/NDCG@5；对比 MF, MF-IPS, MF-DR, CausE, KD-label, AutoDebias, InterD, KD-Debias。 — [arXiv 2607.24092](https://arxiv.org/abs/2607.24092)
- CaseRec：15policies 训练、Random 作 valid+test；在 Random 上 SASRec NDCG@10 仅 0.0011、CaseRec-R 0.0077；对比 IPS, RelMF, DRO, SQN, DT。 — [arXiv 2504.13482](https://arxiv.org/abs/2504.13482)
- Feature-level bias：随机曝光中采样 ~10k 作 debiased valid、360k 作 debiased test；同时报 biased test；对比 IPW, DecRS, FairGo, Finetune, InterD。 — [arXiv 2402.03600](https://arxiv.org/abs/2402.03600)
- LENS：standard-log 训练、random-log 评估，强调两者正例率差异。 — [arXiv 2605.25583](https://arxiv.org/abs/2605.25583)
- OPE-SID：Pure 随机切片对半分，一半定义 logging/target 策略（softmax over logit 点击率，β₀=6 / β_e=10），一半作真值；对比 IPS / SNIPS / MIPS / DM / OffCEM / Policy Convolution，用 RMSE 相对 oracle 0.499。 — [arXiv 2608.28905](https://arxiv.org/abs/2608.28905)
- IViDR：1,413,574 有偏 + 954,814 无偏交互，对比 IPS, RD-IPS, InvPref, DDCF, IV4R, iDCF（用法见附录，未读到）。 — [arXiv 2410.12451](https://arxiv.org/abs/2410.12451)
- EasyRL4Rec：KuaiRand 环境 train = 15policies（26,210 用户）、test = random（27,285 用户）。 — [arXiv 2402.15164](https://arxiv.org/abs/2402.15164)
- KuaiRand 原始论文定位：支持 debiasing、off-policy evaluation、multi-task learning。 — [arXiv 2208.08696](https://arxiv.org/abs/2208.08696)

### Inferences
- 文献中尚无在 random 日志上报 **GAUC(is_click) / GAUC(long_view)** 的 CTR 论文——现有无偏评估要么报 UAUC/NDCG@5（MF 类），要么报 AUC（LENS）；本项目"test 与 test-random 并列报 GAUC"的做法在公开文献中是空白点。
- 传统 IPS / DR 在 KuaiRand 随机测试集上普遍**劣于**不做去偏的 MF（ConAlign：MF 0.5622 > MF-IPS 0.5418 > MF-DR 0.4664；IViDR：IPS 0.3698 < MF 0.3732），而利用少量 uniform data 的 KD-label / AutoDebias / InterD 明显更好，说明 KuaiRand 上"用随机数据"比"估倾向分"更有效。

### Gaps
- IViDR 的随机数据具体用法在附录 E.1，未能读取。
- "Multi-teacher knowledge distillation for debiasing recommendation with uniform data"（ESWA 2025）与"Meta-Learning for Debiasing using Simulated Uniform Data"（BigData 2024）从标题看极可能用 KuaiRand 随机数据，但无 arXiv 版本，**未核验**。

---

## KQ5：是否有 watch-time / play-time 预测论文（D2Q / TPM / CREAD / CWM 等）使用 KuaiRand？

### Takeaway
有，且形成了一条清晰的 **KuaiRand-Pure watch-time 谱系**：D2Co（RecSys 2023）→ CWM（KDD 2024）→ CQE（2024）→ RAD（AAAI 2026）→ FlowTime（KDD 2026）。D2Q、PCR、WTG(DVR)、WLR、D2Co、CWM 几乎每篇都作为基线；**TPM 与 CREAD 仅在 FlowTime 中于 KuaiRand-Pure 上被复现**（TPM MAE 22.60 / XAUC 0.6303，CREAD 19.81 / 0.6678）。快手原创的 D2Q / TPM / CREAD / GR 论文本身并未在 KuaiRand 上实验（它们用 KuaiRec / CIKM16 / 工业数据）。

### Cited Findings
- D2Co（RecSys 2023）：KuaiRand-pure，14/7/10 天，FM/DeepFM/AutoInt 骨干，基线 Watch Time, PCR, D2Q, WTG；D2Co(S) GAUC 0.653–0.658。 — [arXiv 2308.08120](https://arxiv.org/abs/2308.08120)
- CWM（KDD 2024）：KuaiRand-pure，MAE/XAUC；DCN 骨干 D2Q MAE 18.131 / XAUC 0.649，CWM 17.420 / 0.715；KuaiRand 在其研究的数据集中时长偏差最轻、WeChat 最重；KuaiRand 30 s 视频的观看时长呈双峰。 — [arXiv 2406.07932](https://arxiv.org/abs/2406.07932)；[search summary](https://arxiv.org/html/2406.07932v1)
- CQE：KuaiRand-pure，分位数回归改进 CE，GAUC 最高 0.662。 — [arXiv 2407.12223](https://arxiv.org/abs/2407.12223)
- RAD（AAAI 2026，ByteDance）：KuaiRand-Pure "as recommended by prior work"，基线 VR, PCR, WLR, WTG, D2Co, D2Q, CWM, CQE，指标 MAE/XAUC/XGAUC；MLP 骨干 XAUC CWM 0.7096 → RAD-UV 0.7178。 — [arXiv 2508.11086](https://arxiv.org/abs/2508.11086)
- FlowTime（KDD 2026）：KuaiRand-Pure，基线 VR, D2Q, D2Co, CWM, EGMN, DIFL, TPM, CREAD, PTPM, SWaT, GR；FlowTime MAE 19.10 / XAUC 0.6751；代码 https://github.com/snailma0229/TimeRec.git。 — [arXiv 2606.01352](https://arxiv.org/abs/2606.01352)
- HTLNet 把 watch time 作为 MTL 回归任务，NRMSE 0.8937–0.8981。 — [arXiv 2403.17442](https://arxiv.org/abs/2403.17442)
- Generative Regression（WWW 2025，快手）与 EGMN（RecSys 2025）均**不**用 KuaiRand。 — [arXiv 2412.20211](https://arxiv.org/abs/2412.20211)；[arXiv 2508.12665](https://arxiv.org/abs/2508.12665)
- Skip 行为论文（AAAI 2025）用 play_time 与 duration 推导跳过时刻，5 s 内跳过为负。 — [arXiv 2504.03107](https://arxiv.org/abs/2504.03107)
- Semantic Scholar 引用列表中另有 DADF（arXiv 2605.17863）、DiffoR（KDD 2026, arXiv 2606.07599）、Release Interval Bias（KBS 2026）、Interest Changes（SIGIR 2025）等 watch-time 相关标题。 — [Semantic Scholar](https://api.semanticscholar.org/graph/v1/paper/arXiv:2208.08696/citations?fields=title,year,venue,externalIds&limit=200)

### Inferences
- 若本项目要加 watch-time 任务，最省力的可比协议是 D2Co/CWM 的"Pure、≤ 4 min 视频、14/7/10 天、18 s 兴趣标签、GAUC + nDCG@3"，且有开源代码（hyz20/D2Co、hyz20/CWM）可直接复现。
- KuaiRand 上 watch-time MAE 普遍在 17–23 s，XAUC 0.63–0.72；D2Q 在 MAE 上表现好但 XAUC 偏低，是各论文一致的观察。

### Gaps
- TPM、CREAD、GR 原论文未在 KuaiRand 上实验，FlowTime 对它们的复现细节（超参、分桶）未读到。
- DADF、DiffoR 等 2026 年 watch-time 工作未核验是否使用 KuaiRand。
