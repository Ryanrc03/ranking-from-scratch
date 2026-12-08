# 推荐排序必读论文清单（2026-10-25 整理）

按链路组织：综述 → 召回 → 粗排 → 精排（特征交叉 / 行为序列 / 多任务）→ 重排 → 混排与多目标融合 → 生成式 → 偏差与评估。
★ = 必读（先读这些就能讲清楚这一块的来龙去脉）；不带星的是延伸阅读或工业变体。
"本项目"一列指向 [ROADMAP_1K](ROADMAP_1K.zh-CN.md) 的阶段编号或已经做过的 Day，方便对照代码看论文。
编号写 arXiv 号的可以直接 `arxiv.org/abs/<号>`；没有 arXiv 版的写会议。核对情况：OneRec 技术报告 / OneRec-V2 / MTGR / OneTrans / GPR / OneRanker / LCRON / RCS / Cross DQN / EGA / GR4AD / CGR / GCRank / MiniOneRec / 生成式综述，这些的编号 2026-10-25 联网核对过；其余编号凭记忆整理，写进简历或文章前请点开核对一次。

精排各模块的工业背景与在 KuaiRand 上的取舍，见已有的 [调研报告](reports/工业精排架构与模块组合.md)；这里只做"读什么、按什么顺序读"。

---

## 0. 综述（先读一两篇建立地图）

| | 论文 | 出处 | 读它是为了 |
| --- | --- | --- | --- |
| ★ | Deep Learning for Click-Through Rate Estimation | IJCAI 2021，2104.10584 | CTR 模型（交叉、序列、多任务、AutoML）的总地图，篇幅短 |
| ★ | BARS / Open Benchmarking for CTR Prediction（FuxiCTR） | SIGIR 2022 2205.09626；CIKM 2021 2009.05794 | 统一调参后各交叉模型的差距只有千分位——本项目阶段 4"预期打平"的依据 |
| ★ | Multi-Task Deep Recommender Systems: A Survey | 2302.03525 | 多任务结构、损失平衡、跷跷板的分类 |
| ★ | A Survey on User Behavior Modeling in Recommender Systems | IJCAI 2023，2302.11087 | 行为序列建模（短序列 / 长序列 / 多行为 / 检索式）的分类 |
| ★ | Neural Re-ranking in Multi-stage Recommender Systems: A Review | IJCAI 2022，2202.06602 | 重排的问题定义和方法谱系 |
| ★ | A Survey on Generative Recommendation: Data, Model, and Tasks | 2510.27157 | 2025 年生成式推荐的最新综述（作者认为 2024 年前的综述已过时） |
| | A Survey of Generative Search and Recommendation in the Era of LLMs | 2404.16924 | 生成式检索 + 推荐的统一视角，偏 LLM |
| | A Survey on Large Language Models for Recommendation | 2305.19860 | LLM4Rec 路线（与工业 ID 类生成式是两条线） |
| | Bias and Debias in Recommender System: A Survey | TOIS 2023，2010.03240 | 曝光 / 位置 / 选择偏差的分类，对应本项目 Day 5 |
| | Deep Learning based Recommender System: A Survey | CSUR 2019，1707.07435 | 较老的通览，只在补基础时看 |

中文入门材料（不是论文，但适合先过一遍）：王喆《深度学习推荐系统》、王树森的推荐系统公开课（召回 / 粗排 / 精排 / 重排四段讲得很清楚）。

---

## 1. 召回（Retrieval / Matching）

| | 论文 | 出处 | 要点 |
| --- | --- | --- | --- |
| ★ | Deep Neural Networks for YouTube Recommendations | RecSys 2016 | 召回 + 排序两段式的原型；召回当成超大 softmax 分类，"example age"等工程细节 |
| ★ | Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations | RecSys 2019（YouTube） | 双塔 + batch 内负样本 + 流行度（logQ）纠偏，几乎所有双塔的标配 |
| ★ | Embedding-based Retrieval in Facebook Search（EBR） | KDD 2020，2006.11632 | 难负样本挖掘、混合负采样、ANN 上线的全流程 |
| ★ | Multi-Interest Network with Dynamic Routing（MIND） | CIKM 2019，1904.08030 | 一个用户多个兴趣向量；ComiRec（KDD 2020，2005.09347）是可控的后续 |
| ★ | Self-Attentive Sequential Recommendation（SASRec） | ICDM 2018，1808.09781 | 序列召回 / next-item 的基线；也是本项目通往 HSTU 的第一步（PLAN §5 之后） |
| | BERT4Rec | CIKM 2019，1904.06690 | 双向掩码序列推荐；复现时注意它对比的 SASRec 常没调好 |
| | Mixed Negative Sampling for Learning Two-tower Neural Networks | WWW 2020（Google） | batch 内负样本 + 全局均匀负样本 |
| | Learning Tree-based Deep Model（TDM） | KDD 2018，1801.02294 | 树索引 + 任意复杂模型的召回；JTM 是联合训练版 |
| | Deep Retrieval | 2007.07203（字节） | 可学习的离散路径索引——生成式召回 / 语义 ID 的前身之一 |
| | Graph Convolutional Neural Networks for Web-Scale Recommender Systems（PinSage） | KDD 2018，1806.01973 | 图召回的工业代表 |
| | A Comprehensive Survey on Retrieval Methods in Recommender Systems | 2024 | 召回方法的综述，补全谱系用 |

---

## 2. 粗排（Pre-ranking）

粗排的核心矛盾：算力只有精排的几十分之一，但要和精排的排序一致。

| | 论文 | 出处 | 要点 |
| --- | --- | --- | --- |
| ★ | COLD: Towards the Next Generation of Pre-Ranking System | DLP-KDD 2020，2007.16122（阿里） | 从双塔走向"带交叉的轻量模型 + 系统协同设计" |
| ★ | On Ranking Consistency of Pre-ranking Stage（RCS） | 2205.01289（阿里） | 定义粗排—精排一致性指标；粗排应该以精排为老师而不是只拟合点击 |
| ★ | Learning Cascade Ranking as One Network（LCRON） | ICML 2025，2503.09492 | 把召回—粗排—精排当一个网络端到端训练，优化"真正例最终被选中"的概率下界 |
| | FSCD: Learnable Feature Selection for Pre-Ranking | SIGIR 2021，2105.07706（阿里） | 按算力预算自动选特征 |
| | IntTower: the Next Generation of Two-Tower Model for Pre-Ranking | CIKM 2022，2210.09890（华为） | 双塔里加轻量交互 |
| | RankFlow: Joint Optimization of Multi-Stage Cascade Ranking Systems | SIGIR 2022 | 级联各阶段联合训练（LCRON 的前作之一） |
| | COPR: Consistency-Oriented Pre-Ranking | 2023（阿里） | 按精排分段对齐的蒸馏目标 |

---

## 3. 精排

### 3.1 特征交叉（对应阶段 4）

读的顺序：FM → Wide&Deep → DeepFM / PNN → DCN → xDeepFM / AutoInt → DCN-v2 → MaskNet / FinalMLP / GDCN → DHEN / Wukong / RankMixer / OneTrans（后四篇是"可扩展主干"这条新线）。

| | 论文 | 出处 | 要点 | 本项目 |
| --- | --- | --- | --- | --- |
| ★ | Factorization Machines | ICDM 2010 | 二阶交叉用隐向量内积表示，所有交叉模型的起点 | |
| | FFM / FwFM | RecSys 2016；WWW 2018，1806.03514 | 按 field 区分隐向量 / 给 field 对加权 | |
| ★ | Wide & Deep Learning for Recommender Systems | DLRS 2016，1606.07792 | 记忆（wide 手工交叉）+ 泛化（deep） | |
| ★ | DeepFM | IJCAI 2017，1703.04247 | FM 替换 wide 部分，不再需要手工交叉 | Day 2 |
| | Product-based Neural Networks（PNN） | ICDM 2016，1611.00144 | 内积 / 外积层 | |
| ★ | Deep & Cross Network（DCN） | ADKDD 2017，1708.05123 | 显式有界阶数的交叉层 | |
| ★ | DCN V2 | WWW 2021，2008.13535 | 矩阵形式的交叉、低秩、Mixture of low-rank（DCN-Mix）；工业界最常用的交叉层 | B0 主干，4a–4d |
| | xDeepFM（CIN） | KDD 2018，1803.05170 | 向量级显式交叉 | |
| ★ | AutoInt | CIKM 2019，1810.11921 | 用多头自注意力做特征交叉——RankMixer / OneTrans 的思想源头 | |
| | FiBiNET | RecSys 2019，1905.09433 | SENet 特征重要性 + 双线性交叉 | |
| | MaskNet | DLP-KDD 2021，2102.07619（微博） | instance-guided mask | 4f |
| | FinalMLP | AAAI 2023，2304.00902 | 两路 MLP + 特征门 + 双线性融合；"调好的 MLP 就很强" | 4g |
| | GDCN: Towards Deeper, Lighter and Interpretable Cross Network | CIKM 2023，2311.04635 | 交叉项加门控，可以堆深 | 4e |
| ★ | DLRM | 2019，1906.00091（Meta） | 工业 CTR 模型的标准结构与系统设计（embedding 表 + 点积交互） | |
| | DHEN | 2203.11014（Meta） | 多种交叉模块分层集成 | |
| ★ | Wukong: Towards a Scaling Law for Large-Scale Recommendation | ICML 2024，2403.02545（Meta） | 堆叠 FM，第一次在推荐模型上测出清晰的 scaling law | 4j |
| | HiFormer | 2311.05884（Google） | 异构特征交互的 Transformer | |
| ★ | RankMixer: Scaling Up Ranking Models in Industrial Recommenders | 2507.15551（字节） | 特征按语义分 token，token mixing + per-token FFN / MoE，按 MFU 设计的可扩展主干 | 4i |
| ★ | OneTrans: Unified Feature Interaction and Sequence Modeling with One Transformer | 2510.26104（字节） | 序列 token 与非序列特征 token 进同一个 Transformer，跨请求 KV cache；线上人均 GMV +5.68% | 推迟到 27K |

### 3.2 用户行为序列（对应阶段 2；不在你点的列表里，但精排绕不开）

| | 论文 | 出处 | 要点 | 本项目 |
| --- | --- | --- | --- | --- |
| ★ | Deep Interest Network（DIN） | KDD 2018，1706.06978 | 目标注意力：用候选去查历史 | Day 3，B0 |
| | DIEN | AAAI 2019，1809.03672 | GRU + 兴趣演化 | 2 阶段 GRU 变体 |
| | DSIN | IJCAI 2019，1905.06482 | 按 session 切分 | 不做（见 ROADMAP） |
| ★ | Behavior Sequence Transformer（BST） | DLP-KDD 2019，1905.06874 | Transformer 编码序列 | 2 阶段 Transformer 变体 |
| ★ | Search-based Interest Model（SIM） | CIKM 2020，2006.05639 | 两段式：先按类目 / 相似度检索相关历史，再做注意力——长序列的范式 | 2 阶段"检索式序列" |
| | ETA / SDIM | 2108.04468；CIKM 2022，2205.10249 | 用 LSH / SimHash 让检索可端到端 | |
| ★ | TWIN / TWIN V2 | KDD 2023，2302.02352；CIKM 2024，2407.16357（快手） | 两段一致的注意力，生命周期级（十万到百万条）序列 | 27K |
| | TransAct | KDD 2023，2306.00248（Pinterest） | 实时行为序列 + 批量长期表征混合 | |
| | LONGER: Scaling Up Long Sequence Modeling in Industrial Recommenders | 2505.04421（字节） | 长序列直接进 Transformer 的工程化 | |
| | CAN: Co-Action Network | WSDM 2022，2011.05625（阿里） | 用候选参数化的小 MLP 作用在历史上 | |

### 3.3 个性化门控（对应阶段 3）

| | 论文 | 出处 | 要点 | 本项目 |
| --- | --- | --- | --- | --- |
| | LHUC（语音自适应原文）/ 快手 PPNet（技术博客） | — | 用户侧特征生成门，缩放隐层 | 3b |
| | POSO: Personalized Cold Start Modules | 2108.04690（快手） | 按用户群分支的门控 | |
| ★ | PEPNet: Parameter and Embedding Personalized Network | KDD 2023，2302.01115（快手） | embedding 门 + 参数门，同时解决多场景与多任务 | 3 阶段 |
| | STAR: One Model to Serve All | CIKM 2021，2101.11427（阿里） | 星形拓扑的多场景共享 | |

### 3.4 多任务（对应 Day 4 和阶段 5）

读的顺序：Shared-Bottom → ESMM → MMoE → YouTube 2019 → PLE → 损失平衡三篇 → STEM / HoME。

| | 论文 | 出处 | 要点 | 本项目 |
| --- | --- | --- | --- | --- |
| ★ | Entire Space Multi-Task Model（ESMM） | SIGIR 2018，1804.07931（阿里） | 在全空间上建模 CTR × CVR，解决样本选择偏差和稀疏 | Day 4 |
| ★ | Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts（MMoE） | KDD 2018（Google） | 每个任务一个门，共享一组专家 | Day 4，5f |
| ★ | Recommending What Video to Watch Next | RecSys 2019（YouTube） | MMoE 在工业排序上的落地 + 浅塔建模位置偏差 | |
| ★ | Progressive Layered Extraction（PLE） | RecSys 2020（腾讯） | 任务专属专家 + 共享专家，缓解跷跷板 | B0，5c |
| | AITM | KDD 2021，2105.08489（美团） | 转化链路上任务间的信息迁移 | 不做 |
| | ESCM²: Entire Space Counterfactual Multi-Task Model | SIGIR 2022，2204.05125 | 用 IPS / DR 修正 ESMM 的偏差 | |
| ★ | Multi-Task Learning Using Uncertainty to Weigh Losses | CVPR 2018，1705.07115 | 不确定性加权 | 5b |
| | GradNorm / PCGrad / MetaBalance | 1711.02257；2001.06782；WWW 2022 2203.06801 | 梯度幅度归一 / 梯度投影 / 推荐场景下的梯度平衡 | 5b 可选 |
| ★ | STEM: Unleashing the Power of Embeddings for Multi-task Recommendation | AAAI 2024，2308.13537（腾讯） | 任务专属 embedding + 梯度屏蔽；论文报告在 KuaiRand-1K 上比单任务高 | 5d |
| ★ | HoME: Hierarchy of Multi-Gate Experts | 2408.05430（快手） | 专家坍塌、专家退化、专家欠拟合三个问题与对应修补 | 5e |

---

## 4. 重排（Re-ranking）

重排处理的是"列表"：物品之间的相互影响、多样性、整页价值。

| | 论文 | 出处 | 要点 |
| --- | --- | --- | --- |
| ★ | The Use of MMR, Diversity-Based Reranking | SIGIR 1998 | 相关性与多样性的贪心权衡，至今还在用 |
| ★ | Fast Greedy MAP Inference for Determinantal Point Process | NeurIPS 2018，1709.05135 | DPP 多样性的快速贪心解 |
| ★ | Practical Diversified Recommendations on YouTube with DPP | CIKM 2018 | DPP 在工业 feed 上的落地 |
| | Learning a Deep Listwise Context Model（DLCM） | SIGIR 2018，1804.05936 | 用 RNN 编码列表上下文 |
| ★ | Personalized Re-ranking for Recommendation（PRM） | RecSys 2019，1904.06813（阿里） | Transformer 编码整个列表 + 个性化向量；单步重排的标准基线 |
| | SetRank | SIGIR 2020，1912.05891 | 置换不变的列表打分 |
| ★ | Seq2Slate | 1810.02019（Google） | 用指针网络逐位生成列表——生成式重排的起点 |
| ★ | Generator-Evaluator 范式：GRN（Generative Rerank Network）、PRS（Revisit Recommender System in the Permutation Prospective） | GRN 2104.00860；PRS 2021（均为阿里） | 生成器出多个候选序列，评估器按整页价值选；工业重排的主流结构 |
| | NAR4Rec: Non-autoregressive Generative Re-ranking | KDD 2024，2402.06871（快手） | 非自回归一次生成整页，解决延迟 |
| | CGR: Constraint-Aware Generative Re-ranking in Advertising Feeds | 2603.04227（B 站） | 把序列生成与奖励估计合进一个网络，并处理广告约束 |

---

## 5. 混排与多目标融合

国内说的"混排"通常指两件事：(a) 把多个任务分（click / lv / like / 时长……）融合成一个最终排序分；(b) 广告与自然内容（或直播 / 视频等多种内容）在同一个 feed 里分配坑位。两件都在这里。

### 5.1 多目标分数融合

| | 论文 | 出处 | 要点 |
| --- | --- | --- | --- |
| ★ | Multi-Task Fusion via Reinforcement Learning for Long-Term User Satisfaction（BatchRL-MTF） | KDD 2022（腾讯） | 融合权重当动作、长期留存当奖励，用离线 RL 学 |
| | 快手 / 抖音的融合公式实践（乘法加权、分位数对齐）| 技术博客 | 工业上大多数还是手调或 bayes-opt 调乘法公式；OneRec-V2 的"无跷跷板"结果正是对照这一点 |

本项目的对应：[MTL §7](MTL.zh-CN.md) 和 ROADMAP"推迟到 27K"里的"融合权重的无偏选择"。

### 5.2 广告与自然内容混排

| | 论文 | 出处 | 要点 |
| --- | --- | --- | --- |
| ★ | Ads Allocation in Feed via Constrained Optimization | KDD 2020（LinkedIn） | 把坑位分配写成带约束优化，拉格朗日对偶求解；最好懂的入门 |
| ★ | Deep Reinforcement Learning for Online Advertising Impression in Recommender Systems（DEAR） | AAAI 2021，1909.03602 | 每次请求决定插不插广告、插在哪 |
| ★ | Cross DQN: Cross Deep Q Network for Ads Allocation in Feed | 2109.04353（美团） | 显式建模广告与自然结果之间的相互影响 |
| | EGA: A Unified End-to-End Generative Framework for Industrial Advertising Systems | 2505.17549（美团） | 生成式框架里一并建模出价、创意、分配机制与计费 |
| | GR4AD | 2602.22732（快手） | 快手广告全量的生成式推荐，动态 beam 服务；相对 DLRM 广告收入最高 +4.2% |
| | GCRank: A Generative Contextual Comprehension Paradigm for Takeout Ranking | 2601.02361 | 外卖场景下广告与自然结果混排的生成式排序 |

---

## 6. 生成式推荐

两条线要分清：
- **语义 ID 生成（检索侧）**：把物品编码成离散 token 序列，自回归地"生成"物品——TIGER → OneRec。
- **生成式排序 / 统一主干（排序侧）**：用序列 Transformer 吃下整条行为流，替代 DLRM 的特征工程——HSTU → MTGR / GenRank / OneTrans。
- 第三条是 LLM4Rec（P5 等），工业主线用得少，知道即可。

| | 论文 | 出处 | 要点 |
| --- | --- | --- | --- |
| | P5: Recommendation as Language Processing | RecSys 2022，2203.13366 | 把推荐任务改写成文本生成 |
| | Autoregressive Image Generation using Residual Quantization（RQ-VAE） | CVPR 2022，2203.01941 | 语义 ID 的编码器来源 |
| ★ | Recommender Systems with Generative Retrieval（TIGER） | NeurIPS 2023，2305.05065（Google） | RQ-VAE 语义 ID + encoder-decoder 生成下一个物品；语义 ID 路线的奠基 |
| | Better Generalization with Semantic IDs | RecSys 2024，2306.08121（Google） | 语义 ID 替换随机 ID 做排序特征，改善冷启动 |
| ★ | Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers（HSTU） | ICML 2024，2402.17152（Meta） | 把召回和排序都改写成序列转导任务，在推荐上测出 scaling law；本项目 PLAN 的最终目标 |
| | HLLM: Hierarchical Large Language Model for Recommendation | 2409.12740（字节） | 物品 LLM + 用户 LLM 两层 |
| ★ | OneRec: Unifying Retrieve and Rank with Generative Recommender | 2502.18965（快手） | 用一个生成模型替代级联，加偏好对齐（DPO） |
| ★ | OneRec Technical Report | 2506.13695（快手） | 全量上线版本的完整工程细节（tokenizer、MFU、RL 奖励） |
| ★ | OneRec-V2 Technical Report | 2508.20900（快手） | Lazy Decoder-Only（V1 里 97.66% 的算力花在编码上下文），时长感知的奖励塑形；线上停留时长 +0.467% / +0.741%，多目标无跷跷板 |
| | MiniOneRec | 2510.24431 | OneRec 式流程的开源复现（SID 生成、SFT、RL），适合动手 |
| ★ | MTGR: Industrial-Scale Generative Recommendation Framework in Meituan | CIKM 2025，2505.18654（美团） | 基于 HSTU 但保留 DLRM 的交叉特征；单样本前向 FLOPs ×6565，推理成本反降 12% |
| | Towards Large-scale Generative Ranking（GenRank） | 2025（小红书） | 生成式排序在内容 feed 上的落地与效率改造 |
| | FuXi-α / LUM / COBRA / MARM | 2025（华为 / 阿里 / 百度 / 快手） | 分别代表：改进 HSTU 的特征交互、"预训练—检索—微调"三段式大用户模型、稀疏 ID 与稠密向量混合生成、缓存式计算扩展 |
| ★ | GPR: Towards a Generative Pre-trained One-Model Paradigm for Large-Scale Advertising Recommendation | 2511.10138（腾讯） | 广告侧的端到端生成：广告与自然内容共享语义 ID 空间，双解码器，价值感知微调 + RL；视频号广告上线 |
| | OneRanker | 2603.02999（腾讯） | GPR 的后续，把生成与排序进一步合并 |
| | OneTrans-V2 | 2026（字节） | 摘要称把召回 / 粗排 / 精排合进一个稀疏 MoE Transformer；只看过摘要 |

---

## 7. 偏差与无偏评估（对应 Day 5）

| | 论文 | 出处 | 要点 |
| --- | --- | --- | --- |
| ★ | KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos | CIKM 2022，2208.08696 | 本项目的数据集；随机曝光子集就是 test-random 的来源 |
| ★ | Recommendations as Treatments: Debiasing Learning and Evaluation（IPS） | ICML 2016，1602.05352 | IPS 估计与训练 | 
| | Doubly Robust Joint Learning for Recommendation on Data Missing Not at Random | ICML 2019 | DR 估计 |
| ★ | PAL: A Position-bias Aware Learning Framework | RecSys 2019（华为） | 位置偏差作为独立塔，训练时分解、推理时去掉 |

---

## 8. 建议的阅读顺序（结合本项目进度）

1. **补齐已做过的部分**（各 1 篇就够）：DCN-v2、DIN、MMoE + PLE、ESMM、KuaiRand、IPS。读的时候对照 `kurec/models/rank.py` 的实现。
2. **模块研究正在做的部分**：BARS（为什么交叉主干会打平）→ SIM（检索式序列）→ PEPNet → STEM + HoME（like 的跷跷板）。
3. **链路两端**：YouTube 2016 / 2019 + 采样纠偏双塔 → COLD + RCS → PRM + GRN → LinkedIn 混排 + Cross DQN。面试最常问"一条请求从召回到混排经过什么"，这几篇能讲完整。
4. **生成式**：TIGER → HSTU → OneRec 技术报告 → OneRec-V2 → MTGR → OneTrans → GPR，配合 2510.27157 综述。动手可先跑 MiniOneRec，再按 PLAN §5"之后"在 KuaiRand 上做 SASRec / HSTU。
