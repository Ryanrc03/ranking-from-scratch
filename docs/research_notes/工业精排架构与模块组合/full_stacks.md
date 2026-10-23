# 工业精排完整架构：模块如何拼成一个模型（Full ranking stacks）

> 调研日期 2026-10-23。本组共 17 次检索/抓取，主要读一手论文。凡是线上 A/B 结果都标【线上】，离线指标标【离线】。不和 `docs/reports/KuaiRand models survey.md` 的"工业北极星"一节重复：那一节已有的 TWIN v1 离线 GAUC、HoME 相对 PLE/MMoE 的 GAUC、OneRec 线上数字、HSTU 在 ML-1M 上的数字，这里只在拼装逻辑需要时引用。

## Q1. 快手精排：TWIN/TWIN-V2 + PPNet/PEPNet + HoME + 实时短序列拼在一起是什么样？

### Takeaway
快手没有一篇论文画出"整张精排图"。整体结构只能由各模块论文的"输入/系统"小节，加上牛亚男 2022 年的分享大纲拼出来。拼出来的结果如下：

ID/统计/多模态 embedding ⊕ 短序列（Transformer）⊕ 长序列（SIM→TWIN→TWIN-V2 的 target attention 兴趣向量）→ 一个约 3000 维的拼接向量 → 多任务专家层（MMoE→CGC/PLE→HoME），同时由 PPNet/PEPNet 门控对 embedding 和每层隐层按用户/域做缩放 → 每个任务一个 sigmoid tower → 按人工权重线性融合各 xtr。

每个模块的收益都在各自论文里单独报告，没有任何一篇做过"全栈逐块"的消融。

### Cited Findings
- **整体大纲（二手）**：牛亚男的分享题为《基于多Domain多任务学习框架和Transformer，搭建快手精排模型》，2022-06 发布。章节依次是：快手推荐系统 → CTR 模型 PPNet → 多 domain 多任务学习框架 → 短期行为序列建模 → 长期行为序列建模 → 千亿特征、万亿参数模型。该页只有大纲，没有正文和数字 — [智源社区](https://hub.baai.ac.cn/view/17649)。
- 转载整理稿补充了几点（均为二手来源，未见原稿）：
  - PPNet 借鉴 LHUC，用 gate 拟合个性化偏置，"Base 网络不 BP"，2019 年上线。
  - 短期行为用 Transformer 建模。
  - 长期行为基于视频内容 embedding 聚类做检索。
  - 单列场景有几十种交互行为，用 MMoE 做多任务。
  - 来源：[CSDN: 快手推荐系统演进：从PPNet到多目标学习](https://blog.csdn.net/qq_25864747/article/details/119208610)；[腾讯云: 1.9万亿参数量，快手落地业界首个万亿参数推荐精排模型](https://cloud.tencent.com/developer/article/1791534)。
- **HoME（KDD'25 应用文，arXiv 2408.05430）对精排输入有明确描述**：
  - 四类特征：(1) ID/类别 embedding；(2) 分桶统计特征；(3) 用 attention 建模的行为序列，举例 DIN/DIEN/SIM/TWIN；(4) 预训练多模态 embedding（文本/ASR/视频）。
  - 拼接后输入维度"> 3000+"。
  - 任务有 click、effective-view、long-view、like、comment、collect、forward、follow 等，正文称"几十个 / 20+"。
  - 每个任务一个 sigmoid tower，各任务损失相加。
  - 线上排序分是人工权重的线性组合：ranking_score = α·ctr + β·evtr + γ·cmtr + …。
  - 来源：[arXiv 2408.05430](https://arxiv.org/html/2408.05430v1)。
- **HoME 对 MMoE/CGC 问题的诊断与修补**：
  - 诊断：expert collapse（某个 expert 的 gate 值多数时候 > 0.98，且 90% 以上激活为零）、expert degradation（共享 expert 被单个任务独占）、expert underfitting（稀疏任务比稠密任务稀疏约 100 倍）。
  - 修补：Swish(BN(MLP)) expert、hierarchy mask（meta experts 分成互动类/观看类/共享三组）、LoRA 式 feature-gate、self-gate。
  - 【离线】相对 MMoE：Click 的 AUC +0.52、GAUC +0.60（百分点）。参数量 MMoE 224.7M，HoME 292.2M。
  - 【离线】消融（Effective-view AUC）：完整 HoME 77.87；去掉 fg 77.78；再去 sg 77.77；再去 mask 77.63。去掉 mask 后与 MMoE 相当。
  - 【线上】平均播放时长：快手单列 +0.311%，快手极速版单列 +0.474%，快手双列 +0.169%。
  - 来源：[arXiv 2408.05430](https://arxiv.org/html/2408.05430v1)。
  - HoME 正文没有描述 PEPNet 和 TWIN 的接法，二者只出现在引用里 — [同上](https://arxiv.org/html/2408.05430v1)。
- **PEPNet（KDD'23，arXiv 2302.01115）给出"门控如何挂在 embedding 与 tower 上"**：
  - 输入：general embedding E(F_S)⊕E(F_D)，含用户历史行为、画像、物品、上下文特征。
  - EPNet：Gate NU 的输入是 [域侧特征 embedding ⊕ stop-grad(E)]，输出 δ_domain，与 E 逐元素相乘。
  - PPNet：先验 [E(user)⊕E(item)⊕E(author)⊕stop-grad(O_ep)] 经过 Gate NU 得到 δ_task，逐层缩放每个任务 tower 的隐层。
  - Gate NU 的形式是 δ = 2·Sigmoid(ReLU(xW+b)W′+b′)，值域 [0,2]。
  - 任务 tower 为 [100, 64]；任务是 Like/Follow/Forward/Hate/Click/EffView；三个域是发现页、精选、单列。
  - 来源：[arXiv 2302.01115](https://arxiv.org/html/2302.01115v3)。
- **PEPNet 的数字**：
  - 【离线】数据为 12 天日志，每个域 7.6万–11万用户、4800万–7800万样本，embedding 维度 40。
  - 【离线】GAUC 相对 SharedBottom/MMoE/PLE 普遍高 0.01–0.02。例：域 A Follow：SB 0.6112，MMoE 0.6155，PLE 0.6420，PEPNet 0.6704。
  - 【离线】论文称"PPNet alone also helps single-task single-domain"，但消融图在正文里没有给出数值。
  - 【线上】Watch Time +1.25% / +1.93% / +2.12%（三个 tab）；Like 等 +1~2%。
  - 部署规模：服务超过 3 亿 DAU。
  - 来源：[arXiv 2302.01115](https://arxiv.org/html/2302.01115v3)。
- **TWIN-V2（CIKM'24）给出"长序列模块输出一个兴趣向量，交给 CTR 模型"**：
  - 离线分层 k-means：先按完播率分成 5 组，再递归聚类，平均每簇约 10 个视频，生命周期序列压缩到约 10%。
  - 线上流程：GSU 用 α′=α+ln(n) 选出 top-100 簇，ESU 用 4 头 cluster-aware attention 聚合。
  - TWIN（近几个月）与 TWIN-V2（全生命周期）两路并存、互补。
  - 【离线】AUC/GAUC：TWIN-V2 0.7975/0.7360，TWIN 0.7962/0.7336，SIM Soft 0.7939/0.7299。
  - 【线上】相对 TWIN 的观看时长：精选 +0.672%、发现 +0.800%、单列 +0.728%；约 4 亿 DAU。
  - 来源：[arXiv 2407.16357](https://arxiv.org/html/2407.16357)。

### Inferences
- 快手的拼装方式是"序列 = 特征生成器"：长、短序列都被压成定长向量，作为拼接输入的一部分，后面的多任务专家层（共享底 / MMoE / HoME）不感知序列结构。这正是 OneTrans 所批评的"encode-then-interaction"范式（见 Q3）。
- 门控（PPNet/PEPNet）与专家层（MMoE/HoME）是正交的两条轴：前者按"谁"缩放 embedding 和隐层，后者按"哪个任务"选 expert。从 PEPNet 的 Eq. 来看，PPNet 作用在每个任务 tower 的 DNN 层上，因此可以叠在任何 tower 之上。
- 时间线大致是：2019 年 PPNet → 2020–21 年 MMoE 多任务 + 短序列 Transformer + 基于聚类的长序列检索（万亿参数）→ 2022–23 年 TWIN、PEPNet → 2024 年 TWIN-V2、HoME → 2025 年起 OneRec（端到端生成式）。

### Gaps
- 没找到一手的"快手精排全图"。牛亚男的分享原文在微信公众号，未抓取；DataFunTalk 的演进稿没有检索到。
- PEPNet 的 EPNet/PPNet 消融数值只在图里，正文没有给出。
- 各模块彼此叠加时的边际收益（例如 HoME 之上再加 TWIN-V2）没有公开数据。

## Q2. ByteDance/Douyin：RankMixer 作为统一 backbone，序列和多任务怎么挂？更早的 MMoE 版本？

### Takeaway
RankMixer（2025）只替换了"特征交叉 backbone"这一块。序列仍由独立的 Sequence Module 先编码成 e_s，再与其他特征一起被切成 token；多任务由 mean-pool 之后的各任务头完成。

接下来的 OneTrans（2025-10）把序列 token 和非序列 token 放进同一个 Transformer，离线明显胜过"RankMixer + 独立序列编码器"。

### Cited Findings
- **RankMixer 的结构**：
  - 输入包括用户、候选、序列特征和交叉特征。序列特征先经过 Sequence Module 得到 e_s，再按语义分组拼成 e_input，切成 T 个 token 并投影到维度 D。
  - L 层 block，每层依次是 multi-head token mixing（无参数）、per-token FFN（每个 token 一套 MLP），带残差和 LN。
  - 输出各 token mean-pool 后接各任务预测。可选 Sparse MoE（ReLU routing + DTSI）。
  - 规模：100M 版 D=768、T=16、L=2；1B 版 D=1536、T=32、L=2。
  - 来源：[arXiv 2507.15551](https://arxiv.org/html/2507.15551)。
- **RankMixer 的数字**：
  - 【离线】相对 DLRM-MLP，Finish AUC/UAUC 与 Skip AUC/UAUC 分别为：DCNv2 +0.13/+0.13、+0.15/+0.26；DHEN +0.18/+0.26、+0.36/+0.52；Wukong +0.29/+0.29、+0.49/+0.65；RankMixer-100M +0.64/+0.72、+0.86/+1.33；RankMixer-1B +0.95/+1.22、+1.25/+1.82（%）。
  - 【离线】消融：去掉 token mixing −0.50%；per-token FFN 改为共享 FFN −0.31%；self-attention 替代 token mixing 只差 −0.03%，但 FLOPs +71.8%。
  - 【线上】抖音 Active Day +0.2908%，Duration +1.0836%；低活用户 Active Day +1.7412%。广告 ADVV +3.90%。
  - MFU 从 4.47% 提升到 44.57%，延迟基本不变（14.5ms → 14.3ms）。
  - 来源：[arXiv 2507.15551](https://arxiv.org/html/2507.15551)。
- **RankMixer 的规模前提**：数据为"万亿级生产数据集、每天万亿条记录"，300+ 特征。论文称"model quality correlates primarily with the total number of parameters" — [arXiv 2507.15551](https://arxiv.org/html/2507.15551)。
- **RankMixer 未说明的地方**：多任务 tower 的结构和序列模块的具体形式，在抓取到的正文里都没有说明 — [arXiv 2507.15551](https://arxiv.org/html/2507.15551)。
- **OneTrans（ByteDance，arXiv 2510.26104）**：
  - 批评对象：Figure 1(a) 把传统流程称为"encode-then-interaction pipeline encodes sequential features and merges non-sequential features before a post-hoc feature interaction block"。
  - Tokenizer：序列变成 S-token（带 [SEP]），非序列变成 NS-token（Auto-Split）。
  - 参数：所有 S-token 共享 QKV/FFN，NS-token 各自一套。
  - 结构：causal Transformer + pyramid（逐层裁掉序列 token），配合跨请求 KV cache；最后的 token 状态接各任务头。
  - 来源：[arXiv 2510.26104](https://arxiv.org/html/2510.26104v3)。
- **OneTrans 的数字**：
  - 【离线】相对 DCNv2+DIN（CTR AUC 0.79623），CTR AUC/UAUC：RankMixer+Transformer +0.57%/+0.90%；RankMixer+LONGER +0.49%/+0.59%；OneTrans-S +1.13%/+1.77%；OneTrans-L +1.53%/+2.79%。
  - 数据规模：29.1B 曝光、2790 万用户。
  - 【线上】相对 RankMixer+Transformer，Feeds 场景 gmv/u +5.685%、order/u +4.351%，p99 延迟 −3.91%。
  - 来源：[arXiv 2510.26104](https://arxiv.org/html/2510.26104v3)。
- 第三方摘要提到 OneTrans-V2（2026-09）把共享 user context 扩展到召回→排序全链路，未核验 — [alphaxiv](https://www.alphaxiv.org/abs/2609.28589)。

### Inferences
- ByteDance 的演进顺序是：DCNv2 + DIN（基线）→ RankMixer 替换交叉层（序列仍是外挂模块）→ OneTrans 把序列并入 backbone。可见"序列做成独立模块、喂给后面的交叉/多任务层"是 2025 年以前的工业标准，统一 backbone 是 2025 年之后的新方向。
- OneTrans 的基线名本身（"RankMixer+Transformer"、"RankMixer+LONGER"）就说明，抖音系在 2025 年线上用的正是"序列模块 + 交叉 backbone"的二段式。

### Gaps
- 抖音早期基于 MMoE 的精排没有找到一手论文或技术博客。
- RankMixer 的 tower 结构和 Sequence Module 的具体实现，抓取正文里都没有。
- LONGER（长序列）原文未抓取。

## Q3. Meta / Pinterest / YouTube / Alibaba / Tencent 的完整栈，以及"序列模块 + shared-bottom/MMoE"是否标准？

### Takeaway
"序列模块单独编码成向量 → 与其他特征拼接 → 交叉层（DCN/DHEN/Wukong/RankMixer）→ 共享底 / MMoE / PLE → 各任务 tower → 加权融合"是 2016–2024 年各家的公共骨架。YouTube、Pinterest、Alibaba SIM、快手 TWIN、抖音 RankMixer 都属于这一形态。

所以"序列建模只作为一个模块，后面接 shared-bottom"不但可行，而且就是标准做法。2024–25 年以后，HSTU（Meta）、OneTrans（ByteDance）、OneRec（快手）开始把序列与交叉合成一个 backbone，并报告在大规模数据上更好。

### Cited Findings
- **YouTube（RecSys'19）**：
  - 结构：输入是 query video、candidate、context 特征 → 一层低维共享隐层 → MMoE（expert 是 ReLU MLP，每个任务一个 softmax gate）→ engagement 类 / satisfaction 类任务 tower → 多个预测组合成最终排序分。
  - 偏差处理：另有一个 shallow side tower，输入 position × device，输出加到主模型 logit 上。训练时对位置特征做 10% dropout，serving 时把位置特征设为 missing。
  - MMoE 放在共享隐层之上的理由："directly applying MoE layer on input layer will significantly increase model training and serving cost"。
  - gate 有 20% 的概率出现极化，对 gate 做 10% dropout 后消除。
  - 来源：[RecSys'19 PDF](https://daiwk.github.io/assets/youtube-multitask.pdf)。
- **YouTube 的数字**：
  - 【线上】相对 3.7M 乘法次数的 Shared-Bottom：6.1M 的 SB 带来 engagement +0.1%、satisfaction +1.89%；MMoE 4 experts（3.7M）+0.20% / +1.22%；MMoE 8 experts（6.1M）+0.45% / +3.07%。
  - 【线上】位置偏差三种处理：位置作为输入特征 −0.07%；对抗损失 +0.01%；shallow tower +0.24%（engagement）。
  - 论文还指出，只捕捉单一信息（交叉或序列）的复杂结构"generally improve one ranking objective but may hurt others"。
  - 来源：[RecSys'19 PDF](https://daiwk.github.io/assets/youtube-multitask.pdf)。
- **Pinterest TransAct（KDD'23）**：
  - 结构：Pinnability 是 Wide&Deep 式模型，包含 embedding、数值特征 BN、full-rank DCN v2 交叉层、全连接层，最后接多个动作头（repin/click/hide 等），损失为加权 CE。
  - 序列：TransAct 输入最近 100 个动作（PinSage 32 维 + 动作类型），用 concat 方式做 early fusion（候选 embedding 拼到每个动作上）。编码器是 2 层 1 头 Transformer，不加位置编码。输出取前 10 位 ⊕ max-pool 再 flatten，与 PinnerFormer（离线天级长期用户向量）及其他特征一起进入 DCN v2。
  - 训练数据：30 亿样本、1.77 亿用户。
  - 来源：[arXiv 2306.00248](https://arxiv.org/html/2306.00248)。
- **TransAct 的数字**：
  - 【离线】HIT@3 消融：去掉 TransAct repin −8.59%、hide +17.45%；去掉 PinnerFormer repin −2.46%；去掉其他用户特征 −0.67%。
  - 【离线】编码器对比：平均池化 repin +0.21%；BST +4.41%~+7.34%；TransAct +9.40%。
  - 【线上】repin +11.0%，hide −10.0%，时长 +2.0%。
  - 不重训时收益两周内衰减；random time window mask 把多样性的下降从 2–3% 缩小到约 1%。
  - FLOPs 从 1M 升到 77M，靠 GPU serving 把延迟控制在 8ms。
  - 来源：[arXiv 2306.00248](https://arxiv.org/html/2306.00248)。
- **Meta 的交叉 backbone 演进**：
  - DHEN（2022）：分层集成多种交互模块，【离线】CTR 的 NE −0.27%，训练吞吐 1.2× — [arXiv 2203.11014](https://arxiv.org/abs/2203.11014)。
  - Wukong（2024）的结构：embedding 得到 X₀（n×d）→ l 层 [FM Block ⊕ Linear Compress Block] + 残差 + LN，第 i 层覆盖 1..2^i 阶交互 → MLP。
  - Wukong 的数字：内部数据 1460 亿条、720 个特征；"约每 4 倍复杂度带来 0.1% 提升"，一直扩展到 6370 亿参数；DLRM 在 31 GFLOP/样本时饱和。六个公开数据集（含 KuaiVideo）上 AUC 都是最优。论文没有描述序列与多任务结构。
  - Wukong 来源：[arXiv 2403.02545](https://arxiv.org/html/2403.02545)。
  - HSTU（2024）：把 DLRM 的数千个异构特征"序列化"为 item/action 交错序列，数值计数特征直接丢弃。每个 item 位置的输出经一个小网络给出多任务预测。
  - HSTU 的数字：【离线】NE（E-Task / C-Task）从 DLRM 的 .4982/.7842 降到 .4845/.7645；【线上】+12.4% / +4.4%。DLRM 约在 2000 亿参数饱和；作者也承认"在低算力区间 DLRM 可能优于 GR"。来源：[arXiv 2402.17152](https://arxiv.org/html/2402.17152)。
- **Alibaba SIM（CIKM'20）**：
  - GSU 从任意长度的原始行为中按候选检索出子序列，ESU 再对子序列做精确 target attention。
  - 【线上】2019 年起部署在展示广告，序列长度 54,000，CTR +7.1%、RPM +4.4%。
  - 来源：[arXiv 2006.05639](https://arxiv.org/abs/2006.05639)。

### Inferences
- **"序列模块作为一个 block"的证据链**：
  - YouTube：没有显式序列，MMoE 接在共享隐层之上。
  - Pinterest：TransAct 的输出向量作为一组特征进入 DCN v2，再接多头。
  - 快手：TWIN/TWIN-V2 输出"长期兴趣向量"作为 CTR 模型的输入。
  - 抖音：Sequence Module 先产出 e_s，RankMixer 再把它 token 化。
  - Alibaba：SIM 的 ESU 输出与 DIEN 等特征一起进入 MLP（这一点是推断，正文未核验）。
  - 结论：对本项目而言，"DIN/Transformer 序列模块 → concat → shared-bottom 或 MMoE → towers"完全是工业同构。
- **何时值得把序列并入 backbone**：OneTrans 的 S-token+NS-token 联合 attention 是在 29B 样本上才把 UAUC 提升到 +1.77~2.79%。HSTU 自己也承认低算力下不如 DLRM。在 1K 用户的规模上，统一 backbone 的收益没有证据支撑。
- **各公司加块的顺序（共性）**：
  1. 先做 embedding + MLP / Wide&Deep；
  2. 加多任务（shared-bottom → MMoE → PLE/CGC → HoME 等修补版）和偏差塔；
  3. 加短序列 target attention（DIN → Transformer / TransAct）；
  4. 加长序列检索（SIM → TWIN → TWIN-V2）；
  5. 加个性化门控（PPNet/PEPNet，快手特色）；
  6. 把交叉 backbone 升级为可扩展结构（DCNv2 → DHEN → Wukong / RankMixer），讲究 scaling law；
  7. 序列与交叉统一 / 生成式（HSTU、OneTrans、OneRec）。

### Gaps
- PLE（Tencent RecSys'20）全文的抓取被 ACM 403 拒绝，腾讯视频的完整结构和线上数字未核验。（本项目的 survey 里已有 HoME 论文给出的 PLE 与 MMoE 的 GAUC 对比。）
- DIN/DIEN/CAN/STAR 的全文未读。SIM 只核验了摘要，所以 ESU 输出与 DIEN 拼接这一点未核验。
- DHEN 摘要没有给出模块清单和数据规模。

## Q4. 开源端到端复现：有没有在 KuaiRand 上把 序列 + 门控 + MMoE 拼起来并报告数字的仓库？

### Takeaway
没有找到任何一个公开仓库在 KuaiRand 上同时组装"序列 + PEPNet 门控 + MMoE/PLE"并报告结果。

多任务部分有可对照的公开数字：STEM（腾讯，AAAI'24）的 KuaiRand-1K 表。框架方面，FuxiCTR 有 PLE；MMLRec 有 MMoE/PLE/PEPNet，但用的是 KuaiRec，不是 KuaiRand。

### Cited Findings
- **STEM 的 KuaiRand-1K 实验设置**：1K 用户、189K 物品、32 个字段、8 个任务。切分为 10.9M 训练 / 0.39M 验证 / 0.42M 测试（没有按本项目的时间协议切）。各任务正样本率从 37.76% 到 0.08%。embedding 维度 16，expert 为 [512, 512, 512]，所有方法同配置 — [arXiv 2308.13537](https://arxiv.org/html/2308.13537)。
- **STEM 的结果**【离线】平均 AUC：
  - Single-Task 0.8433
  - Shared-Bottom 0.8234（MTL gain −0.0199；任务 F 从 0.8821 跌到 0.7820）
  - OMoE 0.8407
  - MMoE 0.8437（+0.0003）
  - PLE 0.8435（+0.0002）
  - ME-PLE 0.8445
  - STEM 0.8480（+0.0047）
  - 来源：[arXiv 2308.13537](https://arxiv.org/html/2308.13537)。
- 检索没有找到在 KuaiRand 上跑 MMoE+PLE+PEPNet 的单一仓库。Scenario-Wise Rec 基准在 KuaiRand 上报告了 MMoE 与 PLE，两者接近持平；MMLRec 的数据集是 KuaiRec 而非 KuaiRand — [搜索结果: Scenario-Wise Rec arXiv 2412.17374](https://arxiv.org/pdf/2412.17374)；[MMLRec mirror](https://www.gitlink.org.cn/mirrors/MMLRec-A-Unified-Multi-Task-and-Multi-Scenario-Learning-Benchmark-for-Recommendation)；[FuxiCTR PLE](https://github.com/reczoo/FuxiCTR/blob/main/model_zoo/multitask/PLE)。
- 已有 survey 的结论（不重复展开）：RecBole/FuxiCTR/torch-rechub/DeepCTR 不内置 KuaiRand。可直接加载 KuaiRand 的有 HSTU 预处理脚本、UniRank、Scenario-Wise-Rec、RecJourney。没有任何框架用 `log_random` 做测试集 — 见 `docs/reports/KuaiRand models survey.md`。

### Inferences
- 在 KuaiRand-1K 上，"MMoE vs PLE"的差异处在噪声量级（平均 AUC 差 0.0002）。真正显著的是 Shared-Bottom 在稀疏任务上的负迁移（−0.0199）。因此本项目多任务部分值得报告的对比是："单任务 vs shared-bottom vs MMoE"，以及"稀疏任务（follow/forward/comment）是否被稠密任务拖累"，而不是 PLE 比 MMoE 高多少。
- STEM 的切分不是时间切分，本项目的数字不能和它的绝对值比较。

### Gaps
- Scenario-Wise Rec 与 SMES 的 KuaiRand 表格数值未逐一抓取核对，这里只有搜索摘要。
- EasyRec、PaddleRec、TorchRec 是否有 KuaiRand 示例未查。

## Q5. 小规模离线项目（1K 用户、约 500 万训练曝光、单张 3060）上，哪些块可能有可测收益？哪些只在工业规模才回本？

### Takeaway
论文里关于"数据规模依赖"的明确陈述几乎都指向同一个结论：可扩展 backbone（RankMixer / Wukong / HSTU / OneTrans）的优势出现在百亿到万亿样本、高算力区间，HSTU 甚至明说低算力区间 DLRM 可能更好。

在 1K 用户的规模上，最可能测出收益的是：
- 短序列 target attention（TransAct 消融里序列是收益最大的单块）；
- 多任务里避免负迁移（独立 tower / MMoE vs shared-bottom）；
- 偏差 / 位置类 side tower（本项目的 random 测试集正好可用来检验）。

PEPNet 式的用户级门控在 1K 用户上缺少多样性，长序列检索与可扩展 backbone 预期收益很小。

### Cited Findings
- **可扩展 backbone 的规模前提**：
  - RankMixer：万亿级数据、每天万亿条记录；质量"主要与总参数量相关" — [arXiv 2507.15551](https://arxiv.org/html/2507.15551)。
  - Wukong：约每 4 倍复杂度带来 0.1% 提升；在 1460 亿条数据结束时仍在提升，作者称数据可能仍不足以让最大模型收敛 — [arXiv 2403.02545](https://arxiv.org/html/2403.02545)。
  - Wukong 在小型公开数据集（Frappe、KuaiVideo 等）上 AUC 也最优，但没有分析小数据区间 — [同上](https://arxiv.org/html/2403.02545)。
  - HSTU 明言 DLRM 在低算力区间可能优于 GR，而且把 GR 的简化特征集喂给 DLRM 会退化（NE .4982 → .5053），说明手工统计特征在中小规模仍然很重要 — [arXiv 2402.17152](https://arxiv.org/html/2402.17152)。
  - OneTrans 的统一 backbone 收益是在 29.1B 曝光上测得 — [arXiv 2510.26104](https://arxiv.org/html/2510.26104v3)。
- **序列的收益**：
  - TransAct：序列越长收益越大，但呈次线性；平均池化只有 +0.21%，Transformer 做 early fusion（concat 候选）可到 +9.40% — [arXiv 2306.00248](https://arxiv.org/html/2306.00248)。
  - TWIN-V2 依赖全生命周期序列：论文称能力上可处理 10^6 条，实验中每个用户上限 100,000 条 — [arXiv 2407.16357](https://arxiv.org/html/2407.16357)。
- **个性化门控与多任务**：
  - PEPNet 的离线实验有 7.6万–11万用户、每域约 5000 万样本，而且是多域多任务 — [arXiv 2302.01115](https://arxiv.org/html/2302.01115v3)。
  - YouTube 的 MMoE 收益是在"等计算量"条件下测的，8 个 experts 的 engagement 增益只有 +0.45% — [RecSys'19](https://daiwk.github.io/assets/youtube-multitask.pdf)。
  - HoME 的增益源于 20+ 个任务稀疏度相差约 100 倍时 expert 塌缩，修补后带来约 0.15–0.6 个百分点的提升 — [arXiv 2408.05430](https://arxiv.org/html/2408.05430v1)。
  - KuaiRand-1K 上 MMoE、PLE 相对单任务 ≈ +0.0003，Shared-Bottom −0.0199 — [arXiv 2308.13537](https://arxiv.org/html/2308.13537)。

### Inferences
**可能看得到收益的块**（按优先级）：
1. **短序列 DIN / target attention 或小 Transformer。** KuaiRand-1K 每个用户平均有数千条曝光，序列很长，用户内信息丰富。尤其要做 concat 式 early fusion（把候选拼到每个历史动作上），对应 TransAct 的结论。
2. **多任务结构。** 在 is_click / long_view 之外加入 like/follow 等稀疏任务时，用 MMoE 或独立 tower 避免 shared-bottom 的负迁移。
3. **位置 / 曝光偏差的 shallow tower。** YouTube 的线上收益是 +0.24%，而本项目的 `log_random` 测试集可以直接检验 unbiased 效果。
4. **轻量交叉层（DCNv2）。**

**预期收益小或噪声级的块**：
- PEPNet / PPNet：1K 用户的先验多样性低。不过 KuaiRand 的 tab 字段可以当作"域"，EPNet 值得作为一个小实验，注意这一点是推断。
- PLE vs MMoE、HoME：任务数少时塌缩不明显。
- RankMixer / Wukong / OneTrans / HSTU 式可扩展 backbone：论文的收益都依赖 scaling。
- TWIN 式长序列检索：1K 用户的全量历史可以直接放进显存，检索的意义在于节省算力，而不在于精度。

**简历叙事建议**：在小数据上复现"相对结论"（序列 > 无序列；MMoE ≥ shared-bottom 在稀疏任务上；去偏塔在 random 测试集上的作用）。可扩展 backbone 只作为"在 27K/Kaggle 上验证 scaling 趋势"的扩展项。

### Gaps
- 没有找到任何论文明确给出"多少用户 / 样本以下 MMoE、PEPNet、RankMixer 不再有效"的阈值。上面的判断都是根据论文实验规模做的推断。
- TransAct 的序列长度曲线（Fig. 4）没有给出数值。
