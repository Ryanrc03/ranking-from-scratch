# Ranking from scratch：KuaiRand-1K 推荐排序实验

从零搭一套工业式精排：在快手公开的 KuaiRand-1K 曝光日志上，按 GBDT → 深度 CTR → 用户序列 → 多目标 → 无偏评估的顺序逐层做实验，再逐模块替换与叠加（DIN / Transformer / GRU / SIM 检索、LHUC / PPNet 门控、DCN-v2 / GDCN / MaskNet / FinalMLP / RankMixer、MMoE / PLE / STEM / HoME），每个变体多种子 + 配对 bootstrap 判显著，为之后的生成式推荐做准备。

- **模型结构总览图（论文 overview 风格，真实维度）：[docs/figures/model_architecture.pdf](docs/figures/model_architecture.pdf)**（[HTML 版](docs/figures/model_architecture.html)）
- 模块研究（逐层替换的预期与结果）：[docs/MODULES.zh-CN.md](docs/MODULES.zh-CN.md)

- **学习线（3 天，跟王树森推荐系统公开课手写多目标 → 特征交叉 → 行为序列，代码、运行、report 都在 `learn/`）：[learn/README.md](learn/README.md)**
- 计划与评估协议：[docs/PLAN.zh-CN.md](docs/PLAN.zh-CN.md)
- 数据分析：[docs/EDA.zh-CN.md](docs/EDA.zh-CN.md)；指标、环境与基线方案：[docs/BASELINE.zh-CN.md](docs/BASELINE.zh-CN.md)；实验记录：[docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)
- **总结（5 天的结果、三个主要发现、预期错了的地方、简历要点）：[docs/WRITEUP.zh-CN.md](docs/WRITEUP.zh-CN.md)**
- **第二阶段计划（1K 上逐模块试验 → 叠加 → 迁到 27K）：[docs/ROADMAP_1K.zh-CN.md](docs/ROADMAP_1K.zh-CN.md)**
- 各阶段方案与结果：深度 CTR [docs/DEEP_CTR.zh-CN.md](docs/DEEP_CTR.zh-CN.md)；用户序列 DIN [docs/DIN_SEQ.zh-CN.md](docs/DIN_SEQ.zh-CN.md)；多目标 [docs/MTL.zh-CN.md](docs/MTL.zh-CN.md)；无偏评估与去偏 [docs/DEBIAS.zh-CN.md](docs/DEBIAS.zh-CN.md)
- 结果图：Day 2 [docs/figures/day2_deep_ctr.html](docs/figures/day2_deep_ctr.html)；Day 3–5 [docs/figures/day3_5_results.html](docs/figures/day3_5_results.html)
- 模型输入可视化（数据流、84 维特征、时间窗）：[docs/figures/input_overview.html](docs/figures/input_overview.html)
- LightGBM 原理讲解（论文风格，含真实树结构与样本轨迹）：[docs/figures/lightgbm_explained.html](docs/figures/lightgbm_explained.html)
- 提升树训练实验台（可交互：逐轮长树、看 loss 下降、GBDT / XGBoost / LightGBM 对比）：[docs/figures/boosting_lab.html](docs/figures/boosting_lab.html)
- KuaiRand-Pure 全漏斗（召回 → 精排）：方案 [docs/FUNNEL_PURE.zh-CN.md](docs/FUNNEL_PURE.zh-CN.md)；精排三轮的结果 [docs/RANK_RESULTS.zh-CN.md](docs/RANK_RESULTS.zh-CN.md)、[docs/RANK2_RESULTS.zh-CN.md](docs/RANK2_RESULTS.zh-CN.md)、**Transformer 结构 [docs/RANK3_TRANSFORMER.zh-CN.md](docs/RANK3_TRANSFORMER.zh-CN.md)**（结构示意与结果图：[docs/figures/rank3_transformer.html](docs/figures/rank3_transformer.html)）、**LHUC 门控与 RankMixer 主干 [docs/RANK4_LHUC_MIXER.zh-CN.md](docs/RANK4_LHUC_MIXER.zh-CN.md)**（图：[docs/figures/rank4_lhuc_mixer.html](docs/figures/rank4_lhuc_mixer.html)）
- **公开基准对标（KuaiRand-Pure next-item，FuXi / HSTU 的协议；同一评测下高于公开最好结果）：[docs/BENCH_NEXTITEM.zh-CN.md](docs/BENCH_NEXTITEM.zh-CN.md)**（图：[docs/figures/bench_nextitem.html](docs/figures/bench_nextitem.html)）
- **生成式推荐（语义 ID → 生成式检索 → Qwen 微调，TIGER / MiniOneRec 的路线；同一基准和漏斗的无偏尺子上各量一遍）：[docs/GENREC.zh-CN.md](docs/GENREC.zh-CN.md)**（图：[docs/figures/genrec.html](docs/figures/genrec.html)）
- **生成式推荐第二轮（“先生成簇、再生成视频”的两级模型，在公开基准的三档输入上追平同输入的 ID 模型；差距的定位，以及“省计算不是这个结构的优势”的对照）：[docs/GENREC2_ARCH.zh-CN.md](docs/GENREC2_ARCH.zh-CN.md)**（图：[docs/figures/genrec2.html](docs/figures/genrec2.html)）
- **生成式推荐第三轮（两级生成比 ID 模型高出的 0.002 从哪来：对齐训练轮数之后，这 0.002 的大部分（对 88 轮的 ID 模型 +0.0013 [+0.0004, +0.0021]；ID 模型也训到 92 轮之后 +0.0005 [−0.0003, +0.0013]）由一个没有任何簇一级成分的全量 softmax（查询多过一层 MLP、多一项辅助损失）就能拿到（92 轮对 92 轮时这一项的区间含 0：ID 模型多训 4 轮也在涨，两级定稿对它也只剩 +0.0008 [−0.0000, +0.0017]）；两级结构在它之上只多 +0.0003 – +0.0012，没有站住，它改变的是增益分给哪些用户（回到看过的簇的更高，去新簇的更低）。最初"增益来自簇一级的成分"的结论，是拿一个少训 16 轮的对照得出的）：[docs/GENREC3_GAIN.zh-CN.md](docs/GENREC3_GAIN.zh-CN.md)**（图：[docs/figures/genrec3.html](docs/figures/genrec3.html)）
- **生成式推荐学习手册（七步：读什么、先猜什么、跑什么，带折叠的答案和论文清单）：[docs/GENREC_STUDY.zh-CN.md](docs/GENREC_STUDY.zh-CN.md)**
- 文献调研：[docs/reports/KuaiRand models survey.md](docs/reports/KuaiRand%20models%20survey.md)
- 把三个交互页接入 RLearning 站点的交接 prompt：[docs/handoff/rlearning-integration-prompt.md](docs/handoff/rlearning-integration-prompt.md)
- 数据：`data/raw/data/`（Kaggle 镜像 `annanet/kuairand-1000`，与官方 Zenodo 发布一致）
- 环境：conda `rec` → `D:/code/miniconda3/envs/rec/python.exe`
