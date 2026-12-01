# Ranking from scratch：KuaiRand-1K 推荐排序实验

从零搭一套工业式精排：在快手公开的 KuaiRand-1K 曝光日志上，按 GBDT → 深度 CTR → 用户序列 → 多目标 → 无偏评估的顺序逐层做实验，再逐模块替换与叠加（DIN / Transformer / GRU / SIM 检索、LHUC / PPNet 门控、DCN-v2 / GDCN / MaskNet / FinalMLP / RankMixer、MMoE / PLE / STEM / HoME），每个变体多种子 + 配对 bootstrap 判显著，为之后的生成式推荐做准备。

- **模型结构总览图（论文 overview 风格，真实维度）：[docs/figures/model_architecture.pdf](docs/figures/model_architecture.pdf)**（[HTML 版](docs/figures/model_architecture.html)）
- 模块研究（逐层替换的预期与结果）：[docs/MODULES.zh-CN.md](docs/MODULES.zh-CN.md)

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
- 文献调研：[docs/reports/KuaiRand models survey.md](docs/reports/KuaiRand%20models%20survey.md)
- 把三个交互页接入 RLearning 站点的交接 prompt：[docs/handoff/rlearning-integration-prompt.md](docs/handoff/rlearning-integration-prompt.md)
- 数据：`data/raw/data/`（Kaggle 镜像 `annanet/kuairand-1000`，与官方 Zenodo 发布一致）
- 环境：conda `rec` → `D:/code/miniconda3/envs/rec/python.exe`
