# 模块研究：在 1K 上逐层替换精排模块（2026-10-23 起）

计划见 [ROADMAP_1K](ROADMAP_1K.zh-CN.md)，各模块的工业背景见 [调研报告](reports/工业精排架构与模块组合.md)。
代码：`kurec/models/rank.py`（每层一个注册表，config 选模块），`kurec/variants.py`（多种子汇总与配对比较），`scripts/variant_compare.py`。

## 1. 设置

- **底座 B0**（`configs/m0_b0.json`）= #31 的结构：F1 + 目标 author/tag，DIN 最近 10 条，3 层 DCN-v2，PLE（1 个专属专家 + 2 个共享专家），四个任务等权。
  用新的模块化代码在种子 0 上重跑，结果与 #31 完全一致：tab1 0.6616 / 0.6845，random 0.6366 / 0.6558。
- **变体**：每个变体只改一层，跑 3 个种子（`<name>_s0..2`）；B0 跑 5 个种子。
- **判据**：用 3 个种子的平均分对 B0 的种子平均分做配对用户 bootstrap。
  - tab1 同时报按用户和按请求两种 GAUC；按请求的区间按用户整簇重采样（`gauc_diff_bootstrap(cluster=user)`）。
  - random 只报按用户 GAUC。
  - 主判据见各阶段。
- **训练设置与 Day 3–4 相同**：lr 1e-3，batch 4096，最多 3 个 epoch，每 1/4 epoch 评估一次，patience 4，按四个任务的 valid AUC 均值选 checkpoint。

## 2. 动手前的预期（写于任何变体出结果之前，只看过 B0 种子 0）

| 阶段 | 变体 | 预期（相对 B0，tab1 按用户 GAUC，除非另说） |
| --- | --- | --- |
| 噪声 | B0 × 5 种子 | 种子 std：tab1 0.0005–0.001，random 0.002–0.004；3 种子平均后的配对区间宽约 ±0.001（tab1） |
| M1 | 显式用户状态（最近 10 / 50 条的 click / lv / like 率、连续划走、session 深度） | click / lv 在 +0.000 到 +0.002 之间：DIN 的 10 条序列已经携带了大部分状态；按请求 GAUC 不变（±0.0005） |
| M4 | DCN 1 / 2 / 4 层、低秩 64 / 128 | 都在 ±0.001 内；2 层 ≈ 3 层 |
| M4 | DCN-Mix、GDCN、MaskNet、FinalMLP | 都在 ±0.002 内，没有显著胜者 |
| M4 | 纯 MLP（去掉 cross） | −0.000 到 −0.002 |
| M4 | 小型 RankMixer（8 个 token × 64 维，2 层） | −0.003 到 +0.002；在这个数据规模上不会胜出 |
| M2 | DIN + 时间分桶 | +0.000 到 +0.002 |
| M2 | Transformer（目标注意力池化 / early fusion + 均值池化）、GRU | 都在 ±0.002 内：10 条序列上，编码器的增益有限 |
| M2 | 按反馈拆三路（最近 50 条） | −0.002 到 +0.001：50 条的窗口在 Day 3 里变差过，拆分只能部分弥补 |
| M2 | **检索式序列：同作者最近 20 条** | tab1 +0.001 到 +0.004，按请求 +0.001 到 +0.003；这是唯一给候选带来新信息的序列变体。增益有上限，因为 ua / utag 统计已经携带了"用户对这个作者 / tag 的点击率" |
| M2 | 检索式序列：同 tag 最近 50 条；两者都加 | tag 比 author 小（tag 很粗）；两者都加 ≈ 只加 author |
| M3 | LHUC（x0 门控）、PPNet（任务塔门控）、POSO 式、PEPNet | click / lv 都在 ±0.001 内；PPNet 和 PEPNet 让 like +0.000 到 +0.004，因为每个任务塔有了自己的门 |
| M5 | 损失权重：like / follow ×3 | like +0.002 到 +0.005，click / lv −0.000 到 −0.001 |
| M5 | 损失权重：like / follow ×10 | like 比 ×3 更高，但 click / lv −0.001 到 −0.002 |
| M5 | 不确定性加权 | 效果接近 ×3：稀疏任务的损失小，学出来的权重会变大 |
| M5 | 两层 PLE | ±0.001 |
| M5 | STEM-lite（like / follow 专属 embedding） | **like +0.003 到 +0.008**，收回单任务差距（0.010）的大部分；click / lv 不变 |
| M5 | HoME-lite（{click, lv} 与 {like, follow} 分组 + BN/Swish 专家） | like +0.000 到 +0.004 |
| M6 | 请求内 listwise 辅助损失（click 或 lv，权重 0.3） | 被加的那个目标按请求 GAUC +0.001 到 +0.003，按用户 −0.001 到 +0.001；LogLoss 略差 |

## 3. 结果

（跑完后填写）
