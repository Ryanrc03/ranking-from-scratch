# Day 2 方案：深度 CTR 模型（2026-10-22）

前置：Day 1 结果见 [EXPERIMENT_LOG](EXPERIMENT_LOG.md)（LightGBM F1：click GAUC tab1 0.652 / random 0.618），
协议见 [PLAN §4](PLAN.zh-CN.md)。本文定下 Day 2 的输入编码、模型、训练方式和实验矩阵，并在动手前写下预期，跑完再对照。

## 1. 先看数据：id embedding 能查到多少

深度 CTR 模型相对 GBDT 多出来的能力有两条：高基数 id 的 embedding（记忆），和显式/隐式的特征交叉（泛化）。
前者有没有用，取决于评估集里的 id 在训练集里见过多少。词表只从 train 建，出现次数 ≥ 2 的 id 才进词表，其余归 OOV（下标 0）：

| 字段 | train 词表 | valid 覆盖 | test 覆盖 | random 覆盖 |
| --- | --- | --- | --- | --- |
| video_id（≥1 次） | 2,119,510 | 25.8% | 15.1% | 69.9% |
| video_id（≥2 次，采用） | 686,346 | 20.1% | 11.5% | 50.9% |
| author_id（≥2 次，采用） | 402,555 | 75.8% | 68.5% | 97.3% |
| user_id | 1,000 | 100% | 100% | 100% |

读法：

- test 上 88% 的曝光查不到 video_id embedding，video_id 对有偏 test 基本是噪声，甚至因为占用参数和过拟合而有害。
- random 上一半的曝光能查到 video_id，因为随机池只有 7.4k 个视频且更老（EDA §5）。所以 **video_id 消融在 test 和 random 上可能方向相反**：
  这不是"id 对无偏偏好有帮助"，而是随机池恰好是熟视频。解读时要把这一点和策略偏差分开（Day 5 再细拆）。
- 只出现 1 次的视频占 train 视频的 68%，它们的 embedding 只被更新一次，接近随机初始化，所以设最小词频 2。
- user_id 只有 1,000 个且全覆盖；F1 里的 onehot_feat3（394 个取值）已经是 user_id 的近似代理，所以加 user_id 的增量预计很小。

## 2. 输入编码：与 LightGBM 同一个特征集

为了让"模型对比"成立（CLAUDE.md 规则 5），深度模型吃的就是 LightGBM 用的 84 列 F1，只是编码方式不同；id embedding 作为特征集的改动单独标注。

| 部分 | 列 | 编码 |
| --- | --- | --- |
| 类别域（27 个） | F1 的 26 个类别列 + hour | 每列从 train 建词表（≥1 次），未见值与缺失都映射到 0；每个域一个 embedding 表，维度 d |
| 稠密（58 列 + 缺失标记） | F1 其余数值列 | 计数类（滚动 n/click/lv、粉丝数、注册天数、时长、user_gap_s、视频年龄）先 log1p；再用 train 的均值 / 标准差标准化；NaN 填 0 并加一列缺失标记 |
| id 域（可选） | user_id、author_id、video_id | 词表规则见 §1；在配置里用 `id_fields` 打开，特征集记为 `F1+uid`、`F1+uid+aid+vid` 等 |

张量缓存到 `data/processed/tensors/`：每个 split 一组 `cat.npy`（int32）、`dense.npy`（float32）、`y.npy`（4 个标签）和 `meta.parquet`；
train 在落盘前按固定种子打乱行序。训练时以 memmap 分块读取、块内再打乱，不把整表装进内存，同一套代码可以直接搬到 27K。
train 张量约 5.0M × (30 + 75) × 4 B ≈ 2.1 GB，峰值内存在建缓存那一步（与 LightGBM 的 `load_split` 相同，约 2.5 GB）。

## 3. 模型

三个模型共用同一个 embedding 层（每个域 d 维，稠密向量直接拼接），只在"交叉"部分不同：

| 模型 | 结构 | 交叉方式 | 参考 |
| --- | --- | --- | --- |
| Embedding + MLP | concat(域 embedding, 稠密) → MLP [512, 256, 128] → logit | 隐式（MLP 自己学） | YouTube DNN / Wide&Deep 的 deep 部分 |
| DeepFM | 一阶线性 + FM 二阶（所有域向量两两内积；稠密列 j 作为向量 x_j·v_j 参与）+ 同一个 MLP | 显式二阶 + 隐式 | Guo et al. 2017 |
| DCN-v2 | x_{l+1} = x_0 ⊙ (W_l x_l + b_l) + x_l，3 层满秩 cross，堆叠在 MLP 之前 | 显式有界阶（每层多一阶）+ 隐式 | Wang et al. 2021 |

训练统一：BCE，Adam lr 1e-3，batch 4096（约 1,226 步 / epoch），每 1/4 epoch 在 valid 上算一次 AUC，
保留 valid AUC 最好的权重，跑满 3 个 epoch（patience 设为 12，保证每个运行都有完整曲线供实验 (d) 使用），种子固定。不调参，三个模型用同一套超参比。

## 4. 实验矩阵

| 编号 | 改动 | 特征集 | 回答什么 |
| --- | --- | --- | --- |
| (a) | MLP / DeepFM / DCN-v2，click；最好的一个再跑 long_view | F1 | 同样的输入，神经网络的交叉比 GBDT 强还是弱 |
| (b) | 最好的模型 + uid；+ uid + aid；+ uid + aid + vid | F1+id | id 记忆对有偏 test 和 random 各是帮助还是伤害 |
| (c) | embedding 维度 d = 8 / 16 / 32 | F1（或 b 中最好的） | 容量是不是瓶颈 |
| (d) | 每 1/4 epoch 的 valid AUC 曲线，3 个 epoch，有 id 与无 id 对比 | F1 vs F1+id | one-epoch 现象（Zhang et al. 2022）：第二个 epoch 开始 valid 掉，是否由 id embedding 引起 |

## 5. 动手前的预期（跑完对照）

1. (a) 同一个 F1 上，深度模型大概率追不上 LightGBM：F1 的信号主要在 50 多列滚动统计（稠密、单调、带长尾），这正是树模型的主场；
   深度模型的交叉优势在"大量低基数类别域"的组合上，而 F1 里大部分类别域只有 2–30 个取值。预计 GAUC 差距在 ±0.01 以内，DCN-v2 ≥ DeepFM ≥ MLP 但差距很小。
2. (b) 加 video_id：test 不涨或略降，random 可能上涨（覆盖 51%）。加 author_id：两边都应该小涨，因为 test 覆盖也有 69%。
3. (d) 有 video_id 时第二个 epoch valid 会明显掉（id embedding 在第二遍开始记住训练集），无 id 时曲线应该更平。

## 6. 实现清单

- `kurec/tensors.py`：`fit_encoder` / `encode` / `build_tensors` / `load_tensors` / `ChunkStream`，带单测。
- `kurec/models/deep.py`：`FieldEmbedding`、`EmbMLP`、`DeepFM`、`DCNv2`、`fit`、`predict`，带单测（FM 项对暴力两两求和、cross 层公式、玩具数据可学）。
- `kurec/train.py`：新增 `model.type = "deep"` 分支；评估集与 Day 1 完全相同；`metrics.json` 记录逐次评估的 valid 曲线。
- `scripts/build_tensors.py`；`configs/d2_*.json` 每个运行一个文件。

## 7. 结果与预期对照（2026-10-22）

运行 #7–#15，明细与逐条结论见 [EXPERIMENT_LOG](EXPERIMENT_LOG.md)，图见 [figures/day2_deep_ctr.html](figures/day2_deep_ctr.html)。
差值一律是配对用户 bootstrap 的 95% 区间（`scripts/compare_runs.py`，`--set test_tab1` 看有偏集）。

| 预期（§5） | 结果 | 判定 |
| --- | --- | --- |
| 1. 同一 F1 上深度模型追不上 LightGBM，差距 ±0.01 内；DCN-v2 ≥ DeepFM ≥ MLP 但差很小 | 三个都略超 LightGBM：tab1 +0.0006 ~ +0.0022，random +0.004 ~ +0.008（DCN-v2 d=16 / d=32 显著）；三种结构之间不显著，MLP 与 DeepFM 打平 | 方向错，量级对。没料到的是：优势集中在 random 上，有偏集上几乎打平 |
| 2. 加 video_id：test 不涨或略降，random 可能上涨（覆盖 51%）；加 author_id 两边小涨 | video_id：tab1 −0.0004、random +0.0014，均不显著；random 上能查到 id 的那一半行并没有涨（−0.0023）。author_id 两边都是 0 | 前半句对，后半句的机制不成立；author_id 判断错 |
| 3. 有 video_id 时第 2 个 epoch valid 明显掉，无 id 时平 | 完全符合，而且 author_id 单独就足以触发：0.804 → 0.781（+aid）/ 0.764（+aid+vid），train loss 0.51 → 0.28 | 对 |

三点解读：

- **为什么深度模型在 random 上占优、在有偏集上打平**：有偏 test 与 train 同分布（同一推荐策略、新视频），两类模型都把 F1 的信号吃干净了；
  random 曝光的视频落在训练分布里**稀疏的中段**，而不是尾部：视频年龄中位数 23 天（train 2 天），但超过 train p90 的比例是 0%；
  滚动计数超过 train p90 的比例 random 也不比 test 高（video_n_all 0.13 vs 0.16，author_n_all 0.26 vs 0.25，ua_n_all 0.01 vs 0.17）。
  所以不是"外推"，而是"在样本稀少的区域里插值"：树在稀疏区域的切分点少、分段粗，网络是平滑函数，插值更稳；
  random 上 LogLoss 也是网络更低（MLP 0.632 vs LightGBM 0.648）。这是假设，Day 5 按视频年龄 / 滚动计数分位数分桶看增益来验证。
- **为什么 author_id 没用**：F1 里已经有作者的 1d / 7d / 全量滚动点击率和用户×作者交叉统计，作者 embedding 能学到的"这个作者好不好"已经以无偏差、无过拟合的形式在特征里了；
  embedding 唯一新增的是作者之间的相似性，而训练样本不够支撑 40 万个作者向量。
- **为什么 video_id 在 random 上没有帮助**：embedding 在有偏日志上学到的是"这个视频在被推荐给目标用户时表现如何"，带着策略的选择；
  换成随机曝光，同一个视频面对的是另一批用户，这部分记忆迁移不过去。这与 EDA §5 对"随机池更熟"的担心相反：熟视频并没有让 id 特征占便宜。

对后续的影响：Day 3 的 DIN 序列元素里 video_id 仍要用（序列里的 id 是"用户看过什么"，作用于 target attention 的相似度，不是记忆单条样本的标签），
但要注意同样的 one-epoch 问题，沿用"按 valid 取最好权重"并把序列 id 的 embedding 与候选 id 共享。
