# Day 4 方案：多目标排序（2026-10-23）

前置：Day 3 结论见 [DIN_SEQ §7](DIN_SEQ.zh-CN.md)。底座固定为 Day 3 最好的输入 F2[all,N=10,aid+tag]（F1 + 最近 10 条曝光的 author / tag / 反馈，DIN 池化，DCN-v2 cross），
单任务对照是 #24（click）与 #26（long_view）。本文定下目标、结构、融合方式与实验矩阵。

## 1. 先看标签：四个目标有多稀疏、彼此怎么嵌套

| | train | valid | test tab1 | random |
| --- | --- | --- | --- | --- |
| is_click | 0.381 | 0.381 | 0.442 | 0.174 |
| long_view | 0.265 | 0.266 | 0.313 | 0.084 |
| is_like | 0.0151 | 0.0144 | 0.0212 | 0.0056 |
| is_follow | 0.00113 | 0.00088 | 0.00102 | 0.00019 |
| P(long_view \| click) | 0.690 | 0.692 | 0.704 | 0.482 |
| long_view 中没有 click 的比例 | 0.7% | 0.8% | 0.5% | 0.3% |
| like 中没有 click 的比例 | 31% | 32% | 35% | 53% |
| follow 中没有 click 的比例 | 13% | 15% | 10% | 25% |

train 里 like 正例 75,819 条（908 个用户有过），follow 只有 5,673 条（652 个用户）。可评估性：test tab1 上 like 有 864 个用户可算 GAUC（覆盖 94% 的行），follow 572 个（65%）；
**random 上 like 只有 239 个正例、86 个用户，follow 只有 8 个正例**。所以稀疏目标的结论只看 test tab1，random 上 like 只作参考，follow 不报。

读法：

- long_view 几乎完全嵌套在 click 里（99% 以上的 long_view 有 click），正好满足 ESMM 的前提：p(lv) = p(click) · p(lv | click)，条件塔在全部曝光上训练，避免"只在点击样本上训 CVR"的样本选择偏差。
- like / follow **不**嵌套在 click 里（31–53% 的 like 没有 click，KuaiRand 的 is_click 是"点进去看"，单列流里不点也能直接点赞），所以不对它们用 ESMM。
- click 与 long_view 的相关系数 0.76，click 与 like 只有 0.08、like 与 follow 0.12：强相关的一对适合共享，弱相关的稀疏目标是"跷跷板"的高发区。

## 2. 为什么要多任务

工业排序同时预测多个目标再融合成一个分。单独训练每个目标的问题：(1) 稀疏目标（follow 0.1%）样本太少，单独训练 embedding 学不好；(2) 线上要跑多个模型。
多任务共享底层表示，稀疏目标借助密集目标的表示；代价是任务之间可能互相拖累（负迁移、跷跷板：一个目标涨、另一个跌）。

## 3. 结构

共享输入 = Day 3 的 `SeqDCN.encode`（F1 embedding + 目标 item + 最近 10 条池化 + 3 层 cross，输出 x）。在 x 上：

| arch | 结构 | 参考 |
| --- | --- | --- |
| shared | 一个共享 MLP [512, 256]，每个任务一个塔 [128] → logit | shared-bottom（Caruana 1997） |
| mmoe | 4 个专家 MLP [512, 256]；每个任务一个 softmax 门（x → 4 维）加权专家输出，再接任务塔 | MMoE（Ma et al. 2018） |
| ple | 每个任务 1 个专属专家 + 2 个共享专家；每个任务的门只在"自己的 + 共享的"专家上加权（单层 CGC） | PLE（Tang et al. 2020） |
| + esmm | long_view 头改为 p(click) · p(lv \| click)，在 logit 空间里算 | ESMM（Ma et al. 2018） |

损失：四个任务 BCE 等权相加。checkpoint 按 valid 上四个任务 AUC 的平均值选（每个任务的 valid AUC 曲线都记录在 metrics.json）。其余超参与 Day 3 相同。
评估时每个标签用自己的头打分（`kurec/train.py: label_scores`），配对比较（`kurec/compare.py`）也按头取分。

## 4. 融合

线上只有一个排序分。融合用乘法形式 score = Σ_t w_t · log p_t（= Π p_t^{w_t}，`kurec/fusion.py`）：每个目标的概率乘上常数不改变排序，只有权重之比有意义。
w_click 固定为 1，在 valid 上对 w_lv、w_like 做网格搜索，目标函数 = GAUC(click)、GAUC(long_view)、GAUC(like) 的均值；选定后冻结，拿到 test tab1 和 random 上报。
再在 random 上重新搜一次，看"无偏数据选出的权重"与"有偏 valid 选出的权重"是否不同，这是 Day 5 偏差分析的一部分。

## 5. 实验矩阵

| 编号 | 改动 | 回答什么 |
| --- | --- | --- |
| (a) | 单任务 × 4（click、long_view 用 #24 / #26，新跑 like、follow） | 对照 |
| (b) | shared / mmoe / ple，四任务 | 共享是否伤害主任务（跷跷板）；稀疏目标受益多少；专家结构比 shared-bottom 好多少 |
| (c) | 最好的结构 + ESMM（lv \| click） | 条件分解对 long_view 有没有用 |
| (d) | 融合权重：valid 上选 vs random 上选 | 多目标融合；有偏数据选出的权重是否适用于随机曝光 |

## 6. 动手前的预期

写于 MMoE 第一个运行出结果之后（它的 random click / long_view 已经看到：0.636 / 0.659，比单任务的 0.635 / 0.657 略高），所以下面不再预测 MMoE 的 click / long_view。

1. click 与 long_view：三种结构都与单任务打平（±0.002）；强相关的一对共享没有坏处。
2. like：多任务比单任务高（tab1 +0.005 以上），因为 7.6 万个正例不够单独学 embedding，共享 click / long_view 的表示有帮助。follow：多任务增益更大但区间宽。
3. PLE ≥ MMoE ≥ shared 的排序只在 like / follow 上看得出来，click 上三者无差别。
4. ESMM 对 long_view 的 GAUC 无显著影响（排序几乎不变：p(click) 已经被 long_view 头隐式学到），但 long_view 的校准会更好。
5. 融合：valid 上选出的 w_like > 0；在 random 上重选，like 的权重会变小（random 上点赞稀少，偏好信号弱）。

## 7. 结果与预期对照（2026-10-23）

运行 #27–#32，明细见 [EXPERIMENT_LOG](EXPERIMENT_LOG.md)。每个标签都用多任务模型自己的头打分，与同一输入的单任务模型（click #24、lv #26、like #28、follow #29）做配对比较（`scripts/mtl_compare.py`）。

GAUC，test tab1（random 只列 click / long_view；like 在 random 上只有 86 个用户，follow 只有 8 个正例）：

| | click | long_view | like | follow | random click / lv |
| --- | --- | --- | --- | --- | --- |
| 单任务 | 0.6614 | 0.6845 | **0.6606** | 0.6344 | 0.6350 / 0.6565 |
| shared-bottom #30 | −0.0003 | −0.0013 [−0.0016, −0.0009] | **−0.0128** [−0.0226, −0.0023] | +0.0006 | +0.0005 / +0.0008 |
| MMoE #27 | +0.0008 [+0.0004, +0.0012] | −0.0003 | **−0.0163** [−0.0258, −0.0069] | −0.0007 | +0.0008 / +0.0020 |
| PLE #31 | +0.0002 | +0.0001 | **−0.0104** [−0.0200, −0.0010] | +0.0182 [−0.0077, +0.0448] | +0.0017 / −0.0007 |
| PLE + ESMM #32 | −0.0006 | −0.0006 [−0.0010, −0.0003] | −0.0175 | +0.0092 | +0.0006 / −0.0028 |

（第 2 行起是对单任务的配对差；random 的差均不显著。）

| 预期（§6） | 结果 | 判定 |
| --- | --- | --- |
| 1. click / long_view 三种结构都与单任务打平 | 全部在 ±0.0013 内 | 对 |
| 2. like 多任务比单任务高 +0.005 以上；follow 增益更大但区间宽 | **like 全部显著下降 0.010–0.018**；follow 只有 PLE 的点估计为正（+0.018），不显著 | like 方向错：跷跷板发生在稀疏目标上 |
| 3. PLE ≥ MMoE ≥ shared 只在 like / follow 上看得出 | like：PLE 伤得最少（−0.010），shared −0.013，MMoE −0.016；follow：只有 PLE 为正 | 部分对：PLE 最好，但 MMoE 不比 shared 好 |
| 4. ESMM 对 long_view 排序无影响、校准更好 | 排序 −0.0006；校准比 0.985 vs 0.992、ECE 0.0052 vs 0.0048，没有更好 | 前半对，后半错 |
| 5. valid 上 w_like > 0；random 上 like 权重更小 | valid 选出 (1, 0.5, 0.25)；random 上选出 (1, 0, 0.25)：like 权重不变，long_view 权重变 0 | 前半对，后半错（且 random 的差在噪声内） |

解读：

- **跷跷板在 like 上**：like 与 click 的相关只有 0.08，31% 的 like 没有 click；四个 BCE 等权相加时，click / long_view 的损失量级（正例率 38% / 26%）远大于 like（1.5%），
  共享表示被密集目标主导。单任务 like 模型整张网络都为 like 服务，反而更好。PLE 给每个任务留了专属专家，所以伤得最少；follow 的点估计 +0.018 也说明它从共享中得到了一点东西，但 572 个用户的区间太宽。
  这与 PLE 论文报告的现象一致：任务相关性低时 MMoE 也会跷跷板，任务专属专家能缓解但不能消除。可以尝试的下一步：按任务调损失权重 / GradNorm，或 like 单独建模。
- **ESMM 没用**：long_view 本来就 99% 嵌套在 click 里，单独的 long_view 头已经把 p(click) 隐式学进去了，分解不改变排序；ESMM 的价值在 CVR 样本只来自点击、存在样本选择偏差的场景，这里不存在。
- **工程结论**：一个 PLE 模型代替四个单任务模型，click / long_view 无损，like 损失 0.010，follow 持平，训练成本约等于 1.8 个单任务模型。是否值得取决于 like 在业务里的权重。

### 融合（实验 (d)，`scripts/fusion_search.py`，PLE #31 的四个头）

score = log p_click + w_lv · log p_lv + w_like · log p_like；目标函数 = GAUC(click)、GAUC(lv)、GAUC(like) 的均值。

| 权重 (click, lv, like) | test tab1 click / lv / like / 均值 | random click / lv / like / 均值 |
| --- | --- | --- | --- |
| 只用 click 头 (1, 0, 0) | 0.6616 / 0.6631 / 0.4933 / 0.6060 | 0.6366 / 0.6509 / 0.4605 / 0.5827 |
| valid 上选出 (1, 0.5, 0.25) | 0.6496 / 0.6593 / 0.5351 / **0.6147** | 0.6196 / 0.6370 / 0.5009 / 0.5858 |
| random 上选出 (1, 0, 0.25) | 0.6317 / 0.6215 / 0.5776 / 0.6103 | 0.6044 / 0.6120 / 0.5484 / 0.5883（样本内） |

- **click 头对 like 的排序是随机的**（tab1 0.493，random 0.461）：用户内"会点进去"和"会点赞"几乎无关，这正是单一 CTR 分不够、需要多目标融合的直接证据。
- **融合是取舍，不是免费的**：valid 选出的权重让 like GAUC +0.042，代价是 click −0.012、long_view −0.004；三者均值 +0.0087（tab1）/ +0.0031（random）。
- 在 random 上重新选权重，long_view 的权重从 0.5 变成 0：random 上 long_view 与 click 的关系更弱（P(lv | click) 0.48 vs 0.70）。但这一档的目标函数只比 valid 权重高 0.0025，
  而 random 上的 like GAUC 只有 86 个用户，**不能据此说"有偏数据选出的融合权重不适用于随机曝光"**。要回答这个问题需要更大的随机曝光集（27K）。
