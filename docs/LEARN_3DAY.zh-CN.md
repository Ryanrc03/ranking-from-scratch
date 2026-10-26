# 学习线：跟着王树森《推荐系统公开课》在 KuaiRand-1K 上手写排序模型（3 天）

2026-10-26 起。课程：[推荐系统公开课——王树森](https://www.bilibili.com/video/BV19t4y1p7UM)，只看排序、特征交叉、行为序列三章。

## 0. 为什么重做、和旧工作的关系

Day 1–5 和模块研究（[WRITEUP](WRITEUP.zh-CN.md)、[MODULES](MODULES.zh-CN.md)）已经把课里的大部分模型跑过了，但都是用 `kurec/models/rank.py` 这个配置化框架跑的：改 config 就能换模块，出结果快，却不是自己一层层写出来的。

这条学习线换一种做法：

- **先学**：每天先看完当天的课，回答第 2 节列出的问题；
- **再手写**：每个模型一个文件、约 50–100 行，放在 `learn/models/`，不调用 kurec 里的模型；
- **最后对照**：评估协议、数据切分、特征、指标全部复用 kurec，所以手写版的数字可以直接和旧运行做配对比较。旧结果就是参考答案。

## 1. 每天的节奏和统一的实验方式

### 1.1 一天怎么过

| 时段 | 做什么 | 产出 |
| --- | --- | --- |
| 上午 | 看当天的 4–6 节课（每节约 15–25 分钟），回答第 2 节的问题 | 笔记写在本文件当天的"笔记"小节里 |
| 中午 | 每个实验跑之前，先在表里写下预期 | "预期"列 |
| 下午 | 手写模型（先写一个小测试），跑实验；单次约 3–5 分钟 | `runs/` 下的运行目录 |
| 晚上 | 填"结果"列，和预期、旧结果对照，写一段结论 | 当天的"结论"小节 |

**每天的验收标准：**

- 能脱稿讲清当天每个模型的结构和动机；
- 手写版和旧项目对应运行的差距在噪声范围内（tab1 约 ±0.001，random 约 ±0.004，见 [MODULES §3.1](MODULES.zh-CN.md)）；
- 对不上的地方都要能解释原因。

### 1.2 代码：`learn/`

| 文件 | 内容 |
| --- | --- |
| `learn/data.py` | 读 kurec 已缓存的 F1 张量：27 个类别域 + 61 个数值列；默认不含 user/author/video id，`--ids` 才加入。目标 `Y` 每个任务一列；非四个标签的目标（例如播放时长）注册在 `TARGETS` 里 |
| `learn/models/common.py` | `Inputs`（每个域一张 embedding 表，输出域向量 `[B,F,d]` 和拼接后的 `x0`）、`mlp`、`Towers`（每个任务一个塔） |
| `learn/models/*.py` | 每个模型一个文件。`shared_bottom.py` 已写好，是样例；其余文件里只有公式和接口，标了 TODO，由你来写 |
| `learn/train.py` | 训练循环：整个 train 放在 GPU 上，Adam，`Σ w_k·BCE_k`；每半个 epoch 看一次 valid 上第一个任务的 GAUC，保留最好的权重。之后在 test tab1 和 random 上评估并存档 |
| `learn/run.py` | 命令行入口 |

模型接口统一为 `forward(cat [B,F], dense [B,D]) -> logits [B,T]`，构造函数为 `(cardinalities, n_dense, n_tasks, **kw)`。新模型写好后，在 `learn/models/__init__.py` 的 `MODELS` 里注册。

跑一次（在项目根目录下）：

```bash
D:/code/miniconda3/envs/rec/python.exe -m learn.run --name L1_shared_4t --model shared_bottom --tasks is_click,long_view,is_like,is_follow
```

和任意旧运行做配对比较（同一批重采样用户）：

```bash
D:/code/miniconda3/envs/rec/python.exe scripts/compare_runs.py --set test_tab1 --labels is_click,long_view,is_like L1_shared_4t L1_mmoe_4t
```

### 1.3 评估与记录

- **评估协议**：沿用 PLAN §4。主要看以下指标：
  - click：tab1 按用户 GAUC、tab1 按请求 GAUC、random GAUC；
  - long_view：tab1、random；
  - like、follow：tab1。

  每个运行的 `metrics.json` 里，`summary` 一栏就是这几项。
- **记录**：学习线的运行名统一以 `L<天>_` 开头，结果记在本文件各实验表的"结果"列，不进 EXPERIMENT_LOG。
- **判断差异**：小于噪声地板的差异不算结论；要下结论就跑 3 个种子（`--seed 0/1/2`），或者做配对比较。

### 1.4 参考答案：旧运行里同等条件的数字

| 旧运行 | 条件 | click tab1 / random | lv tab1 / random |
| --- | --- | --- | --- |
| #5 / #6 LightGBM | F1，单任务 | 0.6523 / 0.6180 | 0.6758 / 0.6336 |
| #7 MLP | F1，单任务 click | 0.6545 / 0.6220 | — |
| #8 DeepFM | F1，单任务 click | 0.6529 / 0.6223 | — |
| #9 / #10 DCN-v2 | F1，单任务 | 0.6536 / 0.6252 | 0.6767 / 0.6461 |
| #24 DIN | F2：+ 最近 10 条序列 | 0.6614 / 0.6350 | 0.6845 / 0.6565 |
| #30 / #27 / #31 | F2 + shared / MMoE / PLE，四目标 | 0.6611 / 0.6622 / 0.6616 | 0.6832 / 0.6842 / 0.6845 |

注意：#27–#31 带序列，Day 1 的多目标实验不带序列，所以 Day 1 只和 Day 1 自己的 E1.1 比；Day 3 加上序列之后，才能和 #24–#31 对齐。

## 2. 三天的内容

### Day 1 · 多目标（排序 01–05）

**看课：**

- [排序01 多目标模型](https://www.bilibili.com/video/BV19t4y1p7UM)
- [排序02 MMoE](https://www.bilibili.com/video/BV14Y411M74v)
- [排序03 预估分数融合](https://www.bilibili.com/video/BV1YT411578u)
- [排序04 视频播放建模](https://www.bilibili.com/video/BV1394y1277M)
- [排序05 排序模型的特征](https://www.bilibili.com/video/BV1gN4y157TM)
- 可选：[排序06 粗排模型](https://www.bilibili.com/video/BV1Dd4y1m7KT)（三塔结构；本数据集做不了粗排实验，看懂即可）

**看完要能回答：**

1. 多目标模型的结构是什么？损失怎么合并？
2. 正负样本不平衡时为什么要对负样本降采样？降采样率为 α 时，预估值会偏高多少？校准公式 `p_true = α·p / ((1−p) + α·p)` 是怎么推出来的？
3. MMoE 里专家和门控各自做什么？什么叫极化？课里怎么解决？
4. 课里讲了哪几种融合公式（加权和、点击率乘加权和、连乘、按排名融合）？各自的取舍是什么？
5. 播放时长为什么不直接做回归？`y = t/(1+t)` 配合交叉熵，为什么 `exp(z)` 就是预估时长？完播率为什么要按视频长度调整？
6. 排序特征分哪几类？KuaiRand 的 F1 里 84 列各属于哪一类？可以对照 [input_overview](figures/input_overview.html)。

**课程内容在 KuaiRand 上怎么做：**

- 数据里有 `play_time_ms`、`duration_ms`、`is_comment`、`is_forward`，用 `data.log_columns(meta, [...])` 按 row_id 取出来。播放时长和完播率可以照着排序04 做。
- 训练集正样本率：click 0.381、long_view 0.265、like 0.0151、follow 0.0011。点击并不算不平衡，降采样的效果在 like / follow 上更明显。

| # | 实验 | 改动（相对上一行或指定对照） | 预期（跑之前写） | 结果 |
| --- | --- | --- | --- | --- |
| E1.1 | Shared-bottom 四目标（已写好） | 底座：`shared_bottom`，F1，无序列 | — | 见下方 |
| E1.1b | 同一模型，单任务 click 和单任务 like | `--tasks is_click`、`--tasks is_like` | | |
| E1.2 | 负样本降采样 + 校准 | 在 `fit` 里对 click（或 like）的负样本按 α=0.5 / 0.2 采样，评估前用校准公式还原；对比 GAUC 与 random 的 calib_ratio | | |
| E1.3 | MMoE（写 `mmoe.py`） | 4 个专家；分别用 `gate_dropout` 0 和 0.1；打印每个任务的平均门控权重 | | |
| E1.4 | 播放时长头（排序04） | 在 `TARGETS` 里加 `play_time`：`y = t/(1+t)`，t 以秒计；评估用每个用户内的 Spearman，或用它的分数去排 long_view | | |
| E1.5 | 分数融合（排序03） | 不训练：读 E1.3 的 `pred_test_tab1.parquet`，扫各融合公式的权重，画 click / lv / like 的 GAUC 取舍曲线 | | |

E1.1 的结果（seed 0，3 个 epoch）：见第 3 节。

### Day 2 · 特征交叉（特征交叉 01–04）

**看课：**

- [01 FM](https://www.bilibili.com/video/BV15V4y1x7Ht)
- [02 DCN](https://www.bilibili.com/video/BV1LP411L7Z2)
- [03 LHUC (PPNet)](https://www.bilibili.com/video/BV1jU4y1z7Tc)
- [04 SENet 和 Bilinear](https://www.bilibili.com/video/BV1SY4y1M7bD)

**看完要能回答：**

1. FM 的二阶项为什么能从 O(n²k) 降到 O(nk)？推一遍。
2. DCN 的交叉层 `x_{l+1} = x_0 ⊙ (W x_l + b) + x_l` 里，残差项有什么作用？L 层能表达几阶交叉？
3. LHUC 为什么用 `2·sigmoid`？门控的输入为什么只用用户特征？PPNet 又把它放在了哪里？
4. SENet 在这里给什么加权？Bilinear 的三种参数共享方式（全共享 / 按域 / 按域对）各有多少参数？

**实验**：底座是 Day 1 选出的多目标结构，只替换 bottom 部分。每个模型先单任务跑 click，和 #7–#9 对齐；再跑四目标。

| # | 实验 | 改动 | 预期 | 结果 |
| --- | --- | --- | --- | --- |
| E2.1 | FM / DeepFM（写 `fm.py`） | 先测 `fm_pairwise` 等于显式的双重循环 | | |
| E2.2 | DCN（写 `dcn.py`） | `n_cross` = 1 / 2 / 3 | | |
| E2.3 | LHUC（写 `lhuc.py`） | 用户域做门控输入；再加 `--ids` 把 user_id 也放进去 | | |
| E2.4 | SENet + Bilinear（写 `fibinet.py`） | 旧项目没做过。打印各域的平均 SENet 权重 | | |

### Day 3 · 行为序列（行为序列 01–03）

**看课：**

- [01 用户历史行为序列建模](https://www.bilibili.com/video/BV1GG4y1B7Yh)
- [02 DIN](https://www.bilibili.com/video/BV1bT411T7u4)
- [03 SIM](https://www.bilibili.com/video/BV1Ze4y1B7JL)

**看完要能回答：**

1. LastN 序列怎么变成一个向量？多种行为（点击、点赞、收藏）怎么处理？
2. DIN 的权重是怎么算的？为什么只适合短序列？
3. SIM 分哪两步？hard search 和 soft search 有什么区别？时间信息怎么加进去？

**上午的准备工作**：`learn/data.py` 还没有序列。要复用 kurec 已缓存的事件数组 `data/processed/tensors/F1/seq_events.npz` 和每个样本的指针 `<split>_seq.npy`（`kurec/seq.py`）：每个样本存 (lo, hi) 两个指针，在 batch 内现取最近 N 条。不要物化 (样本 × N) 的矩阵，见 CLAUDE.md 规则 4。

| # | 实验 | 改动 | 预期 | 结果 |
| --- | --- | --- | --- | --- |
| E3.1 | LastN 均值池化 | N = 10 / 50；item 用 video_id + author_id + tag | | |
| E3.2 | DIN（target attention） | 同 N，换成注意力加权 | | |
| E3.3 | SIM hard search | 从更长的历史里取同作者 / 同 tag 的最近 20 条，再做 attention | | |
| E3.4 | 按请求分组的 GAUC | 对 E3.1–E3.3 都报 `gauc_request`：序列的增益在请求内还在吗？ | | |

E3.4 是旧项目最重要的发现（[WRITEUP §4.1](WRITEUP.zh-CN.md)）：按用户算的 GAUC 会奖励"预测用户此刻是否活跃"。先别看旧结论，自己跑出来再对照。

## 3. 结果与笔记

### Day 1

E1.1 shared-bottom 四目标（`runs/20261026_155942_L1_shared_4t`，seed 0，3 个 epoch，训练 52 s，53 万参数）：

| click tab1 | click tab1 按请求 | click random | lv tab1 | lv random | like tab1 | follow tab1 | click random 校准比 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.6527 | 0.6254 | 0.6243 | 0.6755 | 0.6421 | 0.6578 | 0.6253 | 2.60 |

- 和 #7 MLP 单任务 click（0.6545 / 0.6220）在同一量级。random 配对差 +0.0024 [−0.0011, +0.0060]，不显著。tab1 低 0.002：四个任务共用一个 bottom，可能有点挤，这正是 E1.1b 要验证的。
- valid GAUC 在 epoch 2.5 见顶（0.7118）。
- random 上 follow 只有个位数正例，GAUC 0.22 没有意义，只看 tab1。

### Day 2

### Day 3
