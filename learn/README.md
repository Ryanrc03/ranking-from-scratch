# learn/ · 学习线

跟着王树森《推荐系统公开课》手写排序模型：多目标 → 特征交叉 → 行为序列，3 天。
跑代码、存结果、写 report 都在这个文件夹里。数据切分、特征和指标复用上一级的 `kurec/`。

| 路径 | 内容 |
| --- | --- |
| [PLAN.md](PLAN.md) | 3 天的计划：看哪几节课、要回答的问题、每个实验改什么、旧运行的参考数字 |
| `day1_multitask/` · `day2_feature_cross/` · `day3_sequence/` | 每天一个文件夹：`NOTES.md` 学习文档（课程要点 + 在 KuaiRand 上怎么做），`REPORT.md` 实验记录（预期 / 结果 / 结论），当天的分析脚本也放这里。[day1](day1_multitask/) · [day2](day2_feature_cross/) · [day3](day3_sequence/) |
| `models/` | 每个模型一个文件。`shared_bottom.py` 是写好的样例，其余标了 TODO 由你来写，写好后在 `models/__init__.py` 里注册 |
| `models/common.py` | 公共积木：`Inputs`（embedding）、`mlp`、`Towers`（每个任务一个塔） |
| `data.py` | 读 kurec 缓存的 F1 张量；额外的目标（如播放时长）注册在 `TARGETS` 里 |
| `train.py` | 训练循环、评估（test tab1 + random）、存档 |
| `plots.py` | 画图：每个运行的训练曲线和校准图，多个运行的曲线对比 |
| `run.py` / `compare.py` / `report.py` | 命令行：跑一次 / 两个运行的配对比较 / 把几个运行汇总成表和图，放进当天文件夹 |
| `variants.py` | 多种子：每个变体的"均值 ± 种子标准差"，以及对基线变体的配对差（区间里含种子噪声）。变体 = 名为 `<名字>` 和 `<名字>_s<k>` 的运行 |
| `tests/` | 单测：`pytest learn/tests` |
| `runs/` | 每次运行一个目录（不进 git），内容见下表 |

每个运行目录 `runs/<时间>_<名字>/` 里有：

| 文件 | 内容 | 用来回答 |
| --- | --- | --- |
| `config.json` · `log.txt` | 配置、训练日志 | 这次跑的是什么 |
| `curve.csv` · `curves.png` | 每 1/4 epoch 一个点：每个任务的 train loss、valid LogLoss、valid GAUC | 收敛了吗？过拟合了吗？哪个任务先见顶？多任务里谁的 loss 在主导？ |
| `metrics.json` | test tab1 / random 上每个标签的 GAUC、按请求 GAUC、LogLoss、校准比、ECE；`summary` 是常看的几项 | 结果总表 |
| `calibration.csv` · `calibration.png` | 每个任务的可靠性曲线（20 个等样本数分箱：预测均值 vs 真实率） | 预估值偏高还是偏低？偏在高分段还是低分段？ |
| `per_user_auc.parquet` | 每个 (集合, 任务, 用户) 一个 AUC，带样本数和正例数 | 改动对哪些用户有效？两个运行可以按用户配对来看 |
| `pred_test_tab1.parquet` · `pred_random.parquet` | 每行的预测 | 配对比较、分数融合（E1.5）、任何事后分析 |
| `diagnostics.json` | 模型自己定义 `diagnose()` 时才有：如 MMoE 的门控权重、SENet 的域权重 | 模型内部在做什么 |
| `model.pt` | 最好的权重 | 重新预测 |

写 report 时，把要用的运行汇总进当天文件夹的 `figures/`（这个目录会进 git）：

```bash
D:/code/miniconda3/envs/rec/python.exe -m learn.report --out learn/day1_multitask/figures/e11b L1_shared_4t L1_single_click L1_single_like
```

它会生成：

- `e11b_table.md`：指标表，可以直接贴进 REPORT；
- `e11b_valid.png`：几个运行的 valid 曲线对比；
- 每个运行自己的 `curves.png` 和 `calibration.png` 的拷贝。

挑 checkpoint 的规则：默认按全部 tab 上第一个任务的 valid GAUC 挑。可以改成：

- `--select mean`：按各任务 valid GAUC 的平均挑；
- `--select-tab 1`：只在 tab1 上算 valid GAUC，和 test 一致。

`curve.csv` 里两种 valid GAUC 都有：`valid_gauc/` 是全部 tab，`valid_gauc_tab1/` 是只看 tab1。

命令都在项目根目录 `D:\sideProjects\kuairank` 下执行：

```bash
D:/code/miniconda3/envs/rec/python.exe -m learn.run --name L1_shared_4t --model shared_bottom --tasks is_click,long_view,is_like,is_follow
```

```bash
D:/code/miniconda3/envs/rec/python.exe -m learn.compare --set test_tab1 L1_shared_4t d2_mlp_f1_is_click
```

```bash
D:/code/miniconda3/envs/rec/python.exe -m pytest learn/tests -q
```
