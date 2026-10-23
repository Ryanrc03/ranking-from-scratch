# 交接 Prompt：把三个交互式教学页接入 RLearning

> 用法：把下面「——— Prompt 开始 ———」到「——— Prompt 结束 ———」之间的全部内容，粘贴给在 RLearning 仓库里工作的 Claude Code（或开发者）。三个源文件在 kuairank 仓库的 `docs/figures/`，接入时复制进 RLearning 仓库，不要跨仓库引用。

——— Prompt 开始 ———

你在 RLearning 的代码仓库里工作。RLearning 是一个 Next.js（App Router）构建、部署在 Vercel 的个人知识库站点，线上地址 https://rlearning-gamma.vercel.app/ 。任务：把三个已经做好的、自包含的交互式教学 HTML 页接进站点，成为 "ML & LLM" 分类下一个新主题 "Recommender Systems" 的三篇笔记，并保证它们在站内可读、可交互、与现有笔记并列出现在首页 "Recently added" 和侧栏 "MY LIBRARY" 里。

## 1. 先摸清站点现状（动手前必须做）

我只从线上页面观察到了下面这些，你要在仓库里核实并以仓库为准：

- 路由形如 `/notes/ml/reinforcement-learning/ucb/`（分类 / 主题 / slug，带尾斜杠），首页侧栏按 "CS Foundations / Systems / ML & LLM / AI Infrastructure" 分组，主题下列笔记并显示计数。
- 笔记页结构（CSS 类名）：`note-layout` > `note-main` > `article-header`（H1、`article-description`、`article-meta` 里有 `note-status status-growing` 徽章、日期 `2026.09.29`、阅读时长 `约 8 分钟`）、`note-toc`（"On this page"，`toc-link`）、`prose` 正文、`note-tags`（"FILED UNDER"）、`article-end`（"这篇笔记还会继续生长。" + "回到知识库"）。
- 这些字段很可能来自 Markdown/MDX 的 frontmatter（title、summary/description、status、date、tags、category）。找到现有两篇笔记的源文件（UCB、Virtual Memory），照它们的格式新增。
- 样式：全局 CSS 变量 `--paper #fff`、`--cream #faf8ef`、`--ink #30332c`、`--muted #76796f`、`--line #eeede6`、`--amber #927014`、`--yellow #faefbe`，`color-scheme: light`，目前是浅色单主题，没有 `data-theme` 切换。字体是系统字体栈（`--font-sans` / `--font-mono`）。
- 正文里的公式和代码目前是纯 `<pre>`，没有 KaTeX / Mermaid，也没有 iframe 或任何交互组件。这三页会是站点第一批交互内容。

## 2. 要接入的三个文件

源文件（从 kuairank 仓库复制进来，UTF-8 编码）：

| 文件 | 大小 | 内容 | 在线参考渲染 |
| --- | --- | --- | --- |
| `docs/figures/input_overview.html` | 30 KB | 《一条曝光的 84 维输入》：KuaiRand-1K 数据从 CSV 到 84 维特征矩阵的数据流图；一条真实样本的 84 个格子（悬停看含义，可按组筛选）；"严格早于时间戳"的滚动统计时间窗图 | https://claude.ai/artifact/XNqgMKfMMY1iaybKwnjdTh |
| `docs/figures/lightgbm_explained.html` | 60 KB | 《梯度提升树如何给曝光打分》：论文风格，9 节 6 图。总览、目标函数与梯度、一轮迭代、直方图与 leaf-wise、真实模型第一棵树、同一条样本的 407 步预测轨迹与特征贡献（两张可悬停图表）、六条样本手算例子 | https://claude.ai/artifact/WvdWiCAwJSbRf9132B7TFh |
| `docs/figures/boosting_lab.html` | 52 KB | 《提升树训练实验台》：可操作。16 个点的一维玩具数据，逐轮长树；看残差、LogLoss 曲线、树形图森林、被选中样本的分数累加；GBDT / XGBoost / LightGBM 三种实现的差别做成开关（叶子值一阶或二阶、切分候选精确或直方图、按层或按叶子生长）；可固定曲线对比 | https://claude.ai/artifact/3dHv5BvzDjHq1YUzisckCd |

三个文件的共同技术特征：

- 完整独立的 HTML（有 doctype / head / body），**没有任何构建依赖和外部 JS 库**；唯一的外链是 Google Fonts 的 stylesheet（Noto Sans SC、Noto Serif SC、JetBrains Mono），都声明了系统字体回退，断网也能正常显示。
- CSS / JS / SVG 全部内联。JS 都包在 IIFE 里，不写全局变量，不用 localStorage，不发任何请求。`boosting_lab.html` 用了 `setInterval`（播放）和事件监听。
- 每页自带 CSS 变量主题：`:root` 浅色值，`@media (prefers-color-scheme: dark) :root:not([data-theme="light"])` 和 `:root[data-theme="dark"]` 深色值。站点是浅色单主题，页面会按浅色渲染；若站点将来加 `data-theme`，页面自动跟随。
- `body` 自带 `padding-block: 36px 72px` 和 16px 侧边距，`main` 最大宽 1100px，正文字号 15.5px。头部有一个 `<meta name="claude:viewport-fit-sides" content="cover">`，是原发布平台的约定，可以删，无害。
- 用了 `color-mix()`、`<details>`、`text-wrap: balance`，现代浏览器都支持。
- **页面里的所有数字都来自真实模型运行（KuaiRand-1K 上训练的 LightGBM click 模型）和确定性计算，不要改任何数值。** 文字可以按站点语气微调。

## 3. 接入方式：推荐 A（静态文件 + iframe 组件）

A. 把三个文件放到 `public/labs/recsys/` 下，改名为 `kuairand-input.html`、`lightgbm-explained.html`、`boosting-lab.html`，站点以 `/labs/recsys/<name>.html` 直接提供。然后写一个可复用的 React 组件（例如 `components/LabFrame.tsx`）：

```tsx
// 用法：<LabFrame src="/labs/recsys/boosting-lab.html" title="提升树训练实验台" />
// 要求：width 100%；loading="lazy"；title 属性用于无障碍；高度自适应内容。
```

高度自适应的做法：在三个 HTML 的 `</body>` 前各加一小段脚本，在 `load` 和 `resize` 时 `parent.postMessage({ type: "lab-height", height: document.documentElement.scrollHeight }, "*")`；`LabFrame` 监听 `message`，校验 `event.source === iframe.contentWindow`，再设置 iframe 高度。这样页面在站内不出现双重滚动。`boosting_lab.html` 的高度会随"森林"面板增长而变化，所以除了 load/resize，还要在页面内用 `ResizeObserver` 监听 `document.body` 变化后再发一次消息。

同时在页面 CSS 里把 `body` 的 `padding-block` 改小（例如 `12px 24px`），因为 iframe 外面已经有笔记页的边距。

B（不推荐现在做）：把文字抽成 MDX 正文、SVG 抽成组件、`boosting_lab` 的 JS 重写成 React 组件。工作量大，收益是站内搜索和 TOC 能索引正文。可以作为后续迭代；先用 A 上线。

## 4. 三篇笔记的内容与 frontmatter

在 "ML & LLM" 下新建主题 "Recommender Systems"（中文显示可用"推荐系统"，照现有主题的命名方式），三篇笔记按下面顺序。frontmatter 字段名以仓库现有笔记为准，下面只给内容：

1. slug `kuairand-input`，路径 `/notes/ml/recsys/kuairand-input/`
   - title：一条曝光的 84 维输入
   - summary：KuaiRand-1K 的曝光日志怎样变成排序模型的输入：数据流、一条真实样本的 84 个特征、只看过去的时间窗统计。
   - status：Growing；date：2026-10-14；tags：recommender systems, feature engineering, KuaiRand, LightGBM
   - 正文：两三段引言（KuaiRand-1K 是快手公开的曝光级日志，含随机曝光子集；这篇是排序模型输入的可视化），然后 `<LabFrame src="/labs/recsys/kuairand-input.html" …/>`，结尾放"相关笔记"链接到另外两篇。
2. slug `lightgbm-explained`，路径 `/notes/ml/recsys/lightgbm-explained/`
   - title：梯度提升树如何给曝光打分
   - summary：以真实训练的 LightGBM click 模型为例：目标函数与梯度、一轮迭代、直方图与 leaf-wise、第一棵树的结构、一条样本的 407 步轨迹与特征贡献。
   - status：Growing；date：2026-10-14；tags：gradient boosting, LightGBM, CTR, interpretability
3. slug `boosting-lab`，路径 `/notes/ml/recsys/boosting-lab/`
   - title：提升树训练实验台
   - summary：16 个点、一个特征，按一轮长一棵树：看残差被压小、LogLoss 下降、森林长出、分数累加；GBDT / XGBoost / LightGBM 的差别做成开关。
   - status：Growing；date：2026-10-14；tags：gradient boosting, XGBoost, LightGBM, interactive

每篇正文末尾统一加一句来源说明：模型与数据来自个人项目 kuairank（KuaiRand-1K 上的排序实验），页面内数字为真实运行结果。

## 5. 可选的样式对齐（只改变量，不动内容）

如果想让三页和站点更像一家：在每个 HTML 的 `:root` 里把 `--bg` 改为 `#faf8ef`（站点 `--cream`）、`--fg` 改为 `#30332c`、`--muted` 改为 `#76796f`、`--line` 改为 `#eeede6`、`--panel` 改为 `#fff`，强调色 `--accent` 可改为 `#927014`（站点 `--amber`）；`--font-body` 可改为站点的 `--font-sans` 栏并去掉 Google Fonts 外链。**不要改** `--s1`…`--s4`、`--pos`、`--neg`、`--g-*` 这些图表颜色，它们承担数据含义且经过色盲安全校验。

## 6. 验收清单

- 三篇笔记出现在首页 "Recently added"，侧栏 "ML & LLM" 计数变为 4，"Recommender Systems" 主题下列出三篇。
- 每篇笔记页里的 iframe 宽度 100%，没有横向滚动，没有双重竖向滚动；窄到 400px 宽时仍可用。
- `boosting-lab`：点"走一轮"森林里长出一棵树，点"播放"自动走到 30 轮并自动停止，点击样本点后路径高亮切换，"固定当前曲线做对比"能叠加最多 3 条曲线。
- `lightgbm-explained`：第 7 节两张图可悬停出提示，"数据表"折叠可展开。
- `kuairand-input`：84 个格子悬停显示含义，按组筛选按钮工作。
- 断开 Google Fonts（或离线）时页面以系统字体正常显示。
- 浏览器控制台没有错误；`npm run build` 通过；Vercel 预览部署正常。
- 不修改页面内的任何数字。

## 7. 交付

- 新增/修改的文件清单，三篇笔记的线上 URL。
- `LabFrame` 组件的用法说明（两行即可），方便以后接入更多实验页。
- 如果仓库的 frontmatter 字段或路由规则与第 1 节的观察不一致，按仓库实际为准，并在交付说明里写明差异。

——— Prompt 结束 ———
