# Multi-task ranking beyond Shared-Bottom/MMoE/PLE/ESMM: structures, loss balancing, and the seesaw on sparse tasks

Context for the reader: the project saw a seesaw. PLE kept click and long_view flat against single-task models but lost about 0.010 GAUC on like. In KuaiRand-1K, like has a 1.5% positive rate and a 0.08 correlation with click, and 31% of likes happen without a click. Follow has a 0.1% positive rate. These notes cover what came after PLE and what evidence exists for each method, especially in recommendation and on public short-video data. An earlier survey covered which KuaiRand papers use MMoE/PLE, so this file does not repeat that.

Source-quality legend: **[offline-industrial]** = offline numbers on a proprietary dataset; **[offline-public]** = numbers on a public dataset; **[online]** = online A/B claimed by the authors. "(not re-fetched)" = cited from background knowledge with a canonical arXiv link but not re-read in this session. Treat those as pointers, not verified numbers.

---

## Q1. Structures after PLE: what each one fixes and the reported gains

### Takeaway
The post-PLE structures that most directly target "a sparse task underfits or gets dragged by dense tasks" are HoME (Kuaishou 2024: expert normalization, a task-group hierarchy mask, and feature/self-gates that stop sparse tasks from free-riding on shared experts), STEM (Tencent: separate embedding tables per task), and sparse-MoE variants (SMES, Kuaishou 2026). Their reported gains are small: about +0.1–0.7 GAUC points offline on Kuaishou data, about +0.1–0.3% watch time online, and a few thousandths of AUC on KuaiRand-1K. Several papers say the biggest gains are on the sparse interaction tasks.

### Cited Findings
**HoME: Hierarchy of Multi-Gate Experts (Kuaishou, arXiv 2408.05430, Aug 2024, "work in progress", Wang, Cao, Fu, Gai, Zhou)**
- It names three problems in Kuaishou's production MMoE. (1) **Expert collapse**: expert output scales differ widely, and some experts have more than 90% zero activations under ReLU. (2) **Expert degradation**: "shared" experts end up serving only one task. (3) **Expert underfitting**: data-sparse tasks ignore their specific experts and put large gate weight on shared experts, which get more gradient from the dense tasks. — [HoME abstract](https://arxiv.org/abs/2408.05430)
- Fixes, one per problem. For collapse: expert normalization (BatchNorm) plus Swish instead of ReLU. For degradation: a hierarchy mask, where a meta layer groups tasks into "interaction" and "watch-time" categories and keeps global-shared and in-category-shared experts. For underfitting: a feature-gate (LoRA-style per-expert input weighting) and a self-gate (residual links between layers). — [HoME full text](https://arxiv.org/html/2408.05430)
- Offline GAUC (%) [offline-industrial, Kuaishou, more than 50B logs/day, 20+ tasks]. MMoE: eff-view 71.90, long-view 77.04, click 69.38, like 84.85, comment 78.55, collect 80.12, forward 76.75, follow 84.30. PLE* (with HoME's expert design): 72.14 / 77.24 / 69.92 / 85.15 / 78.82 / 80.57 / 77.22 / 84.80. HoME: 72.34 / 77.42 / 69.98 / 85.23 / 79.03 / 80.77 / 77.42 / 84.87. Gains over MMoE are +0.38 to +0.67 GAUC points per task. AdaTT* and CGC* were also beaten. — [HoME](https://arxiv.org/html/2408.05430)
- Ablation. Removing the hierarchy mask (after fg and sg were already removed) gives the largest drop: like 85.14 → 84.98, follow 84.75 → 84.52. The mask adds almost no parameters. The first-layer feature-gate gives more consistent gains than the second-layer one. Going from 1 to 4 experts adds only +0.07 AUC on eff-view while parameters rise from 204M to 321M. — [HoME](https://arxiv.org/html/2408.05430)
- Online [online]: play-time +0.636% (Kuaishou single page), +0.735% (Lite), +0.945% (double page). Avg play-time +0.17% to +0.47%. The paper says interaction gains are "largest for sparse tasks". Dense and sparse tasks can differ about 100x in density (click vs collect). — [HoME](https://arxiv.org/html/2408.05430)

**STEM / STEM-Net: shared and task-specific embeddings (Tencent; arXiv 2308.13537 v2, Jan 2024; code github.com/LiangcaiSu/STEM)**
- Each task, plus a shared group, gets its own embedding table and experts. The tower gate sees all experts on the forward pass, but a stop-gradient blocks other tasks' experts on the backward pass ("All Forward, Task-specific Backward", AFTB). — [STEM html](https://arxiv.org/html/2308.13537v2)
- Gains are concentrated on the sparse "Like" task [offline-public]. TikTok: Like AUC 0.9095 vs single-task 0.9058, MMoE 0.9018, PLE 0.9016. Note that MMoE and PLE are *below* single-task on Like, which is a seesaw like the project's. QK-Video: Like 0.9426 vs single 0.9400, PLE 0.9399. Dense tasks are almost unchanged (Finish 0.7513 vs 0.7505; Click 0.9237 vs 0.9234). — [STEM html](https://arxiv.org/html/2308.13537v2)
- Venue: a search-engine summary calls it AAAI. The arXiv page lists no venue, so treat the venue as unverified. — [search summary of STEM](https://liner.com/review/stem-unleashing-power-embeddings-for-multitask-recommendation); [arXiv abs](https://arxiv.org/abs/2308.13537)

**AITM: Adaptive Information Transfer Multi-task (Meituan, KDD 2021, arXiv 2105.08489)**
- It models a *sequential* chain of conversion steps (impression → click → … → activation in Meituan banner ads). An attention-based transfer module learns what and how much information to pass from step t−1 to step t, and a calibrator enforces the ordering of the step probabilities. It is deployed in Meituan app banners. — [AITM arXiv](https://arxiv.org/pdf/2105.08489)
- Third-party view: AITM works well on the downstream task, but "its transfer is unidirectional and requires manual setup". — [arXiv 2504.09812](https://arxiv.org/pdf/2504.09812)
- In STEM's re-implementation, AITM gives no gain on TikTok (avg 0.8266 vs single 0.8281) or QK-Video (0.9318 vs 0.9317). ESMM is worse than single-task on both. — [STEM html](https://arxiv.org/html/2308.13537v2)

**AdaTT: Adaptive Task-to-Task Fusion Network (Meta, KDD 2023, arXiv 2304.04959)**
- It uses multi-level task-specific and optional shared fusion units, each combining a residual mechanism with a gate for task-to-task fusion. The authors report it beats baselines on a public benchmark and an industrial dataset. — [AdaTT arXiv](https://arxiv.org/pdf/2304.04959); [Meta AI page](https://ai.meta.com/research/publications/adatt-adaptive-task-to-task-fusion-network-for-multitask-learning-in-recommendations/)
- In HoME's Kuaishou comparison, AdaTT* is roughly equal to PLE* (like 85.12 vs 85.15) and below HoME. — [HoME](https://arxiv.org/html/2408.05430)

**SMES: sparse-MoE multi-task (Kuaishou, arXiv 2602.09386, Feb 2026)**
- It splits expert activation into a task-shared subset chosen jointly across tasks and task-adaptive private experts, and adds a global multi-gate load-balancing regularizer. Online [online]: +0.29% GAUC and +0.31% watch time in a deployment serving more than 400M DAU. — [SMES abs](https://arxiv.org/abs/2602.09386)
- It reports results on **KuaiRand-1K** [offline-public]; see Q6 for the numbers. MoME and RankMixer appear in it as baselines. — [SMES html](https://arxiv.org/html/2602.09386v1)

**MerRec third-party benchmark (Mercari dataset)**
- AITM, PLE, OMoE and STEM "generally performed better". ME-MMoE and ME-PLE were omitted because "important implementation details were not publicly available". — [MerRec arXiv 2402.14230](https://arxiv.org/pdf/2402.14230)

### Inferences
- The project's like profile (1.5% positive, corr 0.08 with click) matches the cases where HoME and STEM report their largest gains: sparse interaction tasks that are weakly tied to the dense task. HoME's diagnosis of expert underfitting (the sparse task relies on shared experts trained mainly by dense tasks) is a plausible mechanism for the like −0.010 under PLE. It can be checked cheaply by logging PLE gate weights for the like tower (shared vs like-specific experts) and the zero-activation rate per expert.
- The cheapest HoME pieces to try are BatchNorm+Swish experts and a hierarchy mask that puts {click, long_view} in a "watch" group and {like, follow, comment} in an "interaction" group with their own in-group shared experts. Feature-gates matter less in the ablation.
- AITM/ESMM-style ordered transfer does not fit like here. 31% of likes occur without a click, so like is not a downstream conversion of click. The chain assumption would be violated.

### Gaps
- MoME: it appears only as a baseline in SMES, and I did not find its primary paper or what it fixes. Treat it as unverified.
- DTRN (Deep Task-specific Bottom Representation Network; I believe Kuaishou, CIKM 2023, arXiv 2308.05996) was not fetched. Its claims are unverified here.
- Cross-Stitch (Misra et al., CVPR 2016, [arXiv 1604.03539](https://arxiv.org/abs/1604.03539), not re-fetched) is a learned linear mixing of per-task feature maps. I found no recent recommendation numbers for it.
- I found no public per-task positive rates in HoME, so its "sparse" and the project's "1.5% / 0.1%" cannot be matched directly.
- I did not retrieve multi-task production write-ups from Alibaba or Meituan beyond AITM. Tencent's is covered in Q3.

---

## Q2. Loss balancing and gradient-level optimisation: what has recommendation-specific evidence?

### Takeaway
In recommendation-specific benchmarks, classic loss and gradient balancers (uncertainty weighting, MGDA, PCGrad, CAGrad, Nash-MTL, IMTL) mostly give gains of ±0.001 AUC on MMoE/PLE and often *hurt*. MGDA is consistently negative. The methods with recommendation-specific positive evidence are **magnitude-balancing methods built for recommendation**: MetaBalance (target-vs-auxiliary gradient magnitudes), GradCraft (Kuaishou: magnitude plus global de-confliction, +0.5% watch time online), PUB (Huawei: balances Adam parameter updates), and MultiBalance (Meta: balances gradients on the shared representation, so it is cheap at serving scale).

### Cited Findings
- **MetaBalance** (WWW 2022, Meta; arXiv 2203.06801; code facebookresearch/MetaBalance). Auxiliary tasks can dominate the shared network and hurt the target task. It rescales each auxiliary gradient on the shared parameters, per iteration and per network part, toward the target-task gradient magnitude, with a tunable degree of closeness. The authors report +8.34% NDCG@10 over the strongest baseline on two datasets. — [MetaBalance abs](https://arxiv.org/abs/2203.06801)
- **GradCraft** (KDD 2024, USTC + Kuaishou, arXiv 2407.19682). Step 1 scales each task gradient toward the maximum gradient norm (τ). Step 2 projects gradients so that each has non-negative similarity with *all* conflicting gradients at once, solved in closed form. — [GradCraft html](https://arxiv.org/html/2407.19682v2)
  - With a PLE backbone [offline-public WeChat / offline-industrial Kuaishou], average GAUC relative improvement over single-task: EW +0.41% / +3.25%, uncertainty (UC) +0.79% / +3.45%, DWA +0.56% / +3.60%, **MGDA −0.81% / +0.46%**, PCGrad +0.89% / +3.24%, CAGrad +0.65% / +3.35%, GradCraft +1.06% / +3.79%. Average AUC gaps between methods are about 0.001–0.005. — [GradCraft](https://arxiv.org/html/2407.19682v2)
  - Online [online, Kuaishou, 1 week, more than 15M users]: watch time +0.505%, effective views +0.950%, shares +1.746%. — [GradCraft](https://arxiv.org/html/2407.19682v2)
- **PUB: Parameter Update Balancing** (Huawei, arXiv 2410.05806 v2, Feb 2025) [offline-public AliExpress US/ES/FR/NL, CTR+CTCVR, 5 seeds]. US average AUC: single 0.7848, MMoE 0.7905, MMoE+MGDA 0.7882, MMoE+PCGrad 0.7888, MMoE+CAGrad 0.7899, MMoE+Uncertainty 0.7860, MMoE+Nash-MTL 0.7905, MMoE+PUB 0.7929, PLE+PUB 0.7933. The authors say "only 2 of 80 baseline results beat the backbones". Their argument is that loss- and gradient-level balancing do not guarantee balanced *updates* under Adam. Cost: 651 s/epoch vs 558 s for the base model. Online [online, Huawei AppGallery, 50% traffic, 1 week]: eCPM +4.06% average. — [PUB html](https://arxiv.org/html/2410.05806)
- **MultiBalance** (Meta, arXiv 2411.11871, Nov 2024). It balances per-task gradients with respect to the *shared feature representation* rather than all shared parameters. Reported: +0.738% normalized entropy at near-neutral QPS. Methods that use gradients on shared parameters reportedly lost 70–80% QPS. — [MultiBalance abs](https://arxiv.org/abs/2411.11871v1)
- General (non-recommendation) evidence: a comparison of eight weighting strategies found differences "often small". GradNorm's authors report that uncertainty weighting lets the weights drift without constraint. — [A Closer Look at Loss Weighting in MTL (OpenReview)](https://openreview.net/pdf?id=OdnNBNIdFul)
- Canonical originals (not re-fetched): uncertainty weighting, Kendall et al. CVPR 2018 [arXiv 1705.07115](https://arxiv.org/abs/1705.07115); GradNorm, ICML 2018 [arXiv 1711.02257](https://arxiv.org/abs/1711.02257); DWA, MTAN CVPR 2019 [arXiv 1803.10704](https://arxiv.org/abs/1803.10704); MGDA-UB, NeurIPS 2018 [arXiv 1810.04650](https://arxiv.org/abs/1810.04650); PCGrad, NeurIPS 2020 [arXiv 2001.06782](https://arxiv.org/abs/2001.06782). Two sceptical NeurIPS 2022 papers argue that tuned equal-weight scalarization matches most of these: Xin et al., "Do Current Multi-Task Optimization Methods in Deep Learning Even Help?" [arXiv 2209.11379](https://arxiv.org/abs/2209.11379), and Kurin et al., "In Defense of the Unitary Scalarization" [arXiv 2201.04122](https://arxiv.org/abs/2201.04122).

### Inferences
- In the project's setup, the target is "don't lose like" and click/long_view are dense, so like gets small gradients. That makes it MetaBalance's problem turned around. Two cheap tries follow. (a) Treat like as the protected task and clip or normalize the click/long_view gradients on the shared layers toward like's gradient norm, as in MetaBalance or GradCraft step 1. (b) Fix the per-task loss weights by grid search, the baseline that Xin et al. and Kurin et al. say is hard to beat.
- MGDA is negative in both recommendation benchmarks found here, so it is low priority. Uncertainty weighting is mixed: slightly negative on AliExpress, slightly positive on WeChat/Kuaishou.
- Expect gains of about 0.001–0.005 AUC from these methods. On KuaiRand-1K's small test set, that may be within seed noise. Run 3+ seeds before claiming anything.

### Gaps
- I found **no recommendation paper that evaluates loss scaling by inverse positive rate (or pos_weight per task) against the methods above**. That idea has no direct evidence here and should be tested empirically.
- GradNorm and DWA appear in GradCraft's tables (DWA) or are only discussed (GradNorm). I found no recommendation benchmark that includes GradNorm, MetaBalance, and PCGrad together.
- I found no result on KuaiRand for any loss-balancing method.

---

## Q3. Embedding-level conflict: do shared embeddings cause the seesaw, and what fixes it?

### Takeaway
The most direct evidence comes from Tencent, in STEM and the "Collapsed and Entangled World" ads paper. A single shared embedding entangles contradictory per-task preferences. MMoE/PLE fall *below* single-task on samples where two tasks have comparable feedback, and PLE's shared embedding geometry matches the dense task (Finish) rather than the sparse one (Like). Task-specific or asymmetric embedding tables fix this mostly for small tasks, both offline and online. Simply making the shared embedding wider does not help.

### Cited Findings
- STEM splits TikTok test samples by the gap between expected Finish and Like feedback. MMoE and PLE beat the single-task Like model on the "Finish-overwhelming" and "Like-overwhelming" buckets but fall *below* it on the "comparable" bucket. Among about 9.63% contradictory pairs, PLE's shared-embedding distances follow the Finish task, not Like. STEM's task-specific embeddings match their single-task counterparts. — [STEM html](https://arxiv.org/html/2308.13537v2)
- Tencent ads (Pan et al., "Ads Recommendation in a Collapsed and Entangled World", arXiv 2403.00793) calls this **interest entanglement**. Their **AME (Asymmetric Multi-Embedding)** groups more than 100 conversion types into about 30 towers and uses three embedding tables of sizes 16, 32 and 64. Against single-embedding PLE (K=64): AUC +0.32% / +0.24% / +0.48% (Moments / Official Accounts / News) [offline-industrial] and GMV +4.2% / +3.9% / +7.1% [online]. **Small tasks gained most**: Pay AUC +0.35% / +0.27% / +0.78%. — [Tencent ads html](https://arxiv.org/html/2403.00793v2)
- Same paper: **PLE with K=128 was worse than K=64**, so capacity alone is not the fix. ME-MMoE was "less effective than STEM and AME" online (no figures). STEM used for *auxiliary learning* (STEM-AL, Moments pCTR as auxiliary to Applet pCTR) gave CTR +1.16%, and +2.93% with two auxiliary tasks. — [Tencent ads html](https://arxiv.org/html/2403.00793v2)
- **Embedding collapse** (Guo, Pan, Wang, Chen, Jiang, Long, ICML 2024, arXiv 2310.04400; code thuml/Multi-Embedding). Embedding matrices collapse into a low-dimensional subspace, and feature interaction with collapsed embeddings makes it worse. The fix is **multi-embedding**: several embedding sets, each with its own interaction module. — [Embedding collapse paper](https://arxiv.org/html/2310.04400v2); [ICML PDF](https://ise.thss.tsinghua.edu.cn/~mlong/doc/Embedding-Collapse-icml24.pdf)
- In Tencent's online system, scaling a single embedding from K=64 to K=192 gave no significant lift. Moving Moments pCTR to multi-embedding gave +3.9% GMV [online]. — [Tencent ads html](https://arxiv.org/html/2403.00793v2)
- On KuaiRand-1K [offline-public, 8 tasks], ME-MMoE (0.8410 avg AUC) is *below* single-task (0.8433), ME-PLE is +0.0012, and STEM-Net is +0.0047. — [STEM html](https://arxiv.org/html/2308.13537v2)

### Inferences
- The project's like profile (weak correlation with click, likes without clicks) is exactly the "contradictory preference" regime where STEM finds shared embeddings fail. The most targeted next experiment is **a like-specific embedding table (STEM-style, or simply duplicated user/item/author id embeddings for the like tower) with a stop-gradient from like into the shared embeddings, or the reverse**. This tests the embedding-conflict hypothesis directly, separately from the expert/gate structure.
- A cheap diagnostic in the style of STEM's Fig. 1: bucket test samples by (predicted p_click − predicted p_like) quantiles and check whether PLE's like-GAUC deficit against the single-task model concentrates in the "comparable" buckets.
- Memory: KuaiRand-1K has only 1K users. Item and author tables dominate size, so duplicating tables for one or two sparse tasks is affordable within the project's ≤10 GB budget.

### Gaps
- None of the embedding-conflict studies used KuaiRand's random-exposure subset, so it is unknown whether the gains survive debiased evaluation.
- STEM's KuaiRand-1K task names are anonymised (A–H), so its per-task like/follow gains cannot be mapped to the project's labels with certainty. The positive rates (1.54%, 0.10%, …) suggest B ≈ like and C or F ≈ follow, but this is my inference.

---

## Q4. Multi-task plus personalization: PEPNet / PPNet (citation only)

### Takeaway
PEPNet (Kuaishou, KDD 2023) adds personalized priors (user, item and author ids) into each task tower via PPNet gated scaling and into the embedding via EPNet. It is the Kuaishou-standard way to make multi-task towers per-user and is complementary to expert-level fixes. Gating details are covered by another researcher.

### Cited Findings
- PEPNet: "Parameter and Embedding Personalized Network for Infusing with Personalized Prior Information", Chang et al., Kuaishou, KDD 2023, [arXiv 2302.01115](https://arxiv.org/abs/2302.01115) (not re-fetched; numbers deliberately left to the gating researcher).
- In SMES's KuaiRand-1K and Kuaishou industrial tables, the baselines are MMoE / PLE / HoME / MoME / RankMixer. PEPNet is not compared there. — [SMES html](https://arxiv.org/html/2602.09386v1)

### Inferences
- With 1K users, user-id-driven PPNet gates in KuaiRand-1K are effectively per-user parameters for every one of 1,000 users. That is a real overfitting risk on the like/follow towers. Prefer gating on item/author or context features, or regularize strongly.

### Gaps
- Not researched further, by design.

---

## Q5. Score fusion after the multi-task heads (brief)

### Takeaway
Kuaishou's production baseline is a hand-tuned **multiplicative fusion formula** (score = Π f(θ_i, p_i)). Kuaishou and Tencent report moving to learned or RL-tuned fusion with gains of about +0.5–2.3% watch time. For an offline project, fusion only matters if it reports a combined ranking metric. Per-task GAUC is unaffected.

### Cited Findings
- **EMER** (Kuaishou, arXiv 2508.05093 v2, Sep 2025). The baseline "Fusion Formula" is score = f(θ1, pvtr) × f(θ2, pctr) × ⋯, with θ hand-tuned from online performance. The paper criticises it for limited personalization and non-linear modelling. EMER is a request-level Transformer ranker trained on pairwise "relative satisfaction" labels, with self-evolving per-objective loss weights and an IPUT (interaction probability per unit watch time) signal. Offline GAUC vs FF: pvtr 0.596 → 0.727, pltr 0.556 → 0.706. Online [online]: watch time +1.54% / +2.28%, app stay time +1.39% / +1.20%, LT7 +0.196% / +0.133%, like +0.435% / −0.270%. — [EMER html](https://arxiv.org/html/2508.05093v2)
- **UnifiedRL / RL-MTF** (Tencent News short-video, arXiv 2404.17589). An RL algorithm tunes the fusion weights. Reported [online]: +4.64% user valid consumption, +1.74% user duration. — [UnifiedRL PDF](https://arxiv.org/pdf/2404.17589)
- **SaFRO** (Kuaishou short-video *search*, arXiv 2603.19585, 2026). It uses a satisfaction-aware reward model with "Dual-Relative Policy Optimization" and a task-relation-aware fusion module. BatchRL-MTF serves as a baseline (avg NDCG 0.6930). — [SaFRO](https://arxiv.org/abs/2603.19585)

### Inferences
- EMER's IPUT is worth noting for the project: dividing p_like by predicted watch time removes the confounding where long videos collect more interactions. It is a cheap feature or diagnostic for the like/long_view relationship.
- For a resume project, a small grid-searched multiplicative fusion (p_click^a · p_longview^b · p_like^c) evaluated on log_random is a reasonable, honest stand-in for production fusion. RL fusion needs online feedback and does not apply here.

### Gaps
- I could not confirm "UNEX-RL" (a Kuaishou RL-fusion paper name) in search. It may exist under another title.
- BatchRL-MTF's original paper was not fetched.

---

## Q6. Benchmarks on KuaiRand and other public short-video data: gain sizes and reproducibility

### Takeaway
Public short-video multi-task gains are tiny and unstable. On KuaiRand-1K, MMoE/PLE are about +0.0002–0.0003 average AUC over single-task, Shared-Bottom is −0.020, and STEM-Net is +0.0047 (STEM paper). In SMES's KuaiRand-1K table, the like AUC of baselines varies by 0.08 (0.8384–0.9182) at equal parameter count. That points to high variance or setup sensitivity, not reliable model rankings. Single-digit-thousandths differences on KuaiRand-1K need multiple seeds.

### Cited Findings
- **STEM, KuaiRand-1K** [offline-public]: 1K users, 189K items, 10.9M / 0.39M / 0.42M train/val/test, 32 fields, 8 anonymised tasks with positive rates 37.76%, 1.54%, 0.10%, 0.26%, 0.08%, 0.10%, 26.17%, 1.78%. Features seen fewer than 10 times are replaced by a default. Average AUC: Single 0.8433, Shared-Bottom 0.8234, OMoE 0.8407, MMoE 0.8437, PLE 0.8435, ME-MMoE 0.8410, ME-PLE 0.8445, STEM-Net 0.8480. — [STEM html](https://arxiv.org/html/2308.13537v2)
- **STEM, TikTok and QK-Video (Tenrec)** [offline-public]: see Q1. MMoE and PLE lose to single-task on TikTok-Like (−0.004), and STEM gains +0.0037 over single-task. — [STEM html](https://arxiv.org/html/2308.13537v2)
- **SMES, KuaiRand-1K** [offline-public] (arXiv 2602.09386, Kuaishou). 1,000 users, 1.17×10⁷ instances, 92 features, 12 tasks. Split not stated. AUC / GAUC:
  - MMoE: EV 0.7657 / 0.6355, Like 0.8586 / 0.6119, Follow 0.8004 / 0.6188, Comment 0.7855 / 0.5957
  - PLE: 0.7670 / 0.6363, 0.8939 / 0.6280, 0.7989 / 0.6220, 0.8274 / 0.5990
  - HoME: 0.7672 / 0.6417, 0.8891 / 0.6251, 0.7973 / 0.5997, 0.7994 / 0.6031
  - MoME: 0.7667 / 0.6313, 0.8384 / 0.6201, 0.8033 / 0.5922, 0.7988 / 0.5943
  - RankMixer: 0.7699 / 0.6419, 0.8818 / 0.6230, 0.8060 / 0.5975, 0.8301 / 0.5932
  - SMES-S: 0.7722 / 0.6426, 0.9102 / 0.6284, 0.8075 / 0.6224, 0.8465 / 0.6046
  - All models have about 386–390M parameters. In the ablation, removing the task-shared component drops like GAUC from 0.6284 to 0.6017. — [SMES html](https://arxiv.org/html/2602.09386v1)
- **RMTL** (WWW 2023, arXiv 2302.03328) reports KuaiRand CTR/CTCVR AUC with PLE ≈ 0.7026 vs MMoE ≈ 0.7014. It has no like or long_view task. — [RMTL](https://arxiv.org/pdf/2302.03328) (numbers from a search snippet, table not fetched)
- **Scenario-Wise Rec** benchmark (multi-*scenario*, not multi-task) on KuaiRand: MMoE about 0.7794, PLE about 0.7796, M2M 0.7821 AUC. — [Scenario-Wise Rec arXiv 2412.17374](https://arxiv.org/pdf/2412.17374) (search snippet)
- **AliExpress** (e-commerce, not short-video): MMoE/PLE beat single-task by about +0.006–0.009 average AUC. PUB adds about +0.002–0.004. — [PUB html](https://arxiv.org/html/2410.05806)
- A community leaderboard lists KuaiRand-1K "Like" AUC PLE 0.8939 vs MMoE 0.8586, which are the same numbers as SMES. The label definition is not stated. — [SOTA2 leaderboard](https://www.sota2.com/research/sota/multi-task-recommendation-like-on-kuairand-1k-offline)

### Inferences
- Reproducibility caveats a writer should state:
  1. No paper found here uses KuaiRand's prescribed time split or the `log_random` unbiased test. STEM uses a 10.9M / 0.39M / 0.42M split of unclear construction, and SMES gives no split.
  2. SMES's like GAUC (about 0.61–0.63) differs sharply from its AUC (0.84–0.92). This suggests per-user ranking of like is near-random for many users, and that AUC is driven by between-user or between-item base rates. The project's choice of GAUC as primary is therefore stricter and will show smaller, noisier differences.
  3. Models with about 387M parameters on 1K users are heavily over-parameterised, so between-model gaps may reflect tuning more than architecture.
  4. The STEM task labels are anonymised.
- The project's −0.010 like GAUC for PLE vs single-task is *larger* than most published architecture deltas on KuaiRand-1K. That makes it a real, reportable seesaw, provided it is stable across seeds. A fix recovering even +0.003–0.005 would be in line with the published gains.
- Suggested priority given the evidence:
  1. Seed-variance check plus a fixed-weight grid. This is the baseline Xin et al. and Kurin et al. argue is hard to beat.
  2. A like-specific embedding / STEM-AFTB. This has the strongest direct evidence for sparse "Like" on short-video data: TikTok, QK-Video, KuaiRand-1K.
  3. HoME-lite: BN+Swish experts plus a watch/interaction hierarchy mask.
  4. Gradient magnitude balancing that protects like (MetaBalance or GradCraft magnitude step; PUB if using Adam).
  5. MGDA, ESMM/AITM chaining for like, and wider shared embeddings are deprioritised, because they were negative or flat in the sources above.

### Gaps
- I found no paper reporting multi-task results on **KuaiRand-Pure or KuaiRand-27K**, and none on KuaiRand with `is_click` + `long_view` + `is_like` together under the official time split.
- QK-Video and TikTok results come almost entirely from the STEM paper. Independent reproductions on Tenrec were not found.
- The SMES KuaiRand-1K table could not be checked for seeds or variance, and the paper states no split.
