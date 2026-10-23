# Feature-interaction backbones for CTR / ranking: from DCN-v2 to scaled industrial backbones (research notes, 2026-10)

Context for the reader: the project currently runs DCN-v2 (full-rank, stacked, 3 cross layers + MLP [512,256,128], d=16, 27 categorical fields + 61 dense) on KuaiRand-1K (~5M training rows, 1,000 users). Metrics are GAUC(is_click) and GAUC(long_view) on test and on test-random.

## Q1. DCN-v2 variants: full-rank vs low-rank vs DCN-Mix, stacked vs parallel. What the paper reports

### Takeaway
DCN-v2 (WWW'21) replaces DCN's rank-1 cross weight with a full matrix, x_{l+1} = x0 ⊙ (W_l x_l + b_l) + x_l. The paper's own lessons are: 1–2 cross layers capture most of the gain; a low-rank W with r ≈ d_in/4 matches full rank; DCN-Mix (a mixture of low-rank experts) cuts cost about 30% at equal accuracy; and stacked vs parallel depends on the dataset. All public-benchmark gaps between DCN-v2 and DNN, DeepFM and the others are only about 0.1–0.2 AUC points.

### Cited Findings
- **Formulas.** Cross layer: x_{l+1} = x0 ⊙ (W_l x_l + b_l) + x_l, and W = 1·wᵀ recovers DCN-v1. Low-rank: W_l = U_l V_lᵀ with r ≪ d. DCN-Mix: K low-rank experts combined by input-dependent gates (sigmoid or softmax), optionally with a nonlinearity in the projected subspace. Cost is O(d²L) for full rank and O(2drKL) for Mix. — [DCN-V2, Wang et al., arXiv 2008.13535 / WWW'21](https://ar5iv.labs.arxiv.org/html/2008.13535)
- **Stacked vs parallel.** The better choice is data-dependent: stacked was better on Criteo, parallel on MovieLens-1M. The paper says stacking captures higher-order interactions and concatenating cross and deep outputs captures complementary ones. — [DCN-V2](https://ar5iv.labs.arxiv.org/html/2008.13535)
- **Criteo results (mean of 5 runs, test).**
  - DCN-V2: AUC 0.8115 (std 7e-5), LogLoss 0.4406, 3.5M params.
  - DCN-Mix: 0.8112, 2.4M params.
  - CrossNet only: 0.8107.
  - AutoInt+: 0.8101.
  - DCN, DeepFM, xDeepFM, PNN: 0.8099 each. xDeepFM costs 32M FLOPs against 7M for DCN-V2.
  - DNN: 0.8098.
  - DLRM: 0.8092.
  - In short, DCN-V2 beats a tuned DNN by +0.0017 AUC. — [DCN-V2](https://ar5iv.labs.arxiv.org/html/2008.13535)
- **MovieLens-1M results.** DCN-Mix 0.8964, DCN-V2 0.8950, DNN 0.8929, AutoInt+ 0.8928, xDeepFM 0.8923. — [DCN-V2](https://ar5iv.labs.arxiv.org/html/2008.13535)
- **Best tuned settings.** DCN-V2 used **2 cross layers** on both datasets. DCN-Mix on Criteo used 3 layers, 4 experts and a total rank of 258. — [DCN-V2](https://ar5iv.labs.arxiv.org/html/2008.13535)
- **Rank.** Rank 4 is already on par with the baselines. LogLoss falls almost linearly from rank 4 to 64, then improves slowly; the paper calls 64 the "threshold rank" for 39 Criteo features. The learned W's singular values decay much faster than at initialization, i.e. W is effectively low-rank. — [DCN-V2](https://ar5iv.labs.arxiv.org/html/2008.13535)
- **Number of experts.** With 2 layers and total rank 256 on Criteo, LogLoss was 0.4418, 0.4416, 0.4416, 0.4422 and 0.4420 for 1, 4, 8, 16 and 32 experts, so more experts did not help. — [DCN-V2](https://ar5iv.labs.arxiv.org/html/2008.13535)
- **Depth.** More cross layers help with diminishing returns. The paper's practical lessons say 1–2 cross layers give consistent gains and the gain plateaus after 2. Cross layers placed between the input and the MLP work better than cross layers placed deeper. — [DCN-V2](https://ar5iv.labs.arxiv.org/html/2008.13535)
- **Embedding size.** A rule of thumb gave 39 for Criteo and 30 for ML-1M. At a fixed parameter budget of 0.79M–2.6M, CrossNet beat DNN at every budget. — [DCN-V2](https://ar5iv.labs.arxiv.org/html/2008.13535)
- **Synthetic study.** A 1-layer DCN-V2 fits polynomial crosses to an RMSE of about 1e-13–1e-7. DNNs, even with 41K–758K params, only reach about 1e-3–1e-1. The paper's claim is that MLPs approximate multiplicative crosses inefficiently. — [DCN-V2](https://ar5iv.labs.arxiv.org/html/2008.13535)
- **Production (Google, hundreds of billions of examples).** DCN-V2 improved AUCLoss (1−AUC) by 0.6% over the production ReLU-MLP model; the team treats 0.1% AUCLoss as significant. At the same size, a 2-layer DCN-V2 gave −0.45% AUCLoss against −0.15% for a 2-layer ReLU MLP. — [DCN-V2](https://ar5iv.labs.arxiv.org/html/2008.13535)
- **Independent re-evaluation.**
  - BARS Criteo_x1 (embedding 10): DCN-V2 AUC 0.8142, DNN (YoutubeDNN) 0.8137, CrossNet-V2 alone 0.8127. — [BARS criteo_x1 leaderboard CSV](https://raw.githubusercontent.com/reczoo/BARS/main/docs/CTR/leaderboard/criteo_x1.csv)
  - GDCN's tables: DCN-V2 (parallel) 0.8144 vs DNN 0.8139 on Criteo. — [GDCN, arXiv 2311.04635](https://arxiv.org/html/2311.04635)
  - Wukong's tables: DCNv2 0.8096 on Criteo-TB and 0.7360 on KuaiVideo. — [Wukong, arXiv 2403.02545](https://arxiv.org/html/2403.02545v4)

### Inferences
- The current config uses **3 stacked cross layers**. The paper's own tuning landed on 2, with the gain plateauing beyond 2, and GDCN reports that DCN-V2-style cross networks degrade beyond about 2–4 layers. A 2-vs-3-layer ablation and a stacked-vs-parallel ablation are cheap, in-family experiments.
- The input width is about 27×16 + 61 ≈ 493, so a full-rank W per layer is about 243K params. Compute is therefore no reason to go low-rank at this scale. Low-rank or Mix would only act as a regularizer; the paper found Mix helps on the small ML-1M (+0.0014 AUC) but not on Criteo. Trying r ≈ 128 (about d_in/4) is a one-line experiment with a plausible small-data upside.
- DCN-v2's advantage over a tuned DNN is about 0.0005–0.0017 AUC on Criteo. On 1,000-user GAUC, seed noise may be of the same order (see Q5).

### Gaps
- I did not fetch the DCN-v2 paper's exact stacked-vs-parallel numbers, only the qualitative "data-dependent" statement.
- The fetched text also gave no number for the ~30% cost reduction claimed for DCN-Mix beyond the params/FLOPs columns (2.4M vs 3.5M params).

## Q2. Newer interaction modules and what independent benchmarks found

### Takeaway
On the uniformly tuned public benchmarks (BARS / FuxiCTR), almost every post-2017 interaction module lands within about ±0.1–0.2 AUC points of a well-tuned DNN on Criteo. Several "SOTA" models (AutoInt, FiBiNET, MaskNet, CIN-alone, InterHAt, AFN) do not beat it. The consistently small but real winners are the DCN-v2 family, gated or two-stream MLPs (FinalMLP / FinalNet), GDCN and FCN ("DCNv3"). Each paper's own tables show bigger margins than the independent leaderboards.

### Cited Findings
- **Open Benchmarking for CTR Prediction (Zhu et al., CIKM'21).**
  - Scale: 24 models, Criteo and Avazu, more than 7,000 runs and 12,000 GPU-hours (about 73 tuned runs per model).
  - Conclusion: after tuning, "the differences among the state-of-the-art models become small"; some newer models (InterHAt, AFN+, LorentzFM) underperform older ones.
  - Retuning alone moved AutoInt+, FiGNN, FiBiNET and AFN+ by up to about 5‰ logloss; the paper treats 1‰ as practically significant.
  - No std across runs is reported. — [Zhu et al., arXiv 2009.05794](https://arxiv.org/html/2009.05794v6)
- **Same paper, AUC % (Criteo dim16 / dim40; Avazu dim16 / dim40).**
  - DNN 81.40 / 81.12; 79.28 / 79.59
  - DeepFM 81.43 / 81.41; 79.30 / 79.62
  - DCN 81.44 / 81.41; 79.31 / 79.65
  - xDeepFM 81.43 / 81.44; 79.33 / 79.67
  - AutoInt+ 81.32 / 81.34; 79.02 / 79.53
  - FiBiNET 81.31 / 81.34; 79.53 / 80.03
  - ONN 81.48 / 81.41; 79.92 / 80.01
  - Source: [Zhu et al.](https://arxiv.org/html/2009.05794v6)
- **Same paper, practical lessons.** Preprocessing (rare-feature threshold, numeric handling) is "the upper bound"; regularization and dropout matter a lot; start the batch size at 10k; LR 1e-3 with decay on plateau; early stopping with patience 2–3 epochs; best runs often stop after 1 to a few epochs. — [Zhu et al.](https://arxiv.org/html/2009.05794v6)
- **BARS Criteo_x1 leaderboard (embedding 10, AUC).**
  - Shallow models: LR 0.7886, FM 0.8022.
  - DNN-class models:
    - YoutubeDNN (DNN) 0.8137; DeepFM 0.8137; DCN 0.8138; DLRM 0.8138.
    - xDeepFM 0.8139; AutoInt+ 0.8139; MaskNet 0.8139; DESTINE 0.8139.
    - Wide&Deep 0.8139; FiBiNET 0.8130; AOANet 0.8141.
    - DCN-V2 0.8142; AFN+ 0.8143; EDCN 0.8147.
    - **FinalMLP 0.8149; FinalNet 0.8154** (best).
  - Interaction module alone, without an MLP: CIN 0.8117, AutoInt 0.8126, CrossNet-V2 0.8127, CrossNet 0.8041.
  - The whole DNN-class band is 0.8130–0.8154, i.e. 2.4 AUC thousandths. — [BARS criteo_x1.csv](https://raw.githubusercontent.com/reczoo/BARS/main/docs/CTR/leaderboard/criteo_x1.csv)
- **FinalMLP (AAAI'23).**
  - Design: two MLP streams over the same embeddings. Each stream has its own feature-selection gate, h_i = 2σ(Gate_i(x_i)) ⊙ e, where the gate condition can be learnable params, user features or item features. The streams are fused by multi-head bilinear fusion, ŷ = σ(Σ_j BF(o1_j, o2_j)).
  - Own tables, AUC %: FinalMLP Criteo 81.49 / Avazu 76.66 / ML 97.20 / Frappe 98.61. DCNv2 81.42 / 76.54 / 96.91 / 98.45. Plain two-stream DualMLP 81.42 / 76.57 / 96.98 / 98.47. MLP 81.37 / 76.30 / 96.78 / 98.33.
  - The paper notes that a well-tuned DualMLP is itself competitive.
  - Industrial result (news recommendation, 1.2B samples): offline +1.15 AUC points, online CTR +1.6% average over 5 days. — [FinalMLP, arXiv 2304.00902](https://arxiv.org/html/2304.00902v4)
- **GDCN (CIKM'23), "Towards Deeper, Lighter and Interpretable Cross Network".**
  - Gated cross: c_{l+1} = c0 ⊙ (W_c c_l + b) ⊙ σ(W_g c_l) + c_l.
  - Depth: plain cross networks (including CN-V2) peak at about 2–4 layers then decline, while the gated cross keeps improving to about 8 layers (the plateau comes earlier for GDCN-P).
  - AUC: GDCN-P Criteo 0.8161 vs DCN-V2 0.8144 vs DNN 0.8139; Avazu 0.7909 vs 0.7898 vs 0.7886.
  - Field-level Dimension Optimization (PCA per field at 95% information) keeps about 35.5% of params (7.0M vs 19.7M) with equal or better AUC (0.8157 vs 0.8154). The chosen field dimension correlates with field importance (Pearson 0.82), not with vocabulary size. — [GDCN, arXiv 2311.04635](https://arxiv.org/html/2311.04635)
- **FCN, arXiv 2407.13349 (the ID widely cited as "DCNv3"; the current version is titled "Fusing Exponential and Linear Cross Network").**
  - Design: a Linear Cross Network (order grows linearly) plus an Exponential Cross Network (order doubles per layer), low-cost aggregation, and a Tri-BCE loss with per-sub-network auxiliary BCE.
  - AUC %: FCNsp Criteo 81.63 vs DCNv2 81.45, FinalMLP 81.45, FINAL 81.49, DNN 81.40; Avazu 79.72 vs DCNv2 79.31; ML-1M 90.82 (FCNp) vs DCNv2 90.56.
  - Uses embedding 16 and early-stopping patience 2. Significance is a t-test vs the best baseline; no std is reported.
  - ECN has 0.78M params on Criteo. — [FCN arXiv 2407.13349](https://arxiv.org/html/2407.13349)
- **Wukong's six-dataset table (AUC; independent of the FuxiCTR authors).**
  - KuaiVideo: MaskNet 0.7376, FinalMLP 0.7374, DCNv2 0.7360, DLRM 0.7357, AFN+ 0.7348, AutoInt+ 0.7297, xDeepFM 0.7118, Wukong 0.7414.
  - Criteo-TB: MaskNet 0.8100, FinalMLP 0.8096, DCNv2 0.8096, xDeepFM 0.8084, DLRM 0.8076, Wukong 0.8106.
  - xDeepFM (CIN) is the weakest or near-weakest on 4 of the 6 datasets. — [Wukong](https://arxiv.org/html/2403.02545v4)
- **HiFormer (Google, 2023).** Argues that vanilla self-attention "fails to capture the heterogeneous feature interactions." It proposes heterogeneous (feature-pair-specific) attention projections plus low-rank approximation and pruning for latency. Deployed in Google Play app ranking with up to +2.66% on key engagement metrics. — [HiFormer, arXiv 2311.05884](https://arxiv.org/abs/2311.05884)
- **Embedding collapse (Guo et al., ICML'24, Tencent).**
  - Scaling the embedding size 10× hurts single-embedding models: DNN Criteo 0.81228 → 0.81142, xDeepFM 0.81217 → 0.81116, FinalMLP 0.81259 → 0.81175. DCNv2 barely gains (0.81339 → 0.81357).
  - Multi-embedding (several embedding sets, each with its own interaction module) makes scaling work: DCNv2 0.81348 → 0.81385 on Criteo and 0.78862 → 0.78942 on Avazu. The largest models gain about +0.0011 AUC on average.
  - Deployed in Tencent Ads; +3.9% GMV in WeChat Moments. — [Guo et al., arXiv 2310.04400](https://arxiv.org/html/2310.04400)

### Inferences
- Across independent leaderboards, the ranking that holds up is roughly: {FinalNet, FinalMLP, GDCN, FCN, EDCN} ≳ DCN-v2 ≳ {DNN, DeepFM, DCN, xDeepFM, AutoInt+, MaskNet} ≳ FiBiNET. The absolute spread is about 0.001–0.002 AUC.
- MaskNet and FinalMLP do relatively better on the KuaiVideo / MicroVideo-type datasets in Wukong's table. That is weak evidence that gated MLPs suit short-video data, the domain closest to KuaiRand.
- The project already uses DCN-v2. The cheapest upgrades within the same family are:
  - a gate on the cross layer (GDCN, one extra matrix per layer);
  - a FinalMLP-style second MLP stream with a user-feature-conditioned gate, which is also a natural "personalization gating" hook.
- Expect gains of about 0.1–0.2 AUC points at best, and verify them with seeds.

### Gaps
- **EulerNet** (SIGIR'23, Euler-formula interactions in the complex vector space) and **FiBiNET++** are not on the BARS Criteo_x1 CSV I fetched. I found no independent re-evaluation of them.
- MaskNet's own paper numbers were not fetched; it appears only via BARS (0.8139) and Wukong's table.
- The BARS leaderboard publishes no std, so I could not verify whether 0.0005 AUC gaps are within seed noise. DCN-v2's own paper reports std of about 7e-5 on Criteo (45M rows); seed variance on a 1,000-user dataset will be far larger.
- I did not find 知乎 or practitioner write-ups in this pass.

## Q3. Scaled industrial backbones (DHEN → Wukong → HiFormer → RankMixer → TokenMixer-Large / OneTrans / INFNet / MTGR)

### Takeaway
From 2022 to 2026 the industry moved from "pick the best interaction module" to building GPU-efficient, homogeneous token backbones that scale smoothly in parameters and FLOPs:
- DHEN (Meta, ensembles of modules);
- Wukong (Meta, stacked FMs, scaling law past 100 GFLOP/example);
- RankMixer (ByteDance, token mixing + per-token FFN, 1B params at about 45% MFU);
- TokenMixer-Large (ByteDance, 7–15B);
- OneTrans (ByteDance, one causal Transformer over sequence + non-sequence tokens);
- INFNet (Kuaishou, hub-token aggregate/broadcast);
- MTGR (Meituan, HSTU that keeps cross features).

Their stated reasons why the older modules stopped scaling:
1. Low MFU: the old modules are memory-bound, with many small heterogeneous operators.
2. Training instability at large size: DCNv2 and AutoInt+ loss explosions.
3. Saturation: DLRM and FinalMLP stop improving beyond about 30 GFLOP/example.
4. Embedding collapse.
5. Self-attention computes inner products across heterogeneous feature spaces, which the papers argue is a poor fit.

### Cited Findings
- **DHEN (Meta, 2022).**
  - Design: each layer is an ensemble of heterogeneous modules (AdvancedDLRM, self-attention, Conv, Linear, DCN without its skip) combined by concat or sum, plus a shortcut and LayerNorm, stacked hierarchically.
  - NE vs the 1-layer baseline at 25B examples: 2 layers −0.176%, 4 layers −0.255%, 8 layers −0.273%. At 5B examples the gains are only −0.03% to −0.07%: **the gain grows with data**.
  - Self-attention alone needs a lot of data to converge. Self-attention + Linear was the best combination; adding DCN to Linear did not help.
  - Training at 5–50B examples on 256 A100s; HSDP gave up to 1.2× throughput. — [DHEN, arXiv 2203.11014](https://ar5iv.labs.arxiv.org/html/2203.11014)
  - Caveat: the sign convention in DHEN's module-combination table was ambiguous in my extraction. Trust only the qualitative ordering.
- **Wukong (Meta, ICML'24).**
  - Design: a stack of layers, each holding a Factorization Machine Block (pairwise FM followed by an MLP back to n_F embeddings) and a Linear Compress Block in parallel, with residual and LayerNorm. An optimized FM projects n×n to n×k (k=24 internally).
  - Scaling law across two orders of magnitude, up to 108 GFLOP/example on a dataset with a 627B-param embedding table.
  - Relative LogLoss: −0.35% at 0.53 GFLOP, −0.53% at 2.1 GFLOP, −0.67% at 22 GFLOP, −0.76% at 108 GFLOP. That is roughly 0.1% per 4× compute.
  - Baselines: DLRM saturates at about 31 GFLOP/example and FinalMLP at about 36. AFN+ does not improve. AutoInt+ and DCNv2 hit loss explosions (DCNv2 never recovered). MaskNet ran out of memory.
  - The best baseline, DCNv2, needs about 40× more compute to match Wukong.
  - Embedding dim 160 internally, 128 on Criteo; one-pass training. — [Wukong](https://arxiv.org/html/2403.02545v4)
- **RankMixer (ByteDance, 2025, arXiv 2507.15551).**
  - Tokenization: features are grouped into semantic groups, the group embeddings are concatenated, split into T chunks and projected to D. The paper argues one-token-per-feature makes tokens too small, while one token collapses to a DNN.
  - Block:
    - parameter-free multi-head token mixing (each token's h-th head is gathered across tokens, with H = T);
    - a **per-token FFN** (separate weights per token);
    - optionally a Sparse-MoE with ReLU routing and dense-train / sparse-infer.
  - Sizes: params ≈ 2kLTD², FLOPs ≈ 4kLTD². RankMixer-100M uses D=768, T=16, L=2. RankMixer-1B uses D=1536, T=32, L=2: 1.1B params, 2.1T FLOPs per batch.
  - Offline Finish AUC / UAUC deltas vs a DLRM-MLP base, at roughly 100M scale:
    - DCNv2 +0.13% / +0.13% (22M params, 170G FLOPs)
    - AutoInt +0.10% / +0.14%
    - DHEN +0.18% / +0.26%
    - HiFormer +0.48% / – (116M params)
    - Wukong +0.29% / +0.29% (122M params)
    - RankMixer-100M +0.64% / +0.72%
    - RankMixer-1B +0.95% / +1.22%
  - Ablations: removing token mixing −0.50% AUC; replacing the per-token FFN with a shared FFN −0.31%; using self-attention instead of token mixing −0.03% AUC with +72% FLOPs.
  - MFU 4.47% → 44.57%; params about 70× (15.8M → 1.1B) at equal latency (14.5 → 14.3 ms).
  - Online: Douyin active days +0.29%, duration +1.08%; ads ADVV +3.9%.
  - Stated reasons old modules do not scale: CPU-era cross modules are memory-bound on GPU (single-digit MFU); DCN, RDCN, AutoInt and DHEN have a high FLOPs-per-param imbalance; self-attention computes inner products across heterogeneous feature spaces. — [RankMixer](https://arxiv.org/html/2507.15551)
  - Inconsistency: the abstract claims scaling by "two orders of magnitude", but the body shows about 70×.
- **TokenMixer-Large (ByteDance, 2026, arXiv 2602.06563).**
  - Problems found when scaling RankMixer:
    - a residual mismatch from mixing that changes the token count;
    - leftover fragmented operators (LHUC, DCNv2) that hurt MFU;
    - only 2-layer depth in production;
    - dense-train MoE that does not save training cost.
  - Fixes: symmetric mixing-and-reverting, inter-layer residuals every 2–3 layers, an auxiliary low-layer loss, Sparse-Pertoken MoE, pre-norm and small-init down-projections.
  - Scale: 7B online and 15B offline.
  - Results:
    - E-commerce CTCVR offline AUC vs an MLP-500M base: RankMixer +0.84%; TokenMixer-Large 500M +0.94%, 4B +1.14%, 7B +1.20%.
    - Online: e-commerce orders +1.66%, GMV +2.98%; feed ads ADSS +2.0%. — [TokenMixer-Large](https://arxiv.org/html/2602.06563v2)
- **OneTrans (ByteDance, 2025, arXiv 2510.26104).**
  - Design: one causal Transformer over sequence tokens (shared params) plus non-sequence tokens (token-specific params). Non-sequence features are auto-split, i.e. concatenated → MLP → split, and this beat manual grouping. Adds a pyramid that prunes sequence queries with depth, and cross-request KV caching.
  - Offline CTR AUC / UAUC deltas vs DCNv2+DIN (10M params, 0.06 TFLOPs):
    - Wukong+DIN +0.08% / +0.11%
    - HiFormer+DIN +0.11% / +0.18%
    - RankMixer+DIN +0.27% / +0.36%
    - RankMixer+Transformer +0.57% / +0.90%
    - OneTrans-S (91M) +1.13% / +1.77%
    - OneTrans-L (330M, 8.6 TFLOPs) +1.53% / +2.79%
  - Online vs RankMixer+Transformer: GMV per user +5.68% (feeds); p99 latency −3.9%.
  - Scaling: sequence length gave the largest gains, and depth helped more than width. — [OneTrans](https://arxiv.org/html/2510.26104v3)
- **INFNet (Kuaishou, 2025, arXiv 2508.11565, "Aggregate and Broadcast").**
  - Design: categorical, sequence and task token groups, each with a few "hub" tokens. Hubs cross-attend to all tokens (aggregate), then a gated unit broadcasts scale and shift back to every token. Cost is linear in the token count.
  - Argument: RankMixer and OneTrans aggregate sequences early and fuse tasks late, which bottlenecks information flow.
  - 100M params / 202G FLOPs, vs OneTrans 100M / 410G and Wukong 98M / 328G.
  - Online vs OneTrans+PLE: revenue +1.59%, CTR +1.16% at equal latency. — [INFNet](https://arxiv.org/html/2508.11565v2)
- **INFNet's KuaiRand table** (version not named; ~27K users suggests 27K; random 8:1:1 split; mean of 5 runs). The table is directly relevant to this project. Click GAUC / Long-View GAUC:
  - DeepFM 0.6540 / 0.6550
  - DIN 0.6470 / 0.6530
  - AutoInt 0.6550 / 0.6550
  - DCNv2 0.6569 / 0.6569
  - BST 0.6585 / 0.6610
  - HSTU 0.6602 / 0.6642
  - WuKong 0.6604 / 0.6635
  - OneTrans 0.6608 / 0.6638
  - RankMixer 0.6612 / 0.6648
  - RM+PLE 0.6628 / 0.6655
  - OT+PLE 0.6634 / 0.6662
  - INFNet 0.6757 / 0.6784
  - All of these models are small (1.5–4M params). — [INFNet](https://arxiv.org/html/2508.11565v2)
- **MTGR (Meituan, CIKM'25, arXiv 2505.18654).** An HSTU-based generative ranker that **keeps DLRM cross features**. The authors argue that earlier generative recommenders lose accuracy by dropping cross features, and that more scale does not recover it. Adds group-layer norm, dynamic masking and user-level compression. Supports 10–100× DLRM compute. Online +1.90% PV_CTR and +1.02% UV_CTCVR, with 12% lower inference cost than the DLRM baseline. — [MTGR](https://arxiv.org/html/2505.18654v4)
- **Other entries.** HHFT (hierarchical heterogeneous feature transformer, arXiv 2511.20235) and UniScale (search ranking, arXiv 2603.24226; reports beating HiFormer and Wukong) are further 2025–26 entries in the same line. — [search results: HHFT](https://arxiv.org/html/2511.20235v1), [UniScale](https://arxiv.org/pdf/2603.24226)

### Inferences
- **Every scaled backbone shares the same skeleton:** tokenize heterogeneous features into T tokens of equal width D, then run L homogeneous blocks of cheap cross-token mixing plus per-token or shared FFNs, with residual and norm. Explicit polynomial crosses (DCN, CIN, FM) survive only as the FMB inside Wukong, or as legacy operators that TokenMixer-Large explicitly removed.
- **Ordering at about 100M params in industry:** DCNv2 ≈ AutoInt < DHEN < Wukong ≈ HiFormer < RankMixer < OneTrans / INFNet. The gaps are 0.1–1% AUC, which is large in industrial terms.
- **The scale-related reasons do not apply to a 5M-row project.** MFU, 1B params and data-scaling gains (DHEN's gain was small at 5B examples) are not the project's constraints. The transferable lessons are the token / per-token-FFN design and putting the sequence output into the backbone (Q4).
- **INFNet's KuaiRand table is the closest public evidence for this project.** With 2M-param models, RankMixer and Wukong beat DCNv2 by about +0.004 Click GAUC, and DCNv2 beats DeepFM by about +0.003. Caveats:
  - It is reported by a competitor of those baselines.
  - It uses a random 8:1:1 split, not the project's time split.
  - Its KuaiRand version is probably 27K.
  So treat these as upper-bound expectations.

### Gaps
- I found no Alibaba or Tencent backbone-scaling paper equivalent to RankMixer in this pass. Tencent's relevant item is the multi-embedding / embedding-collapse work (Q2).
- "Scaling Law of Large Sequential Recommendation" is a sequence-model paper and was not covered here.
- The Wukong page I fetched lists no DHEN baseline; RankMixer's table does include DHEN.
- MTGR's FLOPs figure is inconsistent across versions: "6565x" in v4 HTML vs "65x" in another abstract copy. I did not verify which is correct.
- OneTrans-V2 (arXiv 2609.28589, a unified retrieval / pre-rank / rank Transformer, Sept 2026) appeared only in a search result. I did not read it.
- Kuaishou "Climber" was cited in a search result without details.

## Q4. How the backbone interacts with other modules: do sequence outputs and personalization gates enter the backbone as fields/tokens?

### Takeaway
Yes, and the trend is toward deeper fusion:
1. DCN-era systems concatenate a pooled sequence embedding (DIN / SIM output) as one more field.
2. RankMixer and TokenMixer-Large put sequence-module outputs into the feature groups that become tokens.
3. OneTrans, INFNet and MTGR put the raw behavior items themselves into the same token stack. They argue that "encode, then interact" bottlenecks information flow.

Personalization gating appears either as legacy operators inside the backbone (LHUC, which TokenMixer-Large removed for MFU) or as FinalMLP-style user-conditioned feature gates.

### Cited Findings
- **RankMixer.** Sequence features pass through a sequence module (DIN / LONGER) to produce e_s; all features are embedded before grouping into tokens. The paper does not state explicitly that e_s forms its own token. — [RankMixer](https://arxiv.org/html/2507.15551)
- **TokenMixer-Large.** Explicitly: short-term DIN, long-term SIM and ultra-long LONGER outputs are embedded, grouped with other features and projected into semantic tokens. Fragmented operators such as LHUC and DCNv2 left in the RankMixer model were identified as MFU-hurting and removed. — [TokenMixer-Large](https://arxiv.org/html/2602.06563v2)
- **OneTrans.** The behavior sequence is tokenized directly; non-sequence tokens attend causally to the full history. Unification beat RankMixer+DIN (+0.27%), RankMixer+LONGER (+0.49%) and RankMixer+Transformer (+0.57%), with OneTrans-S at +1.13% CTR AUC. The stated reason is that separate encoding blocks bidirectional information flow. — [OneTrans](https://arxiv.org/html/2510.26104v3)
- **INFNet.** Each behavior item stays an individual token, and sequence hubs summarize per behavior type. Task identifiers are also tokens, so multi-task conditioning sits inside the backbone rather than being fused late. — [INFNet](https://arxiv.org/html/2508.11565v2)
- **FinalMLP.** The gate condition can be user features or item features, i.e. a personalization gate on the feature embeddings feeding each MLP stream. — [FinalMLP](https://arxiv.org/html/2304.00902v4)
- **MTGR.** Keeps the hand-built cross features as tokens alongside the HSTU sequence. — [MTGR](https://arxiv.org/html/2505.18654v4)

### Inferences
- For this project, the natural next step after adding a DIN / target-attention module is to feed its pooled output into the DCN-v2 input x0 as an extra 16-d field (pattern 1). This is cheap and matches DCN-era practice.
- A later step is to try a small RankMixer-style backbone over T ≈ 8–16 tokens, with the sequence summary as one or more tokens. INFNet's KuaiRand table suggests this beats DCNv2 at the same 2M-param scale.

### Gaps
- No paper isolates the gain of "sequence output as a token in the backbone" vs "concat into the final MLP" on a public dataset. The OneTrans comparison is closest, but it is internal data.

## Q5. Practical lessons for a small dataset (5M rows, 1,000 users)

### Takeaway
The levers that matter most at small scale are:
- tuning and regularization;
- the one-epoch phenomenon, i.e. train one pass;
- seed variance relative to the 0.1–0.2 AUC-point inter-model gaps.

Bigger embeddings or deeper stacks do not help by default (embedding collapse; cross-net degradation beyond 2–4 layers). The cheap wins are gated variants of what is already there (GDCN gate, FinalMLP two-stream with a user-conditioned gate) and possibly a small RankMixer.

### Cited Findings
- **One-epoch phenomenon (Zhang et al., CIKM'22).**
  - What happens: test AUC rises during epoch 1 and drops sharply at the start of epoch 2.
  - What does not cause it: LR models don't show it; embedding dim (even 1), MLP size, activation, batch size, weight decay and dropout neither cause nor fix it.
  - What makes it worse: faster optimizers (Adam, RMSprop) more than SGD.
  - Sparsity is the driver: ID fields (item ID, history IDs) cause it. Hashing or filtering IDs reduces it but costs accuracy.
  - Mechanism: the MLP rapidly overfits to the embedding-label distribution of already-seen samples. Freezing the MLP and fine-tuning only the embeddings alleviates it.
  - One epoch was best in their experiments. — [Zhang et al., arXiv 2209.06053](https://ar5iv.labs.arxiv.org/html/2209.06053)
- **Follow-up work on multi-epoch training:**
  - MEDA, data augmentation for multi-epoch training — [arXiv 2305.19531](https://ar5iv.labs.arxiv.org/html/2305.19531)
  - Pinterest's contrastive ID pre-training — [arXiv 2508.18700](https://arxiv.org/html/2508.18700v1)
  - Alibaba's adaptive regularization (ICLR'26) — [arXiv 2511.06374](https://arxiv.org/html/2511.06374v2)
- **One-pass training in industrial backbones.** Wukong uses one-pass training as "realistic online" practice. — [Wukong](https://arxiv.org/html/2403.02545v4)
- **Embedding dimension.**
  - BARS Criteo_x1 uses 10; FCN uses 16; Zhu et al. find 40 is generally ≥ 16, model-dependent. — [BARS](https://raw.githubusercontent.com/reczoo/BARS/main/docs/CTR/leaderboard/criteo_x1.csv), [FCN](https://arxiv.org/html/2407.13349), [Zhu et al.](https://arxiv.org/html/2009.05794v6)
  - A 10× larger embedding hurts DNN, xDeepFM and FinalMLP (embedding collapse); multi-embedding is the fix that scales. — [Guo et al.](https://arxiv.org/html/2310.04400)
  - GDCN's per-field dimension search shows that importance-based field dims beat uniform dims at about one third of the params. — [GDCN](https://arxiv.org/html/2311.04635)
- **Depth.**
  - DCN-v2: 2 cross layers was the tuned optimum; gains plateau after 2. — [DCN-V2](https://ar5iv.labs.arxiv.org/html/2008.13535)
  - GDCN: ungated cross nets decline after about 2–4 layers. — [GDCN](https://arxiv.org/html/2311.04635)
  - RankMixer runs only L=2 in production. — [RankMixer](https://arxiv.org/html/2507.15551)
- **Data-dependence of fancy modules.** DHEN's gain was −0.03% to −0.07% NE at 5B examples vs −0.18% to −0.27% at 25B, and self-attention needed lots of data to converge. — [DHEN](https://ar5iv.labs.arxiv.org/html/2203.11014)
- **Tuning matters more than model choice.** Retuning moved models by up to 5‰ logloss, larger than most inter-model gaps; regularization and dropout have a large effect; batch size about 10k. — [Zhu et al.](https://arxiv.org/html/2009.05794v6)

### Inferences
- **Expected gains on KuaiRand-1K.** Use multiple seeds (≥3) and report mean ± std before declaring any backbone change a win. Gains from swapping DCN-v2 for any public module are likely 0.001–0.005 GAUC; the upper end is INFNet's KuaiRand table, the lower end the BARS Criteo spread. With only 1,000 users, per-user GAUC is noisy and such gains may be within seed noise. Test-random is even smaller, which adds more noise.
- **Suggested ordering for this project**, roughly cheapest and highest-prior first:
  1. Train 1 epoch, or evaluate several times within epoch 1, and check whether the best checkpoint sits in epoch 1.
  2. Run a tuned-DNN baseline, MLP-only with the same embeddings, to measure what DCN-v2 actually adds.
  3. DCN-v2 ablations: 2 vs 3 layers, stacked vs parallel, low-rank r ≈ 64–128.
  4. A GDCN gate on the cross layers.
  5. FinalMLP / DualMLP with a user-feature-conditioned gate (a personalization gate).
  6. A small RankMixer: T = 8–16 tokens from semantic feature groups, D = 64–128, L = 2, per-token FFN, with the sequence summary as a token.
  7. Keep d = 16; if trying larger, use multi-embedding rather than a wider single embedding.
- None of the industrial 100M–15B results transfer as magnitudes. Only the architectural pattern transfers.

### Gaps
- I found no published seed-variance study for GAUC on KuaiRand-1K specifically; the project should measure it.
- Whether the one-epoch phenomenon appears on KuaiRand-1K (few users, item IDs present) is untested in the literature I found.
- Chinese practitioner sources (知乎 / company tech blogs) on what is deployed were not covered in this pass.
