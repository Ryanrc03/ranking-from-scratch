# User-behaviour sequence modules inside industrial ranking (精排) models

Research notes, compiled 2026-10-23. Scope: sequence modules used as plug-ins in front of a feature-interaction backbone
(MLP / DCN / RankMixer) and multi-task heads. Retrieval-only work is excluded except where a retrieval idea (GSU) runs
inside the ranker. Numbers are quoted with their dataset; offline AUC gains on different datasets are not comparable.

Common wiring pattern, stated once (the details per paper are in the sections below): every module here maps
`(behaviour sequence [B, L, d], target item [B, d])` to one or more **fixed-size user-interest vectors `[B, d']`** (or a
few tokens), which are **concatenated with the other feature embeddings and fed to the shared MLP/DCN mixer**, which then
feeds the task heads. The sequence module is therefore swappable as long as it keeps that output contract.

## 1. Target-attention family: DIN → DIEN → DSIN → BST → DMIN/DMR; what each adds, and where it was found not worth it

### Takeaway
Each generation changes the pooling over a short (≤ ~50–1000) behaviour sequence: DIN does target-conditioned weighted
sum pooling; DIEN adds a GRU with an auxiliary loss and an attention-gated GRU (interest evolution); DSIN splits the
sequence into sessions; BST/TransAct replace the RNN with a small Transformer. The reported online gains are large
relative lifts against weak baselines (DIEN +20.7% CTR). Later production work kept target attention but dropped the
recurrent parts because they cost too much. Only one data point in these sources compares architectures directly:
Pinterest found plain BST clearly worse than an early-fusion Transformer that also carries action types.

### Cited Findings
- **FuxiCTR model zoo groups these as "behavior sequence" models**: DIN (KDD'18, Alibaba), DIEN (AAAI'19, Alibaba), BST (DLP-KDD'19, Alibaba), DMIN (CIKM'20, Alibaba), DMR (AAAI'20, Alibaba), TransAct (KDD'23, Pinterest). A separate "long sequence" group holds SIM, ETA, SDIM, TWIN and MIRRN (KDD'25, Huawei). — [FuxiCTR GitHub](https://github.com/reczoo/FuxiCTR)
- **DIN** (Zhou et al., KDD 2018): a local activation unit scores each historical behaviour against the candidate ad and takes a weighted sum, giving one user-interest vector per candidate. That vector is concatenated with the user, ad and context embeddings and fed to an MLP. — [arXiv 1706.06978](https://arxiv.org/abs/1706.06978) (mechanism from the primary paper. I did not re-fetch its online numbers in this pass.)
- **DIEN** (AAAI 2019, arXiv Sept 2018) has an *interest extractor layer* that captures temporal interests from the behaviour sequence, with an *auxiliary loss to supervise interest extracting at each step*. An *interest evolving layer* then embeds attention into the sequential structure to model how interest evolves relative to the target item. The abstract reports **+20.7% CTR online** in Taobao display advertising. The baseline is not named in the abstract. — [arXiv 1809.03672](https://arxiv.org/abs/1809.03672)
- **DIEN is expensive to serve**: in the SIM paper's serving test, DIEN's maximum throughput was **200** (QPS), so it appears as a single point in their latency figure. SIM truncates behaviour length to 1,000 for both MIMN and DIEN. — [SIM, arXiv 2006.05639v2](https://arxiv.org/html/2006.05639v2)
- **DSIN** (IJCAI 2019) splits behaviours into sessions by occurrence time. It uses self-attention with bias encoding inside each session, a Bi-LSTM across sessions to model how interests evolve and interact, and a local activation unit to weigh session interests against the target item. The abstract gives no numbers. — [arXiv 1905.06482](https://arxiv.org/abs/1905.06482). A secondary summary says it uses a 30-minute gap as the session boundary and observes that behaviours are homogeneous within a session and heterogeneous across sessions. — [search summary of 1905.06482](https://arxiv.org/pdf/1905.06482.pdf)
- **BST** (Alibaba, arXiv May 2019) uses a Transformer to capture sequential signals in behaviour sequences, in contrast to Embedding&MLP models that ignore order. It reports "significant improvements in online CTR" at Taobao over two baselines, with no numbers in the abstract. — [arXiv 1905.06874](https://arxiv.org/abs/1905.06874)
- **TransAct** (Pinterest, KDD 2023) is the most detailed public "Transformer sequence module in a production ranker":
  - Input is the 100 most recent actions. Each action carries a timestamp, an action-type embedding (click / repin / hide) and a 32-d PinSage content embedding.
  - **Early fusion**: the candidate's embedding is concatenated to *every* action token. This beat appending the candidate as an extra token and beat no fusion.
  - The encoder is 2 layers, 1 head, d = 32. **Positional encoding was dropped because it showed no significant gain.**
  - Output is the first K tokens (the most recent actions) concatenated with a max-pool over the whole sequence, flattened.
  - The ranker is a Wide&Deep / DCN-v2 pointwise multi-task model (Pinnability) that takes this output with batch PinnerFormer embeddings and static features.
  - Offline HIT@3/repin is +9.40% and hide is −14.86%. The best baseline, **BST over positive actions only**, got +7.34% repin and −1.12% hide.
  - Online repin is +11.0%, hide −10.0%, time spent +2.0%.
  - — [alphaXiv overview of 2306.00248](https://alphaxiv.org/overview/2306.00248v1); [arXiv 2306.00248](https://arxiv.org/pdf/2306.00248)
- **TransAct cost**: computational complexity rose about 65×, which forced a move from CPU to GPU serving. The team used kernel fusion, CUDA Graphs and DRAM/SSD caching. The model is retrained twice a week because engagement decays without retraining. — [alphaXiv overview](https://alphaxiv.org/overview/2306.00248v1)
- **Benchmark caution**: BARS / FuxiCTR re-ran 24 CTR models with heavy tuning (more than 7,000 experiments, more than 12,000 GPU hours). Many deep models land closer together than the literature suggests. — [BARS, arXiv 2205.09626](https://arxiv.org/pdf/2205.09626)

### Inferences
- For a small project, DIN-style target attention is the strongest choice per unit of effort. DIEN's GRU + AUGRU caps throughput and its gain is mostly reported against older baselines. The cheap upgrades that later production work actually kept are TransAct's action-type embeddings, early fusion and the "recent-K + pooled" readout.
- TransAct dropped positional encoding, and TWIN / TWIN-V2 / HSTU put recency in as time buckets or bias terms (Q2, Q3). That suggests **time-since-action** matters more than ordinal position.

### Gaps
- I did not verify the DMIN and DMR numbers or mechanism beyond the FuxiCTR listing.
- I found no head-to-head DIN vs DIEN vs BST comparison on a short-video dataset in this pass. The BARS KuaiVideo leaderboard was not reached. A third-party page shows "KuaiVideo BARS-tuned AUC 72.8" without the model name ([wizwand](https://www.wizwand.com/dataset/kuaivideo)), so that number is unusable.

## 2. Long-sequence retrieval family: SIM, ETA, SDIM, TWIN, TWIN-V2 (plus ByteDance end-to-end LONGER)

### Takeaway
Sequences grow from about 10^3 (MIMN/DIEN truncation) to 5.4×10^4 (SIM) to 10^4–10^5 (TWIN) to the whole life cycle,
compressed about 10× by clustering (TWIN-V2). The central problem moves along with it:
- SIM: the cost of attention over long sequences, solved with a cheap search stage (GSU) before exact attention (ESU).
- ETA / SDIM: the GSU is not end-to-end, so they use hashing.
- TWIN: the GSU and ESU disagree about relevance, so TWIN makes the GSU use the same target attention.
- TWIN-V2: TWIN still only covers a few months.

Gains are small in AUC (+0.1–0.3%) but significant online (watch time +0.7% to +6%). Every method relies on serving
tricks: offline indexes, cached projections, nearline refresh.

### Cited Findings
- **SIM** (Alibaba, CIKM 2020):
  - Handles sequences up to **54,000** behaviours, 54× MIMN.
  - Two stages. The GSU uses *hard search* (same category as the candidate) or *soft search* (embedding MIPS). The ESU runs multi-head target attention over the top-K, and its output U_lt goes into the MLP with the other features.
  - Soft search was only slightly better offline (industrial AUC 0.6625 vs 0.6604; DIEN 0.6452, MIMN 0.6541), and the two returned very similar top-K. Hard search covers about 75% of what soft search retrieves. **Hard search was deployed.**
  - The hard-search index is a User Behavior Tree (user → category → items) of up to **22 TB**, rebuilt daily.
  - Adds about **+5 ms** latency vs MIMN, within a 30 ms budget.
  - Online vs MIMN (Jan 7 – Feb 7, 2020): **CTR +7.1%, RPM +4.4%**.
  - Public datasets, AUC: Taobao DIN 0.9214 → SIM (soft) 0.9416 → with time info 0.9501. Amazon DIN 0.7276 → SIM 0.7510.
  - — [arXiv 2006.05639v2](https://arxiv.org/html/2006.05639v2)
- **ETA** (Alibaba, DLP-KDD'22): computes SimHash binary signatures for each behaviour and the target, ranks behaviours by Hamming distance and keeps the top-K before target attention. This makes retrieval part of the end-to-end model. A secondary source says that even with only m = 4 bits it beats hard SIM by about 0.5% AUC on Taobao. — [arXiv 2108.04468](https://arxiv.org/pdf/2108.04468); [mlfrontiers summary](https://mlfrontiers.substack.com/p/target-attention-is-all-you-need)
- **SDIM** (Meituan, CIKM'22) has no explicit top-K step. It hashes the target and the behaviours and aggregates the behaviours that collide with the target, avoiding the information loss of retrieval. It reports beating SIM by 1.62%, UBR4CTR by 1.02% and ETA by 1.01%, and running **5× faster than DIN** on long Taobao sequences. A secondary source reports 11.4× on the industrial dataset. — [arXiv 2205.10249](https://arxiv.org/pdf/2205.10249). A later Meituan Waimai paper's own experiments put SDIM above hard SIM but only *comparable* to soft SIM. — [CoFARS, arXiv 2403.12566](https://arxiv.org/pdf/2403.12566)
- **TWIN** (Kuaishou, KDD'23), the consistency problem: in a conventional two-stage model the GSU and ESU use different relevance metrics. **Only 40 of SIM-hard's top-100 matched the true top-100 under target attention.**
  - The fix is the *Consistency-Preserved GSU*: the same target-attention relevance as the ESU, shared parameters, trained end to end. TWIN recovers **94 of the true top-100**.
  - The GSU scores about 10^4 behaviours (dataset cap 10^5), and the top-100 go to the ESU.
  - To make target attention affordable, behaviour features are split. Inherent video features are linearly projected once and cached. User-item cross features (for example play time) are each compressed to a scalar attention bias.
  - An offline projector refreshes cached projections of about 8 billion videos every 15 minutes, cutting the projection bottleneck by 99.3%.
  - Offline (46.2B samples), AUC / GAUC:

    | Model | AUC | GAUC |
    |---|---|---|
    | DIN | 0.7873 | 0.7191 |
    | ETA | 0.7910 | 0.7243 |
    | SDIM | 0.7919 | 0.7267 |
    | SIM-soft | 0.7939 | 0.7299 |
    | TWIN | 0.7962 | 0.7336 |

    The authors say about 0.05% is already meaningful at this scale. Gaps widen as behaviour length grows.
  - Online watch time vs SIM-hard: **+4.9% / +3.7% / +6.2%** on three tabs. Vs SIM-soft: +2.8% / +1.4% / +2.7%. 0.1% watch time is significant at Kuaishou.
  - — [arXiv 2302.02352v2](https://arxiv.org/html/2302.02352v2)
- **TWIN-V2** (Kuaishou, CIKM 2024):
  - Problem: TWIN's inputs cover only about 3–4 months. TWIN-V2 covers the whole life cycle (capped at 10^5).
  - Offline, hierarchical clustering groups items, first by playing-completion group (M = 5) and then by embedding, into clusters capped at γ = 20 (average about 10). This compresses the sequence to about 10% of its length (90% storage reduction).
  - Each cluster becomes a "virtual item": numeric features are averaged, and categorical features come from the item nearest the centroid.
  - The GSU sees about 10^4 clusters and the ESU the top-100. *Cluster-aware target attention* corrects for cluster size.
  - Clustering is rebuilt every 2 weeks, the projector refreshes every 15 min, and a nearline trainer uses an 8-minute window.
  - Offline: AUC 0.7975 / GAUC 0.7360, vs TWIN 0.7962 / 0.7336. The GAUC gain is larger and grows for more active users.
  - Online vs TWIN: watch time +0.67% / +0.80% / +0.73%, diversity +0.26% / +0.74% / +0.01%.
  - Output: 4 heads concatenated and projected by W^o into a long-term interest vector that goes into the CTR model.
  - — [arXiv 2407.16357v2](https://arxiv.org/html/2407.16357v2)
- **ByteDance LONGER** (RecSys 2025) is the end-to-end alternative to two-stage retrieval: a Transformer over L ≈ 2,000 (up to 10k) behaviours.
  - *Global tokens* (target item, UID, learnable CLS, compressed features) get full attention.
  - *Token merge* (groups of K = 4–8, with a small InnerTransformer per group) cuts about 50% of FLOPs.
  - *Hybrid attention*: the query is the global tokens plus the most recent k = 100 behaviours. The first layer is cross-causal attention, followed by self-attention layers.
  - Serving reuses the user-sequence KV cache across candidates, which cuts throughput degradation from −40% to −6.8%.
  - Offline (Douyin Ads CVR, 5.2B samples): AUC 0.85290, vs base 0.83968 (+1.57%), vanilla Transformer 0.85111, and below that TWIN, DIN, HSTU and SumPooling.
  - Online: Douyin Ads ADSS +1.06% to +2.10%; e-commerce Order/U +4.6% to +7.9%. Scaling is power law in length, parameters and FLOPs.
  - — [arXiv 2505.04421v2](https://arxiv.org/html/2505.04421v2)
- **Douyin follow-up** "Make It Long, Keep It Fast" (arXiv 2511.06077) uses stacked *target-to-history cross attention* (linear in L) for 10k histories, at full traffic on Douyin. HyFormer argues that LONGER-style "compress sequence, then mix with dense features via RankMixer" is a decoupled pipeline and fuses the two. — [arXiv 2511.06077](https://arxiv.org/html/2511.06077v1); [search summary](https://machinelearningatscale.substack.com/p/recsys-part-3-longer-scaling-up-long)

### Inferences
- In industry the long-sequence module is an *additional* user-interest vector next to the short-term one, not a replacement (see Q5). For KuaiRand-1K, where histories are short and the log covers about a month, the GSU/ESU machinery is mostly irrelevant. The transferable ideas are TWIN's split between "inherent features projected and cached" and "cross features as a scalar bias", and "same scorer in both stages".
- The TWIN table gives a calibrated sense of scale: DIN → TWIN on Kuaishou is only +0.009 AUC / +0.015 GAUC, and that comes from going from about 10^2 to about 10^4 behaviours. Gains of +0.00x GAUC from sequence modules are normal.

### Gaps
- I did not verify the Meituan or Alibaba follow-ups beyond SDIM, ETA and CoFARS (for example DGIN 2311.10764, MIRRN, MUSE 2512.07216). They appeared in search results but were not read.
- The ETA "+0.5% AUC over hard SIM" figure comes from a secondary blog, not the paper.

## 3. Generative / Transformer-as-backbone: HSTU, OneRec; public results and reproduction issues

### Takeaway
HSTU replaces the "DLRM + sequence module" split altogether. Items and actions are interleaved into one sequence,
target-aware ranking is done by a causal transducer with multi-task heads at item positions, and dense counter features
are dropped. It reports large gains at Meta (+12.4% online, ranking E-task), but its gains depend on scale and on
dropping DLRM features. OneRec (Kuaishou) goes further, to an end-to-end generator, with modest stay-time gains and
cold-start regressions. For a ranking-module project, HSTU is best treated as "one more sequence encoder whose output
at the candidate position is the interest vector". The literature I found offers little on reproduction, but there is
a documented convergence issue on KuaiRand.

### Cited Findings
- **HSTU** (Zhai et al., Meta, ICML 2024):
  - *Ranking formulation*: items and actions are interleaved (Φ0, a0, Φ1, a1, …). The model predicts the action at each item position, and a small network turns item-position outputs into multi-task predictions. This gives target-aware cross-attention over all engagements in one pass.
  - *Attention*: **pointwise aggregated attention with no softmax** (layer norm after pooling). The rationale is that the count of related past interactions encodes preference intensity, which softmax normalises away, and that softmax handles non-stationary vocabularies poorly. On synthetic data this beat softmax by up to 44.7% HR@10.
  - *Position and time*: a relative attention bias over both, using bucketised time gaps.
  - *Features*: dense counter and ratio features are **dropped**. Slowly changing categorical features are compressed and merged into the sequence. DLRMs given only the GR feature set got worse.
  - — [arXiv 2402.17152v3](https://arxiv.org/html/2402.17152v3)
- **HSTU results**:
  - Ranking NE: 0.4982 → 0.4845 (E-task) and 0.7842 → 0.7645 (C-task) vs DLRM. Online **+12.4% / +4.4%**.
  - Retrieval, online: +6.2% / +5.0% as an added source.
  - Public data, HR@10 vs SASRec: ML-1M .2853 → .3097 (HSTU) / .3294 (HSTU-large). ML-20M .2906 → .3252 / .3567. Books .0292 → .0404 / .0469. The "up to 65.8% NDCG" headline is Books, HSTU-large.
  - Kernels are 5.3–15.2× faster than FlashAttention2 Transformers at length 8,192. The deployed model has 1.5T parameters, and quality scales as a power law in compute.
  - — [arXiv 2402.17152](https://arxiv.org/abs/2402.17152); [HTML v3](https://arxiv.org/html/2402.17152v3)
- **HSTU serving and training tricks**:
  - **M-FALCON** scores b_m candidates in one pass by masking, so candidates don't attend to each other, and reuses the encoder KV cache. A model 285× more complex served at 1.5× / 3× the QPS of the DLRM for 1,024 / 16,384 candidates.
  - **Stochastic Length** sub-samples long histories during training: about 80% sparsity at α = 1.6, length 4,096, with NE loss ≤ 0.002.
  - — [arXiv 2402.17152v3](https://arxiv.org/html/2402.17152v3)
- **HSTU on KuaiRand reproduction**: NVIDIA's RecSys Examples (HSTU implementation) release notes list a v25.05 fix for **"convergence issues on the KuaiRand dataset"**. Cause and size are not described. — [science.ecosyste.ms entry (search summary)](https://science.ecosyste.ms/projects/17147). The TurboGR paper (May 2026) benchmarks SASRec, HSTU and FuXi on **KuaiRand-27K**. I did not read its stability findings. — [arXiv 2605.13433](https://arxiv.org/pdf/2605.13433)
- **OneRec** (Kuaishou technical report, June 2025): end-to-end generative recommendation replacing the cascade, tested on 5% of traffic for one week.
  - With reward-model selection: App Stay Time **+0.54% (Kuaishou) / +1.24% (Lite)**, LT7 +0.05% / +0.08%.
  - The pure generative version roughly matched the cascade.
  - Local Life: GMV +21.01%.
  - — [arXiv 2506.13695](https://arxiv.org/pdf/2506.13695) (numbers via search summary)
- **OneRec-V2** (Aug 2025, 1B parameters): stay time +0.467% / +0.741%, but **cold-start video views fell 44.7% / 36.7%**. — [arXiv 2508.20900](https://arxiv.org/pdf/2508.20900) (via search summary)

### Inferences
- Plugged into this project's "sequence module → backbone → heads" frame, HSTU-as-module means: encode the interleaved (item, action) history causally, read the hidden state at the candidate's position, and concatenate it as the interest vector. But HSTU's reported gains come with removing DLRM features and very large scale. On KuaiRand-1K (about 1,000 users) neither condition holds, which is consistent with the project's earlier observation that HSTU was unstable there.
- OneRec is not a ranking module. It replaces the cascade, and its online gains (+0.5–1.2% stay time) are of the same order as TWIN-V2's increment over TWIN.

### Gaps
- I found no independent public reproduction of HSTU's public-dataset gains against a well-tuned SASRec in this pass. The Synerise "BaseModel vs HSTU" post redirected and was not read.
- I could not get the specific HSTU KuaiRand convergence-bug description from the NVIDIA repo itself.

## 4. Short-term "session state" vs long-term interest matching; real-time signals; within-request evaluation

### Takeaway
Industry separates short-term (real-time, about 50–100 recent actions) from long-term (lifelong, retrieved) sequences.
Where the two have been ablated, the **short-term / real-time module matters more**: at Pinterest, removing TransAct
costs 3.5× more than removing the long-term PinnerFormer embedding. But I found **no paper that decomposes a
sequence module's gain into "user-state" vs "target matching"**, and none that evaluates sequence modules with
per-request (within-impression-list) GAUC. Papers report AUC, per-user GAUC and UAUC. This project's finding (DIN over
the last 10 exposures: per-user GAUC +0.008, per-request GAUC ≈ 0) fills a real gap in the literature.

### Cited Findings
- **Pinterest TransAct, realtime vs batch**: removing the realtime TransAct module costs −8.59% HIT@3/repin and +17.45% hide. Removing the long-term batch PinnerFormer embedding costs only −2.46% repin and +3.61% hide. — [alphaXiv overview of 2306.00248](https://alphaxiv.org/overview/2306.00248v1)
- **TransAct "random time window mask"**: during training, actions in a random 0–24 h window before the request are masked. The goal is to counter the "rabbit-hole" effect, where the most recent actions dominate, and force the model to learn broader interests. This explicitly acknowledges that very recent actions carry a strong but narrow signal. — [alphaXiv overview](https://alphaxiv.org/overview/2306.00248v1)
- **DSIN**: behaviours are homogeneous within a session and heterogeneous across sessions, which motivates modelling within-session state separately. — [arXiv 1905.06482](https://arxiv.org/abs/1905.06482)
- **"Time Matters"** (arXiv Nov 2025) argues that CTR models blend interest across all time and miss what the user wants *at the prediction moment*. It proposes a time-aware long- and short-term model with periodic and time-point patterns. — [arXiv 2511.06213](https://arxiv.org/html/2511.06213v1)
- **GLSM** (arXiv 2306.10028) has three parts: a long-term multi-interest graph, a short-term multi-scenario sequence model, and adaptive fusion. Online it reports CTR +4.9% and GMV +4.3%. — [arXiv 2306.10028](https://ar5iv.labs.arxiv.org/html/2306.10028)
- **Real-time context as features (Kuaishou)**: landing-page / return-to-go work adds same-day consumption statistics and same-day app-entry counts as real-time state features alongside historical aggregates. — [arXiv 2606.27865](https://arxiv.org/pdf/2606.27865) (search summary). Session-end prediction is reported to depend mostly on short-term behavioural changes. — [search summary, kassak17](https://www2.fiit.stuba.sk/~bielik/courses/projects/kassak17.html)
- **Metrics in use**:
  - GAUC is per-user AUC weighted by impressions, described as tracking online performance better than global AUC. — [arXiv 2506.12756](https://arxiv.org/pdf/2506.12756); [arXiv 2606.27058](https://arxiv.org/pdf/2606.27058)
  - Kuaishou ranking papers report AUC, UAUC and GAUC side by side, and gains differ across them. — [LiveForesighter, arXiv 2502.06557](https://arxiv.org/pdf/2502.06557)
  - TWIN-V2 notes that its GAUC gain exceeds its AUC gain and grows with user activity. — [arXiv 2407.16357v2](https://arxiv.org/html/2407.16357v2)
  - I found no source that defines a "request-level AUC" for evaluating sequence modules ([search summary](https://arxiv.org/pdf/2506.12756)).

### Inferences
- **Mechanism behind this project's result.** Per-user GAUC compares candidates across many requests and sessions of the same user over the test week. A short-term sequence that encodes "how engaged the user is right now" shifts all candidates in a request up or down together. That improves ranking *across requests within a user* (per-user GAUC up). It cannot change the order *within a request*, because every candidate in a request shares the same state, so per-request GAUC stays flat. Industrial results like Pinterest's "the realtime module matters most" are measured with global or per-user metrics, so they probably mix the same state effect with true target matching. Nobody in the sources separates the two.
- **Recommended protocol** for this project: always report per-user GAUC, per-request GAUC and LogLoss. Run two diagnostics:
  - a "state-only" control: target-independent pooling of the recent sequence, such as mean-pool or recent-engagement counts.
  - a "shuffled-target" control.
  These test whether a DIN-style module adds anything beyond the state signal. If state-only matches DIN on per-user GAUC, the attention is not doing target matching.
- **Practical consequence.** Short-term state is better modelled as cheap user-side real-time features (recent click rate, recent watch-ratio, session depth, time since session start) feeding the backbone and the calibration / multi-task heads. Target attention is then reserved for longer and more diverse histories, where matching can show up within a request.

### Gaps
- I found no paper that evaluates sequence modules with within-request / per-impression-list GAUC, or that separates user-state from target-matching gains. Either this is genuinely absent from the literature, or it is outside what this search covered.
- I did not read the "Time Matters" and GLSM experimental tables, so their offline numbers are unknown.

## 5. How industrial systems combine multiple sequences (short real-time + long lifelong + action types)

### Takeaway
The standard layout is **parallel modules whose outputs are concatenated into a shared mixer**:
- a short real-time sequence (about 50–100 actions) encoded with target attention or a small Transformer;
- a long or lifelong sequence handled by GSU/ESU retrieval (SIM/TWIN), clustering (TWIN-V2) or an end-to-end compressed Transformer (LONGER);
- user, item and context features.

Action types enter in one of three ways: as a per-token embedding (TransAct, HSTU interleaving), as scalar attention
biases from cross features (TWIN), or as separate per-feedback sequences that interact (DFN: click / unclick /
dislike). Recent work (2025–26) moves toward one backbone that mixes sequence tokens and dense-feature tokens.

### Cited Findings
- **Kuaishou TWIN ranker**: a shared upper network (stacked ReLU layers) acts as a mixer over three concatenated module outputs:
  1. TWIN long-term interest (CP-GSU + ESU);
  2. short-term behaviour modelling over the 50 most recent behaviours;
  3. "other task modelings": user attributes (gender, age, occupation, location) and video and context features (duration, topic, popularity, quality, timestamp, page position).
  - — [arXiv 2302.02352v2](https://arxiv.org/html/2302.02352v2)
- **TWIN vs TWIN-V2 coexist**: TWIN covers recent months and TWIN-V2 the whole life cycle, described as complementary. Inside the sequence, play-completion feeds the clustering, and user-item cross features (watch time and similar) become attention biases. — [arXiv 2407.16357v2](https://arxiv.org/html/2407.16357v2); [arXiv 2302.02352v2](https://arxiv.org/html/2302.02352v2)
- **Pinterest realtime-batch hybrid**: TransAct (realtime, 100 actions with click / repin / hide type embeddings), the PinnerFormer long-term user embedding computed in batch, and static features all go into a DCN-v2 multi-task ranker. Real-time features flow through Flink into Rockstore. — [alphaXiv overview of 2306.00248](https://alphaxiv.org/overview/2306.00248v1); [arXiv 2306.00248](https://arxiv.org/abs/2306.00248v1)
- **SIM** feeds the long-term interest vector U_lt into the MLP together with the other features. The paper does not describe how the short-term module is wired. — [arXiv 2006.05639v2](https://arxiv.org/html/2006.05639v2)
- **DFN** (WeChat Top Stories, IJCAI 2020) has three sequences: click, unclick (impressed but not clicked) and dislike. Each is encoded separately with a Transformer. The click and dislike sequences then attend over the noisy unclick sequence to extract useful negative signal ("internal" and "external" feedback interaction). Official code is TF 1.13 at qqxiaochongqq/DFN. — [IJCAI 2020 proceedings](https://www.ijcai.org/proceedings/2020/349); [search summary of the patent](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11893071)
- **Mixed-polarity sequences** (arXiv June 2026): interleave implicit negatives (skips, scroll-pasts) with positives in time order under the same length budget. *Target-Aware Polarity Fusion* is a target-conditioned gate. A simple polarity-bias embedding already gives most of the gain: +1.9% to +9.6% relative AUC across five backbones on three public benchmarks. A search summary says it uses DIN and Transformer baselines on a KuaiRand temporal split with sequence length 100 and d = 64. — [arXiv 2606.15252](https://arxiv.org/abs/2606.15252)
- **HSTU** puts action types in the sequence itself by interleaving item and action tokens. — [arXiv 2402.17152v3](https://arxiv.org/html/2402.17152v3)
- **ByteDance LONGER**: global tokens (target, UID, CLS, compressed features) plus the recent-k = 100 behaviours as queries over the long sequence. That is, short-term recency is used as the *query* into long-term history rather than as a separate tower. — [arXiv 2505.04421v2](https://arxiv.org/html/2505.04421v2)
- **Trend to unified backbones**: HyFormer argues that "compress sequences (LONGER) → fuse with dense features (RankMixer)" is a decoupled pipeline, and proposes one hybrid backbone. — [search summary](https://machinelearningatscale.substack.com/p/recsys-part-3-longer-scaling-up-long)

### Inferences
- A clean module interface for this project: `SeqModule(history_tokens, action_types, timestamps, target) → [B, n_out, d]`, flattened and concatenated into the backbone input. Swappable implementations would be:
  - mean-pool (state-only control)
  - DIN
  - DIN plus action-type and time-gap embeddings
  - a TransAct-style 2-layer Transformer with early fusion
  - an HSTU-style causal encoder
- Separate sequences per action type (click / long-view / like / skip) or one interleaved sequence with type embeddings are both production-proven. On KuaiRand, which logs 12 feedback signals, the cheaper single interleaved sequence with type and polarity embedding is the natural first try.

### Gaps
- I found no published Kuaishou paper giving the full multi-sequence and multi-task layout of the current main ranker beyond the TWIN description. In particular, how many action-type sequences there are and how they enter MMoE/PLE heads remain unpublished.
- I did not get exact LONGER and RankMixer wiring from the LONGER paper itself; it says only that the output is "used for downstream prediction".

## 6. Open-source implementations and results on KuaiRand / KuaiRec

### Takeaway
FuxiCTR has the broadest plug-in coverage (DIN, DIEN, BST, DMIN, DMR, TransAct, SIM, ETA, SDIM, TWIN, MIRRN). HSTU has
an official Meta repo and an NVIDIA implementation, which had a KuaiRand convergence fix. I found **no standard
published leaderboard of DIN / SIM / TWIN-style CTR sequence modules on KuaiRand-1K, 27K or Pure with GAUC**. KuaiRand
appears mostly in generative / sequential-recommendation benchmarks (HSTU / SASRec / FuXi) and in 2026 negative-signal
papers.

### Cited Findings
- **FuxiCTR model zoo**:
  - "Behavior sequence" group: DIN, DIEN, BST, DMIN, DMR, TransAct.
  - "Long sequence" group: SIM (CIKM'20), ETA (DLP-KDD'22), SDIM (CIKM'22), TWIN (KDD'23), MIRRN (KDD'25).
  - The repo page names no KuaiVideo, MicroVideo or Taobao benchmark directly.
  - — [GitHub reczoo/FuxiCTR](https://github.com/reczoo/FuxiCTR)
- **BARS** (SIGIR 2022) CTR tables cover Criteo_x4, Avazu_x4 and KKBox_x1 in the paper. KuaiVideo entries exist on third-party leaderboards without clear model attribution. — [arXiv 2205.09626](https://arxiv.org/pdf/2205.09626); [wizwand KuaiVideo](https://www.wizwand.com/dataset/kuaivideo)
- **HSTU code**: the paper links a Facebook Research GitHub repo (generative-recommenders). — [arXiv 2402.17152](https://arxiv.org/abs/2402.17152). NVIDIA's RecSys Examples HSTU had a KuaiRand convergence fix in v25.05. — [science.ecosyste.ms](https://science.ecosyste.ms/projects/17147)
- **DFN official code**: TF 1.13, with separate click / unclick / dislike sequence fields. — [search summary, GitHub qqxiaochongqq/DFN](https://backiee.wasmer.app/https_github_com/qqxiaochongqq/DFN)
- **KuaiRand dataset paper** (CIKM 2022): random exposures inserted into the feed, 12 feedback signals, and explicitly proposed for long-sequence modelling and multi-task learning. — [arXiv 2208.08696](https://arxiv.org/pdf/2208.08696)
- **KuaiRand-27K is used for scaling benchmarks** of SASRec / HSTU / FuXi (TurboGR, May 2026). — [arXiv 2605.13433](https://arxiv.org/pdf/2605.13433)
- **KuaiRand with DIN / Transformer baselines** (mixed-polarity sequences, June 2026): temporal split, sequence length 100, d = 64, metric AUC. — [arXiv 2606.15252](https://arxiv.org/abs/2606.15252) (KuaiRand use per search snippet; the abstract does not name the datasets)

### Inferences
- With no community leaderboard, this project's KuaiRand-1K results for DIN and its variants, reported with per-user and per-request GAUC on test and test-random, would be original, citable material, not a reproduction. Using FuxiCTR's DIN / TransAct / SDIM implementations as references (not dependencies) keeps the comparison credible.

### Gaps
- I did not check RecBole or torch-rechub coverage in this pass. RecBole is known to focus on sequential recommendation (SASRec etc.) and torch-rechub on ranking and multi-task models, but neither was verified here.
- I found no published KuaiRand-1K or KuaiRec number for DIN, SIM or TWIN with GAUC. The numbers in arXiv 2606.15252 were not extracted.
