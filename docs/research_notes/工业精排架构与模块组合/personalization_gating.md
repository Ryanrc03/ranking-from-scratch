# Personalization gating modules in industrial ranking: LHUC and its descendants

Scope: LHUC (speech) → Kuaishou PPNet / PEPNet / POSO, plus related multi-domain and dynamic-parameter modules (STAR, AdaSparse, M2M, APG, CAN, FiBiNET/SENet, MaskNet, AdaF²M², HoME feature-gates), how they combine with MMoE/PLE and sequence modules, open-source code, public-data evidence (including KuaiRand), and relevance to our KuaiRand-1K setup.
Researched 2026-10-23. Primary sources: the arXiv papers themselves. I read the LHUC, POSO and Shusen Wang PDFs as extracted full text, and the PEPNet, HoME and Scenario-Wise Rec arXiv HTML through a fetch-and-summarise tool. For the other papers I used abstracts and search snippets, and say so where it matters.

---

## Q1. Original LHUC formulation: h' = 2·sigmoid(r) ⊙ h, why the factor 2, initialization

### Takeaway
LHUC re-scales each hidden unit's output by a learned, speaker-specific amplitude ξ(r). The usual choice is ξ(r) = 2·sigmoid(r), which bounds the amplitude to (0, 2) around a neutral value of 1. That bound limits how much the adaptation can change the network, which protects it when adaptation targets are noisy. The same paper reports that under joint (SAT) training, unconstrained re-parametrisations (identity, ReLU, exp) beat 2·sigmoid, because the bounded form also squashes gradients.

### Cited Findings
- Paper: "Learning Hidden Unit Contributions for Unsupervised Acoustic Model Adaptation", Swietojanski, Li, Renals, IEEE/ACM TASLP vol. 24 no. 8, 2016 (arXiv 1601.02828; the earlier conference version is Swietojanski & Renals, SLT 2014, the paper's ref [13]). — [arXiv](https://arxiv.org/abs/1601.02828)
- Formulation (eq. 3): h^l_{j,s} = ξ(r^l_{j,s}) ∘ φ(w^l_j·x + b^l_j). Here r^l_{j,s} ∈ ℝ is a per-speaker, per-hidden-unit parameter and ξ: ℝ→ℝ⁺ is "typically a sigmoid with range (0, 2) [13], but an identity function could be used". — [arXiv PDF](https://arxiv.org/pdf/1601.02828)
- Stated rationale for the bound: "ξ constrains the range of the hidden unit amplitude scaling … hence directly affecting the adaptation transform capacity – this may be desirable when adapting with potentially noisy unsupervised targets." — [arXiv PDF](https://arxiv.org/pdf/1601.02828)
- Interpretation in the paper: LHUC "linearly re-combines hidden units in a speaker- or environment-dependent manner". The speaker-independent hidden units act as basis functions, and LHUC learns speaker-specific amplitudes over them. — [arXiv](https://arxiv.org/abs/1601.02828)
- Parametrisation ablation: for test-only adaptation the choice of ξ changed WER by only ~0.1% absolute. For SAT-LHUC (LHUC parameters trained jointly with the network), identity, max(0, r) and exp(r) were similar, and all were better than 2/(1+exp(−r)): "as for full training the last approach constrains the range of back-propagated gradients". The rest of the paper uses ξ(r) = exp(r). — [arXiv PDF](https://arxiv.org/pdf/1601.02828)
- Data efficiency and robustness: gains appear with "as little as 10s" of unsupervised adaptation data per speaker. Adaptation "does not overfit when adapting with more iterations", so KL regularisation is not needed (it usually is when whole weight layers are adapted). One sweep over the adaptation data is enough. — [arXiv PDF](https://arxiv.org/pdf/1601.02828)
- Results: 5–23% relative WER reduction across TED, Switchboard, AMI and Aurora4 (270 test speakers). SAT-LHUC gave a further 2–6% relative over test-only LHUC on TED. — [arXiv](https://arxiv.org/abs/1601.02828); [arXiv PDF](https://arxiv.org/pdf/1601.02828)
- SAT-LHUC trains speaker-specific amplitudes for each training speaker plus one shared "average" transform. About 50–60% of data is routed to the speaker-independent transform; the authors call this "a good task-independent setting". — [arXiv PDF](https://arxiv.org/pdf/1601.02828)
- A later Bayesian LHUC (BLHUC, ICASSP 2019) was motivated by deterministic LHUC parameters overfitting with very limited adaptation data. — [SigPort BLHUC](https://sigport.org/documents/blhuc-bayesian-learning-hidden-unit-contributions-deep-neural-network-speaker-adaptation)

### Inferences
- Why the factor 2: with 2·sigmoid, r = 0 gives amplitude exactly 1 (identity), and the range (0, 2) is symmetric in the sense that a unit can be switched off (→0) or at most doubled. Plain sigmoid would start every unit at 0.5 and could only shrink it. This is the standard reading, and PEPNet says the same (Q3). The LHUC paper itself justifies the bound, not the specific constant.
- Initialization: the extracted text does not state the initial r explicitly. r = 0 is the natural choice because it reproduces the speaker-independent model for both 2·sigmoid and exp. For a recsys gate network, the equivalent is to initialise the last gate layer with zero (or small) weights and bias so that the gate ≈ 1 at step 0.
- Recsys PPNet/PEPNet training is closer to SAT-LHUC (joint training) than to test-only LHUC. The LHUC finding that 2·sigmoid limits gradients under joint training is worth checking as an ablation (2·sigmoid vs exp / 1+tanh) in our implementation.

### Gaps
- I could not confirm the exact initialization of r from the extracted text (equations were partly garbled).

---

## Q2. Kuaishou PPNet (Parameter Personalized Net): structure, gate inputs, stop-gradient, placement; the "2019 production" claim

### Takeaway
The only formal public description of PPNet is as a component of PEPNet (KDD 2023). Each task tower's DNN hidden layer l is multiplied element-wise by a gate δ^(l) = GateNU(user/item/author ID embeddings ⊕ stop_grad(main-network representation)). The stop-gradient keeps the gate's inputs from being reshaped by the gate loss. An industry write-up calls LHUC "also known as PPNet" and says it costs significantly more compute. I found no primary source for the commonly repeated claim that PPNet went into production at Kuaishou in 2019.

### Cited Findings
- PPNet inputs: O_prior = E(F_u) ⊕ E(F_i) ⊕ E(F_a) (user, item and author feature embeddings, e.g. IDs). Gate: δ_task = GateNU_pp(O_prior ⊕ ⊘(O_ep)), where ⊘ is stop-gradient and O_ep is the EPNet-personalised embedding. — [PEPNet arXiv HTML v3](https://arxiv.org/html/2302.01115v3)
- Placement: the gate is applied to the hidden units of every DNN layer in each task tower: O_pp^(l) = δ_task^(l) ⊗ H^(l), H^(l+1) = f(O_pp^(l) W^(l) + b^(l)), l = 1…L. The gate output is split per layer, and per task (one δ per tower). — [PEPNet arXiv HTML v3](https://arxiv.org/html/2302.01115v3)
- Why stop-gradient: so that PPNet does not modify the embeddings that EPNet updates. Ablation (their Fig. 5d) compares no extra input, extra input with stop-gradient, and extra input with backprop. The paper says "adding input and removing backpropagation" works best, but reports no numbers in the text. — [PEPNet arXiv HTML v3](https://arxiv.org/html/2302.01115v3)
- PEPNet describes PPNet as using personalized user/item information "to generate gates and executes personalized modification on DNN parameters to balance targets with different sparsity for different users in multiple tasks". — [PEPNet arXiv PDF](https://arxiv.org/pdf/2302.01115)
- Lineage: PEPNet says Gate NU is "inspired by the LHUC algorithm proposed in the field of speech recognition", and that "LHUC essentially uses user ID as the personalized identifiers, ignoring other abundant personalized prior information" such as age, gender and item side. — [PEPNet arXiv PDF](https://arxiv.org/pdf/2302.01115)
- Industry view (Shusen Wang, "Methodologies for Improving Modern Industrial Recommender Systems", arXiv 2308.01204, 2023): "LHUC (Swietojanski et al., 2016), also known as Parameter Personalized Net (PPNet), is another feature-crossing method that improves ranking model accuracy but requires significantly more computation. PEPNet (Chang et al., 2023) is an upgraded version of PPNet." The same author says "MMoE and PLE do not outperform wide&deep when holding the computational cost constant". This is practitioner experience, not a controlled study. — [arXiv PDF 2308.01204](https://arxiv.org/pdf/2308.01204)
- EasyRec (Alibaba's open-source recsys framework) ships PPNet as a "参数个性化网络" component. — [EasyRec docs](https://easyrec.readthedocs.io/en/latest/component/component.html)

### Inferences
- In the PPNet formulation, ID embeddings feed the gate and not only the main DNN. With stop-gradient on the main-network side, the ID embeddings in the gate still receive gradient from the gate path. Which tensors get stop-gradient matters: in PEPNet it is the EPNet output O_ep passed into the PPNet gate, and the general embedding E passed into the EPNet gate (Q3).
- Read as a tower that is "personalised per user × item × author" through a diagonal (per-unit) scaling, PPNet is a low-rank, cheap form of per-instance parameter generation: W_eff = diag(δ)·W.

### Gaps
- A "PPNet launched at Kuaishou in 2019" claim (often seen in Chinese blogs and 机器之心-style articles) could not be verified from a primary source in this session. Treat it as unverified folklore. The citable PPNet is the PEPNet 2023 version.
- No original Kuaishou blog post with the 2019 PPNet architecture (e.g. which ID fields, gate MLP size) was found.

---

## Q3. PEPNet (KDD 2023, arXiv 2302.01115): EPNet + PPNet, Gate NU, seesaw, reported gains

### Takeaway
PEPNet = Gate NU (2-layer MLP, γ·sigmoid output with γ = 2) used twice. EPNet gates the shared embedding by domain-side features. PPNet gates every hidden layer of every task tower by user/item/author priors. On 12 days of Kuaishou logs (3 tabs, 6 tasks, about 76–110k users per tab) it beats PLE/MMoE by about 0.01–0.03 GAUC on most tasks. Online it gains +1.1% to +2.2% on like/follow/forward/watch time. It is deployed for more than 300M daily users.

### Cited Findings
- Paper: "PEPNet: Parameter and Embedding Personalized Network for Infusing with Personalized Prior Information", Jianxin Chang et al. (Kuaishou), KDD 2023, DOI 10.1145/3580305.3599884. arXiv v1 2 Feb 2023, v3 27 Jun 2023. — [arXiv abs](https://arxiv.org/abs/2302.01115)
- Gate NU: x' = ReLU(xW + b); δ = γ·Sigmoid(x'W' + b'), δ ∈ [0, γ], with γ = 2. γ is said to "further squash and double the effective signal". In a hyperparameter study γ = 2 performed best. — [arXiv HTML v3](https://arxiv.org/html/2302.01115v3)
- EPNet: δ_domain = GateNU_ep(E(F_d) ⊕ ⊘(E)). F_d are domain-side features (domain ID plus domain-specific statistics such as user behaviour counts and item exposure counts). E is the general (concatenated) embedding under stop-gradient. Output O_ep = δ_domain ⊗ E, applied to the looked-up embedding, not the table. Vector-wise (per-field) scaling is an option when there are many features or large dimensions. — [arXiv HTML v3](https://arxiv.org/html/2302.01115v3)
- PPNet in PEPNet: see Q2. The last tower layer uses Sigmoid without the γ factor. — [arXiv HTML v3](https://arxiv.org/html/2302.01115v3)
- Abstract framing: it is "plug-and-play" and "takes features with strong biases as input and dynamically scales the bottom-layer embeddings and the top-layer DNN hidden units … through a gate mechanism … mapping personalized priors to scaling weights ranging from 0 to 2". EPNet targets the domain seesaw and PPNet the task seesaw. — [arXiv abs](https://arxiv.org/abs/2302.01115); [arXiv PDF](https://arxiv.org/pdf/2302.01115)
- Offline data: Kuaishou logs 2022-09-11 to 09-22 (12 days). Days 1–10 train, day 11 valid, day 12 test. 3 domains (A Double-Columned Discovery Tab: 76k users / 9.47M items / 48.0M instances; B Featured-Video Tab: 110k / 5.21M / 68.3M; C Single-Columned Slide Tab: 88k / 5.59M / 78.2M). 6 tasks: Like, Follow, Forward, Hate, Click, EffView. — [arXiv HTML v3](https://arxiv.org/html/2302.01115v3)
- Offline GAUC (Like / Follow / Forward / Hate / Click / EffView):
  - Domain A: PEPNet 0.6549 / 0.6704 / 0.6397 / 0.5517 / 0.5950 / 0.5938 vs PLE 0.6337 / 0.6420 / 0.5854 / 0.5338 / 0.5918 / 0.5812 vs MMoE 0.6295 / 0.6155 / 0.5764 / 0.4998 / 0.5903 / 0.5806.
  - Domain B: PEPNet 0.6431 / 0.6705 / 0.6257 / 0.6207 / 0.6189 / 0.6208 vs PLE 0.6304 / 0.6472 / 0.5939 / 0.5822 / 0.6106 / 0.6095.
  - Domain C: PEPNet 0.6501 / 0.6720 / 0.6373 / 0.6212 / 0.6311 / 0.6342 vs PLE 0.6345 / 0.6467 / 0.6142 / 0.6053 / 0.6233 / 0.6257.
  - Average GAUC gain is about +0.01 (A), +0.02 (B), +0.02 (C). Gains are largest on sparse interaction tasks (Like/Follow/Forward/Hate, +0.013 to +0.054) and small on dense ones (Click +0.003 to +0.008). On Click in domain A, DCNv2 (0.5963) slightly beats PEPNet.
  - Baselines: DeepFM, DCN, xDeepFM, DCNv2, DCNv2-MT, SharedBottom, MMoE, PLE, PLE-MD, SharedTop, SpecificTop, SpecificAll. STAR is not a baseline. — [arXiv HTML v3](https://arxiv.org/html/2302.01115v3)
- Ablation: EPNet-only and PPNet-only each help (Fig. 4, no numbers in the text). — [arXiv HTML v3](https://arxiv.org/html/2302.01115v3)
- Online A/B (production claim), as Like / Follow / Forward / Watch time:
  - Discovery: +1.08% / +1.43% / +1.31% / +1.25%.
  - Featured-Video: +1.36% / +1.81% / +1.55% / +1.93%.
  - Slide: +2.11% / +2.23% / +1.43% / +2.12%.
  - The paper notes that +0.1% watch time already counts as significant at Kuaishou. Deployed in Kuaishou and Kuaishou Express, serving more than 300M users daily. — [arXiv HTML v3](https://arxiv.org/html/2302.01115v3); [arXiv abs](https://arxiv.org/abs/2302.01115)
- No official code link appears in the paper. — [arXiv HTML v3](https://arxiv.org/html/2302.01115v3)

### Inferences
- Gains concentrate on sparse tasks (like/follow/forward/hate). That matches the claim that PPNet "balances targets with different sparsity", and it is the axis on which our PLE showed a like seesaw.
- The offline comparison uses about 100k users per domain, and every user has the domain-ID feature. The setting is far richer than KuaiRand-1K (see Q8).

### Gaps
- Gate hidden sizes, how many ID fields enter O_prior, and latency or parameter overhead are not reported in the text I could extract.
- The stop-gradient and per-module ablation numbers exist only as figures.

---

## Q4. POSO (Kuaishou, 2021, arXiv 2108.04690): user-group gating for cold start

### Takeaway
POSO shows that heavily imbalanced personalised features, such as a "new user" flag present in fewer than 5% of samples, get "submerged" in a plain MLP. It fixes this with LHUC-like gates driven only by a chosen Personalization Code (PC). The best PC was bucketized Accumulated View Count, not user ID. It reports +7.75% new-user watch time online.

### Cited Findings
- Paper: "POSO: Personalized Cold Start Modules for Large-scale Recommender Systems", Shangfeng Dai et al. (Kuaishou), arXiv Aug 2021 (v4). — [arXiv](https://arxiv.org/abs/2108.04690v4)
- Diagnosis: masking the new-user indicator (0/1) in a trained model barely changes activations, whereas masking a well-balanced feature (user country) changes them strongly. "Such features are heavily imbalanced: new users' samples only occupy less than 5% over all samples". The authors call this "submergence" of personalization. — [arXiv PDF](https://arxiv.org/pdf/2108.04690)
- POSO(MLP): personalised FC = gate g(x_pc) ⊙ σ(Wx), which "presents a similar form with LHUC [16], whose hidden unit contributions are here replaced by personalized gates". The gating network is "a two-layer MLP, whose outputs are activated by Sigmoid functions". The gate is "fully determined by the chosen personalized features (called 'Personalization Code')". — [arXiv PDF](https://arxiv.org/pdf/2108.04690)
- POSO(MMoE): "keep all the structure of MMoE, and just mask each expert by its personalized gate". Experts become "not only task-aware, but also field-aware on user groups". POSO(MHA) gates the value matrices of multi-head attention. — [arXiv PDF](https://arxiv.org/pdf/2108.04690)
- PC choice ablation (new-user metrics): feeding all features to the gate (which degrades to MoE) is inferior. A new-user indicator gives a large gain. User ID as PC gives only "moderate improvement". Adding video ID "further draws back the performance". Bucketized Accumulated View Count is best. — [arXiv PDF](https://arxiv.org/pdf/2108.04690)
- Offline setup: Kuaishou, 7 days train and 1 day test. Multi-task over Long-View, Finish-View, Like, Follow, evaluated by GAUC. — [arXiv PDF](https://arxiv.org/pdf/2108.04690)
- Online A/B (production): new users +7.75% watch time, +1.52% retention, +11.56% follow rate. Regular users +1.99% watch time. Inactive/returning users +1.50% to +3.01%. New videos +3.8% watch time. — [arXiv PDF](https://arxiv.org/pdf/2108.04690); [arXiv abs](https://arxiv.org/abs/2108.04690v4)
- Public data: MovieLens 20M with a user-ID split, two tasks (rating = 5, rating ≥ 4), GAUC, and AVC as PC. The authors report gains over baselines. — [arXiv PDF](https://arxiv.org/pdf/2108.04690)

### Inferences
- POSO's key lesson for us is that the gate input should be a small, low-cardinality, imbalanced signal the main network tends to ignore, such as tab, user-activity bucket or task. A high-cardinality ID is not the best choice, because ID personalisation is already in the main network.

### Gaps
- The exact gate scaling constant (C·sigmoid?) could not be recovered from the extracted text because the equations were garbled.

---

## Q5. Related modules: which are "gating on hidden units/features" vs "parameter generation"?

### Takeaway
There are three groups:
- **Multiplicative gates on activations or embeddings** (LHUC, PPNet, EPNet, POSO, AdaSparse, MaskNet, FiBiNET-SENet, HoME feature-gate, AdaF²M² adapter). Cheap, and the identity is easy to recover.
- **Parameter generation**, where weights are produced from features (APG, M2M meta units, CAN micro-MLP).
- **Domain-specific static weights** (STAR).

Gating is the diagonal special case of parameter generation: diag(g(x))·W.

### Cited Findings
- **STAR** ("One Model to Serve All: Star Topology Adaptive Recommender for Multi-Domain CTR Prediction", Alibaba, CIKM 2021, arXiv 2101.11427): shared centred parameters plus domain-specific parameters, adapted by the domain of each request. Online, deployed in Alibaba display ads since 2020: +8.0% CTR, +6.0% RPM. This is domain-indexed weights, not feature-generated gates. My recollection that the domain weights are combined with the shared ones by element-wise product could not be confirmed from the page fetched. — [arXiv](https://arxiv.org/abs/2101.11427)
- **AdaSparse** ("Learning Adaptively Sparse Structures for Multi-Domain CTR Prediction", Alibaba, CIKM 2022, arXiv 2206.13108): learns domain-aware neuron-level weighting factors that can prune neurons per domain, with tunable sparsity regularisation. This is a hidden-unit gate driven by domain embedding, i.e. LHUC by domain plus sparsity. — [arXiv](https://arxiv.org/abs/2206.13108v2); [Scenario-Wise Rec description](https://arxiv.org/pdf/2412.17374)
- **M2M** ("Leaving No One Behind: A Multi-Scenario Multi-Task Meta Learning Approach for Advertiser Modeling", Alibaba, WSDM 2022, arXiv 2201.06814): a Multi-level Meta Unit generates layer weights for the prediction networks from scenario knowledge, plus meta attention and meta tower modules. This is parameter generation. — [arXiv](https://arxiv.org/abs/2201.06814v1)
- **APG** ("Adaptive Parameter Generation Network for CTR Prediction", Alibaba, NeurIPS 2022, arXiv 2203.16218): generates deep-CTR parameters per instance on the fly. The paper claims 38.7% lower time cost and 96.6% lower memory than a regular deep CTR model, presumably from its low-rank / decomposed generation. Online in sponsored search: +3% CTR, +1% RPM. This is parameter generation. — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9cd0c57170f48520749d5ae62838241f-Abstract.html); [arXiv PDF](https://arxiv.org/pdf/2203.16218)
- **CAN** ("CAN: Feature Co-Action for CTR Prediction", Alibaba, arXiv 2011.05625, commonly cited as WSDM 2022): one feature's embedding is reshaped into the parameters of a micro-MLP that processes the other feature (target item → MLP over user behaviour features). Offline about +1.2% AUC over DIEN. Online +11.4%/+12.5% CTR and +8.8%/+7.5% RPM in two Alibaba ad scenarios, Jul–Oct 2020. This is parameter generation used for feature crossing. — [arXiv](https://arxiv.org/pdf/2011.05625)
- **FiBiNET** (Sina Weibo, RecSys 2019, arXiv 1905.09433): a SENet-style field-wise reweighting of embeddings plus bilinear interaction. It is a self-gate on embeddings, driven by the embeddings themselves rather than a prior. — [FuxiCTR model zoo](https://github.com/reczoo/FuxiCTR)
- **MaskNet** (Sina Weibo, DLP-KDD 2021, arXiv 2102.07619): an instance-guided mask, element-wise multiplied onto embeddings and hidden layers, with the mask generated from the full input embedding. — [FuxiCTR model zoo](https://github.com/reczoo/FuxiCTR)
- **AdaF²M²** (ByteDance/Douyin, arXiv 2501.15816, Jan 2025): Adaptive Feature Modeling with Feature Mask. Feature masking with multi-forward training on augmented samples, plus an adapter that reweights features according to user/item state, so the model relies less on ID features under long-tail data. Online: +1.37% user active days, +1.89% app duration across several scenarios. Deployed in retrieval and ranking at Douyin Group. — [arXiv](https://arxiv.org/abs/2501.15816v1)
- Shusen Wang classifies LHUC/PPNet as a "feature-crossing method", alongside bilinear crossing (FiBiNET). — [arXiv PDF 2308.01204](https://arxiv.org/pdf/2308.01204)

### Inferences
Classification for our write-up:

| Module | Gate or generation | Where | Gate/generator input |
| --- | --- | --- | --- |
| LHUC | hidden-unit gate (free parameters per speaker) | every hidden layer | speaker identity (lookup) |
| PPNet | hidden-unit gate (generated) | every layer of each task tower | user/item/author IDs + stop-grad repr |
| EPNet | embedding gate | concatenated embedding | domain ID + domain stats + stop-grad embedding |
| POSO | hidden-unit / expert / attention-value gate | MLP layers, MMoE experts, MHA values | Personalization Code (e.g. activity bucket) |
| AdaSparse | neuron gate + sparsity | hidden layers | domain embedding |
| MaskNet | instance mask | embeddings + hidden | all features |
| FiBiNET-SENet | field gate | embeddings | the embeddings themselves |
| HoME feature-gate | input gate (2·sigmoid, LoRA-factored) | expert inputs | raw features |
| STAR | domain-specific weights | FC layers | domain index |
| M2M / APG / CAN | parameter generation | FC layers / micro-MLP | scenario / instance / target-item |

### Gaps
- I did not verify the internal formulas of STAR (partitioned normalisation, element-wise weight product), AdaSparse (exact gate activation) or M2M from full text. Only abstract-level descriptions are cited.
- I did not confirm the CAN venue (WSDM 2022) from the proceedings.

---

## Q6. Combining with MMoE/PLE and with sequence modules

### Takeaway
Industrial patterns are:
- Gate the task towers (PPNet in PEPNet, one gate per tower and layer).
- Gate the experts' outputs (POSO-MMoE) or inputs (HoME feature-gate, 2·sigmoid).
- Gate the shared embedding by domain before the experts (EPNet).
- For sequence or attention modules, gate the attention value projections (POSO-MHA).

### Cited Findings
- PEPNet: EPNet sits at the bottom, on the general embedding, and PPNet sits on each task tower. Baselines include MMoE/PLE/PLE-MD, so PEPNet is presented as an alternative and complement to expert-based MTL, with towers on a shared representation. — [arXiv HTML v3](https://arxiv.org/html/2302.01115v3)
- POSO(MMoE): mask each expert by a personalised gate. The experts become user-group specialised. The paper notes that plain MMoE experts "redundantly" focus on regular users. — [arXiv PDF](https://arxiv.org/pdf/2108.04690)
- POSO(MHA): a personalised gate on value matrices (element-wise), which they found sufficient to adjust attention. POSO(MHA) helped new users most, POSO(MMoE)/POSO(MLP) helped regular users more, and the combination helped all. — [arXiv PDF](https://arxiv.org/pdf/2108.04690)
- HoME (Kuaishou, arXiv 2408.05430, 2024): Kuaishou's online multi-task module went from MMoE to CGC. HoME adds:
  - Feature-gates: Fea_LoRA(v) = 2·Sigmoid(v·BA), an LHUC-style 2× zoom-in/zoom-out on expert inputs, explained as "a flexible zoom-in or zoom-out operator".
  - Self-gates on expert outputs.
  - Results: +0.52% average GAUC over MMoE across 8 tasks offline, and +0.954% play-time per user online on average. Removing all feature-gates costs about 0.08–0.18 GAUC (percentage points) per task. The paper does not name LHUC. — [arXiv HTML](https://arxiv.org/html/2408.05430); [arXiv abs](https://arxiv.org/abs/2408.05430)
- HoME identifies MoE failure modes at Kuaishou: "expert collapse" (some experts have more than 90% zero ReLU activations), "expert degradation" (shared experts serve one task) and "expert underfitting" (sparse tasks ignore their specific experts). It cites PEPNet for the task-conflict seesaw. — [arXiv abs](https://arxiv.org/abs/2408.05430); [arXiv HTML](https://arxiv.org/html/2408.05430)
- USM (arXiv 2412.10674) uses an LHUC module whose outputs are channel-wise multiplied with FC outputs, with user, item and author IDs among the inputs. This is evidence that the LHUC block is now a standard building block in Kuaishou-style rankers. The source is a search snippet; I did not read the full text. — [arXiv PDF](https://arxiv.org/pdf/2412.10674)

### Inferences
Implementation options for a PLE + gating hybrid, ordered by cost:
- (a) A PPNet gate on each task tower's hidden layers, with gate input = stop_grad(shared PLE output for that task) ⊕ prior embeddings.
- (b) A POSO-style gate on each PLE expert output, driven by tab / user-activity bucket.
- (c) An EPNet gate on the concatenated embedding, driven by tab.

Option (a) is the most direct attack on the task seesaw for like.

For a sequence module such as DIN/SASRec-style attention, the POSO-MHA pattern (gate on V) or a gate on the pooled sequence vector is the cheap insertion point.

### Gaps
- No public ablation found that directly compares "gate towers" vs "gate experts" on the same data.
- No paper found that reports PEPNet combined with a long-sequence module (SIM/TWIN) in an ablation.

---

## Q7. Open-source implementations and public-dataset results (incl. KuaiRand); negative results

### Takeaway
- **Code:** FuxiCTR (reczoo) has torch PEPNet/PPNet, APG, MaskNet and FiBiNET with BARS configs. Scenario-Wise-Rec (CIKM 2025) has EPNet, PPNet, STAR, M2M, AdaSparse and others on KuaiRand. EasyRec has a PPNet component.
- **KuaiRand evidence:** the only public result found is a multi-scenario CTR benchmark split by tab. There EPNet and PPNet are only ~0.0007–0.0008 AUC above SharedBottom, inside the ±0.0015 run-to-run std. The best domain model (M2M) gains ~0.003 AUC.

### Cited Findings
- FuxiCTR model zoo: "KDD'23 PPNet → model_zoo/PEPNet (KuaiShou), BARS ranking/ctr/PPNet (torch)"; "NeurIPS'22 APG (Alibaba)"; "RecSys'19 FiBiNET (Sina Weibo)"; "DLP-KDD'21 MaskNet (Sina Weibo)". STAR is not in this list. — [FuxiCTR GitHub](https://github.com/reczoo/FuxiCTR); [PyPI fuxictr](https://pypi.org/project/fuxictr/2.3.1)
- Scenario-Wise Rec ("Scenario-Wise Rec: A Multi-Scenario Recommendation Benchmark", CityU HK + Huawei Noah's Ark, arXiv 2412.17374, CIKM 2025):
  - Setup: 6 datasets × 12 models. Code: github.com/Applied-Machine-Learning-Lab/Scenario-Wise-Rec.
  - KuaiRand, described as about 11M interactions, 1,000 users and 4M videos, so effectively KuaiRand-1K. Scenarios = the `tab` field; they keep the 5 largest of tabs 0–14.
  - Scenario sizes: 7.76M, 2.41M, 0.90M, 0.40M and 0.18M interactions. Users per scenario: 991, 961, 171, 832, 832. Table 2 and Table 8 disagree on which of the two largest is S-0 vs S-1.
  - Default split 8:1:1 (random, not temporal, unless predefined). — [arXiv HTML v4](https://arxiv.org/html/2412.17374v4)
- Scenario-Wise Rec KuaiRand overall results (AUC / LogLoss):

  | Model | AUC | LogLoss |
  | --- | --- | --- |
  | SharedBottom | 0.7793 ±0.0009 | 0.5483 |
  | MMoE | 0.7794 | 0.5477 |
  | PLE | 0.7796 | 0.5495 |
  | STAR | 0.7806 | 0.5404 |
  | SAR-Net | 0.7816 | 0.5393* |
  | M2M | 0.7821* | 0.5397 |
  | AdaSparse | 0.7816 | 0.5399 |
  | ADL | 0.7773 | 0.5436 |
  | EPNet | 0.7801 ±0.0015 | 0.5411 |
  | PPNet | 0.7800 ±0.0016 | 0.5408 |
  | HAMUR | 0.7820 | 0.5397 |
  | M3oE | 0.7812 | 0.5399 |

  The paper says the models that adapt structure or parameters per scenario (M2M, AdaSparse, HAMUR) beat static-expert models, and that "the size of the dataset does not appear to directly correlate with the performance disparity between models". — [arXiv HTML v4](https://arxiv.org/html/2412.17374v4)
- Negative or cautionary evidence:
  - POSO found that user ID as the gate input gives only moderate gains, and that adding video ID hurts. — [arXiv PDF](https://arxiv.org/pdf/2108.04690)
  - Shusen Wang notes that LHUC/PPNet "requires significantly more computation", and that many published architectures "do not work for unknown reasons". — [arXiv PDF 2308.01204](https://arxiv.org/pdf/2308.01204)
  - In a sequence-continuation paper (arXiv 1912.13031), adding user embeddings hurt on Goodreads and Zhihu, was neutral on Spotify and helped only on AOTM. The authors tie the benefit to how much data each user has. This is evidence about user-embedding personalisation in general, not LHUC specifically. — [arXiv PDF](https://arxiv.org/pdf/1912.13031)
  - In LHUC's own domain, the BLHUC follow-up reports deterministic LHUC overfitting when adaptation data is very limited. — [SigPort BLHUC](https://sigport.org/documents/blhuc-bayesian-learning-hidden-unit-contributions-deep-neural-network-speaker-adaptation)

### Inferences
- On KuaiRand-1K with tab as the domain, the measured benefit of EPNet/PPNet over a shared-bottom baseline is within noise (+0.0007 AUC, std about 0.0015). Even the best scenario-aware model adds only about +0.003 AUC.
- The benchmark uses a random 8:1:1 split and a single CTR-like task, so it says nothing about our temporal split, the test-random set, or multi-task seesaw. It is still the closest public prior.

### Gaps
- I did not find whether the PEPNet official code (Kuaishou) exists. Search found no official repo, and the paper has no code link.
- I did not confirm torch-rechub's PEPNet support; the search returned nothing about torch-rechub.
- I did not find KuaiRec/KuaiRand results for PEPNet in multi-task mode (click/long_view/like/follow) anywhere.
- I found no published negative-result paper on LHUC/PPNet in recsys specifically.

---

## Q8. Relevance check for our setting (KuaiRand-1K: 1,000 users, 15 tabs with random exposures about 99% tab 1, 4 tasks, PLE like seesaw −0.010 GAUC)

### Takeaway
Gating by task, i.e. PPNet-style gates on the per-task towers, is the variant most directly motivated by the literature for our like seesaw. PEPNet's largest gains are on sparse interaction tasks, and HoME shows 2·sigmoid gates on expert inputs add +0.1–0.2pp GAUC at Kuaishou scale. Gating by tab is unlikely to move test-random, because random exposures are about 99% tab 1, and the KuaiRand-1K tab benchmark shows EPNet/PPNet gains within noise. Expect effects of about 0.001–0.005 GAUC, and run multiple seeds.

### Cited Findings
- Data scale contrast: PEPNet offline used 76–110k users and 48–78M instances per domain over 12 days. — [arXiv HTML v3](https://arxiv.org/html/2302.01115v3)
- KuaiRand (1K) as used in Scenario-Wise Rec: about 11.6M interactions over 5 tabs and 1,000 users; the smallest kept tab has 0.18M interactions. — [arXiv HTML v4](https://arxiv.org/html/2412.17374v4)
- On KuaiRand, tab-domain EPNet 0.7801 and PPNet 0.7800 vs SharedBottom 0.7793 AUC (±0.0009–0.0016). — [arXiv HTML v4](https://arxiv.org/html/2412.17374v4)
- POSO: an imbalanced low-cardinality indicator gets "submerged" in a plain MLP, and gating on it recovers its influence. Gates on user ID help only moderately. — [arXiv PDF](https://arxiv.org/pdf/2108.04690)
- PEPNet: largest GAUC gains on Like/Follow/Forward/Hate. PPNet is meant "to balance targets with different sparsity … in multiple tasks". — [arXiv HTML v3](https://arxiv.org/html/2302.01115v3); [arXiv PDF](https://arxiv.org/pdf/2302.01115)
- LHUC is data-efficient per identity (gains from about 10 s of speech per speaker) and robust to over-fitting in test-only mode, because the parameters per identity are only one scalar per hidden unit. — [arXiv PDF](https://arxiv.org/pdf/1601.02828)

### Inferences
- **Per-user data is not the bottleneck.** About 11M interactions over 1,000 users is roughly 10k samples per user, far more per identity than LHUC's speech setting or PEPNet's long tail of users. A user-ID-driven PPNet gate can therefore be estimated. Two points cut against it:
  - User identity is already almost fully encoded: user_id embedding plus the two near-identifying one-hot fields. The gate mostly adds a multiplicative interaction of user × hidden unit, which a large-enough MLP can partly learn.
  - With a time split and the same 1,000 users in train and test, user-specific gates risk fitting train-period behaviour (temporal drift), not generalising to new users. Use stop-gradient inputs and the gate ≈ 1 initialization.
- **Tab gating (EPNet by tab).**
  - The test-random set is about 99% tab 1, so a tab gate is close to a constant there. Any test-random change would come indirectly, through better shared representations from separating tab-specific distributions in training.
  - It could help the standard (biased) test where tab mix varies.
  - Following POSO, tab is a good gate input because it is low-cardinality and imbalanced. Add a per-tab activity statistic as in EPNet's F_d (e.g. user's tab-specific exposure count before time_ms) to respect the leakage rule.
- **Task gating (PPNet on PLE towers) for the like seesaw.** This is the most literature-aligned experiment.
  - Put a Gate NU on each tower's hidden layers (and optionally the final pre-logit layer).
  - Gate input = stop_grad(task-specific PLE output) ⊕ [user_id, video_id, author_id, tab] embeddings (separate gate-side embeddings, or shared with stop-grad).
  - Use γ = 2 and initialise the last gate layer to zero, so δ = 1 at start.
  - Success criterion: like GAUC recovers toward single-task level (close the −0.010 gap) without hurting click/long_view, on both test and test-random. Report the mean ± std over at least 3 seeds, since the benchmark std is about 0.001–0.0015.
- **Cheaper alternative / ablation ladder:**
  1. PLE baseline.
  2. Plus PPNet on towers.
  3. Plus POSO gate on expert outputs (input: tab ⊕ user activity bucket).
  4. Plus EPNet by tab.
  5. Compare 2·sigmoid against exp / 1+tanh, per the LHUC SAT finding.
- **Expected size:** about +0.001 to +0.005 GAUC on like. Click/long_view likely flat. These are inferences from the PEPNet sparse-task gains (+0.01–0.05 at Kuaishou scale) and the KuaiRand tab benchmark (about +0.001).

### Gaps
- No paper gives a minimum data size for PPNet/PEPNet to help. Scenario-Wise Rec explicitly found no direct correlation between dataset size and the gaps between models.
- There is no published evidence on gating's effect on the random-exposure (unbiased) KuaiRand test. Our run would be the first data point we know of.
