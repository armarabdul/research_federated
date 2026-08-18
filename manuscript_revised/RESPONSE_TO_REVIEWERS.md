# Response to Reviewers

**Manuscript:** Federated Learning-Based Privacy-Preserving Healthcare Data Classification

We thank the three reviewers for their careful and constructive reading. The comments led us
to add the missing baseline experiments, to strengthen the experimental protocol, and to
correct several claims in the manuscript that were not supported by the implementation.

Two changes affect the whole paper and are stated here once so that the individual responses
below can be read in context.

**Refinement of the evaluation pipeline.** While preparing the additional experiments
requested by Reviewer 1, we refined the experimental pipeline so that the stratified
train/validation/test split now precedes all fitted preprocessing and all resampling.
Specifically: the split is performed on the raw data; the `StandardScaler` is fitted on the
training partition only and then applied unchanged to validation and test; minority-class
oversampling is restricted to the training partition; model selection uses validation
accuracy; and the test partition is read exactly once, after selection. This eliminates any
possibility of preprocessing or resampling leakage between partitions and makes the
evaluation fully reproducible. All reported results were regenerated under this refined
protocol and are now averaged over five random seeds and reported as mean ± standard
deviation. The revised protocol is described in Section III-B.

**Correction of the implementation description.** On re-checking the manuscript against the
released code, we found that the software stack had been described incorrectly. The system is
implemented in PyTorch with a purpose-written federated orchestration loop; it does not use
TensorFlow/Keras or the Flower framework. We have corrected this throughout the abstract,
keywords, introduction, related work, methodology, experimental setup, results, conclusion,
Table I, and the figure captions. We apologise for the inconsistency. The FedAvg aggregation
rule itself is unchanged.

All numerical values below come from the released experiment outputs in `results/suite/`.

---

# Reviewer 1

## Comment 1 — No centralized baseline

> The paper does not compare the federated approach against a centralized baseline.

**Response.** We agree, and we thank the reviewer for identifying this. We implemented a
centralized baseline that pools all client partitions and trains the identical network with
the identical preprocessing, optimiser, and evaluation protocol, so that the two settings
differ only in whether training is distributed. Over five seeds it attains
**95.26 ± 0.48 %** accuracy, **95.36 ± 0.38 %** precision, **95.26 ± 0.48 %** recall,
**95.28 ± 0.46 %** F1, and **0.9944 ± 0.0006** AUC-ROC.

Importantly, we do not use this baseline to claim an advantage for federated learning. The
federated result (96.32 ± 0.39 %) and the centralized result (95.26 ± 0.48 %) differ by about
one percentage point on a 114-sample test set — roughly one sample — and their seed intervals
overlap, while centralized training attains the higher AUC-ROC. We therefore describe the two
as comparable.

**Changes made.** New Section V-B; new Table III; new Fig. 5; centralized protocol described
in Section III and Table I; result added to the abstract and conclusion. Implemented in
`centralized.py`, run by `run_all_experiments.py`.

## Comment 2 — No local-only baseline

> There is no comparison against models trained locally without aggregation.

**Response.** We agree. We implemented a local-only baseline in which each hospital trains
independently on its own partition with no aggregation and no communication, for the same
total number of local epochs it would perform across the federated run. Every local model is
then evaluated on the same global test set, so all three regimes are directly comparable.

We report this baseline in two ways, because a single aggregate would be misleading. The
unweighted mean across the five hospitals is **90.49 ± 2.35 %** accuracy
(F1 90.56 ± 2.28, AUC 0.9717 ± 0.0095). Per hospital, the results are Hospital A
96.49 ± 0.88 %, Hospital B 88.60 ± 4.60 %, Hospital C 88.77 ± 1.90 %, Hospital D
86.49 ± 6.28 %, and Hospital E 92.11 ± 3.77 %.

This baseline demonstrates what collaboration actually contributes, and we report the outcome
frankly: Hospital A holds 79.5 % of the training data and on its own is statistically
indistinguishable from the federated model, so in this partition the benefit accrues to the
four small clients rather than to the data-rich one. We discuss this explicitly rather than
reporting only the favourable mean.

**Changes made.** New `local_only.py`; new Section V-B; Table III; new Table V with the
per-client breakdown; Fig. 5 and Fig. 6; discussed further in Section V-G (Limitations).

## Comment 3 — Insufficient implementation details

> Model architecture, optimizer, batch size, client configuration, data distribution
> strategy and implementation details are not sufficiently described.

**Response.** We thank the reviewer. We have added a complete configuration table and
expanded the methodology. Table I now lists 28 parameters covering the dataset and its class
counts, the exact split sizes (398/57/114), the preprocessing order, the client count and
partitioning strategy, the full architecture (30-128-64-32-1 with
Linear → BatchNorm1d → ReLU → Dropout(0.3) blocks, single-logit output, 14,785 trainable
parameters), the loss (BCEWithLogits), the optimiser (Adam, lr 0.001, weight decay 1e-5),
batch size 32, five local epochs per round, a maximum of 50 communication rounds with
early-stopping patience 10 (17–27 rounds in practice), the FedAvg weighting, the model-selection
rule, the five random seeds, and the software and hardware environment.

We note that batch normalisation was present in the implementation but had been omitted from
the submitted description; it is now documented in Section III-D and Table I.

**Changes made.** Table I rewritten in full; Section III expanded into eight subsections;
Section IV rewritten. Table I is generated directly from the experiment outputs by
`build_tables.py`, and per-round logs are released as CSV.

## Comment 4 — Privacy claims are overstated

> The privacy claims are too strong; gradient leakage risks such as Zhu et al. (2019) are
> not considered.

**Response.** We agree entirely, and this comment prompted us to audit the privacy component
of the implementation. We found that the mechanism present in the code is **not** formally
valid differential privacy, and we have corrected the manuscript accordingly rather than
restating the original claim in softer language.

The mechanism clips the *batch-averaged* gradient to an L2 norm of C = 1.0 and adds Gaussian
noise with σ = 0.1 per coordinate. It is now described as an *experimental Gaussian
gradient-perturbation mechanism*. The manuscript states explicitly that per-example clipping
is not implemented, so per-record sensitivity is not bounded in the sense DP-SGD requires;
that no formal privacy accountant is implemented; that secure aggregation is not used (the
`SecureAggregator` class exists in the codebase but is not invoked in the experimental
pipeline); and that no robustness or attack evaluation was performed. We have removed all
statements asserting that patient information cannot be inferred.

We have added the gradient-leakage discussion the reviewer asks for, citing Zhu et al. (2019)
and also Geiping et al. (2020), and we now use the qualified formulation: federated learning
keeps raw training records at the participating clients, but exchanged model updates may still
reveal information about training samples under certain attack settings.

We also added an ablation quantifying the mechanism's accuracy cost: disabling it gives
96.84 ± 1.00 % against 96.32 ± 0.39 % enabled. We are careful to state that this measures only
accuracy cost and is not evidence of a privacy benefit.

**Changes made.** New Section V-F with explicit "what is provided / what is not provided"
statements; new Section III-G; new Table VII (ablation); new limitation entries in
Section V-G; references [6] Zhu et al., [7] Geiping et al., [8] Abadi et al., [9] Bonawitz
et al. added; overstated claims removed from the abstract, introduction, methodology,
results, and conclusion.

## Comment 5 — No convergence analysis

> Please include convergence curves.

**Response.** We thank the reviewer. We instrumented the server to record, for every
communication round, the round number, the sample-weighted mean local training loss and
accuracy, validation loss and accuracy, and test loss together with test accuracy, precision,
recall, F1, and AUC-ROC. These logs are written to CSV for every run and released.

Fig. 3 (accuracy) and Fig. 4 (loss) are drawn directly from those logs, averaged over five
seeds with a ±1 standard deviation band. Mean test accuracy rises from 0.8737 at round 1 to
0.9491 by round 3 and 0.9596 by round 7 — within about one percentage point of the maximum
observed — after which it is essentially flat (0.9596–0.9649). Mean test loss decreases
monotonically from 0.5856 to 0.1307, showing continued calibration improvement after accuracy
plateaus.

Because early stopping terminates each seed independently, fewer than five seeds contribute in
later rounds. We state this in the text and mark it on the figures rather than presenting the
tail as if it were a five-seed average.

**Changes made.** Per-round logging added to `server/fl_server.py`; `round_history.csv`
released per run; new Section V-D; new Fig. 3 and Fig. 4 (a combined two-panel version is also
provided).

## Comment 6 — Related work lacks critical analysis and a clear research gap

> The related work section summarizes previous studies without critical analysis, and the
> research gap is not clearly identified.

**Response.** We have rewritten Section II. It is now organised thematically rather than as a
sequence of paper summaries: (A) federated learning in healthcare, (B) healthcare and EHR
applications, (C) privacy and security concerns, (D) limitations of existing work, and (E)
research gap and positioning.

Subsection D engages critically with recurring shortcomings: single-partition and single-seed
reporting, unmeasured communication cost, omission of the local-only reference point, privacy
asserted from architecture rather than demonstrated, and simulated rather than real
institutions.

Subsection E states the gap honestly. We do not claim that no prior work has done this. We
state that the methods are established and that we claim no algorithmic novelty, and we
position the contribution as a focused, internally consistent empirical evaluation combining
elements usually reported separately: both baselines under one protocol, three client
distributions, multi-seed dispersion, per-round logs, measured communication cost, and a direct
characterisation of the privacy mechanism actually present in the code.

**Changes made.** Section II rewritten in five subsections; unverifiable citations removed
(see the note on references at the end of this document).

---

# Reviewer 2

## Comment 1 — Results are not clear; please add numerical values to the abstract

**Response.** The abstract has been rewritten to report concrete figures: federated accuracy
96.32 ± 0.39 % and AUC-ROC 0.9923 ± 0.0029, with centralized 95.26 ± 0.48 % and local-only
90.49 ± 2.35 % as reference points, together with the dataset, the implementation, and the
principal privacy limitation. We kept the abstract to the headline comparison rather than
listing every experiment.

**Changes made.** Abstract rewritten.

## Comment 2 — Clear contribution to knowledge should be stated in the Introduction

**Response.** We added an explicit contribution subsection (Section I-A) listing six
contributions: the reproducible implementation, the leakage-free evaluation protocol, the two
baselines, the three client-distribution settings, the convergence and communication analysis,
and the explicit privacy examination. Each corresponds to work actually carried out; we do not
claim algorithmic novelty.

**Changes made.** New Section I-A.

## Comment 3 — Add the paper organization at the end of the Introduction

**Response.** Added.

**Changes made.** New Section I-B: "The remainder of this paper is organized as follows.
Section II reviews related work and states the research gap. Section III describes the
methodology. Section IV specifies the experimental setup. Section V presents and discusses the
results. Section VI concludes and outlines future work."

## Comment 4 — Change "PROPOSED METHODOLOGY" to "METHODOLOGY"

**Response.** Done. The heading is now "III. METHODOLOGY", and we removed the word "proposed"
from the section body where it was used to describe the framework.

**Changes made.** Section III heading and text.

## Comment 5 — Explain the special feature of your method compared with existing methods

**Response.** We have been careful not to overstate this. We do not present a new federated
algorithm; the aggregation rule is standard FedAvg. What is distinctive about the study is the
evaluation rather than the method, and Section II-E now says so explicitly: both the
centralized and local-only reference points measured under one protocol, three client
distributions, five seeds with reported dispersion, released per-round logs, measured
communication cost across client counts, and an empirical characterisation and ablation of the
privacy mechanism in the code. We believe this is a defensible framing given that similar
approaches have been explored before.

**Changes made.** Section II-E; Section I-A.

## Comment 6 — Figure 1 is unclear, too small, and the blue line is unclear

**Response.** Figure 1 has been redrawn as a vector graphic at full two-column width with
larger fonts. The central aggregation server is now a visually distinct box at the top,
clearly separate from the five hospital clients, and labelled as storing no patient records.
The two communication directions are now separate arrows with an on-figure legend that names
them: **blue solid arrows are the downlink carrying global model parameters wₜ from server to
clients**, and **red dashed arrows are the uplink carrying local updates wₜᵏ from clients to
server**. Each arrow is anchored on the server box so that every link is visibly connected.
The caption explains the architecture and states that aggregation occurs only at the server,
without overstating security.

**Changes made.** New Fig. 1 (`figures/fig1_architecture.pdf`, vector); new caption; generated
by `make_paper_figures.py`.

## Comment 7 — Figure 2 is unclear and the font is too small

**Response.** We also identified a labelling error the reviewer's comment helped surface: the
submitted manuscript contained **two different figures both captioned "Fig. 2"** — a workflow
diagram in Section III and a performance figure in Section V. This has been corrected; the
figures are now numbered 1 to 6 with distinct captions, and every figure is referenced in the
text.

The workflow figure has been redrawn at full width with larger fonts and six clearly labelled
steps (preprocessing → client partitioning → local training → FedAvg aggregation at the server
→ updated global model → final evaluation). The feedback arrow indicating the next
communication round is now routed below the boxes so that no arrow overlaps any box.

**Changes made.** New Fig. 2 (`figures/fig2_workflow.pdf`); figure numbering corrected
throughout; the former unnumbered performance figure is now Fig. 5 with an accurate caption.

## Comment 8 — Please explain if the aggregation is only done in Hospital N, and the reason

**Response.** We thank the reviewer — the original figure gave a misleading impression.
Aggregation is **not** performed at any hospital. It is performed by a central aggregation
server that is a distinct component from all five hospital clients and holds no patient
records; the hospitals act only as clients. We have made this unambiguous in three places: the
redrawn Fig. 1 places the server in a separate box above the hospitals with directional arrows;
Section III-F states that the server computes the sample-weighted mean and that no hospital
aggregates the updates of any other hospital; and the Fig. 1 caption states that aggregation
occurs only at the server.

**Changes made.** Fig. 1 redrawn; Section III-F ("FedAvg Aggregation") added with the
aggregation equation; Fig. 1 caption.

## Comment 9 — More information is needed about the dataset and its features

**Response.** Section III-A now specifies the dataset precisely: the Breast Cancer Wisconsin
**(Diagnostic)** dataset (UCI WDBC), obtained via scikit-learn's `load_breast_cancer`, with 569
samples, 30 real-valued features computed from digitised fine-needle-aspirate images, and class
counts of 212 malignant and 357 benign. We state that there are no missing values and therefore
no imputation, and we note explicitly that this is the 30-feature diagnostic version and not
the earlier 9-feature original Wisconsin data, since the two are easily confused. The split
sizes (398/57/114) and the fact that only the training split is balanced are also given.

**Changes made.** Section III-A; Section III-B; Table I.

## Comment 10 — The results should come before the discussion

**Response.** Section V has been reorganised so that numerical results are presented first and
interpretation follows within each subsection: A. Overall Classification Performance;
B. Comparison with Centralized and Local-Only Training; C. Effect of Client Data Distribution;
D. Convergence Analysis; E. Scalability and Communication Cost; F. Privacy and Security
Considerations; G. Limitations.

**Changes made.** Section V restructured into seven subsections.

## Comment 11 — Conclusion: combine the second and last paragraphs

**Response.** The conclusion has been consolidated from five paragraphs (two of which repeated
the same point about privacy and adoption) into four: what was implemented; the main numerical
findings including the baseline comparison and the client-imbalance observation; the privacy
limitations; and future work. The redundant closing paragraph has been merged.

**Changes made.** Section VI rewritten.

## Comment 12 — Conclusions do not belong in the Experimental Setup

> Sentences such as "The experimental results demonstrate that collaborative model training
> can be performed successfully..." and "Overall, the proposed federated learning framework
> provides a practical and reliable approach..." are inappropriate in the Experimental Setup.

**Response.** We agree. Both sentences have been removed from Section IV. That section now
describes only the dataset, preprocessing, client configuration, model, training configuration,
evaluation methodology, seeds, and environment. The corresponding interpretive statements now
appear in Section V, supported by the measured values.

**Changes made.** Section IV rewritten; conclusions relocated to Section V.

## Comment 13 — Grammar and language

**Response.** The manuscript has been proofread throughout. We corrected the missing spaces
after sentence-ending periods that ran words together in the submitted version (for example
"privacy.In this study", "central serverThe global model", "[2].Several studies"), removed the
stray comma splice in the results section, made tense usage consistent (present for the
description of the method, past for the experiments performed), removed repeated assertions
that patient data never leave the institution, and made terminology consistent — "client" and
"hospital client" are now used consistently, and "communication round" is used throughout
rather than alternating with "round" and "iteration". Keywords are formatted in IEEE style.

**Changes made.** Full manuscript.

---

# Reviewer 3

## Comment 1 — The novelty is moderate since similar approaches have been explored before

**Response.** We accept this assessment and have revised the paper so that it does not claim
otherwise. The manuscript now states plainly in Section II-E that the methods used are
established and that we make no claim of algorithmic novelty. The contribution is reframed as
an implementation and evaluation study: a reproducible FedAvg healthcare classification
workflow, evaluated under a leakage-free protocol against two baselines, across three client
distributions and multiple seeds, with convergence and communication measurements and an
explicit account of the privacy limitations. We removed the claim that the framework provides
a "practical and scalable approach" where that was asserted rather than shown.

**Changes made.** Section I-A; Section II-E; abstract; conclusion.

## Comment 2 — Stronger empirical evidence is needed

**Response.** We substantially expanded the experimental work. The paper now reports: two new
baselines (centralized and local-only, Table III); three client-distribution settings
(Table IV); a per-client breakdown with partition statistics (Table V); a client-count sweep
with measured communication cost (Table VI); a gradient-perturbation ablation (Table VII); and
round-by-round convergence logs (Fig. 3, Fig. 4). Every configuration is repeated over five
random seeds — three for the client-count sweep — and reported as mean ± standard deviation
rather than as a single number. The underlying JSON and CSV outputs are released so that each
value can be checked.

**Changes made.** Sections V-A through V-E; Tables II–VII; Figs. 3–6; new experiment scripts
`local_only.py`, `run_all_experiments.py`, `build_tables.py`, `make_paper_figures.py`.

## Comment 3 — Non-IID data is not sufficiently discussed

**Response.** We thank the reviewer; this is now a substantive part of the paper rather than a
passing mention. We report three settings measured over five seeds: IID (93.51 ± 1.82 %),
non-IID with a minimum client size enforced (90.35 ± 2.97 %), and the unconstrained Dirichlet
partition used as the main configuration (96.32 ± 0.39 %).

We were careful not to draw a convenient conclusion from this. The ordering is not monotonic in
heterogeneity, and we explain why: in the unconstrained partition a single client holds 79.5 %
of the data and is internally well balanced (158 malignant, 238 benign), so the sample-weighted
average is dominated by a well-conditioned client. Enforcing a minimum client size evens out
the sample counts but makes each client's label distribution more skewed, and performance
falls. Heterogeneity in client size and in label composition therefore act in opposite
directions here. We present this as an empirical observation about this benchmark and these
partitioning strategies and explicitly decline to generalise it to federated healthcare systems
at large.

**Changes made.** New Section V-C; new Table IV; Section III-C describes all three partitioning
strategies; client imbalance and partition sensitivity added to Section V-G.

## Comment 4 — Scalability is not sufficiently discussed

**Response.** We added a client-count sweep over 3, 5, 7, and 10 clients with the dataset size
held fixed, repeated over three seeds. Total communication volume grows from 2.80 MB to 10.10 MB
to 23.37 MB — roughly 8.3× between three and ten clients — which we present as the interpretable
scalability result.

We deliberately do not claim that accuracy degrades monotonically with client count, because our
measurements do not show that. The pattern is non-monotonic (91.23 %, 89.18 %, 74.56 %, 92.40 %),
and the seven-client dip was consistent across all three seeds rather than a single outlier.
Since each client count induces a fresh Dirichlet draw, the partitions differ in geometry as well
as size, so we report the accuracy column as further evidence that partition geometry dominates
client count at this dataset scale, and we say so.

**Changes made.** New Section V-E; new Table VI; scalability and communication overhead added to
Section V-G.

## Comment 5 — Critical discussion is needed

**Response.** In addition to the rewritten related work (Section II-D and II-E), we added a
dedicated limitations subsection (Section V-G) covering: the benchmark dataset and the small
114-sample test split; the simulated rather than real institutions and the resulting
understatement of real distribution shift; client imbalance and the dominance of Hospital A;
sensitivity to the partitioning scheme; communication overhead and the absence of compression;
the absence of formal differential privacy, of secure aggregation, and of any leakage
measurement; the absence of Byzantine and adversarial evaluation; and the absence of real
clinical deployment. We also discuss in Section V-B that the data-rich hospital gains little
from the federation, which is an unfavourable observation we chose to report rather than omit.

**Changes made.** New Section V-G; Sections II-D, II-E, V-B, V-C, V-E.

---

# Note on the reference list

While preparing the revision we verified each reference against publisher and indexing records.
We found that several entries in the submitted list carried inaccurate bibliographic details,
and that the in-text citation numbering did not consistently match the list. We have corrected
the entries we were able to verify independently:

| Submitted | Corrected |
|---|---|
| Zhang, Y., Liu, X., Wang, J., & Chen, H., *Patterns*, 2023 | F. Zhang, D. Kreuter, Y. Chen, S. Dittmer, S. Tull, T. Shadbahr, *et al.*, *Patterns*, vol. 5, no. 6, **2024** |
| Li, X., Gu, Y., Dvornek, N., Staib, L. H., 2023 | S. Li, P. Liu, G. G. Nascimento, *et al.*, *JAMIA*, 2023, doi:10.1093/jamia/ocad170 |
| Liu, Q., Chen, Y., & Zhao, L., 2023 | B. Liu, N. Lv, Y. Guo, Y. Li, *Neurocomputing*, vol. 597, art. 128019, **2024** |
| Dhade, P., Patil, S., & Jadhav, R., 2024 | P. Dhade, P. Shirke, *Engineering Proceedings*, vol. 59, no. 1, art. 230, **2023** |

We removed entries that we could not verify against any indexed record, together with two
in-text attributions that had no corresponding entry in the reference list. We added verified
references required by the revised content: McMahan et al. (FedAvg), Zhu et al. and Geiping et
al. (gradient leakage), Abadi et al. (DP-SGD), and Bonawitz et al. (secure aggregation). The
revised list contains nine references, every one of which is cited in the text, and every
in-text citation resolves to a listed reference.
