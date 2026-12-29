# Paper Audit — #12: ClavaDDPM (`12_clavaddpm`)

> **Audit Status:** Stage 1 (Paper-Only Extraction) **COMPLETE**. Stages 2–5 **PENDING** (strict Paper-First, Repo-Second epistemic separation enforced; zero external/GitHub access performed).

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

- **Paper ID:** `12_clavaddpm`
- **Title:** *ClavaDDPM: Multi-relational Data Synthesis with Cluster-guided Diffusion Models*
- **Authors & Affiliations** (from `tex_src/main.tex` & `2405.17724v2.pdf`, p. 1):
  1. **Wei Pang** — University of Waterloo; Vector Institute (`w3pang@uwaterloo.ca`)
  2. **Masoumeh Shafieinejad** — Vector Institute (`masoumeh@vectorinstitute.ai`)
  3. **Lucy Liu** — Royal Bank of Canada (`lucy.z.liu@rbc.com`)
  4. **Stephanie Hazlewood** — Royal Bank of Canada (`stephanie.hazlewood@rbc.com`)
  5. **Xi He** *(Corresponding author)* — University of Waterloo; Vector Institute (`xi.he@uwaterloo.ca`)
- **Venue & Year:** 38th Conference on Neural Information Processing Systems (**NeurIPS 2024**), camera-ready format (`\usepackage[final, nonatbib]{neurips_2024}`).
- **arXiv Identifier & Exact Version:** `arXiv:2405.17724v2` (`[cs.AI]`)
  - Initial submission (`v1`): `2024-05-28T00:42:18Z` (`arxiv_meta.xml`)
  - Camera-ready revision (`v2`): `2024-11-14T11:06:36Z` (`arxiv_meta.xml` & PDF margin stamp `14 Nov 2024`)
- **Funding / Compute Acknowledgments:** Supported by NSERC (Discovery Grant, Alliance Grant), Canada CIFAR AI Chairs program, Province of Ontario, Government of Canada through CIFAR, and sponsors of the Vector Institute (`main.tex:95-97`).
- **Paper-Claimed Code Repository URL:** **None stated in `arXiv:2405.17724v2`.**
  - Exhaustive grep of all `.tex` files and full inspection of `2405.17724v2.pdf` confirm **zero GitHub/GitLab/code links** appear anywhere in the paper, footnotes, appendix, or bibliography.
  - In **NeurIPS Paper Checklist Item 5** (*Open access to data and code*, `checklist.tex:77-82`, PDF p. 25), the authors check `[Yes]` with justification: *"We upload supplementary materials including code for reproducibility."*
  - *(Stage 2 will locate and forensically audit the public repository independently.)*
- **Exact BibTeX:** Saved verbatim in [citation.bib](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/12_clavaddpm/citation.bib).

---

### 1.2 Model & Paradigm Summary

- **Full Name:** **C**luster **La**tent **Va**riable guided **D**enoising **D**iffusion **P**robabilistic **M**odels (**ClavaDDPM**).
- **Transported Object:** A multi-relational database $\mathcal{R} = \{R_1, \ldots, R_m\}$ whose single-attribute primary/foreign-key constraints form a Directed Acyclic Graph (DAG) $\mathcal{G} = (\mathcal{R}, \mathcal{E})$, where $(R_i \to R_j) \in \mathcal{E}$ means child table $R_i$ references parent table $R_j$ (Eq. 1). Primary and foreign keys are treated purely as row identifiers and are **dropped** before attribute modeling (Section 3, p. 3).
- **Probabilistic Formulation & Explicit Assumptions (Section 4.1, Eqs. 5–10):**
  1. **Parent rows i.i.d.:** Unconstrained parent table $\boldsymbol{Y}$ consists of i.i.d. rows $\boldsymbol{y}_j \sim p(y)$ for $j = 1, \ldots, |R_2|$.
  2. **Conditional independence across foreign-key groups:** Child rows referring to the same parent row $j$ form a foreign-key group $\boldsymbol{g}_j = \{\boldsymbol{x}_j^1, \ldots, \boldsymbol{x}_j^{|\boldsymbol{g}_j|}\}$; child rows across different parents are conditionally independent given their parents, and pairs $(\boldsymbol{g}_j, \boldsymbol{y}_j)$ are i.i.d.:
     $$p(X, Y) \approx \prod_{j=1}^{|R_2|} p(g_j, y_j) \qquad \text{(Eq. 5)}$$
  3. **Latent cluster conditional independence:** Introduces discrete cluster latent variable $\boldsymbol{c} \in \{1, \ldots, k\}$ such that $\boldsymbol{g}_j \perp\!\!\!\perp \boldsymbol{y}_j \mid \boldsymbol{c}$ (Eq. 7), giving $p(g_j, y_j) = \sum_c p(g_j \mid c) p(y_j, c)$ (Eq. 8).
  4. **Group size and within-group i.i.d. given latent:** Group size $\boldsymbol{s}_j$ is conditionally independent of child rows given $\boldsymbol{c}$, and child rows within a group are i.i.d. given $\boldsymbol{c}$ (Eq. 9), yielding the final two-table factorization (Eq. 10):
     $$p(X, Y) \approx \prod_{j=1}^{|R_2|} \sum_{c} p(y_j, c)\, p(s_j \mid c) \prod_{i=1}^{s_j} p(x_j^i \mid c)$$
- **Three-Phase Multi-Table Architecture (Section 4.1–4.3 & Appendix B, Algorithms 1–3):**
  - **Phase I — Latent Learning & Bottom-Up Table Augmentation (Algorithm 1, Section 4.3.1):**
    - Traverses $\mathcal{G}$ in **bottom-up topological order** (leaves to roots). For each edge $(R_i \to R_j)$, joins the already-augmented child table $T_i$ (containing latents propagated from $R_i$'s own children) with parent table $R_j$ into the weighted joint space $\boldsymbol{H} = (\boldsymbol{X}; \lambda \boldsymbol{Y})$, where $\lambda$ scales the parent columns' relative clustering weight.
    - Fits a **$k$-component diagonal-covariance Gaussian Mixture Model (GMM)**: $P(\boldsymbol{h}) = \sum_{c=1}^k \pi_c \mathcal{N}(\boldsymbol{h}; \boldsymbol{\mu}_c, \boldsymbol{\Sigma}_c)$ with $\boldsymbol{\Sigma}_c = \operatorname{diag}(\ldots, \sigma_l^2, \ldots)$. Diagonal covariance is argued to directly encourage conditional independence $\boldsymbol{g}_j \perp\!\!\!\perp \boldsymbol{y}_j \mid \boldsymbol{c}$.
    - Because child rows sharing parent $y_j$ can receive different cluster IDs in the joint space, **majority voting** assigns the mode cluster label within each foreign-key group to parent row $y_j$ (measured by `agree rate` $A(g) = m_g / |g|$, Eqs. 11–12).
    - Appends cluster column $C_{i,j}$ to parent augmented table $T_j \gets (T_j; C_{i,j})$ and child table $T'_i \gets (T'_i; C_{i,j})$ *(see Anomaly #7 regarding a pseudocode discrepancy in Algorithm 1 vs. Algorithm 2 on $T'_i$)*.
  - **Phase II — Training (Algorithm 2, Section 4.3.2 & Appendix C.3):**
    - **Mixed-type handling (Unified Gaussian Diffusion Backbone):** Unlike TabDDPM (which combines Gaussian diffusion for numerical features with one-hot multinomial diffusion for categorical features), ClavaDDPM eliminates multinomial diffusion due to its computational overhead and incompatibility with standard continuous classifier guidance. Instead, every categorical feature with $m$ unique values is mapped via **integer label encoding** $E: C \to \{0, \ldots, m-1\}$, forming a single continuous vector $x_{\text{uni}} = [x_{\text{num}}; \cdots; E(x_{\text{cat}_i}); \cdots]$. The cluster label column $C$ is likewise label-encoded and appended when training parent diffusion models.
    - **Diffusion backbone architecture ($m$ models, one per table $T_j$):** Follows TabDDPM's MLP implementation with hidden layer widths **`512, 1024, 1024, 1024, 1024, 512`** (6 hidden layers), **`T = 2000`** diffusion timesteps, learning rate **`6e-4`**, trained for **`100,000`** iterations on *California* and **`200,000`** iterations on all other datasets (Appendix C.3.2). *(Optimizer, batch size, noise schedule $\beta_t$, and exact continuous/categorical inverse decoding are NOT explicitly specified in the paper.)*
    - **Latent cluster classifier ($n$ models, one per FK edge $R_i \to R_j$):** Time-conditioned MLP with hidden layer widths **`128, 256, 512, 1024, 512, 256, 128`** (7 hidden layers), output size $= k$, sinusoidal timestep embeddings added to noisy input $x_t$ (following Dhariwal & Nichol, 2021), trained with **`AdamW`**, learning rate **`1e-4`**, cross-entropy loss, for **`10,000`** iterations on *California* and **`20,000`** iterations on all other datasets (Appendix C.3.1).
    - **Conditional group size estimator ($n$ distributions):** Estimates $p(s \mid c_{i,j})$ from the real foreign-key group sizes conditioned on cluster label $c_{i,j}$ (exact estimator—empirical histogram vs. parametric—is not explicitly detailed in text).
  - **Phase III — Top-Down Classifier-Guided Synthesis & Multi-Parent Matching (Algorithm 3, Sections 4.3.2–4.3.3):**
    - **Root tables:** Sampled unconditionally from $p_{T_j}$ to produce synthetic $(\tilde{Y}; \tilde{C})$.
    - **Child tables (top-down topological order):** For each synthesized parent latent $\tilde{c}_{i,j} \in \tilde{C}_{i,j}$, first sample group size $\tilde{s} \sim p(s \mid \tilde{c}_{i,j})$, then draw $\tilde{s}$ child rows via **classifier-guided DDPM reverse sampling**:
      $$\boldsymbol{x}_t \mid \boldsymbol{c} \sim \mathcal{N}\!\left(\boldsymbol{\mu}_{\phi, t+1} + \eta \boldsymbol{\Sigma}_{\phi, t+1} \boldsymbol{g}_{\psi, t+1},\; \boldsymbol{\Sigma}_{\phi, t+1}\right), \quad \boldsymbol{g}_{\psi, t+1} = \nabla_{\boldsymbol{x}_{t+1}} \log p_\psi(\boldsymbol{c} \mid \boldsymbol{x}_{t+1})$$
      where $\eta$ is the classifier gradient scale (default $\eta = 1$ across all 5 datasets; tuned range $[0.5, 2]$).
    - **Multi-parent dilemma — ANN Matching (Section 4.3.3):** When child table $X$ has multiple parents $Y_1, \ldots, Y_q$ (e.g., *Berka* `Disposition` with parents `Account` and `Client`), top-down synthesis produces $q$ divergent synthetic copies $\tilde{X}_1, \ldots, \tilde{X}_q$, each carrying foreign keys to its respective parent. ClavaDDPM reconciles them via **approximate nearest neighbor (ANN) search** (implemented with **FAISS** in a non-unique matching setup; Appendix E, p. 22) to pair close records $\tilde{x}_1 \in \tilde{X}_1, \tilde{x}_2 \in \tilde{X}_2$ approximating the intersection of $p(x \mid y_1)$ and $p(x \mid y_2)$, combining them via $\tilde{x} = f(\tilde{x}_1, \tilde{x}_2)$ (described only as *"an interpolation between two data points in practice"* — exact distance metric, scaling, interpolation weights, and handling of $>2$ parents or mismatched table sizes $|\tilde{X}_1| \neq |\tilde{X}_2|$ are unspecified in text).
    - **Post-synthesis:** Synthetic latent columns are stripped from all augmented tables $\tilde{T}_j$ to obtain $\tilde{R}_j$.
- **Length / Cardinality / Extrapolation Contract:**
  - Not a sequential/time-series model; operates over **relational foreign-key groups** of arbitrary variable cardinality $s_j \ge 0$ (no fixed sequence length $W$, no explicit temporal ordering within a group — child rows are exchangeable/i.i.d. given latent $c_j$, so temporal autocorrelation inside a parent's child group is NOT modeled!).
  - Synthetic table sizes: root table sizes $|\tilde{R}_j|$ are not explicitly specified in Algorithm 3 (presumably matched to $|R_j|$); child table sizes equal $\sum_j \tilde{s}_j$ sampled from $p(s \mid \tilde{c}_j)$.
- **Parameter Count & NFE:**
  - **Parameter count:** **Not reported** in the paper (depends on table input dimension $d$ and number of clusters $k$; the core 6-layer diffusion MLP has ~4.2M hidden-to-hidden weights per table, plus ~1.4M hidden-to-hidden weights per classifier MLP per FK edge).
  - **NFE (Number of Function Evaluations):** **Not explicitly termed "NFE"**; diffusion timesteps are set to **`2000`** (Appendix C.3.2) with standard DDPM reverse transitions (no DDIM/strided sampling mentioned), implying **2000 diffusion evaluations + 2000 classifier gradient evaluations per guided child-table sample** (and 2000 diffusion evaluations per root-table sample).
- **Complexity & Runtime Claims (Section 5.2 & Appendix E, Eqs. 13–17):**
  - Total complexity for $m$ tables, $n$ FK constraints, $p$ rows per table: $n\bigl(c_{\text{GMM}}(p) + c_{\text{class}}(p) + c_{\text{syn}}(p) + c_{\text{ANN}}(p)\bigr) + m\, c_{\text{diff}}(p)$. Dominated by Phase 2 diffusion training ($m$) and Phase 3 synthesis ($n$); FAISS ANN matching is claimed negligible.
  - All ClavaDDPM experiments complete **within 2 days** on 1× NVIDIA A6000 GPU + 32 CPU cores (vs. 7-day TLE for `ST-TabDDPM` and `D-TabDDPM` on *Instacart 05* and *Movie Lens*).

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (7 Total — All Extracted Verbatim to `tables_paper/`)

| # | LaTeX Label & Source | PDF Page | CSV File | Contents & Scope |
| :---: | :--- | :---: | :--- | :--- |
| **Table 1** | `table:end2end` (`evaluation.tex:92-139`) | p. 9 | [table_1.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/12_clavaddpm/tables_paper/table_1.csv) | End-to-end multi-relational benchmark: **5 datasets** (`California`, `Instacart 05`, `Berka`, `Movie Lens`, `CCS`) × **9 models** (`PrivLava`, `SDV`, `ST-CTGAN`, `ST-TabDDPM`, `ST-ClavaDDPM`, `D-CTGAN`, `D-TabDDPM`, `D-ClavaDDPM`, `ClavaDDPM`) × statistical metrics (`CARDINALITY`, `1-WAY`, `0-HOP`..`3-HOP`, `AVG 2-WAY`), `mean ± SD` (`0–100%`), `DNC`/`TLE` preserved verbatim. |
| **Table 2** | `table:ablation` (`evaluation.tex:157-177`) | p. 10 | [table_2.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/12_clavaddpm/tables_paper/table_2.csv) | Ablation study on **Berka**: Default (`k=20, λ=1.5, η=1`) vs. `k ∈ {1, 1000}`, `λ ∈ {0, 10, 100}`, `η ∈ {0, 2}`, and `No Matching` across all statistical metrics + `AVG AGREE-RATE`. |
| **Table 3** | `tab:notation` (`appendix.tex:7-46`) | p. 15 | [table_3.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/12_clavaddpm/tables_paper/table_3.csv) | Reference notation summary (15 symbols). |
| **Table 4** | `table:specifics` (`appendix.tex:151-165`) | p. 17 | [table_4.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/12_clavaddpm/tables_paper/table_4.csv) | Dataset metadata (`# Tables`, `# Foreign Key Pairs`, `Depth`, `Total # Attributes`, `# Rows in Largest Table`) for all 5 datasets (note typo `Intacart 05` verbatim). |
| **Table 5** | `table:hyperparams` (`appendix.tex:209-220`) | p. 19 | [table_5.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/12_clavaddpm/tables_paper/table_5.csv) | ClavaDDPM hyperparameters (`Num Clusters k`, `Parent Scale λ`, `Classifier Scale η`) per dataset. |
| **Table 6** | `table:high_level` (`appendix.tex:269-291`) | p. 21 | [table_6.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/12_clavaddpm/tables_paper/table_6.csv) | High-order single-table metrics (`α-PRECISION`, `β-RECALL`, `C2ST`, `AVG F1`, `AVG R2`) on **California** (`Household` & `Individual`) across all 9 models. |
| **Table 7** | `table:privacy` (`appendix.tex:298-310`) | p. 21 | [table_7.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/12_clavaddpm/tables_paper/table_7.csv) | Privacy sanity check: Median DCR (`DCR-SMOTE` vs. `DCR-ClavaDDPM`, no SDs) on 4 tables (`Household`, `Individual`, `Transaction`, `Order`). |

#### Compiled Figures (4 Total / 7 Visual Panels) & Algorithms (3 Total)

- Full extraction of all 4 compiled figures (plus inventory of all 16 source image assets in `tex_src/` and separation of text/caption vs. visual plot-read values) is documented in [figures_paper.md](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/12_clavaddpm/figures_paper.md):
  - **Figure 1** (`fig:Berka_DB`, p. 3, `Berka.eps`): *Berka* sample tables (`Loan`, `Account`, `Demographic`) and 8-table, 8-edge, depth-4 FK DAG.
  - **Figure 2** (`fig:overview`, p. 15, `ClavaDDPM-overview.eps`): Two-table ClavaDDPM 8-step schematic (`Account` → `Demographic`).
  - **Figure 3** (`fig:various_k`, p. 20, `various_k.eps`): *Berka* `AVG 2-way (%)` vs. $k \in \{1, 10, 25, 50, 100, 500, 1000, \infty\}$ with printed `mean ± SD` labels (contains major `k=25` vs. `k=20` anomaly).
  - **Figure 4** (`fig:privacy`, p. 21, `household.eps`, `individual.eps`, `trans.eps`, `order.eps`): Log-scale DCR histograms for `clava` vs. `smote` on 4 tables (reveals $\sqrt{m}$ Euclidean spike lattice on `Individual`/`Household` and `> 2.5×10^4` bin-0 count on `Order`).
- **Compiled Algorithms (Appendix B.2, pp. 16–17):**
  - **Algorithm 1** (`alg:clustering`): Latent learning and table augmentation (bottom-up topological order).
  - **Algorithm 2** (`alg:training`): Diffusion, classifier, and conditional group-size training.
  - **Algorithm 3** (`alg:synthesis`): Top-down classifier-guided synthesis and multi-parent `MATCHING`.

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### A. Datasets (Exact Roster: 5 Relational Databases — *No Walmart*)

> **Important Roster Note:** `arXiv:2405.17724v2` evaluates **5** relational datasets: **`California`**, **`Instacart 05`**, **`Berka`**, **`Movie Lens`**, and **`CCS`**. **`Walmart` is NOT evaluated or mentioned anywhere in this paper.**

| Dataset | Cited Source | # Tables | # FK Pairs | Max Depth | Total # Attrs | # Rows in Largest Table | Schema / Table Details Disclosed in Paper |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **California** | IPUMS International v7.3 (`center2020integrated`, 2020) | 2 | 1 | 2 | 15 | 1,690,642 | Parent: `Household`; Child: `Individual` (named in App. C.3.3 & D.3). Exact per-table column splits/types and `Household` row count **not disclosed**. |
| **Instacart 05** *(typo `Intacart 05` in Table 4)* | Kaggle Instacart Market Basket Analysis (`instacart-market-basket-analysis`, 2017), 5% downsampled | 6 | 6 | 3 | 12 | 1,616,315 | Downsampling procedure (user-level vs. order-level vs. random row 5%?), table names, DAG edges, and per-table row/column counts **not disclosed**. |
| **Berka** *(ablation dataset)* | PKDD 2000 Financial Discovery Challenge (`berka2000guide`, 2000) | 8 | 8 | 4 | 41 | 1,056,320 | Full 8-node, 8-edge DAG shown in **Fig. 1**: `Account → Demographic`, `Client → Demographic`, `Transaction → Account`, `Order → Account`, `Loan → Account`, `Disposition → Account`, `Disposition → Client`, `Credit Card → Disposition`. `Account` domain size stated as `> 11,000` (Sec. 4.1, p. 5). Exact per-table row counts and column lists **not disclosed**. |
| **Movie Lens** | Schulte et al. (2016) & CTU Prague Relational Learning Repository (`motl2015ctu`, 2015) | 7 | 6 | 2 | 14 | 996,159 | Described as exhibiting complex multi-parent and multi-children structures. Table names, DAG edges, and per-table row/column counts **not disclosed**. |
| **CCS** | CTU Prague Relational Learning Repository (`motl2015ctu`, 2015) — Czech debit card company | 5 | 4 | 2 | 11 | 383,282 | Described as exhibiting complex multi-parent and multi-children patterns. Table names, DAG edges, and per-table row/column counts **not disclosed**. |

*(Note: `tex_src/appendix.tex:167` contains an unfulfilled author comment `% \xh{add the full schema of all datasets here.}` confirming schemas were omitted from the final paper.)*

#### B. Baselines & Ablation Variants (Appendix C.2 & C.3.2)

1. **`PrivLava`** (Cai et al., 2023): Marginal/graphical-model relational synthesizer under DP. Code is stated as *"not publicly available, and we directly followed the authors' settings"* (p. 19). Run in near-non-private mode with $\epsilon = 50$ (*"largest working privacy budget according to our experiments, where larger $\epsilon$ leads to failure"*). Datasets preprocessed specifically for PrivLava to have attribute domain sizes `< 200`. Converges only on *California*; reports `DNC` on all 4 larger datasets.
2. **`SDV`** (`HMASynthesizer`, Patki et al., 2016; DataCebo docs 2023): Default Gaussian Copula hierarchical synthesizer. Documented limitation: $\le 5$ tables and max depth $\le 2$; runs only on *California* and *CCS*, reports `DNC` on *Instacart 05*, *Berka*, and *Movie Lens*.
3. **`Single-T` (`ST-CTGAN`, `ST-TabDDPM`, `ST-ClavaDDPM`)**: Trains/synthesizes each table independently, then assigns foreign keys to child table $\tilde{R}_c$ by randomly sampling group sizes from real $R_c$ (preserving marginal cardinality).
4. **`Denorm` (`D-CTGAN`, `D-TabDDPM`, `D-ClavaDDPM`)**: For each parent-child pair $(p, c)$, joins $R_{p,c}$, synthesizes $\tilde{R}_{p,c}$ with a single-table backbone, lexicographically sorts $\tilde{R}_{p,c}$ prioritizing parent columns, samples group sizes $\tilde{g}$ with replacement from real $R_c$, takes consecutive $\tilde{g}$ rows as a synthetic FK group (child rows get the same FK; one parent row randomly sampled from the group), and extends to multi-table databases *"the exact same way as in ClavaDDPM"*.
5. **Backbone hyperparameters:**
   - `TabDDPM` & `ClavaDDPM` backbones: MLP `512, 1024, 1024, 1024, 1024, 512`, `T = 2000`, `lr = 6e-4`, `100,000` iters (*California*) / `200,000` iters (others).
   - `CTGAN`: SDV library interface, default settings (`G/D lr = 2e-4`, `300` epochs).
   - `SMOTE` (Appendix D.4): Used only for privacy DCR sanity check (Table 7 / Fig. 4).
   - `No Matching` / `Random matching` (Table 2, Appendix C.2): On *Berka*'s multi-parent `Disposition` table, keeps $\tilde{R}_{D,A}$ (conditioned on `Account`) and randomly assigns `(D, C)` foreign keys from $\tilde{R}_{D,C}$ (conditioned on `Client`) to $\tilde{R}_{D,A}$.

#### C. Preprocessing, Scaling, Missingness & Post-Processing (Paper Claims vs. Omissions)

- **Explicitly stated:**
  - Primary keys and foreign keys are treated as row identifiers and excluded from feature modeling (Section 3, p. 3).
  - Categorical columns (and cluster labels $C$) are mapped to integer values $E: C \to \{0, \ldots, m-1\}$ for unified Gaussian diffusion (Section 4.3.2, p. 7).
  - For **PrivLava only**, datasets are preprocessed to restrict attribute domain sizes to `< 200` (Appendix C.3.2, p. 18).
- **Completely UNSPECIFIED in the paper (must inspect in Stage 2):**
  - Numerical scaling/normalization (e.g., `QuantileTransformer` inherited from TabDDPM vs. `MinMaxScaler` vs. `StandardScaler`? And how is it applied during GMM clustering vs. DDPM training vs. FAISS matching vs. DCR computation?).
  - Missing-value (`NaN`) handling/imputation (e.g., *Berka* `Transaction` / `Account` / `Loan` and `CCS` commonly contain missing values — how are they encoded?).
  - Date/timestamp column preprocessing (e.g., `Account.Date` in *Berka* Fig. 1).
  - Rare-category grouping or unseen-category handling.
  - Inverse decoding/clamping/rounding of continuous Gaussian diffusion outputs back to discrete label-encoded integers $\{0, \ldots, m-1\}$ and integer numerical columns.

#### D. Split Topology & Authors' Exact Motivation

ClavaDDPM uses **two distinct split topologies** across its paper experiments:

1. **Main End-to-End Multi-Relational Benchmark (Table 1), Ablations (Table 2, Fig. 3), and Privacy DCR Check (Table 7, Fig. 4):**
   - **Split Classification:** **`RELATIONAL_RDB` / `NO_HOLDOUT_POPULATION`**
   - **Paper Evidence & Motivation:** Neither Section 5.1–5.3 nor Appendix C–D mentions any train/test split for the main statistical benchmark (`Cardinality`, `1-way`, `0..3-hop`, `Avg 2-way`) or the DCR sanity check. Models appear to be trained on the full relational database $\mathcal{R}$ and evaluated against the full real database $\mathcal{R}$ to preserve intact foreign-key graphs and multi-hop join populations. *(Stage 2 must verify whether Table 1 and Table 7 actually fit on 100% of rows or use a hidden holdout split.)*

2. **High-Order Single-Table Evaluation — MLE on *California* (Table 6, Appendix C.3.3 & D.3):**
   - **Split Classification:** **`RELATIONAL_RDB` + `ENTITY_HOLDOUT` (Foreign-Key-Preserving Parent-Level 90% / 10% Split)**
   - **Authors' Exact Motivation (verbatim from Appendix C.3.3, `appendix.tex:231`, PDF p. 19):**
     > *"To evaluate the single-table MLE on synthetic data generated from multi-table synthesis process, instead of performing an independent train-test split on each table, we split by foreign key relationship. e.g. for California dataset, we first perform a random 90%, 10% split on the parent table Household, and then we follow the foreign key constraints to assign corresponding child rows, i.e. Individuals to the corresponding buckets. Note that although this splitting method does not lead to the same train/test ratio on child table, we consider such sampling to be foreign key relationship preserving, which is a more important property in the context of multi-table synthesis."*
   - **Additional motivation for all-column MLE (Appendix C.3.3, p. 19):** Because none of the 5 real-world relational databases comes with a designated downstream target column—and knowing the target column in advance would introduce task-specific inductive bias—the authors train an XGBoost predictor for *every* column in turn using all remaining columns, averaging $R^2$ over numerical targets and $F_1$ over categorical targets on the 10% holdout set (following TabSyn [50]).
   - **Ambiguity for Stage 2:** The paper does NOT state *(i)* whether the models evaluated in Table 6 were retrained strictly on the 90% training split (or if Table 1 models trained on 100% were reused, which would leak the 10% holdout), *(ii)* whether `α-precision`, `β-recall`, and `C2ST` in Table 6 are scored against the 10% holdout or 90% train / 100% table, or *(iii)* what random seed governs the 90/10 parent split.

#### E. Evaluation Protocol & Metrics

- **Statistical Utility Metrics (Section 5.1, Tables 1 & 2):**
  - **1) `Cardinality` ($\uparrow$):** Complement of KS/TV distance between real and synthetic foreign-key group size distributions.
  - **2) `1-way` ($\uparrow$):** Column-wise marginal density estimation across every column of all tables: $1 - D_{\text{KS}}(P\|Q)$ for numerical columns and $1 - D_{\text{TV}}(P\|Q)$ for categorical columns (footnote 3, p. 8).
  - **3) `$k$-hop` pair-wise column correlation ($\uparrow$):** Pairwise column correlations between columns separated by $k$ hops in $\mathcal{G}$ ($0$-hop = intra-table column pairs; $1$-hop = parent–child column pairs; $2$-hop = grandparent–grandchild; $3$-hop = depth-4 tables e.g. `Credit Card`–`Demographic` in *Berka*). Uses KS/TV complement (exact pair-correlation estimator — e.g., SDMetrics `ColumnPairTrends` correlation similarity for num–num vs. 2D contingency TV for cat–cat and discretized num–cat — is NOT specified in text!).
  - **4) `AVG 2-WAY` ($\uparrow$):** Described as *"the average of all $k$-hop column-pair correlations, taking into consideration of both short-range ($k=0$) and longer-range ($k>0$) dependencies."* Programmatic regression across all models in Tables 1 and 2 proves this is **NOT** the unweighted macro-average across hop levels $k$, but a **fixed hop-weighted (micro) average** across all evaluated column pairs (see Anomaly #4 below).
  - **5) `AVG AGREE-RATE` (diagnostic, Table 2 & Appendix D.1, Eqs. 11–12):** $A(g) = m_g / |g|$ per FK group ($m_g$ = count assigned to mode cluster in group $g$), averaged over groups $A_{\text{AVG}} = \frac{1}{|G|} \sum_{g \in G} A(g)$, then averaged across tables.
- **High-Order Single-Table Metrics (Appendix C.3.3 & D.3, Table 6, *California* only):**
  - **`α-precision` & `β-recall` ($\uparrow$):** Sample fidelity and diversity (Alaa et al., 2022), following TabSyn.
  - **`C2ST` ($\uparrow$):** Logistic regression classifier distinguishing real vs. synthetic rows; higher (~100%) indicates greater indistinguishability (exact transformation from classifier ROC-AUC/accuracy to `0–100%` is unspecified, likely SDMetrics `LogisticDetection`).
  - **`MLE` (`AVG F1` & `AVG R2`, $\uparrow$):** All-column XGBoost (hyperparameters unspecified), training on synthetic data and testing on the 10% FK-preserved holdout set.
- **Privacy Sanity Check (Appendix D.4, Table 7 & Fig. 4):**
  - **Median DCR ($\uparrow$ for privacy)** and log-scaled DCR histograms comparing ClavaDDPM vs. SMOTE on `Household`, `Individual`, `Transaction`, `Order`. Exact distance metric (visually $L_2$ with binary/one-hot mismatch lattice from Fig. 4b), normalization, and holdout vs. train reference set are unspecified.
- **Replicates / Seeds & Hardware:**
  - Section 5.1 (p. 8): *"The reported results are averaged over 3 randomly sampled synthetic data."*
  - Checklist Item 7 (p. 25): *"We repeat experiments for each configuration three times and report their averaged performance with standard deviations."* (Ambiguity: 3 draws from 1 trained model vs. 3 full end-to-end training runs; see Anomaly #6.)
  - Hardware: 1× NVIDIA A6000 GPU + 32 CPU cores; hard **7-day** timeout (`TLE`).

---

### 1.5 Paper-Internal Anomalies & Stage 2 Forensic Checklist

Every anomaly below was detected strictly from `arXiv:2405.17724v2` (PDF + `.tex` + figures) and must be resolved in Stage 2:

1. **Dataset Roster Clarification (`CCS` vs. `Walmart`):** The paper evaluates `California`, `Instacart 05` (misspelled `Intacart 05` in Table 4), `Berka`, `Movie Lens`, and **`CCS`**. `Walmart` does not appear in this paper.
2. **Severe Cluster-Count Contradiction on *Berka* (`k = 20` vs. `k = 25`):** Table 2 (`Default: k=20, λ=1.5, η=1`), Table 5 (`Berka: k=20`), Section 5.3 text (`k=20`), and Appendix D.1 text (`20 clusters`) all report *Berka* default `AVG 2-WAY = 89.21 ± 1.95` at **`k = 20`**. Yet **Figure 3** (`various_k.eps` / `various_k.png`, p. 20) omits `k = 20` entirely and plots the exact same value **`89.21 ± 1.95`** at **`k = 25`**! Also Figure 3 is non-monotonic (`89.21%` at `k=25` → dip to `84.70%` at `k=100` → rebound to `87.81%` at `k=∞`), undermining Appendix D.2's "binary search" claim.
3. **Metric Scale Contradiction (`[0, 1]` vs. `0–100%`):** Section 5.1 (p. 8) defines KS/TV complements as *"ranging from 0 (the worst utility) to 1 (the best utility)"*, whereas Tables 1, 2, 6, and Figure 3 actually report percentage-scaled values (`×100`, `[0, 100]`, with `AVG R2` negative down to `-167.24 ± 6.42`).
4. **Undisclosed `AVG 2-WAY` Hop Weights:** Least-squares verification across all models in Tables 1 and 2 proves `AVG 2-WAY` is a **constant weighted linear combination** of the per-hop means (max residual $\le 0.011$ across all 15 *Berka* rows and all 5 datasets):
   - *California*: `[0.500, 0.500]` (exact `1:1` — curious given 15 total attributes in Table 4, since no integer partition $a+b=15$ yields $\binom{a}{2}+\binom{b}{2} = ab$!)
   - *Instacart 05*: `[0.261, 0.565, 0.174]` ($\approx 6:13:4$)
   - *Berka*: `[0.261, 0.219, 0.470, 0.049]`
   - *Movie Lens*: `[0.367, 0.633]` ($\approx 11:19$)
   - *CCS*: `[0.273, 0.727]` ($\approx 3:8$)
   Stage 2 must inspect the exact aggregation code (column-pair micro-average vs. table-pair average, and why *California* has exact `0.500:0.500`).
5. **Selective "Best Baseline" Claim in Section 5.2 (`20.24%` on *Berka* 3-hop):** Section 5.2 (p. 8) claims ClavaDDPM (`87.27`) *"exceeds the best baseline by 20.24% on 3-hop correlations"*. Arithmetic check: $(87.27 - 72.58) / 72.58 = 20.24\%$ compares against `ST-CTGAN` (`72.58`), silently excluding `ST-ClavaDDPM` (`75.56`, against which the gain is `15.50%`), whereas Appendix D.3 explicitly qualifies `"best baseline without ClavaDDPM backbone"`. *(All other prose percentages—`58.29%` on Instacart 05 2-hop, `16.70%` matching ablation on Berka 3-hop, `13.07%` Individual R2 vs. PrivLava, `7.65%` Individual $\beta$-recall—check out within 0.01%.)*
6. **Replicate Semantics & Suspicious `± 0.00` Standard Deviations:**
   - Section 5.1 says *"averaged over 3 randomly sampled synthetic data"* (implying 1 trained model, 3 draws), whereas Checklist Item 7 says *"repeat experiments for each configuration three times"*.
   - In Table 2, `AVG AGREE-RATE` (a Phase I clustering statistic unaffected by $\eta$ or matching, as the caption explicitly states) varies across `Default` (`81.12 ± 0.99`), `η=0` (`81.32 ± 0.80`), `η=2` (`81.37 ± 1.09`), and `No Matching` (`80.88 ± 0.58`) — proving Table 2 re-ran GMM clustering 3 times per column!
   - Conversely, in Table 1 & Table 6, `SDV` on *California* reports **`± 0.00` on every single Table 1 metric** (yet `± 8.40` and `± 9.62` on *CCS*!), `ST-TabDDPM` / `D-TabDDPM` report `± 0.00` on `CARDINALITY` across *California*, *Berka*, and *CCS*, and `ST-ClavaDDPM` reports `± 0.00` on several `1-WAY`, `0-HOP`, `C2ST`, and `AVG R2` entries. Stage 2 must check whether fixed seeds or single-run evaluation produced `± 0.00`.
7. **Pseudocode / Notation Contradictions in Algorithm 1–2 & Equations:**
   - **Algorithm 1 vs. Algorithm 2 contradiction (`appendix.tex:77-105`):** Algorithm 1 initializes $T'_i \gets R_i$ (raw table) and only appends $R_i$'s own parent latent $C_{i,j}$ to $T'_i$ (line 6), while appending $R_i$'s children's latents only to $T_i$ (line 5). Yet Algorithm 2 prose (`appendix.tex:92`) claims $T'_i$ contains *"all remaining columns... (including the augmented latent columns corresponding to $R_i$'s children)"*!
   - **Parameter-symbol swap:** Section 4.3.2 (`clavaddpm.tex:414`) and Algorithm 2 (`appendix.tex:92, 104`) write the classifier as $p_\phi(c \mid x)$ instead of $p_\psi(c \mid x)$ ($\phi$ is the child diffusion model in Table 3 and Section 4.1).
   - **Reverse-step notation bug (`clavaddpm.tex:396-398`):** Writes $\boldsymbol{x}_t \sim \mathcal{N}(\boldsymbol{x}_{t+1}; \boldsymbol{\mu}_{\phi,t+1}, \boldsymbol{\Sigma}_{\phi,t+1})$ instead of $\mathcal{N}(\boldsymbol{\mu}_{\phi,t+1}, \boldsymbol{\Sigma}_{\phi,t+1})$.
   - **MLE regression typo (`appendix.tex:229`):** *"For **categorical** target columns, we perform regression and evaluate $R^2$, and for **categorical** target columns we perform classification and evaluate $F_1$."* (First "categorical" should be "numerical".)
   - **Complexity typo (Eq. 17, `appendix.tex:366`):** Renders $c_{\text{GMM}(p)+c_{\text{class}}}(p)$ instead of $c_{\text{GMM}}(p) + c_{\text{class}}(p)$, and Phase 3 omits root-table synthesis cost.
8. **Missing Dataset Schemas & Preprocessing Specifications:** Full schemas, table names (for *Instacart 05*, *Movie Lens*, *CCS*), per-table row counts, column data types, continuous scaling, missing-value imputation, integer decoding/rounding, DDPM optimizer/batch size/noise schedule, and multi-parent FAISS interpolation formula $f(\tilde{x}_1, \tilde{x}_2)$ are all absent from the paper (and `appendix.tex:167` still has `% \xh{add the full schema of all datasets here.}`).
9. **Unexplained Baseline Collapses in Table 1:**
   - All three `Denorm` baselines (`D-CTGAN`, `D-TabDDPM`, `D-ClavaDDPM`) collapse to **`~26.7–27.0%` `CARDINALITY`** on *CCS* despite sampling group sizes from real tables, and `D-CTGAN` / `D-ClavaDDPM` score **`0.00 ± 0.00`** on *Instacart 05* `2-HOP`.
   - `ST-TabDDPM` scores `68.29 ± 0.00` on *Berka* `CARDINALITY` despite `Single-T` sampling group sizes from the real table (whereas `ST-CTGAN` gets `96.08` and `ST-ClavaDDPM` gets `97.06`).
10. **Privacy Table 7 & Figure 4 Ambiguities:**
    - Does not state which dataset `Transaction` and `Order` come from; in Figure 4(d) (`Order`), bin 0 alone holds **`~2.5 × 10^4`** SMOTE records (far larger than *Berka*'s `Order` table, suggesting *Instacart 05* `orders` or a fixed synthetic sample size!).
    - Does not state the DCR distance metric/scaling (though Figure 4b's exact $\sqrt{1}, \sqrt{2}, \sqrt{3}, \sqrt{4}$ spikes strongly imply $L_2$ distance with unit-norm categorical mismatch indicators) or report SDs.
11. **No Public Code URL in arXiv v2 & Checklist Item 15 Mismatch:** No repository URL appears in `2405.17724v2` (only supplementary material claim in Checklist Item 5); Checklist Item 15 (IRB approval) checks `[Yes]` while justifying *"does not involve crowdsourcing nor research with human subjects"* (should be `[NA]`).

---

## Stage 2: Official Repository Forensic Audit

*TBD in Stage 2.*

---

## Stage 3: Paper-vs-Repo Discrepancy Log

*TBD in Stage 3.*

---

## Stage 4: Split Motivation & DISB Adaptation Decision

*TBD in Stage 4.*

---

## Stage 5: Reproducibility Verdict (Per Experiment)

*TBD in Stage 5.*
