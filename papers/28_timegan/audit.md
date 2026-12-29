# Paper Audit: TimeGAN (`28_timegan`)

* **Paper ID:** `28_timegan` (Category C, Roster #28)
* **Title:** *Time-series Generative Adversarial Networks*
* **Venue Audited:** 33rd Conference on Neural Information Processing Systems (NeurIPS 2019), Vancouver, Canada (`neurips2019_timegan.pdf`, 11 pages; Supplementary Materials `NeurIPS_TimeGAN_Appendix_equal_contrib.pdf`, 7 pages).
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed before repository inspection; Stages 2–5 verified against the canonical author GitHub mirror `jsyoon0823/TimeGAN` (`8f6181cb`; paper-claimed Bitbucket URL returned `HTTP/2 410 Gone`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local PDF files (`neurips2019_timegan.pdf` and `NeurIPS_TimeGAN_Appendix_equal_contrib.pdf`, unpacked from `neurips2019_timegan_supp.zip`). No GitHub/Bitbucket repositories or external web resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `yoon2019timegan`).
* **Authors:** Jinsung Yoon* (`jsyoon0823@g.ucla.edu`, University of California, Los Angeles, USA), Daniel Jarrett* (`daniel.jarrett@maths.cam.ac.uk`, University of Cambridge, UK), Mihaela van der Schaar (`mv472@cam.ac.uk`, `mihaela@ee.ucla.edu`, University of Cambridge, UK; University of California, Los Angeles, USA; Alan Turing Institute, UK). (`*` indicates equal contribution.)
* **Funding Acknowledgements (Main p. 9):** National Science Foundation (NSF grants `1407712`, `1462245`, and `1533983`) and US Office of Naval Research (ONR).
* **Venue & File Provenance:**
  * Main paper (`neurips2019_timegan.pdf`, 11 pages; pp. 1–9 main body + pp. 9–11 references): footer states *"33rd Conference on Neural Information Processing Systems (NeurIPS 2019), Vancouver, Canada."* PDF metadata shows `PyPDF2` / `macOS 10.15 Quartz PDFContext` and `OmniGraffle 6.4` (`Diagrams 2.graffle` by Dan Jarrett).
  * Supplementary Materials (`NeurIPS_TimeGAN_Appendix_equal_contrib.pdf`, 7 pages; pp. 1–5 appendix + pp. 6–7 separate bibliography): compiled with `pdfTeX-1.40.18` / `LaTeX with hyperref package`. Carries the same NeurIPS 2019 footer, yet p. 2 retains pre-acceptance prose (*"source code will be made available after acceptance"*), whereas the camera-ready main paper (p. 7) supplies the Bitbucket implementation URL.
* **Paper-Claimed Code & Dataset URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Primary Model Implementation (Main Paper, Section 5 p. 7):** `https://bitbucket.org/mvdschaar/mlforhealthlabpub/src/master/alg/timegan/` (no license stated in paper or appendix).
  * **Dataset Download URLs (Embedded `/URI` hyperlinks behind the text `LINK` in Appendix p. 3):**
    * **Google Stocks:** `https://finance.yahoo.com/quote/GOOG/history?p=GOOG`
    * **UCI Appliances Energy Prediction:** `https://archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction`
    * *(Sines is simulated synthetically; Events is a private lung cancer pathways dataset with no public URL.)*
  * **Baseline Implementation Repositories (Appendix pp. 2–3):**
    * `C-RNN-GAN` [4]: `https://github.com/olofmogren/c-rnn-gan`
    * `RCGAN` [5]: `https://github.com/ratschlab/RGAN`
    * `T-Forcing` [16]: `https://github.com/snowkylin/rnn-handwriting-generation`
    * `P-Forcing` [2]: `https://github.com/anirudh9119/LM_GANS`
    * `WaveNet` [21]: `https://github.com/ibab/tensorflow-wavenet`
    * `WaveGAN` [22]: `https://github.com/chrisdonahue/wavegan`

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * TimeGAN is a **latent-space recurrent Generative Adversarial Network jointly trained with an autoencoder (embedding + recovery networks) and a stepwise autoregressive supervised transition loss**.
  * **Motivation (Sections 1 & 3, pp. 1–3):** Standard sequential GANs optimize only the global sequence-level divergence $\min_{\hat{p}} D(p(\mathbf{S}, \mathbf{X}_{1:T}) \,\|\, \hat{p}(\mathbf{S}, \mathbf{X}_{1:T}))$ (Eq. 1, Jensen-Shannon divergence under an ideal discriminator), which may fail to preserve stepwise temporal dynamics. Autoregressive models optimize local conditionals $\min_{\hat{p}} D(p(\mathbf{X}_t \mid \mathbf{S}, \mathbf{X}_{1:t-1}) \,\|\, \hat{p}(\mathbf{X}_t \mid \mathbf{S}, \mathbf{X}_{1:t-1}))$ (Eq. 2, KL divergence via maximum likelihood), but are deterministic and cannot unconditionally sample new sequences. TimeGAN combines both objectives inside a jointly learned lower-dimensional latent embedding space.
  * **Transported object:** Continuous normalized feature vectors $(\mathbf{s}, \mathbf{x}_{1:T}) \in [0, 1]^{d_{\mathcal{S}}} \times [0, 1]^{T \times d_{\mathcal{X}}}$ (min-max scaled to $[0, 1]$ per Appendix p. 2; discrete event types in `Events` are represented as one-hot vectors alongside irregular event timings per Main p. 8). Adversarial generation and discrimination operate on lower-dimensional latent codes $(\mathbf{h}_{\mathcal{S}}, \mathbf{h}_{1:T})$ rather than raw features.
* **Static + Temporal Problem Formulation (Section 3, p. 3):**
  * Formalizes mixed data tuples $(\mathbf{S}, \mathbf{X}_{1:T}) \sim p$ with static features $\mathbf{s} \in \mathcal{S}$, temporal features $\mathbf{x}_{1:T} \in \prod_{t=1}^T \mathcal{X}$, and random sequence length $T$ absorbed into $p$; training set $\mathcal{D} = \{(\mathbf{s}_n, \mathbf{x}_{n, 1:T_n})\}_{n=1}^N$.
  * **Empirical scope note:** Despite this static+temporal formulation and claiming `Mixed-variables ✓` in Appendix Table 1, **none of the empirical benchmarks in Section 5 include static features**; all evaluated datasets are purely temporal.
* **Four Network Components & Backbone Architecture (Sections 4.1–4.2, pp. 4–5; Appendix p. 2):**
  1. **Embedding Network $e : \mathcal{S} \times \prod_t \mathcal{X} \to \mathcal{H}_{\mathcal{S}} \times \prod_t \mathcal{H}_{\mathcal{X}}$ (Eq. 3):**
     $$\mathbf{h}_{\mathcal{S}} = e_{\mathcal{S}}(\mathbf{s}), \qquad \mathbf{h}_t = e_{\mathcal{X}}(\mathbf{h}_{\mathcal{S}}, \mathbf{h}_{t-1}, \mathbf{x}_t)$$
     Causal recurrent network (3-layer GRU per Appendix p. 2).
  2. **Recovery Network $r : \mathcal{H}_{\mathcal{S}} \times \prod_t \mathcal{H}_{\mathcal{X}} \to \mathcal{S} \times \prod_t \mathcal{X}$ (Eq. 4):**
     $$\tilde{\mathbf{s}} = r_{\mathcal{S}}(\mathbf{h}_{\mathcal{S}}), \qquad \tilde{\mathbf{x}}_t = r_{\mathcal{X}}(\mathbf{h}_t)$$
     Described as *"a feedforward network at each step"* in Main p. 4 (Appendix p. 2 does not specify `r`'s depth or whether `r` also uses a GRU).
  3. **Sequence Generator $g : \mathcal{Z}_{\mathcal{S}} \times \prod_t \mathcal{Z}_{\mathcal{X}} \to \mathcal{H}_{\mathcal{S}} \times \prod_t \mathcal{H}_{\mathcal{X}}$ (Eq. 5):**
     $$\hat{\mathbf{h}}_{\mathcal{S}} = g_{\mathcal{S}}(\mathbf{z}_{\mathcal{S}}), \qquad \hat{\mathbf{h}}_t = g_{\mathcal{X}}(\hat{\mathbf{h}}_{\mathcal{S}}, \hat{\mathbf{h}}_{t-1}, \mathbf{z}_t)$$
     Causal recurrent network (3-layer GRU per Appendix p. 2) generating directly in latent space. Noise specification: $\mathbf{z}_{\mathcal{S}}$ drawn from a **Gaussian distribution** and $\mathbf{z}_t$ from a **Wiener process** (Main pp. 4–5; note Main p. 6 writes $\mathbb{E}_{\mathbf{z}_t \sim \mathcal{N}}[\dots]$).
  4. **Sequence Discriminator $d : \mathcal{H}_{\mathcal{S}} \times \prod_t \mathcal{H}_{\mathcal{X}} \to [0, 1] \times \prod_t [0, 1]$ (Eq. 6):**
     $$\tilde{y}_{\mathcal{S}} = d_{\mathcal{S}}(\tilde{\mathbf{h}}_{\mathcal{S}}), \qquad \tilde{y}_t = d_{\mathcal{X}}(\overleftarrow{\mathbf{u}}_t, \overrightarrow{\mathbf{u}}_t)$$
     where $\overrightarrow{\mathbf{u}}_t = \overrightarrow{c}_{\mathcal{X}}(\tilde{\mathbf{h}}_{\mathcal{S}}, \tilde{\mathbf{h}}_t, \overrightarrow{\mathbf{u}}_{t-1})$ and $\overleftarrow{\mathbf{u}}_t = \overleftarrow{c}_{\mathcal{X}}(\tilde{\mathbf{h}}_{\mathcal{S}}, \tilde{\mathbf{h}}_t, \overleftarrow{\mathbf{u}}_{t+1})$ form a **bidirectional recurrent network** with a feedforward classification head (Main p. 5 & Fig. 2(a); Appendix p. 2 states 3-layer GRU without reiterating bidirectionality).
  * **Paper-Specified Dimensions & Activations (Appendix p. 2):**
    * Framework: **TensorFlow**.
    * Backbone: **3-layer GRUs** for embedding, generator, and discriminator.
    * Hidden state width: **$4 \times$ input feature dimension** (`hidden_dim = 4 * dim`).
    * Latent space dimension: **$0.5 \times$ input feature dimension** (`latent_dim = dim / 2` — produces non-integers `2.5` on `Sines` and `14.5` on `Energy`; rounding rule unspecified).
    * Activations: `tanh` hidden activation; `sigmoid` output layer activation constraining outputs to $[0, 1]$.
  * **Note on Supervisor Network:** In the NeurIPS 2019 paper (Eq. 9, Main Fig. 1(b), Main Fig. 2(a), Appendix Alg. 1), there is **NO separate fifth "Supervisor" network**; the stepwise supervised loss feeds real latent embeddings $\mathbf{h}_{\mathcal{S}}, \mathbf{h}_{t-1}$ directly into the **same** recurrent generator function $g_{\mathcal{X}}(\mathbf{h}_{\mathcal{S}}, \mathbf{h}_{t-1}, \mathbf{z}_t)$ in alternating closed-loop (teacher-forced) vs. open-loop (free-running) passes.
* **Three Loss Functions & Coupled Optimization (Section 4.3, pp. 5–6; Appendix Alg. 1, p. 4):**
  * **Reconstruction loss (Eq. 7):**
    $$\mathcal{L}_R = \mathbb{E}_{\mathbf{s}, \mathbf{x}_{1:T} \sim p}\left[\|\mathbf{s} - \tilde{\mathbf{s}}\|_2 + \sum_t \|\mathbf{x}_t - \tilde{\mathbf{x}}_t\|_2\right]$$
  * **Unsupervised adversarial loss (Eq. 8, open-loop synthetic codes vs. real codes):**
    $$\mathcal{L}_U = \mathbb{E}_{\mathbf{s}, \mathbf{x}_{1:T} \sim p}\left[\log y_{\mathcal{S}} + \sum_t \log y_t\right] + \mathbb{E}_{\mathbf{s}, \mathbf{x}_{1:T} \sim \hat{p}}\left[\log(1 - \hat{y}_{\mathcal{S}}) + \sum_t \log(1 - \hat{y}_t)\right]$$
  * **Stepwise supervised loss (Eq. 9, closed-loop teacher-forced real latents through $g_{\mathcal{X}}$):**
    $$\mathcal{L}_S = \mathbb{E}_{\mathbf{s}, \mathbf{x}_{1:T} \sim p}\left[\sum_t \|\mathbf{h}_t - g_{\mathcal{X}}(\mathbf{h}_{\mathcal{S}}, \mathbf{h}_{t-1}, \mathbf{z}_t)\|_2\right]$$
  * **Joint Optimization Objectives (Eqs. 10–11):**
    $$\min_{\theta_e, \theta_r}\; (\lambda \mathcal{L}_S + \mathcal{L}_R), \qquad \min_{\theta_g}\; \left(\eta \mathcal{L}_S + \max_{\theta_d} \mathcal{L}_U\right)$$
    Hyperparameters fixed across all Section 5 experiments: **$\lambda = 1$** and **$\eta = 10$** (claimed insensitive to $\lambda, \eta$ on p. 6).
  * **Omitted Optimization Details:** Neither Main nor Appendix specifies the exact optimizer (Alg. 1 writes generic "Stochastic Gradient Descent (SGD)"), learning rate $\gamma$, mini-batch size $n_{mb}$, total training iterations/epochs, stopping/convergence criterion, pre-training phase (Alg. 1 depicts a single joint loop with no warm-up/pre-training phases), discriminator-to-generator step ratio, dropout, weight decay, or gradient clipping.
* **Sequence Length & Sampling Contract:**
  * Sampling draws $(\mathbf{z}_{\mathcal{S}, n}, \mathbf{z}_{n, 1:T_n}) \sim p_{\mathcal{Z}_{\mathcal{S} \times \mathcal{X}}}$, rolls out $g$ autoregressively in latent space to produce $(\hat{\mathbf{h}}_{n, \mathcal{S}}, \hat{\mathbf{h}}_{n, 1:T_n})$, and decodes via recovery network $r$ to feature space $(\hat{\mathbf{s}}_n, \hat{\mathbf{x}}_{n, 1:T_n})$ (Appendix Fig. 1(b); Alg. 1 line 38 has a missing-hat typo).
  * For fixed-length datasets (`Sines`, `Stocks`, `Energy`), $T_n = 24$; for variable-length `Events` (avg length 58), the mechanism for sampling sequence lengths $T_n$ (e.g., empirical length resampling vs. end-of-sequence token) is not specified beyond writing $T_n$ as given in Alg. 1 lines 32–38.
  * Output domain is bounded to $[0, 1]$ by the final `sigmoid` activation (and mapped back via inverse min-max scaling if needed), preventing extrapolation outside the training min–max range.
* **Parameter Count & NFE / Forward Passes:**
  * **Parameter count:** Not reported in Main or Appendix (scales quadratically with `hidden_dim = 4 × dim` inside the 3-layer GRUs, varying sharply from `dim = 5` on Sines to `dim = 54` on Events).
  * **NFE / Forward passes:** Single recurrent unroll of length $T$ through $g$ followed by per-step decoding through $r$ at generation time (no iterative diffusion/ODE steps). Training requires two forward passes through $g$ per step (open-loop on $\hat{\mathbf{h}}_{1:t-1}$ for $\mathcal{L}_U$, closed-loop on $\mathbf{h}_{1:t-1}$ for $\mathcal{L}_S$), plus forward passes through $e$, $r$, and $d$ (on both real and synthetic codes).

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (5 Tables Total — 3 Main Paper + 2 Appendix)

All 5 tables have been extracted verbatim into RFC-4180 CSV files under `tables_paper/` and validated via `python3 -B` + `csv.reader`:

| Table # | CSV File | PDF Location | Rows (Data) | Columns | Contents & Key Notes |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **Main Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Main §5.1, p. 7 | 14 | 9 | Autoregressive Multivariate Gaussian (`AR(1)`): 7 models × 2 metrics (`Discriminative Score`, `Predictive Score`) across 3 temporal corr. $\phi \in \{0.2, 0.5, 0.8\}$ (at $\sigma=0.8$) and 3 feature corr. $\sigma \in \{0.2, 0.5, 0.8\}$ (at $\phi=0.8$). Exact `mean±SD`; omits `Original` row. |
| **Main Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | Main §5.2, p. 8 | 15 | 7 | Multiple Time-Series Datasets (`Sines`, `Stocks`, `Energy`, `Events`): 7 models × 2 metrics + `Original` row under `Predictive Score` (`mean±SD`). |
| **Main Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | Main §5.3, p. 9 | 8 | 7 | Source-of-Gain Ablation on `Sines`, `Stocks`, `Energy`, `Events`: `TimeGAN`, `w/o Supervised Loss` ($\lambda=\eta=0$), `w/o Embedding Net.`, `w/o Joint Training` ($\lambda=0$) × 2 metrics (`mean±SD`). |
| **Appendix Table 1** | [`tables_paper/table_app_1.csv`](tables_paper/table_app_1.csv) | App. p. 2 | 7 | 6 | Summary of Related Work capability checklist (`Stochastic`, `Open-loop`, `Adversarial loss`, `Supervised loss`, `Discrete features`, `Embedding space`, `Mixed-variables`) across 5 methods (blank cells kept empty). |
| **Appendix Table 2** | [`tables_paper/table_app_2.csv`](tables_paper/table_app_2.csv) | App. p. 3 | 4 | 7 | Additional Dataset Statistics (`Sequences`, `Dim.`, `Avg. Len.`, `Feature Corr.`, `Temporal Variance`, `Temporal Corr.`) for `Sines`, `Stocks`, `Energy`, `Events`. |

* **Boldface Highlights Recorded in Main Tables 1–3 (Verified Against PDF):**
  * **Main Table 1 (p. 7):** `TimeGAN` is bolded in **all 12/12** metric–setting cells (all 6 Discriminative Score columns and all 6 Predictive Score columns); no ties. Note verbatim formatting quirk: `TimeGAN` Predictive Score at `σ = 0.5` is printed as `.261±0.002` (with a leading zero on SD, unlike all other cells).
  * **Main Table 2 (p. 8):**
    * *Discriminative Score:* `TimeGAN` bolded on all 4 datasets (`Sines .011±.008`, `Stocks .102±.021`, `Energy .236±.012`, `Events .161±.018`).
    * *Predictive Score:* `TimeGAN` bolded on all 4 datasets (`Sines .093±.019`, `Stocks .038±.001`, `Energy .273±.004`, `Events .303±.006`), **tied in bold** on `Stocks` with **`C-RNN-GAN` (`.038±.000`)** and **`T-Forcing` (`.038±.001`)**. The `Original` reference row (`.094±.001`, `.036±.001`, `.250±.003`, `.293±.000`) is intentionally unbolded.
  * **Main Table 3 (p. 9):** `TimeGAN` is bolded in **all 8/8** metric–dataset cells (identical verbatim to TimeGAN's rows in Table 2).

#### Compiled Figures (5 Figures Total — 3 Main Paper + 2 Appendix)

Full inspection, caption/text vs. plot-read separation, and zoomed per-panel audit are documented in [`figures_paper.md`](figures_paper.md):
* **Main Figure 1(a–b)** (p. 4): TimeGAN component block diagram and training gradient-flow schematic.
* **Main Figure 2(a–c)** (p. 5): RNN architectural instantiation comparison (`TimeGAN`, `C-RNN-GAN`, `RCGAN`).
* **Main Figure 3** (p. 8): 2×7 grid of t-SNE scatter plots on `Sines` and `Stocks` for all 7 models (exact transpose/downscale of Appendix Fig. 2 cols 1 & 3).
* **Appendix Figure 1(a–b)** (App. p. 2): Side-by-side training-time and sampling-time data flow for `TimeGAN` vs. `C-RNN-GAN & RCGAN`.
* **Appendix Figure 2** (App. p. 5): 7×4 grid of larger t-SNE and PCA scatter plots on `Sines` and `Stocks` across all 7 models (reveals `TimeGAN` narrow wavy ribbon on `Stocks` PCA and a 5–8× y-axis scale anomaly on `WaveNet` `Sines` PCA).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets & Preprocessing (Main §§5.1–5.2, pp. 7–8; Appendix pp. 2–3)

| Dataset | Source / Availability (Paper Claims) | Sequences ($N$) | Dim. ($D$) | Length ($T$) | Data Characteristics & Claimed Generation / Preprocessing |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **AR Gaussian** *(Table 1 only)* | Synthetic simulation (Main §5.1, p. 7) | *Not reported* | *Not reported* | *Not reported* | $\mathbf{x}_t = \phi \mathbf{x}_{t-1} + \mathbf{n}$, $\mathbf{n} \sim \mathcal{N}(\mathbf{0}, \sigma \mathbf{1} + (1-\sigma)\mathbf{I})$, varying $\phi \in \{0.2, 0.5, 0.8\}$ (fixing $\sigma=0.8$) and $\sigma \in \{0.2, 0.5, 0.8\}$ (fixing $\phi=0.8$). Min-max scaled to $[0, 1]$ per Appendix p. 2. |
| **Sines** | Synthetic simulation (Main §5.2, p. 7) | `10,000` | `5` | `24 pts` | Independent dimensions $i \in \{1, \dots, 5\}$: $x_i(t) = \sin(2\pi \eta t + \theta)$ with $\eta \sim \mathcal{U}[0, 1]$, $\theta \sim \mathcal{U}[-\pi, \pi]$. Continuous, periodic, low feature corr. (`0.0117`), temporal var. `0.3167`, temporal corr. `0.2056`. Min-max scaled to $[0, 1]$. |
| **Stocks** | Google daily historical stocks 2004–2019 (`finance.yahoo.com/quote/GOOG/history?p=GOOG` via App. p. 3 `LINK`) | `3,773` | `6` | `24 days` | Continuous, aperiodic, high feature corr. (`0.8596`) & temporal corr. (`0.9902`), temporal var. `0.0129`. Features: `volume`, `high`, `low`, `open`, `close`, `adjusted close`. Sliding 24-day windows from single 2004–2019 series; min-max scaled to $[0, 1]$. |
| **Energy** | UCI Appliances Energy Prediction (`archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction` via App. p. 3 `LINK`) | `19,711` | `29` | `24 hrs` *(see Anomaly #6)* | Continuous, noisy periodicity, higher dimensionality, feature corr. `0.2843`, temporal var. `0.0444`, temporal corr. `0.8506`. Sliding 24-step windows from single continuous series; min-max scaled to $[0, 1]$. |
| **Events** | **Private** lung cancer pathways dataset (Main §5.2, p. 8; no public URL) | `149,967` | `54` | `58 events` (avg) | Discrete values + irregular timestamps; models both **one-hot encoded event types** and **event timings**. Lowest feature corr. (`0.0095`) and temporal corr. (`0.0744`), temporal var. `0.0622`. Min-max scaled to $[0, 1]$. |

* **Preprocessing & Post-Processing Details:**
  * **Normalization (Appendix p. 2):** Datasets are normalized to $[0, 1]$ using **min-max scaling** (no mention of whether min-max bounds are computed globally per feature or per sequence, nor how `Events` irregular timestamps or `Energy` timestamp/non-numeric columns are handled).
  * **Deterministic baseline initialization (Appendix p. 3):** Because `T-Forcing` and `P-Forcing` are deterministic autoregressive models, the authors first train a vanilla ("original") GAN to generate initial feature vectors at $t = 1$ matching the real initial-step distribution, then roll out open-loop sequences conditioned on those sampled initial vectors.
  * **Baseline architectural standardization (Appendix p. 3):** `C-RNN-GAN`, `RCGAN`, `T-Forcing`, and `P-Forcing` are all standardized to the same **3-layer GRU** backbone with hidden dimension **$4 \times$ input features** as TimeGAN. `WaveNet` and `WaveGAN` retain their convolutional implementations from the linked repositories.

#### Split Topology & Authors' Exact Motivation

* **Generative Model Data Split Topology:** **`NO_HOLDOUT_POPULATION` (full-dataset sliding windows for `Stocks` and `Energy`; full dataset for `Sines` and `Events`).**
  * Neither the main paper nor the appendix describes holding out a population or chronological test set before training TimeGAN or any baseline generator.
  * For `Stocks` (`3,773` sequences of length `24 days` spanning 2004–2019, i.e., ~15 years $\approx 3,796$ trading days) and `Energy` (`19,711` sequences of length `24` from a single continuous recording), the sequence counts mathematically imply **stride-1 overlapping sliding windows of length 24** extracted across the entire time series (non-overlapping 24-day chunks for 3,773 sequences would require ~360 years of Google stock prices).
* **Post-Hoc Evaluator Split Topology (Main §5, pp. 6–7; Appendix p. 3):**
  1. **Discriminative Score (`post-hoc classifier held-out test set`):** Labels all original sequences `real` and all generated sequences `not real`, trains an off-the-shelf **2-layer LSTM** (`hidden_dim = 4 × dim`, `tanh` hidden, `sigmoid` output) as a supervised binary classifier, and reports performance *"on the held-out test set"* (exact train/test fraction, e.g., 80/20, and shuffling procedure are **not stated**; randomly splitting overlapping sliding windows exposes the classifier to 23/24-step window overlap between train and test!).
  2. **Predictive Score (`TSTR — Train on Synthetic, Test on Real`):** Trains a post-hoc **2-layer LSTM** (`hidden_dim = 4 × dim`, `tanh` hidden, `sigmoid` output) exclusively on the synthetic dataset to predict next-step temporal vectors over each input sequence, then evaluates MAE *"on the original dataset"* (i.e., the **entire** real dataset that the generator itself was trained on — no disjoint real holdout set). The split used for the `Original` (TRTR) reference row in Table 2 is **not stated**.
* **Authors' Exact Motivation for This Split / Evaluation Design (Verbatim Paper Rationale):**
  * **Three evaluation desiderata (Main §5, p. 6):** *(1) diversity—samples should be distributed to cover the real data; (2) fidelity—samples should be indistinguishable from the real data; and (3) usefulness—samples should be just as useful as the real data when used for the same predictive purposes (i.e. train-on-synthetic, test-on-real).*
  * **Discriminative Score motivation (Main §5, p. 6):** *"For a quantitative measure of similarity, we train a post-hoc time-series classification model (by optimizing a 2-layer LSTM) to distinguish between sequences from the original and generated datasets... We then report the classification error on the held-out test set, which gives a quantitative assessment of (2) [fidelity]."*
  * **Predictive Score / TSTR motivation (Main §1 p. 2 & §5 p. 6):** Citing Esteban et al. (2017) [5] and Yoon et al. (2019, PATE-GAN) [9]: *"In order to be useful, the sampled data should inherit the predictive characteristics of the original. In particular, we expect TimeGAN to excel in capturing conditional distributions over time. Therefore, using the synthetic dataset, we train a post-hoc sequence-prediction model (by optimizing a 2-layer LSTM) to predict next-step temporal vectors over each input sequence. Then, we evaluate the trained model on the original dataset."*
  * **No holdout-based privacy/memorization audit:** The paper provides no train-vs.-holdout memorization check (e.g., DCR) and explicitly defers privacy guarantees to future work (Conclusion, p. 9: *"In the future, further work may investigate incorporating the differential privacy framework into the TimeGAN approach"*).

#### Evaluation Protocol Summary (Main §5, pp. 6–7; Appendix p. 3)

* **Metric 1 — Qualitative Visualization:** t-SNE [7] and PCA [8] on original and synthetic sequences (*"flattening the temporal dimension"*; exact flattening axis/averaging, perplexity, and point-subsample size unspecified). Shown only for `Sines` and `Stocks`.
* **Metric 2 — Discriminative Score (Lower the Better):** Post-hoc **2-layer LSTM** (`hidden_dim = 4 × dim`, `tanh` hidden, `sigmoid` output) classifying real vs. synthetic sequences on an unspecified held-out test split. Prose calls it *"classification error"*, whereas tabulated values in `[0, 0.5]` with lower-better indicate `|0.5 - accuracy|` (see Anomaly #3).
* **Metric 3 — Predictive Score (Lower the Better):** Post-hoc **2-layer LSTM** (`hidden_dim = 4 × dim`, `tanh` hidden, `sigmoid` output) trained on synthetic sequences to predict next-step temporal vectors and evaluated via **MAE** on the original dataset. For `Events`, MAE is defined as `|1 − estimated probability that the event occurred|`.
* **Replicates, Seeds, Volume & Hardware:** **NONE reported.** Neither Main nor Appendix states how many runs/seeds produce the `mean ± SD` entries in Tables 1–3, whether `±SD` reflects multiple generator trainings or multiple post-hoc evaluator re-trainings on a single synthetic sample, the number of generated sequences $N_{\text{syn}}$, post-hoc training epochs/iterations/optimizer/LR, or compute hardware/runtimes.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Local PDFs)

1. **Sign-Error Typos in All Four Gradient Updates of Algorithm 1 (Appendix p. 4, Lines 26–29):**
   * Lines 26–29 print an extraneous minus sign directly after $\nabla_{\theta_*}$ in every SGD update:
     $\theta_e = \theta_e - \gamma \nabla_{\theta_e} - [\lambda \hat{\mathcal{L}}_S + \hat{\mathcal{L}}_R]$,
     $\theta_r = \theta_r - \gamma \nabla_{\theta_r} - [\lambda \hat{\mathcal{L}}_S + \hat{\mathcal{L}}_R]$,
     $\theta_g = \theta_g - \gamma \nabla_{\theta_g} - [\eta \hat{\mathcal{L}}_S + \hat{\mathcal{L}}_U]$, and
     $\theta_d = \theta_d + \gamma \nabla_{\theta_d} - \hat{\mathcal{L}}_U$.
     Read literally, the extra minus flips descent into ascent for $e, r, g$ and ascent into descent for $d$. Moreover, Line 27 differentiates $\lambda \hat{\mathcal{L}}_S$ w.r.t. $\theta_r$ even though $\hat{\mathcal{L}}_S$ does not depend on $\theta_r$ (Main Fig. 1(b) correctly omits $\partial \mathcal{L}_S / \partial \theta_r$).
2. **Missing Hats, Index Typos, and Indentation Error in Algorithm 1 Generation (Appendix p. 4, Lines 5, 11, 31–38):**
   * Line 38 writes $(\hat{\mathbf{s}}_n, \hat{\mathbf{x}}_{1:T_n}) = (r_{\mathcal{S}}(\mathbf{h}_{n,\mathcal{S}}), r_{\mathcal{X}}(\mathbf{h}_{n,t}))$ — feeding **real** latent codes $\mathbf{h}$ instead of the generated synthetic codes $\hat{\mathbf{h}}$ from Line 35 (Appendix Fig. 1(b) correctly shows $\hat{\mathbf{h}} \to r$), and mismatching $1:T_n$ on the LHS against step $t$ on the RHS inside the `for t = 1,...,T_n` loop.
   * Lines 5, 11, and 32 index the first sample's length as $T_n$ instead of $T_1$. Step `(6) Synthetic Data Generation` is indented at the same level as Steps `(1)–(5)` with no closing `end while`.
3. **Discriminative Score Definition Contradiction (`Classification Error` vs. `|0.5 − Accuracy|`, Main p. 6 vs. Tables 1–3):**
   * Main Section 5 (p. 6) defines Discriminative Score as *"the classification error on the held-out test set"* and Tables 1–3 specify *"Lower the Better"*. Literal classification error (`1 − accuracy`) would equal `0.00` for an *easily distinguishable* (worst) generator and `0.50` for an *indistinguishable* (ideal) generator. Yet Tables 1–3 report `TimeGAN = .011` (best) and failing `T-Forcing = .500±.000` (worst), mathematically establishing that the reported quantity is `|0.5 − accuracy| ∈ [0, 0.5]` rather than raw classification error.
4. **Non-Integer Latent Dimension Formula (`dim / 2`) for Odd-Dimensional Datasets (Appendix p. 2 & Table 2):**
   * Appendix p. 2 states *"The dimension of the latent space is half that of the input features"*, which yields non-integers for two of the four benchmark datasets: `Sines` (`Dim. = 5` → `2.5`) and `Energy` (`Dim. = 29` → `14.5`). No floor/ceiling/override convention is documented.
5. **Unvalidated Mixed-Variable (Static + Temporal) Claim (Main §§3–5 & Appendix Table 1):**
   * Sections 3–4 develop static+temporal notation $(\mathbf{S}, \mathbf{X}_{1:T})$ and Appendix Table 1 lists `Mixed-variables ✓` as a distinguishing capability of TimeGAN over every baseline, yet **zero** experiments in Section 5 contain static features. Conversely, Appendix Fig. 1 draws `C-RNN-GAN & RCGAN` generating static $\hat{\mathbf{s}}$ from $\mathbf{z}_{\mathcal{S}}$, contradicting Appendix Table 1.
6. **Overlapping Sliding Windows, `NO_HOLDOUT_POPULATION` Leakage Risk, and `24 hrs` Energy Unit Anomaly (Appendix Table 2, p. 3):**
   * `Stocks` (`3,773` sequences of `24 days` from 2004–2019) and `Energy` (`19,711` sequences of length `24`) imply stride-1 overlapping sliding windows trained on the entire time series with no real holdout split. Under TSTR (`Predictive Score`), the evaluator tests on the exact same real dataset used to train the generator; under `Discriminative Score`, random window splitting risks 23/24-step overlap leakage between classifier train and test sets.
   * Appendix Table 2 labels `Energy` sequence length as **`24 hrs`**, whereas Main p. 8 describes UCI Appliances Energy as *"measured at close intervals"* (Stage 2 verification target: check raw UCI sampling interval—10-min steps make 24 steps = 4 hours—and how 29 features are constructed).
7. **Architecture, Noise-Process, and Loss-Norm Ambiguities (Main §§4–5 vs. Appendix pp. 2–4):**
   * **Post-hoc evaluators:** Both Main p. 6 and Appendix p. 3 explicitly specify **2-layer LSTMs** (`hidden_dim = 4 × dim`) for both Discriminative and Predictive evaluators (distinct from the **3-layer GRUs** used in TimeGAN).
   * **Discriminator & Recovery depth:** Main Eq. (6) & Fig. 2(a) specify a **bidirectional** RNN discriminator and Main Eq. (4) specifies a **per-step feedforward** recovery network `r`, whereas Appendix p. 2 describes embedding, generator, and discriminator simply as "3-layer GRUs" without mentioning bidirectionality or `r`'s architecture.
   * **Noise distribution:** Main pp. 4–5 states $\mathbf{z}_t$ follows a **Wiener process**, whereas Main p. 6 writes $\mathbb{E}_{\mathbf{z}_t \sim \mathcal{N}}[\dots]$ (Gaussian).
   * **L2 norm vs. MSE:** Eqs. (7) and (9) write **un-squared** Euclidean norms $\|\cdot\|_2$ for $\mathcal{L}_R$ and $\mathcal{L}_S$, whereas Section 4.3 frames $\mathcal{L}_S$ as maximum likelihood (which corresponds to squared L2 / MSE under Gaussian noise).
   * **No pre-training phases documented:** Algorithm 1 and Section 4.3 depict simultaneous single-loop SGD training from initialization without autoencoder or supervised pre-training phases (key comparison target for Stage 2 code audit).
8. **Visualization Anomalies in Appendix Figure 2 (`WaveNet` Sines PCA Scale Jump & `TimeGAN` Stocks PCA Ribbon):**
   * On `Sines` PCA (Appendix Fig. 2 Col 2), the `Original` red cloud occupies `y_pca ∈ [-0.12, 0.20]` in 6 of 7 rows, but jumps 5–8× to `y_pca ∈ [-0.75, 0.90]` in Row 6 (`WaveNet`), indicating an inconsistent scale/preprocessing or joint-PCA perturbation for WaveNet.
   * On `Stocks` PCA (Row 1 Col 4), TimeGAN's synthetic samples condense into a thin wavy ribbon (`y_pca ∈ [-0.10, 0.06]`) missing the full vertical spread (`[-0.18, 0.18]`) and right tail (`x_pca > 2.1`) of the original data, moderating Main p. 8's claim of being *"almost perfectly in sync"*. No plots are shown for `Energy` or `Events`.
9. **Omitted Experimental Details & `TimeGAN < Original` on `Sines` Predictive Score:**
   * Missing across both PDFs: number of runs/seeds for `mean ± SD`, synthetic sample count $N_{\text{syn}}$, batch size $n_{mb}$, learning rate $\gamma$, training iterations, post-hoc training settings, AR Gaussian dimensions/sequence counts/lengths (Table 1), `Original` (TRTR) split method (Table 2), and formulas for `Feature Corr.`, `Temporal Variance`, and `Temporal Corr.` (Appendix Table 2).
   * In Table 2 (`Sines` Predictive Score), `TimeGAN` (`.093±.019`) numerically outperforms `Original` (`.094±.001`) while carrying a **19× larger standard deviation** (`.019` vs. `.001`).
   * `Events` (`149,967` × `54` private lung cancer pathways dataset) is inaccessible for external reproduction.
10. **Minor Editorial, Citation, and Interpretation Discrepancies:**
    * Section 5.3 prose (p. 9) argues supervised loss is especially important on high-temporal-correlation datasets *"such as in the Stocks dataset"*, yet in Table 3 on `Stocks` Discriminative Score removing the embedding network (`.102 → .260`, +0.158) degrades score 3.7× more than removing supervised loss (`.102 → .145`, +0.043), and on `Energy` (temporal corr. `0.8506`) removing supervised loss shifts Predictive Score by only `+0.004` (`.273±.004 → .277±.005`, overlapping 1-SD).
    * Table 1 Predictive Score (`TimeGAN`, `σ = 0.5`) prints `.261±0.002` (extra leading zero on SD).
    * Appendix p. 2 still says *"source code will be made available after acceptance"* despite Main p. 7 printing the Bitbucket URL.
    * Appendix Table 1 leaves `Discrete features` unchecked for `T-Forcing [16, 17]` despite citing Sutskever et al. (2011) text generation [17].
    * Typos: Main p. 8 *"In fact, we [see] (in the first column)..."*; Main p. 9 *"joint training **the** with the adversarial networks"*; Main Eq. (4) `r_S(h_s)` vs. `r_S(h_{\mathcal{S}})`; Main Fig. 1(a) $\mathcal{H}_t, \mathcal{Z}_t$ vs. $\mathcal{H}_{\mathcal{X}}, \mathcal{Z}_{\mathcal{X}}$; Main Fig. 3(c) `CRNNGAN` vs. `C-RNN-GAN`; Appendix Ref [20] omits year and venue.

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, Licensing, File Tree & Static AST Verification

* **Paper-Claimed Bitbucket URL Status:** The URL printed in Main Section 5 (p. 7), `https://bitbucket.org/mvdschaar/mlforhealthlabpub/src/master/alg/timegan/`, returns **`HTTP/2 410 Gone`** (permanently removed).
* **Canonical Author GitHub Mirror Audited (Read-Only Local Clone):**

| Field | Verified Value |
| :--- | :--- |
| **GitHub URL** | `https://github.com/jsyoon0823/TimeGAN` |
| **Branch** | `master` (`origin/HEAD -> origin/master`) |
| **HEAD Commit SHA** | `8f6181cb9b9d2fa0c930cd902411d9ac8a308e07` (`2022-10-14`, Jinsung Yoon, `"Update requirements.txt"`) |
| **License** | **Apache-2.0** (`license:1–13`, standard Apache 2.0 header; note file is lowercase `license` without full license text body) |
| **Static AST Check (`python3 -B`)** | **7 / 7 `.py` files pass `ast.parse` with 0 syntax errors** |
| **Dataset Files Bundled** | `data/stock_data.csv` (`3,685` rows × `6` cols), `data/energy_data.csv` (`19,735` rows × `28` cols) |

* **Complete Repository File Tree (13 tracked non-git entries):**
  * Top-level: `README.md` (75 lines), `license` (13 lines), `requirements.txt` (8 lines), `tutorial_timegan.ipynb` (15 cells, executed on `stock` with `iterations=10000`, `metric_iteration=5`), `data_loading.py` (115 lines), `main_timegan.py` (163 lines), `timegan.py` (307 lines), `utils.py` (145 lines).
  * `data/`: `stock_data.csv` (3,685 data rows), `energy_data.csv` (19,735 data rows).
  * `metrics/`: `discriminative_metrics.py` (129 lines), `predictive_metrics.py` (123 lines), `visualization_metrics.py` (102 lines).
* **Dependencies & EOL TensorFlow 1.x Build Risk (`requirements.txt:1–8`):**
  * Pins **`tensorflow==1.15.0`** (`line 2`) and **`protobuf==3.20.3`** (`line 8`), alongside `numpy>=1.17.2`, `tqdm>=4.36.1`, `argparse>=1.1`, `pandas>=0.25.1`, `scikit-learn>=0.21.3`, `matplotlib>=3.1.1`.
  * Hard-codes **removed TensorFlow 1.x / `tf.contrib` APIs** across model and evaluator modules: `tf.contrib.layers.fully_connected` (`timegan.py:97, 113, 129, 145, 161`; `metrics/discriminative_metrics.py:79`; `metrics/predictive_metrics.py:73`), `tf.contrib.rnn.BasicLSTMCell` & `LayerNormBasicLSTMCell` (`utils.py:98, 101`), `tf.reset_default_graph()`, `tf.placeholder()`, `tf.variable_scope(..., reuse=tf.AUTO_REUSE)`, `tf.nn.rnn_cell.MultiRNNCell`, `tf.nn.dynamic_rnn`, `tf.losses.*`, `tf.Session()`, and deprecated `tf.all_variables()` (`discriminative_metrics.py:81`; `predictive_metrics.py:75`; also confirmed by Python 3.7 TF 1.x deprecation logs preserved in `tutorial_timegan.ipynb:153–204, 273, 311`).
  * **Build / Runtime Blocker:** `tensorflow==1.15.0` is **End-of-Life (EOL)**, restricted strictly to **Python 3.5–3.7** and **CUDA 10.0** (no wheels exist for Python `3.8–3.13`, Apple Silicon `arm64`, or CUDA 11/12/Ampere/Hopper GPUs). Although syntactically valid under modern Python (`7/7` AST pass), the verbatim repo **cannot execute in modern environments** without either an x86_64 legacy Python 3.7 / TF 1.15 container (CPU or legacy GPU) or a PyTorch / TF 2.x reimplementation.
  * Minor CLI bug in `README.md:21`: instructs `python3 -m main_timegan.py` (fails because `-m` expects a module name without `.py`; `README.md:65` shows the working invocation `python3 main_timegan.py ...`).

---

### 2.2 Data Loader, Bundled Datasets & Coverage Audit (`data_loading.py`, `data/*.csv`, `main_timegan.py`)

* **Bundled Real Datasets & Severe Schema / Chronology Findings:**
  1. **`data/stock_data.csv` (`3,685` data rows × `6` cols):**
     * Columns: `['Open', 'High', 'Low', 'Close', 'Adj_Close', 'Volume']`.
     * **Row-count mismatch vs. paper:** Yields `3,685 - 24 = 3,661` sliding windows (`data_loading.py:105–107`), **112 windows fewer** than Paper Appendix Table 2's `3,773` sequences.
     * **Exact duplicate column:** `Close` and `Adj_Close` are **bit-for-bit identical** across all 3,685 rows (`max |Close - Adj_Close| = 0.000000000000`).
     * **Already ascending chronological:** Row 1 is Google's Aug 2004 IPO (`Open=49.68, Volume=44,994,500`) and Row 3,685 is 2019 (`Open=1196.00, Close=1197.25`).
  2. **`data/energy_data.csv` (`19,735` data rows × `28` cols):**
     * Columns: `['Appliances', 'lights', 'T1', 'RH_1', 'T2', 'RH_2', 'T3', 'RH_3', 'T4', 'RH_4', 'T5', 'RH_5', 'T6', 'RH_6', 'T7', 'RH_7', 'T8', 'RH_8', 'T9', 'RH_9', 'T_out', 'Press_mm_hg', 'RH_out', 'Windspeed', 'Visibility', 'Tdewpoint', 'rv1', 'rv2']`.
     * **Dimension mismatch vs. paper:** Has **`28`** numeric columns (`date` timestamp column dropped), **not `29`** as Paper Appendix Table 2 claims!
     * **Exact window count matches paper:** `19,735 - 24 = 19,711` sliding windows (`data_loading.py:105–107`), confirming Stage 1's deduction that `19,711` comes from stride-1 overlapping 24-step windows on the 19,735-row (10-minute sampled) UCI table (meaning 24 steps = **4 hours**, confirming Stage 1 Anomaly #6's `24 hrs` unit error!).
     * **Already ascending chronological:** Outdoor temperature `T_out` averages `5.40°C` in the first 100 rows (January winter) and `17.43°C` in the last 100 rows (May spring).
     * **Identical pure random noise last columns (`rv1 == rv2`):** Columns 26 and 27 (`rv1`, `rv2`) are **bit-for-bit identical** (`max |rv1 - rv2| = 0.000000000000`) i.i.d. uniform white noise (`rv2_norm` mean `0.4997`, lag-1 autocorrelation `0.00291`, theoretical/empirical MAE vs. constant `0.5` = `0.25117`) — directly corrupting `predictive_metrics.py` (see §2.4).
* **`real_data_loading(data_name, seq_len)` (`data_loading.py:80–115`):**
  * Supports only `['stock', 'energy']` (`line 90`).
  * **CRITICAL CHRONOLOGICAL REVERSAL BUG (`data_loading.py:98`):** Executes **`ori_data = ori_data[::-1]`** with comment `# Flip the data to make chronological data`. Because **BOTH** `stock_data.csv` (2004→2019) and `energy_data.csv` (Jan→May) are **already strictly ascending chronological**, line 98 **reverses both datasets backwards in time** (2019→2004 for Stocks; May→January for Energy)!
  * **Global MinMaxScaler before windowing (`data_loading.py:27–39, 100`):** Fits `min` and `max` globally across the entire time series `(data - np.min(data, 0)) / (np.max(data, 0) - np.min(data, 0) + 1e-7)` before cutting windows. (Furthermore, `timegan.py:46–66` applies a **second** global `MinMaxScaler` over the 3D window array and renormalizes generated outputs back to `[0, 1]` at `lines 304–305`.)
  * **Stride-1 overlapping sliding windows (`data_loading.py:105–107`):** `for i in range(0, len(ori_data) - seq_len): temp_data.append(ori_data[i:i + seq_len])` — creates `len - seq_len` overlapping windows (dropping the final 1 window `len - seq_len`), then randomly permutes all windows (`np.random.permutation(len(temp_data))`, `lines 110–113`, unseeded) *"to make it similar to i.i.d"*.
* **`sine_data_generation(no, seq_len, dim)` (`data_loading.py:42–77`, called from `main_timegan.py:68–69` with `no=10000, dim=5`):**
  * Draws independent per-dimension `freq = np.random.uniform(0, 0.1)` (`line 63`) and `phase = np.random.uniform(0, 0.1)` (`line 64`), evaluates `np.sin(freq * j + phase)` for `j in range(seq_len)` (`line 67`), and rescales `(temp + 1) * 0.5` (`line 73`).
  * **Severe discrepancy vs. Main §5.2 (p. 7):** Paper writes $x_i(t) = \sin(2\pi \eta t + \theta)$ with $\eta \sim \mathcal{U}[0, 1]$ and $\theta \sim \mathcal{U}[-\pi, \pi]$. Code omits `2π`, shrinks frequency range by `~63×` (`[0, 0.1]` rad/step vs. `[0, 2π]`), and collapses phase range by `~63×` (`[0, 0.1]` vs. `[-\pi, \pi]`), producing smooth quarter-wave arcs all starting near `0.5` instead of full-phase periodic sinusoids!
* **Absent Datasets, Baselines, Ablations & Seeding (`main_timegan.py:64–160`):**
  * `main_timegan.py:121` supports only `['sine', 'stock', 'energy']`. **Completely absent from repo:** `AR Gaussian` generator (Main Table 1), `Events` dataset / event-probability MAE code (Tables 2–3), `Original` (TRTR) predictive evaluation routine (Table 2), all 3 ablation flags (Table 3), and all 6 baseline implementations (`RCGAN`, `C-RNN-GAN`, `T-Forcing`, `P-Forcing`, `WaveNet`, `WaveGAN`).
  * **Zero random seeds anywhere:** No `np.random.seed`, `tf.set_random_seed`, or `random.seed` calls exist in any of the 7 Python files.
  * **Single-generator-run metric loop (`main_timegan.py:82–103`):** Trains TimeGAN **once** (`line 82`), then loops `args.metric_iteration` (`default=10` at `line 157`; `5` in `tutorial_timegan.ipynb:281`) **only over the post-hoc discriminative and predictive evaluators** on that single synthetic dataset, reporting only `np.mean(...)` (not `np.std`). In `tutorial_timegan.ipynb:276, 313`, running `stock` for `10,000` iterations yields `Discriminative = 0.1759` and `Predictive = 0.0412` (vs. Table 2's `.102±.021` and `.038±.001`).

---

### 2.3 Model Architecture, Losses & Training Schedule Audit (`timegan.py`, `utils.py`)

* **Purely Temporal Input — ZERO Static Feature Support (`timegan.py:41, 80–82`):**
  * `ori_data` is assumed strictly 3D `[no, seq_len, dim]` (`line 41`). No static placeholders, networks (`e_S, r_S, g_S, d_S`), or static noise `z_S` exist anywhere in `timegan.py`, contradicting Main §§3–4 and Appendix Table 1 (`Mixed-variables ✓`).
* **Five Networks (Not Four!) & Backbone Divergences (`timegan.py:71–77, 84–179`, `utils.py:82–102`):**
  * CLI defaults (`main_timegan.py:130–153`): `module='gru'`, `hidden_dim=24` (hard-coded CLI default rather than dynamic `4 * dim`; equals `4 * dim` only on 6-dim `Stocks`, not `Sines` [`20`] or `Energy` [`112`]), `num_layer=3`, `iteration=50000`, `batch_size=128`; `z_dim = dim` (`timegan.py:76`), `gamma = 1` (`line 77`). RNN cells (`utils.py:94–102`) support `'gru'` (`GRUCell`, `tanh`), `'lstm'` (`BasicLSTMCell`), and `'lstmLN'` (`LayerNormBasicLSTMCell`).
  1. **`embedder` (`timegan.py:84–98`):** `num_layers` (3) stacked unidirectional GRUs → `fully_connected(..., hidden_dim, sigmoid)`. **Latent dimension is `hidden_dim` (e.g. `24`, overcomplete `4×` on Stocks), NOT `dim / 2`** as Paper Appendix p. 2 claims!
  2. **`recovery` (`timegan.py:100–114`):** **`num_layers` (3) stacked unidirectional GRUs** → `fully_connected(..., dim, sigmoid)` — **NOT** *"a feedforward network at each step"* as Main §4.1 Eq. (4) states!
  3. **`generator` (`timegan.py:116–130`):** `num_layers` (3) stacked unidirectional GRUs taking `Z` → `fully_connected(..., hidden_dim, sigmoid)` producing raw latent `E_hat`.
  4. **`supervisor` (`timegan.py:132–146, 170–171` — UNDISCLOSED 5th NETWORK):** **`num_layers - 1` (2) stacked unidirectional GRUs** → `fully_connected(..., hidden_dim, sigmoid)`. Applied both to synthetic `E_hat` (`H_hat = supervisor(E_hat, T)`, `line 170`) and real `H` (`H_hat_supervise = supervisor(H, T)`, `line 171`). Paper Eq. (9) and Figs. 1–2 contain **no** separate `supervisor` network (claiming closed-loop reuse of `g_X` instead).
  5. **`discriminator` (`timegan.py:148–162`):** **Unidirectional** `num_layers` (3) stacked GRUs (`tf.nn.dynamic_rnn`, `line 160`) → linear FC to `1` (`activation_fn=None`). **NOT bidirectional** as Main §4.2 Eq. (6) & Fig. 2(a) specify!
* **Noise Process & Variable-Length Padding Bug (`utils.py:105–123`):**
  * `random_generator` draws **i.i.d. `np.random.uniform(0., 1, [T_mb[i], z_dim])`** (`line 120`) — **neither a Wiener process** (Main pp. 4–5) **nor Gaussian** (Main p. 6)!
  * **Variable-length padding bug (`utils.py:119–122`):** Allocates zero-padded `temp = np.zeros([max_seq_len, z_dim])`, fills `temp[:T_mb[i], :] = temp_Z`, and then erroneously executes `Z_mb.append(temp_Z)` (`line 122`) instead of `Z_mb.append(temp)`! Silently works only for fixed-length batches (`T_mb[i] == max_seq_len`); breaks on variable-length sequences (as does the `list * 1D_array` renormalization at `timegan.py:304`).
* **Loss Functions: Two Major Undisclosed Losses & Rescaled Weights (`timegan.py:189–214`):**
  * **Discriminator loss (`lines 189–192`):** `D_loss = D_loss_real + D_loss_fake + gamma * D_loss_fake_e`, adding an **undisclosed adversarial term on raw unsupervised generator output `E_hat`** (`Y_fake_e = discriminator(E_hat, T)`, `line 179`, `gamma = 1`).
  * **Generator loss (`lines 196–209`):**
    * `G_loss_U` + `gamma * G_loss_U_e` (both `sigmoid_cross_entropy` against `ones_like`, `lines 196–197`).
    * `G_loss_S = tf.losses.mean_squared_error(H[:,1:,:], H_hat_supervise[:,:-1,:])` (`line 200`; squared MSE shifted by 1 step, no `Z` input).
    * **UNDISCLOSED 2-Moment Feature-Space Matching Loss `G_loss_V` (`lines 203–206`):** `G_loss_V1` (L1 distance between batch std of `X_hat` and `X`) + `G_loss_V2` (L1 distance between batch mean of `X_hat` and `X`). Completely omitted from the NeurIPS paper and appendix!
    * **Combined `G_loss` (`line 209`):** `G_loss = G_loss_U + gamma * G_loss_U_e + 100 * tf.sqrt(G_loss_S) + 100 * G_loss_V` — weights `sqrt(MSE)` by **`100`** (not paper's `η = 10`) and weights undisclosed `G_loss_V` by **`100`**!
  * **Embedder+Recovery loss (`lines 212–214`):** `E_loss_T0 = MSE(X, X_tilde)`, `E_loss0 = 10 * tf.sqrt(E_loss_T0)`, **`E_loss = E_loss0 + 0.1 * G_loss_S`** — mixes `10 * RMSE` with `0.1 * MSE` (effective `λ` weight is `0.01` relative to `E_loss0` on a different power, not paper's `λ = 1`).
* **3-Phase Pre-Training + Joint Loop vs. Paper Algorithm 1 (`timegan.py:217–291`):**
  * Uses **5 separate `tf.train.AdamOptimizer()` instances** (`lines 217–221`, default `lr = 0.001`), **not** vanilla SGD as Algorithm 1 writes.
  * Runs **`3 × iterations`** total (`150,000` steps at default `iterations=50000`, `30,000` in tutorial):
    1. **Phase 1 — Embedding/Recovery Pre-Training (`lines 230–239`):** `iterations` steps of `E0_solver` (`e_vars + r_vars`).
    2. **Phase 2 — Supervised-Only Pre-Training (`lines 244–255`):** `iterations` steps of `GS_solver` minimizing `G_loss_S` over `var_list = g_vars + s_vars` *(note: `G_loss_S` depends only on `H = embedder(X)` and `supervisor(H)`, so `g_vars` receives **zero gradient** during Phase 2—only `s_vars` updates!)*.
    3. **Phase 3 — Joint Training (`lines 260–291`):** `iterations` outer steps; each step runs **`2` inner `(G_solver, E_solver)` updates** (`for kk in range(2):`, `lines 262–270`) followed by **`1` conditional `D_solver` update gated by `if (check_d_loss > 0.15):`** (`lines 278–281`). *(Latent bug: if `check_d_loss <= 0.15` at `itt == 0`, `step_d_loss` at `line 286` raises `UnboundLocalError`.)*
  * Generation (`lines 294–306`) draws `no` sequences matching `ori_time` (passing unused `X: ori_data` in `feed_dict` at `line 295`) and rescales via `generated_data * max_val + min_val`.

---

### 2.4 Post-Hoc Evaluators & Visualization Audit (`metrics/*.py`, `utils.py`)

* **`metrics/discriminative_metrics.py` (`lines 28–129`):**
  * **CRITICAL EVALUATOR MISMATCH (`lines 51–53, 77–80`):** Implements a **1-layer unidirectional `GRUCell`** with **`hidden_dim = int(dim / 2)`** (`2` hidden units on `Sines`, `3` on `Stocks`, `14` on `Energy`!), trained for `iterations = 2000`, `batch_size = 128`, `AdamOptimizer()` (`line 96`), classifying from `d_last_states` (`line 79`). Paper Main §5 (p. 6) and Appendix (p. 3) both explicitly claim a **2-layer LSTM with `hidden_dim = 4 × dim`** (`20` on `Sines`, `24` on `Stocks`, `112` on `Energy`)!
  * **Confirms Stage 1 Anomaly #3 (`line 127`):** `discriminative_score = np.abs(0.5 - acc)` (distance from chance accuracy, NOT literal *"classification error"* as Main p. 6 says).
  * **Random 80/20 split over overlapping windows (`lines 104–105`, `utils.py:28–60`):** `train_test_divide` applies `train_rate = 0.8` via random permutation on `ori_data` and `generated_data`, causing severe 23/24-step overlapping-window leakage between train and test on `Stocks` and `Energy`.
  * **Copy-paste length bug (`line 46`):** Calls `generated_time, generated_max_seq_len = extract_time(ori_data)` instead of `extract_time(generated_data)` (breaks if synthetic sample count or sequence lengths differ from `ori_data`). Also mislabels its own header docstring as `predictive_metrics.py` (`line 14`).
* **`metrics/predictive_metrics.py` (`lines 26–123`):**
  * **CRITICAL EVALUATOR MISMATCH (`lines 49–51, 71–74`):** Implements a **1-layer unidirectional `GRUCell`** with **`hidden_dim = int(dim / 2)`**, `iterations = 5000`, `batch_size = 128`, `tf.losses.absolute_difference` (`line 81`), `AdamOptimizer()` (`line 83`) — again contradicting the paper's claimed **2-layer LSTM with `hidden_dim = 4 × dim`**.
  * **CRITICAL SINGLE-LAST-COLUMN TARGET BUG (`lines 54–56, 97–111`):** Slices inputs `X = [:, :-1, :(dim-1)]` (features `0..dim-2`) and target **`Y = [:, 1:, (dim-1)]` (ONLY the final column `dim - 1`)** — contradicting Main p. 6's claim *"to predict next-step temporal vectors over each input sequence"* (while `README.md:38` and `predictive_metrics.py:16` quietly admit `predict one-step ahead (last feature)`). Consequences on the 3 repo datasets:
    1. **`Energy`:** Predicts **`rv2`** (column 27 = pure i.i.d. uniform white noise `U[0, 50]` normalized to `[0, 1]`, lag-1 autocorrelation `0.00291`), whose optimal constant predictor `0.5` achieves theoretical MAE **`0.250`** (empirical `0.25117`) — **directly explaining Main Table 2's `Original = .250±.003` and rendering the entire `Energy` Predictive Score column a white-noise mean-estimation artifact!**
    2. **`Stocks`:** Predicts **`Volume`** (column 5) from `[Open, High, Low, Close, Adj_Close]` **without seeing lagged `Volume`**, while feeding exact-duplicate `Close == Adj_Close`.
    3. **`Sines`:** Predicts channel 5 from statistically **independent** channels 1–4 (the GRU can only memorize the marginal step-index trend `E[x_5(t)]` induced by `freq, phase ~ U(0, 0.1)`!).
  * **Same copy-paste length bug (`line 44`):** `extract_time(ori_data)` instead of `extract_time(generated_data)`. Evaluates MAE across **100% of `ori_data`** (`lines 105–120`, zero holdout from generator training).
* **`metrics/visualization_metrics.py` (`lines 26–102`):**
  * Subsamples `anal_sample_no = min([1000, len(ori_data)])` (`line 35`) and reduces `[anal_sample_no, seq_len, dim]` to `[anal_sample_no, seq_len]` via **`np.mean(..., axis=1)` (mean across features at each step, `lines 49–55`)** — NOT *"flattening the temporal dimension"* as Main p. 6 states!
  * `PCA(n_components=2)` is fitted on `prep_data` (`Original`) only and applied to both (`lines 62–65`), confirming Stage 1's finding that Appendix Fig. 2 Row 6 (`WaveNet` `Sines` PCA) could only show a 5–8× wider `Original` cloud if WaveNet's `ori_data` was scaled/generated differently.
  * `TSNE(n_components=2, perplexity=40, n_iter=300)` (`line 86`) runs on concatenated `[Original, Synthetic]` with `alpha=0.2` and mismatched axis labels `x-pca`/`y_pca` (`lines 76–77`) and `x-tsne`/`y_tsne` (`lines 100–101`), matching Appendix Fig. 2 verbatim.

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| # | Audit Dimension | Stage 1 (Paper Claim, NeurIPS 2019 PDF + Appendix) | Stage 2 (Verified Repo Reality, `jsyoon0823/TimeGAN @ 8f6181cb`) | Severity & Impact |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Provenance, Dataset Coverage, Baselines & Ablations** | Main p. 7 points to `bitbucket.org/mvdschaar/mlforhealthlabpub/.../timegan/`; evaluates 5 datasets (`AR Gaussian`, `Sines`, `Stocks`, `Energy`, `Events`), 6 baselines, 3 ablations, and `Original` TRTR row with `mean ± SD`. | Paper Bitbucket URL returns **`HTTP/2 410 Gone`**. Author GitHub mirror (`Apache-2.0`) covers **only** `sine`, `stock`, `energy` (`main_timegan.py:121`); **0** code for `AR Gaussian`, `Events`, `Original` TRTR, Table 3 ablations, or any of the 6 baselines; **0** random seeds; loops `metric_iteration=10` only over evaluators on **1** TimeGAN run (`main_timegan.py:82–103`, prints mean only). | **CRITICAL** — Main Table 1, `Events` columns, `Original` TRTR, Table 3 ablations, and all 6 baselines are absent from the official repo. |
| **2** | **Data Loading, Chronology, Schema & Sines Generator** | App. Table 2: `Stocks` = `3,773` seqs (`6` dim, `24 days`), `Energy` = `19,711` seqs (`29` dim, `24 hrs`); Main §5.2: `Sines` $x_i(t) = \sin(2\pi \eta t + \theta)$, $\eta \sim \mathcal{U}[0,1]$, $\theta \sim \mathcal{U}[-\pi,\pi]$; single `[0,1]` min-max scaling. | `data/stock_data.csv` has `3,685` rows → **`3,661` windows** (112 fewer) with duplicate `Close == Adj_Close`; `data/energy_data.csv` has **`28` cols** (not `29`), 10-min intervals (`24` steps = `4 hrs`, not `24 hrs`), with identical white-noise cols `rv1 == rv2`. **`data_loading.py:98` (`ori_data = ori_data[::-1]`) reverses BOTH already-ascending CSVs backwards in time!** `data_loading.py:63–67` generates Sines with `freq, phase ~ U(0, 0.1)` (missing `2π`, ~63× narrower). Global `MinMaxScaler` runs **twice** (`data_loading.py:100`, `timegan.py:66`). | **CRITICAL** — Both real datasets run backwards in time; Sines is a different DGP; Energy dimension/unit and Stocks length disagree with Appendix Table 2. |
| **3** | **Architecture, Static Support & Latent Space Dimension** | 4 networks (`e, r, g, d`), joint static+temporal $(\mathbf{S}, \mathbf{X}_{1:T})$ (`Mixed-variables ✓`), `r` per-step feedforward (Eq. 4), `d` **bidirectional** RNN (Eq. 6, Fig. 2a), 3-layer GRU with `hidden_dim = 4 × dim` and **`latent_dim = 0.5 × dim`** (App. p. 2). | **5 networks** — adds undisclosed 2-layer GRU **`supervisor`** (`timegan.py:132–146`); **0** static-feature support (`line 41`); `recovery` is a **3-layer GRU** (`lines 100–114`); `discriminator` is **unidirectional** 3-layer GRU (`lines 148–162`); **`latent_dim = hidden_dim`** (`24` CLI default, overcomplete `4×` on Stocks, fixed `24` unless overridden on Sines/Energy, `lines 71, 97, 129, 145`; `main_timegan.py:135–138`). | **CRITICAL** — Shipped architecture is structurally different from the paper's equations, figures, and latent-compression claims. |
| **4** | **Loss Terms, Weights, Noise Process & Training Loop** | 3 losses ($\mathcal{L}_R, \mathcal{L}_U, \mathcal{L}_S$, un-squared $\|\cdot\|_2$, $\lambda=1, \eta=10$); $\mathbf{z}_t \sim$ **Wiener process** (pp. 4–5) or Gaussian (p. 6); single-loop vanilla SGD (Alg. 1, with sign-flip & missing-hat typos). | Adds **two undisclosed losses**: `gamma * D_loss_fake_e` / `G_loss_U_e` on raw `E_hat` (`timegan.py:179, 191–197`) and **`100 * G_loss_V` feature-space batch mean+std matching** (`lines 203–209`); weights are `100*sqrt(G_loss_S)` in `G_loss` and `10*sqrt(E_loss_T0) + 0.1*G_loss_S` in `E_loss` (`lines 209–214`). Noise is **i.i.d. `Uniform(0, 1)`** (`utils.py:120`) with variable-length padding bug (`line 122`). Training uses **3-phase Adam (`3 × 50,000` iters)** + `2:1` G:D ratio + `check_d_loss > 0.15` gating (`timegan.py:217–291`; Phase 2 `GS_solver` has zero gradient on `g_vars`). | **CRITICAL** — Undisclosed `100 * G_loss_V` moment-matching loss and 3-phase Adam training drive empirical stability/fidelity far more than Algorithm 1 implies. |
| **5** | **Split Topology & Post-Hoc Evaluators / Visualization** | Post-hoc **2-layer LSTM** (`hidden_dim = 4 × dim`) for both Discriminative (*"classification error"*) and Predictive (*"predict next-step temporal vectors"* MAE); t-SNE/PCA *"flattening the temporal dimension"*. | Both evaluators use **1-layer GRU with `hidden_dim = int(dim / 2)`** (`2` units on Sines, `3` on Stocks!, `discriminative_metrics.py:51, 77`, `predictive_metrics.py:49, 71`), plus `extract_time(ori_data)` copy-paste bug (`lines 46, 44`). Discriminative computes `|0.5 - acc|` (`line 127`) on random 80/20 overlapping windows (`train_test_divide`, `utils.py:28–60`). **Predictive predicts ONLY the single last column `dim - 1`** (`predictive_metrics.py:54–56, 97–111`) → white noise `rv2` on Energy (explaining `Original = .250`), `Volume` without lagged `Volume` on Stocks, independent channel 5 on Sines! Visualization averages **across features** (`np.mean(..., 1)`, `visualization_metrics.py:49–55`). | **CRITICAL** — Weak 2–3-unit 1-layer GRU evaluators, overlapping-window leakage, and Energy's white-noise `rv2` target invalidate direct literal interpretation of published Table 2–3 scores. |
| **6** | **Dependencies, Runtime & Build Feasibility** | States only *"We use tensorflow to implement TimeGAN"* (App. p. 2); zero hardware/runtime or version pins. | Pins **EOL `tensorflow==1.15.0`** (`requirements.txt:2`) with pervasive removed **`tf.contrib`** ops (`timegan.py`, `utils.py`, `metrics/*`); requires Python `3.5–3.7` / CUDA `10.0` (unrunnable natively on Python `3.8–3.13`, Apple Silicon, or CUDA 11/12). | **HIGH (Build Blocker)** — Requires legacy x86_64 TF 1.15 container or audited PyTorch port to execute on modern hardware. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Head-to-Head Fairness on `P01_uncond_ts_w24` (Historical Origin of `P01`)

* **TimeGAN's `data_loading.py` + `metrics/{discriminative,predictive}_metrics.py` IS the direct historical origin of Paper 4's Shared Pipeline `P01_uncond_ts_w24`** (`Sines`, `Stocks`, `Energy` with `W = 24` sliding windows, reused verbatim or near-verbatim by downstream unconditional continuous time-series generators such as Diffusion-TS, FourierFlows, KoVAE, and Cot-GAN).
* **Decision — Dual-Track Fair Comparison on `P01_uncond_ts_w24`:**
  1. **Track A — Legacy `P01` Parity View (Strict Comparability):** Run DISB and an audited, seed-controlled PyTorch reimplementation of TimeGAN (matching TimeGAN's verified 5-network architecture, `G_loss_U_e`, `100*G_loss_V`, and 3-phase Adam schedule) on the exact `P01_uncond_ts_w24` window tensors (`Sines 10,000×24×5`, `Stocks 3,661×24×6`, `Energy 19,711×24×28`) so DISB's `P01` numbers sit on the exact same footing as the TimeGAN literature.
  2. **Track B — Clean Harmonized `P01-Clean` View (Scientific Validity):** Because Stage 2 proved that legacy `P01` embeds **four severe methodological bugs** (backwards-in-time `ori_data[::-1]`, white-noise `rv2` predictive target on Energy, 2–3-unit 1-layer GRU evaluators, and global MinMaxScaler + 80/20 overlapping-window leakage), Paper 4 MUST ALSO report a harmonized clean `P01` evaluation fixing every one of those defects identically for DISB and all `P01` baselines.

### 4.2 Flaws Requiring Clean Harmonization Before Benchmarking

1. **Fix Chronological Reversal (`data_loading.py:98`):** Remove `ori_data = ori_data[::-1]` on `stock_data.csv` and `energy_data.csv` in the clean track so all models learn forward causal time (2004→2019 on Stocks; Jan→May on Energy), while explicitly logging `reverse=True` only when matching legacy `P01` artifacts.
2. **Eliminate Global `MinMaxScaler` Leakage & Double Scaling (`data_loading.py:100`, `timegan.py:66`):** In any chronological holdout diagnostic, fit scalers strictly on the training block (never on test timestamps) and remove the redundant second `MinMaxScaler` pass inside TimeGAN; in `NO_HOLDOUT_POPULATION` unconditional `P01`, apply one single identical train-set scaling contract across DISB and all baselines.
3. **Replace Corrupted Single-Last-Column `predictive_metrics.py` & Weak 1-Layer `dim/2` GRU Evaluators:**
   * Drop or separately audit UCI's identical random noise columns (`rv1`, `rv2`) on `Energy` and duplicate `Adj_Close == Close` on `Stocks`, and evaluate **true multi-feature causal next-step forecasting** (`X_{1:t} -> X_{t+1}` across all physical channels) instead of predicting `rv2` white noise or channel 5 from independent channels 1–4.
   * Replace the under-parameterized 1-layer `int(dim/2)`-unit GRU (`2` units on Sines, `3` on Stocks) with standardized, seed-controlled multi-layer evaluators (e.g., paper-intended 2-layer LSTM/GRU + distributional/correlational/spectral metrics `Context-FID`, `Correlational`, `ACF/CCF`, `W_1`) and avoid 23/24-step overlapping-window leakage via block-chronological or non-overlapping validation splits.
   * Fix the `extract_time(ori_data)` copy-paste bug (`discriminative_metrics.py:46`, `predictive_metrics.py:44`) and `visualization_metrics.py:49–55` (report full-vector or per-channel PCA/t-SNE rather than feature-averaged traces).
4. **Pin Exact `Sines` DGP & Fixed Seeds:** Explicitly label whether `Sines` uses the repo's `freq, phase ~ U(0, 0.1)` (`data_loading.py:63–67`, standard `P01`) vs. the paper's full-phase `sin(2π η t + θ)`, and seed every dataset generation, model training, and post-hoc evaluation run (averaging across independent full generator training seeds, never 1 generator × 10 evaluator seeds as in `main_timegan.py:82–103`).
5. **Replace EOL TF 1.15 (`tf.contrib`) with Audited PyTorch Port:** Because `tensorflow==1.15.0` cannot run on modern Python/CUDA/Apple Silicon, run TimeGAN on `P01_uncond_ts_w24` via an audited PyTorch implementation (verified line-by-line against `timegan.py:84–307` including the 5th `supervisor` network, `G_loss_U_e`, `100*G_loss_V`, 3-phase Adam, and `D_loss > 0.15` gating — NOT naive 4-network Algorithm 1, which omits the moment-matching stabilizer!).

### 4.3 Exact DISB `WindowAxial` Packing Contract (`P01_uncond_ts_w24`)

*(A **single DISB training run** per `P01` dataset directly benchmarks against TimeGAN and all `P01` unconditional continuous time-series baselines under identical window tensors and evaluators; `Events` is excluded as private/unavailable:)*

| Pipeline & Dataset | Split Topology | Window `W` & Active Mask `m` | Static `p` / Dynamic `q` & Supplied Design `D` | DISB Encoder Choice & Blockwise Recoupling Grouping | Conditioning Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`P01a` Sines** (`10,000` seqs) | `NO_HOLDOUT_POPULATION` (fixed-seed synthetic DGP matching `data_loading.py:42–77` for `P01` parity; optional paper full-phase diagnostic) | `W = 24` (regular); $m \equiv \mathbf{1}^{24}$ | `p = 0`; `q = 5` continuous independent sinusoidal channels; `D` = step index `0..23` | Native continuous affine/identity scaling on `[0, 1]` (or standard z-score); no discretization. Single continuous block `{x_1..x_5}` (axial temporal attention learns smooth phase/frequency coherence without GAN mode collapse). | **Unconditional** joint `24 × 5` trajectory synthesis. No SMC required. |
| **`P01b` Stocks** (`3,661` windows from `stock_data.csv`; clean ascending 2004→2019) | `NO_HOLDOUT_POPULATION` (legacy `P01` parity, stride-1 windows) + **Clean Chronological Holdout** (80/20 contiguous block split, train-only scaler, no `[::-1]` reversal) | `W = 24` (regular trading days); $m \equiv \mathbf{1}^{24}$ | `p = 0`; `q = 6` (`Open, High, Low, Close, Adj_Close, Volume` for `P01` parity; `q = 5` deduplicated dropping identical `Adj_Close` in clean track); `D` = relative window step `0..23` | Train-only min-max or quantile/log-return continuous codec (`log1p` on heavy-tailed `Volume` in clean track; preserves full cross-feature spread where TimeGAN collapses to a thin PCA ribbon in App. Fig. 2). Groups: `{Open, High, Low, Close[, Adj_Close]} \| {Volume}`. | **Unconditional** joint `24 × q` window synthesis. Reserve **Algorithm 11 SMC** only for optional post-hoc prefix-conditioned forecasting stress tests. |
| **`P01c` Energy** (`19,711` windows from `energy_data.csv`; clean ascending Jan→May) | `NO_HOLDOUT_POPULATION` (legacy `P01` parity, stride-1 10-min windows = 4 hrs) + **Clean Chronological Holdout** (80/20 contiguous block split, train-only scaler, no `[::-1]` reversal) | `W = 24` (regular 10-min steps); $m \equiv \mathbf{1}^{24}$ | `p = 0`; `q = 28` (legacy `P01` parity) / `q = 26` (clean track dropping white-noise `rv1, rv2`); `D` = relative window step `0..23` | Train-only continuous quantile / robust scaling (handles skewed `Appliances`, `lights` alongside smooth indoor/outdoor `T*`, `RH*` sensors without 28-dim GAN collapse). Groups: `{Appliances, lights} \| {indoor T1..T9, RH_1..RH_9} \| {outdoor T_out, Press, RH_out, Wind, Vis, Tdew}[ \| {rv1, rv2}]`. | **Unconditional** joint `24 × q` window synthesis. Reserve **Algorithm 11 SMC** only for optional post-hoc multi-horizon forecasting / sensor imputation. |

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`Model, Dataset, Task`) | Verdict | Strict Evidence (`file:line`) & Exact Blocker / Fix Summary |
| :--- | :--- | :--- |
| **`(TimeGAN, Stocks, Unconditional W=24 Generation & P01 Eval)`** *(Tables 2–3, Main Fig. 3, App. Fig. 2)* | **`ALMOST_SURELY_REPRODUCIBLE`** | Official Apache-2.0 repo (`jsyoon0823/TimeGAN @ 8f6181cb`, `7/7` AST pass) bundles `data/stock_data.csv`, `data_loading.py`, `timegan.py`, `main_timegan.py`, and `metrics/*.py`. **Cannot be `FULLY_REPRODUCIBLE`** due to: (1) paper Bitbucket URL is `HTTP/2 410 Gone`; (2) **EOL `tensorflow==1.15.0` + `tf.contrib`** (`requirements.txt:2`, `timegan.py:97–161`) blocks native execution on Python `3.8–3.13` / CUDA `11–12` / Apple Silicon; (3) `stock_data.csv` has `3,685` rows (`3,661` windows) vs. paper's `3,773` windows; (4) `data_loading.py:98` reverses already-ascending data backwards (`[::-1]`); (5) zero random seeds & 1-run × `metric_iteration` evaluator loop (`main_timegan.py:82–103`, tutorial scores `0.1759` vs. Table 2 `.102`); (6) 1-layer `3`-unit GRU evaluators predicting `Volume` only (`discriminative_metrics.py:51,77`, `predictive_metrics.py:49,71,97–111`) vs. paper's 2-layer `24`-unit LSTM. **Fix:** Run audited PyTorch port (preserving 5-network `supervisor`, `G_loss_U_e`, `100*G_loss_V`, 3-phase Adam) or legacy TF 1.15 container under fixed seeds on `P01`. |
| **`(TimeGAN, Energy, Unconditional W=24 Generation & P01 Eval)`** *(Tables 2–3)* | **`ALMOST_SURELY_REPRODUCIBLE`** | Official repo bundles `data/energy_data.csv` (`19,735` rows → exact `19,711` windows matching App. Table 2) and full training/metric code. **Cannot be `FULLY_REPRODUCIBLE`** due to: (1) **EOL TF 1.15 / `tf.contrib` build blocker**; (2) `28` columns (not paper's `29`) and 10-min sampling (`4 hrs`, not `24 hrs`); (3) `data_loading.py:98` reverses already-ascending Jan→May data backwards; (4) default CLI `hidden_dim=24` (`main_timegan.py:137`) does not auto-scale to `4 × 28 = 112` and zero per-dataset hyperparam configs or seeds exist; (5) **`predictive_metrics.py:97–111` predicts `rv2` (pure i.i.d. uniform white noise)** using a 1-layer `14`-unit GRU, invalidating Energy's Table 2–3 Predictive Score as a dynamics metric. **Fix:** Audited PyTorch port with documented `hidden_dim`, fixed seeds, and clean multi-feature forecasting without `rv1`/`rv2`. |
| **`(TimeGAN, Sines, Unconditional W=24 Generation & P01 Eval)`** *(Tables 2–3, Main Fig. 3, App. Fig. 2)* | **`ALMOST_SURELY_REPRODUCIBLE`** | Official repo provides `sine_data_generation(10000, 24, 5)` (`data_loading.py:42–77`, `main_timegan.py:68–69`) and full training/metric pipeline. **Cannot be `FULLY_REPRODUCIBLE`** due to: (1) **EOL TF 1.15 / `tf.contrib` build blocker**; (2) `data_loading.py:63–67` generates `sin(U(0,0.1)*t + U(0,0.1))` instead of paper's `sin(2π U(0,1)*t + U(-π,π))`; (3) zero random seeds & default `hidden_dim=24` (vs. `4 × 5 = 20`); (4) 1-layer **`2`-unit** GRU evaluators (`int(5/2)=2`, `discriminative_metrics.py:51`, `predictive_metrics.py:49`) predicting independent channel 5 from channels 1–4. **Fix:** Audited PyTorch port with explicit seed and documented `P01` vs. paper Sines DGP. |
| **`(TimeGAN, Events, Discrete Irregular-Time Lung Cancer Pathways)`** *(Tables 2–3)* | **`BLACK_BOX_AVOID`** | **Unrecoverable upstream blockers:** (1) Private clinical lung cancer dataset (`149,967 × 54`) is completely non-public and absent from the repo; (2) zero `Events` loader or event-probability MAE (`|1 - p(event)|`) evaluator exists (`main_timegan.py:121`); (3) repo's `utils.py:122` (`Z_mb.append(temp_Z)` unpadded), `timegan.py:304` (`list * max_val`), and `extract_time(ori_data)` bugs (`discriminative_metrics.py:46`, `predictive_metrics.py:44`) fail on variable-length ragged sequences; (4) zero static-feature code exists despite mixed-variable claims. |
| **`(TimeGAN, Autoregressive Multivariate Gaussian)`** *(Table 1)* | **`BLACK_BOX_AVOID`** | **Unrecoverable upstream blockers:** Zero AR Gaussian data generator or experiment script exists anywhere in `jsyoon0823/TimeGAN`, and both main paper (§5.1) and appendix omit sequence count $N$, dimensionality $D$, and sequence length $T$, preventing exact reconstruction of Table 1. |
| **`(TimeGAN, Table 3 Ablations & Tables 1–2 Multi-Baseline Comparisons + Original TRTR)`** *(RCGAN, C-RNN-GAN, T-Forcing, P-Forcing, WaveNet, WaveGAN)* | **`BLACK_BOX_AVOID`** | **Unrecoverable upstream blockers:** (1) Zero ablation flags exist in `timegan.py` (and the repo's 5-network `supervisor`, `G_loss_U_e`, and `100*G_loss_V` architecture does not map cleanly onto Table 3's paper-text ablations `λ=η=0` / `λ=0`); (2) zero baseline scripts, zero deterministic-model initial-step GAN wrappers, and zero `Original` TRTR predictive-score evaluation code exist in the repo; (3) primary paper Bitbucket URL is `HTTP/2 410 Gone`. Never copy Tables 1–3 numbers directly; benchmark TimeGAN cleanly via an audited PyTorch port on `P01_uncond_ts_w24`. |
