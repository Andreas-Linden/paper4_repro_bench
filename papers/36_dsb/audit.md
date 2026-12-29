# Paper Audit: DSB (`36_dsb`)

* **Paper ID:** `36_dsb` (Category D — Time-Series Bridges & Schrödinger Bridge Literature, Roster #36)
* **Title:** *Diffusion Schrödinger Bridge with Applications to Score-Based Generative Modeling*
* **arXiv Version Audited:** `arXiv:2106.01357v5` (`stat.ML` primary; `cs.LG`, `math.PR`; v1: `2021-06-01`, v5: `2023-04-05`)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed before GitHub inspection; Stages 2–5 verified against official repo `https://github.com/JTT94/diffusion_schrodinger_bridge` (`main`, commit `1c82eba0a16aea3333ac738dde376b12a3f97f21`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `paper.pdf` [59 pages], `src/main.tex` [5,115 lines], `src/def.tex`, `src/header.tex`, and `src/fig/**/*.png`). No GitHub repositories, external websites, or network resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `debortoli2021diffusion`).
* **Authors:** Valentin De Bortoli, James Thornton, Jeremy Heng, Arnaud Doucet.
* **Affiliations:**
  * Valentin De Bortoli, James Thornton, Arnaud Doucet: Department of Statistics, University of Oxford, UK.
  * Jeremy Heng: ESSEC Business School, Singapore.
  * *(No author email addresses are printed in `main.tex` or the compiled PDF.)*
* **Venue & Formatting Provenance:**
  * Compiled PDF (`paper.pdf`, 59 pages, created `2023-04-06`) carries the official camera-ready footer **`35th Conference on Neural Information Processing Systems (NeurIPS 2021), Sydney, Australia.`** (enabled via `\usepackage[final]{neurips_2021}` at `main.tex:8`) and arXiv margin stamp `arXiv:2106.01357v5 [stat.ML] 5 Apr 2023`.
  * `arxiv_meta.xml` lists `arxiv:comment` as **`NeurIPS 2021 (spotlight)`**, primary category `stat.ML`, secondary `cs.LG`, `math.PR`, published `2021-06-01T17:34:27Z`, updated `2023-04-05T09:40:05Z`.
  * Funding/Compute Disclosure (p. 11): EPSRC CoSInES `EP/R034710/1`, OxWaSP CDT `EP/L016710/1`, CY Initiative of Excellence `ANR-16-IDEX-0008`, DSTL/EPSRC `EP/R013616/1`, and Google Cloud Research Credits programme.
* **Paper-Claimed Code & Project URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Official Code Repository (Sec. 4 Footnote 3, p. 9, `main.tex:936` & App. J, p. 55, `main.tex:4753`):** `https://github.com/JTT94/diffusion_schrodinger_bridge` (no license stated in paper).
  * **Project Webpage (Sec. 4 Footnote 4, p. 9, `main.tex:938` & App. J.2/J.3):** `https://vdeborto.github.io/publication/schrodinger_bridge/`.
  * **Dataset Links:** No explicit download URLs are listed in the paper; datasets are cited academically: MNIST (LeCun & Cortes, 2010), CelebA (Liu et al., 2015), EMNIST (Cohen et al., 2017), plus synthetic Gaussian and 2D toy distributions.

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * **Diffusion Schrödinger Bridge (DSB)** is a **foundational dynamic Schrödinger Bridge (SB) solver** for **continuous Euclidean state spaces $\mathbb{R}^d$** ($x \in \mathbb{R}^d$, applied to 2D/50D continuous vectors and flattened/grid RGB/grayscale images $d \in \{2, 5, 50, 784, 3072\}$).
  * **Zero mixed-type, zero temporal/sequence, zero conditioning structure:** DSB models a single static continuous random vector $X_0 \in \mathbb{R}^d$ transported over artificial diffusion time $t \in [0, T]$ ($N$ discrete steps) to a prior $X_N \sim p_{\mathrm{prior}}$ (either Gaussian or a second continuous data distribution $p'_{\mathrm{data}}$). It has **no** discrete/categorical codec, **no** temporal sequence axis $W$, **no** missingness masks, **no** static/dynamic split, and **no** conditional guidance mechanism.
* **Mathematical Formulation — Dynamic SB via Alternating Time-Reversal IPF (Sections 3.1–3.5 & Appendices D, E, H):**
  * **Discrete-time dynamic SB (Eq. 9):** Given a reference Markov chain $p(x_{0:N}) = p_0(x_0)\prod_{k=0}^{N-1} p_{k+1|k}(x_{k+1}\mid x_k)$ with Gaussian Euler–Maruyama reference transitions $p_{k+1|k}(x_{k+1}\mid x_k) = \mathcal{N}(x_{k+1}; x_k + \gamma_{k+1} f(x_k), 2\gamma_{k+1}\mathbf{I})$ (typically $f(x) = -\alpha x$, Brownian motion for $\alpha = 0$ or Ornstein–Uhlenbeck for $\alpha > 0$), find path measure $\pi^\star \in \mathscr{P}_{N+1}$ solving:
    $$\pi^\star = \arg\min\left\{\mathrm{KL}(\pi \mid p) : \pi \in \mathscr{P}_{N+1},\; \pi_0 = p_{\mathrm{data}},\; \pi_N = p_{\mathrm{prior}}\right\}.$$
  * **Iterative Proportional Fitting (IPF, Eq. 11 & Proposition 2):** Alternates half-bridge I-projections starting from $\pi^0 = p$:
    $$\pi^{2n+1} = \arg\min_{\pi_N = p_{\mathrm{prior}}} \mathrm{KL}(\pi \mid \pi^{2n}), \qquad \pi^{2n+2} = \arg\min_{\pi_0 = p_{\mathrm{data}}} \mathrm{KL}(\pi \mid \pi^{2n+1}).$$
    Proposition 2 proves each iterate is a time-reversal of the previous Markov chain: $q^n(x_{0:N}) = p_{\mathrm{prior}}(x_N)\prod_{k=0}^{N-1} p_{k|k+1}^n(x_k \mid x_{k+1})$ and $p^{n+1}(x_{0:N}) = p_{\mathrm{data}}(x_0)\prod_{k=0}^{N-1} q_{k+1|k}^n(x_{k+1} \mid x_k)$, avoiding explicit Schrödinger potential regression ($\phi_t, \psi_t$). Iteration $n = 0$ ($\pi^1 = q^0$) **exactly recovers Score-Based Generative Modeling (Song et al., 2021)**, while subsequent iterations $n \ge 1$ iteratively correct endpoint mismatch $p_N^n \ne p_{\mathrm{prior}}$ and $q_0^n \ne p_{\mathrm{data}}$, enabling finite short horizon $T$ and small $N$.
  * **Continuous-time IPF (Section 3.5, Proposition 6):** In continuous time, $(\Pi^{2n+1})^R$ solves $\mathrm{d}Y_t^{2n+1} = b_{T-t}^n(Y_t^{2n+1})\mathrm{d}t + \sqrt{2}\mathrm{d}B_t$ ($Y_0 \sim p_{\mathrm{prior}}$) and $\Pi^{2n+2}$ solves $\mathrm{d}X_t^{2n+2} = f_t^{n+1}(X_t^{2n+2})\mathrm{d}t + \sqrt{2}\mathrm{d}B_t$ ($X_0 \sim p_{\mathrm{data}}$), with alternating Nelson/Haussmann–Pardoux time-reversal drifts:
    $$b_t^n(x) = -f_t^n(x) + 2\nabla\log p_t^n(x), \qquad f_t^{n+1}(x) = -b_t^n(x) + 2\nabla\log q_t^n(x).$$
* **Three Variational Objectives — Mean-Matching vs. Drift-Matching vs. Score-Sum (Section 3.3 & Appendix E.2):**
  * **Option 1 — Score-Sum (App. E.2.1, Prop. 28, Eqs. 64–70, DISCARDED):** Estimates $\nabla\log p_{k+1}^n$ and $\nabla\log q_k^n$ via denoising score-matching and sums $2n$ networks at iteration $n$; discarded because memory and sampling cost grow linearly as $O(nN)$.
  * **Option 2 — Mean-Matching (Main Body Sec. 3.3, Prop. 3, Eqs. 12–13; USED FOR U-NET / IMAGES):** Parameterizes step means $F_{\alpha^n}(k, x) \approx x + \gamma_{k+1} f_k^n(x)$ and $B_{\beta^n}(k+1, x) \approx x + \gamma_{k+1} b_{k+1}^n(x)$ directly (constant $O(N)$ sampling and $O(1)$ network memory across IPF iterations):
    $$B_{k+1}^n = \arg\min_B \mathbb{E}_{p_{k,k+1}^n}\!\left[\|B(X_{k+1}) - (X_{k+1} + F_k^n(X_k) - F_k^n(X_{k+1}))\|^2\right],$$
    $$F_k^{n+1} = \arg\min_F \mathbb{E}_{q_{k,k+1}^n}\!\left[\|F(X_k) - (X_k + B_{k+1}^n(X_{k+1}) - B_{k+1}^n(X_k))\|^2\right].$$
    Preferred for residual U-Nets because residual skip connections naturally represent $x \mapsto x + \Phi(x)$ (App. E.2.3).
  * **Option 3 — Drift-Matching (App. E.2.2, Prop. 29, Eqs. 71–72; USED FOR 2D / GAUSSIAN MLPs):** Parameterizes drifts $f_{\alpha^n}(k, x)$ and $b_{\beta^n}(k+1, x)$ directly by dividing targets by $\gamma_{k+1}$:
    $$b_{k+1}^n = \arg\min_b \mathbb{E}_{p_{k,k+1}^n}\!\left[\|b(X_{k+1}) - (F_k^n(X_k) - F_k^n(X_{k+1}))/\gamma_{k+1}\|^2\right],$$
    $$f_k^{n+1} = \arg\min_f \mathbb{E}_{q_{k,k+1}^n}\!\left[\|f(X_k) - (B_{k+1}^n(X_{k+1}) - B_{k+1}^n(X_k))/\gamma_{k+1}\|^2\right].$$
    Used in Appendix J.1 because the 2D MLP architecture has no residual skip connection.
  * **Unweighted Loss (App. I, p. 53):** Explicitly states **no** per-step loss weighting $\lambda(k)$ is used (unlike Song et al. / Ho et al.).
* **Trajectory Cache / Replay Buffer & Practical Training Techniques (Appendix I, Algorithm 3, Techniques 1–6):**
  * **Closed-form $n = 0$ (Technique 2):** Since $f_{\alpha^0}(x) = -\alpha x$ is linear, iteration 0 can sample $(X_k, X_{k+1})$ in closed form without full trajectory rollout.
  * **Cached Trajectory Buffer (Technique 3, Algorithm 3):** For $n \ge 1$, simulating a full $N$-step Euler–Maruyama trajectory per gradient step is prohibitively slow and consecutive time indices along a trajectory are correlated. DSB therefore simulates and stores $M$ full trajectories $\{X_k^j\}_{k=0}^N$ in a cache, draws uniform random mini-batches $I \subset \{0, \dots, N-1\} \times \{1, \dots, M\}$ for gradient updates, and refreshes the cache every $R$ optimizer iterations.
  * **Prior Mean/Variance Tuning (Technique 4):** Match mean of $p_{\mathrm{prior}}$ to $p_{\mathrm{data}}$ and set prior variance $\ge \sigma_{\mathrm{data}}^2$.
  * **Network Warm-Starting (Technique 5):** Initialize $(\alpha^n, \beta^n)$ from $(\alpha^{n-1}, \beta^{n-1})$ instead of training from scratch at each IPF iteration.
  * **EMA (Technique 6):** Exponential moving average of weights with decay **`0.999`**.
* **Backbone Architectures & Parameter Counts:**
  * **2D Toy & Gaussian MLP (Sec. 4 & App. J.1 Fig. 9):** Non-residual MLP with sinusoidal `PositionalEncoding` (Vaswani et al., 2017): `MLPBlock(1a)` `(d, 16, 32)` on $x$, `MLPBlock(1b)` `(16*, 16, 32)` on time encoding (caption prints `(1, 16, 32)` — see Anomaly #6), concatenated to 64 and passed through `MLPBlock(2)` `(64, 128, 128, d)`. Reported parameter counts: **`26,498`** for 2D ($d=2$), **`~30k`** (`small`) and **`~240k`** (`large`, 2× latent dims) for Gaussian ($d \in \{5, 50\}$).
  * **Image U-Net (Sec. 4 & App. J.2):** Reduced U-Net from Nichol & Dhariwal (2021) with base channels reduced from `128` to **`64`** for compute savings (exact parameter count **never reported** in the paper; two separate networks $F_\alpha$ and $B_\beta$ are maintained).
* **Sampling Cost (NFE) & Exact Likelihood ODE:**
  * **Euler–Maruyama Sampling (Sec. 3.3, Alg. 1):** Strictly **`N` NFE** (one pass through $B_{\beta^L}$ per step $k = N, \dots, 1$, with **no** Langevin corrector steps — App. J.2 explicitly drops correctors because they double NFE). Tested regimes: `N = 20` (Gaussian & 2D toy), `N = 2` (failure mode), `N ∈ {10, 12, 20, 30, 40}` (MNIST), `N = 50` (CelebA & 2D interpolation), `N = 30` (EMNIST $\leftrightarrow$ MNIST).
  * **Exact Log-Likelihood Probability Flow ODE (App. H.3, Eqs. 94–96):** Derives $\mathrm{d}\tilde{X}_t^\star = \frac{1}{2}(f_t^\star - b_t^\star)\mathrm{d}t$ (using *both* forward and backward converged networks) with Skilling–Hutchinson divergence trace estimation, **but runs zero NLL / BPD experiments in the paper**.
* **Direct Theoretical & Architectural Relation to DISB (Direct–Inverse Schrödinger Bridge):**
  * **Foundational ancestor:** DSB (`NeurIPS 2021`) is the original neural dynamic Schrödinger Bridge algorithm that established alternating time-reversal IPF over continuous diffusions (avoiding potential regression / state discretization) and proved finite-horizon ($T < \infty$) generative transport and arbitrary-prior distribution bridging.
  * **Exact structural gaps addressed by DISB and modern SB/bridge-matching successors:**
    1. *Iterative drift / error accumulation & cache overhead:* DSB requires sequential multi-round IPF ($L = 8$–$20$ rounds), full $N$-step Euler–Maruyama trajectory simulation + cache refreshes inside training, and dual network approximation errors that accumulate across IPF iterations (explicitly visible in Fig. 2 blue curve and Fig. 12 $N=2$ collapse). Subsequent bridge-matching methods (IDBM, DSBM, IPMF, CSBM) and **DISB** eliminate sequential score/mean-matching drift accumulation or formulate direct–inverse bidirectional bridge coupling directly.
    2. *Purely static continuous $\mathbb{R}^d$ vs. mixed-type sequential tabular & time-series:* DSB has no sequence axis $W$, no variable-length / active-mask handling $m$, no mixed discrete/continuous codecs (categorical/binary/ordinal/missingness indicators), no temporal-feature axial backbone (`WindowAxial`), and no plug-and-play conditional SMC / paired conditional bridge inference. Hence DSB serves as a **theoretical foundational anchor** for DISB rather than a directly runnable time-series or sequential tabular baseline on Paper 4's `P01`–`P07` benchmarks.

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (`0` Numbered or Unnumbered Tables; `3` Pseudocode Algorithms)

Programmatic verification of `src/main.tex` (5,115 lines) and `paper.pdf` (59 pages) confirms **zero (`0`) compiled tables** anywhere in the paper (documented in [`tables_paper/README.md`](tables_paper/README.md); zero fabricated CSVs created). Three pseudocode floats exist:
1. **Algorithm 1** (Sec. 3.3, p. 7, `algo:ipf_score`): *Diffusion Schrödinger Bridge* (online Euler–Maruyama alternating IPF).
2. **Algorithm 2** (App. C.3.1, p. 30): *Generalized score-matching* (contains double-sum and input typos; see Anomaly #10).
3. **Algorithm 3** (App. I, p. 54, `algo:ipf_score_cached`): *Cached Diffusion Schrödinger Bridge* (trajectory replay cache; contains backward-step indexing/evaluation typos; see Anomaly #2).

#### Compiled Figures (`18` Figures: `7` Main Body + `11` Appendix; `124` Active `\includegraphics` Calls / `115` Unique Assets + `37` Unused Assets)

Complete per-figure extraction—separating Caption/Text Claims vs. direct `read_file` visual inspection and full pixel-calibrated numeric tables for Figures 2 and 6—is documented in [`figures_paper.md`](figures_paper.md):
* **Main-Body Figures (Figures 1–7, pp. 2–10):** S-curve IPF overview schematic (Fig. 1 — N=30 assets vs N=20 caption and reversed Row 1 middle panels), **empirical Gaussian ground-truth convergence** (Fig. 2 — pixel-calibrated across all 10 iters), 2D toy comparison (Fig. 3 — Iter 15 assets labeled Iter 20), CelebA $32\times 32$ trajectory (Fig. 4 — reverse time axis & $T=0.63$ schedule contradiction), MNIST $N=12$ samples (Fig. 5), **empirical MNIST FID vs. DSB iterations** (Fig. 6 — pixel-calibrated: `N=10` `91.2→16.0→18.0`, `N=20` `36.5→13.2→13.3`, flat dashed `N=40` at `9.4`), and Swiss-roll$\to$S-curve + EMNIST$\to$MNIST transport (Fig. 7).
* **Appendix Figures (Figures 8–18, pp. 46–59):** Gaussian contraction rate $\kappa^2(\alpha,\beta)$ heatmap (Fig. 8), 2D MLP TikZ diagram (Fig. 9 — `(1,16,32)` vs `26,498` param arithmetic), 8-dataset 2D grid (Fig. 10), prior variance sensitivity on circles (Fig. 11), $N=2$ failure mode (Fig. 12), MNIST latent interpolation (Fig. 13), high-quality $N=30$ MNIST samples (Fig. 14), CelebA temperature scaling (Fig. 15), CelebA OU latent walk (Fig. 16), MNIST$\to$EMNIST transport (Fig. 17), and 3 additional 2D manifold interpolations (Fig. 18).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets & Experimental Regimes (All 5 Regimes in Section 4 & Appendix J)

| Regime | Dataset(s) | Dim $d$ | Network & Objective | Diffusion Schedule & Horizon | Optimizer, Cache & Training Budget | Evaluation Metric(s) |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **1. Analytic Gaussian SB** (Sec. 4, App. G.2, Fig. 2) | $p_{\mathrm{data}} = \mathcal{N}(\pm a, \mathbf{I})$, $p_{\mathrm{prior}} = \mathcal{N}(\mp a, \mathbf{I})$, $a = 0.1\cdot\mathbf{1}$ | `5`, `50` | `small` MLP (~30k) & `large` MLP (~240k, 2× latent); Drift-matching (App. E.2.2) | Brownian ($f=0$), $N=20$, $\gamma = 1/40$, $T=0.5$ ($2T=1$) | BS `128`; `10k`, `20k`, or `50k` iters/DSB (from Fig. 2 legend only); 10 DSB iters | Empirical 1st-component Mean (`-0.1`), Variance (`1.0`), Cross-Covariance (`0.6180`) vs closed-form |
| **2. 2D Toy Density Generation** (Sec. 4, App. J.1, Figs. 1, 3, 10–12) | 8 synthetic 2D sets: `circle`, `scurve`, `8gaussians`, `mixture`, `checker`, `moon`, `swiss`, `pinwheel` | `2` | MLP + PosEnc (Fig. 9, `26,498` params); Drift-matching | OU $f(x) = -\alpha x$, $\alpha = 1/\sigma_{\mathrm{data}}^2$, $p_{\mathrm{prior}} = \mathcal{N}(0, \sigma_{\mathrm{data}}^2\mathbf{I})$, $N=20$, $\gamma_k=0.01$, $T=0.2$ (plus $N=2$ failure test) | Adam ($\beta_1=0.9$, lr `1e-4`), BS `512`, cache `10^4` refreshed every `10^3` iters, `10^4` iters/DSB (30k for $N=2$), up to 20 DSB iters; Intel i7-10850H CPU | **Qualitative scatter plots only** (0 quantitative metrics) |
| **3. MNIST Generation** (Sec. 4, App. J.2, Figs. 5, 6, 13, 14) | MNIST handwritten digits ($28\times 28\times 1$) | `784` | Reduced Nichol & Dhariwal U-Net (`64` base ch); Mean-matching | Symmetric triangular $\gamma_k \in [10^{-5}, 10^{-1}]$; $N \in \{10, 12, 20, 30, 40\}$; $p_{\mathrm{prior}} = \mathcal{N}(0, \mathbf{I})$ | Adam ($\beta_1=0.9$, lr `1e-4`), EMA `0.999`, BS `128`; baseline cache `5e4 × 10 = 5e5` refreshed every `10^3`, `5e3` iters/DSB (Fig. 14 high-quality: $N=30$, `15e3` iters, cache `M=500`, 12 DSB iters); up to 4× V100 GPUs | **FID** (Fig. 6 for $N=10,20,40$, 10 DSB iters; protocol unstated) + visual grids |
| **4. CelebA Generation** (Sec. 4, App. J.2, Figs. 4, 15, 16) | Downscaled CelebA faces ($32\times 32\times 3$) | `3,072` | Reduced Nichol & Dhariwal U-Net (`64` base ch); Mean-matching | Claimed symmetric triangular $\gamma_k \in [10^{-5}, 10^{-1}]$ (App. J.2) vs Fig. 4 $N=50, T=0.63$ (contradictory!); $p_{\mathrm{prior}} = \mathcal{N}(0, \mathbf{I})$ | Adam ($\beta_1=0.9$, lr `1e-4`), EMA `0.999`, BS `256`, cache `250 × 1` refreshed every `10^2`, `5e3` iters/DSB, 10 DSB iters; up to 4× V100 GPUs | **Qualitative visual grids only** (0 quantitative metrics) |
| **5. Dataset Interpolation / Transport** (Sec. 4, App. J.3, Figs. 7, 17, 18) | 2D pairs (`Swiss-roll↔S-curve`, `Circles→S-curve`, `Moons↔S-curve`); Image pair (`EMNIST [5 letters, upper/lower = 10 classes] ↔ MNIST`) | `2`, `784` | Same MLP (2D) & U-Net (images); reference dynamics warm-started from Gaussian-prior DSB | 2D: $N=50$ ($T=1$ in Fig. 7 vs $T=0.5$ in Fig. 18); EMNIST$\leftrightarrow$MNIST: $N=30, T=1.5$ | Same as regimes 2 & 3 (Fig. 18 filenames indicate `30,000` steps/DSB); 9–10 DSB iters | **Qualitative visual grids only** (0 quantitative metrics) |

#### Data Preprocessing, Normalization & Post-Processing
* **Completely undocumented in paper prose:** Neither pixel scaling (`[0, 1]` vs `[-1, 1]` vs dequantization), CelebA center-crop/resize transformation before $32\times 32$ downscaling, EMNIST exact 5-letter subset (`A–E`? split `'letters'` vs `'byclass'`?), 2D toy coordinate scaling (`[-15, 15]` seen in plots), nor output clamping before FID/plotting is specified anywhere in the paper.

#### Split Topology & Authors' Exact Motivation
* **Split Classification:** **`NO_HOLDOUT_POPULATION`** (unconditional generative density estimation / optimal-transport coupling over full empirical distributions $p_{\mathrm{data}}$ and $p_{\mathrm{prior}}$; **no train/validation/test split is ever specified** for MNIST, CelebA, or EMNIST, and synthetic 2D/Gaussian distributions are sampled online from analytic generators).
* **Authors' Exact Motivation:**
  * Section 1 & Section 4 frame all experiments as **proof-of-concept validation of a general continuous-space IPF/SB solver**: (1) analytic Gaussian coupling recovery (Fig. 2) verifies DSB recovers the *exact* Schrödinger Bridge cross-covariance, not merely marginal densities; (2) 2D toy manifolds at tiny horizon $T=0.2, N=20$ (Figs. 1, 3, 10–12) isolate where classical 1-iteration SGM fails due to $p_N \not\approx p_{\mathrm{prior}}$ and where iterative IPF restores fidelity; (3) MNIST and $32\times 32$ CelebA (Figs. 4–6, 13–16) demonstrate scalability to high-dimensional $d = 784$–$3072$ image distributions with fewer diffusion steps ($N = 10$–$50$ vs $N=100$–$1000$ in Song & Ermon 2019/2020); (4) Swiss-roll$\leftrightarrow$S-curve and EMNIST$\leftrightarrow$MNIST (Figs. 7, 17–18) validate non-Gaussian arbitrary-prior bridging.
  * **Zero temporal/sequential evaluation:** No chronological split, entity holdout, forecasting horizon, or longitudinal evaluation exists in the paper.

#### Evaluation Protocol, Seeds & Replicates
* **Quantitative Metrics:** Only two quantitative figures exist in the entire 59-page paper: (1) empirical 1st-component mean/variance/covariance on Gaussian SB (Fig. 2; sample count unstated); (2) MNIST FID (Fig. 6; reference split, sample count, and Inception-v3 backend unstated).
* **Seeds & Replicates:** **Zero random seeds** and **zero multi-seed error bars / replicate counts** are reported anywhere in the paper.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Paper Text/Equations/Figures)

1. **Mean-Matching Loss Sign Flip in Appendix I Eq. (97) (`main.tex:4667` vs Prop. 3 Eq. 12 `main.tex:646`):**
   * Main-body Proposition 3 Eq. (12) correctly writes target $X_{k+1} + F_k^n(X_k) - F_k^n(X_{k+1})$, whereas Appendix I Eq. (97) flips the sign to **`X_{k+1}^j + F_k^n(X_{k+1}^j) - F_k^n(X_k^j)`**! Additionally, Eqs. (97)–(98) normalize by $M^{-1}$ rather than $|I|^{-1}$ and omit `\dots` in $I \subset \{0, N-1\} \times \{1, M\}$.
2. **Algorithm 3 Backward Update Bugs (`main.tex:4710`, p. 54):**
   * Line 11 of Algorithm 3 writes $X_k^j = X_{k+1}^j + \gamma_k b_{\beta^n}(k, X_k^j) + \sqrt{2\gamma_{k+1}} Z_k^j$, containing **three simultaneous indexing/evaluation errors**: evaluates the drift at the output $X_k^j$ instead of input $X_{k+1}^j$, uses step index $k$ instead of $k+1$ on $\gamma_k$ and $b_{\beta^n}$, and mismatches $\gamma_k$ (drift) vs $\gamma_{k+1}$ (noise).
3. **CelebA Schedule Contradiction Between Appendix J.2 and Figure 4 (`main.tex:4909–4914` vs `main.tex:971–986`):**
   * Appendix J.2 defines a single symmetric triangular schedule with $\gamma_0 = 10^{-5}, \bar{\gamma} = 10^{-1}$ for all image runs (and writes `\{\gamma_k\}_{k=0}^N`, $N+1$ entries instead of $N$). At $N = 50$, that schedule sums to **$T = 2.500$**, contradicting Figure 4's **$T = 0.63$** (which requires $\bar{\gamma} \approx 0.0252$); moreover, Figure 4 plots reverse time ($t=0$ noise $\to t=0.63$ faces) and labels `im_grid_30.png` as $t=0.60$ even though step 30 of a symmetric 50-step schedule lies near $t \approx 0.43$.
4. **Figure 1 Caption vs. Compiled Image Assets (`main.tex:143–191, 220–222`):**
   * Caption claims $N = 20$ steps and $5$ DSB iterations, yet compiled files are `registration_{0, 8, 15, 23, 29}` (**$N = 30$**) and Row 4 uses `10000_backward_6_registration_*.png` (**Iteration 6**). Worse, Row 1 (`Forward DSB 1`) places the 3 intermediate panels in **reversed order (`0, 23, 15, 8, 29`)**, visibly making the S-curve blur, sharpen back up, then re-blur on p. 2!
5. **Figure 3 & Figure 10 Iteration Mismatch (`main.tex:922–924, 4833–4834`) & Figure 11 Asset Mismatch (`main.tex:4856`):**
   * Both Figure 3 and Figure 10 claim Row 3/Row 4 shows **DSB Iteration 20**, yet `scurve` and `circle_gaussian_adaptive` actually load **`9999_backward_15_registration_19.png`** (**Iteration 15**). In Figure 11, panel `(a)` labeled `$p_{\mathrm{prior}}$` actually loads `9999_backward_1_registration_19.png` (Iteration 1 output at $t=0$, not $p_{\mathrm{prior}}$).
6. **Figure 9 Architecture Shape vs. Reported Parameter Count (`main.tex:4791–4793`, p. 55):**
   * Caption specifies `MLPBlock (1a)` `(2, 16, 32)`, `MLPBlock (1b)` `(1, 16, 32)`, and `MLPBlock (2)` `(64, 128, 128, 2)` totaling `26,498` parameters. Direct weight+bias summation gives `26,258` (`240` short = `15 × 16`), proving `MLPBlock (1b)` takes a **`16`-dim** `PositionalEncoding` input `(16, 16, 32)` rather than `(1, 16, 32)`.
7. **Gaussian Experiment Confounded Ablation & Mean-Sign Swap (Sec. 4 p. 8–9 vs Fig. 2 & App. G.2):**
   * Section 4 states $p_{\mathrm{data}} = \mathcal{N}(+a, \mathbf{I})$ and $p_{\mathrm{prior}} = \mathcal{N}(-a, \mathbf{I})$, whereas Appendix G.2 ($\nu_0 = \mathcal{N}(-a, \mathbf{I})$) and Figure 2 (`mean.png` converging to **`-0.100`**) swap the signs. Furthermore, Section 4 prose claims increasing network size (`small` $\to$ `large`) solves $d=50$, hiding the fact (visible only in `mean.png`'s legend) that `large / d=50` was also trained for **5× more iterations (`50k` vs `10k`)**.
8. **2D Interpolation Horizon & Iteration Contradictions (Fig. 7 vs App. J.3 & Fig. 18):**
   * Figure 7 Row 1 claims Swiss-roll $\to$ S-curve uses **$T = 1$** ($N = 50$) with snapshots labeled $t = 0, 0.4, 0.6, 1$ (yet loads `registration_{0, 19, 39, 49}`, where step `39` is $0.78$, not $0.6$), whereas Figure 18 (also $N=50$) claims **$T = 0.5$** (`t = 0, 0.15, 0.30, 0.5`, matching $\gamma_k = 0.01$) and its filenames carry `30000_` (30k steps vs App. J.1's 10k).
9. **MNIST Cache Size & Undocumented FID Protocol (Fig. 6 & App. J.2):**
   * Figure 6 plots `N = 40` as a flat constant dashed line (`~9.4`) without explaining whether it is SGM (Iter 1) or converged DSB, omits dataset/split/sample-count/Inception details, and shows late-iteration FID upticks (`N=10` `16.0→18.1`; `N=20` `13.2→14.6`). Appendix J.2 states baseline MNIST cache is `5 × 10^4` samples (`5 × 10^5` pairs) on p. 56, then writes *"The number of samples in the cache is $M = 500$"* (100× smaller, missing period) for high-quality MNIST on p. 57.
10. **Theoretical & Proof Typos Across Main Text and Appendices:**
    * **Theorem 1(a) (p. 4 vs App. C.2 Eq. 38 p. 25):** Main statement writes `B_\alpha \exp[-\alpha^{1/2} T]`, whereas the proof establishes `C_1 \exp[-\alpha T]` (and p. 27 writes `b_2 = 2\alpha w_{t_k} + s_\theta` instead of `\alpha w_{t_k} + 2 s_\theta`).
    * **Proposition 4 prose (Sec. 3.4, p. 8, `main.tex:774`):** States convergence rate *"of order $o(n)$"* instead of **$o(1/n)$** (`o(n^{-1})`).
    * **Appendix C.3.1 Eq. (49) & Algorithm 2 (pp. 29–30):** Eq. (49) drops the negative sign in `-(2\gamma_{k+1})^{1/2}` (should be `-(2\gamma_{k+1})^{-1/2}`); Algorithm 2 takes `(b_k)` as input instead of `(f_k)` and puts a **duplicate `\sum_{j=1}^M`** inside the empirical loss on line 9.
    * **Appendix H.3 (`main.tex:4633, 4651`, p. 53):** Duplicate `\label{eq:neural_ode}` causes `"Similarly to (96)"` to self-reference Eq. (96) instead of Eq. (95).
    * **Consistent spelling/editorial typos:** `"Ornstein-Ulhenbeck"` (throughout pp. 4, 16, 18, 21, 25, 29, 31, 57, 58), `"DBS iteration"` (App. I p. 55), `"30 diffusions steps"` (Fig. 17 p. 59), `"From left to right to right"` (Fig. 16 p. 58).

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, License, File Tree, AST Check & Dependencies

| Attribute | Verified Value (`JTT94/diffusion_schrodinger_bridge`) |
| :--- | :--- |
| **GitHub URL** | `https://github.com/JTT94/diffusion_schrodinger_bridge` (`git remote -v`) |
| **Branch** | `main` (`origin/main`) |
| **Verified Commit SHA (`HEAD`)** | `1c82eba0a16aea3333ac738dde376b12a3f97f21` (`2021-11-23 12:57:13 +0000`, `"Merge branch 'main' of https://github.com/JTT94/diffusion_schrodinger_bridge into main"`) |
| **License** | **MIT License** (`LICENSE:1–21`; retains anonymized NeurIPS placeholder `Copyright (c) 2021 anon284` at `LICENSE:3`, and `README.md:50` still prints `git clone https://github.com/anon284/schrodinger_bridge.git`) |
| **Static AST Check (`python3 -B`)** | **27 / 27 `.py` files pass `ast.parse`, 0 syntax errors** |
| **Custom C++/CUDA Extensions** | **None** (`0` `.cu`/`.cpp`/`.c`/`.h`/`.pyx`/`setup.py`/`torch.ops` files; pure PyTorch + NumPy + SciPy + scikit-learn + Hydra + `accelerate`) |

* **Complete Repository File Tree (`27` `.py`, `9` `.yaml`, `0` notebooks, `0` eval scripts):**
  * **Root:** `main.py` (Hydra entrypoint calling `IPFSequential(args).train()`), `data.py` (MNIST & CelebA download helper), `conda.yaml`, `LICENSE`, `README.md`, `schrodinger_bridge.png`.
  * **`conf/` (`9` YAMLs):** `config.yaml`, `mnist.yaml`, `job.yaml`, `launcher/local.yaml`, `dataset/{2d,celeba,stackedmnist}.yaml`, `model/{Basic,UNET}.yaml`.
  * **`bridge/`:** `langevin.py` (`Langevin`, `grad_gauss`, `ornstein_ulhenbeck`).
  * **`bridge/data/` (`8` `.py`):** `__init__.py` (dead legacy NCSN/CIFAR10/LSUN loader unused by runner), `cacheloader.py`, `two_dim.py`, `stackedmnist.py`, `celeba.py`, `emnist.py`, `utils.py`, `vision.py`.
  * **`bridge/models/` (`8` `.py`):** `basic/{basic,layers,time_embedding}.py` (`ScoreNetwork`, `MLP`, unused `ConvEncoder`/`ConvDecoder`, Fairseq sinusoidal `get_timestep_embedding`), `unet/{unet,layers,fp16_util}.py` (`UNetModel`, `SuperResModel` ported from Nichol & Dhariwal 2021).
  * **`bridge/runners/` (`6` `.py`):** `__init__.py` (`repeater`), `ipf.py` (`IPFBase`, `IPFSequential`), `config_getters.py`, `ema.py` (`EMAHelper`), `logger.py` (`CSVLogger`, `NeptuneLogger`), `plotters.py` (`TwoDPlotter`, `ImPlotter`).
* **Dependencies & Build Risk (`conda.yaml:1–80`):**
  * **Platform-locked legacy conda export:** Hardcodes Linux-64 binary build hashes (`ld_impl_linux-64=2.33.1`, `libgcc-ng=9.1.0`, `python=3.8.5`), preventing direct installation on macOS/ARM64. Also names the env `bridge_test` (`conda.yaml:1`) while `README.md:58` instructs `conda activate bridge`. Lists `pot==0.7.0` (`conda.yaml:55`), which is **never imported anywhere** in the repo.
  * **Breaking Modern Python/PyTorch/Ecosystem APIs:**
    1. **`accelerate==0.2.1` breaking change (`bridge/runners/ipf.py:29`):** Calls `Accelerator(fp16=False, cpu=args.device == 'cpu')`. Modern `accelerate` removed the `fp16` keyword argument (replaced by `mixed_precision`), crashing immediately at startup on modern installs without patching.
    2. **`pytorch_lightning==1.2.10` breaking import (`bridge/runners/logger.py:2–4`):** Hard-imports `NeptuneLogger` and `CSVLogger` from `pytorch_lightning.loggers` at module import time (even when `LOGGER: CSV` or `NONE`); `NeptuneLogger` was removed in modern Lightning and `neptune-client` is omitted from `conda.yaml`.
    3. **Deprecated PyTorch 1.8 API (`bridge/data/utils.py:6`):** Imports `from torch.utils.model_zoo import tqdm`, removed in PyTorch `≥ 2.0`.
    4. **Hydra 1.0 (`hydra-core==1.0.6`):** Uses Hydra 1.0 `@package _global_` / `@package hydra` config composition (`conf/config.yaml:1`, `conf/job.yaml:1`) and `defaults` order semantics that emit warnings/errors under Hydra `≥ 1.1` without migration.
    5. **Hardware:** 2D runs on CPU (`2d.yaml:18`); MNIST/CelebA default to `device: cuda` + `dataparallel: True` (`README.md:74` reports *"2 high-memory V100 GPUs"* vs Paper App. J.2's *"up to 4 NVIDIA Tesla V100"*).

---

### 2.2 Data Acquisition, Loaders, Splits & Preprocessing Audit (All 5 Paper Regimes)

1. **Analytic Gaussian SB ($d \in \{5, 50\}$, Sec. 4 & Fig. 2):**
   * **COMPLETELY ABSENT from repository.** Neither `bridge/data/two_dim.py`, `bridge/runners/config_getters.py`, nor `conf/dataset/` defines any Gaussian $d=5$ or $d=50$ dataset or experiment. `get_models` (`config_getters.py:34`) instantiates `ScoreNetwork()` with zero arguments (hardcoding `x_dim=2`).
2. **2D Toy Datasets (`bridge/data/two_dim.py:9–91`, `conf/dataset/2d.yaml:1–52`, `config_getters.py:100–110, 184–189`):**
   * All **8** toy datasets from Figure 10 are implemented: `mixture`, `scurve`, `swiss`, `moon`, `circle`, `checker`, `pinwheel`, `8gaussians`. Generated online with `npar = max(args.npar, args.cache_npar) = 10000` (`2d.yaml:31,34`; `config_getters.py:102`) and rescaled to roughly `[-15, 15]^2` (`scurve`/`swiss`/`moon`: standardized × `7`; `circle`: `factor=0.5` × `10`; `checker`/`pinwheel`: × `7.5`; `8gaussians`: radius `4` × `3`).
   * **Zero seeds in data generation:** `two_dim.py:18, 24, 30, 36` pass `random_state=None` to `sklearn.datasets`, and `lines 12, 40, 54, 74` draw unseeded random numbers.
   * **Split topology (`NO_HOLDOUT_POPULATION`):** All 10,000 points form a single `TensorDataset` (`two_dim.py:90`); zero test split exists.
   * **Undocumented 100-sample pooled scalar variance estimator (`config_getters.py:184–189`):** When `final_adaptive: True` (`2d.yaml:12`), `mean_final = vec.mean(axis=0)` and `var_final = vec.var()` are estimated from only **`NAPPROX = 100`** samples (`batch_size=100`, unshuffled `DataLoader`), pooling variance across both $x$ and $y$ into a single scalar.
3. **MNIST (`bridge/data/stackedmnist.py:13–71`, `conf/dataset/stackedmnist.yaml`, `conf/mnist.yaml`, `data.py:24–32`, `config_getters.py:127–148`):**
   * Downloads via `torchvision.datasets.MNIST(..., train=True, download=True)` (`60,000` training images only; **MNIST test set is never loaded**).
   * **Preprocessing (`stackedmnist.py:25–29`):** `Resize(28) -> ToTensor() -> Normalize((0.5,), (0.5,))` — scales pixels to **`[-1, 1]`** (undocumented in paper).
   * **Reload bug (`config_getters.py:130–131`, `stackedmnist.yaml:20`):** Line 130 checks `load = os.path.exists(saved_file)`, then line 131 **unconditionally overwrites it with `load = args.load`** (`False` by default!), rebuilding `data.pt` and dumping **10,000 `.jpg` files** (`stackedmnist.py:49–53`) plus debug file `"ali.png"` (`line 60`) on every run unless `load=True` is passed on CLI. Even for 1-channel MNIST, `lines 33–45` build three redundant shuffled dataloaders (`R, G, B`).
   * **Severe hyperparameter & prior mismatches vs Paper App. J.2:**
     * `stackedmnist.yaml:17, 19, 36, 43, 48, 52` sets `adaptive_mean: True` (mean from 100 samples, NOT zero-mean $\mathcal{N}(0, \mathbf{I})$), `use_prev_net: False` (reinitializes networks from scratch every IPF iteration, contradicting Technique 5!), `num_iter: 500000` (**100×** paper's `5,000` and `README.md:71`'s `5000`), `num_steps: 30`, `cache_npar: 1000`, `num_cache_batches: 1` (or `10` in `conf/mnist.yaml:18` → `300,000` stored trajectory steps vs paper's `5e4 × 10 = 5e5`).
4. **CelebA (`bridge/data/celeba.py:9–143`, `conf/dataset/celeba.yaml:1–55`, `config_getters.py:114–124, 177–182`):**
   * Loads `CelebA(root, split='train', download=False)` (`162,770` training images only; `test_transform` at `config_getters.py:117` is unused dead code).
   * **Fragile/deprecated Google Drive download (`celeba.py:37–43, 102–111`, `utils.py:132–172`):** Uses hardcoded 2019 Google Drive IDs with deprecated `download_warning` cookie parsing (regularly fails today due to Google Drive quota/interstitial HTML).
   * **Major config/scaling mismatches vs Paper Sec. 4 & App. J.2:**
     * `celeba.yaml:8` sets **`image_size: 64`** (`d = 12,288`) instead of paper's **`32`** (`d = 3,072`).
     * `config_getters.py:116` uses `CenterCrop(140) -> Resize(image_size) -> RandomHorizontalFlip -> ToTensor()`, leaving pixels in **`[0, 1]`** (NOT `[-1, 1]`, inconsistent with MNIST!).
     * `celeba.yaml:18–20` sets `adaptive_mean: True` and **`var_final: .5 * torch.ones(...)`** (**variance `0.5`** around empirical scalar mean `~0.45`, NOT $\mathcal{N}(0, \mathbf{I})$ as App. J.2 claims!).
     * `celeba.yaml:35, 42–43, 48–50` sets `batch_size: 128` (vs paper `256`), `cache_npar: 300` (vs paper `250`, storing ALL `50` steps = `15,000` pairs vs paper's *"1 time-point sampled from each trajectory"*), `num_iter: 50000` (10× paper's `5,000`), and `gamma_max: 0.1` (`T = 2.500` vs Fig. 4's `T = 0.63`).
5. **Dataset Interpolation / Transfer (`bridge/data/emnist.py:13–26`, `config_getters.py:105–111, 137–172`, `data.py:14`):**
   * **2D Transfer (`2d.yaml:7–9`):** Wired (`transfer=True`, `Dataset_transfer=2d`, `data_transfer=circle`), but uses `var_final = 1000.0` (`#infty like` near-Brownian reference at `config_getters.py:110`) — **no** Gaussian-prior DSB reference warm-start as Paper App. J.3 describes.
   * **EMNIST $\leftrightarrow$ MNIST Transfer — BROKEN STUB:** `bridge/data/emnist.py:17–18` blindly calls `torch.load(os.path.join(root, "data.pt"))` and `targets.pt` with **zero download or 5-letter class-filtering code**; `data.py:14` imports `EMNIST` but never calls it; and `celeba.yaml:14` / `stackedmnist.yaml:13` set `Dataset_transfer: mnist`, which mismatches `DATASET_STACKEDMNIST = 'stackedmnist'` (`config_getters.py:85`), causing `UnboundLocalError: local variable 'final_ds' referenced before assignment` if `transfer=True` is enabled!

---

### 2.3 Core Algorithm, Architecture, Parameter Counts, Cache & Sampling Audit

* **Exact Verified Parameter Counts & Silent U-Net Attention Disabling Bug (`conf/model/UNET.yaml:9`, `config_getters.py:50–52`, `bridge/models/`):**
  * **`ScoreNetwork` (`bridge/models/basic/basic.py:7–37`):** Default `encoder_layers=[16], pos_dim=16, decoder_layers=[128,128], x_dim=2` with `LeakyReLU(0.01)` yields **`26,498` parameters** — matching Paper Figure 9 (`26498`) to the exact integer and **100% confirming Stage 1 Anomaly #6** (`t_encoder` input is `pos_dim=16`, NOT `1`!). (Analytical check for Gaussian scaling: `d=5` gives `26,933`; `d=50` small gives `33,458`; doubling `encoder_layers=[32], pos_dim=32, decoder_layers=[256,256]` at `d=50` gives `118,578`, whereas paper states `240k` = ~2 networks combined or wider MLP.)
  * **CRITICAL BUG — `attention_resolutions: "168"` (`conf/model/UNET.yaml:9` & `config_getters.py:50–52`):** Missing comma (`"168"` instead of `"16,8"`) causes `image_size // int("168") == 0` for `image_size ∈ {28, 32, 64}`, setting `attention_resolutions = (0,)` and **silently disabling ALL encoder and decoder spatial `AttentionBlock`s** (leaving only the single bottleneck `middle_block` attention!):

| Model Configuration | `channel_mult` | `attention_resolutions` | Active `AttentionBlock`s | Params (1 Net) | Params (2 Nets: `f` + `b`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ScoreNetwork` 2D** (`basic.py:7`) | — | — | `0` | **`26,498`** | `52,996` |
| **`UNetModel` MNIST `28×28` (shipped `"168"`)** | `(1, 2, 2)` | `(0,)` *(bug!)* | **`1`** | `6,615,361` | `13,230,722` |
| **`UNetModel` MNIST `28×28` (fixed `"16,8"`)** | `(1, 2, 2)` | `(1, 3)` | `6` | `6,699,201` | `13,398,402` |
| **`UNetModel` CelebA `32×32` (shipped `"168"`)** | `(1, 2, 2, 2)` | `(0,)` *(bug!)* | **`1`** | `9,262,019` | `18,524,038` |
| **`UNetModel` CelebA `32×32` (fixed `"16,8"`)** | `(1, 2, 2, 2)` | `(2, 4)` | `11` | `9,925,059` | `19,850,118` |
| **`UNetModel` CelebA `64×64` (shipped `"168"`)** | `(1, 2, 3, 4)` | `(0,)` *(bug!)* | **`1`** | `20,972,867` | `41,945,734` |
| **`UNetModel` CelebA `64×64` (fixed `"16,8"`)** | `(1, 2, 3, 4)` | `(4, 8)` | `11` | `23,034,307` | `46,068,614` |

* **IPF Mean-Matching vs. Drift-Matching & Sign Confirmation (`bridge/langevin.py:47–124`, `bridge/runners/ipf.py:364–373`):**
  * **Confirms Stage 1 Anomaly #1:** Both `record_init_langevin` (`langevin.py:74`) and `record_langevin_seq` (`langevin.py:108, 122`) compute target `out[:, k, :] = t_old - t_new` = $F(X_k) - F(X_{k+1})$, and `ipf.py:367–373` minimizes `F.mse_loss(net(x, eval_steps) - x, out)` (for `mean_match=True`) or `F.mse_loss(net(x, eval_steps), out)` (for `mean_match=False`). Thus the code matches main-body Proposition 3 Eq. (12)–(13) and proves Appendix I Eq. (97) had a sign-flip typo!
  * **`mean_match=False` is NOT Drift-Matching (`langevin.py:74, 112, 119–122`):** Notice `# / (2 * gamma)` is commented out on `line 74` and `lines 112, 119` compute `t_old = x + net(x, t)` without multiplying by `gamma`. Thus `mean_match=False` (used in 2D) actually predicts the **step increment $\gamma_{k+1} f_k(x) = F_k(x) - x$** (residual mean-matching), NOT the raw drift $f_k(x)$ divided by $\gamma_{k+1}$ as Paper Appendix E.2.2 Eqs. (71)–(72) state!
* **CRITICAL CACHE SHUFFLE BUG (`bridge/data/cacheloader.py:23–60`, `bridge/runners/ipf.py:258`):**
  * `CacheLoader` flattens trajectories sequentially as `[traj_0_k0, traj_0_k1, ..., traj_0_k{N-1}, traj_1_k0, ...]`, storing **all `N` time points** (never subsampling 1 or 10 time-points per trajectory as Paper App. J.2 claims).
  * Worse, `ipf.py:258` wraps the cache in **`new_dl = DataLoader(new_dl, batch_size=self.batch_size)` WITHOUT `shuffle=True`**! Every gradient mini-batch therefore consists of **highly correlated consecutive timesteps along only `batch_size / N` trajectories** (e.g., ~2.5 trajectories per batch on CelebA!), directly contradicting Technique 1 & Algorithm 3 Line 5!
* **Off-by-One Time-Embedding Support Shift (`bridge/langevin.py:44, 54, 98, 106`, `bridge/runners/ipf.py:365`):**
  * `self.time = torch.cumsum(self.gammas, 0)` spans `[γ_1, ..., T]`. During rollout (`langevin.py:98`), the sampling network is queried at `t ∈ {γ_1, ..., T}`. During training (`ipf.py:365`), `eval_steps = self.T - steps_expanded` spans **`{0, ..., T - γ_1}`** — shifted by one step so `t = 0` is trained on but never queried at inference, while `t = T` is queried at the final sampling step despite never being seen during training! (Note git commit `30ea2e7b` & `ec65fdd6` also reveal an earlier `1 / eval_steps` bug was later removed.)
* **Four Additional Implementation Discrepancies & Dead Flags:**
  1. **Closed-form $n=0$ sampling (Technique 2) is dead/unimplemented:** `fast_sampling: True` (`ipf.py:38`) is never read; `record_init_langevin` (`langevin.py:47–76`) always loops over all $N$ Euler–Maruyama steps.
  2. **`weight_distrib` / `time_sampler` & `cache_gpu` are dead flags:** `ipf.py:66–72` builds a weighted `Categorical` `time_sampler` and passes it to `Langevin.__init__` (`langevin.py:45`), where it is **never sampled**; `cache_gpu: False` (`config.yaml:17`, `mnist.yaml:17`) is never read (`CacheLoader` always allocates on `self.device`).
  3. **Deterministic final sampling step (`langevin.py:100–101, 114–115`):** Drops Gaussian noise $\sqrt{2\gamma_N} Z_N$ when `sample=True` and `k == num_iter - 1` (undisclosed in paper).
  4. **Training loop quirks (`ipf.py:269, 296, 355–358`):** Loops `range(self.num_iter + 1)` (`num_iter + 1` steps), resets RNG on every step via `self.set_seed(n*self.num_iter + i)` (overlapping seeds between `'b'` and `'f'` passes at same `n`), double-saves checkpoints/plots at both `i % stride == 0` and `i % stride == 1` (`line 269`), resets `set_seed(0)` inside `save_step` (`line 296`), and calls `self.accelerator.prepare(...)` repeatedly inside `ipf_step` (`line 355`) across all 40 IPF half-rounds without clearing `accelerator` registries. Also `grad_clipping: True` (`clip=1.0`) is enabled on MNIST/CelebA (`stackedmnist.yaml:39`, `celeba.yaml:39`) — undisclosed in paper — and `ema: False` on 2D (`2d.yaml:27`), whereas `ipf.py:224–228` safely skips EMA when `use_ema=False`.

---

### 2.4 Evaluation Code Forensic Audit

* **ZERO Evaluation Scripts Exist in `JTT94/diffusion_schrodinger_bridge`:**
  * Exhaustive grep across all 27 Python files confirms **zero** FID / Inception-v3 evaluation scripts (Figure 6 cannot be reproduced from the repo), **zero** Gaussian analytic mean/variance/covariance evaluation scripts (Figure 2), **zero** probability-flow ODE exact log-likelihood / Skilling–Hutchinson scripts (Appendix H.3), and **zero** MNIST latent interpolation / CelebA temperature-scaling / OU latent-walk scripts (Figures 13, 15, 16).
  * The **only** metrics logged anywhere in the repository are training MSE `loss`, `grad_norm` (`ipf.py:386–388`), and basic `init_var`, `final_var`, `mean_init`, `mean_final` scalar printouts during visual checkpoint plotting (`ipf.py:314–327`), plus PNG/GIF dumps via `TwoDPlotter` / `ImPlotter` (`bridge/runners/plotters.py`).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim, `arXiv:2106.01357v5`) | Stage 2 (Verified Repo Reality, `1c82eba0`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **Missing Experiments & Evaluation Code** | Reports quantitative Gaussian SB ($d=5, 50$, Fig. 2), quantitative MNIST FID ($N=10,20,40$, Fig. 6), EMNIST$\leftrightarrow$MNIST (Figs. 7, 17), latent interp / temp / OU (Figs. 13, 15, 16), and exact ODE likelihood (App. H.3). | **0** FID/Inception scripts, **0** Gaussian $d \in \{5, 50\}$ code (`ScoreNetwork()` hardcodes `x_dim=2` at `config_getters.py:34`), **0** ODE likelihood scripts, **0** latent interp/temp/OU scripts; `bridge/data/emnist.py:17–18` is an unrunnable stub calling `torch.load("data.pt")` with zero download/5-letter filtering; `Dataset_transfer: mnist` crashes with `UnboundLocalError` (`config_getters.py:85`). | **CRITICAL** — All quantitative benchmarks in the paper (Figs. 2 & 6) and EMNIST transfer lack runnable code in the official repo. |
| **U-Net Spatial Attention Disabled by Comma Typo** | Sec. 4 & App. J.2: Nichol & Dhariwal (2021) U-Net (`64` base channels) with multi-resolution spatial self-attention. | `conf/model/UNET.yaml:9` sets **`attention_resolutions: "168"`** (missing comma for `"16,8"`). `config_getters.py:50–52` computes `image_size // 168 == 0`, silently disabling **all 5 (MNIST) or 10 (CelebA)** encoder/decoder `AttentionBlock`s! | **CRITICAL (Bug)** — Fundamentally alters the released U-Net architecture relative to Nichol & Dhariwal (2021). |
| **Cache Sampling, Correlation & Dead `fast_sampling` / `weight_distrib`** | App. I Alg. 3 & Tech. 1–3: Closed-form $n=0$ sampling; uniform random mini-batch $I$; App. J.2: MNIST caches `5e4 × 10 = 5e5` pairs, CelebA caches `250 × 1` pairs. | `CacheLoader` (`cacheloader.py:23–60`) stores **all `N` contiguous timesteps** per trajectory (`300k` MNIST, `15k` CelebA) AND `ipf.py:258` wraps it in **`DataLoader(new_dl, batch_size=...)` WITHOUT `shuffle=True`**, feeding correlated single-trajectory batches! `fast_sampling` (`ipf.py:38`), `weight_distrib`/`time_sampler` (`ipf.py:66–72`, `langevin.py:45`), and `cache_gpu` (`config.yaml:17`) are completely dead/unused. | **CRITICAL (Bug)** — Directly violates the paper's own i.i.d. cache-resampling justification and contradicts published cache specs. |
| **CelebA & MNIST Preprocessing, Resolution, Prior & Schedule** | App. J.2: CelebA **`32×32`**, BS `256`, `5k` iters, $p_{\mathrm{prior}} = \mathcal{N}(0, \mathbf{I})$, Fig. 4 $T=0.63$; MNIST BS `128`, `5k` iters, $p_{\mathrm{prior}} = \mathcal{N}(0, \mathbf{I})$, Technique 5 warm-start (`use_prev_net`), no grad clipping stated. | `celeba.yaml:8,18–20,42–43,49`: **`64×64`**, pixels in **`[0, 1]`** (`config_getters.py:116`), `adaptive_mean: True` (100-sample scalar mean), **`var_final = 0.5`**, BS `128`, `num_iter: 50000`, `T = 2.50` (`gamma_max=0.1`), fragile Google Drive downloader (`celeba.py:37–43`). `stackedmnist.yaml:17,36,43`: pixels in **`[-1, 1]`** (`stackedmnist.py:28`), `adaptive_mean: True`, **`use_prev_net: False`**, **`num_iter: 500000`** (100× paper), `load = args.load` bug overwrites `os.path.exists` (`config_getters.py:131`). Both enable undisclosed `grad_clip: 1.0`. | **HIGH** — Shipped YAMLs do not match paper hyperparameters, image resolutions, scaling ranges, or Gaussian priors. |
| **Objective Parameterization, Loss Sign & Time-Index Shift** | Prop. 3 Eq. (12) `t_old - t_new` vs App. I Eq. (97) flipped `t_new - t_old`; App. E.2.2 Drift-matching divides by $\gamma_{k+1}$ for 2D; Fig. 9 `MLPBlock(1b)` shape `(1, 16, 32)` = `26,498` params; Alg. 1 adds noise at all $N$ steps. | `langevin.py:74,108,122` uses **`t_old - t_new`** (confirming App. I Eq. 97 sign typo); `mean_match=False` (`langevin.py:74,112`) omits `/ gamma` (predicts step increment $\gamma f$, not drift $f$); `basic.py:7,18` uses `pos_dim=16` (`(16,16,32)` → exact `26,498` params, confirming Fig. 9 typo); `ipf.py:365` `eval_steps = T - cumsum(gammas)` shifts training time support `{0..T-γ_1}` by 1 step relative to rollout `{γ_1..T}`; `langevin.py:100,114` drops noise on the final sampling step. | **HIGH** — Confirms 2 Stage 1 equation typos while exposing a real 1-step time-conditioning shift and increment-vs-drift mismatch. |
| **Modern Runtime / Build Portability & RNG** | Zero seeds reported; claims up to 4× V100 GPUs (App. J.2). | `conda.yaml` locks Linux-64 Python 3.8.5 / PyTorch 1.8.1 / `accelerate==0.2.1` (env name `bridge_test` vs README `bridge`); `ipf.py:29` `Accelerator(fp16=False)` and `logger.py:2` `NeptuneLogger` break on modern packages; `two_dim.py` is unseeded; `ipf.py:358` resets seed every step (overlapping `'b'`/`'f'` passes); `ipf.py:269` double-saves at `i % stride in {0, 1}`; `README.md:74` says 2× V100 GPUs. | **MEDIUM–HIGH** — Cannot install `conda.yaml` natively on modern PyTorch/macOS without small API patches. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Q1: Does DISB Need DSB's Exact Splits for Head-to-Head Comparison?

* **NO — Zero Shared Pipeline Overlap (`P01`–`P07`: NONE).**
  * DSB (`De Bortoli et al., NeurIPS 2021`) evaluates exclusively on **static, continuous, non-temporal** tasks: 2D synthetic point clouds, 5D/50D synthetic Gaussians, and static $28\times 28$ / $32\times 32$ image grids (`MNIST`, `CelebA`, `EMNIST`) under `NO_HOLDOUT_POPULATION` with zero quantitative evaluation code in the repo.
  * It has **zero overlap** with Paper 4's shared time-series and mixed-type sequential tabular benchmarks (`P01_uncond_ts_w24`, `P02_entity_mixed_holdout`, `P03_reference_cohorts`, `P04_electricity_forecast`, `P05_airquality_cond_w96`, `P06_contsg_synth`, `P07_marathonts_open12`).
  * **Exact Role in Paper 4:** DSB is audited strictly as the **foundational dynamic Schrödinger Bridge / neural IPF ancestor** of **DISB (Direct–Inverse Schrödinger Bridge)** — establishing why finite-horizon dynamic SB overcomes infinite-time SGM mixing limits (Theorem 1 & Prop. 2–6), while directly motivating DISB's architectural and algorithmic departures (eliminating iterative trajectory-cache drift/accumulation and extending dynamic bridges to mixed-type, masked, variable-length sequential tabular/time-series data via `WindowAxial`).

### 4.2 Q2: Upstream Methodological & Implementation Flaws Requiring Remediation

If any researcher or Paper 4 ablation re-implements DSB's IPF objective (e.g., as an analytic Gaussian SB unit test for DISB, or as a naive IPF ablation on continuous `P01` time series), **six verified upstream flaws must be fixed** rather than inherited:
1. **Unshuffled Contiguous Trajectory Cache (`ipf.py:258`):** Always set `shuffle=True` (or uniformly subsample `(traj_j, step_k)` pairs) so gradient batches are not dominated by 2–3 correlated trajectories.
2. **Off-by-One Time-Conditioning Shift (`langevin.py:44`, `ipf.py:365`):** Align forward/backward time-conditioning indices (`[0, T - γ]` vs `[γ, T]`) symmetrically so training and rollout query the identical time grid.
3. **Silent `attention_resolutions: "168"` Typo (`conf/model/UNET.yaml:9`):** Fix to `"16,8"` if using the U-Net backbone, and replace legacy `Accelerator(fp16=False)` (`ipf.py:29`) and `NeptuneLogger` (`logger.py:2`).
4. **No Holdout Split & 100-Sample Prior Estimation (`config_getters.py:177–189`):** Compute prior mean/covariance over the full training split (never an unshuffled 100-sample batch with pooled scalar variance) and enforce strict train/test holdouts on any quantitative benchmark.
5. **IPF Error Accumulation & High Cache Cost:** Multi-round IPF ($L=10$–$20$) requires storing full $N$-step trajectories and accumulates approximation bias across rounds (evidenced by Figure 2 blue curve divergence and Figure 12 $N=2$ failure); DISB and modern bridge-matching formulations address this structurally.
6. **Missing Quantitative Evaluators:** Never rely on visual scatter/image grids alone; pair any analytic Gaussian SB check with exact closed-form Wasserstein-2 / covariance Frobenius error across $\ge 3$ explicit seeds.

### 4.3 Q3: Exact DISB `WindowAxial` Packing Contract & Foundational SB Positioning

Because DSB has **no** native time-series or sequential tabular experiments (`P01`–`P07`: none), **DISB does NOT require a dedicated DSB benchmark pipeline**. For Paper 4's theoretical positioning and optional analytic SB verification, the contract is:

| Context | Split Topology | Window `W` & Active Mask `m` | Static `p` / Dynamic `q` & Design `D` | DISB Codec & Blockwise Recoupling | Relation to DSB (`36_dsb`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Foundational Positioning (`P01`–`P07`)** | *Not a `P01`–`P07` baseline* (cite DSB as foundational dynamic-SB/IPF ancestor alongside `IDBM`/`DSBM`/`CSBM`/`IPMF`) | DISB operates on `W ≥ 24..5040` panels with variable-length active mask $m \in \{0,1\}^W$ | Mixed-type static $p \ge 0$, dynamic $q \ge 1$ (continuous + categorical + binary + missingness), supplied design $D$ | Quantile/MinMax continuous + simplex/discrete codecs; `WindowAxial` temporal+feature attention + blockwise recoupling | DSB is restricted to static continuous $\mathbb{R}^d$ ($W=1, p=0, q=d$, no discrete types, no masking, no conditioning); DISB generalizes finite-horizon SB transport to sequential mixed-type panels with conditional direct pairing and Algorithm 11 SMC. |
| **Optional Analytic SB Sanity Test (Gaussian $d \in \{5, 50\}$, Sec. 4 & Fig. 2)** | Exact analytic online sampling ($\nu_0 = \mathcal{N}(-a, \mathbf{I})$, $\nu_1 = \mathcal{N}(+a, \mathbf{I})$, $a = 0.1\cdot\mathbf{1}_d$, $N=20, T=0.5$); seeded multi-run (`≥3` seeds, $10^4$ eval pairs) | Degenerate static `W = 1`; $m \equiv [1]$ | `p = 0`; `q = d ∈ {5, 50}` continuous; `D = ∅` | Identity continuous codec (no rescaling, exact physical Gaussian coordinates); single joint group `{0..d-1}` | Verifies exact closed-form SB coupling recovery (`Mean = -0.1`, `Var = 1.0`, `Cov = (\sqrt{5}-1)/2 = 0.618034`) directly against DSB Figure 2's analytic benchmark without IPF cache drift. |

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`DSB, Dataset, Task`) | Verdict | Strict Evidence (`file:line`) & Exact Blocker / Fix Summary |
| :--- | :--- | :--- |
| **`(DSB, Analytic Gaussian SB d ∈ {5, 50} — Sec. 4, App. G.2 & Fig. 2)`** | **`BLACK_BOX_AVOID`** | **Zero implementation in repository:** No Gaussian $d=5/50$ dataset loader, no `large` MLP config (`ScoreNetwork()` hardcodes `x_dim=2` at `bridge/runners/config_getters.py:34`), and zero empirical mean/variance/covariance evaluation script. Paper also confounds network size with 5× training budget (`50k` vs `10k`, visible only in `fig/mean.png` legend) and swaps $\pm a$ signs between Sec. 4 and App. G.2. |
| **`(DSB, 2D Toy Density Generation [8 datasets, N=20 & N=2] — Sec. 4, App. J.1 & Figs. 1, 3, 10–12)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | All 8 toy generators (`bridge/data/two_dim.py:9–91`), exact `26,498`-param `ScoreNetwork` (`bridge/models/basic/basic.py:7–37`), `conf/dataset/2d.yaml`, CPU runner (`main.py`, `ipf.py`), and `TwoDPlotter` exist (`27/27` AST pass, `0` custom C++/CUDA ops). Requires small documented fixes: (1) replace legacy `Accelerator(fp16=False)` (`ipf.py:29`) and `NeptuneLogger` import (`logger.py:2`) for modern Python/PyTorch; (2) add `shuffle=True` to `CacheLoader` `DataLoader` (`ipf.py:258`); (3) fix 1-step `eval_steps` shift (`ipf.py:365`); (4) seed `two_dim.py` generators; note evaluation is strictly qualitative (0 quantitative metrics). |
| **`(DSB, 2D Dataset Interpolation [Swiss-roll/Circles/Moons ↔ S-curve] — Sec. 4, App. J.3 & Figs. 7, 18)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Transfer path (`transfer=True`, `Dataset_transfer=2d`, `data_transfer=...`) exists in `config_getters.py:105–110` and `cacheloader.py:34–36`. Requires the same API/shuffle/seed fixes as 2D generation, overriding `num_steps=50` and `num_iter=30000` (matching Fig. 18 filenames), and noting code initializes from a near-Brownian `var_final=1000` reference rather than Paper App. J.3's Gaussian-prior DSB warm-start. Qualitative only. |
| **`(DSB, MNIST Quantitative FID Benchmark [N=10, 20, 40] — Sec. 4 & Fig. 6)`** | **`BLACK_BOX_AVOID`** | **Zero FID or Inception-v3 evaluation script anywhere in repository** (verified across all 27 `.py` files); paper never documents FID split (train vs test), sample count, or Inception implementation, nor defines the flat `N=40` dashed reference (`~9.4`). Compounded by `conf/model/UNET.yaml:9` `"168"` bug disabling 5/6 attention blocks, unshuffled trajectory cache (`ipf.py:258`), and `stackedmnist.yaml:36,43` shipping `use_prev_net: False` + `num_iter: 500000` (100× paper). |
| **`(DSB, MNIST Qualitative Generation [N=12, N=30] — Sec. 4, App. J.2 & Figs. 5, 14)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Public `torchvision.datasets.MNIST` loader (`bridge/data/stackedmnist.py:25–29`), `UNetModel`, `conf/mnist.yaml`, and `ImPlotter` exist. Requires documented fixes: (1) fix `"168" → "16,8"` at `conf/model/UNET.yaml:9`; (2) fix `load = args.load` overwrite bug (`config_getters.py:131`); (3) add `shuffle=True` (`ipf.py:258`) and patch `accelerate`/`lightning`/`model_zoo` APIs; (4) align `num_iter=5000`/`15000`, `use_prev_net=True`, `adaptive_mean=False` to paper App. J.2; requires Linux CUDA GPU; qualitative visual grids only. |
| **`(DSB, CelebA 32×32 Qualitative Generation — Sec. 4, App. J.2 & Figs. 4, 15, 16)`** | **`BLACK_BOX_AVOID`** | Multiple compounding blockers: (1) deprecated 2019 Google Drive downloader (`celeba.py:37–43, 102–111`, `utils.py:132–172`); (2) shipped `celeba.yaml` contradicts paper on resolution (`64×64` vs `32×32`), pixel range (`[0, 1]` vs `[-1, 1]`), prior (`var_final=0.5` + `adaptive_mean=True` vs $\mathcal{N}(0,\mathbf{I})$), batch size (`128` vs `256`), steps (`50000` vs `5000`), and horizon (`T=2.50` vs Fig. 4 `T=0.63`); (3) `"168"` bug disables 10/11 U-Net attention blocks; (4) zero quantitative metrics and zero temperature-scaling / OU latent-walk scripts (Figs. 15–16). |
| **`(DSB, EMNIST ↔ MNIST Dataset Interpolation — Sec. 4, App. J.3 & Figs. 7, 17)`** | **`BLACK_BOX_AVOID`** | **Unrunnable data stub & config crash:** `bridge/data/emnist.py:17–18` blindly calls `torch.load("data.pt")` with zero EMNIST download or 5-letter (upper+lower) filtering code; `data.py:14` imports `EMNIST` but never runs it; `stackedmnist.yaml:13` sets `Dataset_transfer: mnist` which crashes with `UnboundLocalError` against `DATASET_STACKEDMNIST = 'stackedmnist'` (`config_getters.py:85`); Gaussian-prior DSB reference initialization (App. J.3) is absent. |
| **`(DSB, MNIST Latent Interpolation & Exact Likelihood Probability Flow ODE — App. H.3 & Fig. 13)`** | **`BLACK_BOX_AVOID`** | **Zero implementation in repository:** No probability-flow ODE solver, no Skilling–Hutchinson divergence estimator, no NLL/BPD evaluation, and no fixed-noise latent interpolation script exist anywhere in `JTT94/diffusion_schrodinger_bridge`. |
