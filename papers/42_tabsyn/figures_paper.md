# Figures Inventory: TabSyn (`42_tabsyn`)

* **Source Paper:** *Mixed-Type Tabular Data Synthesis with Score-based Diffusion in Latent Space* (`arXiv:2310.09656v3`, ICLR 2024 Oral Presentation, 29 compiled pages).
* **Compiled Figures:** **10 numbered figures** (6 main body: Figures 1–6; 4 appendix: Figures 7–10) referencing 10 PDF assets under `Fig/`.
* **Unused LaTeX Asset:** **1 unreferenced PDF** (`Fig/framework.pdf`) bundled in the arXiv source (`latex_src/Fig/`), an earlier visual layout of Figure 2 (`Fig/tabsyn_model.pdf`) with identical content (including the `"Docroate"` typo).
* **Audit Method:** Every figure PDF in `Fig/` was rendered to 180 DPI PNG via `pdftoppm` and visually inspected via `read_file`, explicitly separating paper caption/text claims from direct visual observations.

---

## Main-Body Figures (Figures 1–6)

### Figure 1 (Sec. 1, p. 1, `Fig/radar.pdf`, label `fig:radar`)
* **Type / Layout:** 5-axis radar (spider) chart (`wrapfigure`).
* **Axes & Tick Scales (read from plot):**
  1. `Single Density ↓`: center `20`, rings `15, 10, 5`, rim `0` (error %, lower = further outward).
  2. `Pair Correlation ↓`: center `40`, rings `30, 20, 10`, rim `0` (error %, lower = further outward).
  3. `MLE ↑`: center `40`, rings `30, 20, 10`, rim `0` (**misleading axis label/arrow:** actually plots **Average MLE Gap (%) ↓**, with `0%` at the outer rim and `40%` inward!).
  4. `β-Recall ↑`: inner `18`, rings `26, 34, 42`, rim `50` (higher = further outward).
  5. `α-Precision ↑`: inner `80`, rings `85, 90, 95`, rim `100` (higher = further outward).
* **Plotted Models (6 of 9):** `TabSyn` (purple), `TabDDPM` (teal), `CoDi` (blue), `STaSy` (yellow), `GReaT` (pink), `GOGGLE` (light green). Omits `CTGAN`, `TVAE`, and `SMOTE`.
* **Key Plotted Values & Visual Anomalies:**
  * `TabSyn` forms the outermost envelope across all 5 axes (`Single Density ≈ 1`, `Pair Correlation ≈ 1.7`, `MLE Gap ≈ 7`, `β-Recall ≈ 49`, `α-Precision ≈ 99`).
  * **Visual/Table Mismatch:** Several baseline vertices do not match the 6-dataset averages in Tables 1, 2, 9 (e.g., `STaSy` appears near `Single Density ≈ 5.5` and `α-Precision ≈ 93.5` vs. Table 1 `7.72` and Table 9 `88.91`; `GReaT` near `Single Density ≈ 10` vs. Table 1 `14.20`; `CoDi` near `α-Precision ≈ 91` vs. Table 9 `87.03`), suggesting the radar chart was generated from an earlier/subsetted draft rather than the final v3 table means.
* **Paper Claim:** TabSyn consistently dominates SOTA tabular generators across five data-quality metrics simultaneously.

### Figure 2 (Sec. 3, p. 3, `Fig/tabsyn_model.pdf`, label `fig:framework`)
* **Type / Layout:** Two-stage system architecture schematic (`Data Space (VAE)` on left; `Latent Space (Diffusion)` on right, split into `Forward Process` top and `Reverse Process` bottom).
* **Visual Components Read from Diagram:**
  * Input table `x` (example columns `Age`, `Education`, `Income`; rows `18, 11th, <= 50K` and `39, Docroate [sic], > 50K`) $\to$ column-wise `Tokenizer` ($M \times d$ token grid) $\to$ `Encoder` (`Transformers`) $\to$ `Flatten` $\to$ latent vector `z` with continuous marginal `p(z_0) = p(z)`.
  * Forward diffusion: `z_t = z_0 + n_t`, `n_t ~ N(0, σ²(t) I)`, yielding `p(z_T) ≈ p(n_T)`.
  * Reverse diffusion: `z_T → ... → z_t → Denoising MLP → z_{t-Δt} → ... → z_0` $\to$ unflatten $\to$ `Decoder` (`Transformers`) $\to$ `Detokenizer` $\to$ reconstructed/synthetic table $\tilde{x}$.
* **Minor Visual Defect:** Typo `"Docroate"` for `"Doctorate"` in both input `x` and output $\tilde{x}$.
* **Paper Claim:** Overview of TabSyn's decoupled two-stage mixed-type latent diffusion pipeline.

### Figure 3 (Sec. 4.4, p. 8, `Fig/beta.pdf`, label `fig:beta`)
* **Type / Layout:** 2-panel training curve (`Reconstruction Loss` left, log y-axis `~5e-6` to `~20`; `KL Divergence Loss` right, linear y-axis `0` to `~18.5`; x-axis `Training Epochs` `0` to `4000`).
* **Dataset & Variants Plotted:** `Adult` validation losses across constant $\beta \in \{0.1, 0.01, 0.001, 0.0001, 10^{-5}\}$ and `Scheduled β` ($\beta_{\max}=0.01, \beta_{\min}=10^{-5}, \lambda=0.7$).
* **Key Values Read from Plot (at epoch 4000):**
  * `β = 0.1` (blue): Recon `~1.5e-2`, KL `~0.9`.
  * `β = 0.01` (orange): Recon `~2.0e-3`, KL `~1.5`.
  * `β = 0.001` (green): Recon `~3.8e-4`, KL `~2.7` (brief spike at epoch ~550).
  * `β = 0.0001` (red): Recon `~2.6e-4`, KL `~6.7` (sharp spike at epoch ~750).
  * `β = 1e-05` (purple): Recon `~2.0e-5`, KL peaks at `~18.3` around epoch 600 and settles near `~9.5`.
  * `Scheduled β` (brown): Recon drops below `1e-5` to `~5.5e-6` (lowest of all curves, with noisy transitions between epochs 1000–2500 as $\beta$ decays), while KL stays bounded at `~3.3` (minor step jump at epoch ~1600).
* **Paper Claim:** Adaptive $\beta$-annealing breaks the fixed-$\beta$ reconstruction–regularization trade-off, achieving the lowest reconstruction loss while keeping KL divergence moderate (paired with Table 4).

### Figure 4 (Sec. 4.4, p. 8, `Fig/nfe.pdf`, label `fig:nfe`)
* **Type / Layout:** 3-panel line plot (`Adult`, `Default`, `Shoppers`); x-axis `NFEs` on $\log_2$ scale (`4, 8, 16, 32, 64, 128, 256, 512, 1024`); y-axis `Average error` (decimal `0.0–0.8`, matching mean of fractional single-column + pair-wise error rates).
* **Models Plotted:** `STaSy` (green), `TabDDPM` (blue, using DDIM sampler), `TabSyn` (red).
* **Highlighted Convergence Markers Read from Plot:**
  * `Adult`: `TabSyn` converges at **20 NFEs** (`~0.011`), `STaSy` at **50 NFEs** (`~0.085`), `TabDDPM` at **1000 NFEs** (`~0.024`; error jumps to `~0.70` for NFE $\le 32$).
  * `Default`: `TabSyn` at **16 NFEs** (`~0.015`), `STaSy` at **256 NFEs** (`~0.055`), `TabDDPM` at **1000 NFEs** (`~0.033`; error `~0.60` for NFE $\le 32$).
  * `Shoppers`: `TabSyn` at **12 NFEs** (`~0.018`), `STaSy` at **128 NFEs** (`~0.085`), `TabDDPM` at **1000 NFEs** (`~0.047`; error `~0.70` for NFE $\le 32$).
* **Paper-Text Inconsistency:** Sec. 4.4 text states `"STaSy requires 50-200 NFEs"`, whereas the Default panel explicitly annotates `STaSy` at **`256`** NFEs.
* **Paper Claim:** Linear noise schedule $\sigma(t)=t$ in latent space lets TabSyn reach optimal synthesis quality in $\le 20$ NFEs (`12–20`), vastly fewer than STaSy (`50–256`) and TabDDPM (`1000`).

### Figure 5 (Sec. 4.5, p. 9, `Fig/density.pdf`, label `fig:case-single`)
* **Type / Layout:** 2×4 grid of single-column density plots across 4 datasets (`Adult`, `Default`, `Shoppers`, `Beijing`); top row = 1 numerical column (KDE `Density`), bottom row = 1 categorical column (count histograms).
* **Columns & Models Plotted (`Real`, `STaSy`, `TabDDPM`, `TabSyn`):**
  * `Adult`: `fnlwgt` (`0..6e5`, multi-modal KDE) & `Work Class` (`Priva, not-inc, Local, ?, State, inc`, counts up to `~23,000`).
  * `Default`: `BILL_AMT4` (`0..200000`, heavy right-skew) & `PAY_0` (`0, -1, 1, -2, 2`, counts up to `~13,500`).
  * `Shoppers`: `ExitRates` (`0.00..0.20`, multi-modal + boundary spike at `0.20`) & `Vistor Type` [sic: `"Vistor"` typo for `"Visitor"`] (`Return, New_Vi, Other`, counts up to `~9,800`).
  * `Beijing`: `TEMP` (`-20..60`, bimodal KDE) & `cbwd` (`SE, NW, cv, NE`, counts up to `~13,500`).
* **Diagnostic Count Observation:** Total categorical bar counts for `Real` sum to roughly `~32k` (`Adult`), `~27k` (`Default`), `~11k` (`Shoppers`), `~39k` (`Beijing`) — matching **train+val (~90%)** rather than train-only (80%) or full dataset (100%), flagging a critical split-size check for Stage 2!
* **Paper Claim:** TabDDPM matches TabSyn closely on continuous marginals, whereas STaSy visibly shifts modes (`fnlwgt`, `ExitRates`, `TEMP`) and misses categorical counts (`cbwd`, `PAY_0`), while TabSyn tracks both numerical and categorical real marginals accurately.

### Figure 6 (Sec. 4.5, p. 9, `Fig/heat_map.pdf`, label `fig:case-pair`)
* **Type / Layout:** 4×8 grid of symmetric correlation-divergence heatmaps (`|corr_real - corr_syn|`, colorbar `0.0` white to `0.8` dark green; lighter = better).
* **Datasets (rows):** `Adult`, `Default`, `Shoppers`, `News`.
* **Models (columns):** `CTGAN`, `TVAE`, `GReaT` (red `×` on `News` for OOM/max-length), `GOGGLE`, `CoDi`, `STaSy`, `TabDDPM`, `TabSyn`.
* **Visual Observations:** Strong block structure separates the upper-left numerical–numerical block from the categorical–categorical and mixed numerical–categorical blocks. `GReaT` and `CoDi` exhibit near-maximal divergence (`0.7–0.8`, solid dark green) across categorical/mixed blocks on `Default` (and `GReaT` on `Shoppers`). `TabDDPM` shows visible residual error speckles on `Default`/`Shoppers` numerical blocks and heavy error across `News` (`48×48`). `TabSyn` is nearly uniform white (`< 0.05`) across all four datasets.
* **Paper Claim:** Latent-space diffusion captures mixed-type inter-column correlations far better than data-space diffusion, GAN, VAE, and LLM baselines.

---

## Appendix Figures (Figures 7–10)

### Figure 7 (App. D.1, p. 16, `Fig/VAE.pdf`, label `fig:architecture-vae`)
* **Type / Layout:** Block architecture schematic of TabSyn's VAE Transformer Encoder and Decoder.
* **Details Read from Diagram:** Input token matrix $E \in \mathbb{R}^{M \times d}$ feeds **two parallel 2-layer Transformer stacks**: a `μ Encoder` and a `log σ Encoder` (each block: `Self-Attention` + `Add & Norm` $\to$ `Feed Forward` + `Add & Norm`, repeated `2×`), followed by `Reparameterization`: `Z = μ + σ · ε, ε ∈ N(0, I)` [sic: `∈` instead of `~`], producing $Z \in \mathbb{R}^{M \times d}$, which feeds a single `2×` Transformer `Decoder` outputting $\hat{E} \in \mathbb{R}^{M \times d}$.
* **Minor Visual/Text Defects:** Stray horizontal line segment between the `μ` and `log σ` boxes; stray `×` mark on the decoder output arrow; App. D.2 text erroneously cites `Figure 7` (`\ref{fig:architecture-vae}`) when introducing the denoising MLP (which is Figure 8).
* **Paper Claim:** Specifies exact symmetric 2-layer Transformer encoder/decoder topology ($d=4, D=128$, single-head self-attention per App. D.1).

### Figure 8 (App. D.2, p. 17, `Fig/mlp.pdf`, label `fig:architecture-mlp`)
* **Type / Layout:** Block schematic of the 5-layer denoising MLP $\varepsilon_\theta(z_t, t)$.
* **Details Read from Diagram:** Input flattened latent $z_t \to$ `input layer` ($d_{\text{in}} \to d_{\text{hidden}}$) $\to$ additive fusion $\oplus$ with sinusoidal timestep embedding $t_{\text{emb}} \to$ `hidden layer 1` ($d_{\text{hidden}} \to 2 d_{\text{hidden}}$) $\to$ `hidden layer 2` ($2 d_{\text{hidden}} \to 2 d_{\text{hidden}}$) $\to$ `hidden layer 3` ($2 d_{\text{hidden}} \to d_{\text{hidden}}$) $\to$ `output layer` ($d_{\text{hidden}} \to d_{\text{in}}$) $\to \varepsilon_\theta(z_t, t)$.
* **Minor Visual Defect:** Top-right header typo `"Ouput"` instead of `"Output"`.
* **Paper Claim:** Specifies the TabDDPM-style 5-layer SiLU MLP denoising backbone ($d_{\text{hidden}}=1024$).

### Figure 9 (App. F.5, p. 26, `Fig/vae_epoch.pdf`, label `fig:vae_epoch`)
* **Type / Layout:** 2-panel line chart (`Adult` left, `Default` right); x-axis `Training epochs` (`400` to `4000`, markers every `400` epochs); y-axis `Error rate (%)`.
* **Curves Plotted:** `Error rate (column)` (red squares) and `Error rate (pair)` (orange squares).
* **Key Values Read from Plot:**
  * `Adult`: Column error drops `~2.65%` (ep 400) $\to$ `~1.77%` (ep 800) $\to$ `~1.16%` (ep 1200) $\to$ `~0.90%` (ep 2000) $\to$ `~0.58%` (ep 4000); Pair error drops `~4.95%` (ep 400) $\to$ `~3.52%` (ep 800) $\to$ `~2.02%` (ep 2000) $\to$ `~1.58%` (ep 4000).
  * `Default`: Column error drops `~3.45%` (ep 400) $\to$ `~2.58%` (ep 800) $\to$ `~1.30%` (ep 2000) $\to$ `~0.85%` (ep 4000); Pair error drops `~6.55%` (ep 400) $\to$ `~4.85%` (ep 800) $\to$ `~2.70%` (ep 2000) $\to$ `~2.05%` (ep 4000).
* **Paper Claim:** Even partially trained VAEs (800–2000 epochs) yield competitive TabSyn performance, while training to the default 4,000 epochs yields monotonic gains that plateau around 2,800–3,200 epochs.

### Figure 10 (App. F.6, p. 27, `Fig/dcr.pdf`, label `fig:dcr`)
* **Type / Layout:** 2×5 grid of overlaid histograms (`Train` orange vs. `Hold out` blue); x-axis `DCR` (`0` to `6`), y-axis labeled `Density` (actually **raw sample counts** up to `12,000` on Default and `5,000` on Shoppers).
* **Datasets × Models:** `default` (top) and `shoppers` (bottom) × `smote`, `codi`, `stasy`, `tabddpm`, `tabsyn`.
* **Key Visual Forensic Observations:**
  * `smote` concentrates massive orange (`Train`) mass near `DCR ≈ 0` while blue (`Hold out`) spreads to `0–1` and `2–2.5` (severe memorization/copying, matching Table 13's `91.41%` / `96.40%`).
  * `codi`, `stasy`, `tabsyn` show closely overlapping orange/blue histograms on both datasets.
  * `tabddpm` on `shoppers` displays an anomalous separated spike pair (`Train` spike at `~4.1` vs. `Hold out` spike at `~4.35`, ~850 samples each) and heavier orange mass near `0–0.3`, explaining its elevated `63.23%` DCR score in Table 13.
  * **Sharp Periodic Modes at `DCR = 0, 2, 4`:** Every single panel exhibits discrete peaks at multiples of **`2.0`** (`0`, `2`, `4`) — a clear signature of **L1 (Manhattan) distance over `[0,1]`-scaled numerical + one-hot categorical features**, where each mismatching categorical column adds exactly `|1-0| + |0-1| = 2.0` to the distance (verified in Stage 2).
* **Paper Claim:** Deep generative models (including TabSyn) do not memorize training records, unlike interpolation-based SMOTE.

---

## Unused Source Asset (Not Compiled into PDF)

* **`Fig/framework.pdf`** (present in arXiv source tarball `latex_src/Fig/framework.pdf`, 0 `\includegraphics` references): Earlier horizontal banner version of Figure 2 (`Fig/tabsyn_model.pdf`) with pastel green/orange/purple token colors, dashed horizontal separator between Forward and Reverse Processes, and the same `"Docroate"` typo.
