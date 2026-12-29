# TimeAutoDiff (`arXiv:2406.16028v3`) — Complete Figure Extraction (Stage 1: Paper-Only)

This document inventories **all 16 compiled figures** (spanning all 29 image/PDF source files in `tex_src/Figures/`) from the TMLR camera-ready arXiv v3 source bundle (`main.tex` / `2406.16028v3.pdf`, 45 pages). Every figure was inspected directly via both its LaTeX caption/body prose and its rendered PDF/PNG file via `read_file`. Throughout this document, **values stated in captions/prose** are explicitly separated from **values read directly from rendered plots**.

---

## Figure 1 — Model Overview of TimeAutoDiff (Unconditional Generation)
- **Compiled Number / PDF Page:** Figure 1 (p. 2)
- **LaTeX Label / Source File / Section:** `Fig1` | `Figures/model-overview.pdf` (Section 1, Introduction)
- **Type:** High-level system architecture schematic.
- **Caption (verbatim):** *"The overview of TimeAutoDiff (Unconditional Generation): the model has three components: (1) pre- and post-processing steps for the original (i.e., $\mathbf{X}^{\text{Orig}}$) and synthesized data (i.e., $\tilde{\mathbf{X}}^{\text{Post}}$); (2) VAE for training encoder and decoder, and for projecting the pre-processed data to the latent space; (3) Diffusion model for learning the distribution of projected data in latent space and generating new latent data. Notably, the feature dimension can be compressed in the latent space such that $L \leq F$."*
- **Visual Elements (read from PDF):**
  - Left side (`Data Space (VAE)`): $\mathbf{X}^{\text{Orig}}$ ($T \times F$, grouped into $X_{\text{num}}, X_{\text{disc}}$) $\to$ $\mathbf{X}^{\text{Pre}}$ ($T \times F$) $\to$ `Encoder` $\to$ latent matrix $\mathbf{Z}_0^{\text{Lat}}$ ($T \times L$) $\to$ `Decoder` $\to$ $\tilde{\mathbf{X}}^{\text{Post}}$ ($T \times F$) $\to$ $\tilde{\mathbf{X}}^{\text{Rec}}$ ($T \times F$, split into $\tilde{X}_{\text{num}}, \tilde{X}_{\text{disc}}$).
  - Right side (`Latent Space (DDPM)`): `Latent Distribution` (bimodal density curve) undergoes `Forward Process` ($\mathbf{Z}_1^{\text{Lat}} \to \dots \to \mathbf{Z}_N^{\text{Lat}}$) into isotropic Gaussian `Prior Distribution`; `Backward Process` maps $\tilde{\mathbf{Z}}_N^{\text{Lat}} \to$ `Denoising Architecture` (with `Time Stamps` arrow entering from below) $\to \tilde{\mathbf{Z}}_1^{\text{Lat}} \to$ `Decoder`.
- **Caption/Prose Numeric Values:** Only symbolic inequality $L \le F$.
- **Plot-Read Numeric Values:** None (schematic).
- **Scientific Claim:** TimeAutoDiff decouples heterogeneous data representation (VAE with optional feature compression $L \le F$) from temporal generative modeling (DDPM in continuous latent space with timestamp conditioning).

---

## Figure 2 — Unified Binary-Masking Scheme Across Four Tasks
- **Compiled Number / PDF Page:** Figure 2 (p. 5)
- **LaTeX Label / Source File / Section:** `Masking` | `Figures/MaskingScheme.pdf` (Section 3, Problem Setting)
- **Type:** Conceptual 4-panel $T \times F$ grid masking diagram.
- **Caption (verbatim):** *"Illustration of four binary-mask $\mathbf{M}$ (shaded cells $=1$) on a $T\times F$ timeseries grid: (A) Unconditional Generation ($\mathbf{M}^U$): all $T\times F$ entries shaded. (B) Missing-Data Imputation ($\mathbf{M}^I_{t,f}=\mathbbm{1}(X_{t,f}\text{ is missing})$): shaded cells mark missing entries, and unshaded cells indicate observed values. (C) Forecasting ($\mathbf{M}^F_{t,f}=\mathbbm{1}(t>w)$): only rows with $t>w$ shaded, the first $w$ rows serve as conditioning. (D) Metadata-Conditional ($\mathbf{M}^M_{t,f}=\mathbbm{1}(f\in\mathcal{F})$): only columns corresponding to features in $\mathcal{F}$ are shaded."*
- **Visual Elements (read from PDF):** Four $5 \times 10$ grids (`Temporal Axis` vertical, `Feature Axis` horizontal). Legend: light-blue = `Target mask`, white = `Conditioning mask`.
  - `(A)` $M^U = I$: all 50 cells shaded.
  - `(B)` $M^I_{t,f} = \mathbb{I}(X_{t,f}\text{ is missing.})$: mixed irregular/block/column-segment shaded cells.
  - `(C)` $M^F_{t,f} = \mathbb{I}(t > w)$: top $w = 3$ rows white, bottom 2 rows shaded.
  - `(D)` $M^M_{t,f} = \mathbb{I}(f \in \mathcal{F})$: columns 1, 3, 4, 8 shaded across all rows.
- **Caption/Prose Numeric Values:** Symbolic $T, F, w$.
- **Plot-Read Numeric Values:** Illustrative grid size $5 \times 10$, illustrative $w = 3$.
- **Scientific Claim:** All four time-series tasks reduce to conditional modeling $P_\theta(\mathbf{X}^{\text{tar}} \mid \mathbf{X}^{\text{con}}, \mathbf{M})$ via a single binary mask family $\mathbf{M} \in \{0,1\}^{T \times F}$.

---

## Figure 3 — VAE Encoder Architecture
- **Compiled Number / PDF Page:** Figure 3 (p. 7)
- **LaTeX Label / Source File / Section:** `Fig2` | `Figures/Encoder.pdf` (Section 4.3, VAE)
- **Type:** Architectural block diagram.
- **Caption (verbatim summary):** Schematic of the VAE encoder mapping $\mathbf{X} = [\mathbf{x}^{\text{Proc}}_{\text{Disc}}; \mathbf{x}^{\text{Proc}}_{\text{Cont}}] \in \mathbb{R}^{T \times F}$ ($F = m + c$) through lookup embeddings $\mathbf{e}_1,\dots,\mathbf{e}_m$ and continuous frequency representations $n_1,\dots,n_c$ (Eq. 1), concatenation $\to$ `MLP Block` $\to \{\mathbf{f}_t\}_{t=1}^T \in \mathbb{R}^{T \times F}$ (`Learn context of features`), fed into two independent unidirectional `RNN` + `FC` chains (`Learn temporal dependence`) producing $\boldsymbol{\mu} = [\mu_1,\dots,\mu_T]^\top \in \mathbb{R}^{T \times L}$ and $\log \boldsymbol{\sigma}^2 \in \mathbb{R}^{T \times L}$, then reparameterized into $\mathbf{Z}_0^{\text{Lat}} \in \mathbb{R}^{T \times L}$.
- **Visual Elements (read from PDF):** Left: `X_Disc` ($m$ inputs $\to e_1\dots e_m$) + `X_Cont` ($c$ inputs $\to n_1\dots n_c$) $\to$ `Concatenate` $\to$ `MLP Block`. Right: two parallel left-to-right unrolled `RNN` chains ($f_1 \dots f_T$) topped with per-step `FC` layers producing $\mu_1\dots\mu_T$ and $\log \sigma_1^2 \dots \log \sigma_T^2$.
- **Caption/Prose Numeric Values:** $d = 128$ in Sec. 4.3 text (note: Appendix F states $c \times 16$ for continuous embeddings).
- **Plot-Read Numeric Values:** None (schematic).
- **Scientific Claim:** Separates per-timestep cross-feature heterogeneous encoding (MLP) from temporal posterior estimation (dual RNNs) while supporting feature compression $F \to L$.

---

## Figure 4 — VAE Decoder Architecture with Conditioning and Modality-Specific Masking
- **Compiled Number / PDF Page:** Figure 4 (p. 8)
- **LaTeX Label / Source File / Section:** `Decoder` | `Figures/Decoder.pdf` (Section 4.3, VAE)
- **Type:** Architectural block diagram.
- **Caption (verbatim summary):** Maps $\mathbf{Z}_0^{\text{Lat}} \in \mathbb{R}^{T \times L}$ via `MLP` to $\mathbf{H}_{\text{dec}}$, adds `FC(Emb(X^con))` to form $\tilde{\mathbf{H}}_{\text{dec}}$, and feeds three modality-specific heads: Binary (`FC ⊕ M_bin -> X^tar_Bin`), Categorical (`FC_i ⊕ M^(i)_cat -> X^tar,i_Cat`), and Numerical (`FC -> Sigmoid ⊙ M_num -> X^tar_Num`).
- **Visual Elements (read from PDF):** Matches caption exactly; red vertical double arrows denote temporal axis ($h_1\dots h_T$ and $\tilde{h}_1\dots \tilde{h}_T$), green horizontal arrows denote feature axis.
- **Caption/Prose Numeric Values:** None.
- **Plot-Read Numeric Values:** None (schematic).
- **Scientific Claim:** Additive logit biasing for masked binary/categorical entries and multiplicative gating for numerical entries enable unified conditional decoding across mixed types.

---

## Figure 5 — Diffusion Denoiser Architecture ($\epsilon_\theta$)
- **Compiled Number / PDF Page:** Figure 5 (p. 10)
- **LaTeX Label / Source File / Section:** `Fig3` | `Figures/cond_gen.pdf` (Section 4.4, DDPM)
- **Type:** Architectural block diagram.
- **Caption (verbatim summary):** Shows inputs $\mathbf{Z}_n^{\text{Lat}}, n, \mathbf{t}, \mathbf{ts}$ and conditional input $\mathbf{X}^{\text{con}} = [c_{\text{disc}}, c_{\text{cont}}]$. Condition branch: `WE`/`FR` $\to$ `Concatenate` $\to$ `MLP` $\to$ `Bi-RNN/FC`, summed ($\oplus$) with `MLP(Z_n^Lat)` (note slight diagram-vs-text difference: Sec. 4.4 text writes `Linear(Z_n^Lat) + Linear(Bi-RNN(Z^con))`, whereas Figure 5 draws `MLP` on $\mathbf{Z}_n^{\text{Lat}}$). Summed result is concatenated with `PE(n)`, `PE(t)`, and `MLP(CE(ts))`, passed through `MLP` to yield $N_1,\dots,N_T$, then processed by a bidirectional RNN (forward + backward `RNN` rows) and per-step `LN/FC` to output $\epsilon_\theta(t_1),\dots,\epsilon_\theta(t_T)$.
- **Caption/Prose Numeric Values:** Cyclic encoding `CE(ts)` is 8-dimensional (4 fields $\times$ sin/cos); Appendix F gives hidden size 200 (Bi-RNN output 400).
- **Plot-Read Numeric Values:** None (schematic).
- **Scientific Claim:** Whole-sequence bidirectional temporal denoising conditioned on diffusion step, normalized time, cyclic timestamps, and embedded heterogeneous conditioning data.

---

## Figure 6 — Autocorrelation Plots (Real vs. Synthetic, AirQuality & ETTh1, $T=500$)
- **Compiled Number / PDF Page:** Figure 6 (p. 15)
- **LaTeX Label / Source File / Section:** `AutoCorr` | `Figures/ACF_AirQuality.pdf`, `Figures/ACF_ETTh.pdf` (Section 5.1.2, Unconditional Generation)
- **Type:** Empirical multi-feature autocorrelation function (ACF) comparison (2 datasets $\times$ 2 panels: Real left vs. Synthetic right).
- **Caption (verbatim):** *"Real (left) vs. Synthetic (right): Autocorrelation plots with a time lag of 300 (hours) for the AirQuality (top) and the ETTh1 (bottom) datasets. Sequence length is set as $T=500$."*
- **Axes & Legends (read from PDF):**
  - **Top (`ACF_AirQuality.pdf`):** Left title `Autocorrelation Plot of Partitioned Real AirQuality`; Right title `Autocorrelation Plot of Partitioned Sythetic AirQuality (TimeAutoDiff)` [sic: typo `Sythetic`]. X-axis: `Time Lag (hours)` (`0` to `300`, step 50). Y-axis: `Autocorrelation` (Real: `-0.3` to `1.0`; Synthetic: `-0.4` to `1.0`). 13 features in legend: `CO(GT)`, `PT08.S1(CO)`, `NMHC(GT)`, `C6H6(GT)`, `PT08.S2(NMHC)`, `NOx(GT)`, `PT08.S3(NOx)`, `NO2(GT)`, `PT08.S4(NO2)`, `PT08.S5(O3)`, `T`, `RH`, `AH`.
  - **Bottom (`ACF_ETTh.pdf`):** Left title `Autocorrelation Plot of Partitioned Real ETT-small-h1`; Right title `Autocorrelation Plot of Partitioned Sythetic ETT-small-h1 (TimeAutoDiff)` [sic]. X-axis: `Time Lag (hours)` (`0` to `300`). Y-axis: `Autocorrelation` (`-0.5` to `1.0`). 7 features in legend: `HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`, `OT`.
- **Values Stated in Caption/Prose:** Time lag up to `300` hours; sequence length $T = 500$. No specific ACF numeric values stated in text.
- **Values Read Directly from Plots:**
  - **AirQuality:** Both real and synthetic show strong 24-hour periodicity (peaks at lags 24, 48, 72, ..., 288). Real peaks decay/modulate between ~`0.25` and ~`0.58` (notably a 7-day / 168-hr weekly peak ~`0.50` and 24-hr peak ~`0.58`), troughs around `-0.25` to `-0.30`. Synthetic shows **more uniform, slightly stronger 24-hr oscillations** across all lags: peaks ~`0.45–0.68` at every 24-hr multiple (e.g., ~`0.68` at lag 24, ~`0.55` at lag 144, ~`0.48` at lag 288) and slightly deeper troughs down to ~`-0.38`, without replicating the 168-hr weekly envelope modulation of the real series.
  - **ETTh1:** Both real and synthetic exhibit clean 24-hour sinusoidal ACF cycles across all 7 channels. `HUFL`/`MUFL` peak at ~`0.71` (real, lag 24) decaying gently to ~`0.53` (lag 288), troughs ~`-0.42`; synthetic `HUFL`/`MUFL` peak slightly higher (~`0.78` at lag 24, ~`0.65` at lag 288) with troughs ~`-0.48`. `OT` (yellow) decays smoothly from `1.0` to ~`0.52` at lag 24, ~`0.23` at lag 48, oscillating between `-0.22` and `0.00` past lag 100 in both real and synthetic.
- **Scientific Claim:** TimeAutoDiff captures long-range temporal dependencies up to $T=500$ and preserves cross-feature correlation structures across variables.

---

## Figure 7 — VAE KL-Divergence and Reconstruction Loss Curves under Varying $\beta$ (Traffic)
- **Compiled Number / PDF Page:** Figure 7 (p. 15, side-by-side minipage with Table 4)
- **LaTeX Label / Source File / Section:** `KL_Recons_loss` | `Figures/KL_Recons_loss.pdf` (Section 5.1.2, Unconditional Generation)
- **Type:** Empirical 3-panel training loss curve plot.
- **Caption (verbatim):** *"KL-Divergence (left) and Reconstruction (middle) losses over $20000$ training iterations of VAE on Traffic dataset. The zoomed-in panel (right) displays the scheduled-$\beta$ reaches the lowest reconstruction error stably without any spikes."*
- **Axes & Legends (read from PDF):**
  - X-axis (all 3 panels): `Training Epoch` (`0, 5000, 10000, 15000, 20000`).
  - Y-axis: `Loss`. Left (`KL Divergence Loss`): `0` to `50`; Middle (`Reconstruction Loss`): `0.0` to `0.5`; Right (`Reconstruction Loss (Zoom-In)`): `0.000` to `0.005`.
  - Legend (6 curves): `Scheduled β` (blue), `β=0.1` (orange), `β=0.01` (green), `β=0.001` (red), `β=0.0001` (purple), `β=1e-5` (brown).
- **Values Stated in Caption/Prose:** `20000` training iterations (vs. x-axis label `Training Epoch`); adaptive schedule $\beta_{\max}=0.1$, $\beta_{\min}=10^{-5}$, decay factor `0.7` (Sec. 4.3); paired Table 4 gives Discriminative Scores (`Scheduled β = 0.023 (0.015)` vs. fixed $\beta \in [10^{-5}, 10^{-1}]$).
- **Values Read Directly from Plots:**
  - **Left (KL Divergence Loss at epoch 20,000):** `β=1e-5` (brown) starts >`50`, decays to ~`10.5`; `Scheduled β` (blue) rises from `0` to a peak of ~`23.5` around epoch `4,000`, then decays to ~`7.3`; `β=0.0001` (purple) decays from >`50` to ~`3.1`; `β=0.001` (red) peaks ~`21` near epoch `600`, decays to ~`1.9` (with a small spike near epoch `11,800`); `β=0.01` (green) stays ~`1.1`; `β=0.1` (orange) stays ~`0.5`.
  - **Middle (Reconstruction Loss, 0–0.5):** `β=0.1` (orange) plateaus around ~`0.020–0.025`; all other curves drop below `0.01` by epoch `4,000`. Red (`β=0.001`) exhibits a massive vertical spike exceeding `0.5` at epoch ~`11,800`.
  - **Right (Reconstruction Loss Zoom-In, 0–0.005):** `Scheduled β` (blue) reaches ~`0.00005–0.0001` by epoch `10,000–20,000` (with minor tiny ticks up to `0.0004`); `β=0.001` (red) plateaus around `0.0004–0.0006` with large spikes >`0.005` at epochs ~`11,800` and ~`19,500`; `β=0.01` (green) oscillates noisily between `0.0016` and >`0.005`.
- **Visual / Paper-Internal Anomalies:**
  1. Caption says `"20000 training iterations"` while the x-axis label is `"Training Epoch"` (and Appendix F states `25,000 epochs` for default VAE training).
  2. In the right zoom-in panel, `β=0.0001` (purple) and `β=1e-5` (brown) are **not visible after epoch 0** (a vertical brown/purple segment stops near epoch 0 at ~`0.0013` and never reappears inside `[0, 0.005]` for epochs `>0`, despite appearing near `0` in the middle panel; likely either obscured beneath/above the plotted range or truncated in plotting).
  3. Interestingly, in the left panel, `Scheduled β` ends at a **higher** KL divergence (~`7.3`) than fixed `β=0.0001` (~`3.1`) and `β=0.001` (~`1.9`), even though it decays from `0.1` down toward `1e-5`.
- **Scientific Claim:** Adaptive $\beta$-scheduling achieves the lowest and most stable reconstruction error while keeping KL divergence moderate, yielding the best downstream discriminative score (`0.023` in Table 4).

---

## Figure 8 — Distance-to-Closest-Record (DCR) Distributions & Nearest-Neighbor Trajectories
- **Compiled Number / PDF Page:** Figure 8 (p. 16)
- **LaTeX Label / Source File / Section:** `DCR_closest` | `Figures/Metro_Traffic_closest.pdf`, `Figures/Pollution_DCR.pdf`, `Figures/Hurricane_DCR.pdf`, `Figures/AirQuality_DCR.pdf` (Section 5.1.2, Generalizability)
- **Type:** Empirical 4-row $\times$ 5-column diagnostic figure (DCR Train/Test histograms + 2 representative variables for one synthetic $T=48$ sample vs. its closest training record).
- **Caption (verbatim summary):** Top to bottom: `Traffic`, `Pollution`, `Hurricane`, `AirQuality` ($T=48$, 50%/50% train/test split). Col 1: Train vs. Test DCR histograms; Cols 2–3: synthetic sample (2 variables); Cols 4–5: closest training record (same 2 variables). Claims `Traffic` and `Pollution` (>20K training sequences, "generalization regime") show DCR mass away from zero and divergent trajectories, while `Hurricane` and `AirQuality` (<5K training sequences, "data-poor") show near-zero DCR and training-like replication.
- **Values Stated in Caption/Prose:** 50%/50% train/test split; $T=48$; `Traffic` and `Pollution` have $>20\text{K}$ training sequences; `Hurricane` and `AirQuality` have $<5\text{K}$ training sequences.
- **Values Read Directly from Plots (per dataset):**
  1. **Traffic (`Metro_Traffic_closest.pdf`):**
     - Col 1 (`Traffic.TimeAutoDiff` DCR): Train (light blue) and Test (orange) histograms overlap heavily across DCR $\approx 500$ to $6,300$, mode around `2,000`, peak frequency ~`35` (Test) / ~`29` (Train). Zero mass near `0`.
     - Cols 2–3 (`Traffic.Synthetic Data`): `weather_main` oscillates rapidly across integer codes `0, 2, 4, 6, 8`; `traffic_volume` (normalized `[0, 0.85]`) shows two smooth diurnal cycles (`0.04` to `0.84`).
     - Cols 4–5 (`Traffic.Closest Training`): `weather_main` stays mostly at `6` with occasional drops to `3, 4, 2`; `traffic_volume` (`[0.04, 0.94]`) shows similar 2-day diurnal cycle shifted by ~2–4 hours.
  2. **Pollution (`Pollution_DCR.pdf`):**
     - Col 1 (`Pollution.TimeAutoDiff` DCR): Train and Test histograms overlap symmetrically across DCR $\approx 1$ to $68$, centered around `30–35`, peak frequency ~`26`.
     - Cols 2–3 (`Pollution.Synthetic Data`): `Iws` rises to ~`0.19` around `t=13` then drops to `0` and rises to `0.09` at `t=42`; `Ir` peaks at `0.00068` around `t=28`.
     - Cols 4–5 (`Pollution.Closest Training`): `Iws` peaks only at `0.045` (`t=4`) and `0.039` (`t=22`); `Ir` is **identically `0.000`** for all 48 steps!
  3. **Hurricane (`Hurricane_DCR.pdf`):**
     - Col 1 (`Hurricane.TimeAutoDiff` DCR): Strong spike right near `0` (Test frequency ~`34`, Train ~`12` at DCR $\approx 0$–`200`), tail up to `~9,200`.
     - Cols 2–3 (`Hurricane.Synthetic Data`): `trend` rises `0.40 -> 0.50` (`t=0..26`), drops sharply to `0.17` at `t=27`; `year` steps `1 -> 2 -> 3 -> 4 -> 5` every ~12 steps.
     - Cols 4–5 (`Hurricane.Closest Training`): Nearly identical shape shifted ~3 steps earlier (`trend` drops `0.49 -> 0.21` at `t=24`; `year` steps `1 -> 2 -> 3 -> 4 -> 5`).
  4. **AirQuality (`AirQuality_DCR.pdf`):**
     - Col 1 (`AirQuality.TimeAutoDiff` DCR): Massive spike near `0` (`DCR < 0.5`, frequency ~`52`), almost entirely orange (`Test`) visible, tail up to `15.5`.
     - Cols 2–3 vs. Cols 4–5 (`NOx(GT)` and `NO2(GT)`): Synthetic and Closest Training match **almost point-for-point**, including exact sharp drops to `0.00` at `t=9` and `t=33` (`NOx(GT)` range `0.00–0.37` synth vs. `0.00–0.33` train; `NO2(GT)` range `0.00–0.72` synth vs. `0.00–0.70` train).
- **Visual / Paper-Internal Anomalies:**
  1. **Caption typo (line 817):** *"when the data budget dwarfs model capacity (memorization regime), generalization emerges"* — clearly intended `(generalization regime)`, contradicting the next sentence.
  2. **DCR units mismatch:** Traffic DCR reaches `6,300` and Hurricane DCR reaches `9,200` (unnormalized raw feature units, likely dominated by `traffic_volume` or `observed`), whereas AirQuality DCR is `0–15.5` and Pollution DCR is `0–68`, even though the plotted trajectories (`traffic_volume`, `Iws`, `trend`, `NOx(GT)`, `NO2(GT)`) are all plotted in MinMax-normalized `[0, 1]` scale!
  3. **AirQuality missing-data sentinel `-200`:** The sharp drops to `0.00` every 24h (`t=9, 33`) indicate UCI AirQuality's `-200` missing-value sentinel was left uncleaned and MinMax-mapped to `0.0`.
  4. **AirQuality continuous vs. discrete contradiction:** Both `NOx(GT)` and `NO2(GT)` are plotted here as continuous floats in `[0, 1]`, directly contradicting Table 6's claim that AirQuality has only **1 continuous** and **12 discrete** features!
  5. **Hurricane concatenation discontinuity:** The abrupt vertical drop in `trend` (`0.50 -> 0.17`) reveals that 67 Florida counties' monthly series were concatenated into one single sequence.
- **Scientific Claim:** TimeAutoDiff exhibits data-regime–dependent generalization: with sufficient training sequences (>20K: Traffic, Pollution) it generates novel trajectories with nonzero DCR, whereas with small training sets (<5K: Hurricane, AirQuality) fixed model capacity leads to near-zero DCR replication.

---

## Figure 9 — Dataset-Averaged Imputation and Forecasting Benchmark Performance
- **Compiled Number / PDF Page:** Figure 9 (p. 18)
- **LaTeX Label / Source File / Section:** `Impute-Forecast-Figure` | `Figures/ImputationForecasting.png` (Section 5.2, Imputation & Forecasting)
- **Type:** Empirical 2-panel log-scale grouped bar chart (13 models $\times$ 6 benchmark cases).
- **Caption (verbatim summary):** Mean error across four datasets (`Bike Sharing`, `Traffic`, `Pollution`, `AirQuality`) at $T=48$. Left: MAE (log scale); Right: MSE (log scale). Six benchmark cases: `Imputation-MCAR`, `Imputation-Block` (`block_len=3`, `block_width=2`), `Imputation-Sequential` (`seq_len=12`), and forecasting $w \in \{12, 24, 36\}$. Missing baselines (`TimeLLM`, `Moment`, `MICN`, `DLinear` on forecasting subsets) are plotted with zero height; means ignore NaN.
- **Axes & Legends (read from PDF):**
  - X-axis (6 groups, left to right): `Imputation-MCAR`, `Imputation-Block`, `Imputation-Sequential`, `Forecasting-w12`, `Forecasting-w24`, `Forecasting-w36`.
  - Y-axis: Left `MAE (Log Scale)` spanning ~`0.09` to `~2.5` (ticks `10^-1`, `10^0`); Right `MSE (Log Scale)` spanning ~`0.009` to `~18` (ticks `10^-2`, `10^-1`, `10^0`, `10^1`).
  - Legend (13 models, matching bar order left-to-right within each group): `TimeAutoDiff`, `TimeLLM`, `Moment`, `TEFN`, `TimeMixer`, `TimesNet`, `MICN`, `DLinear`, `FiLM`, `CSDI`, `PatchTST`, `iTransformer`, `TimeMixerPP`.
- **Values Stated in Caption/Prose:** Section 5.2 prose claims TimeAutoDiff achieves top-2 in `31/48` settings (`23` SOTA: `13/24` forecasting + `6` 2nd-best; `10/24` imputation + `2` 2nd-best; `10/12` on Traffic). *(Verified arithmetic check against Tables 12–14 shows `23/48` SOTA is exact, but actual top-2 is `27/48` [`4` 2nd-best, all in forecasting; `0` 2nd-best in imputation; `9/12` SOTA + `1` 2nd-best on Traffic].)*
- **Values Read Directly from Plot & Cross-Verified Against Tables 12–14 Means:**
  - The bar heights visually match the exact 4-dataset unweighted arithmetic means of Tables 12–14 (ignoring NaN/N.A.):
    - **MAE means (verified from Tables 12–14, matching visual bar heights):**
      - `Imputation-MCAR`: `MICN` `0.1254` (lowest bar), `iTransformer` `0.1441`, `TimeMixer` `0.1513`, **`TimeAutoDiff` `0.1552`**, ..., `Moment` `1.8293`, `CSDI` `2.1768` (highest bar, driven by Bike Sharing `8.5081`).
      - `Imputation-Block`: `PatchTST` `0.1364` (lowest bar), **`TimeAutoDiff` `0.2067`** (2nd lowest), `TEFN` `0.2423`, ..., `Moment` `1.2021` (highest bar).
      - `Imputation-Sequential`: `PatchTST` `0.1270` (lowest bar), `iTransformer` `0.1983`, **`TimeAutoDiff` `0.2096`**, ..., `Moment` `1.1756`.
      - `Forecasting-w12`: **`TimeAutoDiff` `0.1548`** (lowest bar), `TimesNet` `0.1794`, `TEFN` `0.1858`, ..., `iTransformer` `1.0454` (highest). (`TimeLLM`, `Moment`, `MICN`, `DLinear` absent / zero height.)
      - `Forecasting-w24`: **`TimeAutoDiff` `0.1846`** (lowest bar), `DLinear` `0.2179`, `TimeMixer` `0.2182`, ..., `iTransformer` `1.0976`. (`Moment` absent.)
      - `Forecasting-w36`: **`TimeAutoDiff` `0.1044`** (lowest bar), `TimesNet` `0.1154`, `TimeMixer` `0.1324`, ..., `iTransformer` `0.9752`. (`Moment`, `MICN` absent.)
    - **MSE means (verified from Tables 12–14, matching visual bar heights):**
      - `Imputation-MCAR`: `MICN` `0.0161` (lowest), `iTransformer` `0.0207`, `TimeMixer` `0.0211`, `TimesNet` `0.0269`, **`TimeAutoDiff` `0.0308`**, ..., `TEFN` `3.6675`, `CSDI` `14.8333` (highest, driven by Bike Sharing `59.2891`).
      - `Imputation-Block`: `PatchTST` `0.0143` (lowest), **`TimeAutoDiff` `0.0541`** (2nd), `iTransformer` `0.0581`, ..., `TEFN` `2.7867`, `CSDI` `2.9449`.
      - `Imputation-Sequential`: `PatchTST` `0.0126` (lowest), `iTransformer` `0.0286`, `TimeLLM` `0.0311`, `DLinear` `0.0418`, ..., **`TimeAutoDiff` `0.0569`**, ..., `TEFN` `4.7144`.
      - `Forecasting-w12`: `TimesNet` `0.2905` (lowest), `TimeMixer` `0.2930`, `TEFN` `0.2945`, `FiLM` `0.3818` vs **`TimeAutoDiff` `0.3807`** (4th), ..., `iTransformer` `5.1705`.
      - `Forecasting-w24`: **`TimeAutoDiff` `0.4728`** (lowest), `TimeMixer` `0.5276`, `TimesNet` `0.5355`, ..., `iTransformer` `3.5013`.
      - `Forecasting-w36`: **`TimeAutoDiff` `0.0700`** (lowest), `TimesNet` `0.1782`, `TimeMixer` `0.1858`, ..., `iTransformer` `1.3559`. *(Note: `TimeLLM` bar at `w=36` averages only 3 non-NaN datasets: `(0.0823 + 0.6198 + 0.0190)/3 = 0.2404`.)*
- **Scientific Claim:** Averaged across 4 heterogeneous datasets, TimeAutoDiff achieves the lowest MAE across all three forecasting horizons and competitive imputation error, whereas patching/channel-mixing models (`PatchTST`, `iTransformer`, `MICN`) lead average imputation (especially on Bike Sharing).

---

## Figure 10 — TV-MCG Qualitative Comparison on Traffic (`weather_main`, `temp`)
- **Compiled Number / PDF Page:** Figure 10 (p. 20)
- **LaTeX Label / Source File / Section:** *(unlabeled)* | `Figures/Traffic_Cond.pdf` (Section 5.3.1, TV-MCG Quantitative Assessment)
- **Type:** Empirical 2-panel time-series overlay (Real vs. Conditionally Generated, $T=96$).
- **Caption (verbatim):** *"Datasets: (output variables) from top to bottom: Traffic: (`Weather main`, `temp`), The output is chosen to be heterogeneous both having discrete and continuous variables. Conditional variables are set as remaining variables from the entire features. See the list of entire features of the dataset through the link in Appendix B."*
- **Axes & Legends (read from PDF):**
  - Left panel: X-axis `Time` (`0` to `95`), Y-axis `weather_main` (`0` to `10`, integer category codes). Curves: `Real weather_main` (blue), `Conditionally Generated weather_main` (red).
  - Right panel: X-axis `Time` (`0` to `95`), Y-axis `temp` (`0.90` to `0.96`, normalized scale). Curves: `Real temp` (blue), `Conditionally Generated temp` (red).
- **Values Stated in Caption/Prose:** $T = 96$ (Sec. 5.3.1); remaining 6 features of Traffic used as conditioning $\mathbf{X}^{\text{con}}$.
- **Values Read Directly from Plot:**
  - `weather_main`: Red points overlap blue points with **100% exact visual agreement across all 96 timesteps** (no blue marker is visible anywhere). Values jump across discrete categories `0, 2, 4, 5, 7, 9, 10`.
  - `temp`: Real rises from `0.908` (`t=0`) to `0.961` (`t=52`) and declines to `0.907` (`t=95`). Conditionally generated closely tracks the trajectory within ~`±0.005–0.015` (e.g., `0.899` at `t=0`, `0.960` at `t=52` and `t=66`, `0.920` at `t=95`).
- **Visual / Methodological Observation:** Because `weather_description` is among the remaining 6 conditioning features of UCI Traffic and deterministically maps to `weather_main`, perfect 96/96 recovery of `weather_main` reflects deterministic conditioning leakage rather than stochastic synthesis.
- **Scientific Claim:** TimeAutoDiff accurately generates heterogeneous (discrete + continuous) target sequences conditioned on remaining time-varying features.

---

## Figure 11 — Synthetic Counterfactual Validation: $\mathbb{P}(\text{Temp}\mid\text{Weather})$ and $\mathbb{P}(\text{Weather}\mid\text{Temp})$
- **Compiled Number / PDF Page:** Figure 11 (p. 21)
- **LaTeX Label / Source File / Section:** `Temp_Weather` | `Figures/Weather_Temp.pdf`, `Figures/Temp_Cond.pdf` (Section 5.3.2, Counterfactual Scenario Exploration)
- **Type:** Empirical 2-row $\times$ 3-column synthetic conditional generation validation ($T=48$).
- **Caption (verbatim):** *"Empirical validations of the model's ability to learn the conditional probability distributions $\mathbb{P}(\text{`Temperature'} \mid \text{`Weather'})$ (top 3 panels) and $\mathbb{P}(\text{`Weather'} \mid \text{`Temperature'})$ (bottom 3 panels)."*
- **Axes & Legends (read from PDF):**
  - Top row (`Weather_Temp.pdf`): X-axis `Time` (`0` to `47`), Y-axis `Temp` (col 1: `0–30`; col 2: `0–25`; col 3: `0–12`).
    - Col 1 (constant weather across 48 steps): `Sunny` (yellow), `Cloudy` (blue), `Rainy` (red).
    - Col 2 (piecewise 16-step blocks): yellow shaded `Rainy` (`t=0..15`), green shaded `Cloudy` (`t=16..31`), gray shaded `Sunny` (`t=32..47`).
    - Col 3 (random alternating `Cloudy`/`Rainy`): black markers.
  - Bottom row (`Temp_Cond.pdf`): X-axis `Time` (`0` to `47`), Y-axis `Weather` (`1.0` = `Sunny`, `2.0` = `Cloudy`, `3.0` = `Rainy`; col 3 y-range `2.0–3.0`).
- **Values Stated in Caption/Prose:** Synthetic data generator: $\text{Temp}(t) = 15 + 10 \sin(2\pi t/365) + \mathcal{N}(0, 2^2)$ over `10,000` timesteps; `Sunny` if $\text{Temp} > 20$, `Cloudy` if $10 < \text{Temp} \le 20$, `Rainy` if $0 < \text{Temp} \le 10$; window $T=48$.
- **Values Read Directly from Plots:**
  - **Top Col 1:** `Sunny` spans ~`20.6–28.6` (all $>20$); `Cloudy` spans ~`11.5–18.6` (all $\in (10,20]$); `Rainy` spans ~`-0.3–8.1` (almost all $\in [0,10]$, slight negative excursion ~`-0.3` at `t=35`).
  - **Top Col 2:** During `Rainy` (`t=0..15`), `Temp` is nearly flat near `0.0–0.6` (hugging lower edge of `[0,10]`); jumps abruptly at `t=16` into `Cloudy` ramping from `12.1` to `18.6`; jumps at `t=32` into `Sunny` oscillating `20.5–24.4`.
  - **Top Col 3:** Alternates sharply between `~0.1–1.2` (`Rainy`) and `~9.3–11.9` (`Cloudy`), with several `Cloudy` peaks slightly below the `10.0` threshold (`~9.3–9.6` at `t=24, 41, 45`), yet still cleanly bimodal.
  - **Bottom Row (Col 1–3):** Exact step-function recovery of discrete labels `1.0` (`Sunny`), `2.0` (`Cloudy`), `3.0` (`Rainy`) with **zero visible misclassifications** across all three scenarios (including exact switch transitions at `t=16` and `t=32` in Col 2 and exact binary alternation between `2.0` and `3.0` in Col 3).
- **Scientific Claim:** TimeAutoDiff accurately learns bidirectional heterogeneous conditional rules $\mathbb{P}(\text{Cont}\mid\text{Disc})$ and $\mathbb{P}(\text{Disc}\mid\text{Cont})$ even under out-of-distribution piecewise/alternating counterfactual prompts.

---

## Figure 12 — Real-World Counterfactual Traffic Volume under Weather Interventions
- **Compiled Number / PDF Page:** Figure 12 (p. 22)
- **LaTeX Label / Source File / Section:** `Scenario` | `Figures/Temp_Cond_Traffic.pdf` (Section 5.3.2, Counterfactual Scenario Exploration)
- **Type:** Empirical 2-row $\times$ 3-column counterfactual scenario plot (`Traffic` dataset, 6 timestamp sequences, $T=48$).
- **Caption (verbatim):** *"We choose arbitary 6 timestamp sequences in dataset, and give the models labels of [`Cloudy`, `Squall`, `Clear`] weather-conditions. The traffic-volume axis is normalized."* [sic: `arbitary`]
- **Axes & Legends (read from PDF):**
  - 6 panels titled `Traffic Dataset-Time Stamp 1` through `Traffic Dataset-Time Stamp 6`.
  - X-axis: `Time` (`0` to `47`); Y-axis: `traffic_volume` (`0.0` to `0.75–1.0`, normalized).
  - Legend (3 curves): `Cloudy` (yellow-green), `Squall` (blue), `Clear` (red).
- **Values Stated in Caption/Prose:** Conditioning variable is `Weather-main` (categorical), output is `Traffic Volume` (continuous); `Traffic Volume` is consistently lower under `Squall` than `Cloudy`/`Clear`, with no major systematic difference between `Clear` and `Cloudy`.
- **Values Read Directly from Plots:**
  - Across all 6 timestamp windows, all three curves share the same diurnal double-peak/trough phase dictated by the timestamp sequence `ts`.
  - Peak normalized `traffic_volume` under `Cloudy`/`Clear`: ~`0.70–0.96` across the 6 panels (e.g., TS1 ~`0.92`, TS2 ~`0.96`, TS3 ~`0.87`, TS4 ~`0.84`, TS5 ~`0.74`, TS6 ~`0.93`).
  - Peak normalized `traffic_volume` under `Squall`: consistently suppressed to ~`0.40–0.49` across all 6 panels (roughly 45–55% lower at daytime peaks), while night-time troughs (`~0.03–0.05`) converge across all three weather labels.
- **Scientific Claim:** Editing time-varying categorical metadata (`Weather-main`) produces coherent, timestamp-aligned counterfactual traffic trajectories matching domain intuition.

---

## Figure 13 — Fidelity Degradation under Metadata Corruption ($\alpha \in \{0, 0.1, 0.2, 0.4, 0.6\}$)
- **Compiled Number / PDF Page:** Figure 13 (p. 23)
- **LaTeX Label / Source File / Section:** `fig:meta_robustness_horizontal` | `Figures/discriminative_score_vs_alpha.png` (a), `Figures/temporal_score_vs_alpha.png` (b) (Section 5.3.3, Metadata Corruption Robustness)
- **Type:** Empirical 2-panel line chart with error bars (6 datasets $\times$ 5 corruption levels $\alpha$, averaged over 5 runs).
- **Caption (verbatim):** *"Fidelity under metadata corruption. Both metrics (lower = higher fidelity) degrade as metadata corruption $\alpha$ increases. For each $\alpha$, scores are computed over five independent runs and then averaged."*
- **Axes & Legends (read from PDF):**
  - X-axis: `Metadata corruption level (alpha)` (`0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6`; evaluated points at `0.0, 0.1, 0.2, 0.4, 0.6`).
  - Y-axis: Panel (a) `Discriminative Score` (`0.0` to `0.5`, $\downarrow$); Panel (b) `Temporal Discriminative Score` (`0.0` to `0.5`, $\downarrow$).
  - Legend (6 datasets): `Metro_Traffic` (blue), `Pollution Data` (orange), `Hurricane` (green), `AirQuality` (red), `ETTh1` (purple), `Energy` (brown).
- **Values Stated in Caption/Prose:** $\alpha \in \{0, 0.1, 0.2, 0.4, 0.6\}$; 5 independent runs per $\alpha$; *"We adopt the same experimental protocol as in subsection 5.3.1."* Prose notes `Traffic, Pollution, Hurricane, ETTh1` degrade near-linearly on Discriminative Score while `AirQuality, Energy` jump sharply at $\alpha=0.1$ and plateau.
- **Approximate Numeric Values Read Directly from Plots (mean ± approx. half-error-bar):**

| Dataset | Panel (a) Disc. $\alpha=0.0$ | $\alpha=0.1$ | $\alpha=0.2$ | $\alpha=0.4$ | $\alpha=0.6$ | Panel (b) Temp. $\alpha=0.0$ | $\alpha=0.1$ | $\alpha=0.2$ | $\alpha=0.4$ | $\alpha=0.6$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Metro_Traffic** | ~`0.052` | ~`0.165` | ~`0.208` | ~`0.368` | ~`0.426` | ~`0.062` | ~`0.125` | ~`0.228` | ~`0.194` | ~`0.328` |
| **Pollution Data** | ~`0.017` | ~`0.268` | ~`0.330` | ~`0.421` | ~`0.475` | ~`0.055` | ~`0.210` | ~`0.167` | ~`0.203` | ~`0.317` |
| **Hurricane** | ~`0.057` | ~`0.188` | ~`0.296` | ~`0.372` | ~`0.440` | ~`0.090` | ~`0.180` | ~`0.135` | ~`0.252` | ~`0.254` |
| **AirQuality** | ~`0.015` | ~`0.445` | ~`0.476` | ~`0.480` | ~`0.489` | ~`0.050` | ~`0.196` | ~`0.314` | ~`0.318` | ~`0.411` |
| **ETTh1** | ~`0.011` | ~`0.103` | ~`0.158` | ~`0.273` | ~`0.357` | ~`0.043` | ~`0.036` | ~`0.093` | ~`0.238` | ~`0.215` |
| **Energy** | ~`0.041` | ~`0.376` | ~`0.433` | ~`0.453` | ~`0.466` | ~`0.075` | ~`0.366` | ~`0.342` | ~`0.439` | ~`0.413` |

- **CRITICAL PAPER-INTERNAL ANOMALY ($\alpha=0.0$ vs. Table 5):**
  - Although Section 5.3.3 states *"We adopt the same experimental protocol as in subsection 5.3.1"*, the uncorrupted $\alpha = 0.0$ baselines plotted in Figure 13 **do not match Table 5** on ANY of the 6 datasets!
  - Table 5 Discriminative Score: `Traffic=0.078`, `Pollution=0.056`, `Hurricane=0.014`, `AirQuality=0.090`, `ETTh1=0.036`, `Energy=0.113` — vs. Figure 13(a) at $\alpha=0.0$: `Traffic≈0.052`, `Pollution≈0.017`, `Hurricane≈0.057`, `AirQuality≈0.015`, `ETTh1≈0.011`, `Energy≈0.041` (up to **6× discrepancy**, e.g., AirQuality `0.090` vs. `~0.015`, Hurricane `0.014` vs. `~0.057`).
  - Table 5 Temporal Discriminative Score: `Traffic=0.123`, `Pollution=0.081`, `Hurricane=0.048`, `AirQuality=0.116`, `ETTh1=0.045`, `Energy=0.224` — vs. Figure 13(b) at $\alpha=0.0$: `Traffic≈0.062`, `Pollution≈0.055`, `Hurricane≈0.090`, `AirQuality≈0.050`, `ETTh1≈0.043`, `Energy≈0.075` (**3× discrepancy on Energy** `0.224` vs. `~0.075`).
  - Furthermore, in Panel (b) the error bars are huge (e.g., Hurricane at $\alpha=0.2$ extends below `0.0` down to `-0.01` because symmetric `mean ± SD` bars were plotted for a non-negative score).
- **Scientific Claim:** Increasing metadata corruption monotonically degrades distributional fidelity (Discriminative Score) and generally worsens temporal fidelity (Temporal Discriminative Score), with datasets strongly driven by exogenous covariates (`AirQuality`, `Energy`) saturating rapidly near `0.5`.

---

## Figure 14 — Volatility and Moving Average Comparison on Stock Data ($T=200$)
- **Compiled Number / PDF Page:** Figure 14 (p. 39)
- **LaTeX Label / Source File / Section:** `Scenario1` | `Figures/volatility_MA.png` (Appendix H, Volatility and Moving Average)
- **Type:** Empirical 2-row $\times$ 2-column trajectory overlay (Synthetic left vs. Real right; primary axis raw + SMA(5) + EMA(5); secondary axis 5-step rolling Volatility).
- **Caption (verbatim):** *"Comparison of synthetic (left) and real (right) data across two features, illustrating alignment in trends (SMA, EMA) and variability (Volatility: secondary y-axis)."*
- **Axes & Legends (read from PDF):**
  - Top row: `Synth Feature 3` (left) vs. `Real Feature 3` (right); Bottom row: `Synth Feature 0` (left) vs. `Real Feature 0` (right).
  - X-axis: `Time step` (`0` to `200`). Left Y-axis: `Value` (`~0.58` to `0.90`). Right Y-axis: `Volatility` (`0.00` to `~0.075`, red dashed curve).
  - Legends: raw series (`blue` synth / `green` real), `SMA (5)` (orange dashed), `EMA (5)` (`green` dashed synth / `blue` dashed real), `Volatility` (red dashed).
- **Values Stated in Caption/Prose:** Stock data (Open & Close prices — **note: this Stock dataset is NOT listed in Table 6 or Appendix B**, with no source URL or row count provided!); $T = 200$; sliding window $w = 5$, EMA $\alpha = 1/3$.
- **Values Read Directly from Plot:**
  - Both `Feature 3` and `Feature 0` start at ~`0.73–0.74` (`t=0`), trough at ~`0.59` (`t=52`), spike sharply to ~`0.81` (`t=72`) with a volatility spike of ~`0.070–0.075` at `t=67–70`, dip to ~`0.61–0.62` at `t=92` and `t=123`, and climb to ~`0.88` at `t=187` before dropping to ~`0.73–0.75` at `t=199`.
- **CRITICAL VISUAL ANOMALY (Near-Identical Point-by-Point Real vs. Synthetic Match):**
  - The "Synthetic" trajectories on the left and "Real" trajectories on the right are **virtually identical point-by-point across all 200 timesteps**, sharing the exact same inflection points (`t=52, 67, 72, 92, 123, 187`), exact same volatility burst timings, and nearly identical magnitudes (`0.59 -> 0.81 -> 0.88`). Appendix H does not clarify whether this is an autoencoder reconstruction, a nearest-neighbor retrieval, or memorization of a single small stock dataset (Google Stock has only ~3,685 rows, i.e., far below the 20K generalization threshold noted in Fig. 8).
- **Scientific Claim:** Synthetic stock trajectories align closely with real stock dynamics across SMA, EMA, and rolling return volatility.

---

## Figure 15 — Additional Autocorrelation Plots (Traffic, Hurricane, Pollution, Energy)
- **Compiled Number / PDF Page:** Figure 15 (p. 44)
- **LaTeX Label / Source File / Section:** `Conditional` *(MISNAMED LABEL!)* | `Figures/ACF_Traffic.pdf`, `Figures/ACF_Hurricane.pdf`, `Figures/ACF_Pollution.pdf`, `Figures/ACF_Energy.pdf` (Appendix L, Additional Plots: Auto-Correlation)
- **Type:** Empirical 4-row $\times$ 2-column ACF comparison (Real left vs. Synthetic right, lag up to 300).
- **Caption (verbatim):** *"The four plots from the top are auto-correlation plots of lag $300$ for real (left) and synthetic (right) of `Traffic`, `Hurricane`, `Pollution`, and `Energy`."*
- **Axes & Legends (read from PDF):**
  - **Row 1 (`ACF_Traffic.pdf`):** `Autocorrelation Plot of Partitioned Traffic` vs. `...Partitioned Sythetic Traffic (TimeAutoDiff)`. X: `Time Lag (hours)` (`0–300`); Y: `-0.4` to `1.0`. 8 features: `rain_1h`, `snow_1h`, `holiday`, `weather_main`, `weather_description`, `temp`, `clouds_all`, `traffic_volume`.
  - **Row 2 (`ACF_Hurricane.pdf`):** **WRONG PLOT TITLES:** titled `Autocorrelation Plot of Partitioned Traffic` / `Partitioned Sythetic Traffic (TimeAutoDiff)` despite plotting **Hurricane's** 8 features (`type`, `hurricane`, `region`, `year`, `observed`, `residual`, `seasonal`, `trend`)! X: `Time Lag (hours)` (`0–300`) even though Hurricane is **monthly**! Y: Real `-0.75` to `1.00`, Synthetic `-0.5` to `1.0`.
  - **Row 3 (`ACF_Pollution.pdf`):** `Partitioned Pollution` vs. `Partitioned Sythetic Pollution (TimeAutoDiff)`. X: `Time Lag (hours)` (`0–300`); Y: Real `-0.5` to `1.0`, Synthetic `-0.6` to `1.0`. 8 features: `cbwd`, `Ir`, `pm2.5`, `DEWP`, `TEMP`, `PRES`, `Iws`, `Is`.
  - **Row 4 (`ACF_Energy.pdf`):** `Partitioned Real Energy` vs. `Partitioned Sythetic Energy (TimeAutoDiff)` (no legend for the 28 features). X: `Time Lag (hours)` (`0–300`) even though Energy is **10-minute** data (note the diurnal peak at lag `~144` = 144 $\times$ 10 min = 24 hours, and `~288` = 48 hours!). Y: Real `-0.6` to `1.0`, Synthetic `-0.75` to `1.0`.
- **Values Stated in Caption/Prose:** Lag `300`; $T = 500$ (by reference from Sec. 5.1.2).
- **Values Read Directly from Plots:**
  - **Traffic:** `traffic_volume` (yellow) shows strong 24h periodicity (`-0.43` at lag 12, `+0.42` at lag 24) closely matched in synthetic (`-0.46` at lag 12, `+0.39` at lag 24); `snow_1h`/`rain_1h` dark curves stay smoother in synthetic (`~0.0` past lag 100 vs. `-0.27` in real).
  - **Hurricane:** Strong 12-step (annual) oscillation in `seasonal`/`observed` plus a sharp spike at lag `~208` (`trend` peaks at ~`0.97` real vs. ~`0.49` synthetic; `region` troughs at ~`-0.62` real vs. ~`-0.36` synthetic — reflecting the ~208-month county block length across 67 Florida counties!).
  - **Pollution:** `pm2.5`/24h cycle (`~0.68` at lag 24 real vs. `~0.76` synthetic; at lag 300 real decays to `-0.50` while synthetic oscillates stronger up to `+0.35 / -0.62`).
  - **Energy:** Clean 144-step (24h) and 288-step (48h) correlation peaks (`~0.56` real vs. `~0.70` synthetic at lag 144); flat zero-autocorrelation yellow curve (`rv1`/`rv2` white noise) preserved in both.
- **CRITICAL PAPER-INTERNAL ANOMALIES:**
  1. **Broken cross-reference label:** `\label{Conditional}` is mistakenly attached to **Figure 15** (Appendix L, ACF plots) instead of Figure 16 (Appendix M, TV-MCG plots), causing Table 5's caption to misdirect readers to `"Figure 15 (Appendix M)"`!
  2. **Wrong title & x-axis units:** `ACF_Hurricane.pdf` is titled `"Partitioned Traffic"`, all synthetic ACF titles misspell `"Sythetic"`, and `Time Lag (hours)` is hardcoded onto monthly (`Hurricane`) and 10-minute (`Energy`) datasets.
- **Scientific Claim:** TimeAutoDiff preserves multi-scale periodicity and feature-specific autocorrelation profiles across four additional real datasets.

---

## Figure 16 — TV-MCG Qualitative Plots (Pollution, Hurricane, AirQuality, ETTh1, Energy)
- **Compiled Number / PDF Page:** Figure 16 (p. 45)
- **LaTeX Label / Source File / Section:** *(unlabeled)* | `Figures/Pollution_Cond.pdf`, `Figures/Hurricane_Cond.pdf`, `Figures/AirQuality_Cond.pdf`, `Figures/ETTh1_cond.pdf`, `Figures/Energy_cond.pdf` (Appendix M, Plots of Synthethic [sic] v.s. Real on TV-MCG)
- **Type:** Empirical 5-row $\times$ 2-column trajectory overlay (Real blue vs. Conditionally Generated red, $T=96$).
- **Caption (verbatim):** *"Datasets: (output variables) from top to bottom: Pollution: (`cbwd`, `Iws`), Hurricane: (`year`, `trend`), AirQuality: (`NOx(GT)`, `NO2(GT)`), ETTh1: (`LULL`, `OT`), Energy: (`lights`, `rv1`). The output is chosen to be heterogeneous (except AirQuality & ETTh1) both having discrete and continuous variables. Conditional variables $\mathbf{c}$ are set as remaining variables from the entire features. See the list of entire features of each dataset through the link in Appendix B."*
- **Axes & Legends (read from PDF):** All panels have X-axis `Time` (`0` to `95`), curves `Real <var>` (blue) vs. `Conditionally Generated <var>` (red):
  1. **Pollution (`Pollution_Cond.pdf`):** `cbwd` (`1.0–3.0`, discrete wind direction) matches identically for `t=0..73` with ~4 point mismatches in `t=74..95`; `Iws` (`0.00–0.31`, normalized wind speed) ramps up smoothly from `0.00` (`t=14`) to `0.31` real / `0.28` synth (`t=44`) and drops sharply to `0.00` at `t=45`, tracking closely throughout.
  2. **Hurricane (`Hurricane_Cond.pdf`):** `year` (`0–17.5`) drops `17 -> 0` at `t=12` and steps `0..7` with **100% exact visual overlap** (red completely covers blue); `trend` (`0.0–0.53`) shows a county-boundary cliff drop from `~0.49` to `~0.03` at `t=50`, tracked within `~0.02–0.08` by synthetic.
  3. **AirQuality (`AirQuality_Cond.pdf`):** `NOx(GT)` (`0.0–0.70`) and `NO2(GT)` (`0.0–0.92`) closely track real trajectories including **exact synchronized drops to `0.00` at `t=9, 33, 57, 81`** (every 24h — UCI `-200` missingness sentinel simultaneously present in conditioning gas sensors!).
  4. **ETTh1 (`ETTh1_cond.pdf`):** `LULL` (`0.46–0.73`) and `OT` (`0.72–0.90`) track real trajectories closely (typically within `~0.01–0.03`, e.g., `OT` peak `~0.90` at `t=27`, `~0.85` at `t=77`).
  5. **Energy (`Energy_cond.pdf`):** `lights` (discrete integer `0–7`) matches with **100% exact visual overlap** (zero visible blue dots); **`rv1` (`0.0–1.0`, random noise!) tracks `Real rv1` point-for-point with near-100% fidelity across all 96 erratic random jumps!**
- **CRITICAL VISUAL / METHODOLOGICAL ANOMALIES:**
  1. **Energy `rv1 == rv2` duplicate-target leakage:** In UCI Appliances Energy, `rv1` and `rv2` are **identical uniform i.i.d. random variables** (`rv1 == rv2`). Generating `rv1` conditioned on all remaining features (which include `rv2`!) allows the model to trivially copy `rv2` — explaining how it miraculously predicts completely random i.i.d. noise `rv1` at every single timestep!
  2. **Hurricane `year` timestamp leakage:** `year` is also supplied directly via the cyclic timestamp input `ts` (`YEAR-MONTH-DATE-HOUR`), enabling trivial exact copying.
  3. **AirQuality feature-type contradiction:** Caption explicitly states *"except AirQuality & ETTh1"* (i.e., AirQuality's two outputs `NOx(GT)` and `NO2(GT)` are BOTH continuous, plotted as floats in `[0, 0.92]`), directly contradicting Table 6's claim that AirQuality has only `1` continuous and `12` discrete features!
- **Scientific Claim:** TimeAutoDiff conditionally generates both discrete and continuous target trajectories closely aligned with ground truth across five diverse real-world datasets.
