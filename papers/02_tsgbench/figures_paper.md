# Paper Figures Extraction: `02_tsgbench` — TSGBench (`arXiv:2309.03755v2`)

> **Provenance & Epistemic Separation:** Every figure below was inspected directly from the local arXiv source (`tex_src/figures/*` and `2309.03755v2.pdf`). Because TSGBench reports its main 10×10×10 benchmark results and Domain Adaptation results exclusively as figures (not tables), this document strictly separates:
> 1. **Caption & Paper-Text Claims** (stated verbatim or paraphrased from `.tex` prose),
> 2. **Visually Read Observations & Printed Figure Values** (read directly from rendered PDF/PNG images), and
> 3. **Vector-Extracted Numerical Tables `[Vector-extracted from local figure PDF, visually verified]`** (decoded from exact matplotlib PDF vector bar coordinates inside the local `tex_src/figures/*.pdf` files and cross-checked visually and against Figure 8's printed CD ranks).

---

## Summary Inventory (8 Numbered Figures across 16 Asset Files)

| Fig # | PDF Page | Local Source File(s) in `tex_src/figures/` | Type | Plotted Scope |
| :---: | :---: | :--- | :--- | :--- |
| **Fig. 1** | p. 2 | `rank_all_new_changefont.pdf` | Empirical (Dual Radar Chart) | 10 methods × 10 quantitative measures (left) & 10 datasets (right) |
| **Fig. 2** | p. 4 | `generation-gan.drawio.pdf`, `generation-vae.drawio.pdf`, `generation-flow.drawio.pdf` | Schematic | 3 foundational generative model paradigms (GAN, VAE, Flow) |
| **Fig. 3** | p. 6 | `generation-benchmark-3.drawio.pdf` | Schematic | Overall TSGBench architecture (3 modules, 12 measures) |
| **Fig. 4** | p. 6 | `eval_heatmap.pdf` | Literature Survey Heatmap | 31 TSG methods × 8 evaluation measures |
| **Fig. 5** | p. 9 | `model_based_score_long.pdf`, `feature_based_score_long.pdf`, `distance_based_score_long_new.pdf`, `time_new_long.pdf` | Empirical (Grouped Bar Charts) | Main benchmark: 10 methods × 10 datasets × 10 measures |
| **Fig. 6** | p. 10 | `visualization_tsne_with_dist_with_label_changefont_NEW.png` | Empirical (t-SNE + KDE Grid) | 10 methods × 10 datasets qualitative fidelity comparison |
| **Fig. 7** | p. 11 | `da_legend.pdf`, `da_hapt_new_changefont.pdf`, `da_air_new_changefont.pdf`, `da_boiler_new_changefont.pdf` | Empirical (Grouped Bar Charts) | Generalization (DA) test: 5 methods × 3 datasets × 3 DA regimes × 9 measures |
| **Fig. 8** | p. 12 | `critical_difference_diagram_new.pdf` | Empirical (CD Diagram) | Friedman + Conover statistical ranking across 10 methods |

---

## Figure 1 — Method Ranking Across Evaluation Measures and Datasets

* **Source File:** `figures/rank_all_new_changefont.pdf` (PDF p. 2; `\label{fig:rank_all}`, referenced in §1.2 and §6.4).
* **Caption (Verbatim):** *"Method ranking across ten evaluation measures and ten datasets."*
* **Axes & Encoding:**
  * **Left Radar ("Evaluation Measures"):** 10 radial spokes: `DS`, `PS`, `FID` (= C-FID), `MDD`, `ACD`, `SD`, `KD`, `ED`, `DTW`, `Training Time`. Concentric rings run from **`10` (center, worst)** outward to **`1` (outer perimeter, best)**, so larger enclosed area = better average rank.
  * **Right Radar ("Datasets"):** 10 radial spokes: `DLG`, `Stock`, `Stock Long`, `Exchange`, `Energy`, `Energy Long`, `EEG`, `HAPT`, `Air`, `Boiler`. Same radial scale (`10` inner $\to$ `1` outer).
  * **Plotted Models (10, center legend):** `RGAN` (blue circle), `TimeGAN` (green square), `RTSGAN` (purple diamond), `COSCI-GAN` (orange triangle), `AEC-GAN` (yellow pentagon), `TimeVAE` (brown circle), `TimeVQVAE` (gray downward triangle), `GT-GAN` (pink plus), `LS4` (dark teal X), `Fourier Flow` (magenta star).
* **Paper Text Claims (§6.4):**
  * No single method dominates across all measures and datasets.
  * `TimeVQVAE`, `TimeVAE`, `COSCI-GAN`, `RTSGAN`, and `LS4` consistently rank near the outer perimeter across both measures and datasets.
  * `TimeVAE` and `LS4` excel in distance-based measures and training efficiency; `COSCI-GAN` and `RTSGAN` lead in model-based measures; `RGAN` clusters near the center (worst).
* **Visually Read Highlights (Confirmed Directly on Radar Spokes):**
  * **Training Time:** `TimeVAE` hits rank `1` (outermost ring); `GT-GAN` sits near `10` (center), `TimeVQVAE` near `8.5`.
  * **ACD:** `Fourier Flow` leads sharply near rank `2`.
  * **MDD & FID:** `COSCI-GAN` sits outermost (~rank `2.9`).
  * **DS & PS:** `TimeVQVAE` sits outermost (~rank `2.5–2.6`), closely followed by `RTSGAN` (DS) and `TimeVAE` (PS).
  * **DTW:** `LS4` spikes furthest outward (~rank `1.8`), followed by `TimeVQVAE` and `TimeVAE`.
  * **Datasets (Right):** `TimeVAE` spikes near rank `2` on `Exchange` and `Boiler`; `LS4` spikes near rank `2.5` on `HAPT` and `Air`; `TimeVQVAE` leads on `DLG`, `Energy`, `Energy Long`, and `EEG`; `RTSGAN` leads on `Stock`; `RGAN` forms the innermost blue polygon on almost every dataset.
* **Cross-Checked Average Ranks Derived from Figure 5 Vector Data `[Derived from Fig. 5 vector PDFs, visually verified against Fig. 1]`:**

| Metric (1=best, 10=worst) | RGAN | TimeGAN | RTSGAN | COSCI-GAN | AEC-GAN | TimeVAE | TimeVQVAE | GT-GAN | LS4 | Fourier Flow |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DS | 9.45 | 5.00 | 3.45 | 5.20 | 6.70 | 4.35 | **2.60** | 5.90 | 7.25 | 5.10 |
| PS | 9.20 | 5.40 | 4.20 | 4.10 | 5.30 | 3.40 | **2.50** | 6.20 | 7.40 | 7.30 |
| C-FID | 9.80 | 5.30 | 4.50 | **2.90** | 4.90 | 4.70 | 3.40 | 8.10 | 4.60 | 6.80 |
| MDD | 9.70 | 6.90 | 4.40 | **2.90** | 6.90 | 3.90 | 4.30 | 6.40 | 5.70 | 3.90 |
| ACD | 9.40 | 5.10 | 5.50 | 3.90 | 6.30 | 6.80 | 3.30 | 7.90 | 4.80 | **2.00** |
| SD | 9.70 | 6.40 | 4.00 | **3.50** | 6.50 | 4.20 | 3.70 | 6.80 | 4.10 | 6.10 |
| KD | 9.05 | 7.25 | 3.70 | 4.70 | 5.70 | 4.60 | **2.95** | 6.70 | 4.15 | 6.20 |
| ED | 8.50 | 7.20 | 5.10 | 6.80 | 6.70 | **2.50** | 3.40 | 6.30 | 2.80 | 5.70 |
| DTW | 8.00 | 5.60 | 4.80 | 6.30 | 5.90 | 3.45 | 3.20 | 7.70 | **1.75** | 8.30 |
| Training Time | 6.30 | 7.60 | 6.60 | 4.00 | 4.30 | **1.00** | 8.50 | 9.70 | 3.30 | 3.70 |

| Dataset (1=best, 10=worst) | RGAN | TimeGAN | RTSGAN | COSCI-GAN | AEC-GAN | TimeVAE | TimeVQVAE | GT-GAN | LS4 | Fourier Flow |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLG | 9.35 | 4.40 | 4.60 | 6.60 | 5.00 | 6.10 | **2.70** | 6.30 | 4.75 | 5.20 |
| Stock | 8.80 | 6.70 | **2.80** | 5.00 | 5.70 | 4.30 | 3.90 | 7.40 | 4.90 | 5.50 |
| Stock Long | 9.10 | 5.20 | 4.00 | **3.80** | 6.00 | 4.50 | 5.20 | 7.30 | 4.20 | 5.70 |
| Exchange | 8.20 | 6.30 | 5.50 | 3.80 | 5.40 | **2.00** | 6.90 | 6.00 | 5.10 | 5.80 |
| Energy | 9.20 | 4.60 | 5.50 | 3.60 | 5.70 | 4.50 | **2.90** | 6.80 | 6.00 | 6.20 |
| Energy Long | 9.20 | 5.80 | 6.05 | 3.30 | 7.20 | 3.45 | **2.30** | 6.30 | 6.80 | 4.60 |
| EEG | 9.40 | 7.10 | 4.30 | 3.60 | 5.90 | 3.85 | **2.70** | 7.40 | 5.05 | 5.70 |
| HAPT | 9.10 | 7.00 | 3.00 | 6.60 | 5.60 | 3.70 | 2.90 | 8.90 | **2.60** | 5.60 |
| Air | 7.10 | 7.10 | 5.00 | 3.90 | 5.40 | 4.50 | 4.80 | 9.10 | **2.50** | 5.60 |
| Boiler | 9.65 | 7.55 | 5.50 | 4.10 | 7.30 | **2.00** | 3.55 | 6.20 | 3.95 | 5.20 |

---

## Figure 2 — Three Foundational Generative Models for TSG

* **Source Files:** `figures/generation-gan.drawio.pdf` (a), `figures/generation-vae.drawio.pdf` (b), `figures/generation-flow.drawio.pdf` (c) (PDF p. 4; `\label{fig:model}`, referenced in §3.1).
* **Caption (Verbatim):** *"Three foundational generative models in popular TSG methods (solid arrow: training, dashed arrow: generation)."*
* **Content & Scientific Claim:**
  * **(a) GAN-based models:** During training (solid arrows), random noise `z ~ N(μ, σ)` enters Generator `G(z)` to produce `T^{recon}`, which alongside real `T^{tr}` enters Discriminator `D(s)` to classify *"Real or Synthetic?"*. During generation (dashed arrows), `z ~ N(μ, σ) -> G(z) -> T^{gen}`.
  * **(b) VAE-based models:** During training, `T^{tr} -> Encoder q_θ(z | s) -> z -> Decoder p_θ(ŝ | z) -> T^{recon}`. During generation, `z ~ N(μ, σ) -> Decoder -> T^{gen}`.
  * **(c) Flow-based models:** During training, `T^{tr} -> Flow f(s) -> z -> Inverse f^{-1}(z) -> T^{recon}`. During generation, `z ~ N(μ, σ) -> Inverse f^{-1}(z) -> T^{gen}`.
  * *(Note: Diffusion / score-based / bridge models are not depicted among the three foundational diagrams.)*

---

## Figure 3 — Overall Architecture of TSGBench

* **Source File:** `figures/generation-benchmark-3.drawio.pdf` (PDF p. 6; `\label{fig:tsg-bench}`, referenced in §4).
* **Caption (Verbatim):** *"Overall architecture of TSGBench."*
* **Visual Structure (Left $\to$ Right):**
  1. **Data Preprocessing:** Transforms an `(L, N)` multivariate time series into `R` windowed sub-matrices of shape `(l, N)`.
  2. **Time Series Generation (Source Domain) & Generalization Test (Target Domain):**
     * *Source Domain box:* Shows `T_s^{te}` (smaller left block) and `T_s^{tr}` (larger right block) in yellow ("Historical Time Series"), with `T_s^{gen}` (orange dashed, "Generated Time Series") positioned directly below `T_s^{tr}`.
     * *Target Domain box:* Shows `T_t^{his}` (small yellow block), `T_t^{gen}` (orange dashed), and `T_t^{gt}` (pink dashed, "Ground Truth") directly below `T_t^{gen}`.
  3. **Time Series Generation Evaluation Measures (5 Categories, 12 Measures):**
     * *Model-based:* `DS`, `PS`, `C-FID`
     * *Feature-based:* `MDD`, `ACD`, `SD`, `KD`
     * *Distance-based:* `ED`, `DTW`
     * *Training Efficiency:* `Training Time`
     * *Visualization:* `t-SNE`, `Distr. Plot`

---

## Figure 4 — Summary of Evaluations in Popular TSG Methods

* **Source File:** `figures/eval_heatmap.pdf` (PDF p. 6; `\label{fig:eval_heatmap}`, referenced in §2.2 and §4.2).
* **Caption (Verbatim):** *"Summary of evaluations in popular TSG methods."*
* **Axes & Encoding:**
  * **Y-axis (31 rows):** The exact 31 TSG methods from Table 2 (note minor label typo row 9: `Quant GAN [82]` vs. `Quant GANs` in Table 2).
  * **X-axis (8 columns across 4 orange-separated groups):** *Model-based* (`DS`, `PS`, `C-FID`), *Feature-based* (`MDD`, `ACD`), *Efficiency* (`Time`), *Visualization* (`t-SNE`, `Distr. Plot`). *(Notice `SD`, `KD`, `ED`, and `DTW` are absent from this literature heatmap.)*
  * **Cell fill:** Blue = metric used in the corresponding paper; light gray = not used.
* **Paper Scientific Claim (§2.2, §4.2):** Prior TSG studies rely heavily on `DS`, `PS`, and `t-SNE`, rarely report training time (`Time`) or feature-based distributional metrics consistently, and select inconsistent subsets of measures, motivating TSGBench's standardized 12-measure suite.
* **Complete Visually Read 31 × 8 Matrix `[Visually read from eval_heatmap.pdf]`:**

| # | Method | DS | PS | C-FID | MDD | ACD | Time | t-SNE | Distr. Plot |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | C-RNN-GAN [58] | — | — | — | — | — | — | — | — |
| 2 | RGAN [20] | ✓ | — | — | — | — | — | — | — |
| 3 | T-CGAN [68] | ✓ | — | — | — | — | — | — | — |
| 4 | WaveGAN [19] | — | — | ✓ | — | — | — | — | — |
| 5 | TimeGAN [87] | ✓ | ✓ | — | — | — | — | ✓ | — |
| 6 | TSGAN [76] | ✓ | — | ✓ | — | — | — | — | — |
| 7 | DoppelGANger [53] | — | ✓ | — | ✓ | ✓ | ✓ | — | ✓ |
| 8 | SigCWGAN [60] | — | ✓ | — | ✓ | ✓ | — | — | ✓ |
| 9 | Quant GAN [82] | — | — | — | ✓ | ✓ | — | — | ✓ |
| 10 | COT-GAN [85] | — | — | — | — | ✓ | — | — | — |
| 11 | Sig-WGAN [59] | — | — | — | ✓ | ✓ | ✓ | — | — |
| 12 | TimeGCI [35] | — | ✓ | — | — | ✓ | — | — | — |
| 13 | RTSGAN [66] | ✓ | ✓ | — | — | — | — | ✓ | — |
| 14 | PSA-GAN [37] | — | ✓ | ✓ | — | — | — | — | — |
| 15 | CEGEN [70] | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — |
| 16 | TTS-GAN [51] | — | — | — | — | — | — | ✓ | — |
| 17 | TsT-GAN [77] | ✓ | ✓ | — | — | — | — | ✓ | — |
| 18 | COSCI-GAN [74] | ✓ | — | — | ✓ | ✓ | ✓ | ✓ | ✓ |
| 19 | AEC-GAN [81] | — | ✓ | ✓ | — | ✓ | — | ✓ | — |
| 20 | TT-AAE [54] | ✓ | ✓ | ✓ | — | — | — | ✓ | — |
| 21 | TimeVAE [15] | ✓ | ✓ | — | — | — | ✓ | ✓ | — |
| 22 | CRVAE [50] | ✓ | ✓ | — | — | — | — | ✓ | — |
| 23 | TimeVQVAE [48] | — | — | ✓ | — | — | — | ✓ | — |
| 24 | Neural ODE [10] | — | ✓ | — | — | — | — | — | ✓ |
| 25 | ODE-RNN [73] | ✓ | — | — | — | — | — | ✓ | — |
| 26 | Neural SDE [42] | ✓ | ✓ | — | ✓ | — | — | — | ✓ |
| 27 | GT-GAN [38] | ✓ | ✓ | — | ✓ | — | ✓ | ✓ | ✓ |
| 28 | LS4 [89] | ✓ | ✓ | — | ✓ | — | ✓ | — | ✓ |
| 29 | CTFP [14] | — | — | — | — | — | — | — | — |
| 30 | Fourier Flow [2] | — | ✓ | — | ✓ | — | — | ✓ | ✓ |
| 31 | TSGM [52] | ✓ | ✓ | ✓ | — | — | — | ✓ | — |
| | **Total (/31)** | **16** | **18** | **8** | **10** | **9** | **6** | **14** | **9** |

---

## Figure 5 — Main Quantitative TSG Benchmarking (10 Methods × 10 Datasets × 10 Measures)

* **Source Files (Stacked Vertically into 10 Rows on PDF p. 9; `\label{fig:benchmarking}`, referenced in §6.1):**
  1. `figures/model_based_score_long.pdf` — Rows 1–3: `DS`, `PS`, `C-FID` (with vertical black error bars from 5 repeats)
  2. `figures/feature_based_score_long.pdf` — Rows 4–7: `MDD`, `ACD`, `SD`, `KD` (deterministic bars, no error bars)
  3. `figures/distance_based_score_long_new.pdf` — Rows 8–9: `ED`, `DTW` (deterministic bars, no error bars)
  4. `figures/time_new_long.pdf` — Row 10: `Time` (Training Time, no error bars)
* **Caption (Verbatim):** *"TSG benchmarking."*
* **Axes, Scales, Models, & Datasets:**
  * **X-axis (10 Dataset Groups, left $\to$ right):** `DLG`, `Stock`, `Stock Long`, `Exchange`, `Energy`, `Energy Long`, `EEG`, `HAPT`, `Air`, `Boiler`.
  * **Grouped Bars per Dataset (10 Methods, left $\to$ right):** `RGAN` (blue), `TimeGAN` (green), `RTSGAN` (purple), `COSCI-GAN` (orange), `AEC-GAN` (yellow), `TimeVAE` (brown), `TimeVQVAE` (gray), `GT-GAN` (pink), `LS4` (dark teal), `Fourier Flow` (magenta).
  * **Y-axis Scales (All Lower = Better, ↓):**
    * `DS`: linear `[0.00, 0.50]` (ticks `0.00, 0.25, 0.50`; ceiling `0.50`)
    * `PS`: linear `[0.00, 0.50]` (ticks `0.00, 0.25, 0.50`)
    * `C-FID`: log10 `[10^-3, 10^3]` (ticks `10^-3, 10^0, 10^3`)
    * `MDD`: linear `[0.0, 2.0]` (ticks `0.0, 1.0, 2.0`)
    * `ACD`: log10 `[10^-3, 10^1]` (ticks `10^-3, 10^-1, 10^1`)
    * `SD`: log10 `[10^-3, 10^3]` (ticks `10^-3, 10^0, 10^3`)
    * `KD`: log10 `[10^-3, 10^5]` (ticks `10^-3, 10^1, 10^5`)
    * `ED`: log10 `[10^-1, 10^1]` (ticks `10^-1, 10^0, 10^1`; bars exceeding `10^1` are visually clipped at `10^1`)
    * `DTW`: log10 `[10^0, 10^2]` (ticks `10^0, 10^1, 10^2`)
    * `Time`: log10 seconds `[1 s, 10^6 s]` with labeled horizontal gridlines at `1 min.`, `1 hour`, `1 day`.
* **Paper Text Claims (§6.1):**
  * *Model-based:* `TimeVQVAE`, `TimeVAE`, `RTSGAN`, and `COSCI-GAN` excel; `RGAN` and `TimeGAN` underperform; `LS4` obtains high DS/PS yet low C-FID; on `Energy` and `Energy Long` nearly all models hit `DS ≈ 0.5`; DS displays large error-bar SD; longer `l` slightly lowers PS while larger `N` increases DS and PS.
  * *Feature-based:* `Fourier Flow` leads in `ACD`; `COSCI-GAN` leads in `MDD` and `SD`; rankings correlate strongly across MDD/ACD/SD/KD within each dataset; feature-based scores tend to improve when `N > 10`.
  * *Distance-based:* VAE-based methods (`TimeVAE`, `LS4`, `TimeVQVAE`) excel on `ED` and `DTW`; distances grow with `l` and shrink as `N` grows.
  * *Training Efficiency:* `TimeVAE` and `LS4` are fastest; `TimeVQVAE` is slow due to STFT/tokenization/iterative decoding and fixed hyperparameters across large `R`; GANs are generally slow — specifically *"GT-GAN takes training time of more than 1 day on all datasets except Stock, DLG, and Exchange."*
* **Complete Extracted Bar Values `[Vector-extracted from local figure PDFs, visually verified]`:**
  *(Note: These values are decoded from the exact vector rectangles and error-bar segments in the four local figure PDFs — NOT printed as a table in the paper. `+` marks bars reaching/exceeding the plot's visual top axis ceiling; for `ED`, unclipped PDF rectangle heights are reported where RGAN exceeds `10^1`.)*

##### DS (↓, linear [0, 0.50]; `+` = bar reaches 0.50 ceiling)
| Dataset | RGAN | TimeGAN | RTSGAN | COSCI-GAN | AEC-GAN | TimeVAE | TimeVQVAE | GT-GAN | LS4 | Fourier Flow |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLG | 0.500+ | 0.406±0.032 | 0.462±0.022 | 0.470±0.014 | 0.476±0.021 | 0.424±0.032 | 0.270±0.037 | 0.464±0.029 | 0.500+ | 0.472±0.033 |
| Stock | 0.408±0.057 | 0.183±0.139 | 0.036±0.017 | 0.408±0.072 | 0.366±0.064 | 0.142±0.075 | 0.115±0.079 | 0.190±0.018 | 0.499±0.001 | 0.371±0.068 |
| Stock Long | 0.381±0.111 | 0.230±0.126 | 0.203±0.082 | 0.358±0.095 | 0.217±0.148 | 0.149±0.135 | 0.231±0.050 | 0.246±0.015 | 0.496±0.005 | 0.283±0.043 |
| Exchange | 0.500+ | 0.151±0.093 | 0.183±0.079 | 0.371±0.086 | 0.300±0.027 | 0.045±0.021 | 0.496±0.006 | 0.281±0.083 | 0.500±0.000+ | 0.268±0.109 |
| Energy | 0.500+ | 0.496±0.002 | 0.492±0.002 | 0.496±0.005 | 0.498±0.002 | 0.500±0.000+ | 0.359±0.031 | 0.496±0.004 | 0.500±0.000+ | 0.498±0.002 |
| Energy Long | 0.500+ | 0.497±0.002 | 0.500±0.000+ | 0.500±0.001 | 0.500+ | 0.500±0.000+ | 0.461±0.006 | 0.500±0.000+ | 0.500+ | 0.500±0.000 |
| EEG | 0.500±0.001+ | 0.500±0.000 | 0.319±0.091 | 0.454±0.030 | 0.498±0.001 | 0.463±0.038 | 0.230±0.111 | 0.370±0.140 | 0.500±0.000+ | 0.278±0.150 |
| HAPT | 0.482±0.037 | 0.490±0.013 | 0.219±0.100 | 0.444±0.055 | 0.469±0.059 | 0.410±0.046 | 0.332±0.053 | 0.457±0.042 | 0.172±0.025 | 0.396±0.213 |
| Air | 0.481±0.024 | 0.426±0.063 | 0.330±0.019 | 0.238±0.118 | 0.318±0.069 | 0.424±0.031 | 0.268±0.083 | 0.424±0.096 | 0.257±0.057 | 0.358±0.085 |
| Boiler | 0.500+ | 0.423±0.082 | 0.461±0.018 | 0.304±0.085 | 0.497±0.002 | 0.379±0.017 | 0.304±0.095 | 0.488±0.011 | 0.369±0.071 | 0.383±0.094 |

##### PS (↓, linear [0, 0.50])
| Dataset | RGAN | TimeGAN | RTSGAN | COSCI-GAN | AEC-GAN | TimeVAE | TimeVQVAE | GT-GAN | LS4 | Fourier Flow |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLG | 0.389±0.000 | 0.138±0.006 | 0.158±0.006 | 0.230±0.010 | 0.133±0.003 | 0.138±0.004 | 0.087±0.003 | 0.155±0.003 | 0.287±0.022 | 0.246±0.017 |
| Stock | 0.045±0.001 | 0.039±0.000 | 0.038±0.000 | 0.044±0.001 | 0.052±0.001 | 0.040±0.000 | 0.038±0.000 | 0.043±0.000 | 0.088±0.001 | 0.058±0.002 |
| Stock Long | 0.101±0.001 | 0.037±0.000 | 0.040±0.000 | 0.038±0.000 | 0.041±0.001 | 0.038±0.000 | 0.041±0.000 | 0.037±0.000 | 0.088±0.000 | 0.057±0.000 |
| Exchange | 0.262±0.014 | 0.110±0.006 | 0.062±0.005 | 0.052±0.005 | 0.075±0.006 | 0.045±0.003 | 0.143±0.013 | 0.093±0.007 | 0.223±0.032 | 0.253±0.001 |
| Energy | 0.413±0.042 | 0.328±0.001 | 0.297±0.004 | 0.258±0.000 | 0.259±0.001 | 0.277±0.001 | 0.251±0.000 | 0.340±0.005 | 0.493±0.008 | 0.251 |
| Energy Long | 0.438±0.034 | 0.328±0.003 | 0.355±0.003 | 0.254±0.001 | 0.259±0.001 | 0.285±0.000 | 0.251±0.000 | 0.299±0.008 | 0.489±0.008 | 0.251 |
| EEG | 0.138±0.020 | 0.055±0.005 | 0.034±0.001 | 0.038±0.001 | 0.068±0.005 | 0.034±0.002 | 0.029±0.000 | 0.063±0.003 | 0.165±0.047 | 0.090±0.001 |
| HAPT | 0.143±0.005 | 0.104±0.003 | 0.058±0.002 | 0.085±0.002 | 0.078±0.004 | 0.064±0.004 | 0.056±0.005 | 0.169±0.007 | 0.059±0.004 | 0.148±0.000 |
| Air | 0.105±0.008 | 0.063±0.002 | 0.049±0.001 | 0.051±0.001 | 0.052±0.002 | 0.048±0.000 | 0.047±0.001 | 0.068±0.002 | 0.047±0.001 | 0.088±0.000 |
| Boiler | 0.299±0.002 | 0.195±0.036 | 0.146±0.012 | 0.065±0.005 | 0.156±0.007 | 0.063±0.004 | 0.076±0.031 | 0.157±0.004 | 0.115±0.016 | 0.274±0.001 |

##### C-FID (↓, log10 [10^-3, 10^3])
| Dataset | RGAN | TimeGAN | RTSGAN | COSCI-GAN | AEC-GAN | TimeVAE | TimeVQVAE | GT-GAN | LS4 | Fourier Flow |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLG | 37.4 | 0.593 | 0.75 | 4.16 | 0.783 | 7.85 | 0.267 | 3.61 | 1.79 | 2.93 |
| Stock | 4.27 | 0.27 | 0.038 | 0.153 | 0.188 | 0.181 | 0.221 | 0.39 | 0.264 | 2.75 |
| Stock Long | 7.78 | 0.634 | 0.256 | 0.293 | 0.471 | 0.649 | 1.69 | 1.16 | 0.84 | 3.73 |
| Exchange | 14.1 | 1.09 | 1.37 | 0.268 | 0.529 | 0.149 | 9.54 | 1.75 | 0.603 | 5.92 |
| Energy | 167 | 0.778 | 3.12 | 0.186 | 1.06 | 1.84 | 0.331 | 1.15 | 2.57 | 1.69 |
| Energy Long | 512 | 6.03 | 5.2 | 0.596 | 7.05 | 3.23 | 0.491 | 11.7 | 6.57 | 3.76 |
| EEG | 13.6 | 2.73 | 1.4 | 0.432 | 2.91 | 1.93 | 0.532 | 4.15 | 1.38 | 2.75 |
| HAPT | 26.3 | 1.23 | 0.383 | 2.7 | 0.756 | 2.23 | 0.373 | 42.6 | 0.282 | 6.58 |
| Air | 11.6 | 3.37 | 4.3 | 0.995 | 2.08 | 2.79 | 1.53 | 20.4 | 1.25 | 2.25 |
| Boiler | 570 | 7.98 | 3.32 | 0.962 | 7.6 | 0.839 | 0.589 | 9.21 | 2.24 | 3.39 |

##### MDD (↓, linear [0, 2.0])
| Dataset | RGAN | TimeGAN | RTSGAN | COSCI-GAN | AEC-GAN | TimeVAE | TimeVQVAE | GT-GAN | LS4 | Fourier Flow |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLG | 1.445 | 0.695 | 0.671 | 0.602 | 0.692 | 0.591 | 0.526 | 0.679 | 0.737 | 0.601 |
| Stock | 1.126 | 0.570 | 0.338 | 0.435 | 0.359 | 0.360 | 1.151 | 0.659 | 0.510 | 0.571 |
| Stock Long | 0.968 | 0.884 | 0.416 | 0.407 | 0.487 | 0.433 | 1.141 | 0.838 | 0.458 | 0.493 |
| Exchange | 1.082 | 0.896 | 0.429 | 0.418 | 0.565 | 0.252 | 1.831 | 0.534 | 0.441 | 0.517 |
| Energy | 1.533 | 0.354 | 0.843 | 0.309 | 0.504 | 0.382 | 0.282 | 0.367 | 0.469 | 0.347 |
| Energy Long | 1.296 | 0.498 | 0.486 | 0.309 | 0.726 | 0.435 | 0.248 | 0.289 | 0.739 | 0.356 |
| EEG | 0.943 | 0.409 | 0.336 | 0.314 | 0.636 | 0.375 | 0.254 | 0.397 | 0.365 | 0.317 |
| HAPT | 1.098 | 0.542 | 0.238 | 0.377 | 0.442 | 0.293 | 0.234 | 0.669 | 0.306 | 0.269 |
| Air | 1.215 | 0.309 | 0.303 | 0.258 | 0.358 | 0.427 | 0.318 | 0.771 | 0.293 | 0.238 |
| Boiler | 1.216 | 0.597 | 0.629 | 0.459 | 0.918 | 0.357 | 0.397 | 0.487 | 0.549 | 0.464 |

##### ACD (↓, log10 [10^-3, 10^1])
| Dataset | RGAN | TimeGAN | RTSGAN | COSCI-GAN | AEC-GAN | TimeVAE | TimeVQVAE | GT-GAN | LS4 | Fourier Flow |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLG | 1.53 | 0.17 | 0.111 | 0.505 | 0.175 | 0.401 | 0.0969 | 0.379 | 0.218 | 0.0973 |
| Stock | 0.0388 | 0.0859 | 0.0344 | 0.0433 | 0.0791 | 0.0885 | 0.0179 | 0.0897 | 0.0336 | 0.0115 |
| Stock Long | 0.419 | 0.0649 | 0.182 | 0.145 | 0.217 | 0.274 | 0.15 | 0.26 | 0.15 | 0.0256 |
| Exchange | 0.95 | 0.0644 | 0.277 | 0.0215 | 0.0483 | 0.0223 | 0.0498 | 0.0413 | 0.0467 | 0.0155 |
| Energy | 3.78 | 0.0843 | 0.109 | 0.0294 | 0.108 | 0.142 | 0.079 | 0.1 | 0.0864 | 0.0518 |
| Energy Long | 0.761 | 0.304 | 0.419 | 0.114 | 0.625 | 0.309 | 0.137 | 0.589 | 0.341 | 0.0618 |
| EEG | 0.864 | 0.155 | 0.0866 | 0.0509 | 0.125 | 0.166 | 0.0787 | 0.167 | 0.156 | 0.0414 |
| HAPT | 0.756 | 0.113 | 0.0867 | 0.312 | 0.18 | 0.276 | 0.131 | 0.887 | 0.194 | 0.176 |
| Air | 2.6 | 0.679 | 1.25 | 0.563 | 0.788 | 1.22 | 0.866 | 2.41 | 0.675 | 0.162 |
| Boiler | 6.77 | 1.77 | 0.629 | 0.563 | 0.928 | 0.544 | 0.459 | 1.67 | 0.502 | 0.77 |

##### SD (↓, log10 [10^-3, 10^3])
| Dataset | RGAN | TimeGAN | RTSGAN | COSCI-GAN | AEC-GAN | TimeVAE | TimeVQVAE | GT-GAN | LS4 | Fourier Flow |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLG | 3.02 | 0.103 | 0.385 | 0.157 | 0.301 | 0.343 | 0.183 | 0.159 | 0.152 | 0.136 |
| Stock | 2.17 | 0.703 | 0.187 | 0.273 | 0.397 | 0.514 | 0.0697 | 0.525 | 0.285 | 0.426 |
| Stock Long | 0.955 | 0.599 | 0.259 | 0.25 | 0.43 | 0.519 | 0.417 | 0.852 | 0.0871 | 0.259 |
| Exchange | 1.16 | 0.278 | 0.102 | 0.167 | 0.169 | 0.0501 | 0.82 | 0.448 | 0.414 | 0.274 |
| Energy | 0.863 | 0.23 | 0.423 | 0.0813 | 0.361 | 0.165 | 0.159 | 0.322 | 0.276 | 0.647 |
| Energy Long | 17.1 | 0.446 | 0.23 | 0.115 | 0.466 | 0.232 | 0.0659 | 0.227 | 0.742 | 0.422 |
| EEG | 2.09 | 0.691 | 0.387 | 0.205 | 0.549 | 0.302 | 0.167 | 1.11 | 0.518 | 0.558 |
| HAPT | 1.18 | 0.2 | 0.0439 | 0.212 | 0.142 | 0.0528 | 0.0725 | 0.776 | 0.0364 | 0.247 |
| Air | 0.999 | 0.97 | 0.363 | 0.602 | 1.2 | 0.542 | 0.624 | 1.66 | 0.381 | 1.1 |
| Boiler | 17.6 | 15 | 13.7 | 14.2 | 14.4 | 13.5 | 13.6 | 2.9 | 13.7 | 14.1 |

##### KD (↓, log10 [10^-3, 10^5])
| Dataset | RGAN | TimeGAN | RTSGAN | COSCI-GAN | AEC-GAN | TimeVAE | TimeVQVAE | GT-GAN | LS4 | Fourier Flow |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLG | 10 | 0.274 | 0.457 | 1.34 | 0.174 | 1.51 | 0.0755 | 0.299 | 0.148 | 1.1 |
| Stock | 8.9 | 3.24 | 1.06 | 1.99 | 2.55 | 3.31 | 0.591 | 0.943 | 1.27 | 1.77 |
| Stock Long | 4.44 | 3.26 | 1.52 | 1.79 | 2.3 | 3.59 | 1.07 | 3.5 | 0.755 | 2.6 |
| Exchange | 4.73 | 0.77 | 0.259 | 0.56 | 0.184 | 0.0726 | 1.62 | 1.46 | 0.772 | 1.06 |
| Energy | 2.03 | 1.02 | 0.936 | 0.704 | 1.04 | 0.702 | 0.516 | 3.02 | 1.05 | 3.38 |
| Energy Long | 605 | 1.21 | 1.01 | 0.622 | 1.11 | 0.864 | 0.238 | 1.25 | 8.24 | 1.02 |
| EEG | 9.75 | 3.09 | 1 | 0.863 | 2.9 | 1.3 | 0.504 | 2.61 | 1.84 | 2.85 |
| HAPT | 0.955 | 1.14 | 0.186 | 0.652 | 0.189 | 0.178 | 0.183 | 1.29 | 0.143 | 0.572 |
| Air | 4.32 | 7.19 | 3.22 | 3.53 | 6.46 | 3.89 | 4.46 | 8.58 | 3.47 | 5.49 |
| Boiler | 2.51e+03 | 2.51e+03 | 2.5e+03 | 2.5e+03 | 2.5e+03 | 2.5e+03 | 2.5e+03 | 858 | 2.5e+03 | 2.46e+03 |

##### ED (↓, log10 [10^-1, 10^1]; `+` = exceeds 10^1 visual cap, unclipped PDF height shown)
| Dataset | RGAN | TimeGAN | RTSGAN | COSCI-GAN | AEC-GAN | TimeVAE | TimeVQVAE | GT-GAN | LS4 | Fourier Flow |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLG | 3.7 | 1.2 | 1.11 | 1.52 | 1.11 | 1.49 | 1.15 | 1.23 | 1.06 | 1.17 |
| Stock | 1.77 | 1.22 | 1.17 | 1.2 | 1.2 | 1.13 | 1.14 | 1.24 | 1.13 | 1.08 |
| Stock Long | 2.83 | 2.72 | 2.74 | 2.75 | 2.84 | 2.56 | 2.54 | 2.79 | 2.43 | 2.61 |
| Exchange | 2.76 | 2.89 | 3.09 | 2.89 | 2.92 | 2.78 | 2.27 | 2.7 | 2.67 | 2.86 |
| Energy | 4.52 | 1.05 | 0.828 | 1.05 | 1.06 | 0.958 | 1.02 | 1.05 | 1 | 1.07 |
| Energy Long | 13.1+ | 2.52 | 2.55 | 2.51 | 2.83 | 2.24 | 2.45 | 2.48 | 2.47 | 2.56 |
| EEG | 2.31 | 2.01 | 1.94 | 1.98 | 1.78 | 1.68 | 1.86 | 1.98 | 1.69 | 2.07 |
| HAPT | 3.22 | 2.74 | 2.71 | 3.01 | 2.69 | 2.47 | 2.62 | 2.67 | 2.66 | 2.66 |
| Air | 1.67 | 1.91 | 1.76 | 1.91 | 1.67 | 1.63 | 1.69 | 1.87 | 1.67 | 1.89 |
| Boiler | 15.1+ | 2.68 | 2.4 | 2.43 | 2.87 | 2.32 | 2.55 | 2.56 | 2.44 | 2.44 |

##### DTW (↓, log10 [10^0, 10^2])
| Dataset | RGAN | TimeGAN | RTSGAN | COSCI-GAN | AEC-GAN | TimeVAE | TimeVQVAE | GT-GAN | LS4 | Fourier Flow |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLG | 17.4 | 4.27 | 3.59 | 6.17 | 3.69 | 6.43 | 3.87 | 4.69 | 3.55 | 5.34 |
| Stock | 4.58 | 3.13 | 3.04 | 3.07 | 3.1 | 2.92 | 2.94 | 3.19 | 2.92 | 3.15 |
| Stock Long | 7.15 | 6.9 | 6.99 | 6.96 | 7.26 | 6.58 | 6.47 | 7.15 | 6.18 | 7.76 |
| Exchange | 8.47 | 9.15 | 9.65 | 9.15 | 9.21 | 8.88 | 7.08 | 8.83 | 8.5 | 9.6 |
| Energy | 24.1 | 6.4 | 5.15 | 6.46 | 6.31 | 6.02 | 6.32 | 6.59 | 6.19 | 6.92 |
| Energy Long | 75.1 | 14.9 | 15.1 | 14.6 | 16 | 13.2 | 14.1 | 15.2 | 14.3 | 15.6 |
| EEG | 9.07 | 7.46 | 7.62 | 7.61 | 6.74 | 6.54 | 6.96 | 8.2 | 6.54 | 8.54 |
| HAPT | 7.29 | 3.92 | 3.35 | 5.76 | 3.7 | 3.41 | 3.36 | 6.71 | 3.33 | 5.53 |
| Air | 3.44 | 3.96 | 3.98 | 4.11 | 3.57 | 3.63 | 3.57 | 5.05 | 3.52 | 4.44 |
| Boiler | 51 | 9.98 | 8.96 | 9.21 | 10.3 | 8.53 | 9 | 10.2 | 8.2 | 9.98 |

##### Training Time (↓, log10 seconds; reference lines at 1 min, 1 hour, 1 day)
| Dataset | RGAN | TimeGAN | RTSGAN | COSCI-GAN | AEC-GAN | TimeVAE | TimeVQVAE | GT-GAN | LS4 | Fourier Flow |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLG | 12.4m | 2.0h | 31.7m | 6.6m | 48.6m | 17s | 42.6m | 18.6h | 5.6m | 14.1m |
| Stock | 3.2h | 3.0h | 56.8m | 22.6m | 52.2m | 45s | 5.8h | 9.1h | 22.2m | 13.4m |
| Stock Long | 6.9h | 13.4h | 3.4h | 21.2m | 2.4h | 1.6m | 7.4h | 1.4d | 35.9m | 13.9m |
| Exchange | 6.4h | 13.8h | 6.1h | 59.0m | 2.4h | 3.0m | 12.8h | 17.2h | 1.1h | 1.3h |
| Energy | 5.1h | 3.0h | 7.0h | 12.3h | 53.9m | 11.0m | 1.3d | 4.5d | 1.7h | 5.7h |
| Energy Long | 4.1h | 14.2h | 21.8h | 12.1h | 2.5h | 32.8m | 1.8d | 1.2d | 3.0h | 6.1h |
| EEG | 7.5h | 13.1h | 12.1h | 3.4h | 2.5h | 11.7m | 1.0d | 1.4d | 2.3h | 2.6h |
| HAPT | 5.4h | 13.6h | 2.2h | 10.4m | 2.4h | 1.0m | 3.2h | 1.4d | 16.9m | 19.5m |
| Air | 10.9h | 17.7h | 7.2h | 53.7m | 2.7h | 9.6m | 12.0h | 1.6d | 2.0h | 53.5m |
| Boiler | 1.4d | 20.3h | 2.9d | 15.7h | 2.8h | 1.3h | 2.9d | 2.0d | 21.7h | 12.5h |

* **Notable Visual / Vector-Verified Anomalies in Figure 5:**
  * On `Boiler`, 9 of 10 methods produce `SD ≈ 13.5–17.6` and `KD ≈ 2,460–2,510` (only `GT-GAN` is lower at `SD = 2.9`, `KD = 858`), indicating extreme skewness/kurtosis spikes in `Boiler` data that nearly all generators smooth away.
  * On `Exchange`, `TimeVQVAE` suffers a striking outlier failure (`DS = 0.496`, `C-FID = 9.54`, `MDD = 1.831`) despite leading overall across datasets (visually confirmed in Figure 6, where `TimeVQVAE` collapses to a narrow spike on `Exchange`!).

---

## Figure 6 — Qualitative Visualization (t-SNE & Distribution Plot)

* **Source File:** `figures/visualization_tsne_with_dist_with_label_changefont_NEW.png` (PDF p. 10; `\label{fig:vis_all}`, referenced in §6.1).
* **Caption (Verbatim):** *"Visualization for TSG benchmarking by t-SNE and Distribution Plot (blue as T^{tr}, orange as T^{gen})."*
* **Layout & Encoding:**
  * **10 rows (Methods, top $\to$ bottom):** `RGAN`, `TimeGAN`, `RTSGAN`, `COSCI-GAN`, `AEC-GAN`, `TimeVAE`, `TimeVQVAE`, `GT-GAN`, `LS4`, `Fourier Flow`.
  * **10 columns (Datasets, left $\to$ right):** `DLG`, `Stock`, `Stock Long`, `Exchange`, `Energy`, `Energy Long`, `EEG`, `HAPT`, `Air`, `Boiler`.
  * **Each cell contains two side-by-side panels:** Left = 2D t-SNE scatter plot (`blue` = `T^{tr}`, `orange` = `T^{gen}`, axis ticks omitted); Right = 1D KDE Distribution Plot (`x ∈ [0.0, 1.0]`, `blue solid` = `T^{tr}`, `orange dashed` = `T^{gen}`).
* **Paper Text Claims (§6.1):**
  * VAE-based methods (`TimeVAE`, `TimeVQVAE`, `LS4`), `COSCI-GAN`, and `RTSGAN` closely overlap `T^{tr}` in both t-SNE and Distribution Plots.
  * `DLG` is bimodal, challenging `COSCI-GAN`; `Exchange` has a multifaceted multi-peak density well captured by `TimeVAE` and `LS4`.
  * `RGAN` and `GT-GAN` fail under dramatic distribution shifts (e.g., `Stock` vs. `HAPT`).
  * `RGAN` on `Energy` matches the 1D density curve closely yet exhibits complete separation in t-SNE (two disjoint clusters), demonstrating why 1D marginal plots alone miss structural divergence.
  * `TimeGAN` partially overlaps `T^{tr}` but generates extraneous noise/peaks.
* **Visually Verified Observations (`visualization_tsne_with_dist_with_label_changefont_NEW.png`):**
  * **`RGAN` (Row 1):** Disjoint blue/orange t-SNE clusters on `DLG`, `Exchange`, `Energy`, `Energy Long`, `EEG`, `HAPT`, `Air`, `Boiler`; severely shifted 1D distributions on `DLG`, `Air`, `Boiler`.
  * **`TimeVQVAE` (Row 7):** Strong overlap on `DLG`, `Energy`, `Energy Long`, `EEG`, `HAPT`, `Air`, `Boiler`, but visible mode collapse / narrow sharp orange KDE spike (and disjoint t-SNE blobs) on `Stock`, `Stock Long`, and especially `Exchange` (matching its high MDD `1.831` and C-FID `9.54` in Figure 5!).
  * **`TimeVAE` (Row 6) & `RTSGAN` (Row 3) & `LS4` (Row 9):** Most consistent blue/orange overlap across both t-SNE manifolds and 1D densities across all 10 datasets.
  * **`AEC-GAN` (Row 5):** Partial t-SNE mode dropping on `Energy Long`, `EEG`, `Boiler`.
  * **`GT-GAN` (Row 8):** Severe manifold distortion on `HAPT`, `Air`, `Boiler` (orange curves fail to match concentric rings of `HAPT` and cluster shapes of `Air`/`Boiler`).
  * **Key Methodological Detail Confirmed by Caption:** The caption explicitly labels the real data plotted as **`T^{tr}`** (training split), not `T^{te}`!

---

## Figure 7 — Domain Adaptation (DA) Generalization Test

* **Source Files (PDF p. 11; `\label{fig:da}`, referenced in §6.2):**
  * Legend: `figures/da_legend.pdf`
  * (a) `figures/da_hapt_new_changefont.pdf` — *HAPT (Source: User 14)*; 5 target domains: Users `0, 23, 18, 52, 20`
  * (b) `figures/da_air_new_changefont.pdf` — *Air (Source: Tianjin, TJ)*; 3 target domains: Cities `BJ, GZ, SZ`
  * (c) `figures/da_boiler_new_changefont.pdf` — *Boiler (Source: Boiler 1)*; 2 target domains: Boilers `2, 3`
* **Caption (Verbatim):** *"Generalization test: single DA, cross DA, and reference DA (left to right in each subfigure)."*
* **Axes, Plotted Models, & Scales:**
  * **Plotted Methods (5, left $\to$ right in each target group):** `TimeGAN` (green, baseline), `RTSGAN` (purple), `COSCI-GAN` (orange), `TimeVAE` (brown), `LS4` (dark teal).
  * **X-axis Partitioning:** Each subfigure is divided into 3 sections by vertical gray dashed lines: **Single DA** (left), **Cross DA** (middle), **Reference DA** (right), repeating the target-domain labels in each section.
  * **Y-axis Rows (9 quantitative measures, all ↓; Training Time omitted):**
    * `DS` (linear `[0.0, 0.5]`, with error bars), `PS` (linear `[0.0, 0.5]`, with error bars), `C-FID` (log10 `[10^-1, 10^3]`, with error bars), `MDD` (linear `[0.0, 2.0]`), `ACD` (log10 `[10^-3, 10^1]`), `SD` (log10 `[10^-3, 10^1]`), `KD` (log10 `[10^-2, 10^4]`), `ED` (linear `[0, 10]`), `DTW` (linear `[0, 20]`). *(Note: Unlike Figure 5, ED and DTW are plotted on linear y-scales here.)*
* **Paper Text Claims (§6.2):**
  * `TimeGAN` shows almost flat/poor performance across Single, Cross, and Reference DA, indicating poor generalization.
  * `DS` and `PS` exhibit large error-bar SDs whenever scores are not saturated at `0.5`.
  * On `HAPT`, `TimeVAE` and `COSCI-GAN` perform better in Cross DA than in Reference DA (not treating small `T_t^{his}` as noise), whereas `RTSGAN` and `LS4` excel in Single DA (and visually also perform very strongly in Reference DA!).
  * For `HAPT` Target `User 20`, the text claims *"TimeVAE's performance in reference DA matches the level achieved in cross DA."*
  * On `Air` and `Boiler` (larger `R` and `N`), Reference DA becomes more competitive with Cross DA because larger target sample sizes allow better convergence.
  * On `Boiler`, `SD`, `KD`, and `DTW` show inconsistent DA behavior compared to `HAPT` and `Air`, attributed to `Boiler` lacking periodic trends.
* **Quantitative Regime-Mean Summary `[Vector-extracted from local figure PDFs, visually verified]`:**

#### Figure 7(a) HAPT — Mean Across 5 Target Users (`0, 23, 18, 52, 20`)
| Metric (↓) | Regime | TimeGAN | RTSGAN | COSCI-GAN | TimeVAE | LS4 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| DS | Single DA | 0.498 | 0.489 | 0.498 | 0.498 | 0.498 |
| DS | Cross DA | 0.480 | 0.459 | 0.497 | 0.486 | 0.453 |
| DS | Ref DA | 0.475 | 0.294 | 0.478 | 0.484 | 0.247 |
| PS | Single DA | 0.143 | 0.154 | 0.135 | 0.164 | 0.161 |
| PS | Cross DA | 0.149 | 0.108 | 0.128 | 0.108 | 0.101 |
| PS | Ref DA | 0.171 | 0.065 | 0.106 | 0.150 | 0.055 |
| C-FID | Single DA | 41.3 | 5.37 | 5.47 | 7.74 | 5.47 |
| C-FID | Cross DA | 41.2 | 4.72 | 5.22 | 8.84 | 4.60 |
| C-FID | Ref DA | 42.0 | 0.684 | 3.92 | **802** | 1.08 |
| MDD | Single DA | 1.921 | 0.577 | 0.575 | 0.585 | 0.600 |
| MDD | Cross DA | 1.927 | 0.534 | 0.555 | 0.510 | 0.510 |
| MDD | Ref DA | 1.928 | 0.405 | 0.538 | 0.612 | 0.395 |
| ACD | Single DA | 0.876 | 0.348 | 0.493 | 0.361 | 0.377 |
| ACD | Cross DA | 0.876 | 0.324 | 0.468 | 0.336 | 0.318 |
| ACD | Ref DA | 0.876 | 0.161 | 0.472 | 0.814 | 0.272 |
| SD | Single DA | 2.01 | 0.417 | 0.503 | 0.429 | 0.425 |
| SD | Cross DA | 2.50 | 0.394 | 0.470 | 0.454 | 0.385 |
| SD | Ref DA | 2.92 | 0.0875 | 0.406 | 0.975 | 0.0659 |
| KD | Single DA | 4.76 | 0.721 | 0.549 | 0.630 | 0.669 |
| KD | Cross DA | 6.07 | 0.733 | 0.553 | 0.986 | 0.613 |
| KD | Ref DA | 8.20 | 0.308 | 0.834 | 1.49 | 0.192 |
| ED | Single DA | 2.14 | 2.84 | 3.14 | 2.65 | 2.83 |
| ED | Cross DA | 2.28 | 2.82 | 3.12 | 2.71 | 2.76 |
| ED | Ref DA | 2.32 | 2.51 | 3.02 | **5.21** | 2.49 |
| DTW | Single DA | 5.32 | 5.22 | 6.51 | 5.06 | 5.22 |
| DTW | Cross DA | 5.52 | 5.06 | 6.44 | 5.14 | 4.96 |
| DTW | Ref DA | 5.65 | 3.04 | 6.24 | **14.1** | 3.29 |

* **Visual Cross-Check Note on HAPT User 20 (§6.2 Text vs. Plotted Bars):** While §6.2 states that for User 20 *"TimeVAE's performance in reference DA matches the level achieved in cross DA"*, inspecting User 20's brown bars in `da_hapt_new_changefont.pdf` shows this holds only for `DS` (`0.466` vs. `0.493`), `PS` (`0.097` vs. `0.116`), and `MDD` (`0.540` vs. `0.708`), whereas Reference DA degrades sharply on `C-FID` (`1,060` vs. `15.7`), `ACD` (`0.848` vs. `0.587`), `SD` (`1.13` vs. `0.632`), `KD` (`1.59` vs. `0.780`), `ED` (`5.35` vs. `2.71`), and `DTW` (`13.7` vs. `5.88`).

#### Figure 7(b) Air — Mean Across 3 Target Cities (`BJ, GZ, SZ`)
| Metric (↓) | Regime | TimeGAN | RTSGAN | COSCI-GAN | TimeVAE | LS4 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| DS | Single / Cross / Ref | 0.499 / 0.500 / 0.496 | 0.431 / 0.396 / 0.430 | 0.441 / 0.413 / 0.456 | 0.447 / 0.428 / 0.317 | 0.437 / 0.392 / 0.317 |
| PS | Single / Cross / Ref | 0.287 / 0.272 / 0.299 | 0.059 / 0.061 / 0.057 | 0.065 / 0.058 / 0.056 | 0.068 / 0.056 / 0.046 | 0.065 / 0.056 / 0.047 |
| C-FID | Single / Cross / Ref | 47.4 / 52.2 / 45.2 | 10.3 / 9.55 / 8.74 | 8.26 / 7.58 / 2.56 | 11.3 / 10.5 / 2.50 | 9.54 / 6.73 / 3.78 |
| MDD | Single / Cross / Ref | 1.985 / 1.984 / 1.977 | 0.529 / 0.533 / 0.410 | 0.490 / 0.467 / 0.394 | 0.673 / 0.643 / 0.378 | 0.620 / 0.486 / 0.457 |
| ACD | Single / Cross / Ref | 2.24 / 2.24 / 2.24 | 1.10 / 1.08 / 1.42 | 1.10 / 0.985 / 1.04 | 1.13 / 1.10 / 0.934 | 0.912 / 0.681 / 0.817 |
| SD | Single / Cross / Ref | 2.79 / 2.80 / 2.54 | 0.388 / 0.404 / 0.452 | 0.409 / 0.419 / 0.570 | 0.389 / 0.402 / 0.524 | 0.378 / 0.383 / 0.554 |
| KD | Single / Cross / Ref | 5.46 / 4.98 / 4.28 | 2.67 / 2.23 / 2.67 | 1.91 / 2.44 / 2.39 | 1.96 / 2.30 / 2.46 | 2.06 / 2.31 / 2.65 |
| ED | Single / Cross / Ref | 4.42 / 4.39 / 4.07 | 2.11 / 2.11 / 2.10 | 2.27 / 2.28 / 2.40 | 2.02 / 2.01 / 1.96 | 2.09 / 2.17 / 2.05 |
| DTW | Single / Cross / Ref | 11.2 / 11.2 / 10.2 | 4.91 / 4.81 / 4.93 | 5.06 / 5.04 / 5.12 | 4.71 / 4.64 / 4.12 | 4.66 / 4.76 / 4.32 |

#### Figure 7(c) Boiler — Mean Across 2 Target Boilers (`2, 3`)
| Metric (↓) | Regime | TimeGAN | RTSGAN | COSCI-GAN | TimeVAE | LS4 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| DS | Single / Cross / Ref | 0.500 / 0.499 / 0.500 | 0.500 / 0.483 / 0.428 | 0.500 / 0.500 / 0.370 | 0.500 / 0.465 / 0.398 | 0.499 / 0.452 / 0.379 |
| PS *(note: >0.5 clipped visually)* | Single / Cross / Ref | 0.432 / 0.430 / 0.422 | 0.605 / 0.042 / 0.024 | 0.579 / 0.597 / 0.043 | 0.585 / 0.051 / 0.030 | 0.412 / 0.034 / 0.147 |
| C-FID | Single / Cross / Ref | 31.1 / 28.6 / 29.2 | 10.1 / 10.8 / 2.02 | 8.72 / 8.23 / 1.61 | 9.13 / 8.18 / 0.613 | 8.00 / 7.63 / 9.83 |
| MDD | Single / Cross / Ref | 1.896 / 1.967 / 1.975 | 0.971 / 0.965 / 0.492 | 0.850 / 0.832 / 0.587 | 0.918 / 0.874 / 0.524 | 0.978 / 0.703 / 1.106 |
| ACD | Single / Cross / Ref | 2.39 / 2.39 / 2.39 | 1.40 / 1.21 / 0.526 | 1.50 / 1.48 / 0.881 | 1.31 / 1.06 / 0.325 | 1.25 / 1.08 / 1.21 |
| SD | Single / Cross / Ref | 4.61 / 4.05 / 3.80 | 2.41 / 2.29 / 0.634 | 2.45 / 1.29 / 2.07 | 2.13 / 1.13 / 0.985 | 2.27 / 2.22 / 1.83 |
| KD | Single / Cross / Ref | 98.3 / 94.6 / 94.9 | 89.7 / 91.2 / 34.2 | 93.5 / 392 / 89.3 | 88.3 / 14.4 / 65.7 | 89.0 / 471 / 64.8 |
| ED | Single / Cross / Ref | 4.03 / 4.06 / 4.19 | 3.91 / 3.74 / 3.05 | 3.90 / 3.91 / 2.80 | 3.89 / 3.79 / 2.75 | 4.00 / 3.94 / 2.68 |
| DTW | Single / Cross / Ref | 14.7 / 14.6 / 14.9 | 15.1 / 13.9 / 10.9 | 15.0 / 15.1 / 10.4 | 14.7 / 14.3 / 9.86 | 14.3 / 15.0 / 9.51 |

---

## Figure 8 — Critical Difference Diagram of TSG Methods

* **Source File:** `figures/critical_difference_diagram_new.pdf` (PDF p. 12; `\label{fig:cd}`, referenced in §6.4).
* **Caption (Verbatim):** *"Critical difference diagram of TSG methods."*
* **Axes & Statistical Test (§6.4):**
  * Horizontal rank axis from **`10` (left, worst)** to **`1` (right, best)**.
  * Computed via **Friedman test [24]** + **Conover's post-hoc multiple-comparison test [12, 78]** (`scikit-posthocs` [78]) across the 10 methods (rank aggregated across 10 quantitative measures × 10 datasets = 100 evaluations, including Training Time; significance threshold `α` not stated in paper text).
* **Exact Printed Values on Figure `[Printed text directly read from critical_difference_diagram_new.pdf]`:**

| Overall Rank | Method | Printed Average Rank | Tier (Paper §6.4) | Horizontal Equivalence Clique(s) *(Verified Visually & by Vector Bar Endpoints)* |
| :---: | :--- | :---: | :---: | :--- |
| 1 | **TimeVQVAE** | `3.73` | Tier 1 | Clique A: `{TimeVQVAE, TimeVAE, COSCI-GAN, LS4}` |
| 2 | **TimeVAE** | `3.83` | Tier 1 | Clique A & Clique B |
| 3 | **COSCI-GAN** | `4.42` | Tier 1 | Clique A & Clique B |
| 4 | **LS4** | `4.53` | Tier 1 | Clique A & Clique B |
| 5 | **RTSGAN** | `4.61` | Tier 1 | Clique B: `{TimeVAE, COSCI-GAN, LS4, RTSGAN}` *(not joined to TimeVQVAE)* |
| 6 | **Fourier Flow** | `5.50` | Tier 2 | Clique C: `{Fourier Flow, AEC-GAN, TimeGAN}` |
| 7 | **AEC-GAN** | `5.97` | Tier 2 | Clique C |
| 8 | **TimeGAN** | `6.31` | Tier 2 | Clique C |
| 9 | **GT-GAN** | `7.25` | Tier 3 | Singleton (no horizontal bar) |
| 10 | **RGAN** | `8.87` | Tier 4 | Singleton (no horizontal bar) |

* **Scientific Claim (§6.4):** The 10 TSG methods separate into four statistically distinguishable tiers, with Tier 1 (`TimeVQVAE`, `TimeVAE`, `COSCI-GAN`, `LS4`, `RTSGAN`) significantly outperforming Tiers 2–4, while internal pairwise differences within Tier 1 (except `TimeVQVAE` vs. `RTSGAN`, which are not connected by a single crossbar) and within Tier 2 are not statistically significant.
