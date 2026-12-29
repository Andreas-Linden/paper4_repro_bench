# Figures Inventory — Paper #27: SSSD (`arXiv:2208.09399v3`)

**Source:** Local arXiv `2208.09399v3.pdf` (36 pages, 13 compiled figures) and `tex_src/figures/` (73 PDF files total: 56 compiled into `main.tex` / `2208.09399v3.pdf`, 17 unused).  
**Epistemic boundary:** All captions, text claims, and visual plot-read observations are extracted strictly from local arXiv files (`2208.09399v3.pdf`, `tex_src/main.tex`, and `tex_src/figures/**/*.pdf`). Every compiled figure panel (56/56) was directly inspected via `read_file`. No GitHub repository or external web source was consulted.

---

## Summary Table of All 13 Compiled Figures (56 PDF Panels)

| Compiled Figure | PDF Page | LaTeX Label | Included Files (`tex_src/figures/`) | Panel Count | Type |
| :---: | :---: | :--- | :--- | :---: | :--- |
| **Figure 1** | p. 2 | `fig: missing data imputation scenarios.` | `rmg.pdf`, `nrmg.pdf`, `bmg.pdf`, `foreg.pdf` | 4 | Color-scheme & missingness-scenario overview (RM, RBM, BM, TF on 2-channel ECG) |
| **Figure 2** | p. 5 | `fig: architecture.` | `sssd_drawio_02_01_2023.pdf` | 1 | Model architecture schematic (`SSSD^S4`) |
| **Figure 3** | p. 8 | `fig:4plotsecgmaintext` | `figures_tmlr/fig3_{csdi,csdis4,repaint,diffwave2,sssdsa,sssds4}.pdf` | 6 | Qualitative PTB-XL BM imputation comparison (lead V5, healthy patient) |
| **Figure 4** | p. 11 | `fig:4plotsecgmaintextfore` | `figures_tmlr/fig4_{csdi,csdis4,sssdsa,sssds4}.pdf` | 4 | Qualitative PTB-XL TF comparison (lead V1, CLBBB patient) |
| **Figure 5** | p. 20 | `fig:4plots repaintuncond` | `figures_tmlr/uncond{1,2,3,4}.pdf` | 4 | Qualitative PTB-XL BM unconditional-training (`RePaint`, setting D) across 4 leads |
| **Figure 6** | p. 33 | `fig: app_ptb_rm` | `figures_tmlr/fig5_{csdi,csdis4,sssdsa,sssds4}.pdf` | 4 | Appendix qualitative PTB-XL 50% RM comparison (lead V3, AMI patient) |
| **Figure 7** | p. 33 | `fig: app_ptb_mnr` | `figures_tmlr/fig6_{csdi,csdis4,sssdsa,sssds4}.pdf` | 4 | Appendix qualitative PTB-XL 50% RBM comparison (lead V4, AVB patient) |
| **Figure 8** | p. 34 | `fig: app_ptb_bm` | `figures_tmlr/fig7_{csdi,csdis4,sssdsa,sssds4}.pdf` | 4 | Appendix qualitative PTB-XL 30% BM comparison (lead V2, healthy patient) |
| **Figure 9** | p. 34 | `fig: app_ptb_bm2` | `figures_tmlr/fig8_{csdi,csdis4,sssdsa,sssds4}.pdf` | 4 | Appendix qualitative PTB-XL 30% BM comparison (lead V6, normal heart) |
| **Figure 10** | p. 35 | `fig: app_ptb_fore` | `figures_tmlr/fig9_{csdi,csdis4_1,sssdsa,sssds4}.pdf` | 4 | Appendix qualitative PTB-XL TF comparison (lead V3, LVH patient) |
| **Figure 11** | p. 35 | `fig: ettm1_tf` | `figures_tmlr/fig10_{1,2,3,4,5}.pdf` | 5 | Appendix qualitative ETTm1 TF (`SSSD^S4`) across all 5 horizons |
| **Figure 12** | p. 36 | `fig: app_solar_fore_all` | `figures_tmlr/fig11_{1,2,3,4,5,6}.pdf` | 6 | Appendix qualitative Solar TF (`SSSD^S4`), 6 channels (full 192-step sample) |
| **Figure 13** | p. 36 | `fig: app_solar_fore_small` | `figures_tmlr/fig12_{1,2,3,4,5,6}.pdf` | 6 | Appendix qualitative Solar TF (`SSSD^S4`), 6 channels (zoomed 32-step window) |

*(Note: All multi-panel figures in `figures_tmlr/` except `fig3_repaint.pdf`, `fig3_diffwave2.pdf`, and `uncond1..4.pdf` were produced by cropping individual sub-panels via PDF `CropBox` from earlier stacked multi-panel figures, so unrendered sibling axis/legend strings remain embedded in the PDF text layer.)*

---

## Figure 1: Missingness Scenarios & Color Scheme Overview

* **PDF Location:** Section 1 (Introduction), p. 2 (`tex_src/main.tex` L112–120, `\label{fig: missing data imputation scenarios.}`).
* **Included Files (2×2 grid):** `figures/rmg.pdf` (`RM`), `figures/nrmg.pdf` (`RBM`), `figures/bmg.pdf` (`BM`), `figures/foreg.pdf` (`TF`).
* **Axes / Plotted Datasets / Plotted Models:** No numeric axis ticks or labels; each panel shows two stacked ECG channels (`SSSD^S4`).
* **Text & Caption Claims:**
  * Introduces the four task types (`RM`: random missing, `RBM`: random block missing, `BM`: blackout missing, `TF`: time series forecasting) and visual legend used throughout the paper: ground-truth signal in **blue**, conditioned context on **white background**, imputation/forecast targets on **gray background**, 0.05–0.95 quantile band across 100 imputations in **light green**, 0.25–0.75 interquartile band in **dark green**, and one randomly drawn sample in **orange**.
  * Claims `SSSD^S4` produces quantitatively and qualitatively superior imputations across all four scenarios.
* **Plot-Read Observations (`read_file`):**
  * **`rmg.pdf` (`RM`):** Two opposite-polarity ECG channels with scattered single-step vertical gray stripes distributed independently across channels (~50% density); orange dashed segments and tight green envelopes closely trace the blue ground-truth spikes and baseline.
  * **`nrmg.pdf` (`RBM`):** Two stacked channels with **non-overlapping 50% missing blocks** — top channel gray on the left half (`0%–50%`), bottom channel gray on the right half (`50%–100%`). Top channel tracks blue closely; bottom channel shows a slight upward shift in the orange sample and green bands over the baseline between the two beats while capturing the negative spike timing accurately.
  * **`bmg.pdf` (`BM`):** Two channels sharing a single synchronized central gray block spanning roughly the middle ~35% of the trace covering one full QRS + T-wave beat; `SSSD^S4` recovers the QRS complex and T-wave morphology with wider light-green uncertainty specifically around the sharp QRS peak.
  * **`foreg.pdf` (`TF`):** Two nearly identical ECG channels showing 4 conditioned beats on white background (left ~70%) and a synchronized gray forecast region on the right (~30%) containing 1 beat + T-wave; the orange sample aligns well with the R-peak and T-wave, while the light-green 5–95% band expands broadly around the R-peak (`±` ~10% of the forecast width) reflecting phase/timing uncertainty across the 100 samples.

---

## Figure 2: Proposed `SSSD^S4` Model Architecture

* **PDF Location:** Section 2.4, p. 5 (`tex_src/main.tex` L202–207, `\label{fig: architecture.}`).
* **Included File:** `figures/sssd_drawio_02_01_2023.pdf`.
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical neural network architecture schematic (`SSSD^S4`).
* **Text & Caption Claims:**
  * Caption (p. 5): *"Proposed `SSSD^S4` model architecture."*
  * Section 2.4 (p. 5) & Appendix C (p. 24): DiffWave-based architecture replacing bidirectional dilated convolutions with a first S4 layer after adding diffusion embedding and adding a **second** S4 layer after conditional addition, followed by gated tanh activation, residual/skip 1D convolutions, and output projection.
* **Plot-Read Observations (`read_file`):**
  * **Inputs & tensor shapes:**
    * Noisy signal `Input`: `(B, K, L)` (`N(μ, σ²)`), mapped via `1D Conv` → `(B, C, L)` → `R(z)` (ReLU) → enters `Residual layer 0` (also tapped via dashed gray residual shortcut to the block-end `+`).
    * `Conditional`: `(B, 2*K, L)` annotated `(m_imp ∈ [0,1]^{L×K}, x_0^{L×K})` → `1D Conv` inside residual block → `(B, 2*C, L)`.
    * `Diffusion embedding`: `T-Emb` `(B, 128)` → `FC` `(B, 512)` → `S(z)` (Swish) → `FC` `(B, 512)` → `S(z)` (Swish), broadcast to every residual layer where a layer-specific `FC` maps to `(B, C, 1)` and adds (`+`) to the `(B, C, L)` stream.
  * **Inside each Residual layer (`Residual layer 0, 1, 2 ...`):**
    * `(B, C, L)` (after adding diffusion embedding) → `1D Conv` → `(B, 2*C, L)` → **First `S4`** → `(B, 2*C, L)` → `+=` (Addition Assignment with conditional `(B, 2*C, L)`) → **Second `S4`** → `(B, 2*C, L)` → channel split into upper half `(B, C:, L)` through `σ(z)` (Sigmoid) and lower half `(B, :C, L)` through `T(z)` (Tanh) → elementwise multiplication `·` → `(B, C, L)`.
    * Branches to: (1) Residual `1D Conv` `(B, C, L)` → `+` with block input → next residual layer; (2) Skip `1D Conv` `(B, Skip C, L)` → summed at `+` across all layers → `1D Conv` `(B, Skip C, L)` → `R(z)` (ReLU) → `1D Conv` `(B, K, L)` → `Output (B, K, L)`.
  * **Discrepancies with Paper Text:**
    * **Resolves diffusion-embedding contradiction:** Explicitly draws `(B, 128) → (B, 512) → (B, 512)`, matching Table 15 (`128, 512, 512`) and Appendix C tuning notes (p. 25), and directly contradicting Appendix C `SSSD^S4` prose (p. 24) which writes `128, 256, and 256`.
    * **Notation omissions:** Annotates conditional input as `(m_imp ∈ [0, 1]^{L×K}, x_0^{L×K})` — using continuous interval `[0, 1]` instead of binary `{0, 1}`, omitting `m_mvi`, and omitting the masking product `x_0 ⊙ m_imp`.

---

## Figure 3: PTB-XL BM Imputations — Lead V5, Healthy Patient

* **PDF Location:** Section 4.2, p. 8 (`tex_src/main.tex` L295–306, `\label{fig:4plotsecgmaintext}`).
* **Included Files (3×2 grid):**
  * Row 1: `fig3_csdi.pdf` (`CSDI`), `fig3_csdis4.pdf` (`CSDI^S4`)
  * Row 2: `fig3_repaint.pdf` (`RePaint Unconditional training`), `fig3_diffwave2.pdf` (`DiffWave`)
  * Row 3: `fig3_sssdsa.pdf` (`SSSD^SA`), `fig3_sssds4.pdf` (`SSSD^S4`)
* **Axes / Plotted Datasets / Plotted Models:** X-axis `0–250` (signal length `248`); Y-axis `value` (`~-0.4` to `~0.9` or `1.0`); dataset PTB-XL lead V5; 6 models.
* **Text & Caption Claims:**
  * Caption (p. 8): *"PTB-XL BM imputations for the V5 lead of an ECG from a healthy patient."*
  * Section 4.2 prose (p. 8–9): Claims `CSDI` fails to detect the QRS complex and outputs a misplaced R-peak; `CSDI^S4` improves slightly but misses essential features; only `DiffWave`, `SSSD^SA`, and `SSSD^S4` capture all essential signal features, with `SSSD^S4` best and showing well-controlled quantile bands. **Neither caption nor prose mentions `RePaint Unconditional training` at all.**
* **Plot-Read Observations (`read_file`):**
  * **Gray BM window size anomaly:** The shaded BM imputation region spans **`t ≈ 80` to `t ≈ 165`** (~85 steps out of 248 ≈ **34%**), matching neither the `20%` BM setting in Table 1 directly above it nor the `50%` BM setting in Table 7! (Same healthy-patient sample and identical `t ≈ 80..165` window as Figures 8 & 9, whose captions say "30%".)
  * **`CSDI` (`fig3_csdi.pdf`):** Misses the true QRS peak at `t ≈ 86` (`value ≈ +0.85`) and T-wave at `t ≈ 113` (`+0.30`); dark-green IQR stays flat near `-0.1` across the entire block, while the orange single sample hallucinates a small bump at `t ≈ 134` and a misplaced sharp spike (`+0.65`) at `t ≈ 162` near the right edge of the mask.
  * **`CSDI^S4` (`fig3_csdis4.pdf`):** Suppresses the spurious right-edge spike, with light-green 95th percentile hinting at the true R-peak (`t ≈ 86`), but dark-green IQR remains flat near `-0.1` and the orange sample only draws a low double bump (`+0.13`) around `t ≈ 104–113`, missing the QRS complex.
  * **`RePaint Unconditional training` (`fig3_repaint.pdf`, UNMENTIONED IN TEXT):** Surprisingly reconstructs both the R-peak (`t ≈ 88`, `+0.73`, shifted ~2 steps right) and the T-wave (`t ≈ 114`, `+0.26`) closely in its orange single sample! Its light-green 5–95% band is wide/noisy (`-0.25` to `+0.80` across `t = 80..145`), and dark-green IQR captures the T-wave well while under-covering the QRS peak — visually far closer to ground truth than either `CSDI` or `CSDI^S4`.
  * **`DiffWave` (`fig3_diffwave2.pdf`):** Captures both QRS and T-wave cleanly; orange sample slightly overshoots the R-peak (`+1.00` vs `+0.85`) and shifts right by ~3–4 steps (`t ≈ 90` vs `86`), with moderately tight green bands.
  * **`SSSD^SA` (`fig3_sssdsa.pdf`):** Captures QRS (`t ≈ 89`, `+0.74`) and T-wave (`t ≈ 115`, `+0.27`) with slightly wider light-green lower tail (`-0.50`) at the S-trough (`t ≈ 90`).
  * **`SSSD^S4` (`fig3_sssds4.pdf`):** Tightest green quantile bands of all 6 panels; both QRS (`t ≈ 87`, `+0.73`) and T-wave (`t ≈ 113`, `+0.30`) align closely in phase and amplitude with the blue ground truth.

---

## Figure 4: PTB-XL TF — Lead V1, CLBBB Patient

* **PDF Location:** Section 4.3, p. 11 (`tex_src/main.tex` L396–405, `\label{fig:4plotsecgmaintextfore}`).
* **Included Files (2×2 grid):** `fig4_csdi.pdf`, `fig4_csdis4.pdf`, `fig4_sssdsa.pdf`, `fig4_sssds4.pdf`.
* **Axes / Plotted Datasets / Plotted Models:** X-axis `0–250` (signal length `248`); Y-axis `value` (`~-3.3` to `~+1.5`); dataset PTB-XL lead V1; 4 models.
* **Text & Caption Claims:**
  * Caption (p. 11): *"PTB-XL TF for the V1 lead of an ECG from a patient with a complete left bundle branch block (CLBBB)."*
  * Section 4.3 prose (p. 11): States PTB-XL forecasting operates at **`L = 1000` time steps (800 conditional, 200 forecast)**, and claims Figure 4 demonstrates clear visual improvement from `CSDI` to `SSSD^S4`.
* **Plot-Read Observations (`read_file`):**
  * **Sequence length & horizon contradiction:** The plotted signal has length **`248`** (NOT `1000`!), and the gray forecast window spans **`t ≈ 175` to `t = 248`** (~73 steps ≈ **30%** of 248, NOT 800 conditional + 200 forecast = 20%!).
  * **`CSDI` (`fig4_csdi.pdf`):** Wide light-green band (`-1.7` to `+1.4`) and thick dark-green IQR hovering near `+0.5` across `t = 200..248`; orange sample captures the first positive T-wave (`t ≈ 196`) then drifts upward (`+0.75`) instead of returning to the flat baseline (`~+0.1`).
  * **`CSDI^S4` (`fig4_csdis4.pdf`):** Captures the T-wave (overshooting slightly to `+1.35` vs `+0.85`) and tracks the flat baseline much better than `CSDI`, except for a sharp downward light-green 5th-percentile dip (`-2.3`) near `t ≈ 238`.
  * **`SSSD^SA` (`fig4_sssdsa.pdf`) & `SSSD^S4` (`fig4_sssds4.pdf`):** Both closely track the T-wave (`t ≈ 196`, `+0.80`) and subsequent baseline (`t = 205..248`) with very tight dark-green IQRs; both still exhibit a localized downward light-green 5th-percentile tail (`~-1.6`) right at the end (`t ≈ 242..248`), reflecting uncertainty over the onset of the next deep negative CLBBB QRS deflection (which occurs every ~90 steps: `t ≈ 76`, `167`, hence next beat expected near `t ≈ 258` or slightly earlier).

---

## Figure 5: PTB-XL BM Unconditional Training (`RePaint`, Setting D) — 4 Leads

* **PDF Location:** Appendix B.1, p. 20 (`tex_src/main.tex` L640–649, `\label{fig:4plots repaintuncond}`).
* **Included Files (2×2 grid):** `figures_tmlr/uncond1.pdf`, `uncond2.pdf`, `uncond3.pdf`, `uncond4.pdf`.
* **Axes / Plotted Datasets / Plotted Models:** X-axis `0–250` (length `248`); Y-axis `value` (different scale per lead: `[-0.3, 0.8]`, `[-1.0, 0.6]`, `[-0.8, 1.4]`, `[-0.2, 0.9]`); PTB-XL leads I, V1, V4, aVF; `Unconditional training` (Setting D).
* **Text & Caption Claims:**
  * Caption (p. 20): *"PTB-XL BM imputations for the leads I, V1, V4, and aVF of an ECG from a patient with sinus arrhythmia obtained from unconditional training (setting D)."*
  * Appendix B.1 prose (p. 19): Cites Figure 5 as qualitative evidence that RePaint unconditional training is clearly inferior to conditional `SSSD^S4`.
* **Plot-Read Observations (`read_file`):**
  * **Gray BM window:** Spans **`t = 0` to `t ≈ 75`** (~75/248 ≈ **30%**, at the left edge of the recording — i.e., backward forecasting/extrapolation — rather than the 20% or 50% ratios evaluated in Table 6!).
  * **Panel 1 (`uncond1.pdf`, lead I):** Wide light-green envelope; orange sample predicts a phase-shifted R-peak (`t ≈ 20` vs true `23`, amplitude `+0.25` vs `+0.35`) and slightly early T-wave (`t ≈ 47` vs `51`).
  * **Panel 2 (`uncond2.pdf`, lead V1):** Worst failure — orange single sample stays nearly flat (`~+0.10`), completely missing the biphasic QRS complex (`+0.53` down to `-0.79` at `t ≈ 22–25`), while dark-green IQR also stays near zero (only the light-green 5–95% band shows partial amplitude).
  * **Panel 3 (`uncond3.pdf`, lead V4):** Orange sample places a tall R-peak too early (`t ≈ 16`, `+1.35` vs true `t ≈ 23`, `+1.10`) and misses the S-trough timing; wide green dispersion around both QRS and T-wave.
  * **Panel 4 (`uncond4.pdf`, lead aVF):** Orange sample shifts the R-peak slightly early (`t ≈ 20` vs `23`) and broadens/shifts the T-wave; light-green envelope spans `~0.9` in vertical width around the QRS region.

---

## Figure 6: Appendix PTB-XL 50% RM — Lead V3, AMI Patient

* **PDF Location:** Appendix F (Multimedia Appendix), p. 33 (`tex_src/main.tex` L1425–1434, `\label{fig: app_ptb_rm}`).
* **Included Files (2×2 grid):** `fig5_csdi.pdf`, `fig5_csdis4.pdf`, `fig5_sssdsa.pdf`, `fig5_sssds4.pdf`.
* **Axes / Plotted Datasets / Plotted Models:** X-axis `0–250` (length `248`); Y-axis `value` (`~-1.6` to `+0.8`); PTB-XL lead V3; 4 models.
* **Text & Caption Claims:**
  * Caption (p. 33): 100 RM imputations tested at **50%** missingness on an AMI patient (lead V3). States all 4 diffusion models reconstruct well visually even at 50% RM, with differences barely visible except slight green bands around orange imputed regions; notes `CSDI^S4` outperformed quantitatively on PTB-XL RM in the main paper (note: main paper Table 1 is **20% RM**, whereas 50% RM in Table 7 did NOT evaluate `CSDI^S4`!).
* **Plot-Read Observations (`read_file`):**
  * Dense single-step vertical gray stripes cover ~50% of `t = 0..248`.
  * All 4 panels (`CSDI`, `CSDI^S4`, `SSSD^SA`, `SSSD^S4`) visually hug the blue ground-truth waveform (3 T-waves at `+0.6`, 2 deep negative QS complexes at `t ≈ 84` and `t ≈ 180` reaching `-1.35`).
  * Slight local deviations are visible at the sharp QS nadirs (`t ≈ 84`, `t ≈ 180`): `CSDI^S4` shows a narrow light-green downward spike to `-1.75` at `t ≈ 180`; `SSSD^SA` has a tiny positive overshoot (`+0.20`) at `t ≈ 80` and slightly shallower negative QS trough (`-1.0` vs `-1.35`).

---

## Figure 7: Appendix PTB-XL 50% RBM — Lead V4, AVB Patient

* **PDF Location:** Appendix F, p. 33 (`tex_src/main.tex` L1438–1447, `\label{fig: app_ptb_mnr}`).
* **Included Files (2×2 grid):** `fig6_csdi.pdf`, `fig6_csdis4.pdf`, `fig6_sssdsa.pdf`, `fig6_sssds4.pdf`.
* **Axes / Plotted Datasets / Plotted Models:** X-axis `0–250` (length `248`); Y-axis `value` (`~-0.7` to `+1.2`); PTB-XL lead V4; 4 models.
* **Text & Caption Claims:**
  * Caption (p. 33): 100 RBM imputations at **50%** missingness on lead V4 of an AV-block (AVB) patient; explains that cross-channel context at identical time steps enables strong reconstruction across all models.
* **Plot-Read Observations (`read_file`):**
  * Gray RBM block spans **`t = 0` to `t = 124`** (exact 50% of `248`), covering two QRS complexes (`t ≈ 28`, `118`) and one T-wave (`t ≈ 56`).
  * **`CSDI` (`fig6_csdi.pdf`):** Recovers exact QRS/T timing from other leads, **but exhibits a clear upward DC baseline offset of ~`+0.15`** across the entire masked interval (`t = 0..124`), so the entire 5–95% green band lies strictly ABOVE the blue ground-truth curve across `t = 35..112`!
  * **`CSDI^S4` (`fig6_csdis4.pdf`):** Reduces the DC offset to ~`+0.07` (still visibly above blue baseline on `t = 65..100`) and overshoots the first R-peak slightly (`+1.05` vs `+0.96`).
  * **`SSSD^SA` (`fig6_sssdsa.pdf`):** Similar ~`+0.07` baseline shift in the green bands, while the single orange sample lies slightly below the baseline on `t = 0..25` and tracks close to blue afterward.
  * **`SSSD^S4` (`fig6_sssds4.pdf`):** Eliminates nearly all baseline offset (dark-green IQR hugs the blue baseline closely), though the randomly drawn orange sample noticeably under-shoots both R-peak heights (`~+0.65` vs true `+0.95` at `t ≈ 28` and `118`).

---

## Figure 8: Appendix PTB-XL 30% BM — Lead V2, Healthy Patient

* **PDF Location:** Appendix F, p. 34 (`tex_src/main.tex` L1452–1461, `\label{fig: app_ptb_bm}`).
* **Included Files (2×2 grid):** `fig7_csdi.pdf`, `fig7_csdis4.pdf`, `fig7_sssdsa.pdf`, `fig7_sssds4.pdf`.
* **Axes / Plotted Datasets / Plotted Models:** X-axis `0–250` (length `248`); Y-axis `value` (`~-2.3` to `+1.6`); PTB-XL lead V2; 4 models.
* **Text & Caption Claims:**
  * Caption (p. 34): *"PTB-XL BM imputations for lead V2 for an ECG collected from a healthy patient. The figure shows four BM imputations tested at 30% on the PTB-XL data set..."* (Note: `30%` BM is **never quantitatively evaluated** in any table; tables only evaluate 20% and 50%.)
* **Plot-Read Observations (`read_file`):**
  * Same healthy patient and identical gray BM window **`t ≈ 80..165`** (~85/248 ≈ 34%) as Figures 3 and 9.
  * **`CSDI` (`fig7_csdi.pdf`):** Fails completely — orange sample puts an inverted negative spike (`-1.4`) at `t ≈ 84`, misses the positive R-peak (`+1.25`) and T-wave (`+0.35`), and hallucinates a second spurious deep negative spike (`-1.85`) at `t ≈ 161`.
  * **`CSDI^S4` (`fig7_csdis4.pdf`):** Orange sample collapses to a nearly flat line near `0.0` across the entire `t = 80..165` window, missing both QRS (`+1.25 / -2.15`) and T-wave (`+0.35`).
  * **`SSSD^SA` (`fig7_sssdsa.pdf`):** Recovers both the biphasic QRS and the T-wave accurately, with the orange sample shifted ~3 steps left (`t ≈ 82` vs `85`) and slightly shallower S-wave (`-1.65` vs `-2.15`).
  * **`SSSD^S4` (`fig7_sssds4.pdf`):** Tightest quantile bands; phase-aligned QRS and T-wave (orange sample peaks slightly lower in amplitude: `+0.90 / -1.55` vs `+1.25 / -2.15`, with blue S-nadir slightly below the green band).

---

## Figure 9: Appendix PTB-XL 30% BM — Lead V6, Normal Heart Condition

* **PDF Location:** Appendix F, p. 34 (`tex_src/main.tex` L1465–1474, `\label{fig: app_ptb_bm2}`).
* **Included Files (2×2 grid):** `fig8_csdi.pdf`, `fig8_csdis4.pdf`, `fig8_sssdsa.pdf`, `fig8_sssds4.pdf`.
* **Axes / Plotted Datasets / Plotted Models:** X-axis `0–250` (length `248`); Y-axis `value` (`~-0.1` to `+0.7`); PTB-XL lead V6; 4 models.
* **Text & Caption Claims:**
  * Caption (p. 34): *"PTB-XL BM imputations for lead V6 for a normal heart condition. The figure shows four BM imputations tested at 30% on the PTB-XL data set."*
* **Plot-Read Observations (`read_file`):**
  * Same healthy patient and gray BM window **`t ≈ 80..165`** as Figures 3 and 8.
  * **`CSDI` (`fig8_csdi.pdf`):** Fails — dark-green IQR stays flat near `0.0`; orange sample generates three low erratic bumps (`t ≈ 83, 100, 141`) plus a spurious spike (`+0.23`) at `t ≈ 161` while missing the true R-peak (`+0.64` at `t ≈ 86`) and T-wave (`+0.26` at `t ≈ 113`).
  * **`CSDI^S4` (`fig8_csdis4.pdf`):** Orange sample collapses to a flat line near `0.0` (slight dip to `-0.07` at `t ≈ 126`), missing both QRS and T-wave even though the light-green 95th percentile faintly rises near `t ≈ 84` and `t ≈ 105`.
  * **`SSSD^SA` (`fig8_sssdsa.pdf`):** Reconstructs both QRS and T-wave cleanly; orange sample shifts ~2 steps right (`+0.44` vs `+0.64`) with a minor extra ripple at `t ≈ 162`.
  * **`SSSD^S4` (`fig8_sssds4.pdf`):** Reconstructs QRS (`+0.71` vs `+0.64`, ~1 step early) and T-wave (`+0.24` vs `+0.26`) with narrow, well-centered green quantile bands across the full window.

---

## Figure 10: Appendix PTB-XL TF — Lead V3, LVH Patient

* **PDF Location:** Appendix F, p. 35 (`tex_src/main.tex` L1479–1488, `\label{fig: app_ptb_fore}`).
* **Included Files (2×2 grid):** `fig9_csdi.pdf`, `fig9_csdis4_1.pdf`, `fig9_sssdsa.pdf`, `fig9_sssds4.pdf`.
* **Axes / Plotted Datasets / Plotted Models:** X-axis `0–250` (length `248`); Y-axis `value` (`~-0.85` to `+1.1`); PTB-XL lead V3; 4 models.
* **Text & Caption Claims:**
  * Caption (p. 35): First sentence says *"PTB-XL **TF** for lead V3 for an ECG from a patient with left ventricular hypertrophy."* Second sentence contradicts this: *"The figure shows 100 **BM** imputations on a single sample tested at **50%** for four imputers on the PTB-XL data set."* Claims `CSDI` misses and outputs an outlier outside 0.05–0.95 quantiles; `CSDI^S4` improves early then degrades; `SSSD^SA` and `SSSD^S4` capture the signal characteristics, with `SSSD^S4` maintaining a tight IQR at longer horizons.
* **Plot-Read Observations (`read_file`):**
  * **Caption contradictions:** The gray region is at the **trailing end** (`t ≈ 175..248`, ~73 steps out of `248` ≈ **30%**), confirming it is **TF** on a **248-step** ECG (~30% forecast horizon), **NOT** 50% BM (as claimed in sentence 2) and **NOT** the `L = 1000` (800+200) forecasting task described in Section 4.3 & Table 17!
  * **`CSDI` (`fig9_csdi.pdf`):** Misses the first T-wave (`t ≈ 183`) and the QRS at `t ≈ 211`, staying flat near `0.0` until generating a late positive peak (`+0.61` at `t ≈ 229`) that visually lands outside the 5–95% light-green envelope (matching caption's outlier observation).
  * **`CSDI^S4` (`fig9_csdis4_1.pdf`):** Accurately predicts the immediate T-wave (`t ≈ 182`, `+0.74`), then completely flattens out (`t = 200..248`), missing both the QRS (`t ≈ 211`) and second T-wave (`t ≈ 230`).
  * **`SSSD^SA` (`fig9_sssdsa.pdf`):** Recovers all three features (T-wave at `183`, QRS at `208` vs true `211`, second T-wave at `227` vs true `230`) with progressively widening light-green bands (`t = 205..248`).
  * **`SSSD^S4` (`fig9_sssds4.pdf`):** Tightest prediction bands for the first T-wave and baseline (`t = 175..205`), accurately reproduces the QRS (`t ≈ 209` vs true `211`, ~2 steps early) and second T-wave (`t ≈ 227` vs true `230`), with moderate broadening of the light-green 5–95% band in the final ~30 steps (`t = 215..248`).

---

## Figure 11: Appendix ETTm1 TF — All Five Forecasting Horizons (`SSSD^S4`)

* **PDF Location:** Appendix F, p. 35 (`tex_src/main.tex` L1492–1502, `\label{fig: ettm1_tf}`).
* **Included Files (5 panels in 2+2+1 layout):** `fig10_1.pdf`, `fig10_2.pdf`, `fig10_3.pdf`, `fig10_4.pdf`, `fig10_5.pdf`.
* **Axes / Plotted Datasets / Plotted Models:** X-axis spans each setting's total sample length (`0–120`, `0–96`, `0–480`, `0–576`, `0–1056`); Y-axis `value` (normalized units, roughly `[-1.0, +1.0]` for horizons 24–96, `[-1.3, +1.6]` for 288, `[-1.5, +2.3]` for 672); dataset ETTm1; model `SSSD^S4` only.
* **Text & Caption Claims:**
  * Caption (p. 35): *"ETTm1 TF for the five different forecasting settings. From top to bottom 24, 48, 96, 288, **384** forecasting horizon targets. These plots display the complete sample including the conditional part."* (**Typo:** writes `384` instead of **`672`** for the 5th horizon — `384` is the conditional context length!)
* **Plot-Read Observations (`read_file`):**
  * **`fig10_1.pdf` (Horizon 24):** Total length `120`, gray window `96..120` (96 conditional + 24 target). `SSSD^S4` smoothly tracks the trough and rebound (`-0.8` to `0.0`) with tight green bands, slightly smoothing out local bumps around `t = 103..115`.
  * **`fig10_2.pdf` (Horizon 48):** Total length `96`, gray window `48..96` (48 conditional + 48 target). Smoothly follows the trough (`t = 50..65`) and double-peak climb (`t = 70..95`), under-predicting the sharp spike at `t ≈ 73` (`+0.2` vs `+0.82`) and slightly lagging the drop at `t = 92..96`.
  * **`fig10_3.pdf` (Horizon 96):** Total length `480`, gray window **`384..480`** (visually **confirms 384 conditional steps** from Table 23, proving Section 4.3's `284` is a typo!). Captures the daily periodic cycles well in phase, while systematically damping peak amplitudes (`+0.35` vs `+0.82` and `+1.08`).
  * **`fig10_4.pdf` (Horizon 288):** Total length `576`, gray window `288..576` (288 conditional + 288 target). Tracks periodic rhythm well across ~6 cycles while under-shooting positive peaks (`+0.2` vs `+0.8–1.1`), **AND exhibits a severe unmentioned right-boundary artifact at `t ≈ 570..576`** where the orange sample spikes abruptly to **`+1.6`** and green bands blow up to `[-1.0, +1.2]` while the ground truth is near `-0.3`!
  * **`fig10_5.pdf` (Horizon 672 — mislabeled `384` in caption):** Total length `~1,052–1,056`, gray window starts at `384` and extends to `~1,052` (confirming horizon `672`, NOT `384`). The single orange draw tracks the periodic cycles smoothly (still damping peaks) until spiking sharply to `+1.65` at the right boundary (`t ≈ 1052`). **Crucially (unmentioned in paper text), the 100-sample distribution exhibits massive periodic upward outlier bursts** reaching `y ≈ +1.5` to `+2.3` at `t ≈ 385..410`, `475..500`, `670..700`, `760..800`, `860..900`, and `960..990` — including **dark-green IQR bands (25%–75%) shooting up to `+1.5`–`+2.2`** around `t ≈ 770..800` and `965..990`, far above the ground truth maximum of `~+1.1`!

---

## Figure 12: Appendix Solar TF — Six Channels, Full Sample (`SSSD^S4`)

* **PDF Location:** Appendix F, p. 36 (`tex_src/main.tex` L1506–1517, `\label{fig: app_solar_fore_all}`).
* **Included Files (3×2 grid):** `fig11_1.pdf` .. `fig11_6.pdf`.
* **Axes / Plotted Datasets / Plotted Models:** X-axis `0–200` (signal length `192`: `0..167` white conditional context = 7 days, `168..191` gray forecast window = 24 hours); Y-axis `value` (`0–160`, raw unscaled solar power units despite Appendix D standard-scaling during training); dataset Solar (6 channels); model `SSSD^S4` only.
* **Text & Caption Claims:**
  * Caption (p. 36): *"TF for six different channels of the Solar data set. These plots display the complete sample including the conditional part, see Figure 13 for more detailed plots of the imputed area only."*
* **Plot-Read Observations (`read_file`):**
  * All 6 panels display 7 clear diurnal solar cycles (`0` at night, peaks `~85–160` at midday) in `t = 0..167`, followed by the 8th diurnal cycle in the gray forecast window `t = 168..191`.
  * Across all 6 panels, `SSSD^S4` predicts the timing and bell shape of day 8 cleanly, with **extremely narrow green quantile bands** barely wider than the orange line itself.
  * Slight peak under-estimation is visible in Panels 4 (`~115` vs `~145`), 5 (`~119` vs `~134`, with a kink on the rising edge at `t ≈ 178`), and 6 (`~124` vs `~143`), while Panel 3 slightly over-predicts (`~133` vs double-peaked `~122/128`).

---

## Figure 13: Appendix Solar TF — Six Channels, Zoomed Window (`SSSD^S4`)

* **PDF Location:** Appendix F, p. 36 (`tex_src/main.tex` L1521–1532, `\label{fig: app_solar_fore_small}`).
* **Included Files (3×2 grid):** `fig12_1.pdf` .. `fig12_6.pdf`.
* **Axes / Plotted Datasets / Plotted Models:** X-axis `0–32` (32 time steps); Y-axis `value` (`0–150`); dataset Solar (same 6 channels as Figure 12); model `SSSD^S4` only.
* **Text & Caption Claims:**
  * Caption (p. 36): *"TF for six different channels of the Solar data set. These plots display **only the imputed area**."*
* **Plot-Read Observations (`read_file`):**
  * **Caption inaccuracy:** The panels do **NOT** display "only the imputed area" — each panel spans **32 time steps (`t = 0..31`)**, of which **`t = 0..7` (8 steps, white background)** is the falling tail of the conditioned day-7 context, and **`t = 8..31` (24 steps, gray background)** is the 24-hour imputed forecast window!
  * **Under-dispersed uncertainty bands & non-zero nighttime floor:** Zooming in reveals that the 5–95% light-green band is remarkably tight (total width `< 10` units across most of the peak), so on Panels 2, 4, and 6 the entire 5–95% envelope misses the true midday peak (e.g., Panel 4 true peak `~144` vs entire green band `~114–121`, a ~25-unit miss outside the 95th percentile). During nighttime (`t = 8..14` and `27..31`), the orange prediction and green bands sit slightly above zero (`~1–2`) while ground truth is identically `0`.
  * **Different random orange draw from Figure 12:** Comparing Panel 5 (`fig12_5.pdf` vs `fig11_5.pdf`) and Panel 3 (`fig12_3.pdf` vs `fig11_3.pdf`), the blue ground-truth curves match identically, but the orange single sample differs (e.g., in `fig12_5` the orange trace smoothly reaches `~131` across the peak, whereas in `fig11_5` it dipped and peaked at `~119`), indicating separate random sample draws rather than a literal zoom of the same draw.

---

## Inventory of Unused Figure Files in `tex_src/figures/` (17 Files — Not Compiled into `2208.09399v3.pdf`)

The arXiv source bundle contains 17 additional PDF files under `tex_src/figures/` that are **not** referenced by `\includegraphics` anywhere in `main.tex` and do **not** appear in `2208.09399v3.pdf`:

1. `figures/arc.pdf` — Earlier draft architecture diagram (superseded by `sssd_drawio_02_01_2023.pdf`).
2. `figures/macroauc.pdf` — Bar chart of **Macro AUROC** (`One sample` vs `Five samples` at `20,000`, `50,000`, `100,000` training iterations, horizontal dashed reference line near `~91%`; directly inspected via `read_file`) — evidence of a downstream PTB-XL ECG classification evaluation dropped before v3!
3. `figures/solarwiki.pdf` — Stacked 2-panel `SSSD^S4` forecast plot (directly inspected via `read_file`): top panel matches Solar channel 3 (`t = 0..31`), bottom panel shows a **Wikipedia** forecasting trace (`t = 0..40`, gray window `t = 10..39`, `value` ~`1,700–4,500`) — evidence of a Wikipedia dataset dropped before v3!
4. `figures/APP_ptbxl_rm.pdf`, `figures/APP_ptbxl_mnr.pdf`, `figures/APP_ptbxl_bm.pdf`, `figures/APP_ptbxl_bm1.pdf`, `figures/APP_ptbxl_fore.pdf` — Earlier unsplit multi-panel appendix ECG figures superseded by `figures_tmlr/fig5..fig9_*.pdf`.
5. `figures/APP_solar_all.pdf`, `figures/APP_solar_small.pdf` — Earlier unsplit 6-panel Solar figures superseded by `figures_tmlr/fig11..fig12_*.pdf`.
6. `figures/fiveettm1.pdf` — Earlier unsplit 5-panel ETTm1 figure superseded by `figures_tmlr/fig10_1..5.pdf`.
7. `figures/plots.pdf`, `figures/plots_fore_text.pdf`, `figures/RMV3.pdf`, `figures/MNRV4.pdf` — Earlier main-text/overview drafts.
8. `figures/figures_tmlr/fig3_diffwave.pdf`, `figures/figures_tmlr/fig9_csdis4.pdf` — Earlier versions superseded in `main.tex` by `fig3_diffwave2.pdf` and `fig9_csdis4_1.pdf`.
