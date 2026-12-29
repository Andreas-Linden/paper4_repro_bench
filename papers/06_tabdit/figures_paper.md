# TabDiT (`06_tabdit`, `arXiv:2504.07566v2`) — Complete Figure Inventory (Stage 1: Paper-Only Extraction)

All 19 compiled figures in `2504.07566v2.pdf` (plus 2 unreferenced v1 figure files present in `tex_src/figures/dist/`) were visually inspected directly via `read_file`. Throughout this document, **Text/Caption Claims** (verbatim or paraphrased from `iclr2025_conference.tex` and `2504.07566v2.pdf`) are strictly separated from **Plot-Read Observations** (measured visually from the rendered figures).

---

## Summary Table of All Figures (Compiled PDF + Unreferenced TeX Assets)

| Compiled Fig. | PDF Page | LaTeX Label | Source File (`tex_src/figures/...`) | Type | Dataset(s) (Claimed vs. Actual) | Model(s) / Variant(s) | Key Anomaly / Caveat |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Figure 1** | 5 | `fig.architecture` | `Architettura_tabdit_v6.pdf` | Schematic | N/A | TabDiT (Denoising + VAE) | Output label omits $\mathbf{u}$ despite conditioning branch |
| **Figure 2** | 19 | `fig.abl_beta` | `ablation_beta_steps_v2.pdf` | Line plot (ablation) | *Age2* (unconditional) | TabDiT ($\beta_{\max} \in \{1,2,5,10\}$, $T \in \{50,100,200,500\}$) | Single run (no SD); $\beta_{\max}=5$ dips to ~49.7 at $T=200$ then jumps to ~52.0 at $T=500$ |
| **Figure 3** | 22 | `fig.dist1` | `dist/dist_numerical_quant.pdf` | Log-x histogram | *Airbnb* (`secs_elapsed`) | Real vs. `Quantize` | Text says "360 seconds (1 hour)" (360 s = 6 min) |
| **Figure 4** | 22 | `fig.dist2` | `dist/dist_numerical_reg.pdf` | Log-x histogram | *Airbnb* (`secs_elapsed`) | Real vs. `Linear transf` | Severe under-sampling of both tails |
| **Figure 5** | 22 | `fig.dist3` | `dist/dist_numerical_fixed_digit.pdf` | Log-x histogram | *Airbnb* (`secs_elapsed`) | Real vs. `Fixed digit seq` | Right tail collapses above $\sim 5\times 10^5$ |
| **Figure 6** | 22 | `fig.dist4` | `dist/dist_numerical_our.pdf` | Log-x histogram | *Airbnb* (`secs_elapsed`) | Real vs. TabDiT (`variable-range`) | X-axis extends to $10^7$ (slightly shifted real bin heights vs. Figs. 3–5) |
| **Figure 7** | 23 | `fig.dist_len_1` | `dist/dist_length_baseline.pdf` | Length histogram | *Airbnb* | Real vs. `W/o length pred` | **Plotted generated bars are heavily right-skewed (not mono-modal Gaussian as claimed in text)** |
| **Figure 8** | 23 | `fig.dist_len_2` | `dist/dist_length_our.pdf` | Length histogram | *Airbnb* | Real vs. TabDiT (padding pred) | Real blue peak (~8.2%) differs from Fig. 7 (~6.5%) |
| **Figure 9** | 23 | `fig.dist_len_3` | `dist/dist_length_diff_baseline_v2.pdf` | Signed-diff histogram | *Airbnb* (`child gt-cond`) | `W/o length pred` | Broad tent-shaped diff in $[-50, +48]$ |
| **Figure 10** | 23 | `fig.dist_len_4` | `dist/dist_length_diff_our_v2.pdf` | Signed-diff histogram | *Airbnb* (`child gt-cond`) | TabDiT (padding pred) | **Airbnb parent row $\mathbf{u}$ contains `n_sessions` (exact sequence length)** |
| **Figure 11** | 24 | `fig.samples_czech_real` | `samples/czech_real.png` | Qualitative sample | *PKDD'99 Financial* | Real (parent + 10 child rows) | Dates decomposed into `Year, Month, Day` |
| **Figure 12** | 24 | `fig.samples_czech_tabdit` | `samples/czech_tabdit.png` | Qualitative sample | *PKDD'99 Financial* (`child gt-cond`) | TabDiT | All 5-digit `balance` values end in `0.0` ($n=4$ truncation); balance arithmetic approximate |
| **Figure 13** | 25 | `fig.samples_czech_rtf` | `samples/czech_rtf.png` | Qualitative sample | *PKDD'99 Financial* (`child gt-cond`) | REaLTabFormer | Severely non-chronological dates |
| **Figure 14** | 25 | `fig.samples_airbnb_real` | `samples/airbnb_real.png` | Qualitative sample | **Claimed: *Airbnb* / Actual: *Rossmann*** | Real (parent + 10 child rows) | **MAJOR MISLABELING**: file/caption say *Airbnb*, image shows *Rossmann* (reverse-chronological `7/31..7/22`) |
| **Figure 15** | 25 | `fig.samples_airbnb_tabdit` | `samples/airbnb_tabdit.png` | Qualitative sample | **Claimed: *Airbnb* / Actual: *Rossmann*** | TabDiT (`child gt-cond`) | **MAJOR MISLABELING**: file/caption say *Airbnb*, image shows *Rossmann* |
| **Figure 16** | 26 | `fig.samples_airbnb_rtf` | `samples/airbnb_rtf.png` | Qualitative sample | **Claimed: *Airbnb* / Actual: *Rossmann*** | REaLTabFormer (`child gt-cond`) | **MAJOR MISLABELING**: file/caption say *Airbnb*, image shows *Rossmann* |
| **Figure 17** | 26 | `fig.samples_leaving_real` | `samples/leaving_real.PNG` | Qualitative sample | *Leaving* (unconditional) | Real (10 rows) | Timestamp split into 6 cols (`year..second`) |
| **Figure 18** | 26 | `fig.samples_leaving_tabdit` | `samples/leaving_tabdit.PNG` | Qualitative sample | *Leaving* (unconditional) | TabDiT (10 rows) | Strictly non-decreasing dates; coherent ATM MCC/amounts |
| **Figure 19** | 26 | `fig.samples_leaving_unittab` | `samples/leaving_unittab.PNG` | Qualitative sample | *Leaving* (unconditional) | AR Baseline (10 rows) | Non-chronological dates; filename `leaving_unittab.PNG`; `0.35` ATM withdrawal |
| *(Unref. v1)* | — | *(not included)* | `dist/dist_length_diff_baseline.pdf` | Signed-diff histogram | *Airbnb* | `W/o length pred` | Superseded by `_v2.pdf`; identical bars, x-label `(\tau_{sampled} - \tau_{real})` |
| *(Unref. v1)* | — | *(not included)* | `dist/dist_length_diff_our.pdf` | Signed-diff histogram | *Airbnb* | TabDiT | Superseded by `_v2.pdf`; identical bars, x-label `(\tau_{generated} - \tau_{real})` |

---

## Detailed Per-Figure Extraction

### Figure 1 — TabDiT Architecture Schematic (`Architettura_tabdit_v6.pdf`, Section 4, p. 5)
- **Caption (verbatim):** *"A schematic illustration of the denoising (a) and the VAE (b) network of TabDiT."*
- **Axes / Structure:** Two-panel architectural block diagram (no numeric axes).
- **Text/Caption Claims:**
  - Non-holistic per-row VAE encoder $\mathcal{E}_\phi$ compresses each individual tabular row $\mathbf{r}_1, \dots, \mathbf{r}_\tau$ and right-appended padding rows $\mathbf{p}, \dots, \mathbf{p}$ (up to $\tau_{\max}$) independently into latent sequence $\mathbf{s}_0 = [\mathbf{z}_1, \dots, \mathbf{z}_{\tau_{\max}}]$.
  - Forward diffusion forms $\mathbf{s}_t = \sqrt{\bar{\alpha}_t}\mathbf{s}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}_t$ and passes it to DiT blocks producing $\mathbf{F}_\theta(\mathbf{s}_t, t)$.
  - Timestep $t$ (via MLP) and parent row $\mathbf{u} = [w_1, \dots, w_h]$ (via Encoder $\mathcal{C}_\psi$) are summed and passed through an MLP outputting adaLN-Zero conditioning parameters $(\boldsymbol{\alpha}, \boldsymbol{\beta}, \boldsymbol{\gamma})$.
  - Panel (b): Row $\mathbf{r} = [v_1, \dots, v_k]$ enters $\mathcal{E}_\phi$ (`Mean Encoder` + `Var Encoder` two-tower structure) producing $\boldsymbol{\mu}$ and $\log\boldsymbol{\sigma}$; $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \cdot \boldsymbol{\epsilon}$ conditions autoregressive `Decoder` $\mathcal{D}_\varphi$ via `Cross Attention`, starting from `[Start]` and feeding generated field values $v_1, \dots$ back autoregressively.
- **Plot-Read Observations:**
  - Panel (a) writes the DiT output as $\mathbf{F}_\theta(\mathbf{s}_t, t)$ without explicitly including $\mathbf{u}$ as an argument despite showing the $\mathbf{u} \to \mathcal{C}_\psi \to (+)$ conditioning path.
  - Panel (b) abstracts away the variable-range decimal tokenization $Q$ and shows field-level outputs $v_1, \dots$ rather than sub-field digit tokens.
- **Scientific Claim:** Decomposing sequence synthesis into a row-level AR-decoded VAE plus a sequence-level DiT with explicit padding-row generation enables heterogeneous, variable-length tabular time-series diffusion.

---

### Figure 2 — Joint Ablation of Diffusion Steps $T$ and $\beta_{\max}$ (`ablation_beta_steps_v2.pdf`, Appendix D.3, p. 19)
- **Caption (verbatim):** *"Age2 dataset. Analysis of the influence of the number of diffusion time steps $T$ jointly with the $\beta_{max}$ value using the **MLD-TS ↓** metric."*
- **Axes:**
  - X-axis: `Diffusion steps` (4 evenly spaced discrete tick positions: `50`, `100`, `200`, `500`).
  - Y-axis: `MLD-TS` (range approx. `49.5` to `54.0`; major gridlines at `50, 51, 52, 53, 54`).
- **Dataset & Model:** *Age2* (unconditional generation); TabDiT across 4 values of $\beta_{\max} \in \{1, 2, 5, 10\}$ and 4 values of $T \in \{50, 100, 200, 500\}$.
- **Text/Caption Claims:**
  - Appendix D.3 (p. 18): *"using a relatively small number of diffusion steps (e.g., greater than 100) is sufficient to get good results, and that there is no significant improvement with very long trajectories. Conversely, a higher value of $\beta_{max}$, corresponding to a higher regularization of the latent space, improves the results. In all the datasets and tasks, we use 200 diffusion steps and $\beta_{max} = 5$."*
- **Plot-Read Values (`MLD-TS ↓`, visually read ±0.1; no error bars plotted — single run):**

| $\beta_{\max}$ (marker/color) | $T = 50$ | $T = 100$ | $T = 200$ | $T = 500$ |
| :--- | :---: | :---: | :---: | :---: |
| $\beta_{\max} = 1$ (blue circle) | ~50.3 | ~50.8 | ~51.5 | ~50.8 |
| $\beta_{\max} = 2$ (orange square) | ~53.5 | ~53.8 | ~51.1 | ~51.3 |
| $\beta_{\max} = 5$ (green triangle) | ~50.1 | ~50.9 | **~49.7** | ~52.0 |
| $\beta_{\max} = 10$ (red star) | ~52.0 | ~50.3 | ~50.1 | ~50.2 |

- **Plot-Read Anomalies / Notes:**
  - At the selected operating point ($\beta_{\max}=5, T=200$), `MLD-TS` dips slightly **below 50%** (~49.7%), illustrating finite-sample variance of raw CatBoost accuracy around the 50% chance level.
  - The curve for $\beta_{\max}=5$ is non-monotonic: it degrades sharply from ~49.7 at $T=200$ to ~52.0 at $T=500$ (worse than both $\beta_{\max}=1$ at ~50.8 and $\beta_{\max}=2$ at ~51.3). Similarly, at $T=50$, $\beta_{\max}=1$ (~50.3) outperforms both $\beta_{\max}=2$ (~53.5) and $\beta_{\max}=10$ (~52.0). Thus the empirical grid does not strictly support a monotonic improvement with $\beta_{\max}$ across all $T$, though $\beta_{\max}=10$ is the most stable for $T \ge 100$ (~50.1–50.3).
  - No standard deviations are shown (single seed/split), and note that on Table 1 (`Age2` single-run ablation) TabDiT is `50.8` whereas here at $(\beta_{\max}=5, T=200)$ it reads ~49.7.
- **Scientific Claim:** Justifies choosing $T = 200$ diffusion steps and $\beta_{\max} = 5$ across all datasets and tasks.

---

### Figures 3–6 — Numerical Field Distribution Comparison on *Airbnb* `secs_elapsed` (Appendix H.1, p. 22)
- **Shared Setup (Text, p. 21):** *Airbnb* dataset, numerical attribute `secs_elapsed` (text-reported range: `0` to `1.8M`, mean `3.3K`, SD $\approx$ `13K`). All four plots use a logarithmic x-axis with 50 fixed bins; y-axis shows percentage of tabular rows in each bin (`Nr of tabular row (perc.)`); legend: `Tabular row` — `real` (blue) vs. `generated` (orange).
- **Shared Real Distribution (Plot-Read):** Blue bars show a ~6.8% mass spike at $10^0$ (indicating zero/small values mapped near $10^0 = 1$ on the log axis), a gradual ramp from $10^1$ (~0.4%) to $10^2$ (~2.0%), a primary mode near $10^3$ (~6.0% in Figs. 3–5; ~6.4% in Fig. 6 due to slightly wider bin span), a secondary mode near $1.5\times 10^4$ (~3.1–3.5%), and a long right tail tapering to ~0.25% near $1.8\times 10^6$.

#### Figure 3 — `Quantize` (`dist/dist_numerical_quant.pdf`, p. 22)
- **Caption (verbatim):** *"Real and generated distributions of the values of the 'secs\_elapsed' attribute using Quantize as the numerical field value representation."*
- **Axes:** X = `secs_elapsed (log)` ($10^0$ to $\sim 2\times 10^6$); Y = `Nr of tabular row (perc.)` (0 to 30%).
- **Text Claims:** Equal-size quantization bins of **"360 seconds (1 hour)"**, decoded to bin center; struggles on small values which collapse into a few bins.
- **Plot-Read Values & Anomaly:**
  - **Zero** generated bars below $\sim 2\times 10^2$.
  - Massive artificial spike at **~28.8%** near $\sim 2\times 10^2$ (consistent with the bin center of $[0, 360] = 180$ s), second spike at **~11.3%** near $\sim 5.4\times 10^2$ (center of $[360, 720]$), third spike at **~8.5%** near $\sim 9\times 10^2$ (center of $[720, 1080]$). Above $10^3$, bars track the real distribution closely up to $1.8\times 10^6$.
  - **Paper-Internal Typo:** 360 seconds is **6 minutes**, not 1 hour (3,600 seconds); the plotted spike positions (~180, ~540, ~900 s) confirm the actual bin width was 360 seconds.
- **Scientific Claim:** Fixed-width quantization destroys resolution on small values in heavy-tailed/log-scale numerical columns.

#### Figure 4 — `Linear transf` (`dist/dist_numerical_reg.pdf`, p. 22)
- **Caption (verbatim):** *"Real and generated distributions of 'secs\_elapsed' using Linear transf."*
- **Axes:** X = `secs_elapsed (log)` ($10^0$ to $\sim 2\times 10^6$); Y = `Nr of tabular row (perc.)` (0 to ~12%).
- **Text Claims:** Under-samples the tails of the distribution.
- **Plot-Read Values:**
  - Generated distribution collapses completely into $[80, 2\times 10^5]$: **0%** below $\sim 80$ (completely missing the ~6.8% spike at $10^0$ and the entire lower tail) and **0%** above $\sim 2\times 10^5$ (missing the right tail up to $1.8\times 10^6$).
  - Severe over-concentration in the center: sharp peak of **~11.4%** near $\sim 550$ (nearly 2× the real peak ~6.0%), flanked by ~9.5% and ~8.5% bars and an elevated plateau of ~5.3–5.7% across $10^3$–$10^4$.
- **Scientific Claim:** TabSyn-style linear regression decoding fails on highly skewed, multi-order-of-magnitude numerical attributes.

#### Figure 5 — `Fixed digit seq` (`dist/dist_numerical_fixed_digit.pdf`, p. 22)
- **Caption (verbatim):** *"Real and generated distributions of 'secs\_elapsed' using Fixed digit seq."*
- **Axes:** X = `secs_elapsed (log)` ($10^0$ to $\sim 2\times 10^6$); Y = `Nr of tabular row (perc.)` (0 to ~7.3%).
- **Text Claims:** Sub-optimal compared to variable-range decimal representation due to longer fixed digit sequences increasing decoding error.
- **Plot-Read Values:**
  - Reproduces the $10^0$ spike accurately (~6.7% generated vs. ~6.8% real) and captures the bimodal shape, but exhibits noticeable per-bin distortion: overshoots the primary peak (~7.0% vs. ~6.0% near $10^3$) and secondary peak (~4.3% vs. ~3.1% near $1.5\times 10^4$), under-samples $10^1$–$10^2$ (~0.2–1.4% vs. ~0.4–2.1%), and **drops to ~0% above $\sim 5\times 10^5$**, missing the extreme right tail ($5\times 10^5$–$1.8\times 10^6$).
- **Scientific Claim:** REaLTabFormer's fixed-length zero-padded digit representation suffers elevated decoding error and right-tail loss relative to variable-range decimal coding.

#### Figure 6 — `variable-range decimal representation` (`dist/dist_numerical_our.pdf`, p. 22)
- **Caption (verbatim):** *"Real and generated distributions of 'secs\_elapsed' using variable-range decimal representation."*
- **Axes:** X = `secs_elapsed (log)` ($10^0$ to $10^7$); Y = `Nr of tabular row (perc.)` (0 to ~7.2%).
- **Text Claims:** Most accurate reproduction of numerical values across all four tested representations.
- **Plot-Read Values:**
  - Tight bin-by-bin alignment across the full 6+ orders of magnitude: $10^0$ spike (~6.85% gen vs. ~6.75% real), primary peak (~6.5% gen vs. ~6.4% real near $10^3$), secondary peak (~3.6% gen vs. ~3.5% real near $1.5\times 10^4$), and intact right tail out to $\sim 1.8\times 10^6$ (~0.23% gen vs. ~0.25% real).
  - Note: X-axis shows tick `10^7` (unlike Figs. 3–5 ending at `10^6`), and the real blue primary peak shifts slightly from ~6.0% (Figs. 3–5) to ~6.4% (Fig. 6), suggesting slightly different log-bin edges/max range in the plotting script (possibly caused by an outlier generated value slightly above the real max, though no visible bar appears beyond $\sim 2\times 10^6$).
- **Scientific Claim:** TabDiT's variable-range decimal representation ($n=4$ digits + magnitude prefix $O$) faithfully reproduces heavy-tailed numerical distributions spanning six orders of magnitude.

---

### Figures 7–10 — Time Series Length Distribution & Conditional Length Error on *Airbnb* (Appendix H.2, p. 23)

#### Figure 7 — Length Distribution, `W/o length pred` (`dist/dist_length_baseline.pdf`, p. 23)
- **Caption (verbatim):** *"Distribution of the lengths of the real and the generated time series, using W/o length pred method."*
- **Axes:** X = `Time serie length` (0 to 50); Y = `Nr of time series (perc.)` (0 to ~8.2%). Legend: `Time serie` — `real` (blue), `generated` (orange).
- **Text Claims (Sec. 5.2 p. 8 & App. H.2 p. 23):** Sequence length is randomly sampled from a **"mono-modal Gaussian distribution fitted on the length of the training time series"**.
- **Plot-Read Values & CRITICAL ANOMALY:**
  - Real (blue) starts near length 2 (peak **~6.5%**), drops to ~3.3–3.9% at lengths 3–9, and decays to ~0.6–1.6% at lengths 40–50.
  - **ANOMALY — NOT A MONO-MODAL GAUSSIAN:** The plotted generated (orange) histogram is **heavily right-skewed**, NOT a bell-shaped mono-modal Gaussian! It has a bar of **~2.9%** at length ~1–2, a sharp spike of **~7.8%** at length ~2–3, and decays monotonically down to ~1.1% at length 50 (roughly tracking the empirical right-skewed shape with noticeable bin-to-bin noise, e.g., ~2.1% at length 32 vs. ~1.5% real). Either the `W/o length pred` implementation actually sampled from a clipped/truncated distribution or empirical/KDE distribution rather than a plain Gaussian, or the plotted file does not match the Gaussian description in the text. (Flagged for Stage 2 code audit.)
- **Scientific Claim:** Independent length sampling reproduces the marginal length distribution less accurately than explicit `[EoS]` padding prediction.

#### Figure 8 — Length Distribution, TabDiT Padding Prediction (`dist/dist_length_our.pdf`, p. 23)
- **Caption (verbatim):** *"Distribution of the lengths of the real and the generated time series, using our padding row generation (sec. 4.2)."*
- **Axes:** X = `Time serie length` (0 to 50); Y = `Nr of time series (perc.)` (0 to ~8.5%). Legend: `Time serie` — `real` (blue), `generated` (orange).
- **Plot-Read Values:**
  - Very close bin-by-bin match across lengths 2–50: peak at length ~2 (**~8.2%** real vs. **~8.0%** generated), secondary features around length 6–7 (~3.7% real / ~3.8% gen) and length 13–14 (~3.5% real / ~3.45% gen), tapering to ~0.6–0.9% at lengths 48–50. Small ~0.2% generated bar at length 1 (real = 0%).
  - Note: The `real` blue histogram peak at length ~2 is **~8.2%** in Figure 8 versus **~6.5%** in Figure 7 (likely different bin widths/edges or different test split runs).
- **Scientific Claim:** Explicit `[EoS]` padding-row prediction accurately reproduces the marginal sequence-length distribution.

#### Figure 9 — Conditional Length Difference, `W/o length pred` (`dist/dist_length_diff_baseline_v2.pdf`, p. 23)
- **Caption (verbatim):** *"Distribution of the differences between the real and the generated time series lengths when using W/o length pred."*
- **Axes:** X = `Time serie length difference` ($\tau_{\hat{\mathbf{x}}} - \tau_{\mathbf{x}}$), range `-50` to `+50`; Y = `Nr of time series (perc.)` (0 to ~5.2%).
- **Dataset & Task:** *Airbnb*, `child gt-cond` (conditioned on real parent rows $\mathbf{u}$).
- **Plot-Read Values:**
  - Broad, approximately symmetric triangular/Laplace-like histogram spanning $[-50, +48]$: peak **~5.0%** right at `0` (adjacent bins ~4.8% and ~4.7%), tapering to ~2.4–2.8% at $\pm 20$ and ~0.5–0.9% at $\pm 40$.
  - Note on unreferenced asset `dist/dist_length_diff_baseline.pdf`: Visually identical bar heights; only the x-axis label differs (`\tau_{sampled} - \tau_{real}` vs. `\tau_{\hat{x}} - \tau_x` in `_v2.pdf`).
- **Scientific Claim:** Sampling sequence length independently of the conditioning parent row $\mathbf{u}$ yields huge per-entity length mismatches.

#### Figure 10 — Conditional Length Difference, TabDiT Padding Prediction (`dist/dist_length_diff_our_v2.pdf`, p. 23)
- **Caption (verbatim):** *"Distribution of the differences between the real and the generated time series lengths when using padding row prediction."*
- **Axes:** X = `Time serie length difference` ($\tau_{\hat{\mathbf{x}}} - \tau_{\mathbf{x}}$), range `-50` to `+50`; Y = `Nr of time series (perc.)` (0 to ~98%, ticks `0, 20, 40, 60, 80`).
- **Dataset & Task:** *Airbnb*, `child gt-cond`.
- **Plot-Read Values & CRITICAL CONTEXT:**
  - Essentially a Dirac delta at zero: **~93–94%** of time series fall in the single bin right at $[0, +2)$ (error `0` or `+1`), **~5%** in $[-2, 0)$ (error `-1`), and virtually **0%** outside $[-2, +2]$.
  - **CRITICAL CAVEAT (from Appendix D.1, p. 16):** The *Airbnb* parent table $\mathbf{u}$ explicitly includes the attribute **`n_sessions`** (*"which indicates the number of sessions opened by a user"*), i.e., the exact length of the child sequence! Therefore, under `child gt-cond`, TabDiT receives the ground-truth length directly inside its conditioning vector $\mathbf{u}$. Figure 10 proves that TabDiT's `[EoS]` padding mechanism faithfully obeys a length-bearing conditioning input, rather than inferring length solely from indirect demographics.
  - Note on unreferenced asset `dist/dist_length_diff_our.pdf`: Visually identical bar heights; only x-axis label differs (`\tau_{generated} - \tau_{real}` vs. `\tau_{\hat{x}} - \tau_x` in `_v2.pdf`).
- **Scientific Claim:** Jointly predicting `[EoS]` padding rows allows TabDiT to condition generated sequence length accurately on parent attributes $\mathbf{u}$.

---

### Figures 11–19 — Qualitative Generated Time Series Examples (Appendix H.3, pp. 24–26)

#### Figures 11–13 — *PKDD'99 Financial* (`child gt-cond`, pp. 24–25)
All three figures condition on the same real parent table row (`district_id=61`, `frequency=POPLATEK MESICNE`, `city=Trebic`, `region=south Moravia`, `year=94`, `month=6`, `day=17`) and show the first 10 child rows (`Year, Month, Day, type_trans, operation, k_symbol, amount_trans, balance`).
- **Figure 11 (`samples/czech_real.png`, p. 24 — Real):**
  - Caption: *"PKDD'99 Financial dataset: an example of a **real time series** and its corresponding real parent table row."*
  - Plot-read details: Strictly chronological dates from `96-10-08` to `96-11-12`; exact decimal precision (`13818.0`, `48891.9`, `14.6`, `170.3`); exact running-balance accounting (e.g., `48891.9 - 3757.0 = 45134.9`; `45134.9 - 4440.0 = 40694.9`; `31814.9 + 170.3 - 14.6 = 31970.6`); missing categoricals rendered as `None`.
- **Figure 12 (`samples/czech_tabdit.png`, p. 24 — TabDiT):**
  - Caption: *"PKDD'99 Financial dataset: an example of a **generated time series** conditioned on a ground truth parent table row using TabDiT."*
  - Plot-read details: Strictly chronological dates from `96-02-18` to `96-03-31` (including valid leap-year date `96-02-29`!). Realistic monthly fee/interest pairing at month-end (`SLUZBY 14.6` + `UROK 80.5/87.5` on `2/29` and `3/31`, consistent with `POPLATEK MESICNE`). Note also blank `k_symbol` on row 5 (`PREVOD NA UCET`).
  - **Plot-read artifacts:** (1) Every single 5-digit `balance` value (`19090.0, 16690.0, 16750.0, 16750.0, 14410.0, 20790.0, 20420.0, 26530.0, 26690.0, 26700.0`) ends in `0.0` — a direct visible signature of TabDiT's $n=4$ significant-digit truncation! (2) Running-balance accounting is only approximate: e.g., `19090.0 - 2800.0 = 16290.0` (generated `16690.0`, off by +400), and row 3 withdraws `14.6` yet `balance` rises by `+60.0` (`16690.0 -> 16750.0`).
- **Figure 13 (`samples/czech_rtf.png`, p. 25 — REaLTabFormer):**
  - Caption: *"PKDD'99 Financial dataset: an example of a **generated time series** conditioned on a ground truth parent table row using REaLTabFormer. The sequence of the dates is not chronologically ordered."*
  - Plot-read details: Dates jump non-monotonically (`96-11-07 -> 96-12-16 -> 96-12-02 -> 96-11-14 -> 97-01-06 -> 96-12-07 -> 96-12-06 -> 97-04-05 -> 97-01-11 -> 96-10-03`); balances jump erratically (`13675.2 -> 19801.2 -> ... -> 66265.1 -> 19241.6`), though tenths digits are preserved by fixed-digit encoding.
- **Scientific Claim:** TabDiT preserves chronological ordering and transactional structure on *PKDD'99 Financial*, whereas REaLTabFormer fails to keep dates monotonically ordered.

#### Figures 14–16 — **MISLABELED AS *Airbnb*, ACTUALLY *Rossmann*** (`child gt-cond`, pp. 25–26)
- **MAJOR PAPER-INTERNAL ERROR:** Section H.3 text (p. 24), all three filenames (`airbnb_real.png`, `airbnb_tabdit.png`, `airbnb_rtf.png`), and all three figure captions claim these show the ***Airbnb* dataset**. **Visually, all three images actually display the *Rossmann* store sales dataset!**
  - Actual parent row shown in all three images (9 fields — matching *Rossmann* in Table 9): `CompetitionDistance=1420.0`, `Promo2SinceWeek=40.0`, `CompetitionOpenSinceYear=2012.0`, `CompetitionOpenSinceMonth=10.0`, `Promo2SinceYear=2014.0`, `StoreType=a`, `Assortment=a`, `PromoInterval="Jan,Apr,Jul,Oct"`, `Promo2=1`.
  - Actual time-series columns shown in all three images (9 rendered columns = 8 logical fields in Table 9): `Open, Promo, StateHoliday, SchoolHoliday, DayOfWeek, Customers, Sales, Date_month, Date_day`.
- **Figure 14 (`samples/airbnb_real.png`, p. 25 — Real *Rossmann*):**
  - Caption (verbatim): *"Airbnb dataset: an example of a **real time series** and a real parent table row."*
  - Plot-read details: 10 rows in **reverse chronological order** (`Date_month=7`, `Date_day=31, 30, 29, 28, 27, 26, 25, 24, 23, 22` — matching raw Kaggle Rossmann CSV ordering!), `DayOfWeek` stepping backwards `5, 4, 3, 2, 1, 7, 6, 5, 4, 3`, Sunday `7/26` closed (`Open=0, Promo=0, Customers=0.0, Sales=0.0`), `Promo=1` on Mon–Fri `7/27–7/31` and `0` on `7/22–7/26`, `StateHoliday=0`, `SchoolHoliday=0` throughout; `Customers` in `491.0–753.0`, `Sales` in `4603.0–8528.0`.
- **Figure 15 (`samples/airbnb_tabdit.png`, p. 25 — TabDiT *Rossmann*):**
  - Caption (verbatim): *"Airbnb dataset: an example of a **generated time series** conditioned on a ground truth parent table row using TabDiT."*
  - Plot-read details: Exact reverse-chronological date sequence `7/31..7/22`, exact `DayOfWeek` cycle `5..1, 7, 6..3`, exact Sunday closure (`7/26: Open=0, Customers=0.0, Sales=0.0`), exact `Promo` schedule (`1` on `7/27–7/31`, `0` on `7/22–7/26`), `SchoolHoliday=0` throughout; plausible `Customers` (`371.0–596.0`) and `Sales` (`3722.0–7502.0`).
- **Figure 16 (`samples/airbnb_rtf.png`, p. 26 — REaLTabFormer *Rossmann*):**
  - Caption (verbatim): *"Airbnb dataset: an example of a **generated time series** conditioned on a ground truth parent table row using REaLTabFormer."*
  - Plot-read details: Exact reverse-chronological dates `7/31..7/22`, exact `DayOfWeek` cycle, Sunday `7/26` closed (`Open=0, Customers=0, Sales=0`), matching `Promo` schedule, `SchoolHoliday=1` on weekdays (`7/27–7/31`, `7/22–7/24`) and `0` on Sat/Sun (`7/25–7/26`). Notice `Customers` and `Sales` are formatted as integers (`732`, `10200`) rather than `.0` floats, and `Sales/Customers` ratio fluctuates more widely (e.g., `785` customers -> `5642` sales vs. `732` -> `10200`).
- **Scientific Claim (Intended):** Visual comparison of conditional generation on a second dataset (intended as *Airbnb*, actually showing *Rossmann*). Also reveals **critical pipeline evidence**: *Rossmann* time series in TabDiT are fed in **reverse chronological order** (`July 31` down to `July 22`) with `Date` split into `Date_month` and `Date_day`.

#### Figures 17–19 — *Leaving* (Unconditional Generation, p. 26)
All three figures display 10 rows of a single bank client's transaction sequence across 11 rendered columns (`year, month, day, hour, minute, second, channel_type, trx_category, currency, MCC, amount` — corresponding to Table 9's 6 logical fields: 1 date/time split into 6 columns + 4 categorical + 1 numerical).
- **Figure 17 (`samples/leaving_real.PNG`, p. 26 — Real):**
  - Caption: *"Leaving (unconditional task): an example of a **real time series**."*
  - Plot-read details: Strictly non-decreasing timestamps from `2017-07-10 00:00:00` to `2017-08-11 00:00:00` (one non-midnight timestamp `04:59:42`); constant `channel_type=type1` and `currency=810`; `POS` transactions with retail MCCs (`5211, 5999, 5411, 5691, 7922`) and `WD_ATM_PARTNER` with `MCC=6011` and `amount=7000.00`.
- **Figure 18 (`samples/leaving_tabdit.PNG`, p. 26 — TabDiT):**
  - Caption: *"Leaving (unconditional task): an example of a **generated time series** using TabDiT."*
  - Plot-read details: Strictly non-decreasing timestamps from `2017-04-20` to `2017-05-22`; constant `channel_type=type2` and `currency=810`; coherent ATM withdrawals (`WD_ATM_ROS`, `WD_ATM_OTHER`) paired with `MCC=6011` and round amounts (`1000.0, 2100.0, 2400.0`), including realistic HMS timestamps (`14:41:43`, `19:08:06`); `POS` amounts with single decimal (`857.1`, consistent with $n=4$ significant digits).
- **Figure 19 (`samples/leaving_unittab.PNG`, p. 26 — AR Baseline):**
  - Caption: *"Leaving (unconditional task): an example of a **generated time series** using AR baseline. The sequence of the dates is not chronologically ordered."*
  - Plot-read details: Filename `leaving_unittab.PNG` confirms the AR Baseline is internally built from UniTTab's hierarchical architecture. Dates jump backwards twice: `2017-04-26 -> 2017-04-08` and `2017-05-22 -> 2017-05-18`. Semantic anomalies also appear: rows 9–10 label `WD_ATM_ROS` with non-ATM MCCs (`5912`, `3381`) and `amount = 0.35` on an ATM withdrawal. Note also that `amount = 0.35` (value $< 1$) is generated by the variable-range decimal decoder even though Section 4.1 only defines $m \in \{0, \dots, 9\}$ (implying negative/extended exponents in implementation, to verify in Stage 2).
- **Scientific Claim:** In unconditional generation, TabDiT preserves chronological ordering and cross-field semantic coherence, whereas the strong autoregressive hierarchical baseline violates temporal monotonicity.
