# Audit: MarathonTS (`05_marathonts`)

- **Paper ID:** `05_marathonts`
- **Category:** Category A — Benchmarks & Evaluation Frameworks (#5 in Master Roster)
- **Audit Status:** **Stage 1 Complete (Paper-Only Extraction)** — Strict Paper-First, Repo-Second rule enforced (no GitHub/Hugging Face/web fetches performed).
- **Source Files Read:** Local arXiv bundle (`arxiv_meta.xml`, `2611.18190v1.pdf`, `tex_src/main.tex`, `tex_src/00README.json`, `tex_src/arxiv.sty`, `tex_src/references.bib`, `tex_src/sections/00_abstract.tex`–`10_conclusion.tex`, `tex_src/sections/appendix.tex`, and all 17 figure PDFs in `tex_src/figures/`).

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance (Paper-Claimed)

- **Title:** *MarathonTS: A Benchmark of Long Synthetic Time Series from Window Assembly and Long-Series Generators*
- **Short Title:** *MarathonTS: Long Synthetic Time Series*
- **Authors:** Ilyas Varshavskiy (ORCID `0000-0003-4924-2097`, corresponding author: `ilyas.varshavskiy@zypl.ai`), Sergey Shulgin, Shuhrat Khalilbekov, Bonu Boboeva, Azizjon Azimi
- **Affiliation:** zypl.ai (`https://zypl.ai/`, paper footnote)
- **Exact arXiv ID & Version:** `arXiv:2611.18190v1` (`cs.LG`), published `2026-11-13T13:58:32Z` (49 pages; `pdflatex`, TeX Live 2025)
- **Venue / Year:** arXiv Preprint, November 2026 (no peer-reviewed venue claimed)
- **Exact BibTeX:** Saved verbatim in [`citation.bib`](citation.bib) (`varshavskiy2026marathonts`).
- **Paper-Claimed Software, Data & Artifact Resources** *(recorded strictly as paper claims; NOT accessed or verified in Stage 1)*:
  - **Release:** `1.0.0` (Git tag `v1.0.0`)
  - **Install command:** `pip install marathonts`
  - **Code repository:** `https://github.com/zypl-ai/MarathonTS` (claimed licence: Apache-2.0)
  - **Data / Unit Artifacts:** `https://huggingface.co/datasets/zyplai/MarathonTS` (unit files under tag `v1.0.0`: series, pools, open generator weights, fidelity, utility metrics & predictions, labels; excluding ETTh1/PJME derived artifacts, proprietary code/weights, and downstream model weights)
  - **Interactive Leaderboard:** `https://huggingface.co/spaces/zyplai/MarathonTS`
  - **Documentation:** `https://zypl-ai.github.io/MarathonTS`
  - **Compute infrastructure footnote:** Main run executed on 1× NVIDIA H200 via `darya.ai` (`https://www.greendarya.ai/`)
- **Protocol Freeze & Internal Commit Provenance (Paper-Claimed):**
  - Analysis protocol (`docs/HYPOTHESES.md`) frozen at internal commit `7fea7530` on **21 October 2026**, prior to the main run.
  - **Main run** (all paper results unless stated): internal commit `365232d6` (23 October 2026), executed **24–26 October 2026** on `1× NVIDIA H200 (143 GB)`, 192 CPU cores, Ubuntu 22.04.5, driver `580.173.02`, Python `3.12.13`, PyTorch `2.9.1`, TensorFlow `2.20.0`.
  - **Replication run** (reproducibility check of 16 VAE/open methods, 13 ranked): completed on **21 October 2026** (before the freeze; results recorded in commit `7fea7530`) on `1× NVIDIA L4 (24 GB)`, 12 CPU cores, Google Colab (Linux 6.6).
  - Post-freeze exploratory amendments documented in `docs/PROTOCOL_AMENDMENTS.md` (reading leaderboard by tier, rank-bootstrap tie sharing, RQ3 wording, supplementary checks in Section 8.5).
- **Disclosures (Main Tex):**
  - *Competing interests:* All authors are employed by zypl.ai. Three evaluated components are proprietary zypl.ai methods under development (`zseries`, `zEDGE`, `zEDGE_TS`) whose code/weights are NOT released and whose third-party reproduction is impossible.
  - *Use of generative AI:* Claude (Anthropic) was used to help write/review code, edit text, and prepare figures.

---

### 1.2 Benchmark & Paradigm Summary

- **Core Research Question:** How to generate a **single long continuous synthetic time series** (length $K \cdot T$, approximately as long as the training series) when generative models are typically trained on short fixed windows ($T = 168$ h = 1 week): compare **(1) Window Assembly** from a fixed pool of $N$ short generated windows (deciding window selection, ordering, and seam processing) against **(2) Direct Long-Series Generators** (autoregressive diffusion infilling, zero-shot pretrained forecasting foundation models, and proprietary latent-sequence generation) under one unified evaluation and statistical protocol.
- **Data Scope & Type Contract:**
  - **Strictly univariate hourly continuous target** $x_1, \dots, x_n$, encoded together with 2 cyclic calendar channels (`sin` and `cos` of hour-of-week $w_t \in \{0,\dots,167\}$) into shape $(L, 3)$ in $[0, 1]^3$.
  - **Out of scope (explicitly stated in Section 9):** Multivariate series, non-hourly frequencies, irregular sampling, exogenous covariates, mixed-type/categorical tabular columns, and multi-entity/relational schemas.
- **Window Size & Horizon Length Contract:**
  - Fixed training window length: **$T = 168$ hours** (1 week, capturing daily and weekly cycles, nothing longer).
  - Target generated series length: **$L_{\mathrm{syn}} = K \cdot T$**, where $K = \operatorname{round}(n_{\mathrm{train}} / T)$.
  - In **profile `min`** (used for both published runs) and **`mid`**: last $10{,}000$ hours of each dataset, split 50/25/25 with 168 h embargoes $\Rightarrow n_{\mathrm{train}} = 5{,}000$, $K = 30$, **$L_{\mathrm{syn}} = 5{,}040$ hours** ($\approx 7$ months).
  - In **profile `max`** (not executed in the paper): full series, split 60/20/20 with 168 h embargoes $\Rightarrow K \in [62, 519]$ ($10{,}416$ to $87{,}192$ hours).
- **Complete Inventory of All 30 Evaluated Methods (`2 × 12 + 6 = 30`; 24 Ranked, 6 Unranked):**
  - **Two Window-Pool Generators** ($N = \max(300, 2K) = 300$ windows per `(dataset, seed)` in `min`):
    1. **Open `vae` (`tsgm_vae`):** Convolutional $\beta$-VAE (`tsgm` `vae_conv5` + `BetaVAE`, TensorFlow 2.20 / Keras 3 / `tsgm 0.1.0`, no PyTorch). Latent dim 16, $\beta = 2$, loss = reconstruction $+ \beta \cdot \mathrm{KL}$, Adam lr $10^{-3}$, batch 64, up to 400 epochs, min 150 epochs before early stopping (patience 50 on holdout loss evaluated with $z = \mu$, best weights restored), sigmoid decoder. Pool sampled from shrunk prior $z \sim \mathcal{N}(0, 0.5^2 I)$, post-processed with `NaN -> 0.5, clip to [0, 1]`. Trained **once per dataset** in `min` (seeds vary pool sampling only); retrained per seed in `mid`/`max`. *(Parameter count not reported in paper.)*
    2. **Proprietary `zedge` (`zEDGE`):** zypl.ai black-box window generator; trained on core windows only; returns $N = 300$ windows in the same 3 channels. Architecture, code, and weights NOT released.
  - **Group A — 9 Window Selection & Ordering Assemblers** (each selects $K$ of $N$ windows without repetition; run on BOTH pools $\Rightarrow 18$ methods, all 18 ranked; generic seam cost = Euclidean distance between last point of window $i$ and first point of window $j$ across all 3 channels):
    1. `<pool>_rand` — $K$ random windows in random order (control; `rand_b` second independent random path added only in `mid`/`max`).
    2. `<pool>_greedy` — Nearest neighbour by seam jump from a random starting window.
    3. `<pool>_atsp` — Asymmetric TSP over all $N$ windows solved via Lin–Kernighan–Helsgaun (`elkai`), extracting cheapest $K$-window contiguous run.
    4. `<pool>_pctsp` — Prize-collecting TSP via OR-Tools ($\le 2{,}000$ solutions or 60 s limit per unit), jointly choosing which $K$ windows and their order.
    5. `<pool>_mbb` — Matched-block bootstrap Markov chain on the pool: $P(i \to j) \propto \exp(-\tfrac{1}{2}(d_{ij}/h)^2)$ with bandwidth $h = \text{median jump}$.
    6. `<pool>_knn` — $k$-NN resampling among $k = \operatorname{round}(\sqrt{N})$ nearest next windows by first point, weighted $\propto 1/\text{rank}$.
    7. `<pool>_quilting` — 1D Image Quilting: 12-point overlap, randomly pick among windows within $1.1\times$ best overlap error, cut at minimum-error point.
    8. `<pool>_herding` — Kernel herding greedily selecting $K$ windows minimising MMD to real training windows (using every 4th point of a window as features), placed in **random order** (isolates selection from ordering).
    9. `<pool>_zseries` *(proprietary zypl.ai)* — Black-box assembler; code and description NOT released. **Critical asymmetry:** uniquely uses task U2.1 train thresholds (frozen on train), which no open assembler uses.
  - **Group B — 3 Seam Joiners** (applied on the ordered `<pool>_zseries` path in `min`/`mid` $\Rightarrow 6$ methods, **excluded from rankings** in `min`; in `max`, applied to every assembler except `rand` and `quilting`; overlap = 12 points; requests $>K$ windows then truncates to $K \cdot T$):
    10. `<pool>_zseries_xfade` — Hann-window crossfade over 12-point overlap.
    11. `<pool>_zseries_wsola` — WSOLA: shift next window up to 12 points to maximize overlap correlation, then crossfade.
    12. `<pool>_zseries_quilt` — Minimum-difference boundary cut within 12-point overlap.
    *(Note: The three joiner implementations are open, but in profile `min` their evaluated paths come from proprietary `zseries`, so reproducing the exact published Group B rows requires `zseries`.)*
  - **Group C — 6 Direct Long-Series Generators** (no pool; all 6 ranked):
    13. `diffusion_ts` *(open)* — Official Diffusion-TS (`Config/etth.yaml` adapted to $T=168$), trained on core windows $(T, 3)$, official recipe (18,000 steps, batch 128 × grad accum 2, Adam warmup $10^{-5} \to 8\cdot 10^{-4}$ over 500 steps + plateau decay, EMA) with two deviations: early stopping on holdout and **50 DDIM steps** (vs. official 200). Generation: Window 1 infills value with imposed calendar starting at random hour-of-week per seed; Window $m+1$ conditions on last $T/2 = 84$ generated values and infills remaining 84 with continuing calendar. Trained **once per dataset** in `min`/`mid`, per seed in `max`.
    14. `chronos` *(open)* — Zero-shot `amazon/chronos-t5-small` (revision `a971ba2`, Nov 2025; `chronos-t5-base` in `max`), context = last 512 train values (real units), default sampling of 1 trajectory in 64-point chunks appended to sliding 512-point context; continues real train calendar. Excluded on Electricity & PM2.5 (leakage).
    15. `timesfm` *(open, non-commercial weights)* — Zero-shot `google/timesfm-3.0-pytorch` (`timesfm 3.0.2`, pinned revision), context = full train (up to 15,360 steps), **deterministic median forecast** in 1 pass (0 seams; zero between-seed variance); continues real train calendar. Excluded on Household, PM2.5, Bitcoin (leakage).
    16. `timestral` *(open)* — Zero-shot `mistralai/Timestral-209M` (pinned revision), context = full train (up to 32,768 steps), **deterministic median forecast** in 1,024-step blocks with median fed back (4 seams in `min`; zero between-seed variance); continues real train calendar. Post-training real data undisclosed (`unknown`, kept on all 9 datasets).
    17. `zedge_ts_long` *(proprietary zypl.ai)* — Latent-space sequence model trained on `zEDGE` latents (1 model/dataset shared across seeds and with `zedge_ts_ar`); block inpainting of 12 latent vectors conditioned on last 3 of previous block; decoded to windows overlapping by $T/2$ and cosine-crossfaded (58 seams). Code/weights NOT released.
    18. `zedge_ts_ar` *(proprietary zypl.ai)* — Same trained `zEDGE_TS` model sampled autoregressively (1 latent vector at a time conditioned on preceding 11), decoded and cosine-crossfaded identically (58 seams). Code/weights NOT released.
  - **Open vs. Proprietary Breakdown of the 30 Main-Run Methods:**
    - **12 fully open end-to-end methods:** 8 open VAE assemblers (`vae_rand`, `vae_greedy`, `vae_atsp`, `vae_pctsp`, `vae_mbb`, `vae_knn`, `vae_quilting`, `vae_herding`) + 4 open long-series generators (`diffusion_ts`, `chronos`, `timesfm`, `timestral`).
    - **18 methods relying on proprietary zypl.ai code/weights:** all 12 `zEDGE`-pool methods + 2 `zEDGE_TS` methods + `vae_zseries` + 3 `vae_zseries_{xfade,wsola,quilt}` joiner variants.
    - *(Software diagrams Figs. 12–13 also list optional pool generators `sdv_par` and `real_windows` in `generators/`, which were NOT run in the paper's 30-method study.)*

---

### 1.3 Complete Inventory of Tables & Figures

#### All 22 Tables (Extracted Verbatim into `tables_paper/table_01.csv` – `table_22.csv`)

Every CSV was programmatically verified against the raw `.tex` files for exact numeric and cell-by-cell fidelity.

| Table # | PDF Page | Section | LaTeX Label | CSV File | Rows | Category / Content |
| :---: | :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | p. 6 | Sec 3.2 | `tab:datasets` | [`table_01.csv`](tables_paper/table_01.csv) | 9 | Dataset catalog: targets, source steps, hourly lengths, $K$ (`max` vs `min`/`mid`) |
| **Table 2** | p. 14 | Sec 5.1 | `tab:fidelity` | [`table_02.csv`](tables_paper/table_02.csv) | 12 | 12 fidelity metric groups (F1–F12, 83 metrics total) |
| **Table 3** | p. 19 | Sec 6.2 | `tab:criteria` | [`table_03.csv`](tables_paper/table_03.csv) | 10 | Ranking hierarchy criteria (6 Fidelity, 2 Utility, 2 Separate) |
| **Table 4** | p. 25 | Sec 8.2 | `tab:leaderboard` | [`table_04.csv`](tables_paper/table_04.csv) | 24 | **Empirical:** Overall leaderboard (main run, `min`, H200, 9 datasets, 10 seeds, all 24 ranked methods) |
| **Table 5** | p. 26 | Sec 8.4 | `tab:confirmatory` | [`table_05.csv`](tables_paper/table_05.csv) | 10 | **Empirical:** Pre-specified confirmatory family C1–C4 (U2.1 ROC AUC & U2.6 $h=24$ MASE, linear, OOT) |
| **Table 6** | p. 35 | App A | `tab:app-datasets` | [`table_06.csv`](tables_paper/table_06.csv) | 9 | Dataset sources, licences, citations, derived-artifact release status |
| **Table 7** | p. 36 | App A | `tab:app-leakage` | [`table_07.csv`](tables_paper/table_07.csv) | 9 | Pretrained model leakage audit (Chronos, TimesFM 3.0, Timestral × 9 datasets) |
| **Table 8** | p. 36 | App B | `tab:app-methods` | [`table_08.csv`](tables_paper/table_08.csv) | 18 | Complete specification & hyperparameters of all 30 methods (via `<pool>` ∈ `{vae, zedge}`) |
| **Table 9** | p. 38 | App C | `tab:app-metrics` | [`table_09.csv`](tables_paper/table_09.csv) | 66 | Full list of 66 fidelity metric IDs (83 outputs) & exact computation rules |
| **Table 10** | p. 40 | App D | `tab:app-calendar` | [`table_10.csv`](tables_paper/table_10.csv) | 13 | **Empirical (Suppl.):** Decoded calendar step-+1 accuracy & within-piece error (main & replication) |
| **Table 11** | p. 40 | App E | `tab:app-tasks` | [`table_11.csv`](tables_paper/table_11.csv) | 9 | 9 downstream task groups (U2.1–U2.9, 14 tasks total) & primary metrics |
| **Table 12** | p. 41 | App F | `tab:app-protocol` | [`table_12.csv`](tables_paper/table_12.csv) | 7 | Components frozen in `docs/HYPOTHESES.md` on 21 Oct 2026 |
| **Table 13** | p. 41 | App G | `tab:app-chance` | [`table_13.csv`](tables_paper/table_13.csv) | 6 | Chance-level imputation rules for failed/single-class utility cells |
| **Table 14** | p. 42 | App H | `tab:app-c1` | [`table_14.csv`](tables_paper/table_14.csv) | 7 | **Empirical (Suppl.):** C1 omnibus sensitivity (chi-square vs. permutation $p$; Friedman vs. Skillings–Mack; main & replication) |
| **Table 15** | p. 42 | App I | `tab:app-absolute` | [`table_15.csv`](tables_paper/table_15.csv) | 10 | **Empirical (Suppl.):** Absolute scores (TRTR, median TSTR, best TSTR & method) on U2.1 & U2.6 ($h=24$) |
| **Table 16** | p. 43 | App J | `tab:app-seams` | [`table_16.csv`](tables_paper/table_16.csv) | 30 | **Empirical (Suppl.):** F5.6 seam change-point share vs. circular-shift chance level across all 30 methods |
| **Table 17** | p. 44 | App K | `tab:app-memorisation` | [`table_17.csv`](tables_paper/table_17.csv) | 39 | **Empirical (Suppl.):** Signed log DCR ratio, near-copy share & exact copies for 30 methods + real OOT + 8 copy/noise controls |
| **Table 18** | p. 45 | App L | `tab:app-ties-example` | [`table_18.csv`](tables_paper/table_18.csv) | 3 | Worked example of non-transitive noise-aware vs. ordinary ranks ($e=1$) |
| **Table 19** | p. 45 | App L | `tab:app-ties-plain` | [`table_19.csv`](tables_paper/table_19.csv) | 8 | **Empirical:** Rank/tier differences between noise-aware and ordinary average ranks (main & replication) |
| **Table 20** | p. 46 | App M | `tab:app-tier` | [`table_20.csv`](tables_paper/table_20.csv) | 37 | **Empirical:** One-sided Wilcoxon + Holm $p$-values vs. observed leader (24 Main + 13 Replication) |
| **Table 21** | p. 47 | App O | `tab:app-runs` | [`table_21.csv`](tables_paper/table_21.csv) | 7 | Hardware, OS, software, commit, and method comparison of Main (H200) vs. Replication (L4) runs |
| **Table 22** | p. 48 | App O | `tab:app-replication` | [`table_22.csv`](tables_paper/table_22.csv) | 13 | **Empirical:** Side-by-side overall leaderboard of the 13 shared methods on L4 (replication) vs. H200 (main) |

#### All 17 Figures
Documented exhaustively (including PDF visual inspection, filename-to-rendered-number mapping, and hidden diagram specifications) in [`figures_paper.md`](figures_paper.md). All 17 figures are architectural/pipeline/protocol diagrams or visual specification tables; **0 empirical plots** exist in the paper.

#### Key Headline Empirical Results Reported in Paper (Main Run, Profile `min`, H200)
- **Overall Leaderboard (Table 4):** Top tier contains **15 of 24** ranked methods (non-rejection set vs. leader `zedge_quilting`, mean rank `8.27 [7.35, 9.20]`, $P(\text{first}) = 0.85$). Places **1–11** are all proprietary `zEDGE` pool methods and `zEDGE_TS`. Best open method is **`vae_herding`** (place 12, mean rank `13.53 [12.79, 14.30]`, **outside** top tier, $p_{\mathrm{Holm}} = 0.045$), followed by `vae_zseries*` (13, `13.68`, in tier), `diffusion_ts` (14, `13.78`, outside tier), `timesfm` (15, `14.43`, in tier, 6 datasets), `vae_quilting` (16, `14.44`, in tier), `chronos` (20, `15.78`, in tier, 7 datasets), `vae_rand` (23, `16.47`), `timestral` (24, `16.77`). Fidelity vs. utility domain ranks agree strongly ($\tau = 0.88$).
- **Confirmatory Family C1–C4 (Table 5, linear model on OOT):**
  - **C1 (methods differ):** Significant in both cells — U2.1 ROC AUC $p_{\mathrm{Holm}} = 0.012$ (`differ`, driven by zEDGE; among the 11 open/VAE methods $p = 0.79$/$0.81$ in main and $0.29$ in replication) and U2.6 $h=24$ MASE $p_{\mathrm{Holm}} = 1.4 \times 10^{-7}$ (`differ`).
  - **C2 (Diffusion-TS / Chronos vs. VAE assembly median):** All 4 tests **`inconclusive`** under joint rule (Diffusion-TS median effect $+1.89$ / $+3.03$ noise units, $p_{\mathrm{Holm}} = 0.49$ / $0.27$; Chronos $+0.08$ / $+2.47$, $p_{\mathrm{Holm}} = 1.00$ / $0.19$).
  - **C3 (VAE assemblers vs. random path):** Both cells **`inconclusive`** ($+0.06$, $p_{\mathrm{Holm}} = 1.00$; $+0.61$, $p_{\mathrm{Holm}} = 0.39$).
  - **C4 (seam joiners on `vae_zseries` vs. none):** Both cells **`inconclusive`** ($-0.92$, $p_{\mathrm{Holm}} = 0.14$; $-0.77$, $p_{\mathrm{Holm}} = 0.03$, statistically significant in regression after Holm, but $|{-0.77}| < 1$ noise unit!).
- **Gap to Real Data (RQ5 & Table 15):** Every single one of the 30 methods has transfer ratio significantly $< 1$ on all 4 criteria ($120/120$ tests significant, $p_{\mathrm{BH}} \le 0.031$, max CI upper bound $0.996$). Median transfer ratio across the 4 criteria: `0.95` (`zedge_ts_ar`), `0.74` (`diffusion_ts`), `0.67` (best VAE-pool method), `0.39` (`timestral`). On individual confirmatory cells (Table 15), TRTR vs. best TSTR: U2.1 linear OOT `0.743` vs `0.742` (`zedge_ts_ar`), U2.6 linear OOT MASE `0.832` vs `0.841` (`zedge_quilting`), U2.6 GBDT OOT MASE `0.796` vs `0.796` (`timesfm`).
- **Descriptives (RQ2–RQ4, RQ6, RQ8–RQ9):**
  - *RQ2:* Against VAE assembly median, `zEDGE_TS` is better in 98–100% utility / 84–85% fidelity units; `diffusion_ts` better in 71% utility (+0.4 noise units); `timesfm` better in utility (+2.4) but not fidelity; `chronos` and `timestral` worse in both. Against `zEDGE` assembly median (exploratory), all 4 open long-series generators fall behind (better in only 17–33% utility, 17–36% fidelity).
  - *RQ3:* On VAE pool, every assembler except `mbb` moves toward real data (positive median effect in 59–83% fidelity, 72–90% utility units); `mbb` is equivalent to `rand` on 112/158 fidelity units. Seam joiners on `zseries` worsen utility in 83–93% (VAE) and 72–88% (zEDGE) of units.
  - *RQ4:* 388/956 fidelity–utility pairs predictive after BH in main run (train ref 173/316 > OOT 116 > val 99; strongest: F8 target metrics & F6.6 feature FID, median $\rho > 0.8$), but **0/956** in replication run (power threshold effect: 68 pairs hit min $p=0.004$ vs. 75 needed for BH).
  - *RQ6 (H200 median wall time per series):* `timestral` 1.2 s, `timesfm` 2.4 s, `chronos` 33 s, VAE pool ~130 s (+31 s ATSP, +46 s PCTSP, few s others), zEDGE pool ~800 s, `diffusion_ts` 2,350 s, `zedge_ts` 2,930–2,950 s.
- **Replication Run (L4 vs. H200, 13 shared methods, Table 22):** Kendall's $\tau = 0.64$; leader identical (`vae_herding`, `5.54` vs `5.57`); top-tier membership identical except 1 boundary method (`vae_greedy`: out in L4 at $p=0.047$, in on H200); places inside tier shift substantially (`vae_rand` 7th → 12th, `vae_greedy` 12th → 8th, `vae_zseries` 4th → 2nd) primarily due to retrained VAE/Diffusion-TS early-stopping differences (up to 148 epochs on VAE; F1.2 W1 shifts 9–28% for VAE, 13% for Diffusion-TS, 48% for Chronos sampling; deterministic TimesFM/Timestral median diff = 0).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### 1.4.1 Datasets & Raw Sources (9 Open Hourly Univariate Datasets)

All 9 datasets are downloaded from external upstream sources in Stage `0·raw` (none redistributed in the repo; prepared-series content hashes stored for integrity checks).

| Dataset | Target Column | Upstream Source & Paper-Claimed URL/ID | Licence | Span | Native Step | Hourly Rule & Special Cleaning | Full Hours ($K_{\max}$) | `min` Hours ($K_{\min}$) | Key Dynamics | Leakage Exclusions |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :--- | :--- |
| **ETTh1** | `OT` | GitHub `ETDataset` (Zhou et al., 2021) | CC BY-ND 4.0 *(artifacts withheld)* | Jul 2016–Jun 2018 | 1 h | As is | 17,420 (62) | 10,000 (30) | Strong daily, weak weekly; level drift | None (Timestral unknown) |
| **Electricity** | sum over 370 clients | UCI #321 (`archive.ics.uci.edu/dataset/321/...`) | CC BY 4.0 | 2011–2014 | 15 min | Sum 370 clients, hourly mean | 35,065 (125) | 10,000 (30) | Strong weekly seasonality | **Chronos** (exact) |
| **Household** | `Global_active_power` | UCI #235 (`doi:10.24432/C58K54`) | CC BY 4.0 | 2006–2010 | 1 min | Hourly mean; contains gaps | ≈34,590 (124) | 10,000 (30) | Heavy tails, spikes | **TimesFM 3.0** (exact) |
| **PJME** | `PJME_MW` | Kaggle `robikscube/hourly-energy-consumption` | CC0 1.0 *(PJM restricts derivatives; artifacts withheld)* | 2002–2018 | 1 h | As is; isolated DST duplicates/gaps | 145,392 (519) | 10,000 (30) | Strong weekly seasonality | None |
| **Beijing PM2.5** | `pm2.5` | UCI #381 (US Embassy Beijing; Liang et al., 2015) | CC BY 4.0 | 2010–2014 | 1 h | As is; contains gaps | 43,800 (156) | 10,000 (30) | Heavy tails, spikes | **Chronos** (related), **TimesFM 3.0** (related) |
| **Jena Climate** | `T (degC)` | MPI-BGC (`bgc-jena.mpg.de/wetter/`, Keras mirror) | CC BY 4.0 | 2009–2016 | 10 min | Hourly mean | ≈70,000 (250) | 10,000 (30) | Strong daily, weak weekly | None (weak reanalysis kept) |
| **Metro Traffic** | `traffic_volume` | UCI #492 (`archive.ics.uci.edu/dataset/492/...`) | CC BY 4.0 | Jun 2015–end | 1 h | Average duplicate hours; start after last >30-day gap (Jun 2015) | ≈29,000 (103) | 10,000 (30) | Strong weekly seasonality | None |
| **Bike Sharing** | `cnt` | UCI #275 (Fanaee-T & Gama, 2014) | CC BY 4.0 | 2 years (hourly) | 1 h | Missing hour = `0` rentals | 17,544 (63) | 10,000 (30) | Strong weekly; level drift | None (Chronos weak kept) |
| **Bitcoin** | `Close` (log price) | Kaggle `mczielinski/bitcoin-historical-data` (Bitstamp) | CC BY-SA 4.0 | 1 Jan 2017–1 Oct 2026 | 1 min | `log(last price of hour)` from 1 Jan 2017 | ≈85,000 (305) | 10,000 (30) | Heavy tails, spikes, vol clustering, drift, almost no seasonality | **TimesFM 3.0** (related) |

#### 1.4.2 Data Preprocessing, Encoding, Windowing & Seam Handling
1. **Raw ingestion (`0·raw`):** Lossless CSV/TXT $\to$ `float64` Parquet (all columns); original file deleted only after row-count verification.
2. **Hourly reduction & imputation (`1·prepare`):** Dataset-specific hourly aggregation above. Gaps of **$\le 6$ hours** are interpolated (exact interpolation method — e.g. linear — not specified in prose; verify in Stage 2). Gaps **$> 6$ hours** remain `NaN`, and any extracted window containing `NaN` is dropped.
3. **Truncation:** Profile `min`/`mid` retains the **last 10,000 hourly points**; profile `max` keeps the full series.
4. **Fit-on-Train-Only Leakage Boundary (Figure 1 red box):** Computed strictly on the `train` split and stored in `<ds>.meta.parquet` with `data_key = hash(split, max_points, T)`:
   - Min–max bounds $\ell = \min(\text{train})$, $u = \max(\text{train})$;
   - Window length $T = 168$, window count $K = \operatorname{round}(n_{\mathrm{train}} / T)$ ($K = 30$ in `min`/`mid`), pool size $N = \max(300, 2K)$ ($N = 300$ in `min`/`mid`);
   - Stride $s$: smallest stride giving at most $\approx 5{,}000$ windows ($s \approx (n_{\mathrm{train}} - T)/5000$; $s = 1$ in `min`/`mid`);
   - Downstream task quantile thresholds (`target_params.json`), computed once per split, manually reviewed, committed to the repo, and checked at runtime (refused if computed on another split).
5. **3-Channel Encoding in $[0, 1]$:**
   $$\left(\frac{x_t - \ell}{u - \ell},\; \frac{1 + \sin(2\pi w_t / 168)}{2},\; \frac{1 + \cos(2\pi w_t / 168)}{2}\right), \quad w_t \in \{0, \dots, 167\}.$$
6. **Windowing & Internal Holdout:** Training windows of shape $(T, 3)$ are cut with stride $s$. Inside `train`, the last 10% is reserved as `holdout` for generator early stopping, separated from `core` training windows by a **168-row internal embargo** so core and holdout windows never overlap.
7. **Post-processing, Decoding & Seam Tracking:**
   - VAE sampling applies `NaN -> 0.5, clip to [0, 1]` (Figure 3); sigmoid decoder bounds generated values to $[\ell, u]$ (in `min`, VAE pool maxima reach only 0.80–0.98 of the train range).
   - Assembly methods decode hour-of-week via $w_t = \operatorname{round}(168 \cdot \operatorname{atan2}(2s_t - 1,\, 2c_t - 1) / 2\pi) \bmod 168$.
   - Seam joiners (and `quilting`) overlap consecutive windows by 12 points; assemblers supply $> K$ windows so the joined series reaches $\ge K \cdot T$, then truncate to exact length $K \cdot T$.
   - Every generated series is inverted back to real units (`float64`) and saved as `series/<ds>/<method>/seed<k>.parquet` with columns `(t, value, how, window, piece, seam)`. Chunk/block boundaries of long-series generators are marked as seams for F5 metrics (`timesfm`: 0 seams; `timestral`: 4 seams; assemblers without overlap: 29 seams; overlap-12 joiners/quilting: 32–33 seams; `diffusion_ts` & `zedge_ts`: 58 seams; `chronos`: 78 seams — Table 16).

#### 1.4.3 Split Topology & Authors' Explicit Motivation
- **Split Classification:** **`CHRONOLOGICAL_SPLIT`** with triple 168-hour embargoes.
- **Exact Split Boundaries:**
  - **Profiles `min` and `mid`** (last 10,000 hours, 50/25/25 with two 168 h outer embargoes, Figure 2):
    - `train`: `5,000` hours (internally split into `core` + `168 h embargo` + `holdout` = last 10% of train)
    - `embargo_1`: `168` hours
    - `val`: `2,332` hours
    - `embargo_2`: `168` hours
    - `OOT`: `2,332` hours
    - *(Total = $5{,}000 + 168 + 2{,}332 + 168 + 2{,}332 = 10{,}000$ hours; usable non-embargo points $n = 9{,}664$.)*
  - **Profile `max`:** Full dataset split chronologically 60/20/20 with 168-hour embargoes between `train`/`val` and `val`/`OOT` (and 168-row internal embargo before the last 10% holdout inside `train`).
- **Authors' Exact Motivation for This Split (Sections 1, 2.2, 3.3, 5.1, 5.2):**
  1. **Evaluating generalisation and temporal drift rather than memorised in-sample windows:** The authors argue that existing time-series generation benchmarks (TSGBench, TSGM, ConTSG-Bench, Seq2Synth, etc.) score independent windows against the training data or a random split of the same time period, and where a later period exists (e.g. CTBench), it enters only as a utility test set. MarathonTS therefore splits chronologically into three distinct temporal blocks with fixed roles: `train` measures fit to training data (`@train`), `val` (immediately following `train`, never seen by any generator or assembler) serves as the **primary** out-of-sample fidelity reference and first utility test set, and `OOT` (the furthest chronological block) measures both fidelity (`@oot`) and TSTR utility under temporal shift, while also serving as the real-vs-real reference (`real`) against `val` and `train`.
  2. **Zero-overlap embargo matching maximum task horizon and feature lag:** The 168-hour embargo between `train`/`val` and `val`/`OOT` is explicitly sized to equal both the longest downstream target horizon ($h = 168$) and the longest downstream feature lag ($\text{lag} = 168$), guaranteeing that *"no label or feature of a test row reaches into train."* Similarly, the 168-row internal embargo inside `train` guarantees zero overlap between `core` training windows and `holdout` early-stopping windows (each of width $T = 168$).
  3. **Strict train-only statistics and independent series featurisation:** All scalers, window parameters, and task thresholds are fitted solely on `train` (and thresholds are frozen/committed per split); utility features and labels are computed independently on each series so no lag crosses a boundary between synthetic and real series.

#### 1.4.4 Evaluation Protocol
- **Fidelity (83 metrics across 66 IDs in 12 groups, Table 2 & Table 9):**
  - Computed in real units by identical code against **3 real references**: `val` (primary, no suffix), `train` (`@train`), and `OOT` (`@oot`). Memorisation (F10) is computed once against `train` and ranked separately. Calendar-continuity metrics (F4.4–F4.5) are computed but excluded from all rankings and RQs because pretrained forecasters receive the real calendar.
  - Real-vs-real reference: `real` (OOT series, seed 0) scored against `val` and `train`, compared at equal length against `m@len` (first `len(OOT)` points of each method, seed 0).
  - Standardisation & conventions: level/window/duration metrics z-score both series using reference mean & SD; scale deviations use $|\log(\text{syn}/\text{real})|$; classifier scores use $|\mathrm{AUC}-0.5|$ or $|\mathrm{acc}-0.5|$ (0 ideal). Windows for F6, F9, F10 cut from z-scored series with length $T=168$, step $T/4=42$, capped at 3,000 windows.
  - 16 hand-crafted window features (F6.2 C2ST GBDT, F6.6 feature-FID, F9 PRDC with $k=5$): mean, SD, skewness, kurtosis, min, max, p10, p90, mean $|\Delta_1|$, SD of $\Delta_1$, lag-1 ACF, lag-24 ACF, sign-change rate of z-window, relative positions of max and min, and last-minus-first value.
  - Specialised evaluators: PyTorch GPU GRU discriminator split in time (F6.1), one-step Ridge predictive score (F6.3), unbiased RBF MMD$^2$ on $T$ and $2T$ windows (F6.4), PELT change-point detection on 2-hour means (F5.5–F5.6), logistic regression seam snippet detector (F5.7), 2-state Gaussian HMM on $\Delta_1$ (F7.7), DFA scales 16–256 (F3.7), Welch PSD (F3.5–F3.6).
- **Utility — TSTR vs. TRTR (14 tasks in 9 groups U2.1–U2.9, Table 11 & Figure 8):**
  - **Tasks:** 8 classification (`clf_up_h24_q90`, `clf_up_h{1,6,168}_q90`, `clf_up_h24_q{95,99}`, `clf_down_h24_q10`, `mc3_h24`) + 6 regression (`reg_h{1,24,168}`, `qreg_h24`, `ms_h24`, `vol_h24`). No real+synthetic augmentation regime.
  - **Shared 11 features:** $x_t$, differences $x_t - x_{t-\ell}$ for $\ell \in \{1, 2, 3, 6, 12, 24, 48, 168\}$, and $\sin/\cos$ hour-of-week.
  - **3 downstream model families** (fixed configs in `model_configs.json` in `min`/`mid`; grid search on tail of own training set in `max`):
    - `linear` (PyTorch): logistic/softmax regression with balanced class weights, L2 $C=1$, L-BFGS up to 300 iters; exact ridge $\alpha=1$; smoothed pinball linear quantile regression. Features (and regression target) standardised on own training set.
    - `gbdt` (XGBoost, raw features): 100 trees, depth 4, lr 0.2, 64 histogram bins (`min`/`mid`; 200/6/256 in `max`); binary positive weight $(1-p)/p$, multiclass balanced weights; single quantile ensemble for U2.7; vector-leaf ensemble for U2.8.
    - `mlp` (PyTorch, standardised features/target): `11 -> 64 -> 32 -> k`, ReLU, Adam lr $10^{-3}$, weight decay $10^{-4}$, batch 512, 30 epochs no early stop, **trained on U2.1 ONLY** in `min`/`mid` (all tasks, $\le 200$ epochs w/ early stop in `max`).
  - **Calibration prior correction:** Classifiers trained with balanced weights map predicted probabilities back to own training-set class shares: $P(c \mid x) \propto P_{\mathrm{bal}}(c \mid x) \cdot \mathrm{share}_{\mathrm{train}}(c)$.
  - **Metrics & Transfer Ratio:** Primary metrics = ROC AUC (`↑`) for binary, log-loss (`↓`) for 3-class, MASE (`↓`) for regression/multistep/volatility, pinball loss (`↓`) for quantiles (MASE, pinball, and extreme-target MAE scaled by lag-168 seasonal naive MAE on real train). Transfer ratio: $(\mathrm{AUC}_{\mathrm{TSTR}} - 0.5)/(\mathrm{AUC}_{\mathrm{TRTR}} - 0.5)$ (undefined if $\mathrm{AUC}_{\mathrm{TRTR}} \le 0.52$; dropped in 160/2,700 = 5.9% cells), $\mathrm{loss}_{\mathrm{TRTR}}/\mathrm{loss}_{\mathrm{TSTR}}$ for lower-is-better, $\mathrm{score}_{\mathrm{TSTR}}/\mathrm{score}_{\mathrm{TRTR}}$ for other higher-is-better.
  - **Missing-cell imputation (Table 13):** Single-class synthetic classification tasks (2.2% of 156,398 cells in main run; 4.4% in replication run; concentrated in Timestral 31%, TimesFM 22%, Chronos 11%) are imputed as the worse of the metric's chance level and the worst value in the same `(dataset, seed, task, model, split)` block.
- **Memorisation (F10 & Appendix K):** Unsigned/signed $\log(\text{median DCR}_{\mathrm{syn}} / \text{median DCR}_{\mathrm{val}})$ against train windows (step $T/4$, z-scored with `val`), near-copy share (< 5th percentile of val DCR), and exact copy count (DCR $< 0.05$ in z-units). Protocol flag (median ratio $\ge 2$ vs. real OOT + Wilcoxon Holm) fails even on exact train copies because real OOT has near-copy share 1 on 3 datasets and 0 on 3 datasets; Appendix K uses signed log ratio + exact copies instead.
- **Compute Cost:** Wall-clock & CPU time (fit + sample/assemble), peak GPU memory, RSS increase per `(dataset, method, seed)`. Shared generator training time is charged to every seed; model load time = `fit_wall_s` for pretrained forecasters.
- **Statistical Protocol & Seeds:**
  - **10 seeds** per `(dataset, method)`. In `min`, one VAE, one Diffusion-TS, and one zEDGE_TS model are trained per dataset (seeds vary sampling/assembly only).
  - **Empirical noise margin (SESOI & equivalence bound):** Per `(dataset, unit)`, `median |vae_rand(k) - vae_rand(k+1)|` for same-pool comparisons (in `min`; uses independent `rand_b` in `mid`/`max`), or larger between-seed spread for independently trained methods.
  - **Noise-aware hierarchical ranking:** Rank within each `(dataset, seed, leaf)` as $1 + \#\{\text{beats by} > e\} + \tfrac{1}{2}\#\{\text{within } e\}$ (rescaled to $1\dots k$ if leakage-excluded), equally averaged `leaf -> group -> criterion -> domain -> overall` (core metric subset for overall leaderboard; all metrics for 4 slice rankings). Two-level bootstrap (datasets then seeds; 1,000 reps for ranks, 2,000 for global effects). Top tier = observed leader + all methods not significantly worse by one-sided Wilcoxon over datasets with Holm correction (non-rejection set).
  - **Tests & multiplicity:** Confirmatory family C1–C4 (10 tests: Friedman C1, paired Wilcoxon + TOST C2–C4, joint Holm; `better`/`worse` requires BOTH $p_{\mathrm{Holm}} < \alpha$ and median $|z| > 1$); secondary RQs use BH within each question; RQ7 exploratory.

#### 1.4.5 Paper-Claimed Availability, Proprietary Boundaries & Caveats
- **Claimed open release (`v1.0.0`, Apache-2.0):** Code (`github.com/zypl-ai/MarathonTS`), PyPI (`pip install marathonts`), published result tables & analysis reports for both runs, task thresholds, data hashes, and unit artifacts on Hugging Face (`huggingface.co/datasets/zyplai/MarathonTS`).
- **Explicitly NOT released (known before Stage 2):**
  1. Code of `zseries`, `zEDGE`, `zEDGE_TS`, and trained weights of `zEDGE` and `zEDGE_TS` — **18 of 30 main-run methods cannot be rerun by third parties** (only 12 open methods are reproducible from scratch; 12 of 13 ranked replication methods are open).
  2. Derived artifacts for **ETTh1** (CC BY-ND 4.0) and **PJME** (PJM restriction) — must be regenerated locally from upstream downloads.
  3. Weights of fitted downstream TSTR/TRTR utility models.
- **Paper-acknowledged reproducibility & methodological caveats (Section 9):**
  1. **ETTh1 data drift between runs:** Main-run prepared ETTh1 values differ slightly from the replication run and current upstream source (max real-series metric effect $\le 3 \times 10^{-4}$); new runs match the replication-run hash, not main-run ETTh1.
  2. **Bitcoin upstream mutability:** Kaggle Bitcoin dataset is re-uploaded daily; historical cutoff `2026-10-01` needed to match published hash.
  3. **Hardware/stack sensitivity:** Retraining VAE/Diffusion-TS on L4 vs. H200 shifted early-stopping epochs by up to 148 epochs and reordered places inside the top tier ($\tau = 0.64$).
  4. **Proprietary advantage / task-threshold asymmetry:** `zseries` uniquely uses task U2.1 train thresholds, while U2.1 is the confirmatory classification cell.
  5. **Calendar asymmetry in utility:** VAE-pool methods suffer 3–20% calendar errors ($\ge 3$ h) vs. 0% for zEDGE/long-series, which directly enters every downstream utility task as a feature.
  6. **VAE sigmoid upper-tail truncation:** VAE windows max out at 0.80–0.98 of the train range, systematically under-representing extremes.
  7. **Deterministic median baselines:** TimesFM 3.0 and Timestral-209M are evaluated in median-forecast mode only (zero variance, 22% and 31% single-class classification failures), not probabilistic sampling; Timestral's post-training real data are undisclosed.
  8. **Third-party licence restrictions:** TimesFM 3.0 weights are non-commercial; LKH (`elkai`) is academic/non-commercial.
  9. **Broken protocol near-copy flag:** Near-copy flag fails even on exact copies of train (Appendix K).

---

## Stage 2: Official Repository Forensic Audit

> **Audit Scope & Provenance Verified:** Full forensic inspection of the official repository cloned locally at `catA_repos/05_marathonts` (**Stages 1–5 Complete**; Stage 1 lines above remain sealed verbatim as originally extracted from the paper).

### 2.1 Repository Provenance, Release Version & Licensing
- **Official URL:** `https://github.com/zypl-ai/MarathonTS`
- **Branch:** `main`
- **Inspected Commit SHA:** `d4424d9eb7c1e563ea4aa68030f97f24430c943d` (grafted shallow clone; commit message: `"Docs site: bare URLs become links (pymdownx.magiclink)"`)
- **Version vs. Paper Release (`v1.0.0`):**
  - The inspected `main` HEAD is **post-`v1.0.0` (package version `1.0.1` + a docs commit)**: `marathonts/__init__.py:6` declares `__version__ = "1.0.1"`, `CITATION.cff:5-6` lists `version: 1.0.1`, `date-released: 2026-11-16`, and `CHANGELOG.md:6-15` documents the `1.0.1` patch (adding arXiv ID/DOI `10.48550/arXiv.2611.18190`, PyPI README URL rewriting, analysis env README note, and nicer missing-folder message for CS12 subgroups), explicitly stating *"No changes to the protocol, the results or the tables."*
  - **Internal history squashed:** `docs/PROTOCOL_AMENDMENTS.md:9-13` states that internal commits `7fea7530b061948199f08777c10045892b1976f8` (protocol freeze, 21 Oct 2026; `HYPOTHESES.md` sha256 `4302d5af...`; `hypotheses/` tree `48fb97d3...`) and `365232d6` (main run, 23 Oct 2026) belong to the authors' private internal repo; the public GitHub repository starts from a later squashed commit (internal commits are available only on request).
- **Licences & Third-Party Restrictions:**
  - **Code:** Apache License 2.0 (`LICENSE:1-202`, `pyproject.toml:9`, `NOTICE:1-9`, copyright `zypl Holding Ltd, Dubai International Financial Centre`).
  - **Data & Artifacts (`NOTICE:7-9`, `docs/DATASET_LICENSES.md:1-116`):** Excluded from Apache-2.0.
    - `ETTh1` (**CC BY-ND 4.0**) and `PJME` (Kaggle CC0 1.0, but primary source PJM Data Miner 2 restricts redistribution of derived data): all derived artifacts (`series/`, `pools/`, `generators/`, `labels/`, `utility/*/models.parquet`, `predictions.parquet`) are **withheld**; only metrics/tables are published (`docs/DATASET_LICENSES.md:46-58`).
    - `Bitcoin` (**CC BY-SA 4.0**; Bitstamp API notice directs commercial users to sign a Bitstamp Data License Agreement, `docs/DATASET_LICENSES.md:88-93`).
    - `TimesFM 3.0`: **TimesFM Non-Commercial License v1.0** — model and outputs prohibited for commercial/production use (`envs/timesfm.txt:1`, `docs/DATASET_LICENSES.md:109`).
    - `Timestral-209M`: **Modified MIT** — no licence rights for companies whose global consolidated monthly revenue exceeds \$20M USD (`docs/DATASET_LICENSES.md:110`).
    - `elkai` (LKH solver used by `vae_atsp`): **non-commercial licence** (`envs/core.txt:11`, `marathonts/bench/assemblers.py:114`).

### 2.2 Data Acquisition, Loaders & Checksums
- **Loader Script:** `marathonts/bench/datasets.py:1-230` (stage `raw` orchestrated by `marathonts/bench/run.py:110-128`).
- **Exact Built-in Upstream Sources (`datasets.py:135-166`):**
  1. `ett` → `https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv` (`ETTh1.csv`, 8 cols, 17,420 rows; target `OT`).
  2. `electricity` → `https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip` (`LD2011_2014.txt`, sep `;`, decimal `,`, 371 cols, 140,256 rows; `df.sum(axis=1)` over 370 clients, `datasets.py:76-79`).
  3. `household` → `https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip` (`household_power_consumption.txt`, sep `;`, 9 cols, 2,075,259 rows; `Global_active_power`, `pd.to_numeric(..., errors="coerce")`, `datasets.py:82-85`).
  4. `pjm` → `kaggle:robikscube/hourly-energy-consumption` (`PJME_hourly.csv`, 2 cols, 145,366 rows; DST duplicates averaged via `groupby(Datetime)["PJME_MW"].mean()`, `datasets.py:88-91`). **Requires `~/.kaggle/kaggle.json` (`datasets.py:207-214`).**
  5. `beijing_pm25` → `https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip` (`PRSA_data_2010.1.1-2014.12.31.csv`, 13 cols, 43,824 rows; `pm2.5`, `datasets.py:94-97`).
  6. `jena` → `https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip` (`jena_climate_2009_2016.csv`, 15 cols, 420,551 rows; `T (degC)`, `datasets.py:100-103`).
  7. `metro` → `https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip` (`Metro_Interstate_Traffic_Volume.csv` inside `.csv.gz`, 9 cols, 48,204 rows; duplicate hours averaged, truncated strictly after the last gap $> 24 \times 30 = 720$ h, `datasets.py:106-115, 226-229`).
  8. `bike` → `https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip` (`hour.csv`, 17 cols, 17,379 rows; hourly grid reindexed to 17,544 calendar hours with `.fillna(0.0)`, `datasets.py:118-121`).
  9. `bitcoin` → `kaggle:mczielinski/bitcoin-historical-data` (`btcusd_1-min_data.csv`, 6 cols, 7,767,566 rows as of Oct 2026; filtered to `[cfg.bitcoin_start, cfg.bitcoin_end)` = `["2017-01-01", "2026-10-01")`, then `np.log(hourly(s, "last"))`, `datasets.py:124-128`). **Requires `~/.kaggle/kaggle.json`.** Note: fixing `bitcoin_end = "2026-10-01"` (`config.py:317`) insulates against newly appended post-Oct-2026 rows, though retroactive Kaggle edits prior to `2026-10-01` can still change the hash.
- **Raw Conversion & Resampling (`datasets.py:39-44, 173-191`):**
  - `convert_raw` writes lossless `float64` zstd Parquet (`keep64=df.columns`), verifies `len(read_table(dst)) == len(df)`, and deletes the source CSV/TXT (`remove_original=True`).
  - `hourly()` sorts ascending (`s.sort_index()`), resamples via `s.resample("h")` (`mean`/`last`), and calls `.asfreq("h")`. **`pyproject.toml:33` & `envs/base.txt:6` explicitly pin `pandas>=2.2,<3`** because pandas 3 changes hourly resampling and breaks the published hashes.
- **Content Hashes (`marathonts/bench/data_hashes.json:1-26`, `marathonts/bench/data.py:156-186`):**
  - `content_hash()` computes a 16-hex SHA-256 over `index.astype("datetime64[ns]").view(int64)`, `float64` values (canonical NaN pattern), `how` (`int64`), and `split` strings.
  - Committed hashes for `data_key = "ae1e2dd1500e"` (`min` profile, 9 datasets): `ett: a84f966b14c63b36`, `electricity: 1861f1de7e6045dd`, `household: 4d0851cee748b0f0`, `pjm: 95ab314ea32e64fa`, `beijing_pm25: d963f2d1ca4bd1ef`, `jena: c87d602d45e4723e`, `metro: ade3b8777c1c8916`, `bike: 510a79bba56e75f8`, `bitcoin: 1958c198488ef857`. Mismatch emits a `warnings.warn` only (does not halt execution, `data.py:173-186`).

### 2.3 Preprocessing, Embargo Split & Scaling Code
- **Primary Script:** `marathonts/bench/data.py:51-125, 206-212`; task thresholds in `marathonts/bench/tasks.py:149-247` & `marathonts/bench/target_params.json`.
- **Gap Interpolation (`data.py:72-76, 84`):**
  - `_interp_short_gaps(raw.asfreq("h"), max_gap=6)` uses **linear interpolation** (`s.interpolate(limit_area="inside")`) for NaN runs of length $\le 6$ h; longer runs stay `NaN` and any window containing `NaN` is dropped (`slide()`, `data.py:69`).
  - **Pre-split timing detail:** `_interp_short_gaps` runs at `data.py:84`, **before** the chronological split at `data.py:96-99`. Because 168-hour embargoes are discarded immediately after `train` (`[5000:5168)`) and after `val` (`[7500:7668)`), interpolation cannot reach into `val` or `oot`, though a $\le 6$ h gap at the exact tail of `train` (`4994..4999`) could draw from the dropped embargo buffer (`5000..5005`).
- **Truncation & Chronological Split (`data.py:85-103`):**
  - `s = s.iloc[-cfg.max_points:]` (`10,000` in `min`/`mid`; `None` in `max`), followed by trimming leading/trailing NaNs (`s.loc[s.first_valid_index():s.last_valid_index()]`, `data.py:88`).
  - `n_tr = int(cfg.split[0] * n)` (`5,000`), `n_va = int(cfg.split[1] * n)` (`2,500`), `n_te = n - n_tr - n_va` (`2,500`).
  - Exact slice assignments (`data.py:96-99`):
    - `train`: `split[:n_tr]` → `[0 : 5000)` (length **5,000**)
    - Embargo 1 dropped: `[5000 : 5168)` (length **168**)
    - `val`: `split[n_tr + 168 : n_tr + n_va]` → `[5168 : 7500)` (length **2,332**)
    - Embargo 2 dropped: `[7500 : 7668)` (length **168**)
    - `oot`: `split[n_tr + n_va + 168 :]` → `[7668 : 10000)` (length **2,332**)
  - Non-embargo usable points: `len(frame) = 9,664` (`docs/DATASETS.md:17` confirms all 9 datasets in `artifacts/run_h200/tables/datasets.parquet` have `n = 9,664`, `train = 5,000`, `val = OOT = 2,332`, `K = 30`).
- **Internal Train Holdout & Windowing (`data.py:116-125, 206-211`):**
  - `hold_len = int(0.10 * n_tr) = 500`; `core_end = 5000 - 500 - 168 = 4332`; `hold_start = 4500` (internal 168-row embargo `[4332 : 4500)`).
  - Stride `s = max(1, (n_tr - T) // max_windows)` (`s = 1` in `min`/`mid`). `N = max(300, 2 * K) = 300`.
- **Scaler Fit Scope (Leakage Verification — `data.py:105-107`):**
  - `train = frame.loc[frame["split"] == "train", "value"].to_numpy(float)`
  - `lo, hi = float(np.nanmin(train)), float(np.nanmax(train))`
  - **Strictly leak-free wrt `val` and `OOT`** (zero test/validation leakage). Minor internal nuance: `lo, hi` are computed over full `train` (`[0:5000)`, including the last-10% early-stopping holdout `[4500:5000)`), not solely `core` (`[0:4332)`).
- **3-Channel Encoding & Decoding (`data.py:51-62`):**
  - `to_channels`: `[(x - lo)/(hi - lo), (sin(2π·how/168)+1)/2, (cos(2π·how/168)+1)/2]` (`float32`), where `how = dayofweek * 24 + hour` (`data.py:100`).
  - `from_channels`: `values = X[:, 0].astype(float64) * (hi - lo) + lo`; `how = mod(rint(arctan2(2*X[:, 1] - 1, 2*X[:, 2] - 1) / (2π) * 168), 168)`.
- **Task Thresholds (`tasks.py:157-216`, `target_params.json`, `target_params.pinned.json`):**
  - `target_params.json` and `target_params.pinned.json` are byte-identical (`diff` empty), keyed by `_split_key = "6490b64ef1a3"` for all 9 datasets; `target_params()` raises `RuntimeError` (`tasks.py:164-167`) if `cfg.split_key(dataset)` differs.

### 2.4 Methods, Hyperparameters & Proprietary Boundary Verification
- **Verbatim Proprietary Boundary in Code:**
  - `marathonts/bench/assemblers.py:71-77`: `zseries` is an explicit stub class `Unpublished(Assembler)` whose `assemble()` immediately raises `NotImplementedError("the stitcher of vae_zseries is not part of the repository: its results are published (Config.frozen_methods)")`.
  - `marathonts/bench/config.py:74-75, 198-202, 225, 459-466`:
    - `POOL_SUITES = {"vae": "tsgm_vae"}` (`zedge` is absent).
    - `LONG_BASELINES = ["diffusion_ts", "chronos", "timesfm", "timestral"]` (`zedge_ts_long`, `zedge_ts_ar` are absent).
    - `UNPUBLISHED_ASSEMBLERS = ("zseries",)` and `UNPUBLISHED_GENERATORS = ("zedge_ts", "zedge_ts_long", "zedge_ts_ar")` are automatically stripped from `cfg.methods` in `Config.__post_init__` (`config.py:463-466`).
    - `FROZEN_METHODS = ["vae_zseries", "vae_zseries_xfade", "vae_zseries_wsola", "vae_zseries_quilt"]` are carried into tables only from pre-computed `artifacts/*/tables/*.parquet` via `_carry_frozen` / `_check_frozen` (`run.py:448-512`), validated against `tables/frozen.json` (`cells.py:134-156`, which contains keys for only those 4 `vae_zseries*` methods).
  - Comparing `artifacts/run_h200/tables/config.json:18-71` (30 methods, with `"zedge": "zedge_ts"` and `"zedge_ts_long"`, `"zedge_ts_ar"` run internally) against `artifacts/run_l4/tables/config.json:18-55` (exact **12 open methods** in `"methods"` + 4 `vae_zseries*` in `"frozen_methods"`) confirms verbatim that **18 of 30 main-run methods have no released generation code** (`12 zedge_*` + `2 zedge_ts_*` + `4 vae_zseries*`), while **12 methods are 100% open end-to-end**.
- **Open Pool & Long-Series Generators (`marathonts/bench/generators/builtin.py`):**
  - **`TsgmVAE` (`builtin.py:42-123`):** `tsgm.models.zoo["vae_conv5"](seq_len=168, feat_dim=3, latent_dim=16)` wrapped in `tsgm.models.cvae.BetaVAE(..., beta=2.0)`, `Adam(1e-3)`, batch `64`, up to `400` epochs, `min_epochs=150`, `patience=50`. **Critical implementation finding (`builtin.py:61-66`):** `holdout_loss(X)` decodes deterministic `zm` (`z = μ`) and computes **`float(r + kl)` with $\beta = 1$ (unweighted KL)**, NOT $\beta = 2$! Sampling (`builtin.py:113-117`): `z ~ N(0, I) * 0.5`, post-processed via `np.clip(np.nan_to_num(out, nan=0.5), 0, 1)`. Seeds `0..9` share `replica0` (trained with `seed=0`, `methods.py:272-296`) in `min`.
  - **Extra Unreported Built-in Pool Generators in Code:** `RealWindows` (`builtin.py:126-141`, control sampling real `X_core` windows) and `SdvPAR` (`builtin.py:144-205`, SDV `PARSynthesizer`, default `epochs=128, max_windows=2000`) are fully implemented in the repo though not included in the 30-method paper runs.
  - **8 Open Assemblers (`assemblers.py:80-288`) & 3 Open Joiners (`joiners.py:91-125`):**
    - Deterministic RNG seeds: `random` (`1000+seed`), `random_b` (`2000+seed`), `greedy` (`7000+seed`), `mbb` (`8000+seed`), `herding` (`9000+seed`), `knn` (`10000+seed`), `quilt_sel` (`11000+seed`).
    - `greedy`, `atsp` (`elkai.DistanceMatrix`, costs scaled to median `1000`), `pctsp` (OR-Tools `PATH_CHEAPEST_ARC` + `GUIDED_LOCAL_SEARCH`, `2000` solutions / `60 s`), `mbb`, and `knn` all minimize 3-channel Euclidean `seam_jump` (`assemblers.py:47-54`).
    - `quilt_sel` (`assemblers.py:245-258`) and `herding` (`assemblers.py:267-288`) operate on **channel 0 (value) ONLY**; `herding` targets `ctx.X_core[:, ::4, 0]` (not full `train`).
    - `crossfade` and `wsola` (`joiners.py:91-117`) blend **channel 0 (value) ONLY**, retaining the earlier window's calendar over the 12-point overlap while placing the seam marker at midpoint `n - o//2` (`joiners.py:98`); `quilt` (`joiners.py:119-125`) cuts at `argmin |diff|` on channel 0 and switches all 3 channels.
  - **`DiffusionTS` (`builtin.py:208-392`, `config.py:351-385`, `Dockerfile:36-38`):**
    - Clones `https://github.com/Y-debug-sys/Diffusion-TS.git` at pinned commit `566307e6cf2d8095e58de4c6e3a6ae965b69b5b5` into `external/Diffusion-TS`.
    - Exact architecture (`builtin.py:336-341`): `d_model=64, n_layer_enc=3, n_layer_dec=2, n_heads=4, timesteps=500, sampling_timesteps=50, loss_type="l1", beta_schedule="cosine", mlp_hidden_times=4, attn_pd=0.0, resid_pd=0.0, kernel_size=1, padding_size=0`.
    - Training (`builtin.py:249-325`): inputs scaled `[0, 1] -> [-1, 1]` via `X * 2 - 1`; `18,000` steps, batch `128`, `grad_accum=2`, `Adam(lr=1e-5, betas=(0.9, 0.96))`, `ReduceLROnPlateauWithWarmup(warmup_lr=8e-4, warmup=500, factor=0.5, patience=4000, min_lr=1e-5, threshold=0.1)`, grad clip `1.0`, EMA `0.995` every `10` steps after `100`; holdout eval every `500` steps (`torch.manual_seed(12345)` fixed noise), `patience=8` evals. Shared `replica 0` (`seed=0`) across seeds in `min`/`mid`.
    - Generation (`builtin.py:352-389`): `fast_sample_infill(..., coef=0.01, learning_rate=0.05)` with imposed `sin/cos` calendar in `[-1, 1]` from random `how0`, overlap `c = 84`, `50` DDIM steps. **Undisclosed hard clamp (`builtin.py:387`):** `v01 = ((vals[:L] + 1) / 2).clip(0, 1)`, strictly bounding Diffusion-TS to train `[lo, hi]` just like VAE!
  - **`Chronos` (`builtin.py:398-445`, `config.py:388-390`):** `chronos-forecasting==2.3.2`, `amazon/chronos-t5-small` (`t5-base` in `max`), context `512`, chunk `64`, `num_samples=1`. **No `revision=` pin in code** (unlike paper claim `a971ba2`); uses `bfloat16` on CUDA vs `float32` on CPU (`builtin.py:416`).
  - **`TimesFM` (`builtin.py:485-505`, `config.py:393-394`):** `timesfm[torch]==3.0.2` (`timesfm3.TimesFM3Forecaster`), `google/timesfm-3.0-pytorch`, pinned `revision="43046b85ec22d584a13f8098c2ed39c889e129c2"`, single deterministic pass (`seams = []`).
  - **`Timestral` (`builtin.py:507-528`, `config.py:395-396`):** `timestral @ git+https://github.com/mistralai/timestral.git@a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff`, `mistralai/Timestral-209M`, pinned `revision="9874d252ab0aae16f7f7c999f98f98d6ad7d8365"`, deterministic block median (`seams = arange(block, L, block)`).

### 2.5 Evaluation & Statistical Pipeline Code
- **Fidelity (`marathonts/bench/fidelity.py:1-914`):**
  - Registers all 12 groups (`F1_marginal`..`F12_extremes`) and exactly 83 metric keys (`fidelity.py:67-113`), evaluated against `val` (no suffix), `train` (`@train`), and `oot` (`@oot`); `F10_memorisation` marked `primary_only=True` (`fidelity.py:779`).
  - Exact evaluator architectures & undocumented subsampling strides:
    - `F6.1_disc_score` (`fidelity.py:290-335`): **1-layer** `GRU(1, 16)` + `Linear(16, 1)`, 30 epochs, batch 128, Adam `1e-3`, 80/20 temporal split, max 2,000 windows/class, standardized on `tr`.
    - `F6.2_c2st_auc_dev` (`fidelity.py:337-356`): `HistGradientBoostingClassifier(max_iter=100)`, unshuffled `StratifiedKFold(5, shuffle=False)` on 16 window features.
    - `F6.3_pred_score_err` (`fidelity.py:358-374, 668-670`): 24-lag `Ridge(1.0)` on `x` vs `ref[:half]`, evaluated on `ref[half:]`, MAE difference normalized by `std(ref)`.
    - `F6.4_mmd` & `F6.4_mmd_2T` (`fidelity.py:671-672`): windows subsampled **`[:, ::4]`** (42 pts) and **`[:, ::8]`** (42 pts), max 1,000 windows, GPU `torch.cdist`.
    - `F5.5`/`F5.6` (`fidelity.py:426-439, 648-655`): `ruptures.Pelt(model="l2", min_size=6, jump=3)` on 2-hour means (capped at `max_len=40000`), `pen = 3.0 * log(len(y)) * var(diff(y))`.
    - `F7.7` (`fidelity.py:442-452`): `hmmlearn.hmm.GaussianHMM(n_components=2, covariance_type="diag", n_iter=50)` fitted on `diff(ref)`.
    - `F10_memorisation` (`fidelity.py:779-796`) & `memorisation_check.py:101-107`: DCR computed on **stride-2 subsampled windows `[:, ::2]` (84 pts)** in `float32` (`EXACT = 0.05`).
- **Confirmed Broken Memorisation Flag (`overall.py:136-151`, `memorisation_check.py:126-149`, `artifacts/run_h200/supplementary/memorisation_check/MEMORISATION_CHECK.md:48-55`):**
  - `overall.py:148` computes `near_copy_ratio = (D[ms].div(D["real"], axis=0)).median()` and flags `near_copy_ratio >= 2.0 & p_more_copies_holm < 0.05`. Because `real` OOT has `near_copy_share = 1.0` on 3 datasets and `0.0` on 3 datasets, even the exact `copy` control (`10,300 / 10,300` exact copies, `signed_log_ratio = -27.6`) gets `near_copy_ratio = 1.38`, `p_more_copies_holm = 0.125`, `memorisation_flag = False`!
- **Utility (`marathonts/bench/utility.py`, `models.py`, `model_configs.json`):**
  - 14 tasks (`tasks.py:118-134`), 11 features (`tasks.py:223-231`), TRTR (`regime="R"`) vs TSTR (`regime="S"`), balanced class weights + `prior_correct()` (`models.py:89-104`).
  - `linear` (`models.py:144-219`): PyTorch closed-form ridge (`ridge_alpha=1.0`), L-BFGS logistic/softmax (`C=1.0`, `max_iter=300`, `strong_wolfe`), and **unregularized** smoothed-pinball `qreg` (`pinball_eps=0.001`, `C=None`).
  - `mlp` (`models.py:223-334`): PyTorch `11 -> 64 -> 32 -> out`, ReLU, Adam (`lr=1e-3, wd=1e-4`), batch `512`, `30` epochs; restricted to `clf_up_h24_q90` in `min`/`mid` (`config.py:402`).
  - `gbdt` (`models.py:340-431`, `model_configs.json:20-27`): XGBoost (`100` trees, `max_depth=4`, `lr=0.2`, `max_bin=64`, **`device="cpu"` in `min`/`mid`**, `multi_strategy_ms="multi_output_tree"`). **macOS Trap (`models.py:343-344, 550-568`):** on `Darwin`, `_GBDT_BACKEND` defaults to **`"sklearn"` (`HistGradientBoosting`)** to avoid a Torch+XGBoost OpenMP segfault, which silently alters scores AND **drops multi-step task `ms_h24` (U2.8)**!
  - **Hidden Leaderboard Exclusion of `mlp` (`leaderboard.py:224-239`):** `utility_rows()` sets `agg = True` ONLY for models fitted on **every** task of a criterion (`cover == need`). Because `mlp` fits only 1 of 8 classification tasks in `min`/`mid`, **`mlp` is excluded from the aggregated classification criterion and overall leaderboard** (only `linear` and `gbdt` contribute).
- **Statistical Pipeline & Published-Table Verification (`hypotheses/{stats,engine,catalog,leaderboard,overall,questions,run}.py`, `tests/test_published.py`):**
  - Exact 10 core fidelity metrics (`leaderboard.py:106-113`): `F1.2_w1`, `F2.1_ks_d24`, `F3.5_log_psd`, `F4.1_how_mean`, `F6.1_disc_score`, `F6.4_mmd`, `F7.1_roll_mean_ks`, `F7.2_roll_std_ks`, `F11.1_class_share_logratio`, `F5.7_seam_detect_auc_dev`.
  - Committed reports `artifacts/run_h200/reports/OVERALL.md`, `REPORT.md`, and `artifacts/run_l4/reports/OVERALL.md` match our Stage 1 extracted CSVs (`table_04.csv`, `table_05.csv`, `table_22.csv`) to every reported decimal.
  - `tests/test_published.py:60-83` runs end-to-end CI verification rebuilding `leaderboard/`, `overall/`, `hypotheses/`, `metric_values/` from `artifacts/run_*/tables/` within `rtol=1e-4, atol=1e-5` (skipping only raw-data/prediction-dependent CS7/CS12/CS13/CS15/RQ7 outputs when raw data are absent).

### 2.6 Dependencies, Multi-Venv Complexity & Build Risk
- **Python Version Constraint (`pyproject.toml:11`, `docs/GETTING_STARTED.md:33-38`):** Strictly `>=3.11,<3.13` (`tsgm==0.1.0` `setup.py` crashes on Python 3.13 under PEP 667 unless patched as in `colab/colab_setup.py:114-120`).
- **Mandatory Multi-Venv / Dual-Docker Architecture (`Dockerfile:1-43`, `envs/*.txt`, `envs/lock/`):**
  - Image/venv 1 (`tsgm`): `python:3.11-slim`, TensorFlow 2.20.0 + Keras 3 + `tsgm==0.1.0` (no PyTorch). **Severe Dependency Solver Bug (`envs/lock/main-run-tsgm.txt:2-6`):** `tsgm==0.1.0` has **no resolvable pip dependency set** (`antropy==0.1.6` pulls `stochastic` which pins `numpy<2`, while `tsgm` requires `numpy>=2`). Installing requires a manual two-step `--no-deps` workaround (`pip install -r envs/lock/main-run-tsgm.txt` then `pip install --no-deps stochastic==0.6.0 antropy==0.1.6 tsgm==0.1.0`). Plain `pip install -r envs/tsgm.txt` and `Dockerfile:21` are directly exposed to this conflict!
  - Image/venv 2 (`bench` / `core`): `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` (note: main H200 run actually used Python `3.12.13`, `torch==2.9.1+cu128`, `numpy==2.5.4`, `scipy==1.18.1`, `pyarrow==26.0.0`, `xgboost==3.4.1`, `ortools==9.15.6755`, `envs/lock/main-run-core.txt:1-30`), plus `elkai`, `ruptures`, `hmmlearn`, `chronos-forecasting==2.3.2`, `timesfm[torch]==3.0.2`, `timestral @ git+...`, and a manual `git clone` of `Diffusion-TS` at `566307e6cf2d8095e58de4c6e3a6ae965b69b5b5`.
  - Analysis reproduction pins (`tests/requirements.txt:1-11`): `numpy==2.4.6`, `scipy==1.17.1`, `pandas==2.3.3`, `pyarrow==18.1.0`, `scikit-learn==1.8.0`, `statsmodels==0.14.5` (newer SciPy alters a few tied RQ4 $p$-values; pandas 3 alters hourly resampling).
- **OS / Hardware Compatibility:**
  - **Linux + CUDA:** Cleanest target (Docker or 2 venvs with the `tsgm` `--no-deps` fix). Compute for all 12 open methods in `min`: ~1.1–1.6 h/dataset for Diffusion-TS on NVIDIA L4 (~12–14 GPU-h across all 9 datasets; ~39 min/dataset on H200); VAE ~130 s/dataset; ~5 GB disk (`docs/GETTING_STARTED.md:62-71`). Well within RTX A5000 budget (<24 h/seed).
  - **macOS (Apple Silicon / Intel):** High risk for full reproduction — (1) no Apple MPS acceleration (`config.py:539`, `docs/GETTING_STARTED.md:46`, defaults to CPU); (2) `gbdt` silently falls back to `sklearn.HistGradientBoosting` to dodge a Torch+XGBoost OpenMP segfault (`models.py:337-345`), breaking comparability and dropping task `ms_h24`.
  - **Windows:** Unsupported natively due to Unix `resource` import in `marathonts/bench/timing.py:10` (requires Docker/WSL).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| # | Dimension | Stage 1 (Paper Claim) | Stage 2 (Repo Reality — File & Line) | Impact / Severity |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Release & Commit Version** | Release `1.0.0` (`v1.0.0`, 13 Nov 2026); runs from commits `7fea7530` & `365232d6`. | Cloned `main` HEAD `d4424d9e` is **`1.0.1`** + docs commit (`marathonts/__init__.py:6`, `CITATION.cff:5-6`, `CHANGELOG.md:6-15`); internal commits `7fea7530`/`365232d6` are squashed/private (`docs/PROTOCOL_AMENDMENTS.md:9-13`). | **Low** — `CHANGELOG.md:15` confirms no protocol/result/table changes between `1.0.0` and `1.0.1`, but exact historical git tree is not public. |
| **2** | **Proprietary Methods in Code** | Compares 30 methods; proprietary `zseries`, `zEDGE`, `zEDGE_TS` code not released; rankings recomputable without them. | Confirmed verbatim: `zseries` raises `NotImplementedError` (`assemblers.py:71-77`); `zedge_ts`/`zedge_ts_long`/`zedge_ts_ar` do not exist in `generators/` and are filtered by `UNPUBLISHED_GENERATORS` (`config.py:198-202, 463-466`). Only **12 of 30** methods can be run from scratch; `vae_zseries*` (4 methods) are frozen-table carryovers (`config.py:225`, `run.py:448-512`), and `zedge*` (14 methods) exist only in `artifacts/run_h200/tables/`. | **Critical** — 18/30 main-run methods (including leaderboard places 1–11 and confirmatory C4) are `BLACK_BOX_AVOID`. |
| **3** | **VAE Early-Stopping Loss ($\beta=1$ vs $\beta=2$)** | $\beta$-VAE trained with `reconstruction + β·KL` ($\beta=2$) and stopped early on holdout loss (Sec 3.4, Fig. 3). | Training uses `BetaVAE(..., beta=2.0)` (`generators/builtin.py:101`), but `holdout_loss(X)` computes **`float(r + kl)` with $\beta=1$** (unweighted KL, deterministic $z=\mu$, `generators/builtin.py:61-66`). | **Medium** — Checkpoint selection minimizes unweighted ELBO ($\beta=1$) rather than the $\beta=2$ training objective. |
| **4** | **Chronos Revision Pin & Precision** | Loaded from `amazon/chronos-t5-small` at revision `a971ba2` (Sec 7). | `config.py:388-390` and `generators/builtin.py:414-416` pass **no `revision=` argument** to `ChronosPipeline.from_pretrained` (unlike TimesFM & Timestral); also uses `bfloat16` on CUDA vs `float32` on CPU (`builtin.py:416`). | **Medium** — Unpinned HF hub fetch could drift if upstream repo updates; CUDA vs CPU dtype differs. |
| **5** | **Diffusion-TS Hard Range Clipping** | Sec 9 Limitations highlights VAE's sigmoid ceiling bounding values to train range, omitting Diffusion-TS clipping. | `DiffusionTS.generate()` explicitly clamps outputs via **`((vals[:L] + 1) / 2).clip(0, 1)`** (`generators/builtin.py:387`), also bounding all Diffusion-TS values to train `[lo, hi]`. | **Medium** — Diffusion-TS also cannot extrapolate beyond train min/max bounds (matters for trending/heavy-tailed series). |
| **6** | **Pre-Split Gap Interpolation & Scaler Fit Scope** | Split in time with 168 h embargoes; all statistics fitted on train only (Sec 3.3, Fig. 1). | `_interp_short_gaps` (linear, $\le 6$ h) runs at `data.py:84` **before** splitting (`data.py:96-99`) — cannot reach `val`/`oot` due to 168 h embargoes, but a gap at `train` end can interpolate using up to 6 dropped embargo points. `lo, hi` min–max bounds fit on full `train` `[0:5000)` including early-stopping `holdout` `[4500:5000)` (`data.py:105-107`). | **Low** — Zero `val`/`oot` leakage; slight internal `core`/`holdout` and embargo-boundary nuance. |
| **7** | **Channel Scope of Assemblers & Joiners** | Generic seam jump over all 3 channels; joiners blend overlapping windows (Sec 4.1–4.2). | `QuiltSelect` (`assemblers.py:247`) and `Herding` (`assemblers.py:269-270`, against `X_core` not full train) use **channel 0 (value) only**. `Crossfade` & `WSOLA` (`joiners.py:22-23, 95`) blend **channel 0 only** and keep the earlier window's calendar over the overlap while marking seam at midpoint `n - o//2` (`joiners.py:98`). | **Low–Medium** — Explains why `zedge_zseries` + crossfade/WSOLA introduces 4% $\ge 3$ h calendar errors (Table 10). |
| **8** | **Fidelity Subsampling & Evaluator Details** | Table 9 / App K describe MMD ($T, 2T$) and F10 DCR on length-$T$ windows without mentioning temporal subsampling; F6.1 described as "GRU classifier". | `F6.4_mmd` subsamples windows **`[:, ::4]`** (42 pts), `F6.4_mmd_2T` uses **`[:, ::8]`** (`fidelity.py:671-672`); `F10` DCR & `memorisation_check.py:101-102` subsample **`[:, ::2]`** (84 pts, `fidelity.py:788-789`). `F6.1` is a **1-layer** `GRU(1, 16)` (`fidelity.py:316`). `F6.3` uses **24-lag** `Ridge(1.0)` (`fidelity.py:358, 373`). | **Medium** — Must match exact strides/architecture if comparing against published MarathonTS tables. |
| **9** | **MLP Excluded from Aggregated Leaderboard** | Sec 5.2 states MLP runs on U2.1 only in `min`/`mid`; does not highlight its leaderboard omission. | `leaderboard.py:224-239` restricts aggregated utility criteria (`agg=True`) to models covering **every** task of the criterion (`cover == need`), silently **dropping `mlp` from the classification criterion and overall leaderboard** in `min`/`mid` (only `linear` and `gbdt` count). | **Medium** — Overall leaderboard utility reflects only `linear` + `gbdt`, not neural evaluators. |
| **10** | **macOS GBDT Silent Fallback & Missing Task** | Paper reports XGBoost for `gbdt` on all 14 tasks (App E) without mentioning OS-dependent backend switching. | `models.py:337-345, 559-568` switches `gbdt` to **`sklearn.HistGradientBoosting`** by default on macOS (due to Torch+XGBoost OpenMP segfault), making scores incomparable and **dropping task `ms_h24` (U2.8)**! | **High (on macOS)** — Blocks apples-to-apples native macOS runs; Linux/Docker required. |
| **11** | **`tsgm==0.1.0` Unresolvable Dependency Set** | Sec 7 claims Docker image and pinned requirements cleanly reproduce environments. | `envs/lock/main-run-tsgm.txt:2-6` admits `tsgm==0.1.0` has **no resolvable dependency set** (`stochastic -> numpy<2` vs `tsgm -> numpy>=2`) and requires a 2-step `--no-deps` install; `Dockerfile:21` and `envs/tsgm.txt` do NOT use `--no-deps`. Also `Dockerfile:28` uses PyTorch `2.5.1` (Python 3.11) vs main-run `2.9.1` (Python 3.12.13). | **High (build risk)** — Requires manual `--no-deps` installation fix to build the VAE pool env cleanly. |
| **12** | **Unreported Extra Generators & Linear `qreg`** | Paper lists only `tsgm_vae` and `zEDGE` pool generators; linear models described with L2 regularization. | Repo also ships `real_windows` and `sdv_par` (`generators/builtin.py:126-205`, hinted only in Figs. 12–13); `TorchLinear` `qreg` uses **unregularized** smoothed pinball (`C=None`, `models.py:172, 191`). | **Low** — Helpful bonus controls (`real_windows`, `sdv_par`), minor spec detail on `qreg`. |
| **13** | **Bitcoin Upstream Mutability vs. Fixed Cutoff** | Sec 7 & 9 warn Bitcoin is re-uploaded daily so new downloads may drift. | Code pins `bitcoin_end = "2026-10-01"` (`config.py:317`, `datasets.py:127`), mitigating daily appends (only retroactive historical edits before Oct 2026 cause drift). However, both `pjm` and `bitcoin` require Kaggle API auth (`datasets.py:207-214`). | **Low–Medium** — Better controlled than paper prose implies, but requires Kaggle credentials. |
| **14** | **Published Core Metrics Set** | Sec 6.2 gives only illustrative examples of the core fidelity metrics. | `leaderboard.py:106-113` defines the exact 10 core metrics (`F1.2_w1`, `F2.1_ks_d24`, `F3.5_log_psd`, `F4.1_how_mean`, `F6.1_disc_score`, `F6.4_mmd`, `F7.1_roll_mean_ks`, `F7.2_roll_std_ks`, `F11.1_class_share_logratio`, `F5.7_seam_detect_auc_dev`). | **Low** — Clarifies exact headline leaderboard formula. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Does DISB Need MarathonTS's Exact Split for a Fair Head-to-Head Comparison?
- **Answer: YES (for the open 12-method univariate long-series track; NOT as a primary mixed-type tabular benchmark).**
- **Justification:**
  - MarathonTS's `CHRONOLOGICAL_SPLIT` with triple 168-hour embargoes (`min` profile: last 10,000 h → 5,000 train / 168 embargo / 2,332 val / 168 embargo / 2,332 OOT; internal 168 h embargo before last-10% holdout; $T=168, K=30, L=5{,}040$) is **methodologically sound and leak-free with respect to `val` and `OOT`**.
  - To compare DISB directly against MarathonTS's **12 open methods** (`vae_herding`, `diffusion_ts`, `timesfm`, `vae_quilting`, `vae_pctsp`, `vae_atsp`, `vae_greedy`, `chronos`, `vae_knn`, `vae_mbb`, `vae_rand`, `timestral`) — and optionally reuse the committed `artifacts/run_h200/tables/` and `artifacts/run_l4/tables/` reference scores — DISB must match the exact `data.py` prepared series (`data_hashes.json`), `target_params.json`, and `fidelity.py` + `utility.py` evaluators on Linux (XGBoost backend). MarathonTS's `@R.long_generators.register` / `@R.pool_generators.register` plugin interface (`docs/EXTENDING.md`) makes integrating DISB as a drop-in plugin clean.
  - **Scope caveat for Paper 4:** Because MarathonTS is **strictly univariate continuous hourly**, it does **not** exercise DISB's mixed-type (`p` continuous + `q` categorical) or multi-relational capabilities; its value for Paper 4 is specifically as a **long-horizon univariate continuity / stitching-vs-direct-generation** benchmark (especially directly challenging `Diffusion-TS` and `TimesFM 3.0` on `L = 5,040` steps under chronological drift).

### 4.2 Does the Original Split / Preprocessing Contain Methodological Flaws Requiring a Clean Variant?
- **Answer: YES — several non-split confounds and one broken diagnostic require clean-variant reporting alongside the matched run:**
  1. **Calendar-channel synthesis confound (High impact):** Encoding deterministic hour-of-week `(sin, cos)` as stochastic target channels penalizes pool generators (VAE has 3–20% $\ge 3$ h calendar errors, Table 10) while `diffusion_ts`, `chronos`, `timesfm`, and `timestral` receive exact valid calendars — directly distorting all 14 utility tasks (which take `sin/cos` hour-of-week as features). **Clean variant:** Supply a common valid deterministic calendar to ALL methods (including DISB as design $D$), as the authors themselves plan for v2 (Sec 9).
  2. **Proprietary dominance & U2.1 threshold asymmetry (High impact):** Places 1–11 of the main leaderboard are closed-source `zEDGE`/`zEDGE_TS` methods, and proprietary `zseries` uniquely consumes task U2.1 train thresholds while U2.1 is the confirmatory classification cell. **Clean variant:** Rank strictly on the **open 12-method field + DISB** (plus optionally apply the 3 open joiners `crossfade`, `wsola`, `quilt` to open assemblers like `vae_herding`/`vae_quilting` instead of proprietary `zseries`).
  3. **Hard `[0, 1]` clipping in both VAE and Diffusion-TS (Medium impact):** Both `tsgm_vae` (sigmoid + `clip(0,1)`) and `diffusion_ts` (`clip(0,1)`, `builtin.py:387`) cannot generate values outside train `[lo, hi]`, hurting drifting/heavy-tailed series (`bike`, `ett`, `bitcoin`, `beijing_pm25`). DISB should be evaluated without artificial `[0, 1]` hard clamping (using continuous z-score/robust scaling fitted on `train` core only).
  4. **Broken near-copy memorisation flag (Medium impact):** `overall.memorisation()` (`overall.py:136-151`) fails to flag even exact training copies. Report the signed log DCR ratio and exact-copy count from `memorisation_check.py` instead (and evaluate on full length-$T$ windows in addition to the repo's stride-2 `[:, ::2]` subsampling).
  5. **Minor internal leakage/exclusion cleanup (Low impact):** In a clean variant, fit scalers strictly on `core` (`[0:4332)`) rather than full `train`, run `_interp_short_gaps` post-split per partition, and fix `TsgmVAE` holdout early stopping to use $\beta=2$ (if retraining baselines).
  6. **Upstream data drift (`ett`, `bitcoin`) & Kaggle auth (`pjm`, `bitcoin`):** Always verify `content_hash()` against `data_hashes.json` (`run_l4` hash for `ett`, not drifted `run_h200` `ett`).

### 4.3 Exact DISB Packing Contract for MarathonTS
- **Target Window & Tensor Layout:**
  - Window length $W = T = 168$ (1 week of hourly observations), matching MarathonTS's native window contract.
  - Continuous target channels: **$p = 1$** (hourly scalar $x_t$, scaled strictly on `train` core via affine standardization or robust/min–max transform without hard upper/lower clipping on output, inverted back to real units `float64` before MarathonTS evaluation).
  - Categorical target channels: **$q = 0$** (univariate continuous benchmark).
- **Active Mask $m$:**
  - $m \in \{0, 1\}^{W}$: $m_t = 1$ for all valid hourly steps; in `train_windows`, MarathonTS drops windows containing $> 6$ h `NaN` gaps so training windows have $m = \mathbf{1}$ (if retaining long-gap windows in a clean variant, set $m_t = 0$ at missing positions and supervise only observed steps).
- **Supplied Deterministic Design $D$:**
  - $D \in \mathbb{R}^{W \times 2}$ carrying exact cyclic hour-of-week coordinates $(\sin(2\pi w_t / 168), \cos(2\pi w_t / 168))$ as **known conditioning design** — NEVER generated as noisy stochastic channels (matching how `DiffusionTS` imposes exact calendar channels in `generators/builtin.py:358-373`).
- **Encoder & Blockwise Recoupling:**
  - Scalar continuous encoder/decoder (identity / linear projection into WindowAxial model dimension; no categorical embeddings).
  - Backbone: WindowAxial attention over $W = 168$ (resolving 24 h daily and 168 h weekly cycles natively).
  - Blockwise recoupling: Single continuous block ($p=1, q=0$; trivial single-block coupling, or optional multi-scale temporal block recoupling across daily/weekly windows).
- **Two Exact Generation Modes (Matched to MarathonTS Families):**
  1. **Direct Long-Series Generator (`LongGenerator` plugin, primary comparison vs. `diffusion_ts`, `timesfm`, `chronos`, `timestral`):** Generate length $L = K \cdot T = 5{,}040$ autoregressively window-by-window with overlap $c = T/2 = 84$ hours: generate initial window $W_1$ unconditionally given random starting hour-of-week $D_1$, then generate each subsequent window $W_{m+1}$ conditioned on the trailing $84$ generated values via **frozen-network SMC / conditional Schrödinger-bridge infilling (Algorithm 11)** (or direct paired continuation training `[x_{0:84}] -> [x_{84:168}]` with exact continuing calendar $D_{m+1}$). Record chunk boundaries `seams = [168, 252, ..., 5040]` identically to `DiffusionTS` (`builtin.py:380-385`).
  2. **Window-Pool Generator (`PoolGenerator` plugin, controlled comparison vs. `tsgm_vae`):** Sample $N = 300$ windows of length $W = 168$ conditioned on uniformly sampled starting hours-of-week $D$, write to `pools/<ds>/disb/seed<k>.parquet`, and run MarathonTS's exact 8 open assemblers (`rand`, `greedy`, `atsp`, `pctsp`, `mbb`, `knn`, `quilting`, `herding`) on the DISB pool.

---

## Stage 5: Reproducibility Verdict (Per Experiment / Sub-group)

| Experiment Track | Datasets / Scope | Methods Covered | Verdict | Exact Evidence & Required Fixes / Blockers |
| :--- | :--- | :--- | :--- | :--- |
| **Track A: Open 12-Method Suite (Direct-Download Datasets, Linux CUDA)** | 7 open HTTP datasets (`ett`, `electricity`, `household`, `beijing_pm25`, `jena`, `metro`, `bike`), profile `min` (9,664 h, $K=30$, 10 seeds) | 8 open VAE assemblers (`vae_rand`, `vae_greedy`, `vae_atsp`, `vae_pctsp`, `vae_mbb`, `vae_knn`, `vae_quilting`, `vae_herding`) + 4 open long-series (`diffusion_ts`, `chronos`, `timesfm`, `timestral`) | **`ALMOST_SURELY_REPRODUCIBLE`** | Full code, configs, `data_hashes.json`, `target_params.json`, and evaluators exist and fit RTX A5000 compute (~12–14 GPU-h total for Diffusion-TS on L4). Requires documented fixes: (1) 2-step `--no-deps` install for broken `tsgm==0.1.0` resolver (`envs/lock/main-run-tsgm.txt:2-6`) in isolated Python 3.11/3.12 TF venv; (2) pin `pandas<3`, `ortools<10`, and `tests/requirements.txt`; (3) clone `Diffusion-TS` at `566307e6cf2d8095e58de4c6e3a6ae965b69b5b5`; (4) explicitly pin Chronos revision `a971ba2`; (5) run on Linux (not macOS). Caveats: `ett` matches replication-run hash (not drifted `run_h200`); `TimesFM 3.0` & `elkai` are non-commercial; `Timestral` restricts >\$20M/mo companies. |
| **Track B: Open 12-Method Suite (Kaggle Datasets, Linux CUDA)** | 2 Kaggle datasets (`pjm`, `bitcoin`), profile `min` (10 seeds) | Same 12 open methods | **`ALMOST_SURELY_REPRODUCIBLE`** | Same fixes as Track A **plus** requires Kaggle API credentials (`~/.kaggle/kaggle.json`, `datasets.py:207-214`) or manual raw CSV placement, and depends on historical Bitcoin rows before `2026-10-01` remaining unaltered to match hash `1958c198488ef857`. |
| **Track C: Published-Table Statistical Re-Analysis** | Committed `artifacts/run_h200/tables/` (30 methods) & `artifacts/run_l4/tables/` (16 methods) | `marathonts.hypotheses.run` (rankings, RQ0–RQ6, RQ8–RQ9, C1–C4) | **`FULLY_REPRODUCIBLE`** | All Parquet tables committed in repo and verified by CI (`tests/test_published.py:60-83`) under pinned `tests/requirements.txt` (reproduces leaderboard/hypotheses within `atol=1e-5`; raw-data slices RQ7/CS12/CS15 require prepared data). |
| **Track D: Proprietary 18-Method Suite (Main Leaderboard Ranks 1–11 & Confirmatory C4)** | All 9 datasets, profile `min` | 12 `zedge_*` methods, `zedge_ts_long`, `zedge_ts_ar`, `vae_zseries`, and `vae_zseries_{xfade,wsola,quilt}` (joiners are open, but evaluated on unreleased `zseries` paths) | **`BLACK_BOX_AVOID`** | **Hard blocker — proprietary unreleased code/weights:** `zseries` raises `NotImplementedError` (`marathonts/bench/assemblers.py:71-77`); `zedge_ts`, `zedge_ts_long`, `zedge_ts_ar` are absent from `generators/` and stripped by `UNPUBLISHED_GENERATORS` (`marathonts/bench/config.py:198-202, 463-466`). Results exist solely as frozen pre-computed Parquet snapshots (`run.py:448-512`, `tables/frozen.json`). Cannot be trained, sampled, or verified from scratch. |
| **Track E: Native macOS End-to-End Execution** | Any dataset, native macOS (without Linux/Docker) | Full pipeline with `gbdt` | **`BLACK_BOX_AVOID`** *(use Linux/Docker)* | `marathonts/bench/models.py:337-345, 559-568` silently replaces XGBoost with `sklearn.HistGradientBoosting` on `Darwin` (OpenMP segfault with Torch), producing incomparable utility scores and dropping multi-step task `ms_h24` (U2.8); no Apple MPS support (`config.py:539`). |

### Summary Classification for Paper 4 Master Registry (`05_marathonts`)
- **Open 12-method univariate long-series benchmark (Linux CUDA):** `ALMOST_SURELY_REPRODUCIBLE` (clean plugin integration path for DISB; requires `tsgm` `--no-deps` workaround, dual-venv/Docker isolation, Kaggle token for `pjm`/`bitcoin`, and explicit exclusion of all 18 proprietary `zypl.ai` methods).
- **Published statistical tables & re-analysis:** `FULLY_REPRODUCIBLE`.
- **Proprietary 18-method suite (`zEDGE`, `zEDGE_TS`, `zseries`, `vae_zseries*`):** `BLACK_BOX_AVOID`.
