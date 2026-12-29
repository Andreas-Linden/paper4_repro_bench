# Figures Inventory — Paper #38: IPMF (`arXiv:2410.02601v5`)

**Source:** Local arXiv `2410.02601.pdf` (44 pages, `arXiv:2410.02601v5 [cs.LG] 3 Mar 2026`) and `src/pics/` (47 PNG image files total).  
**Epistemic boundary:** All captions, text claims, visual inspections, and plot-read values are extracted strictly from local paper files (`2410.02601.pdf`, `src/iclr2026_conference.tex`, and `src/pics/**/*.png`). No external repository or web resource was consulted.

---

## Summary Table of All 10 Compiled Figures (51 `\includegraphics` Calls / 47 Unique PNG Assets; 0 Unused Disk Files; 8 Commented-Out Legacy Calls)

| Compiled Figure | Source PNG File(s) (`src/pics/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `ipmf_diagramm_new.png` (1 file) | p. 1 | `fig:teaser` | Conceptual Venn-diagram schematic of IPF, IMF, and IPMF projections | Compiled |
| **Figure 2** | `high-dim-gauss/{forward_gauss_new,reverse_gauss_new,A_conv,mean_conv,sigma_conv}.png` (5 files) | p. 7 | `fig:ipmf-gauss` | **Empirical log-scale convergence plots** (128D Gaussian closed-form IPMF, 100 steps, 3 initializations) | Compiled |
| **Figure 3** | `cmnist/ipmf_cmnist_{input,dsbm_eps_10_ind_start_imf_10,dsbm_eps_10_inversed_prior_ipmf_10,asbm_eps_10_ind_start_imf_10,asbm_eps_3_inversed_prior_ipmf_10}.png` (5 files) | p. 8 | `fig:c_mnist_ipmf` | Qualitative Colored MNIST `3 → 2` ($32\times 32$) translation grids (DSBM & ASBM; note `eps_3` filename!) | Compiled |
| **Figure 4** | `celeba/main_text_3x3/*.png` (16 calls / 13 unique files; `input_3.png` reused 4×) | p. 9 | `fig:celeba_64_samples_ASBM_DSBM` | Qualitative CelebA $64\times 64$ *male*$\to$*female* (`3×3` grids × 4 couplings × DSBM & ASBM, $\epsilon=1$) | Compiled |
| **Figure 5** | `celeba/{IPMF_IMF_cost,IPMF_IMF_FID_DSBM,IPMF_IMF_FID_ASBM}.png` (3 files) | p. 10 | `fig:fid_l2_plots_ipmf` | **Empirical CelebA $64\times 64$ test `L2 cost` (`MSE`) and `FID` vs IPMF iteration (`0..19`)** | Compiled |
| **Figure 6** | `{inputs,ind,id}_FFHQ.png` (3 files; named `FFHQ` despite AFHQ cat→wild content) | p. 10 | `fig:afhq-images` | Qualitative AFHQ $512\times 512$ *cat*$\to$*wild* translations (`DSBM-IMF-OT`, `DSBM-Identity`, 6 test cats) | Compiled |
| **Figure 7** | `swiss_roll/*.png` (12 files) | p. 40 | `fig:swiss_roll` | Qualitative 2D `Gaussian → Swiss roll` ($\epsilon=0.1$) starting couplings & learned trajectories (DSBM & ASBM) | Compiled |
| **Figure 8** | `celeba/main_text_3x3/input_3.png` (reused) + `celeba/{dsbm_mbot_False_020_f_gamma_0.1_paper_pics_gen_3x3,asbm_id_gen_3x3_eps_10}.png` (3 calls / 2 new files) | p. 40 | `fig:celeba_exps_dsbm_eps_10` | Qualitative CelebA $64\times 64$ *male*$\to$*female* with `Identity` init at $\epsilon=10$ (note `gamma_0.1` filename!) | Compiled |
| **Figure 9** | `celeba/IPMF_cmmd_{DSBM,ASBM}.png` (2 files) | p. 41 | `fig:cmmd_plots_ipmf` | **Empirical CelebA $64\times 64$ test `CMMD` vs IPMF iteration (`0..19`)** | Compiled |
| **Figure 10** | `cmnist/traj.png` (1 file) | p. 43 | `fig:inv_seven_recip` | Qualitative *Inverted 7* Brownian Bridge trajectory visualization ($t \in \{0, 0.01, 0.5, 0.99, 1.0\}$) | Compiled |
| *(Commented out)* | `IPMF_nfe_100_f_eps_1_CelebA64_IMF_FID.png`, `ipmf_input_celeba.png`, `dsbm_ipmf_{SD,ddpm}_samples.png`, `ipmf_gen_celeba_dsbm_id_eps10_{x0,x1}.png`, `rf/rf_{one_way,bi_dir}_cropped.png` (8 calls) | — | *(commented)* | Earlier draft CelebA plots/grids and commented-out Rectified Flow unidirectional vs bidirectional study (`L846, 2845–2884, 3228–3236`; image files stripped from arXiv tarball) | **Not compiled** |

---

## Figure 1: Diagrams of IPF, IMF, and Unified IPMF (`pics/ipmf_diagramm_new.png`)

* **PDF Location:** Page 1 (`iclr2026_conference.tex` L151–157, `\label{fig:teaser}`).
* **Axes / Plotted Datasets / Plotted Models:** Conceptual Venn-diagram schematic (no numeric axes).
* **Caption & Text Claims:**
  * Caption (p. 1): Diagrams of IPF, IMF, and unified IPMF procedure. All procedures aim to converge to the Schrödinger Bridge (`SB`), i.e., a Markovian (`M`) process in the reciprocal class (`R`), with marginals $p_0$ and $p_1$.
  * Section 3.1 (p. 4): IPMF combines alternating reciprocal ($\text{proj}_\mathcal{R}$), Markovian ($\text{proj}_\mathcal{M}$), and marginal ($\text{proj}_0, \text{proj}_1$) projections; reduces to IMF when initialized in $\Pi(p_0, p_1)$ with Brownian bridge and to IPF when initialized Markovian in $\mathcal{R}$ with $p_0$ or $p_1$.
* **Plot-Read Observations (`read_file` on `ipmf_diagramm_new.png` & `page-01.png`):**
  * Legend on right: green = *"Has marginal $p_0$ or $p_1$"*; orange = *"In the reciprocal class (R) or Markovian (M)"*; gray = *"Lacks a property"*.
  * Top-left (**IPF**): Both `R` and `M` are permanently orange; left Venn (`q^{2k+1}`) has green `p_0` and gray `p_1`, arrow right labeled `proj_1` leads to `q^{2k+2}` (gray `p_0`, green `p_1`), arrow left labeled `proj_0` returns to `q^{2k+1}`. **Parity mismatch vs Eqs. (4)–(5) (Sec. 2.2):** Eqs. (4)–(5) define $q^{2k+1} = \text{proj}_1(q^{2k})$ (has $p_1$) and $q^{2k+2} = \text{proj}_0(q^{2k+1})$ (has $p_0$) — reversed relative to Figure 1's subscripts!
  * Top-right (**IMF**): Both `p_0` and `p_1` are permanently green; `q^{2k+1}` has orange `R`, gray `M`, arrow right `proj_M` leads to `q^{2k+2}` (gray `R`, orange `M`), arrow left `proj_R` returns.
  * Bottom (**IPMF**): 4-step cycle `q^{4k+1}` (green `p_0`, orange `R`, gray `p_1, M`) $\xrightarrow{\text{proj}_1(\text{proj}_M)}$ `q^{4k+2}` (green `p_1`, orange `M`, gray `p_0, R`) $\xrightarrow{\text{proj}_R}$ `q^{4k+3}` (green `p_1`, orange `R`, gray `p_0, M`) $\xrightarrow{\text{proj}_0(\text{proj}_M)}$ `q^{4k+4}` (green `p_0`, orange `M`, gray `p_1, R`) $\xrightarrow{\text{proj}_R}$ back to `q^{4k+1}`.
* **Scientific Claim:** Visually demonstrates that bidirectional IMF executes a 4-stage cycle uniting IPF marginal projections ($\text{proj}_0, \text{proj}_1$) with IMF reciprocal/Markovian projections ($\text{proj}_\mathcal{R}, \text{proj}_\mathcal{M}$).

---

## Figure 2: Convergence of IPMF on 128D Gaussians (`pics/high-dim-gauss/*.png`)

* **PDF Location:** Section 4, p. 7 (`iclr2026_conference.tex` L554–592, `\label{fig:ipmf-gauss}`).
* **Layout & Axes:** 5 log-Y panels (`IPMF steps (k)` on X-axis `0..100`):
  * **(a) `forward_gauss_new.png`:** Title `Forward KL vs IPMF step (D = 128, ε=0.3)`; Y-axis `10^{-9}..10^3` labeled `KL(q^{4k}(x_0, x_1)||q^*(x_0, x_1))`.
  * **(b) `reverse_gauss_new.png`:** Title `Reverse KL vs IPMF step (D = 128, ε=0.3)`; Y-axis `10^{-9}..10^3` labeled `KL(q^*(x_0, x_1)||q^{4k}(x_0, x_1))`.
  * **(c) `A_conv.png`:** Title `Convergence of optimality matrix A to 1/ε I.`; Y-axis `10^{-6}..10^4` labeled `||A - (1/ε) I_D||_2`.
  * **(d) `mean_conv.png`:** Title `Convergence of ν.`; Y-axis `10^{-8}..10^3` labeled `||Σ_1^{-1/2}(ν_k - μ_1)||_2`.
  * **(e) `sigma_conv.png`:** Title `Convergence of S.`; Y-axis `10^{-16}..10^4` labeled `||S_k^{-1/2} Σ_1 S_k^{-1/2} - I_D||2` (unsubscripted `2`).
* **Plotted Datasets / Models:** Closed-form discrete-time Gaussian IPMF ($D=128, \epsilon=0.3, N=3$ uniform intermediate points, $p_0 = \mathcal{N}(\mathbf{0}, \Sigma_0)$, $p_1 = \mathcal{N}(\mathbf{3}, \Sigma_1)$) across 3 starting processes: blue = `IPF starting processs` [sic], orange = `IMF (ASBM) starting process`, green = `Independent p_0 → p_0 starting process`.
* **Caption & Text Claims:**
  * Section 4.1 (p. 8): Both forward $\text{KL}(q^* \| q^{4k})$ and reverse $\text{KL}(q^{4k} \| q^*)$ converge, and all three error quantities from Eq. (12) decay exponentially to zero; IMF preserves exact marginals ($\nu = \mu_1, S = \Sigma_1$) while converging in $A$, whereas IPF preserves $A = \epsilon^{-1}I_D$ while converging in marginals.
* **Plot-Read Observations (`read_file` on all 5 PNGs & `page-07.png`):**
  * **CRITICAL Y-AXIS LABEL SWAP BETWEEN (a) AND (b):** Panel (a) is titled `"Forward KL"` (defined in Sec. 1 & Sec. 4.1 as $\text{KL}(q^* \| q^{4k})$) yet its Y-axis prints `KL(q^{4k}(x_0, x_1) || q^*(x_0, x_1))` (reverse KL); Panel (b) is titled `"Reverse KL"` yet prints `KL(q^*(x_0, x_1) || q^{4k}(x_0, x_1))` (forward KL)! Moreover, at $k=0$ the orange IMF curve starts slightly lower in panel (b) (`~30`) than in panel (a) (`~80`), confirming the plotted data correspond to the two KL directions whose Y-axis labels were swapped.
  * **Legend & Axis Typos:** All 5 panels misspell `"IPF starting processs"` (triple `s`). Panel (e) misses LaTeX subscript on `||...||2`.
  * **Visual Numeric Readings (Log-Linear Exponential Decay across $k=0 \to 100$):**
    * **(a) & (b) KL divergences:** All three curves become straight parallel lines on the log-Y plot after $k \approx 5$ (identical asymptotic contraction rate per step, losing ~1 order of magnitude per ~10 steps). At $k=99$: `IMF (ASBM)` reaches **`~2×10^{-9}`**, `Independent p_0 → p_0` reaches **`~1×10^{-8}`**, and `IPF` reaches **`~3×10^{-8}`** (so non-classic `Independent p_0 → p_0` consistently outperforms `IPF` across all 100 steps!).
    * **(c) `||A - (1/ε) I_D||_2`:** `IPF` sits flat at numerical floor **`~1×10^{-7}`** (`≈ 0`); both `IMF` (orange) and `Independent p_0 → p_0` (green) start at **`~3.3`**, drop sharply at $k=1..2$ (`~1.0` / `~0.6`), and decay log-linearly to **`~3×10^{-5}`** (`IMF`) and **`~2×10^{-5}`** (`Independent p_0 → p_0`) by $k=99$.
    * **(d) `||Σ_1^{-1/2}(ν_k - μ_1)||_2`:** `IMF` is identically `= 0` (not plotted on log scale); `IPF` and `Independent p_0 → p_0` start near **`~10^3`** and decay log-linearly to **`~8×10^{-9}`** (`IPF`) and **`~2×10^{-9}`** (`p_0 → p_0`) at $k=99$.
    * **(e) `||S_k^{-1/2} Σ_1 S_k^{-1/2} - I_D||_2`:** `IMF` sits flat at float64 machine precision **`~10^{-14}`** (`≈ 0`); `IPF` and `Independent p_0 → p_0` start around **`~5–10`** and decay almost identically to **`~10^{-10}`** at $k=99$.
* **Scientific Claim:** Empirically supports the General Conjecture (Sec. 3.2) that high-dimensional Gaussian IPMF converges exponentially at small $\epsilon=0.3$ (far below Theorem 3.2's large-$\epsilon$ bound) from arbitrary initializations including `Independent p_0 → p_0`.

---

## Figure 3: Colored MNIST `3 → 2` Translation (`pics/cmnist/ipmf_cmnist_*.png`)

* **PDF Location:** Section 4.3/4.4, p. 8 (`iclr2026_conference.tex` L673–709, `\label{fig:c_mnist_ipmf}`).
* **Layout & Axes:** 5 horizontal strips of $32\times 32$ RGB images (4 rows of input digit `3` in colors green, blue/purple, red, orange-yellow; 4 stochastic generated `2` samples per row for each model): `(a) x ~ p_0`, `(b) DSBM-IMF`, `(c) DSBM-Inverted 7`, `(d) ASBM-IMF`, `(e) ASBM-Inverted 7`.
* **Caption & Text Claims:**
  * Caption (p. 8): Samples from DSBM and ASBM learned with IPMF using IMF and $q^{\text{inv} 7}$ starting processes on Colored MNIST `3 → 2` ($32\times 32$) translation for **$\epsilon = 10$**.
  * Section 4.4 (p. 9): Both DSBM and ASBM from both IMF and *Inverted 7* fit target class `2` and preserve input digit color.
* **Plot-Read Observations (`read_file` on `page-08.png`):**
  * **SOURCE FILENAME ANOMALY (`ε = 3` vs `ε = 10`):** Panel `(e) ASBM-Inverted 7` loads `pics/cmnist/ipmf_cmnist_asbm_eps_3_inversed_prior_ipmf_10.png` (**`eps_3`**, whereas panels b, c, d all load `eps_10`!), directly conflicting with the caption claim `"for ε = 10"`.
  * Visually, all four methods translate every `3` into recognizable `2` digits while preserving green/purple/red/orange color hues (`DSBM-Inverted 7` row 3 shows a slight reddish-pink shift vs pure red; `ASBM-Inverted 7` row 2 shows slightly noisier blue strokes and row 1 shows tighter color saturation consistent with smaller volatility $\epsilon = 3$).
  * **No quantitative metrics** (e.g., FID, MSE, classifier accuracy) are reported for Colored MNIST anywhere in the paper.
* **Scientific Claim:** Qualitative proof-of-concept that IPMF recovers color-preserving unpaired image translation even when initialized from an adversarial/off-domain coupling (*Inverted 7*).

---

## Figure 4: CelebA $64\times 64$ *Male* $\to$ *Female* Qualitative Grid (`pics/celeba/main_text_3x3/*.png`)

* **PDF Location:** Section 4.4, p. 9 (`iclr2026_conference.tex` L725–836, `\label{fig:celeba_64_samples_ASBM_DSBM}`).
* **Layout & Axes:** 4 rows corresponding to initializations (`IMF-OT`, `DDPM SDEdit`, `SD SDEdit`, `Identity`) × 4 columns: `x_0 ~ p_0` (3 male test inputs stacked vertically), `DSBM-*` (`3×3` stochastic draws), `ASBM-*` (`3×3` draws), and `x_1 ~ q^0` (3 corresponding initial-coupling target images). All at $\epsilon = 1$.
* **Caption & Text Claims:**
  * Caption (p. 9) & Section 4.4: All models converge to female target distribution and preserve semantic alignment (hair color, background), while outputs vary with initialization coupling.
* **Plot-Read Observations (`read_file` on `page-09.png`):**
  * The same 3 male test faces (`input_3.png`: man with glasses on white text backdrop, man with sunglasses/tan skin, man on blue/red backdrop) appear across all 4 rows.
  * In `IMF-OT` (row 1), `x_1 ~ q^0` (`independent.png`) shows unrelated female faces; both `DSBM-IMF-OT` and `ASBM-IMF-OT` generate realistic female faces with noticeable pose/background/hair variation across the 3 draws (explaining higher MSE `0.16–0.17`).
  * In `DDPM SDEdit` (row 2) and `SD SDEdit` (row 3), `x_1 ~ q^0` already closely preserves background, glasses/face pose, and lighting; translated `DSBM` and `ASBM` outputs preserve eyeglasses and background geometry much more tightly than `IMF-OT`.
  * In `Identity` (row 4), `x_1 ~ q^0` equals `x_0`; `ASBM-Identity` preserves almost exact pixel layout and glasses (matching its ultra-low MSE `0.03` in Fig. 5a) but looks noticeably more masculine / less translated (matching its high FID `33.11` in Fig. 5c!), whereas `DSBM-Identity` transforms facial features more clearly into female faces (matching FID `19.58` in Fig. 5b and MSE `0.07` in Fig. 5a). **This visual observation independently corroborates that Tables 2 & 7 swapped the DSBM and ASBM blocks!**
* **Scientific Claim:** Different starting couplings induce distinct learned translations along the generation-quality vs input-output similarity Pareto frontier.

---

## Figure 5: CelebA $64\times 64$ Test MSE and FID vs IPMF Iteration (`pics/celeba/IPMF_IMF_{cost,FID_DSBM,FID_ASBM}.png`)

* **PDF Location:** Section 4.4, p. 10 (`iclr2026_conference.tex` L946–969, `\label{fig:fid_l2_plots_ipmf}`).
* **Layout & Axes:** 3 line plots across `IPMF` iteration `0..19` (20 iterations total, ticks every 2):
  * **(a) `IPMF_IMF_cost.png`:** Y-axis `L2 cost` (`0.025..0.200`), plotting all 8 models (`DSBM-{IMF, SD SDEdit, DDPM SDEdit, Identity}`, `ASBM-{IMF, DDPM SDEdit, SD SDEdit, Identity}`).
  * **(b) `IPMF_IMF_FID_DSBM.png`:** Y-axis `FID` (`~15..70`), plotting all 4 `DSBM` couplings.
  * **(c) `IPMF_IMF_FID_ASBM.png`:** Y-axis `FID` (`~10..68`), plotting all 4 `ASBM` couplings.
* **Caption & Text Claims:**
  * Caption (p. 10) & Section 4.4: Test FID and MSE$(x_0, \hat{x}_1)$ as functions of IPMF iteration on CelebA $64\times 64$ *male*$\to$*female*; higher-similarity couplings keep lower MSE while higher-quality couplings achieve lower FID.
* **Plot-Read Observations (`read_file` on all 3 PNGs — PROVES TABLES 2 & 7 SWAPPED DSBM AND ASBM!):**

### Plot-Read Trajectories vs Compiled Table 2 (Final Iteration = 19)

| Model & Coupling | Fig. 5(b/c) FID @ `iter=0` | Fig. 5(b/c) FID @ `iter=10` | **Fig. 5(b/c) FID @ `iter=19`** | **Table 2 Printed FID** | Fig. 5(a) L2 Cost @ `iter=0` | **Fig. 5(a) L2 Cost @ `iter=19`** | **Table 2 Printed MSE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DSBM-IMF`** | `~27.6` | `~17.6` | **`~19.3`** | `13.65` *(ASBM!)* | `~0.123` | **`~0.175`** | `0.16` *(ASBM!)* |
| **`DSBM-DDPM SDEdit`** | `~32.8` | `~22.5` | **`~21.8`** | `14.84` *(ASBM!)* | `~0.028` | **`~0.072`** | `0.09` *(ASBM!)* |
| **`DSBM-SD SDEdit`** | `~36.0` | `~22.2` | **`~20.6`** | `22.65` *(ASBM!)* | `~0.030` | **`~0.082`** | `0.04` *(ASBM!)* |
| **`DSBM-Identity`** | `~68.6` | `~21.8` | **`~19.6`** | `33.11` *(ASBM!)* | `~0.019` | **`~0.073`** | `0.03` *(ASBM!)* |
| **`ASBM-IMF`** | `~12.5` | `~12.3` | **`~13.7`** | `19.32` *(DSBM!)* | `~0.207` | **`~0.156`** | `0.17` *(DSBM!)* |
| **`ASBM-DDPM SDEdit`** | `~26.8` | `~18.3` | **`~14.8`** | `21.84` *(DSBM!)* | `~0.037` | **`~0.086`** | `0.07` *(DSBM!)* |
| **`ASBM-SD SDEdit`** | `~30.4` | `~24.7` | **`~22.7`** | `20.64` *(DSBM!)* | `~0.041` | **`~0.041`** | `0.08` *(DSBM!)* |
| **`ASBM-Identity`** | `~67.0` | `~30.8` | **`~33.1`** | `19.58` *(DSBM!)* | `~0.020` | **`~0.034`** | `0.07` *(DSBM!)* |

  * **CRITICAL PAPER-INTERNAL CONTRADICTION PROVEN:** Every single one of the 8 FID and 8 MSE final values at `iter = 19` in Figure 5 matches **the opposite solver block** in compiled Tables 2 and 7 (and matches the commented-out pre-camera-ready tables in `iclr2026_conference.tex` L879–880, L1052–1053, as well as Section 4.4 prose L940!).
  * **Convergence Dynamics Observed:**
    * For `DSBM`, all 4 couplings converge in FID to a tight band (`19.3–21.8`) by iter 19, while L2 cost steadily *rises* across iterations for all 4 couplings (`DSBM-IMF` drops from `0.123` to `0.077` at iter 2 before climbing monotonically to `0.175` at iter 19; `SD/DDPM/Identity` rise smoothly from `0.02–0.03` to `0.072–0.082`, clearly not yet converged at iter 19!).
    * For `ASBM`, `ASBM-IMF` already hits `FID ~11.0–12.5` at iters 0–1 then drifts slightly upward to `13.7` at iter 19; `ASBM-DDPM SDEdit` drops steadily from `26.8` to `14.8`; `ASBM-SD SDEdit` plateaus near `22.7–24.5`; `ASBM-Identity` drops from `67.0` to `30.8–35.0` while keeping nearly flat L2 cost (`0.020 → 0.034`).
* **Scientific Claim:** Illustrates convergence dynamics across 20 IPMF iterations and how coupling initialization controls the quality-vs-similarity trajectory.

---

## Figure 6: AFHQ $512\times 512$ *Cat* $\to$ *Wild* Translations (`pics/{inputs,ind,id}_FFHQ.png`)

* **PDF Location:** Section 4.4, p. 10 (`iclr2026_conference.tex` L972–996, `\label{fig:afhq-images}`).
* **Layout & Axes:** 3 horizontal strips of 6 high-resolution ($512\times 512$) animal images: `(a) Input AFHQ cat images`, `(b) DSBM-IMF-OT translation results`, `(c) DSBM-Identity translation results`.
* **Caption & Text Claims:**
  * Caption (p. 10): Results of AFHQ at $512\times 512$ for *cat*$\to$*wild* learned with DSBM for **$\epsilon = 1$** (note contradiction with Appendix E.10 p. 43 stating **$\sigma^2 = 5$**!).
* **Plot-Read Observations (`read_file` on `page-10.png`):**
  * Despite filenames `*_FFHQ.png`, all 6 images are indeed AFHQ cats (row a) translated into wild felines/canids (lions, lynx, leopard, arctic fox).
  * `DSBM-Identity` (c) visibly preserves the exact head geometry, ear position, eye placement, and fur coloration of each input cat more closely than `DSBM-IMF-OT` (b) (e.g., cat 1 white cat → white fox/wolf preserving eye shape; cat 2 orange tabby → lion keeping exact framing), matching Table 3's lower MSE (`0.054` vs `0.085`) and higher FID/CMMD (`65.19 / 0.731` vs `53.42 / 0.591`).
* **Scientific Claim:** Demonstrates that the IPMF coupling trade-off scales to high-resolution $512\times 512$ images.

---

## Figure 7: 2D `Gaussian → Swiss Roll` Trajectories (`pics/swiss_roll/*.png`)

* **PDF Location:** Appendix E.1, p. 40 (`iclr2026_conference.tex` L2734–2820, `\label{fig:swiss_roll}`).
* **Layout & Axes:** 3 rows × 4 columns (12 2D scatter/trajectory plots without numeric tick labels):
  * Row 1: `(a) x_0 ~ p_0, x_1 ~ p_1`, `(b) IMF starting process`, `(c) IPF starting process`, `(d) Identity`.
  * Row 2: `(e) x_0 ~ p_0`, `(f) DSBM-IMF`, `(g) DSBM-IPF`, `(h) DSBM-Identity`.
  * Row 3: `(i) x_1 ~ p_1`, `(j) ASBM-IMF`, `(k) ASBM-IPF`, `(l) ASBM-Identity`.
* **Caption & Text Claims:**
  * Caption (p. 40) & Section 4.2 (p. 8): Learned processes for `Gaussian → Swiss roll` ($\epsilon = 0.1$) using IMF, IPF, and *Identity* starting processes; all learned trajectories are relatively straight and recover the Swiss roll regardless of initialization.
* **Plot-Read Observations (`read_file` on `page-40.png`):**
  * Row 1 clearly contrasts the 3 initializations: `(b) IMF` shows long crossing Brownian bridge paths from Gaussian points to random Swiss roll points; `(c) IPF` shows Brownian diffusion spreading outward without matching the Swiss roll; `(d) Identity` shows Brownian bridge loops returning from $x_0$ back to $x_0$ on the Gaussian cloud.
  * Rows 2–3 show all 6 trained models (`DSBM/ASBM × {IMF, IPF, Identity}`) accurately landing red fitted samples on the Swiss roll spiral with short, non-crossing local trajectories (black curves with green starts and yellow ends).
  * **Minor Figure Typos:** Panel `(e)` legend reads `"Input distirubtion p_0"` (misspelled `distribution`); panel `(h)` legend labels the path `"Trajectory of s_θ"` instead of `"Intermediate points"` (`f, g`) or `"Intermediate predictions"` (`j, k, l`).
* **Scientific Claim:** Visually verifies convergence of both continuous-time (`DSBM`) and discrete-time (`ASBM`) IPMF to the same 2D Schrödinger bridge from IMF, IPF, and naive *Identity* initializations.

---

## Figure 8: CelebA $64\times 64$ `Identity` Initialization at $\epsilon = 10$ (`pics/celeba/{main_text_3x3/input_3,dsbm_mbot_False_020_f_gamma_0.1_paper_pics_gen_3x3,asbm_id_gen_3x3_eps_10}.png`)

* **PDF Location:** Appendix E.4, p. 40 (`iclr2026_conference.tex` L2891–2918, `\label{fig:celeba_exps_dsbm_eps_10}`).
* **Layout & Axes:** 3 panels: `(a) x ~ p_0` (same 3 male inputs as Fig. 4), `(b) DSBM-Identity` (`3×3`), `(c) ASBM-Identity` (`3×3`), trained at $\epsilon = 10$.
* **Caption & Text Claims:**
  * Caption (p. 40) & Appendix E.4 (p. 40): Results for *male*$\to$*female* CelebA with `Identity` initialization at $\epsilon = 10$ (paired with Table 7).
* **Plot-Read Observations (`read_file` on `page-40.png` and zoomed PNGs):**
  * **Filename Parameter Anomaly:** Panel `(b) DSBM-Identity` loads `dsbm_mbot_False_020_f_gamma_0.1_paper_pics_gen_3x3.png` (showing `gamma_0.1` instead of `eps_10`, whereas panel `(c)` loads `asbm_id_gen_3x3_eps_10.png`).
  * Visually, at $\epsilon = 10$ both models break away much further from input pose/glasses than at $\epsilon = 1$ (no glasses preserved in row 1 of either `(b)` or `(c)`). Panel `(b) DSBM-Identity` produces cleaner, more natural CelebA female faces with realistic skin tones and sharper features, whereas `(c) ASBM-Identity` shows heavier color oversaturation (orange skin, dark harsh shadows) and slight GAN blur/artifacts — visually supporting the suspicion that Table 7's `Identity ε=10` numbers (`65.50 / 0.16` under DSBM vs `27.47 / 0.11` under ASBM) may ALSO have been swapped along with the rest of the DSBM/ASBM blocks (to be checked in Stage 2).
* **Scientific Claim:** Illustrates increased stochasticity and lower input similarity at higher volatility $\epsilon = 10$ for `Identity`-initialized IPMF.

---

## Figure 9: CelebA $64\times 64$ Test CMMD vs IPMF Iteration (`pics/celeba/IPMF_cmmd_{DSBM,ASBM}.png`)

* **PDF Location:** Appendix E.4, p. 41 (`iclr2026_conference.tex` L3020–3035, `\label{fig:cmmd_plots_ipmf}`).
* **Layout & Axes:** 2 line plots across `IPMF` iteration `0..19`, Y-axis `CMMD` (`0.25..1.10`):
  * **(a) `IPMF_cmmd_DSBM.png`:** `DSBM-{IMF, SD SDEdit, DDPM SDEdit, Identity}`.
  * **(b) `IPMF_cmmd_ASBM.png`:** `ASBM-{IMF, DDPM SDEdit, SD SDEdit, Identity}`.
* **Caption & Text Claims:**
  * Appendix E.4 (p. 39–40): CMMD curves mirror FID behavior across IPMF iterations; final values tabulated in Table 8.
* **Plot-Read Observations (`read_file` on both PNGs — PROVES TABLE 8 SWAPPED `DDPM SDEdit` & `SD SDEdit` UNDER `DSBM`!):**

| Model & Coupling | Fig. 9 CMMD @ `iter=0` | Fig. 9 CMMD @ `iter=10` | **Fig. 9 CMMD @ `iter=19`** | **Table 8 Printed CMMD** | Match Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`DSBM-IMF`** (blue) | `~0.68` | `~0.31` | **`~0.32`** | `0.32` | Matches |
| **`DSBM-DDPM SDEdit`** (green) | `~0.57` | `~0.35` | **`~0.34`** | `0.46` | **SWAPPED with SD SDEdit!** |
| **`DSBM-SD SDEdit`** (orange) | `~0.59` | `~0.47` | **`~0.46`** | `0.34` | **SWAPPED with DDPM SDEdit!** |
| **`DSBM-Identity`** (red) | `~1.07` | `~0.36` | **`~0.33`** | `0.33` | Matches |
| **`ASBM-IMF`** (blue) | `~0.26` | `~0.30` | **`~0.28`** | `0.28` | Matches |
| **`ASBM-DDPM SDEdit`** (orange) | `~0.47` | `~0.37` | **`~0.42`** | `0.42` | Matches |
| **`ASBM-SD SDEdit`** (green) | `~0.49` | `~0.40` | **`~0.32`** | `0.32` | Matches |
| **`ASBM-Identity`** (red) | `~1.06` | `~0.58` | **`~0.51`** | `0.51` | Matches |

  * Notice that unlike Tables 2 & 7, Table 8 did **not** swap the DSBM vs ASBM blocks, but **did** swap `DDPM SDEdit` (`0.46`) and `SD SDEdit` (`0.34`) under `DSBM` when reordering column headers from the old draft (`L1067–1078`).
* **Scientific Claim:** Corroborates FID trends using CLIP-based CMMD, confirming `ASBM-IMF` (`0.28`) achieves lowest distributional discrepancy while `DSBM-Identity` (`0.33`) matches `DSBM-IMF` (`0.32`).

---

## Figure 10: *Inverted 7* Reciprocal Starting Process (`pics/cmnist/traj.png`)

* **PDF Location:** Appendix E.8, p. 43 (`iclr2026_conference.tex` L3173–3182, `\label{fig:inv_seven_recip}`).
* **Layout & Axes:** `4 × 5` grid of $32\times 32$ RGB images across bridge times `x ~ p_0` ($t=0$), `t = 0.01`, `t = 0.5`, `t = 0.99`, `t = 1.0`.
* **Caption & Text Claims:**
  * Caption (p. 43) & Section 4.4 (p. 9): Visualization of *Inverted 7* starting process $q^0(x_0, x_{\text{in}}, x_1) = p_0(x_0)p^{\text{inv} 7}(x_1) p^{W^\epsilon}(x_{\text{in}} \mid x_0, x_1)$ linking colored MNIST `3`s (black background) to RGB-inverted colored `7`s (white background).
* **Plot-Read Observations (`read_file` on `page-43.png`):**
  * Shows 4 trajectories: green `3` $\to$ magenta `7`, purple `3` $\to$ yellow-green `7`, red `3` $\to$ cyan `7`, orange `3` $\to$ cyan-blue `7`, passing through pure Gaussian noise at `t = 0.5` and noisy intermediate digits at `t = 0.01` and `t = 0.99`.
* **Scientific Claim:** Visually confirms that the *Inverted 7* starting process has neither the correct target marginal $p_1$ (class `2`) nor optimal color/background alignment, serving as a stress-test initialization for IPMF.
