# Paper Figures Extraction — Paper #12: ClavaDDPM (`arXiv:2405.17724v2`)

> **Scope & Epistemic Rule:** Stage 1 (Paper-Only Extraction). All descriptions, captions, printed annotations, and plot readings below come exclusively from the local `arXiv:2405.17724v2` PDF (`2405.17724v2.pdf`) and LaTeX/figure assets (`tex_src/`). Text/caption/printed-annotation values are strictly separated from visual plot-read values.

---

## Inventory Summary

- **Compiled figures in `2405.17724v2.pdf`:** **4 figures** (7 compiled visual panels counting Figure 4's 4 subfigures):
  - **Figure 1** (p. 3, Section 3): Schematic — *Berka* sample tables & foreign key constraint DAG (`Berka.eps`)
  - **Figure 2** (p. 15, Appendix B.1): Schematic — ClavaDDPM overview for a two-table relational database (`ClavaDDPM-overview.eps`)
  - **Figure 3** (p. 20, Appendix D.2): Empirical plot — Smoothed `AVG 2-way (%)` vs. cluster count $k$ on *Berka* (`various_k.eps`)
  - **Figure 4** (p. 21, Appendix D.4): Empirical histograms (4 subfigures a–d) — DCR distributions of ClavaDDPM vs. SMOTE on 4 selected tables (`household.eps`, `individual.eps`, `trans.eps`, `order.eps`)
- **All image files present in `tex_src/` (16 image files total, plus 1 unrelated template PDF `neurips_2024.pdf`):**
  - Compiled EPS figures (7): `Berka.eps`, `ClavaDDPM-overview.eps`, `various_k.eps`, `household.eps`, `individual.eps`, `trans.eps`, `order.eps` (all converted via GIMP PostScript plug-in V 1.17).
  - PNG counterparts in `tex_src/` (6): `ClavaDDPM-overview.png` (commented out in `clavaddpm.tex:162`, auto-referenced by arXiv on PDF p. 29), `various_k.png` (commented out in `evaluation.tex:204`, auto-referenced by arXiv on PDF p. 30), `privacy/household.png`, `privacy/individual.png`, `privacy/trans.png`, `privacy/order.png` (pixel-identical PNG sources for Figure 4a–d).
  - SVG vector files in `tex_src/` (3): `Berka.svg` (matches compiled `Berka.eps`, commented out in `background.tex:5`), plus two unused earlier drafts `Berka0.svg` and `Berka1.svg` (different left-side table stacking layout and unabbreviated column names in `Berka0.svg`).

---

## Figure 1 — *Berka* Sample Tables and Foreign Key Constraint Graph

- **Location:** Section 3 (`background.tex:3-9`), compiled PDF p. 3, `\label{fig:Berka_DB}`
- **Compiled Asset:** `Berka.eps` (matching `Berka.svg`; unused drafts `Berka0.svg`, `Berka1.svg` also in `tex_src/`)
- **Type:** Relational schema & DAG schematic (non-empirical)
- **Axes:** N/A

### (A) Text / Caption / Printed Labels
- **Verbatim Caption:** *"`Berka` sample tables (left), and the foreign key constraint graph for `Berka` (right)"*
- **Left panel — Sample tables & arrows (printed text read from `Berka.svg` / PDF p. 3):**
  - `Loan` table columns: `Acc. ID` (highlighted pink, FK arrow pointing to `Account.Acc. ID`), `Loan ID`, `...`, `Status`. Sample rows shown: `(125, 1, , C)`, `(125, 2, , C)`, `(19, 3, , A)`, `(..., ..., ..., ...)`.
  - `Account` table columns: `Acc. ID` (highlighted pink, PK), `Dist. ID` (highlighted blue, FK arrow pointing to `Demographic.Dist. ID`), `Date`, `Freq.`. Sample rows shown: `(1, 1, , )`, `(2, 2, , )`, `(3, 2, , )`, `(4, 3, , )`, `(..., ..., ..., ...)`.
  - `Demographic` table columns: `Dist. ID` (highlighted blue, PK), `Dist. name`, `Avg Salary`, `...`, `Crimes`. Sample rows shown: `(1, , , , )`, `(2, , , , )`, `(..., ..., ..., ..., ...)`.
  - *(Note: unused draft `Berka0.svg` shows full column names `Account ID`, `District ID`, `Frequency`, `# of crimes`, and includes `Amount` in `Loan`.)*
- **Right panel — Foreign key constraint DAG (8 nodes, 8 directed child → parent edges):**
  1. `Account` → `Demographic` (blue dash-dotted edge; nodes dashed)
  2. `Client` → `Demographic` (solid black edge)
  3. `Transaction` → `Account` (solid black edge)
  4. `Order` → `Account` (solid black edge)
  5. `Loan` → `Account` (pink dashed edge; node dashed)
  6. `Disposition` → `Account` (solid black edge)
  7. `Disposition` → `Client` (solid black edge)
  8. `Credit Card` → `Disposition` (solid black edge)

### (B) Visual Observations
- Longest directed path (`Credit Card` → `Disposition` → `{Account, Client}` → `Demographic`) has **4 nodes** (maximum depth = 4, maximum hop distance = 3), matching Table 4 (`# Tables = 8`, `# Foreign Key Pairs = 8`, `Depth = 4`).
- `Disposition` is the single **multi-parent** child table in *Berka* (2 parents: `Account` and `Client`), explicitly illustrating the "multi-parent dilemma" (Section 4.3.3 and Section 5.3).
- `Demographic` is the single root table (0 parents, 2 children: `Account`, `Client`). `Account` has 4 children (`Transaction`, `Order`, `Loan`, `Disposition`).

### Scientific Claim
Illustrates the relational database running example (*Berka*), defining primary keys, foreign-key references, DAG representation $\mathcal{G}=(\mathcal{R},\mathcal{E})$ (Eq. 1), maximum depth ($4$), intra-group correlations (two loans with `Acc. ID = 125` sharing `Status = C`), 1-hop (`Loan`–`Account`), 2-hop (`Loan`–`Demographic`), and 3-hop (`Credit Card`–`Demographic`) long-range dependencies, and multi-parent structure (`Disposition`).

---

## Figure 2 — ClavaDDPM Overview for a Two-Table Relational Database

- **Location:** Appendix B.1 (`appendix.tex:53-58`), compiled PDF p. 15, `\label{fig:overview}` *(previously placed and commented out in `clavaddpm.tex:160-165`)*
- **Compiled Asset:** `ClavaDDPM-overview.eps` (PNG counterpart: `ClavaDDPM-overview.png`, also linked on arXiv auto-page p. 29)
- **Type:** Architecture / workflow diagram (non-empirical)
- **Axes:** N/A

### (A) Text / Caption / Printed Labels
- **Verbatim Caption:** *"ClavaDDPM overview for a two-table relational database"*
- **Printed example tables (left):**
  - `Account (child)`: columns `Account ID`, `District ID`, `Date`, `Frequency`, `C` (with cluster labels `c1, c1, c1, c2` for rows `1..4` having `District ID` `1, 2, 2, 3`).
  - `Demographic (parent)`: columns `District ID`, `District name`, `...`, `# of crimes`, `C` (with cluster labels `c1, c2` for `District ID` `1, 2`).
- **Numbered 8-step flow (matching Phase I–III steps (1)–(8) in Section 4.1, PDF p. 5):**
  - **① Relation-Aware Clustering:** Takes child $x$ (blue box) and parent $y$ (red box) into clusters $c_1, c_2, c_3$.
  - **② Augmented Tables:** Produces augmented parent $(y \mid c)$ and augmented child $(x \mid c)$.
  - **③ Diffusion:** Two diffusion processes in a shared box: parent diffusion $(y, c_y)_0 \leftrightarrow (y, c_y)_T$ and unconditional child diffusion $x_0 \leftrightarrow x_T$.
  - **④ Cluster Classifier:** Trained on $(x \mid c)$ to output $p(c \mid x)$, feeding `gradient` into step ⑧.
  - **⑤ Conditional Group size:** Estimates $p(s \mid c)$ from clustering output.
  - **⑥ Parent row and latent value synthesis:** Generates synthetic parent $(\tilde{y} \mid \tilde{c})$.
  - **⑦ Conditional group size sampling:** Samples group sizes from $p(s \mid c)$ to control child row counts.
  - **⑧ Conditional child row synthesis:** Perturbs child reverse diffusion with `gradient` from $p(c \mid x)$ conditioned on $\tilde{c}$ to generate $(\tilde{x} \mid \tilde{c})$.

### (B) Visual Observations
- Note minor notation detail in the diagram: the parent diffusion box labels the cluster column $c_y$ (`(y, c_y)_0`, `(y, c_y)_T`), whereas the text uses $(y, c)$ or $T_Y = (Y; C)$. Also, the example tables on the left show `Account` (child) and `Demographic` (parent) from *Berka* (whereas Section 4.1 prose uses `{Loan, Account}`).

### Scientific Claim
Summarizes the 3-phase, 8-step two-table ClavaDDPM pipeline showing how GMM cluster labels $c$ decouple parent-table generation $p_\theta(y, c)$ from classifier-guided child-table generation $p_{\phi,\psi}(x \mid c)$ and cluster-conditional cardinality sampling $p(s \mid c)$.

---

## Figure 3 — Smoothed Model Performance vs. Number of Clusters $k$ on *Berka*

- **Location:** Appendix D.2 (`appendix.tex:254-259`), compiled PDF p. 20, `\label{fig:various_k}` *(previously placed and commented out in `evaluation.tex:202-207`)*
- **Compiled Asset:** `various_k.eps` (PNG counterpart: `various_k.png`, 1182 × 690 px, also linked on arXiv auto-page p. 30)
- **Type:** Empirical sensitivity curve with error bars
- **Plotted Dataset:** *Berka* (all 8 tables)
- **Plotted Model / Series:** ClavaDDPM (`AVG 2-way (Smoothed)` solid blue spline curve; `Data Points` blue circular markers with vertical symmetric error bars)
- **Axes:**
  - **x-axis:** `k (log scale)`, labeled ticks at `1`, `10`, `25`, `50`, `100`, `500`, `1000`, `∞` (with minor log gridlines).
  - **y-axis:** `AVG 2-way (%)`, labeled ticks at `80`, `82`, `84`, `86`, `88`, `90` (axis range visually `~79.6` to `~91.6`).

### (A) Text / Caption / Printed-Annotation Values (Verbatim from `various_k.png` & PDF p. 20)
- **Verbatim Caption:** *"Smoothed model performance on Berka dataset regarding different $k$ (measured by AVG 2-way), where $k = \infty$ represents assigning each row a unique class."*
- **Exact numeric labels printed directly above each plotted point (`mean ± SD`, in %):**

| Plotted x-tick ($k$) | Printed Annotation (`AVG 2-way (%)`) | Cross-Check vs. Table 2 (`evaluation.tex:171`) |
| :--- | :--- | :--- |
| `1` | `81.64 ± 1.09` | Exact match to Table 2 `k = 1` (`81.64 ± 1.09`) |
| `10` | `86.87 ± 3.51` | Not in Table 2 |
| `25` | `89.21 ± 1.95` | **ANOMALY:** Identical to Table 2 `Default` (`89.21 ± 1.95`), which Table 2, Table 5, Sec. 5.3, and App. D.1 all state uses **`k = 20`** (no `k = 20` point exists in Fig. 3!) |
| `50` | `87.43 ± 1.34` | Not in Table 2 |
| `100` | `84.70 ± 2.27` | Not in Table 2 |
| `500` | `86.40 ± 1.56` | Not in Table 2 |
| `1000` | `87.77 ± 0.80` | Exact match to Table 2 `k = 1000` (`87.77 ± 0.80`) |
| `∞` | `87.81 ± 1.70` | Not in Table 2 (caption: each row assigned a unique class) |

*(Note: on the plot image, the text label `87.77 ± 0.80` at `k = 1000` slightly overlaps the left digit of `87.81 ± 1.70` at `k = ∞`, verified clearly at full resolution in `various_k.png` and cross-checked with Table 2 `87.77 ± 0.80`.)*

### (B) Visual Plot-Read Values & Observations
- **Error bar extents (visual check confirms exact ±1 SD symmetric bars):**
  - `k = 1`: `~[80.55, 82.73]`
  - `k = 10`: `~[83.36, 90.38]` (widest uncertainty band across all $k$)
  - `k = 25`: `~[87.26, 91.16]` (highest mean, `89.21%`)
  - `k = 50`: `~[86.09, 88.77]`
  - `k = 100`: `~[82.43, 86.97]` (local minimum between `k=25` and `k=1000`)
  - `k = 500`: `~[84.84, 87.96]`
  - `k = 1000`: `~[86.97, 88.57]` (tightest uncertainty band, `± 0.80`)
  - `k = ∞`: `~[86.11, 89.51]` (placed on log axis around visual position `~2000`)
- **Spline artifacts & non-monotonicity:** The cubic/smoothed interpolation dips to `~80.2%` near `k ≈ 1.8` (below `k = 1`'s `81.64%`), dips to `~84.2%` near `k ≈ 150` (below `k = 100`'s `84.70%`), and overshoots to `~88.0%` between `k = 1000` and `k = ∞`. Crucially, the empirical curve itself is **non-monotonic** (`89.21%` at `k=25` → `84.70%` at `k=100` → `87.81%` at `k=∞`), contradicting the unimodality typically required for the authors' binary-search recommendation in Appendix D.2.

### Scientific Claim & Anomalies
- **Authors' Claim (Appendix D.2, p. 20):** Finer-grained sensitivity of ClavaDDPM to $k$ on *Berka* suggests that *(1)* a binary search approach can efficiently locate a suitable $k$, and *(2)* opting for a larger $k$ is generally a safe fallback despite higher compute.
- **Paper-Internal Anomaly:** **Severe $k=20$ vs. $k=25$ inconsistency.** The plotted maximum `89.21 ± 1.95` at `k = 25` is bit-for-bit identical to the *Berka* default entry in Tables 1 and 2 (`89.21 ± 1.95`), where Table 2, Table 5, Section 5.3, and Appendix D.1 uniformly specify `k = 20`. Must check Stage 2 code/configs to determine whether *Berka* was actually trained with `k = 20` or `k = 25`.

---

## Figure 4 — Privacy Sanity Check: DCR Distributions (4 Subfigures)

- **Location:** Appendix D.4 (`appendix.tex:312-339`), compiled PDF p. 21, `\label{fig:privacy}` (`fig:privacy_household`, `fig:privacy_individual`, `fig:privacy_trans`, `fig:privacy_order`)
- **Compiled Assets:** `household.eps`, `individual.eps`, `trans.eps`, `order.eps` (matching high-res PNGs `tex_src/privacy/household.png`, `individual.png`, `trans.png`, `order.png`, each 551 × 413 px)
- **Type:** Empirical overlaid log-frequency histograms (4 panels)
- **Plotted Models / Series (all 4 panels):**
  - `clava` (ClavaDDPM) — translucent steel-blue bars
  - `smote` (SMOTE interpolation baseline) — translucent orange bars (overlapping area appears muted brown)
- **Shared Axes Notes:** Neither x-axis nor y-axis carries a printed axis title on the plots themselves. From caption and Appendix D.4 prose: x-axis = Distance to Closest Record (DCR, distance metric/normalization unspecified in text); y-axis = record count on log scale (`10^0` to `10^4+`).

### (A) Text / Caption / Table 7 Reference Values
- **Verbatim Caption:** *"DCR distributions of four selected tables. The $y$ axis is log-scaled for better presentation."*
- **Subfigure captions:** `(a) Household`, `(b) Individual`, `(c) Transaction`, `(d) Order`.
- **Text & Table 7 (PDF p. 21) exact reported medians (no SDs reported):**

| Subfigure | Table Name | Dataset Source (Paper Text) | `DCR-SMOTE` Median (Table 7) | `DCR-ClavaDDPM` Median (Table 7) |
| :--- | :--- | :--- | :---: | :---: |
| **(a)** | `Household` | *California* (inferred from App. C.3.3/D.3) | `0.0295` | `0.0647` |
| **(b)** | `Individual` | *California* (inferred from App. C.3.3/D.3) | `0.0304` | `0.0407` |
| **(c)** | `Transaction` | **Not stated in App. D.4** (likely *Berka* `Transaction`, Fig. 1) | `0.0082` | `0.0097` |
| **(d)** | `Order` | **Not stated in App. D.4** (*Berka* `Order` or *Instacart 05* `orders` — ambiguous; see visual observation below) | `0.0029` | `0.0101` |

### (B) Visual Plot-Read Values & Observations (from `tex_src/privacy/*.png`)
1. **Figure 4(a) — `Household` (`privacy/household.png`):**
   - **x-axis range & ticks:** `0.00, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75` (data spans `[0.00, ~1.73]`).
   - **y-axis range & ticks:** `10^0` to `10^4` (log scale; highest bin near `x ≈ 0` reaches `~1.7×10^4` for SMOTE vs. `~1.2×10^4` for ClavaDDPM).
   - **Distribution shape:** Rapid decay from `0.00` to `0.75`, with ClavaDDPM consistently above SMOTE throughout `x ∈ [0.10, 1.05]`. Prominent discrete spike at **`x = 1.00`** (`~4×10^3` for ClavaDDPM vs. `~1.8×10^3` for SMOTE) and a secondary discrete spike near **`x ≈ 1.41`** ($\approx \sqrt{2}$, `~20` for ClavaDDPM vs. `~3` for SMOTE). Right tail extends to `~1.73` ($\approx \sqrt{3}$) for ClavaDDPM vs. `~1.53` for SMOTE.
2. **Figure 4(b) — `Individual` (`privacy/individual.png`):**
   - **x-axis range & ticks:** `0.00, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00` (data spans `[0.00, 2.00]`).
   - **y-axis range & ticks:** `10^0` to `10^4` (highest bin near `x ≈ 0` reaches `~1.6×10^4` for SMOTE vs. `~1.3×10^4` for ClavaDDPM).
   - **Distribution shape:** Nearly overlapping decay over `[0.00, 0.50]`, followed by **four ultra-sharp spikes at exact $\sqrt{m}$ Euclidean distances**:
     - `x = 1.00` ($\sqrt{1}$): `~7.5×10^3` (ClavaDDPM) vs. `~6×10^3` (SMOTE)
     - `x ≈ 1.41` ($\sqrt{2}$): `~1.0×10^3` (both)
     - `x ≈ 1.73` ($\sqrt{3}$): `~1.4×10^2` (ClavaDDPM) vs. `~5×10^1` (SMOTE)
     - `x = 2.00` ($\sqrt{4}$): `~8` (ClavaDDPM) vs. `~1` (SMOTE)
   - **Diagnostic fingerprint:** The exact $\sqrt{1}, \sqrt{2}, \sqrt{3}, \sqrt{4}$ spike positions reveal that DCR is almost certainly computed via **Euclidean ($L_2$) distance** over scaled numerical columns plus binary/one-hot (or unit-distance) categorical mismatch indicators — even though the text never states the DCR distance formula!
3. **Figure 4(c) — `Transaction` (`privacy/trans.png`):**
   - **x-axis range & ticks:** `0.0, 0.2, 0.4, 0.6, 0.8, 1.0` (data spans `[0.00, ~1.05]`).
   - **y-axis range & ticks:** `10^0` to `10^4` (highest bin at `x ≈ 0` reaches `~1.5×10^4` for both).
   - **Distribution shape:** Heavily concentrated near zero; ClavaDDPM sits noticeably higher than SMOTE across `x ∈ [0.02, 0.35]` (forming a shoulder of `~10^3` at `x ≈ 0.05` vs. `~4×10^2` for SMOTE). SMOTE reaches max `~0.43`, while ClavaDDPM reaches `~0.60` with one isolated outlier bar at `x ≈ 1.05`.
4. **Figure 4(d) — `Order` (`privacy/order.png`):**
   - **x-axis range & ticks:** `0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30` (data spans `[0.00, ~0.305]`).
   - **y-axis range & ticks:** `10^0` to `10^4` (highest bin at `x ≈ 0` reaches **`~2.5×10^4`** for SMOTE!).
   - **Distribution shape:** SMOTE concentrates overwhelmingly in `x ∈ [0.00, 0.01]` (`~2.5×10^4` at bin 0); ClavaDDPM shows prominent peaks around `x ≈ 0.01` (`~1.1×10^4`), `x ≈ 0.02` (`~4×10^3`), `x ≈ 0.025` (`~2.5×10^3`), and dominates the right tail across `0.03–0.305` (SMOTE max `~0.28`).
   - **Dataset-source / sample-size clue (for Stage 2 verification):** In the classic PKDD'99 *Berka* database, the `Order` table has far fewer than `2.5×10^4` rows, yet Figure 4(d) has `> 2.5×10^4` records in a single bin! This suggests `Order` in Table 7 / Figure 4(d) may actually be the `orders` table from *Instacart 05* (not *Berka*), OR a resampled/fixed-size evaluation pool (~50k rows across all 4 histograms). Must verify in Stage 2!

### Scientific Claim
Demonstrates a privacy sanity check (following TabDDPM) showing that ClavaDDPM's DCR distribution is shifted to the right of SMOTE (with larger median DCR across all four selected tables), implying ClavaDDPM does not merely memorize/copy or trivially interpolate real training rows.
