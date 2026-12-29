# Figures Inventory — Paper #16: SDV / CPAR (`16_sdv_par`, `arXiv:2207.14406v1`)

> **Epistemic Scope:** Stage 1 (Paper-Only Extraction) from `2207.14406v1.pdf`, `tex_src/main-seq-sdv.tex`, and all 17 image/figure assets in `tex_src/`.
> **Key Summary:** The compiled 17-page paper contains **8 compiled figures** (Figures 1–8), **0 empirical plots**, and **9 unreferenced image assets** bundled in the arXiv LaTeX source tarball (8 earlier `.png`/`.jpg` drafts of Figures 1–8 plus 1 unused whiteboard photograph `instacart_dataset_denormalized.jpg`). All quantitative experimental results in `2207.14406v1` appear exclusively in Tables 1–4 (`tables_paper/table_1.csv`–`table_4.csv`).

---

## Asset Accounting Summary (17 Total Assets in `tex_src/`)

| Compiled Fig # | Compiled Asset (in `main-seq-sdv.tex`) | Page | LaTeX Label | Unreferenced Draft / Extra Asset in `tex_src/` | Type |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `single-sequence-example.pdf` | 3 | `fig:single-seq-example` | `single-sequence-example.png` | Conceptual toy table |
| **Figure 2** | `multi-sequence-example.pdf` | 4 | `fig:multi-seq-example` | `multi-sequence-example.png` | Conceptual toy table |
| **Figure 3** | `context-sequence-example.pdf` | 4 | `fig:context-sequence-example` | `context-sequence-example.png` | Conceptual toy table |
| **Figure 4** | `sequential-sdv-framework.pdf` | 5 | `fig:sequential-sdv-summary` | `sequential-sdv-framework.png` | System architecture diagram |
| **Figure 5** | `sequential-processing.pdf` | 6 | `fig:sequential-processing` | `sequential-processing.png` | Preprocessing/normalization schematic |
| **Figure 6** | `cpar-summary.pdf` | 7 | `fig:cpar-summary` | `cpar-summary.png` | Autoregressive unrolling schematic |
| **Figure 7** | `cpar-parameters.pdf` | 8 | `fig:cpar-parameters` | `cpar-parameters.png` | Output distribution parameterization diagram |
| **Figure 8** | `compare-seq-non-seq.pdf` | 14 | `fig:compare-seq-non-seq` | `compare-seq-non-seq.jpg` | Conceptual anonymization comparison |
| *(Unreferenced)* | *(Not included in `.tex` or `.pdf`)* | — | — | `instacart_dataset_denormalized.jpg` | Unused whiteboard sketch |

---

## Compiled Figures (Figures 1–8)

### Figure 1 — Mixed Data Types Single-Sequence Example
* **Location:** Section 2.1.1, p. 3 (`\label{fig:single-seq-example}`)
* **Compiled Asset:** `tex_src/single-sequence-example.pdf` (`width=0.65\linewidth`)
* **Plot Axes / Empirical Datasets / Empirical Models:** `N/A` (conceptual diagram using fictitious healthcare data; no empirical plot).
* **Caption / Paper Text (Verbatim Summary):**
  * Caption: *"This example shows some fictitious health-related data. Each row $S_t$ represents a set of measurements for the heart rate, systolic and diastolic blood pressure. They are indexed by the timestamp column. Each row is dependent on the ones before it, as shown by the dotted arrows. And each is a mix of datetime, categorical and numerical data types."*
* **Direct Visual Read (from Compiled `single-sequence-example.pdf`):**
  * Column data-type annotations above headers: `Datetime` (`Time`), `Categorical` (`Heart Rate`), `Numerical (discrete)` (`Systolic BP`), `Numerical (discrete)` (`Diastolic BP`).
  * Rows shown:
    * $S_0$: `01/02/2020`, `ELEVATED`, `110`, `82`
    * $S_1$: `01/14/2020`, `ELEVATED`, `108`, `NaN`
    * $S_2$: `01/24/2020`, `RESTING`, `119`, `88`
    * $S_3$: `...`, `...`, `...`, `...`
  * Right-hand margin displays dotted green curved arrows from $S_0 \to S_1 \to S_2 \to S_3$.
* **Discrepancies (Compiled Asset vs. Caption & Draft `single-sequence-example.png`):**
  * Caption refers to *"the timestamp column"*, whereas the compiled `.pdf` column header reads `Time` (with slash-delimited dates `01/02/2020`). The unreferenced draft `single-sequence-example.png` used header `Timestamp` and hyphen-delimited dates (`01-02-2020`, `01-14-2020`, `01-24-2020`).
  * Both numerical columns are explicitly annotated as `Numerical (discrete)` (not continuous).
* **Scientific Claim:** Illustrates that real-world sequential data contains irregular sequence-index intervals, inter-row temporal dependencies, mixed data types (datetime, categorical, discrete numerical), and missing entries (`NaN`).

---

### Figure 2 — Multi-Sequence Table Example
* **Location:** Section 2.1.2, p. 4 (`\label{fig:multi-seq-example}`)
* **Compiled Asset:** `tex_src/multi-sequence-example.pdf` (`width=0.75\linewidth`)
* **Plot Axes / Empirical Datasets / Empirical Models:** `N/A` (conceptual diagram using fictitious healthcare data).
* **Caption / Paper Text (Verbatim Summary):**
  * Caption: *"This multi-sequence data contains different sequences as defined by the sequence key, Patient ID. Patient 0's data is $S^{(0)}$, Patient 1's data is $S^{(1)}$, etc. The data for Patient 0 is independent from Patient 1. However, within a single patient's sequence, $S^{(i)}_0, S^{(i)}_1, \dots$, there are inter-row dependencies."*
* **Direct Visual Read (from Compiled `multi-sequence-example.pdf`):**
  * Columns: `Patient ID`, `Time`, `Heart Rate`, `Systolic BP`, `Diastolic BP`.
  * Entity 0 ($S^{(0)}$):
    * $S^{(0)}_0$: `ID_000`, `01/02/2020`, `ELEVATED`, `110`, `82`
    * $S^{(0)}_1$: `ID_000`, `01/14/2020`, `ELEVATED`, `108`, `NaN`
    * $S^{(0)}_2$: `ID_000`, `01/24/2020`, `RESTING`, `119`, `88`
    * `...`: ellipses across all columns
  * Horizontal divider separates $S^{(0)}$ from $S^{(1)}$; dotted dependency arrows do **not** cross the divider.
  * Entity 1 ($S^{(1)}$):
    * $S^{(1)}_0$: `ID_001`, `01/03/2020`, `RESTING`, `120`, `80`
    * $S^{(1)}_1$: `ID_001`, `01/23/2020`, `Missing`, `118`, `79`
    * $S^{(1)}_2$: ellipses across all columns
* **Discrepancies (Compiled Asset vs. Draft `multi-sequence-example.png`):**
  * Draft `.png` differs only in styling (black borders/fonts and hyphenated dates `01-02-2020` vs. compiled teal header and slash dates `01/02/2020`).
  * Note that missing values appear as `NaN` in numerical `Diastolic BP` and as literal `Missing` in categorical `Heart Rate` (even though §3.1.1 Eq. 4 defines no missingness head $m$ for categorical variables).
* **Scientific Claim:** Defines multi-sequence tables partitioned by a *sequence key* (`Patient ID`), where sequences are mutually independent and have misaligned observation dates and potentially different lengths, while rows within each sequence exhibit ordered dependencies.

---

### Figure 3 — Multi-Sequence Table with Contextual Information
* **Location:** Section 2.1.3, p. 4 (`\label{fig:context-sequence-example}`)
* **Compiled Asset:** `tex_src/context-sequence-example.pdf` (`width=0.85\linewidth`)
* **Plot Axes / Empirical Datasets / Empirical Models:** `N/A` (conceptual diagram using fictitious healthcare data).
* **Caption / Paper Text (Verbatim Summary):**
  * Caption: *"This example shows a multi-sequence dataset with context: the Sex and Smoker columns describes attributes about the patient that do not change over the course of the sequence. If $S^{(0)}$ refers to the sequence for Patient 0, then $C^{(0)}$ refers to its unchanging context: $(M, True)$."*
* **Direct Visual Read (from Compiled `context-sequence-example.pdf`):**
  * Columns: `Patient ID`, `Sex`, `Smoker`, `Time`, `Heart Rate`, `Systolic BP`, `Diastolic BP`.
  * Adds two shaded static columns repeated identically across every row of a sequence:
    * $S^{(0)}$ (`ID_000`, light blue highlight): `Sex = M`, `Smoker = True` across rows $S^{(0)}_0, S^{(0)}_1, S^{(0)}_2$.
    * $S^{(1)}$ (`ID_001`, light green highlight): `Sex = F`, `Smoker = False` across rows $S^{(1)}_0, S^{(1)}_1$.
  * Remaining dynamic columns match Figure 2 verbatim.
* **Discrepancies (Compiled Asset vs. Draft `context-sequence-example.png`):**
  * Styling/date delimiter update only (`01-02-2020` in `.png` vs. `01/02/2020` in `.pdf`).
* **Scientific Claim:** Formalizes unchanging sequence-level attributes (*context*, $C^{(i)}$) stored redundantly across rows of a denormalized multi-sequence table.

---

### Figure 4 — Sequential SDV End-to-End Framework
* **Location:** Section 2.2, p. 5 (`\label{fig:sequential-sdv-summary}`)
* **Compiled Asset:** `tex_src/sequential-sdv-framework.pdf` (`width=0.75\linewidth`)
* **Plot Axes / Empirical Datasets / Empirical Models:** `N/A` (system block diagram).
* **Caption / Paper Text (Verbatim Summary):**
  * Caption: *"The major components of Sequential SDV are the pre and post processing steps along with the data modeling step. We have broken the modeling into two distinct parts: The context model, for modeling the unchanging contexts, and the sequential model for modeling the sequences."*
* **Direct Visual Read (from Compiled `sequential-sdv-framework.pdf`):**
  * Flow left-to-right (top branch): `Raw, real world data` $\to$ `[Pre Processing]` $\to$ `Numerically formatted sequences & context` $\to$ `[Data Modeling]` green container.
  * Inside `[Data Modeling]`: `[Context Model]` $\to$ downward arrow to `[Sequential Model (Conditional PARModel)]`.
  * Flow right-to-left (bottom branch): `[Data Modeling]` $\to$ `Synthetic, numerical sequences & context` $\to$ `[Post Processing]` $\to$ `Realistic synthetic data`.
* **Discrepancies (Compiled Asset vs. Draft `sequential-sdv-framework.png`):**
  * Identical content and topology; only typography/colors polished in `.pdf`. Note the exact box label `(Conditional PARModel)` (the paper never writes `PARSynthesizer`).
* **Scientific Claim:** Decouples sequential tabular generation into (1) reversible numerical preprocessing/postprocessing, (2) a non-sequential `Context Model` (Gaussian Copula) for static per-entity attributes, and (3) a `Sequential Model (Conditional PARModel)` conditioned on the context to synthesize sequences.

---

### Figure 5 — Sequential Data Normalization (Context Separation & Start/Stop Encoding)
* **Location:** Section 2.2.1, p. 6 (`\label{fig:sequential-processing}`)
* **Compiled Asset:** `tex_src/sequential-processing.pdf` (`width=0.95\linewidth`)
* **Plot Axes / Empirical Datasets / Empirical Models:** `N/A` (toy numerical table schematic).
* **Caption / Paper Text (Verbatim Summary):**
  * Caption: *"The numerical table at the left has unchanging context columns, A and B shown in blue, as well as two separate sequences, 0 and 1 shown in green and yellow respectively. We first pull out all the context values into its own context table (right, blue). Then, we separate out the sequences (right, green and yellow). We add 2 new rows and columns to encode the start and stop for a sequence, using a binary encoding scheme."*
* **Direct Visual Read (from Compiled `sequential-processing.pdf`):**
  * **Left (`Numerical Data`):** Columns `ID`, `A`, `B` (labeled `Context`), `C`, `D`, `E`, `F`:
    * $S^{(0)}_0$: `0, 2.3, 1.2, 0, 1, 0, 4.432`
    * $S^{(0)}_1$: `0, 2.3, 1.2, 1, 0, 0, 1.235`
    * $S^{(0)}_2$: `0, 2.3, 1.2, 1, 0, 0, 7.432`
    * $S^{(0)}_3$: `0, 2.3, 1.2, 0, 0, 1, 9.009`
    * $S^{(1)}_0$: `1, 3.9, 0.7, 0, 0, 1, 5.340`
    * $S^{(1)}_1$: `1, 3.9, 0.7, 0, 0, 1, 7.779`
    * $S^{(1)}_2$: `1, 3.9, 0.7, 0, 1, 0, 2.433`
  * **Right top (`Context Table`):** Columns `ID`, `A`, `B`:
    * Row 0: `0, 2.3, 1.2`
    * Row 1: `1, 3.9, 0.7`
  * **Right bottom-left (`Sequence ID 0`, 6 rows $\times$ 6 cols `Start, C, D, E, F, Stop`):**
    * Start row: `1, 0, 0, 0, 0, 0`
    * Data row 1: `0, 1, 1, 0, 4.432, 0`
    * Data row 2: `0, 1, 0, 0, 1.235, 0`
    * Data row 3: `0, 0, 0, 0, 7.432, 0`
    * Data row 4: `0, 0, 0, 1, 9.009, 0`
    * Stop row: `0, 0, 0, 0, 0, 1`
  * **Right bottom-right (`Sequence ID 1`, 5 rows $\times$ 6 cols `Start, C, D, E, F, Stop`):**
    * Start row: `1, 0, 0, 0, 0, 0`
    * Data row 1: `0, 0, 0, 1, 5.340, 0`
    * Data row 2: `0, 0, 0, 1, 7.779, 0`
    * Data row 3: `0, 0, 1, 0, 2.433, 0`
    * Stop row: `0, 0, 0, 0, 0, 1`
* **Discrepancies (Internal Diagram Error + Major Draft Divergence):**
  * **Internal Diagram Transcription Bug (in compiled `sequential-processing.pdf`):** In `Sequence ID 0`, Data row 1 (`F=4.432`) shows `C=1, D=1, E=0` instead of `C=0, D=1, E=0` from the left table (violating one-hot encoding), and Data row 3 (`F=7.432`) shows `C=0, D=0, E=0` instead of `C=1, D=0, E=0` from the left table!
  * **Major Divergence vs. Unreferenced Draft `sequential-processing.png`:** The unreferenced `.png` draft does **NOT** use `Start`/`Stop` columns or rows at all; instead it is titled **`Equal Length Sequences`** and pads `ID 1` (length 3) with a 4th zero-padded row (`ID=1, C=0, D=0, E=0, F=0.00`) to match `ID 0` (length 4)! This documents a substantive architectural/diagram revision prior to arXiv submission (from fixed-length zero-padding to variable-length Start/Stop token encoding).
* **Scientific Claim:** Explains how a denormalized multi-sequence numerical table is decomposed into a 1-row-per-entity `Context Table` and separate variable-length per-entity sequence tables augmented with binary `Start` and `Stop` boundary columns and rows.

---

### Figure 6 — CPAR Autoregressive Generation Loop
* **Location:** Section 3, p. 7 (`\label{fig:cpar-summary}`)
* **Compiled Asset:** `tex_src/cpar-summary.pdf` (`width=0.6\linewidth`)
* **Plot Axes / Empirical Datasets / Empirical Models:** `N/A` (conceptual autoregressive unrolling schematic).
* **Caption / Paper Text (Verbatim Summary):**
  * Caption: *"In this illustration, the unchanging context, $C$, is red while the sequence history is blue. If the current history includes $S_0, S_1, \dots, S_4$, the model generates the distribution parameters for the next item $S_5$. We sample from the distribution to generate $S_5$ (dark blue), and it becomes part of the history. We repeat the process for the next item $S_6$ (darker blue)."*
* **Direct Visual Read (from Compiled `cpar-summary.pdf`):**
  * Step 1: Box labeled `input: context + sequence history` containing `[C]` (light orange/yellow-tan) and `[S_0] [S_1] [S_2] [S_3] [S_4]` (light blue) $\to$ green box `Parameters for item S_5` $\to$ curved arrow `sample next item` feeding `[S_5]` (medium blue).
  * Step 2: Box `input: context + sequence history` containing `[C]` and `[S_0]..[S_5]` $\to$ green box `Parameters for item S_6` $\to$ curved arrow `sample next item` feeding `[S_6]` (darker blue).
  * Bottom state: `[C]` and `[S_0]..[S_6]`.
* **Discrepancies (Compiled Asset vs. Caption & Draft `cpar-summary.png`):**
  * Caption states *"the unchanging context, $C$, is red"*, which matched the unreferenced draft `cpar-summary.png` (where `[C]` was pink/red), whereas the compiled `cpar-summary.pdf` renders `[C]` in pale orange/yellow-tan.
  * Unreferenced draft `cpar-summary.png` used 1-based item numbering (`1, 2, 3, 4, 5` $\to$ `item 6` $\to$ `item 7`), while compiled `cpar-summary.pdf` uses 0-based `S_0..S_6` matching the text.
* **Scientific Claim:** Shows that CPAR autoregressively outputs *probability distribution parameters* for $S_{t+1}$ given static context $C$ and full prefix $S_0,\dots,S_t$, then stochastically samples $S_{t+1}$ and appends it to the history.

---

### Figure 7 — CPAR Mixed-Type Distribution Parameters per Row
* **Location:** Section 3.1.1, p. 8 (`\label{fig:cpar-parameters}`)
* **Compiled Asset:** `tex_src/cpar-parameters.pdf` (`width=0.5\linewidth`)
* **Plot Axes / Empirical Datasets / Empirical Models:** `N/A` (parameter-to-row sampling illustration).
* **Caption / Paper Text (Verbatim Summary):**
  * Caption: *"In this example, $S^{(i)}_t$ has two dimensions: Systolic BP (numerical) and Heart Rate (categorical). There are 7 parameters that are being used to estimate it: The first 3 parameters enable us to sample the Systolic BP (120) while the second 4 parameters enable us to sample the Heart Rate (ELEVATED)."*
* **Direct Visual Read (from Compiled `cpar-parameters.pdf`):**
  * Top parameter vector (7 slots):
    * Blue block (3 parameters for `Systolic BP`): $\pi^{(i)}_{(t,0)} = 35$, $\pi^{(i)}_{(t,1)} = 14$, $\pi^{(i)}_{(t,2)} = 0.20$.
    * Green block (4 parameters for `Heart Rate`, summing to `1.00`): $\pi^{(i)}_{(t,3)} = 0.15$, $\pi^{(i)}_{(t,4)} = 0.40$, $\pi^{(i)}_{(t,5)} = 0.25$, $\pi^{(i)}_{(t,6)} = 0.20$.
  * Arrows map the blue block to `Systolic BP = 120` and the green block to `Heart Rate = ELEVATED` inside $S^{(i)}_t$.
* **Discrepancies (Compiled Asset vs. Text Equations & Draft `cpar-parameters.png`):**
  * Draft `.png` has identical numbers and structure with rougher typography.
  * **Illustrative numeric quirk:** For `Systolic BP`, the 3 parameters are shown as `(35, 14, 0.20)` producing sample `120`. Under Section 3.1.1's Gaussian parameterization $(\mu, \sigma, m)$, `120` is $>6\sigma$ above $\mu=35$; under Section 3.1.1's Negative Binomial parameterization $(r, \rho, m)$ (recall Figure 1 labeled `Systolic BP` as discrete numerical), $\rho = 14$ is invalid because $\rho \in (0, 1)$ via Sigmoid. The values are purely illustrative placeholders.
  * Note also the diagram does not show the sequence termination parameter $\pi^{(i)}_{(t,\tau)}$.
* **Scientific Claim:** Illustrates how a single multi-dimensional output vector $\pi^{(i)}_{(t,0)},\dots,\pi^{(i)}_{(t,k-1)}$ partitions into heterogeneous parameter blocks (3 parameters per numerical column; $N$ probability parameters per $N$-class categorical column).

---

### Figure 8 — Non-Sequential vs. Sequential Synthetic Entity Anonymization
* **Location:** Section 4.3.1, p. 14 (`\label{fig:compare-seq-non-seq}`)
* **Compiled Asset:** `tex_src/compare-seq-non-seq.pdf` (`width=0.6\linewidth`)
* **Plot Axes / Empirical Datasets / Empirical Models:** `N/A` (conceptual schematic comparing 2D tabular vs. 3D sequential generation).
* **Caption / Paper Text (Verbatim Summary):**
  * Caption: *"This example illustrates the synthetic data created from non-sequential vs. sequential models. In a non-sequential model, the synthetic data has the same sequence keys as the real data and the values have a direct correlation to real sequences. In a sequential model, even the sequences are fully synthetic. It's not just the names that are anonymized. Even the values cannot be traced back to a single, real sequence."*
* **Direct Visual Read (from Compiled `compare-seq-non-seq.pdf`):**
  * Three side-by-side 2-column tables (`ID`, `...`):
    1. `Real`: `ID = 0` (3 rows), `ID = 1` (2 rows), vertical ellipses.
    2. `Synthetic (Non-sequential)`: `ID = 0` (3 rows), `ID = 1` (2 rows), vertical ellipses — exact same entity IDs `0, 1`.
    3. `Synthetic (Sequential)`: `ID = A` (3 rows), `ID = B` (2 rows), vertical ellipses — newly synthesized entity IDs `A, B`.
* **Discrepancies (Compiled Asset vs. Draft `compare-seq-non-seq.jpg`):**
  * Unreferenced `compare-seq-non-seq.jpg` is a photograph of a hand-drawn ink sketch on white paper depicting the exact same three tables (`Real`, `Synthetic (Non-sequential)`, `Synthetic (Sequential)` with `0, 1` vs. `A, B`).
* **Scientific Claim:** Qualitatively argues that non-sequential tabular models treat sequence keys as fixed categorical labels (creating 1-to-1 correspondence with real entities and risking identity leakage), whereas Sequential SDV synthesizes brand-new contexts and sequences without a 1-to-1 link to real entities. *(No empirical privacy or linkage-attack metric is measured in the paper.)*

---

## Unreferenced Assets Bundled in `tex_src/` (9 Files)

1. **`instacart_dataset_denormalized.jpg`** *(completely unused in `main-seq-sdv.tex` and `2207.14406v1.pdf`)*:
   * **Visual Read:** Photograph of a handwritten whiteboard table illustrating a denormalized Instacart multi-sequence dataset with columns `user_id`, `order_number`, `...`, `reordered`, `produce`, `snacks`.
   * Rows shown:
     * Sequence $S^{(0)}$: `user_id=1, order_number=1, reordered=0, produce=0, snacks=2`; `user_id=1, order_number=2, reordered=3, produce=1, snacks=3`; `user_id=1, order_number=3, reordered=[blank], produce=0, snacks=2`; ellipses, with dashed curved arrows on the right.
     * Horizontal divider separating sequence $S^{(1)}$: `user_id=2, order_number=1, reordered=6` (or `0`), `produce=4, snacks=4`; `user_id=2, order_number=2, reordered=1, produce=2, snacks=2`; ellipses, with dashed arrows on the right.
   * **Audit Significance:** Confirms that the authors considered an Instacart example during drafting, but **no Instacart data or experiments appear anywhere in `2207.14406v1`**.
2. **`single-sequence-example.png`** — Earlier draft of Figure 1 (`Timestamp` header, hyphenated dates).
3. **`multi-sequence-example.png`** — Earlier draft of Figure 2 (hyphenated dates, plain black grid).
4. **`context-sequence-example.png`** — Earlier draft of Figure 3 (hyphenated dates, plain black grid).
5. **`sequential-sdv-framework.png`** — Earlier draft of Figure 4 (same topology, older styling).
6. **`sequential-processing.png`** — Earlier draft of Figure 5 showing **`Equal Length Sequences`** with zero-padding instead of `Start`/`Stop` binary boundary encoding.
7. **`cpar-summary.png`** — Earlier draft of Figure 6 with 1-indexed blocks (`1..7`) and red context box `C`.
8. **`cpar-parameters.png`** — Earlier draft of Figure 7 (same illustrative numbers, older styling).
9. **`compare-seq-non-seq.jpg`** — Earlier hand-drawn ink sketch on paper of Figure 8.
