# Figures Extracted from Paper: RCTGAN (`arXiv:2211.07588v1`)

**Total Figures in Paper:** **1** (conceptual architectural schematic only; **0 empirical plots/charts**; **0 inline TikZ figures**; **0 appendix figures**).
All figures were verified by inspecting both `tex_src/RCTGAN_ICASSP.tex` (lines 118–123), the embedded source image `tex_src/images/rctgan.PNG`, and all 5 rendered pages of `2211.07588v1.pdf`.

---

## Figure 1 — RC-TGAN Single-Table Modeling Architecture (`images/rctgan.PNG`)

* **LaTeX Label / Location:** `\label{fig:fig1}` (`tex_src/RCTGAN_ICASSP.tex`, lines 118–123; rendered in the left column of page 3 of `2211.07588v1.pdf`).
* **Referenced in Text:** Section 3 ("Description of the Proposed RC-TGAN Model", p. 2, line 106: *"This section describes the design of the RC-TGAN model, depicted in Fig. 1."*).
* **Exact Caption:**
  > "RC-TGAN for single table modeling"
* **Figure Type:** Conceptual GAN architecture schematic (non-empirical).
* **Axes / Plotted Datasets / Plotted Models / Numeric Values:** N/A (architectural diagram with no axes, datasets, or empirical numeric measurements).
* **Exact Visual Content (Bottom → Top):**
  * **Bottom Input Layer (two boxes):**
    1. Left solid-border textured box labeled **`Noise`**, emitting arrow labeled $z$ into the `Generator`.
    2. Right dashed-border light-green box labeled **`Features of parent(s) and grandparent(s)`**, emitting arrow labeled $\tilde{x}_{k_1}^{(i_1)}, \ldots, \tilde{x}_{k_q}^{(i_q)}$ into the `Generator`.
    * **Legend (bottom right):** Small dashed-border rectangle labeled **`Applicable when available`** (indicating the parent/grandparent conditioning box is omitted for root tables with no parents, and grandparent features are included when grandparent/ancestor tables exist).
  * **Generator Block (middle-left, light-blue box):**
    * Box label: **`Generator`**
    * Adjacent mathematical annotation to the right: $\mathcal{G}_{T^{(i)}|\mathcal{P}_a(T^{(i)})}\left(z, \tilde{x}_{k_1}^{(i_1)}, \ldots, \tilde{x}_{k_q}^{(i_q)}\right)$
    * Upward output arrow enters a 4-cell row vector labeled **`Fake row`**: $\left[\,\hat{x}_{1,m}^{(i)} \mid \hat{x}_{2,m}^{(i)} \mid \cdots \mid \hat{x}_{p_i,m}^{(i)}\,\right]$.
  * **Real Row Block (middle-right):**
    * 4-cell row vector labeled **`Real row of`** $T^{(i)}$: $\left[\,x_{1,m}^{(i)} \mid x_{2,m}^{(i)} \mid \cdots \mid x_{p_i,m}^{(i)}\,\right]$.
  * **Discriminator Block (top, light-peach box):**
    * Box label: **`Discriminator`**
    * Receives converging arrows from `Fake row` and `Real row of` $T^{(i)}$ separated by **`or`**.
    * Upward output arrow labeled **`Fake/Real`**.
* **Scientific Claim & Stage-1 Forensic Observations:**
  1. **Claimed mechanism:** Illustrates how RC-TGAN models each table $T^{(i)}$ with a conditional generator taking both latent noise $z$ and the feature vectors of the corresponding parent (and, in extended RC-TGAN / RC-TGAN-2, grandparent) row(s), reducing to a standard tabular GAN when no parent exists (dashed conditioning box omitted).
  2. **CRITICAL ARCHITECTURAL AMBIGUITY (Discriminator lacks conditioning arrow):** In Figure 1, the conditioning features $\tilde{x}_{k_1}^{(i_1)}, \ldots, \tilde{x}_{k_q}^{(i_q)}$ connect **only** to the `Generator` — there is **no arrow supplying parent/grandparent features to the `Discriminator`**, which is shown taking only the single child row ($\hat{x}^{(i)}_{\cdot,m}$ or $x^{(i)}_{\cdot,m}$) and outputting binary `Fake/Real` (despite Section 2.2 noting that CTGAN is built on WGAN with a real-valued `critic` $C$ rather than a binary `Fake/Real` discriminator). Without conditioning the critic/discriminator (or imposing an explicit auxiliary conditional loss), an unconditioned discriminator cannot enforce the conditional joint distribution $\mathbb{P}_{T^{(i)}|\mathcal{P}_a(T^{(i)})}$ beyond matching the marginal $\mathbb{P}_{T^{(i)}}$. Stage 2 must verify in code whether the critic actually receives concatenated parent/grandparent features or how conditional dependence is enforced.
  3. **Notation discrepancies inside Figure 1 vs. Section 3.1 text:**
     * Section 2.1 and Section 3.1 index rows of $T^{(i)}$ by $k$ ($\tilde{x}_k^{(i)} \equiv (x_{1,k}^{(i)}, \ldots, x_{p_i,k}^{(i)})$), whereas Figure 1 indexes the generated and real rows by $m$ ($\hat{x}_{1,m}^{(i)}, \ldots, \hat{x}_{p_i,m}^{(i)}$ and $x_{1,m}^{(i)}, \ldots, x_{p_i,m}^{(i)}$).
     * While the green dashed box says `Features of parent(s) and grandparent(s)`, both the arrow label $\tilde{x}_{k_1}^{(i_1)}, \ldots, \tilde{x}_{k_q}^{(i_q)}$ and the generator formula $\mathcal{G}_{T^{(i)}|\mathcal{P}_a(T^{(i)})}(z, \tilde{x}_{k_1}^{(i_1)}, \ldots, \tilde{x}_{k_q}^{(i_q)})$ formally include only immediate parents $\mathcal{P}_a(T^{(i)})$ (RC-TGAN-1 notation), not grandparent/ancestor vectors.
