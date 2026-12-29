# Tables Provenance Note — DSB (`36_dsb`)

## Zero Compiled Tables in `arXiv:2106.01357v5`

Exhaustive inspection of both the compiled 59-page PDF (`2106.01357v5.pdf`) and the full arXiv LaTeX source (`src/main.tex`, 5,115 lines; `src/def.tex`; `src/header.tex`) confirms that **Diffusion Schrödinger Bridge with Applications to Score-Based Generative Modeling** (De Bortoli, Thornton, Heng, & Doucet, NeurIPS 2021 Spotlight) contains **zero (`0`) compiled tables**:

- **LaTeX Environment Audit:** `0` `\begin{table}` environments, `0` `\begin{longtable}` environments, and `0` active `\begin{tabular}` environments appear anywhere in `main.tex` (the sole grep match is a commented-out `\newcommand{\Affiliation}` macro at `main.tex:90`).
- **Algorithm Floats (Non-Tabular):** Three pseudocode floats appear in the paper: `Algorithm 1` (*Diffusion Schrödinger Bridge*, Sec. 3.3, p. 7), `Algorithm 2` (*Generalized score-matching*, App. C.3.1, p. 30), and `Algorithm 3` (*Cached Diffusion Schrödinger Bridge*, App. I, p. 54).
- **Quantitative Results Location:** All quantitative empirical results in the paper are presented exclusively as matplotlib line plots rather than tables:
  1. **Figure 2 (Sec. 4, p. 9):** Gaussian analytic Schrödinger Bridge convergence (`Mean`, `Variance`, `Covariance` across DSB iterations 1–10 for 4 `(budget, network size, d)` configurations).
  2. **Figure 6 (Sec. 4, p. 10):** MNIST Fréchet Inception Distance (`FID`) vs. DSB iterations 1–10 for `N ∈ {10, 20, 40}` diffusion steps.

Under the repository's strict zero-fabrication rule, **no synthetic `table_*.csv` files have been invented**. Pixel-calibrated numeric readings extracted directly from the original arXiv PNG assets (`fig/mean.png`, `fig/variance.png`, `fig/covariance.png`, and `fig/fid.png`, max tick residual `≤ 3.9e-4`) are documented in [`../figures_paper.md`](../figures_paper.md).
