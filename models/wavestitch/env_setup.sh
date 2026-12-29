#!/usr/bin/env bash
set -euo pipefail

# Isolated pure-PyTorch venv setup for WaveStitch (adis98/WaveStitch @ 8a3ca78529555782a8dec937271fab50095e9e62, MIT)
# Intentionally OMITS pykeops (hardcodes backend='GPU' at S4Model.py:91) & unbundled state-spaces/s4 CUDA extension,
# and applies the 4-line conjugate-symmetric cauchy_slow patch, torch.sqrt(vari) fix, and _grad_simplecoeff alignment.
WORKDIR="${1:-./.venvs/wavestitch}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/adis98/WaveStitch.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 8a3ca78529555782a8dec937271fab50095e9e62

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Pure-PyTorch stack (zero pykeops / zero CUDA C++ extension build risk)
pip install "torch>=2.1,<2.6" "numpy>=1.24,<2.0" "pandas>=2.0,<2.3" "scikit-learn>=1.3" \
  "scipy>=1.11" "einops>=0.7" "opt_einsum>=3.3" "tqdm>=4.65" "matplotlib>=3.8"

# Apply documented surgical patches inside isolated clone
"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

repo = Path(sys.argv[1])

# 1. 4-line conjugate-symmetric pure-PyTorch cauchy_slow fix in TSImputers/S4Model.py:99-106
s4_py = repo / "TSImputers" / "S4Model.py"
if s4_py.exists():
    txt = s4_py.read_text(encoding="utf-8")
    old_cauchy = """    cauchy_matrix = v.unsqueeze(-1) / (z.unsqueeze(-2) - w.unsqueeze(-1)) # (... N L)
    return torch.sum(cauchy_matrix, dim=-2)"""
    new_cauchy = """    # 4-line exact conjugate-symmetric pure-PyTorch Cauchy kernel matching extensions.cauchy & pykeops
    v_full = torch.cat([v, v.conj()], dim=-1)
    w_full = torch.cat([w, w.conj()], dim=-1)
    cauchy_matrix = v_full.unsqueeze(-1) / (z.unsqueeze(-2) - w_full.unsqueeze(-1))
    return torch.sum(cauchy_matrix, dim=-2)"""
    if old_cauchy in txt:
        txt = txt.replace(old_cauchy, new_cauchy, 1)
    # Guard pykeops usage if ever installed on non-CUDA host
    txt = txt.replace("has_pykeops = True", "has_pykeops = torch.cuda.is_available()")
    s4_py.write_text(txt, encoding="utf-8")

# 2. Add missing torch.sqrt(...) around DDPM posterior variance vari & align _grad_correction -> _grad_simplecoeff
pipe_py = repo / "synthesis_wavestitch_pipeline_strided_preconditioning.py"
if pipe_py.exists():
    txt = pipe_py.read_text(encoding="utf-8")
    txt = txt.replace(
        "vari = beta_t * ((1 - alpha_bar_t_1) / (1 - alpha_bar_t)) * torch.normal",
        "vari = torch.sqrt(beta_t * ((1 - alpha_bar_t_1) / (1 - alpha_bar_t))) * torch.normal",
    )
    txt = txt.replace("_grad_correction", "_grad_simplecoeff")
    pipe_py.write_text(txt, encoding="utf-8")

print("Patched S4Model.py (4-line conjugate-symmetric cauchy_slow) and pipeline synthesis (torch.sqrt(vari) + _grad_simplecoeff).")
PY

echo "WaveStitch pure-PyTorch venv ready at ${VENV_DIR}"
echo "Reminder: NEVER run broken repo WaveStitchAR or repo TSDiff/TimeGAN/TimeWeaver/TimeAutoDiff baselines (see repo_pin.yaml)."
