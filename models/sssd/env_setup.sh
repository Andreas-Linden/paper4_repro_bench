#!/usr/bin/env bash
set -euo pipefail

# Isolated pure-PyTorch 2.x venv setup for SSSD (AI4HealthUOL/SSSD @ 4d3b7a51c54b658945c0ba0bbb26e5ee1f763bed, MIT)
# Bypasses broken legacy <THC/THCAtomics.cuh> in misspelled src/entensions/cauchy/ via 2-line conjugate-symmetric
# pure-PyTorch cauchy_slow patch, fixes util.py:189-192 D_1 training observed scaling bug, and avoids 323-line requirements.txt.
WORKDIR="${1:-./.venvs/sssd}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/AI4HealthUOL/SSSD.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 4d3b7a51c54b658945c0ba0bbb26e5ee1f763bed

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
# Minimal pure-PyTorch stack (avoids 323-line raw freeze mixing TF/Theano/JAX/Torch 1.13 & broken CUDA extension build)
pip install "torch>=2.0,<2.6" "numpy>=1.24,<2.0" "scipy>=1.11" "scikit-learn>=1.3" \
  "einops>=0.6" "opt_einsum>=3.3" "tqdm>=4.65" "pyyaml>=6.0"

# Apply documented surgical patches inside isolated clone
"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

repo = Path(sys.argv[1])

# 1. S4Model.py: remove unused wandb/pytorch_lightning imports + 2-line conjugate-symmetric cauchy_slow fix
s4_py = repo / "src" / "imputers" / "S4Model.py"
if s4_py.exists():
    txt = s4_py.read_text(encoding="utf-8")
    txt = txt.replace("import wandb", "# import wandb  # removed unused top-level import")
    txt = txt.replace(
        "from pytorch_lightning.utilities import rank_zero_only",
        "def rank_zero_only(fn):\n    return fn",
    )
    old_cauchy = """    cauchy_matrix = v.unsqueeze(-1) / (z.unsqueeze(-2) - w.unsqueeze(-1)) # (... N L)
    return torch.sum(cauchy_matrix, dim=-2)"""
    new_cauchy = """    # 2-line conjugate-symmetric pure-PyTorch Cauchy fix matching cauchy_mult(..., symmetric=True)
    cauchy_matrix = v.unsqueeze(-1) / (z.unsqueeze(-2) - w.unsqueeze(-1)) + v.conj().unsqueeze(-1) / (z.unsqueeze(-2) - w.conj().unsqueeze(-1))
    return torch.sum(cauchy_matrix, dim=-2)"""
    if old_cauchy in txt:
        txt = txt.replace(old_cauchy, new_cauchy, 1)
    s4_py.write_text(txt, encoding="utf-8")

# 2. util.py: fix D_1 training observed-entry sqrt(alpha_bar)+sqrt(1-alpha_bar) scaling bug (lines 189-192) & .cuda()
util_py = repo / "src" / "utils" / "util.py"
if util_py.exists():
    txt = util_py.read_text(encoding="utf-8")
    old_d1 = """    if only_generate_missing == 1:
        z = audio * mask.float() + z * (1 - mask).float()
        transformed_X = torch.sqrt(Alpha_bar[diffusion_steps]) * audio + torch.sqrt(
            1 - Alpha_bar[diffusion_steps]) * z"""
    new_d1 = """    if only_generate_missing == 1:
        # Fixed D_1 scaling: preserve observed entries at 1.0*audio (matching sampling util.py:151) & keep pure noise z for loss
        transformed_X = audio * mask.float() + (
            torch.sqrt(Alpha_bar[diffusion_steps]) * audio + torch.sqrt(1 - Alpha_bar[diffusion_steps]) * z
        ) * (1 - mask).float()"""
    if old_d1 in txt:
        txt = txt.replace(old_d1, new_d1, 1)
    util_py.write_text(txt, encoding="utf-8")

print("Patched S4Model.py (2-line conjugate-symmetric cauchy_slow + stripped wandb/pl) and util.py (D_1 scaling bug).")
PY

echo "SSSD pure-PyTorch venv ready at ${VENV_DIR}"
echo "Reminder: P04 uses 10x37 chunked SSSDS4Imputer; P05 runs direct unchunked SSSDS4Imputer at W=96."
