#!/usr/bin/env bash
set -euo pipefail

# Isolated pure-PyTorch venv setup for CSDI (ermongroup/CSDI @ 7f24a436f08d98853a6b43d4f7f04e5a65ecdf27, MIT)
# Fixes: omitted requests dep, max_seq_len=256 -> >=370 overflow, feature_id/target_dim restore in main_model.py:398-417,
# lazy linear_attention_transformer guard, and saving best_valid_loss checkpoint in utils.py:64-74.
WORKDIR="${1:-./.venvs/csdi}"
REPO_DIR="${WORKDIR}/repo"
VENV_DIR="${WORKDIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

mkdir -p "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/ermongroup/CSDI.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout 7f24a436f08d98853a6b43d4f7f04e5a65ecdf27

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel
pip install "torch>=2.0,<2.6" "numpy>=1.24,<2.0" "pandas>=2.0,<2.3" "scipy>=1.11" \
  "scikit-learn>=1.3" "tqdm>=4.65" "pyyaml>=6.0" "matplotlib>=3.7" "requests>=2.31" "wget"
# linear_attention_transformer is needed only when is_linear=True (e.g. P04 K=370); install non-fatally if wheel builds
pip install "linear-attention-transformer>=0.19.1" || echo "WARNING: linear-attention-transformer unavailable; use is_linear=False or PyTorch linear attn."

# Apply documented surgical patches inside isolated clone
"${VENV_DIR}/bin/python" - "${REPO_DIR}" <<'PY'
from pathlib import Path
import sys

repo = Path(sys.argv[1])

# 1. diff_models.py: lazy-guard linear_attention_transformer & raise max_seq_len=256 -> 370 (for P04 K=370)
diff_py = repo / "diff_models.py"
if diff_py.exists():
    txt = diff_py.read_text(encoding="utf-8")
    txt = txt.replace(
        "from linear_attention_transformer import LinearAttentionTransformer",
        "try:\n    from linear_attention_transformer import LinearAttentionTransformer\nexcept ImportError:\n    LinearAttentionTransformer = None",
    )
    txt = txt.replace("max_seq_len=256", "max_seq_len=370")
    diff_py.write_text(txt, encoding="utf-8")

# 2. main_model.py: restore self.target_dim = self.target_dim_base & pass feature_id in CSDI_Forecasting.evaluate()
main_py = repo / "main_model.py"
if main_py.exists():
    txt = main_py.read_text(encoding="utf-8")
    old_block = """        with torch.no_grad():
            cond_mask = gt_mask
            target_mask = observed_mask * (1-gt_mask)

            side_info = self.get_side_info(observed_tp, cond_mask)"""
    new_block = """        with torch.no_grad():
            self.target_dim = self.target_dim_base
            cond_mask = gt_mask
            target_mask = observed_mask * (1-gt_mask)

            side_info = self.get_side_info(observed_tp, cond_mask, feature_id)"""
    if old_block in txt:
        txt = txt.replace(old_block, new_block, 1)
    main_py.write_text(txt, encoding="utf-8")

# 3. utils.py: actually save best_valid_loss checkpoint (lines 64-74)
utils_py = repo / "utils.py"
if utils_py.exists():
    txt = utils_py.read_text(encoding="utf-8")
    old_val = """                if best_valid_loss > avg_loss_valid:
                    best_valid_loss = avg_loss_valid"""
    new_val = """                if best_valid_loss > avg_loss_valid:
                    best_valid_loss = avg_loss_valid
                    if foldername != "":
                        torch.save(model.state_dict(), foldername + "/best_model.pth")"""
    if old_val in txt and "best_model.pth" not in txt:
        txt = txt.replace(old_val, new_val, 1)
    utils_py.write_text(txt, encoding="utf-8")

print("Patched diff_models.py (max_seq_len=370 + lazy import), main_model.py (target_dim/feature_id), and utils.py (save best_model.pth).")
PY

echo "CSDI venv ready at ${VENV_DIR}"
echo "Reminder: enforce strict train-only scaling ([0, 5713) on P04; 460 train station-months on P05) and full RNG seeding."
