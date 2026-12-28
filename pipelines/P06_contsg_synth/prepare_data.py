#!/usr/bin/env python3
"""From-scratch data preparation, validation, and SHA-256 manifest builder for P06_contsg_synth.

Supports:
  1. Official Hugging Face download/verification of `synth-u` and `synth-m` from
     `mldi-lab/ConTSG-Bench-Datasets` (expected shapes: 24,000 / 4,000 / 4,000, L=128).
  2. Deterministic offline `--smoke-synthetic` fixture mode matching the exact ConTSG-Bench
     file layout (`{split}_ts.npy`, `{split}_attrs_idx.npy`, `{split}_cap_emb.npy`) for
     fast local verification without multi-GB downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_SPEC: dict[str, dict[str, Any]] = {
    "synth-u": {
        "channels": 1,
        "seq_len": 128,
        "splits": {"train": 24000, "valid": 4000, "test": 4000},
        "attrs_card": [4, 2, 4],
        "cap_emb_dim": 1024,
    },
    "synth-m": {
        "channels": 2,
        "seq_len": 128,
        "splits": {"train": 24000, "valid": 4000, "test": 4000},
        "attrs_card": [4, 2, 4, 4],
        "cap_emb_dim": 1024,
    },
}

HF_DATASET_REPO = "mldi-lab/ConTSG-Bench-Datasets"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_smoke_fixture(dataset: str, out_dir: Path, seed: int = 42, n_train: int = 64, n_eval: int = 32) -> Path:
    """Create a deterministic small synthetic fixture matching exact P06 tensor contracts."""
    spec = EXPECTED_SPEC[dataset]
    rng = np.random.default_rng(seed)
    ds_dir = out_dir / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)

    seq_len = spec["seq_len"]
    channels = spec["channels"]
    attrs_card = spec["attrs_card"]
    cap_dim = spec["cap_emb_dim"]
    t = np.linspace(0.0, 4.0 * np.pi, seq_len, dtype=np.float32)

    # Fixed linear projection from one-hot attributes to synthetic 1024-dim cap_emb
    total_oh = sum(attrs_card)
    proj = rng.normal(0.0, 1.0 / np.sqrt(total_oh), size=(total_oh, cap_dim)).astype(np.float32)

    for split_name, n_samples in [("train", n_train), ("valid", n_eval), ("test", n_eval)]:
        attrs = np.column_stack([rng.integers(0, c, size=n_samples) for c in attrs_card]).astype(np.int64)
        ts = np.zeros((n_samples, seq_len, channels), dtype=np.float32)

        # Deterministic regime-controlled waveforms parameterized by attrs_idx
        oh_blocks = []
        for j, card in enumerate(attrs_card):
            oh = np.eye(card, dtype=np.float32)[attrs[:, j]]
            oh_blocks.append(oh)
        oh_all = np.concatenate(oh_blocks, axis=1)

        for i in range(n_samples):
            trend_slope = (attrs[i, 0] - 1.5) * 0.25
            freq = 1.0 + 0.5 * attrs[i, 1]
            amp = 0.5 + 0.3 * attrs[i, 2]
            base = trend_slope * (t / (4.0 * np.pi)) + amp * np.sin(freq * t)
            ts[i, :, 0] = base + rng.normal(0.0, 0.05, size=seq_len)
            if channels == 2:
                phase = (attrs[i, 3] if len(attrs_card) > 3 else 0) * (np.pi / 4.0)
                ts[i, :, 1] = 0.7 * base + 0.5 * np.cos(freq * t + phase) + rng.normal(0.0, 0.05, size=seq_len)

        cap_emb = oh_all @ proj + rng.normal(0.0, 0.01, size=(n_samples, cap_dim)).astype(np.float32)
        cap_emb /= np.linalg.norm(cap_emb, axis=1, keepdims=True).clip(min=1e-8)

        np.save(ds_dir / f"{split_name}_ts.npy", ts)
        np.save(ds_dir / f"{split_name}_attrs_idx.npy", attrs)
        np.save(ds_dir / f"{split_name}_cap_emb.npy", cap_emb)

    return ds_dir


def download_from_hf(dataset: str, out_dir: Path) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for live download (`pip install huggingface_hub`). "
            "For offline local verification use `--smoke-synthetic`."
        ) from exc

    local_root = Path(
        snapshot_download(
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            allow_patterns=[f"{dataset}/*", "release_manifest_public.json"],
            local_dir=str(out_dir),
        )
    )
    return local_root / dataset


def validate_and_hash(dataset: str, ds_dir: Path, smoke_mode: bool) -> dict[str, Any]:
    spec = EXPECTED_SPEC[dataset]
    report: dict[str, Any] = {
        "pipeline_id": "P06_contsg_synth",
        "dataset": dataset,
        "mode": "smoke_synthetic" if smoke_mode else "official_hf",
        "source": "deterministic_local_fixture" if smoke_mode else f"hf://{HF_DATASET_REPO}/{dataset}",
        "normalize": False,
        "splits": {},
        "files": {},
    }

    for split_name, expected_n in spec["splits"].items():
        ts_path = ds_dir / f"{split_name}_ts.npy"
        attrs_path = ds_dir / f"{split_name}_attrs_idx.npy"
        cap_path = ds_dir / f"{split_name}_cap_emb.npy"
        for p in (ts_path, attrs_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing required P06 array: {p}")

        ts = np.load(ts_path)
        attrs = np.load(attrs_path)
        if ts.ndim != 3:
            raise ValueError(f"{ts_path}: expected 3D (N, L, F), got {ts.shape}")
        if ts.shape[1] != spec["seq_len"] or ts.shape[2] != spec["channels"]:
            raise ValueError(f"{ts_path}: expected (*, {spec['seq_len']}, {spec['channels']}), got {ts.shape}")
        if not smoke_mode and ts.shape[0] != expected_n:
            raise ValueError(f"{ts_path}: expected N={expected_n}, got {ts.shape[0]}")
        if not np.isfinite(ts).all():
            raise ValueError(f"{ts_path}: contains NaN or Inf values")
        if attrs.shape != (ts.shape[0], len(spec["attrs_card"])):
            raise ValueError(f"{attrs_path}: expected {(ts.shape[0], len(spec['attrs_card']))}, got {attrs.shape}")

        split_info: dict[str, Any] = {
            "n_samples": int(ts.shape[0]),
            "seq_len": int(ts.shape[1]),
            "channels": int(ts.shape[2]),
            "attrs_shape": list(attrs.shape),
            "ts_min": float(ts.min()),
            "ts_max": float(ts.max()),
        }
        report["files"][ts_path.name] = {"sha256": sha256_file(ts_path), "bytes": ts_path.stat().st_size}
        report["files"][attrs_path.name] = {"sha256": sha256_file(attrs_path), "bytes": attrs_path.stat().st_size}

        if cap_path.exists():
            cap = np.load(cap_path)
            if cap.shape != (ts.shape[0], spec["cap_emb_dim"]):
                raise ValueError(f"{cap_path}: expected {(ts.shape[0], spec['cap_emb_dim'])}, got {cap.shape}")
            if not np.isfinite(cap).all():
                raise ValueError(f"{cap_path}: contains NaN or Inf values")
            split_info["cap_emb_shape"] = list(cap.shape)
            report["files"][cap_path.name] = {"sha256": sha256_file(cap_path), "bytes": cap_path.stat().st_size}

        report["splits"][split_name] = split_info

    manifest_path = ds_dir / "manifest.json"
    manifest_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and verify P06_contsg_synth datasets.")
    parser.add_argument("--dataset", choices=sorted(EXPECTED_SPEC.keys()), default="synth-u")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke-synthetic", action="store_true", help="Generate small deterministic offline fixture.")
    parser.add_argument("--verify-only", action="store_true", help="Verify an already-downloaded dataset directory.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.smoke_synthetic:
        ds_dir = generate_smoke_fixture(args.dataset, args.out_dir, seed=args.seed)
    elif args.verify_only:
        ds_dir = args.out_dir / args.dataset
    else:
        ds_dir = download_from_hf(args.dataset, args.out_dir)

    report = validate_and_hash(args.dataset, ds_dir, smoke_mode=args.smoke_synthetic)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
