#!/usr/bin/env python3
"""Exact DISB WindowAxial packing/decoding adapter for P01_uncond_ts_w24.

Packing Contract:
  - Encoder: WindowAxial
  - Window tensor layout: x_cont (B, W, D) float32; x_cat (B, W, 0) int64
  - Window lengths: W = 24 default across all 6 datasets; W in {64, 128, 256} for etth1/energy
  - Active mask: active_mask = ones((B, W), dtype=bool) for regular P01 (optional irregular mask)
  - Supplied design D: normalized temporal step position tau in [0, 1] broadcast to (B, W, 1)
  - Continuous codec: strictly invertible train-only MinMax/affine codec mapping inputs to
    `feature_range` (default [-1.0, 1.0]) and decoding back with round-trip max abs error < 1e-5.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

DATASET_CONFIGS: dict[str, dict[str, Any]] = {
    "stocks": {"clean_dim": 5, "legacy_dim": 6, "supported_W": [24]},
    "etth1": {"clean_dim": 7, "legacy_dim": 7, "supported_W": [24, 64, 128, 256]},
    "energy": {"clean_dim": 26, "legacy_dim": 28, "supported_W": [24, 64, 128, 256]},
    "sines": {"clean_dim": 5, "legacy_dim": 5, "supported_W": [24]},
    "fmri": {"clean_dim": 50, "legacy_dim": 50, "supported_W": [24]},
    "mujoco": {"clean_dim": 14, "legacy_dim": 14, "supported_W": [24]},
}


@dataclass(frozen=True)
class MinMaxAffineCodec:
    """Invertible channelwise MinMax/affine codec for continuous WindowAxial tensors."""

    data_min: np.ndarray        # (D,) float64
    data_max: np.ndarray        # (D,) float64
    scale_denom: np.ndarray     # (D,) float64
    feature_range: tuple[float, float] = (-1.0, 1.0)

    @classmethod
    def fit(
        cls,
        windows: np.ndarray,
        feature_range: tuple[float, float] = (-1.0, 1.0),
    ) -> MinMaxAffineCodec:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D windows (B, W, D) to fit codec, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Cannot fit MinMaxAffineCodec on non-finite values")
        low, high = float(feature_range[0]), float(feature_range[1])
        if high <= low:
            raise ValueError(f"Invalid feature_range: {feature_range}")

        flat = arr.reshape(-1, arr.shape[2])
        d_min = np.min(flat, axis=0)
        d_max = np.max(flat, axis=0)
        d_rng = d_max - d_min
        denom = np.where(d_rng > 1e-8, d_rng, 1.0)
        return cls(
            data_min=d_min,
            data_max=d_max,
            scale_denom=denom,
            feature_range=(low, high),
        )

    @classmethod
    def from_scaler_stats(
        cls,
        scaler_stats: dict[str, Any],
        feature_range: tuple[float, float] = (-1.0, 1.0),
    ) -> MinMaxAffineCodec:
        d_min = np.asarray(scaler_stats["data_min"], dtype=np.float64)
        d_max = np.asarray(scaler_stats["data_max"], dtype=np.float64)
        denom = np.asarray(scaler_stats["scale_denom"], dtype=np.float64)
        return cls(
            data_min=d_min,
            data_max=d_max,
            scale_denom=denom,
            feature_range=(float(feature_range[0]), float(feature_range[1])),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_min": [float(v) for v in self.data_min],
            "data_max": [float(v) for v in self.data_max],
            "scale_denom": [float(v) for v in self.scale_denom],
            "feature_range": [float(self.feature_range[0]), float(self.feature_range[1])],
        }

    def encode(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        low, high = self.feature_range
        u = (arr - self.data_min) / self.scale_denom
        return low + u * (high - low)

    def decode(self, latent: np.ndarray) -> np.ndarray:
        arr = np.asarray(latent, dtype=np.float64)
        low, high = self.feature_range
        u = (arr - low) / (high - low)
        return self.data_min + u * self.scale_denom


@dataclass(frozen=True)
class DISBWindowAxialBatch:
    """Packed DISB WindowAxial batch for unconditional multivariate continuous series."""

    x_cont: np.ndarray          # (B, W, D) float32
    x_cat: np.ndarray           # (B, W, 0) int64
    active_mask: np.ndarray     # (B, W) bool
    design_D: np.ndarray        # (B, W, 1) float32 normalized step grid tau in [0, 1]
    codec: MinMaxAffineCodec
    dataset: str
    window_len: int


def pack_windows(
    windows: np.ndarray,
    dataset: str,
    codec: MinMaxAffineCodec | None = None,
    feature_range: tuple[float, float] = (-1.0, 1.0),
    active_mask: np.ndarray | None = None,
) -> DISBWindowAxialBatch:
    """Pack continuous windows (B, W, D) into a DISB WindowAxial batch."""
    if dataset not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported P01 dataset: {dataset!r}. Expected one of {sorted(DATASET_CONFIGS)}")

    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected windows shape (B, W, D), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Input windows for {dataset} contain NaN/Inf")

    b_size, w_len, dim = arr.shape
    cfg = DATASET_CONFIGS[dataset]
    valid_dims = {cfg["clean_dim"], cfg["legacy_dim"]}
    if dim not in valid_dims:
        raise ValueError(f"Unexpected channel count D={dim} for {dataset}; expected one of {sorted(valid_dims)}")

    used_codec = codec if codec is not None else MinMaxAffineCodec.fit(arr, feature_range=feature_range)
    if len(used_codec.data_min) != dim:
        raise ValueError(f"Codec dim {len(used_codec.data_min)} does not match windows dim {dim}")

    x_cont = used_codec.encode(arr).astype(np.float32)
    x_cat = np.zeros((b_size, w_len, 0), dtype=np.int64)

    if active_mask is None:
        m = np.ones((b_size, w_len), dtype=bool)
    else:
        m = np.asarray(active_mask, dtype=bool)
        if m.shape != (b_size, w_len):
            raise ValueError(f"Expected active_mask shape {(b_size, w_len)}, got {m.shape}")

    tau = np.linspace(0.0, 1.0, w_len, dtype=np.float32)
    design_D = np.broadcast_to(tau[None, :, None], (b_size, w_len, 1)).copy()

    return DISBWindowAxialBatch(
        x_cont=x_cont,
        x_cat=x_cat,
        active_mask=m,
        design_D=design_D,
        codec=used_codec,
        dataset=dataset,
        window_len=w_len,
    )


def decode_windows(
    batch_or_x_cont: DISBWindowAxialBatch | np.ndarray,
    codec: MinMaxAffineCodec | None = None,
) -> np.ndarray:
    """Decode a DISBWindowAxialBatch or raw latent array (B, W, D) / (K, B, W, D) back to input scale."""
    if isinstance(batch_or_x_cont, DISBWindowAxialBatch):
        latent = batch_or_x_cont.x_cont
        used_codec = batch_or_x_cont.codec if codec is None else codec
    else:
        if codec is None:
            raise ValueError("codec must be provided when decoding a raw numpy array")
        latent = np.asarray(batch_or_x_cont)
        if latent.ndim not in (3, 4):
            raise ValueError(f"Expected latent shape (B, W, D) or (K, B, W, D), got {latent.shape}")
        used_codec = codec

    if not np.isfinite(latent).all():
        raise ValueError("Latent tensor contains NaN/Inf")

    return used_codec.decode(latent).astype(np.float32)


def self_test() -> dict[str, Any]:
    """Verify exact shapes, active masks, codec JSON round-trip, and round-trip error < 1e-5 on all 6 datasets."""
    rng = np.random.default_rng(0)
    results: dict[str, Any] = {}

    # Test all 6 datasets at W=24 (both clean & legacy dims) + long-term W in {64, 128, 256} for etth1/energy
    for ds, cfg in DATASET_CONFIGS.items():
        ds_report: dict[str, Any] = {}
        for w_len in cfg["supported_W"]:
            for dim_label, dim in [("clean", cfg["clean_dim"]), ("legacy", cfg["legacy_dim"])]:
                if dim_label == "legacy" and cfg["legacy_dim"] == cfg["clean_dim"]:
                    continue
                b_size = 12
                # Prepared P01 windows live in [0, 1] scaled space (plus modest out-of-range test drift)
                windows = rng.uniform(-0.15, 1.25, size=(b_size, w_len, dim)).astype(np.float32)

                batch = pack_windows(windows, dataset=ds, feature_range=(-1.0, 1.0))
                assert batch.x_cont.shape == (b_size, w_len, dim)
                assert batch.x_cont.dtype == np.float32
                assert batch.x_cat.shape == (b_size, w_len, 0)
                assert batch.active_mask.shape == (b_size, w_len)
                assert batch.active_mask.dtype == bool and bool(batch.active_mask.all())
                assert batch.design_D.shape == (b_size, w_len, 1)
                assert np.isclose(batch.design_D[0, 0, 0], 0.0) and np.isclose(batch.design_D[0, -1, 0], 1.0)

                decoded = decode_windows(batch)
                max_err = float(np.max(np.abs(decoded.astype(np.float64) - windows.astype(np.float64))))
                assert max_err < 1e-5, f"Round-trip error too large on {ds} (W={w_len}, {dim_label}): {max_err}"

                # Verify codec JSON serialization & multi-draw (K, B, W, D) decode parity
                codec_reloaded = MinMaxAffineCodec.from_scaler_stats(
                    batch.codec.to_dict(), feature_range=batch.codec.feature_range
                )
                multi_latent = np.stack([batch.x_cont, batch.x_cont], axis=0)
                multi_dec = decode_windows(multi_latent, codec=codec_reloaded)
                assert multi_dec.shape == (2, b_size, w_len, dim)
                multi_err = float(np.max(np.abs(multi_dec[0].astype(np.float64) - windows.astype(np.float64))))
                assert multi_err < 1e-5, f"Multi-draw round-trip error too large on {ds}: {multi_err}"

                key = f"w{w_len}_{dim_label}_d{dim}"
                ds_report[key] = {
                    "x_cont_shape": list(batch.x_cont.shape),
                    "x_cat_shape": list(batch.x_cat.shape),
                    "active_mask_shape": list(batch.active_mask.shape),
                    "design_D_shape": list(batch.design_D.shape),
                    "round_trip_max_abs_err": max_err,
                    "passed_lt_1e5": max_err < 1e-5,
                }
        results[ds] = ds_report
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="DISB WindowAxial adapter for P01_uncond_ts_w24.")
    parser.add_argument("--self-test", action="store_true", help="Run round-trip self-test across all 6 P01 datasets.")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
