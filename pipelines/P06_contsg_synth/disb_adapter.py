#!/usr/bin/env python3
"""Exact DISB WindowAxial packing/decoding adapter for P06_contsg_synth.

Packing Contract:
  - Window length: W = 128
  - Continuous channels: p = 1 (synth-u) or p = 2 (synth-m); raw physical space (normalize=False)
  - Categorical channels: q = 0
  - Active mask: m = ones((N, 128), dtype=bool)
  - Supplied design D:
      * Track A (`attribute`): broadcast one-hot attrs_idx -> (N, 128, sum(card))
      * Track B (`text`):      broadcast frozen 1024-dim Qwen3 cap_emb -> (N, 128, 1024)
  - Conditioning mode: direct paired conditional bridge (single joint block, no recoupling split).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Literal

import numpy as np

ATTRS_CARD: dict[str, list[int]] = {
    "synth-u": [4, 2, 4],
    "synth-m": [4, 2, 4, 4],
}


@dataclass(frozen=True)
class DISBWindowBatch:
    x_cont: np.ndarray          # (N, W=128, p)
    x_cat: np.ndarray           # (N, W=128, q=0)
    active_mask: np.ndarray     # (N, W=128) bool
    design_D: np.ndarray        # (N, W=128, d_cond)
    track: str
    dataset: str


def encode_attrs_onehot(attrs_idx: np.ndarray, cards: list[int]) -> np.ndarray:
    if attrs_idx.ndim != 2 or attrs_idx.shape[1] != len(cards):
        raise ValueError(f"Expected attrs_idx (*, {len(cards)}), got {attrs_idx.shape}")
    blocks = []
    for col, card in enumerate(cards):
        vals = attrs_idx[:, col].astype(np.int64)
        if vals.min() < 0 or vals.max() >= card:
            raise ValueError(f"Attribute column {col} out of bounds [0, {card - 1}]")
        blocks.append(np.eye(card, dtype=np.float32)[vals])
    return np.concatenate(blocks, axis=1)


def pack_disb_batch(
    ts: np.ndarray,
    dataset: Literal["synth-u", "synth-m"],
    track: Literal["attribute", "text"],
    attrs_idx: np.ndarray | None = None,
    cap_emb: np.ndarray | None = None,
) -> DISBWindowBatch:
    expected_p = 1 if dataset == "synth-u" else 2
    if ts.ndim != 3 or ts.shape[1] != 128 or ts.shape[2] != expected_p:
        raise ValueError(f"Expected ts (N, 128, {expected_p}), got {ts.shape}")
    n, w, _ = ts.shape

    if track == "attribute":
        if attrs_idx is None:
            raise ValueError("attrs_idx required for track='attribute'")
        cond = encode_attrs_onehot(attrs_idx, ATTRS_CARD[dataset])  # (N, d_oh)
    elif track == "text":
        if cap_emb is None:
            raise ValueError("cap_emb required for track='text'")
        if cap_emb.ndim != 2 or cap_emb.shape[0] != n or cap_emb.shape[1] != 1024:
            raise ValueError(f"Expected cap_emb ({n}, 1024), got {cap_emb.shape}")
        cond = cap_emb.astype(np.float32)
    else:
        raise ValueError(f"Unknown track: {track}")

    design_D = np.broadcast_to(cond[:, None, :], (n, w, cond.shape[1])).copy()
    return DISBWindowBatch(
        x_cont=ts.astype(np.float32, copy=True),
        x_cat=np.zeros((n, w, 0), dtype=np.int64),
        active_mask=np.ones((n, w), dtype=bool),
        design_D=design_D,
        track=track,
        dataset=dataset,
    )


def decode_disb_samples(x_cont_samples: np.ndarray, dataset: Literal["synth-u", "synth-m"]) -> np.ndarray:
    """Decode generated DISB samples (K, N, 128, p) or (N, 128, p) back to physical ConTSG-Bench bank."""
    expected_p = 1 if dataset == "synth-u" else 2
    if x_cont_samples.ndim not in (3, 4) or x_cont_samples.shape[-2] != 128 or x_cont_samples.shape[-1] != expected_p:
        raise ValueError(f"Unexpected DISB output shape {x_cont_samples.shape} for {dataset}")
    if not np.isfinite(x_cont_samples).all():
        raise ValueError("Generated DISB samples contain NaN/Inf")
    return x_cont_samples.astype(np.float32, copy=False)


def self_test() -> dict[str, object]:
    rng = np.random.default_rng(0)
    results = {}
    for ds, p in [("synth-u", 1), ("synth-m", 2)]:
        ts = rng.normal(size=(8, 128, p)).astype(np.float32)
        attrs = np.column_stack([rng.integers(0, c, size=8) for c in ATTRS_CARD[ds]])
        cap = rng.normal(size=(8, 1024)).astype(np.float32)

        b_attr = pack_disb_batch(ts, ds, "attribute", attrs_idx=attrs)
        b_text = pack_disb_batch(ts, ds, "text", cap_emb=cap)
        dec = decode_disb_samples(b_attr.x_cont, ds)
        assert np.allclose(dec, ts, atol=0.0), "Round-trip mismatch"
        assert b_attr.design_D.shape == (8, 128, sum(ATTRS_CARD[ds]))
        assert b_text.design_D.shape == (8, 128, 1024)
        assert b_attr.x_cat.shape == (8, 128, 0)
        assert b_attr.active_mask.all()
        results[ds] = {
            "x_cont": list(b_attr.x_cont.shape),
            "x_cat": list(b_attr.x_cat.shape),
            "design_D_attr": list(b_attr.design_D.shape),
            "design_D_text": list(b_text.design_D.shape),
            "round_trip_exact": True,
        }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="DISB WindowAxial adapter for P06_contsg_synth.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
